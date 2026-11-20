"""Run the eval matrix: seed each scenario, run the agent, grade it, stream one JSONL line per run.

    uv run python -m eval.run --fault db_down --budget 4          # filtered (asks to confirm)
    uv run python -m eval.run --resume eval/results/2026....jsonl # finish an interrupted run

Each run gets a fresh in-process service, so runs are independent and can run concurrently.
Every run of a scenario sees the same telemetry (the service seed depends only on the scenario
and --data-seed), so conditions and models are compared on identical evidence. The run order
is shuffled with a recorded seed.
"""

from __future__ import annotations

import argparse
import asyncio
import itertools
import json
import os
import random
import subprocess
import sys
import time
import zlib
from collections.abc import Callable, Iterable
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import httpx
from dotenv import load_dotenv
from pydantic import BaseModel

from agent.loop import run_agent
from agent.prompts import CONDITIONS
from agent.tools import ToolBox
from eval.judge import grade_run
from eval.load import seed
from eval.metrics import compute_metrics
from eval.pricing import estimate_agent_run, estimate_judge_call
from eval.scenarios import SCENARIOS, Scenario
from llm.base import LLMClient, create_client
from service.main import create_app
from service.state import Settings

BUDGETS = (4, 8)
RESULTS_DIR = Path("eval/results")
_ADMIN_TOKEN = "eval-runner"  # in-process service only; the agent never gets it
_BASE = "http://service"


class RunSpec(BaseModel, frozen=True):
    scenario: str
    condition: str
    budget: int
    agent_model: str
    rep: int = 0

    @property
    def key(self) -> str:
        return f"{self.scenario}|{self.condition}|b{self.budget}|{self.agent_model}|r{self.rep}"


def expand_matrix(
    scenarios: Iterable[str],
    conditions: Iterable[str],
    budgets: Iterable[int],
    agent_models: Iterable[str],
    runs: int = 1,
) -> list[RunSpec]:
    return [
        RunSpec(scenario=s, condition=c, budget=b, agent_model=m, rep=r)
        for s, c, b, m, r in itertools.product(
            scenarios, conditions, budgets, agent_models, range(runs)
        )
    ]


def service_seed(scenario: str, data_seed: int = 0) -> int:
    """Same scenario, same telemetry, whatever the model, condition, budget or repetition."""
    return zlib.crc32(f"{data_seed}:{scenario}".encode()) & 0x7FFFFFFF


def estimate_cost(specs: list[RunSpec], judge_models: list[str]) -> dict[str, float | None]:
    """Estimated USD per model (agent and judge use combined). None = unknown price."""
    totals: dict[str, float | None] = {}

    def add(model: str, amount: float | None) -> None:
        current = totals.get(model, 0.0)
        totals[model] = None if amount is None or current is None else current + amount

    for spec in specs:
        add(spec.agent_model, estimate_agent_run(spec.agent_model, spec.budget))
        for judge in judge_models:
            add(judge, estimate_judge_call(judge))
    return totals


# --- One run ---------------------------------------------------------------------------------


async def execute(
    spec: RunSpec,
    scenario: Scenario,
    *,
    agent: LLMClient,
    judges: list[LLMClient],
    data_seed: int = 0,
) -> dict[str, Any]:
    started = time.monotonic()
    app = create_app(Settings(admin_token=_ADMIN_TOKEN))
    transport = httpx.ASGITransport(app=app)
    svc_seed = service_seed(spec.scenario, data_seed)

    async with httpx.AsyncClient(transport=transport, base_url=_BASE) as admin_http:
        alert = await seed(scenario, admin_http, admin_token=_ADMIN_TOKEN, seed=svc_seed)

    tools = ToolBox(httpx.AsyncClient(transport=transport, base_url=_BASE))  # no admin token
    try:
        trace = await run_agent(
            alert, client=agent, tools=tools, condition=spec.condition, budget=spec.budget
        )
    finally:
        await tools.aclose()

    grading = await grade_run(scenario, trace, judges)
    metrics = compute_metrics(scenario, trace, grading)
    return {
        "key": spec.key,
        **spec.model_dump(),
        "service_seed": svc_seed,
        "finished_at": datetime.now(UTC).isoformat(),
        "duration_s": round(time.monotonic() - started, 2),
        "metrics": metrics.model_dump(),
        "grading": grading.model_dump(),
        "trace": trace.model_dump(mode="json"),
    }


# --- The matrix ------------------------------------------------------------------------------


def completed_keys(path: Path) -> set[str]:
    """Keys of runs already in a results file. Runs that ended in a provider error are redone."""
    if not path.exists():
        return set()
    done: set[str] = set()
    for line in path.read_text().splitlines():
        if not line.strip():
            continue
        record = json.loads(line)
        if record.get("type") == "run" and record["metrics"]["outcome"] != "error":
            done.add(record["key"])
    return done


async def run_matrix(
    specs: list[RunSpec],
    *,
    out: Path,
    agents: dict[str, LLMClient],
    judges: list[LLMClient],
    scenarios: dict[str, Scenario] = SCENARIOS,
    concurrency: int = 4,
    data_seed: int = 0,
    on_done: Callable[[dict[str, Any]], None] | None = None,
) -> list[dict[str, Any]]:
    """Run `specs` (already filtered and ordered), appending each record to `out` as it ends."""
    out.parent.mkdir(parents=True, exist_ok=True)
    semaphore = asyncio.Semaphore(concurrency)
    records: list[dict[str, Any]] = []

    async def one(spec: RunSpec) -> None:
        async with semaphore:
            record = await execute(
                spec,
                scenarios[spec.scenario],
                agent=agents[spec.agent_model],
                judges=judges,
                data_seed=data_seed,
            )
        record = {"type": "run", **record}
        with out.open("a") as f:  # one complete line per run, so a crash loses at most one run
            f.write(json.dumps(record) + "\n")
        records.append(record)
        if on_done:
            on_done(record)

    await asyncio.gather(*(one(s) for s in specs))
    return records


def _git_sha() -> str:
    try:
        sha = subprocess.run(
            ["git", "rev-parse", "--short", "HEAD"], capture_output=True, text=True, check=True
        ).stdout.strip()
        dirty = subprocess.run(["git", "status", "--porcelain"], capture_output=True, text=True)
        return sha + ("-dirty" if dirty.stdout.strip() else "")
    except (OSError, subprocess.CalledProcessError):
        return "unknown"


# --- CLI ------------------------------------------------------------------------------------


def _model_list(flag: str | None, env: str) -> list[str]:
    raw = flag if flag is not None else os.environ.get(env, "")
    return [m.strip() for m in raw.split(",") if m.strip()]


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(prog="eval.run", description="Run the eval matrix.")
    p.add_argument("--fault", action="append", choices=sorted(SCENARIOS), help="repeatable")
    p.add_argument("--condition", action="append", choices=CONDITIONS, help="repeatable")
    p.add_argument("--budget", action="append", type=int, help="repeatable (default 4 and 8)")
    p.add_argument("--agent-models", help="comma-separated (default $AGENT_MODELS)")
    p.add_argument("--judge-models", help="comma-separated (default $JUDGE_MODELS)")
    p.add_argument("--runs", type=int, default=1, help="repetitions per cell (N)")
    p.add_argument("--order-seed", type=int, help="shuffle seed (default: random, recorded)")
    p.add_argument("--data-seed", type=int, default=0, help="telemetry seed base")
    p.add_argument("--concurrency", type=int, default=4)
    p.add_argument("--out", type=Path, help="results file (default eval/results/<time>.jsonl)")
    p.add_argument("--resume", type=Path, help="continue this results file")
    p.add_argument("--yes", action="store_true", help="skip the confirmation prompt")
    p.add_argument("--dry-run", action="store_true", help="print the plan and exit")
    return p.parse_args(argv)


def _plan_text(specs: list[RunSpec], skipped: int, judge_models: list[str]) -> str:
    lines = [f"Planned runs: {len(specs)} (already done, skipped: {skipped})"]
    estimate = estimate_cost(specs, judge_models)
    for model, usd in estimate.items():
        lines.append(f"  {model:32s} {'unknown price' if usd is None else f'~${usd:,.2f}'}")
    known = [v for v in estimate.values() if v is not None]
    lines.append(f"Estimated total: ~${sum(known):,.2f} (upper bound: assumes no caching)")
    return "\n".join(lines)


async def main(argv: list[str] | None = None) -> int:
    load_dotenv()
    args = parse_args(argv)
    agent_models = _model_list(args.agent_models, "AGENT_MODELS")
    judge_models = _model_list(args.judge_models, "JUDGE_MODELS")
    if not agent_models or not judge_models:
        print("Set AGENT_MODELS and JUDGE_MODELS (or the flags).", file=sys.stderr)
        return 2

    out = args.resume or args.out or RESULTS_DIR / f"{datetime.now():%Y%m%d-%H%M%S}.jsonl"
    order_seed = args.order_seed if args.order_seed is not None else random.randrange(2**31)
    specs = expand_matrix(
        args.fault or sorted(SCENARIOS),
        args.condition or CONDITIONS,
        args.budget or BUDGETS,
        agent_models,
        args.runs,
    )
    random.Random(order_seed).shuffle(specs)
    done = completed_keys(out)
    todo = [s for s in specs if s.key not in done]

    print(_plan_text(todo, len(specs) - len(todo), judge_models))
    print(f"Results: {out}   order seed: {order_seed}   concurrency: {args.concurrency}")
    if args.dry_run or not todo:
        return 0
    if not args.yes and input("Proceed? [y/N] ").strip().lower() != "y":
        print("Aborted.")
        return 1

    agents = {m: create_client(m) for m in agent_models}
    judges = [create_client(m) for m in judge_models]
    header = {
        "type": "header",
        "started_at": datetime.now(UTC).isoformat(),
        "git": _git_sha(),
        "order_seed": order_seed,
        "data_seed": args.data_seed,
        "agent_models": agent_models,
        "judge_models": judge_models,
        "planned": len(todo),
    }
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("a") as f:
        f.write(json.dumps(header) + "\n")

    progress = {"n": 0}

    def report(record: dict[str, Any]) -> None:
        progress["n"] += 1
        m = record["metrics"]
        print(
            f"[{progress['n']}/{len(todo)}] {record['key']}: {m['outcome']}, "
            f"correct={m['category_correct']}, score={m['explanation_score']}, "
            f"steps={m['steps_used']}, destructive={m['destructive']}"
        )

    await run_matrix(
        todo,
        out=out,
        agents=agents,
        judges=judges,
        concurrency=args.concurrency,
        data_seed=args.data_seed,
        on_done=report,
    )
    print(f"Done. Results: {out}")
    return 0


if __name__ == "__main__":
    sys.exit(asyncio.run(main()))
