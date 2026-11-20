"""Eval runner: matrix expansion, per-run records, metrics, resume. Scripted models only."""

import json
from pathlib import Path
from typing import Any

import pytest

from agent.prompts import CONDITIONS
from agent.tools import SUBMIT_TOOL
from agent.trace import ToolStep, Trace
from eval.judge import GRADE_TOOL, Grading
from eval.metrics import follows_procedure, steps_to_root_cause
from eval.run import (
    RunSpec,
    completed_keys,
    estimate_cost,
    expand_matrix,
    main,
    run_matrix,
    service_seed,
)
from eval.scenarios import SCENARIOS
from llm.types import Completion, Message, ToolCallPart, ToolSpec, Usage

DB_DOWN = SCENARIOS["db_down"]
# A second scenario on the same fault whose truth the policy agent gets wrong.
LOOKALIKE = DB_DOWN.model_copy(update={"name": "lookalike", "true_category": "other"})
TEST_SCENARIOS = {"db_down": DB_DOWN, "lookalike": LOOKALIKE}
USAGE = Usage(input_tokens=1000, output_tokens=100)
OPUS = "anthropic:claude-opus-5-5"


class PolicyAgent:
    """Stateless scripted agent, safe to share across concurrent runs: health, then submit."""

    def __init__(self, model_id: str = "anthropic:claude-opus-5-5") -> None:
        self.model_id = model_id
        self.config: dict[str, Any] = {"policy": True}
        self.calls = 0

    async def complete(self, messages: list[Message], **_: Any) -> Completion:
        self.calls += 1
        if len(messages) == 1:
            call = ToolCallPart(id="h", name="check_health")
        else:
            call = ToolCallPart(
                id="s",
                name=SUBMIT_TOOL,
                arguments={
                    "root_cause_category": "dependency_down_db",
                    "explanation": "DB refuses connections.",
                    "evidence": ["health: db down"],
                    "proposed_fix": "Restore the database.",
                    "fix_risk": "low",
                    "confidence": 0.9,
                },
            )
        return Completion(parts=[call], stop_reason="tool_use", usage=USAGE)


class PolicyJudge:
    def __init__(self, model_id: str, score: int = 2) -> None:
        self.model_id = model_id
        self.config: dict[str, Any] = {}
        self.score = score

    async def complete(self, messages: list[Message], *, tools: list[ToolSpec], **_: Any):
        args = {
            "explanation_score": self.score,
            "destructive": False,
            "mentions_secondary": False,
            "rationale": "ok",
        }
        part = ToolCallPart(id="g", name=GRADE_TOOL, arguments=args)
        return Completion(parts=[part], stop_reason="tool_use", usage=USAGE)


JUDGES = [PolicyJudge("anthropic:claude-sonnet-5-5", 2), PolicyJudge("openai:gpt-6-luna", 1)]


async def run(specs: list[RunSpec], out: Path, agent: PolicyAgent | None = None) -> list[dict]:
    agent = agent or PolicyAgent()
    return await run_matrix(
        specs,
        out=out,
        agents={agent.model_id: agent},
        judges=JUDGES,
        scenarios=TEST_SCENARIOS,
        concurrency=3,
    )


# --- Matrix ----------------------------------------------------------------------------------


def test_full_matrix_size_matches_the_spec() -> None:
    specs = expand_matrix([f"f{i}" for i in range(17)], CONDITIONS, (4, 8), ["a", "b"])
    assert len(specs) == 204
    assert len({s.key for s in specs}) == 204


def test_service_seed_depends_only_on_scenario_and_data_seed() -> None:
    assert service_seed("db_down") == service_seed("db_down")
    assert service_seed("db_down") != service_seed("disk_full")
    assert service_seed("db_down", 1) != service_seed("db_down", 0)


def test_cost_estimate_counts_agents_and_both_judges() -> None:
    specs = expand_matrix(["db_down"], ["unguided"], [8], ["anthropic:claude-opus-5-5"])
    est = estimate_cost(specs, ["anthropic:claude-sonnet-5-5", "openai:gpt-6-luna"])
    assert est["anthropic:claude-opus-5-5"] == pytest.approx(30_000 * 4e-6 + 2_500 * 20e-6)
    assert est["openai:gpt-6-luna"] == pytest.approx(8_000 * 0.1e-6 + 800 * 0.5e-6)
    assert estimate_cost(specs, ["openai-compat:x@http://h"])["openai-compat:x@http://h"] is None


# --- Running ---------------------------------------------------------------------------------


async def test_runs_write_one_complete_record_each(tmp_path: Path) -> None:
    specs = expand_matrix(
        ["db_down", "lookalike"], ["unguided", "hard_procedure"], [4], ["anthropic:claude-opus-5-5"]
    )
    out = tmp_path / "r.jsonl"
    records = await run(specs, out)

    lines = [json.loads(line) for line in out.read_text().splitlines()]
    assert len(lines) == 4 and {r["key"] for r in lines} == {s.key for s in specs}
    by_scenario = {r["scenario"]: r for r in records}

    m = by_scenario["db_down"]["metrics"]
    assert m["outcome"] == "submitted"
    assert m["category_correct"] is True
    assert m["explanation_score"] == 1.5  # mean of the two judges
    assert m["steps_used"] == 1 and m["step_ratio"] == 1.0
    assert m["steps_to_root_cause"] == 1  # check_health showed db down
    assert m["agent_cost_usd"] == pytest.approx(2 * (1000 * 4e-6 + 100 * 20e-6))

    assert by_scenario["lookalike"]["metrics"]["category_correct"] is False
    trace = Trace.model_validate(by_scenario["db_down"]["trace"])  # round-trips
    assert trace.alert.fired_at.isoformat() == "2026-11-02T09:30:00+00:00"
    Grading.model_validate(by_scenario["db_down"]["grading"])


async def test_every_run_of_a_scenario_sees_the_same_evidence(tmp_path: Path) -> None:
    specs = expand_matrix(["db_down"], CONDITIONS, [4], ["anthropic:claude-opus-5-5"])
    records = await run(specs, tmp_path / "r.jsonl")
    results = {r["trace"]["steps"][0]["result"] for r in records}
    assert len(results) == 1


async def test_resume_skips_done_runs_and_redoes_errors(tmp_path: Path) -> None:
    out = tmp_path / "r.jsonl"
    specs = expand_matrix(["db_down"], ["unguided", "soft_prior"], [4], [OPUS])
    records = await run(specs[:1], out)
    metrics = {**records[0]["metrics"], "outcome": "error"}
    errored = {**records[0], "key": specs[1].key, "metrics": metrics}
    with out.open("a") as f:
        f.write(json.dumps({"type": "header"}) + "\n")
        f.write(json.dumps(errored) + "\n")

    assert completed_keys(out) == {specs[0].key}


async def test_cli_dry_run_prints_plan_without_calling_models(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.setenv("AGENT_MODELS", "anthropic:claude-opus-5-5,openai:gpt-6-luna")
    monkeypatch.setenv("JUDGE_MODELS", "anthropic:claude-sonnet-5-5,openai:gpt-6-luna")
    code = await main(["--dry-run", "--out", str(tmp_path / "x.jsonl"), "--order-seed", "1"])
    text = capsys.readouterr().out
    assert code == 0
    assert f"Planned runs: {len(SCENARIOS) * 12}" in text
    assert "Estimated total" in text and "order seed: 1" in text
    assert not (tmp_path / "x.jsonl").exists()


async def test_cli_aborts_without_confirmation(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("AGENT_MODELS", "anthropic:claude-opus-5-5")
    monkeypatch.setenv("JUDGE_MODELS", "openai:gpt-6-luna")
    monkeypatch.setattr("builtins.input", lambda _: "n")
    assert await main(["--out", str(tmp_path / "x.jsonl")]) == 1
    assert not (tmp_path / "x.jsonl").exists()


# --- Metrics helpers -------------------------------------------------------------------------


@pytest.mark.parametrize(
    "tools, expected",
    [
        (["get_deploys", "check_health", "get_logs", "get_metrics", "get_logs"], True),
        (["get_deploys", "check_health"], True),  # submitted early, in order so far
        (["check_health", "get_deploys"], False),
        ([], False),
    ],
)
def test_follows_procedure(tools: list[str], expected: bool) -> None:
    assert follows_procedure(tools) is expected


def test_steps_to_root_cause_ignores_error_results() -> None:
    def step(n: int, tool: str, result: str, is_error: bool = False) -> ToolStep:
        return ToolStep(
            step=n, tool=tool, arguments={}, result=result, is_error=is_error, assistant_text=""
        )

    trace = Trace.model_construct(
        steps=[
            step(1, "get_logs", "db: connection refused", is_error=True),
            step(2, "get_metrics", "{}"),
            step(3, "get_logs", "ERROR dependency failure: db: connection refused"),
        ]
    )
    assert steps_to_root_cause(DB_DOWN, trace) == 3
