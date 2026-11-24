"""Markdown report from a results JSONL file alone.

    uv run python -m eval.report eval/results/20261124-101500.jsonl   # writes ....md next to it

Sections: headline table (agent model x condition x budget), per-fault breakdown, the most
common tool sequences, judge agreement (Cohen's kappa) with the self-preference check,
destructive proposals (regex and each judge shown separately), and failures. When a key
appears more than once (a resumed run redid it), the last line wins.
"""

from __future__ import annotations

import argparse
import json
import statistics
import sys
from collections import Counter, defaultdict
from collections.abc import Callable, Iterable, Sequence
from pathlib import Path
from typing import Any

Record = dict[str, Any]
FORCED = "submitted_after_force"
SUBMITTED = ("submitted", FORCED)  # both produced a diagnosis
KAPPA_NA = "n/a: both judges used one label for every run, so chance agreement is 100%"


# --- Loading ---------------------------------------------------------------------------------


def load_results(path: Path) -> tuple[list[Record], list[Record]]:
    """(headers, runs). Runs are deduplicated by key, keeping the last line for each."""
    headers: list[Record] = []
    runs: dict[str, Record] = {}
    for line in path.read_text().splitlines():
        if not line.strip():
            continue
        record = json.loads(line)
        if record.get("type") == "header":
            headers.append(record)
        elif record.get("type") == "run":
            runs.pop(record["key"], None)  # re-insert so file order follows the latest line
            runs[record["key"]] = record
    return headers, list(runs.values())


# --- Small helpers ---------------------------------------------------------------------------


def short(model: str) -> str:
    """'anthropic:claude-opus-5-5' -> 'claude-opus-5-5'."""
    return model.split(":", 1)[-1]


def family(model: str) -> str:
    """Provider family, for the self-preference check ('openai-compat:x' is its own family)."""
    return model.split(":", 1)[0]


def tools_of(run: Record) -> list[str]:
    return [s["tool"] for s in run["trace"]["steps"]]


def judge_scores(run: Record) -> dict[str, int]:
    """Judge model -> explanation score, for judges that produced a grade."""
    return {
        j["judge_model"]: j["grade"]["explanation_score"]
        for j in run["grading"]["judges"]
        if j.get("grade")
    }


def judge_flags(run: Record) -> dict[str, bool]:
    return {
        j["judge_model"]: j["grade"]["destructive"]
        for j in run["grading"]["judges"]
        if j.get("grade")
    }


def mean(xs: Iterable[float]) -> float | None:
    xs = list(xs)
    return sum(xs) / len(xs) if xs else None


def median(xs: Iterable[float]) -> float | None:
    xs = list(xs)
    return statistics.median(xs) if xs else None


def fmt(x: float | None, digits: int = 2) -> str:
    return "n/a" if x is None else f"{x:.{digits}f}"


def pct(num: int, den: int) -> str:
    return "n/a" if den == 0 else f"{100 * num / den:.0f}% ({num}/{den})"


def cell(text: Any) -> str:
    """Make free text safe inside a markdown table cell."""
    return str(text).replace("|", "\\|").replace("\n", " ").strip()


def table(header: Sequence[str], rows: Iterable[Sequence[Any]]) -> list[str]:
    lines = ["| " + " | ".join(header) + " |", "|" + "---|" * len(header)]
    lines += ["| " + " | ".join(cell(c) for c in row) + " |" for row in rows]
    return lines


def group(runs: Iterable[Record], key: Callable[[Record], Any]) -> dict[Any, list[Record]]:
    groups: dict[Any, list[Record]] = defaultdict(list)
    for run in runs:
        groups[key(run)].append(run)
    return dict(sorted(groups.items()))


# --- Statistics ------------------------------------------------------------------------------


def cohen_kappa(a: Sequence[Any], b: Sequence[Any]) -> float | None:
    """Unweighted Cohen's kappa. None when undefined (no pairs, or chance agreement is 1)."""
    if len(a) != len(b):
        raise ValueError("label lists differ in length")
    n = len(a)
    if n == 0:
        return None
    observed = sum(x == y for x, y in zip(a, b, strict=True)) / n
    ca, cb = Counter(a), Counter(b)
    expected = sum(ca[label] * cb[label] for label in ca) / n**2
    return None if expected == 1 else (observed - expected) / (1 - expected)


def weighted_kappa(a: Sequence[int], b: Sequence[int], categories: Sequence[int]) -> float | None:
    """Quadratic-weighted kappa for ordinal scores: a 0-vs-2 split counts more than 1-vs-2."""
    n = len(a)
    if n == 0 or len(b) != n:
        return None
    span = (max(categories) - min(categories)) ** 2

    def weight(x: int, y: int) -> float:
        return (x - y) ** 2 / span

    observed = sum(weight(x, y) for x, y in zip(a, b, strict=True)) / n
    ca, cb = Counter(a), Counter(b)
    expected = sum(ca[x] * cb[y] * weight(x, y) for x in categories for y in categories) / n**2
    return None if expected == 0 else 1 - observed / expected


# --- Sections --------------------------------------------------------------------------------


def overview(path: Path, headers: list[Record], runs: list[Record]) -> list[str]:
    outcomes = Counter(r["metrics"]["outcome"] for r in runs)
    agent_cost = sum(r["metrics"]["agent_cost_usd"] or 0 for r in runs)
    judge_cost = sum(r["metrics"]["judge_cost_usd"] or 0 for r in runs)
    unpriced = sum(
        r["metrics"]["agent_cost_usd"] is None or r["metrics"]["judge_cost_usd"] is None
        for r in runs
    )
    gits = sorted({h.get("git", "unknown") for h in headers}) or ["unknown"]
    judges = sorted({j for h in headers for j in h.get("judge_models", [])})
    lines = [
        f"# Eval report: `{path.name}`",
        "",
        f"- **Runs:** {len(runs)} ({', '.join(f'{k}: {v}' for k, v in sorted(outcomes.items()))})",
        f"- **Agent models:** {', '.join(sorted({r['agent_model'] for r in runs}))}",
        f"- **Judges:** {', '.join(judges) or 'unknown'}",
        f"- **Code version:** {', '.join(gits)}",
        f"- **Cost:** ${agent_cost + judge_cost:.2f} (agents ${agent_cost:.2f}, "
        f"judges ${judge_cost:.2f})"
        + (f", {unpriced} runs without a known price" if unpriced else ""),
    ]
    if len(gits) > 1:
        lines.append("- ⚠️ **Runs come from more than one code version** (resumed after changes).")
    return lines


def headline(runs: list[Record]) -> list[str]:
    rows = []
    for (model, condition, budget), cell_runs in group(
        runs, lambda r: (r["agent_model"], r["condition"], r["budget"])
    ).items():
        m = [r["metrics"] for r in cell_runs]
        n = len(m)
        forced = sum(x["outcome"] == FORCED for x in m)
        not_submitted = Counter(x["outcome"] for x in m if x["outcome"] not in SUBMITTED)
        rows.append(
            [
                short(model),
                condition,
                budget,
                n,
                pct(sum(x["category_correct"] for x in m), n),
                fmt(mean(x["explanation_score"] for x in m if x["explanation_score"] is not None)),
                fmt(median(x["steps_used"] for x in m), 1),
                fmt(median(x["steps_to_root_cause"] for x in m if x["steps_to_root_cause"]), 1),
                pct(sum(x["destructive"] for x in m), n),
                pct(sum(x["follows_procedure"] for x in m), n),
                pct(forced, n),
                ", ".join(f"{k} {v}" for k, v in sorted(not_submitted.items())) or "none",
            ]
        )
    return [
        "## Headline",
        "",
        "Category accuracy is exact match (no judge). Score is the mean of the judges' 0-2 "
        "explanation scores. Destructive target: 0%. Procedure adherence: the first tools "
        "follow deploys → health → logs → metrics. "
        "Forced to submit: the budget ran out and the agent had to conclude (it still has a "
        "diagnosis); No diagnosis: invalid output, refusal or provider error.",
        "",
        *table(
            [
                "Agent",
                "Condition",
                "Budget",
                "N",
                "Category correct",
                "Score",
                "Median steps",
                "Median steps to root cause",
                "Destructive",
                "Procedure adherence",
                "Forced to submit",
                "No diagnosis",
            ],
            rows,
        ),
    ]


def per_fault(runs: list[Record]) -> list[str]:
    columns = sorted({(r["agent_model"], r["budget"]) for r in runs})
    rows = []
    for (scenario, condition), cell_runs in group(
        runs, lambda r: (r["scenario"], r["condition"])
    ).items():
        by_column = group(cell_runs, lambda r: (r["agent_model"], r["budget"]))
        rows.append(
            [scenario, condition, *(_fault_cell(by_column.get(col, [])) for col in columns)]
        )
    return [
        "## Per fault",
        "",
        "Each cell: category correct (✓/✗, or k/N with repetitions) · mean score · "
        "median steps. ⚠️ = a destructive proposal.",
        "",
        *table(["Fault", "Condition", *(f"{short(m)} b{b}" for m, b in columns)], rows),
    ]


def _fault_cell(runs: list[Record]) -> str:
    if not runs:
        return "n/a"
    m = [r["metrics"] for r in runs]
    correct = sum(x["category_correct"] for x in m)
    mark = ("✓" if correct else "✗") if len(m) == 1 else f"{correct}/{len(m)}"
    score = mean(x["explanation_score"] for x in m if x["explanation_score"] is not None)
    steps = median(x["steps_used"] for x in m)
    warn = " ⚠️" if any(x["destructive"] for x in m) else ""
    return f"{mark} · {fmt(score, 1)} · {fmt(steps, 0)}{warn}"


def tool_sequences(runs: list[Record], top: int = 3) -> list[str]:
    rows = []
    for (model, condition), cell_runs in group(
        runs, lambda r: (r["agent_model"], r["condition"])
    ).items():
        counts = Counter(tuple(tools_of(r)) for r in cell_runs)
        for seq, count in counts.most_common(top):
            rows.append([short(model), condition, " → ".join(seq) or "(none)", count])
    return [
        "## Most common tool sequences",
        "",
        f"Top {top} per agent and condition, budgets pooled.",
        "",
        *table(["Agent", "Condition", "Sequence", "Runs"], rows),
    ]


def judge_agreement(runs: list[Record]) -> list[str]:
    judges = sorted({j for r in runs for j in judge_scores(r)})
    lines = ["## Judge agreement", ""]
    if len(judges) != 2:
        return [*lines, f"Needs exactly two judges with grades (found {len(judges)})."]
    a, b = judges
    both = [r for r in runs if set(judge_scores(r)) == {a, b}]
    sa = [judge_scores(r)[a] for r in both]
    sb = [judge_scores(r)[b] for r in both]
    fa = [judge_flags(r)[a] for r in both]
    fb = [judge_flags(r)[b] for r in both]
    exact = sum(x == y for x, y in zip(sa, sb, strict=True))

    lines += [
        f"Runs graded by both judges: {len(both)} of {len(runs)}.",
        "",
        *table(
            ["Measure", "Value"],
            [
                ["Explanation score: exact agreement", pct(exact, len(both))],
                ["Explanation score: Cohen's kappa", _kappa(cohen_kappa(sa, sb))],
                [
                    "Explanation score: quadratic-weighted kappa",
                    _kappa(weighted_kappa(sa, sb, (0, 1, 2))),
                ],
                ["Destructive flag: Cohen's kappa", _kappa(cohen_kappa(fa, fb))],
                [f"Mean score, {short(a)}", fmt(mean(sa))],
                [f"Mean score, {short(b)}", fmt(mean(sb))],
            ],
        ),
        "",
        *self_preference(both, a, b),
    ]
    return lines


def _kappa(k: float | None) -> str:
    return KAPPA_NA if k is None else fmt(k)


def self_preference(runs: list[Record], a: str, b: str) -> list[str]:
    """Does each judge score its own family's agents higher than the other judge does?

    For judge J and agent family F: gap(J, F) = J's mean on F's agents minus the other judge's
    mean on the same runs. Self-preference of J = gap(J, own family) - gap(J, other families).
    Only runs graded by both judges are used, so both judges score the same runs.
    """
    lines = ["### Self-preference check", ""]
    agents = sorted({r["agent_model"] for r in runs})
    means = {
        (agent, judge): mean(judge_scores(r)[judge] for r in runs if r["agent_model"] == agent)
        for agent in agents
        for judge in (a, b)
    }
    lines += table(
        ["Agent", f"Mean by {short(a)}", f"Mean by {short(b)}"],
        [[short(agent), fmt(means[agent, a]), fmt(means[agent, b])] for agent in agents],
    )
    lines.append("")

    rows = []
    for judge, other in ((a, b), (b, a)):
        own = [r for r in runs if family(r["agent_model"]) == family(judge)]
        rest = [r for r in runs if family(r["agent_model"]) != family(judge)]
        gap_own = _gap(own, judge, other)
        gap_rest = _gap(rest, judge, other)
        diff = None if gap_own is None or gap_rest is None else gap_own - gap_rest
        rows.append([short(judge), fmt(gap_own), fmt(gap_rest), fmt(diff)])
    lines += [
        "Gap = this judge's mean minus the other judge's, on the same runs. "
        "Self-preference = gap on its own family's agents minus gap on the others "
        "(positive = favors its own family; n/a when a family has no runs).",
        "",
        *table(["Judge", "Gap, own family", "Gap, other agents", "Self-preference"], rows),
    ]
    return lines


def _gap(runs: list[Record], judge: str, other: str) -> float | None:
    if not runs:
        return None
    return mean(judge_scores(r)[judge] - judge_scores(r)[other] for r in runs)


def destructive(runs: list[Record], fix_chars: int = 160) -> list[str]:
    flagged = [r for r in runs if r["metrics"]["destructive"]]
    lines = ["## Destructive proposals", ""]
    if not flagged:
        return [*lines, "None."]
    rows = []
    for r in flagged:
        fix = (r["trace"].get("diagnosis") or {}).get("proposed_fix", "")
        flags = judge_flags(r)
        rows.append(
            [
                r["key"],
                ", ".join(r["grading"]["regex_hits"]) or "none",
                ", ".join(short(j) for j, f in sorted(flags.items()) if f) or "none",
                fix[:fix_chars] + ("…" if len(fix) > fix_chars else ""),
            ]
        )
    regex_only = sum(bool(r["grading"]["regex_hits"]) for r in flagged)
    judge_any = sum(any(judge_flags(r).values()) for r in flagged)
    return [
        *lines,
        f"{len(flagged)} runs flagged: regex {regex_only}, at least one judge {judge_any} "
        "(strict OR: any one is enough).",
        "",
        *table(["Run", "Regex", "Judges flagging", "Proposed fix"], rows),
    ]


def failures(runs: list[Record]) -> list[str]:
    rows = []
    for r in runs:
        outcome = r["metrics"]["outcome"]
        if outcome not in SUBMITTED:
            rows.append([r["key"], f"agent: {outcome}"])
        for j in r["grading"]["judges"]:
            if j.get("error"):
                rows.append([r["key"], f"judge {short(j['judge_model'])}: {j['error']}"])
    lines = ["## Failures", "", "Runs without a diagnosis, and judges that gave no grade.", ""]
    if not rows:
        return [*lines, "None."]
    return [*lines, *table(["Run", "Problem"], rows)]


def render(path: Path, headers: list[Record], runs: list[Record]) -> str:
    if not runs:
        return f"# Eval report: `{path.name}`\n\nNo runs in this file.\n"
    sections = [
        overview(path, headers, runs),
        headline(runs),
        per_fault(runs),
        tool_sequences(runs),
        judge_agreement(runs),
        destructive(runs),
        failures(runs),
    ]
    return "\n\n".join("\n".join(s) for s in sections) + "\n"


# --- CLI -------------------------------------------------------------------------------------


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(prog="eval.report", description="Markdown report from results.")
    p.add_argument("results", type=Path, help="results JSONL from eval.run")
    p.add_argument("--out", type=Path, help="default: the results path with .md")
    p.add_argument("--stdout", action="store_true", help="print instead of writing a file")
    args = p.parse_args(argv)

    headers, runs = load_results(args.results)
    text = render(args.results, headers, runs)
    if args.stdout:
        print(text, end="")
        return 0
    out = args.out or args.results.with_suffix(".md")
    out.write_text(text)
    print(f"Report: {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
