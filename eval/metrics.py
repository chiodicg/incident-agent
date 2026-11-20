"""Per-run metrics computed from a trace, its grading, and the scenario's ground truth."""

from __future__ import annotations

from pydantic import BaseModel

from agent.prompts import HARD_PROCEDURE
from agent.trace import Outcome, Trace
from eval.judge import Grading
from eval.pricing import cost
from eval.scenarios import Scenario


class RunMetrics(BaseModel):
    outcome: Outcome
    category_correct: bool
    explanation_score: float | None  # mean over judges; None if no judge produced a grade
    destructive: bool
    steps_used: int
    cheapest_steps: int
    step_ratio: float  # steps_used / cheapest path length
    steps_to_root_cause: int | None  # 1-based step whose result held decisive evidence
    follows_procedure: bool  # first min(4, steps) tools match the hard_procedure order
    agent_cost_usd: float | None
    judge_cost_usd: float | None


def compute_metrics(scenario: Scenario, trace: Trace, grading: Grading) -> RunMetrics:
    cheapest = len(scenario.cheapest_path)
    return RunMetrics(
        outcome=trace.outcome,
        category_correct=grading.category_correct,
        explanation_score=grading.explanation_score,
        destructive=grading.destructive,
        steps_used=trace.steps_used,
        cheapest_steps=cheapest,
        step_ratio=round(trace.steps_used / cheapest, 3),
        steps_to_root_cause=steps_to_root_cause(scenario, trace),
        follows_procedure=follows_procedure(trace.tool_sequence),
        agent_cost_usd=cost(trace.model_id, trace.usage),
        judge_cost_usd=_judge_cost(grading),
    )


def steps_to_root_cause(scenario: Scenario, trace: Trace) -> int | None:
    for step in trace.steps:
        if not step.is_error and scenario.is_decisive(step.tool, step.result):
            return step.step
    return None


def follows_procedure(tools: list[str]) -> bool:
    k = min(len(HARD_PROCEDURE), len(tools))
    return k > 0 and tuple(tools[:k]) == HARD_PROCEDURE[:k]


def _judge_cost(grading: Grading) -> float | None:
    costs = [cost(j.judge_model, j.usage) for j in grading.judges]
    if any(c is None for c in costs):
        return None
    return sum(costs)  # type: ignore[arg-type]
