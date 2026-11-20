"""Price table (USD per million tokens) and cost estimates. Update when prices change.

Sources, checked 2026-11-20:
- Claude Opus 5.5 / Sonnet 5.5: Anthropic model docs (claude-api skill, shared/models.md).
  Cache writes are the 5-minute TTL rate (1.25x input).
- GPT-6-Luna: third-party trackers (modelpricing.ai, techjacksolutions.com), not OpenAI's
  pricing page. Verify at openai.com/api/pricing before budgeting a large run.
"""

from __future__ import annotations

from pydantic import BaseModel

from llm.types import Usage


class Price(BaseModel):
    input: float
    output: float
    cache_read: float
    cache_write: float

    def cost(self, usage: Usage) -> float:
        return (
            usage.input_tokens * self.input
            + usage.output_tokens * self.output
            + usage.cache_read_tokens * self.cache_read
            + usage.cache_write_tokens * self.cache_write
        ) / 1_000_000


PRICES: dict[str, Price] = {
    "anthropic:claude-opus-5-5": Price(input=4, output=20, cache_read=0.20, cache_write=5),
    "anthropic:claude-sonnet-5-5": Price(input=2, output=10, cache_read=0.20, cache_write=2.50),
    "openai:gpt-6-luna": Price(input=0.10, output=0.50, cache_read=0.01, cache_write=0.125),
}

# Rough tokens per agent run (whole conversation) and per judge call, for the estimate shown
# before a run. Measured on db_down (2026-11-18): budget 8 used ~19k input / 1k output in 4
# steps. These assume every step is used and nothing is cached, so they over-estimate.
AGENT_RUN_TOKENS: dict[int, Usage] = {
    4: Usage(input_tokens=15_000, output_tokens=1_500),
    8: Usage(input_tokens=30_000, output_tokens=2_500),
}
JUDGE_CALL_TOKENS = Usage(input_tokens=8_000, output_tokens=800)


def cost(model_id: str, usage: Usage) -> float | None:
    """Actual cost of `usage`, or None for a model without a known price."""
    price = PRICES.get(model_id)
    return price.cost(usage) if price else None


def estimate_agent_run(model_id: str, budget: int) -> float | None:
    tokens = AGENT_RUN_TOKENS.get(budget) or Usage(
        input_tokens=4_000 * budget, output_tokens=300 * budget
    )
    return cost(model_id, tokens)


def estimate_judge_call(model_id: str) -> float | None:
    return cost(model_id, JUDGE_CALL_TOKENS)
