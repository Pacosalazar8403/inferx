"""Estimate what a request cost, from its token usage and the backend's prices.

Prices are in US dollars per million tokens, the unit most providers publish,
with separate prices for input (prompt) and output (completion) tokens, since
output tokens usually cost several times more.

These are estimates for monitoring and routing, not billing. They use the
token counts the backend reports and the prices in the config file, so floats
are precise enough: their rounding error is far smaller than any real price.
"""

import math
from dataclasses import dataclass

from inferx.schemas import Usage

TOKENS_PER_MILLION = 1_000_000


@dataclass(frozen=True)
class Pricing:
    """One backend's prices, in US dollars per million tokens."""

    usd_per_million_input_tokens: float
    usd_per_million_output_tokens: float

    def __post_init__(self) -> None:
        for price in (self.usd_per_million_input_tokens, self.usd_per_million_output_tokens):
            if not math.isfinite(price) or price < 0:
                raise ValueError("prices must be finite and cannot be negative")

    def cost_usd(self, usage: Usage) -> float:
        """The cost of one response, in US dollars."""
        input_cost = usage.prompt_tokens * self.usd_per_million_input_tokens
        output_cost = usage.completion_tokens * self.usd_per_million_output_tokens
        return (input_cost + output_cost) / TOKENS_PER_MILLION


def format_cost_usd(cost: float) -> str:
    """A cost as a plain decimal string, like "0.0000375000".

    Fixed-point instead of Python's default formatting, which writes very
    small numbers in scientific notation ("3.75e-05").
    """
    return f"{cost:.10f}"
