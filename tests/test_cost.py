"""Tests for estimating a request's cost from its token usage."""

import math

import pytest
from pydantic import ValidationError

from inferx.cost import Pricing, format_cost_usd
from inferx.schemas import Usage


def usage(prompt_tokens: int, completion_tokens: int) -> Usage:
    return Usage(
        prompt_tokens=prompt_tokens,
        completion_tokens=completion_tokens,
        total_tokens=prompt_tokens + completion_tokens,
    )


def test_input_and_output_tokens_use_their_own_prices() -> None:
    pricing = Pricing(usd_per_million_input_tokens=1.0, usd_per_million_output_tokens=4.0)

    # 1,000 input tokens at $1 per million, plus 500 output tokens at $4 per million.
    assert pricing.cost_usd(usage(1_000, 500)) == pytest.approx(0.001 + 0.002)


def test_one_million_tokens_cost_the_listed_price() -> None:
    pricing = Pricing(usd_per_million_input_tokens=0.15, usd_per_million_output_tokens=0.60)

    assert pricing.cost_usd(usage(1_000_000, 0)) == pytest.approx(0.15)
    assert pricing.cost_usd(usage(0, 1_000_000)) == pytest.approx(0.60)


def test_zero_tokens_cost_nothing() -> None:
    pricing = Pricing(usd_per_million_input_tokens=1.0, usd_per_million_output_tokens=4.0)

    assert pricing.cost_usd(usage(0, 0)) == 0.0


def test_free_backend_costs_nothing() -> None:
    pricing = Pricing(usd_per_million_input_tokens=0.0, usd_per_million_output_tokens=0.0)

    assert pricing.cost_usd(usage(1_234, 567)) == 0.0


@pytest.mark.parametrize("bad_price", [-0.01, math.inf, math.nan])
def test_rejects_invalid_input_price(bad_price: float) -> None:
    with pytest.raises(ValueError):
        Pricing(usd_per_million_input_tokens=bad_price, usd_per_million_output_tokens=1.0)


@pytest.mark.parametrize("bad_price", [-0.01, math.inf, math.nan])
def test_rejects_invalid_output_price(bad_price: float) -> None:
    with pytest.raises(ValueError):
        Pricing(usd_per_million_input_tokens=1.0, usd_per_million_output_tokens=bad_price)


def test_formats_small_costs_without_scientific_notation() -> None:
    assert format_cost_usd(0.0000375) == "0.0000375000"


def test_formats_zero_cost() -> None:
    assert format_cost_usd(0.0) == "0.0000000000"


def test_usage_rejects_negative_token_counts() -> None:
    with pytest.raises(ValidationError):
        Usage(prompt_tokens=-1, completion_tokens=0, total_tokens=0)
