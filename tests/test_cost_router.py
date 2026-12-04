"""Tests for the cost-aware router.

Token estimates are characters / 4, rounded up, so "x" * 4000 is 1,000
prompt tokens.
"""

import pytest

from inferx.cost import Pricing
from inferx.router import (
    CostCandidate,
    CostRouter,
    UnknownModelError,
    estimate_prompt_tokens,
)
from inferx.schemas import ChatCompletionRequest, ChatMessage


def candidate(
    name: str,
    input_price: float = 1.0,
    output_price: float = 1.0,
    context: int = 100_000,
) -> CostCandidate:
    return CostCandidate(
        name=name,
        pricing=Pricing(
            usd_per_million_input_tokens=input_price,
            usd_per_million_output_tokens=output_price,
        ),
        max_context_tokens=context,
    )


def make_request(
    content: str = "hi", model: str = "auto", max_tokens: int | None = None
) -> ChatCompletionRequest:
    return ChatCompletionRequest(
        model=model,
        messages=[ChatMessage(role="user", content=content)],
        max_tokens=max_tokens,
    )


def make_router(
    *candidates: CostCandidate,
    default_output_tokens: int = 100,
    extra_backends: tuple[str, ...] = (),
) -> CostRouter:
    available = {c.name for c in candidates} | set(extra_backends)
    return CostRouter(
        candidates,
        available_backends=available,
        default_output_tokens=default_output_tokens,
    )


def test_picks_the_cheapest_backend_whatever_the_order() -> None:
    router = make_router(
        candidate("pricey", input_price=2.5, output_price=10.0),
        candidate("cheap", input_price=0.15, output_price=0.6),
    )

    decision = router.route(make_request())

    assert decision.backend == "cheap"
    assert decision.reason == "cheapest_fit"
    assert decision.fallbacks == ("pricey",)


def test_skips_backends_too_small_for_the_prompt() -> None:
    router = make_router(
        candidate("cheap", input_price=0.15, output_price=0.6, context=1_000),
        candidate("pricey", input_price=2.5, output_price=10.0, context=100_000),
    )

    # 2,000 prompt tokens plus 100 output tokens don't fit in 1,000.
    decision = router.route(make_request("x" * 8_000))

    assert decision.backend == "pricey"
    assert decision.fallbacks == ()


def test_max_tokens_counts_toward_the_context_window() -> None:
    router = make_router(
        candidate("cheap", input_price=0.15, output_price=0.6, context=1_000),
        candidate("pricey", input_price=2.5, output_price=10.0),
    )

    # "hi" is 1 token. 1 + 999 fits exactly; 1 + 1,000 is one token too many.
    assert router.route(make_request(max_tokens=999)).backend == "cheap"
    assert router.route(make_request(max_tokens=1_000)).backend == "pricey"


def test_default_output_tokens_apply_without_max_tokens() -> None:
    router = make_router(
        candidate("cheap", input_price=0.15, output_price=0.6, context=1_000),
        candidate("pricey", input_price=2.5, output_price=10.0),
        default_output_tokens=1_000,
    )

    assert router.route(make_request()).backend == "pricey"


def test_compares_input_and_output_prices_separately() -> None:
    router = make_router(
        candidate("cheap_input", input_price=0.1, output_price=10.0),
        candidate("flat", input_price=1.0, output_price=1.0),
    )

    # Long prompt, short reply: 1,000 in + 10 out.
    # cheap_input: 1,000 * 0.1 + 10 * 10 = 200, flat: 1,000 + 10 = 1,010.
    long_prompt = make_request("x" * 4_000, max_tokens=10)
    assert router.route(long_prompt).backend == "cheap_input"

    # Short prompt, long reply: 10 in + 1,000 out.
    # cheap_input: 10 * 0.1 + 1,000 * 10 = 10,001, flat: 10 + 1,000 = 1,010.
    long_reply = make_request("x" * 40, max_tokens=1_000)
    assert router.route(long_reply).backend == "flat"


def test_equal_costs_keep_the_configured_order() -> None:
    router = make_router(candidate("first"), candidate("second"))

    decision = router.route(make_request())

    assert decision.backend == "first"
    assert decision.fallbacks == ("second",)


def test_routes_to_the_largest_context_when_nothing_fits() -> None:
    router = make_router(
        candidate("small", context=500),
        candidate("big", context=2_000),
    )

    # 10,000 estimated tokens fit nowhere. The estimate could be wrong, so
    # the request still goes out, to the backend most likely to accept it.
    decision = router.route(make_request("x" * 40_000))

    assert decision.backend == "big"
    assert decision.reason == "largest_context"
    assert decision.fallbacks == ()


def test_named_backend_skips_cost_routing() -> None:
    router = make_router(candidate("cheap"), extra_backends=("broken",))

    decision = router.route(make_request(model="broken"))

    assert decision.backend == "broken"
    assert decision.reason == "requested"
    assert decision.fallbacks == ()


def test_unknown_model_is_rejected() -> None:
    router = make_router(candidate("cheap"))

    with pytest.raises(UnknownModelError):
        router.route(make_request(model="typo"))


@pytest.mark.parametrize(("content", "expected"), [("", 0), ("abcd", 1), ("abcde", 2)])
def test_estimates_prompt_tokens_rounding_up(content: str, expected: int) -> None:
    assert estimate_prompt_tokens(make_request(content)) == expected


def test_estimate_counts_every_message() -> None:
    request = ChatCompletionRequest(
        model="auto",
        messages=[
            ChatMessage(role="system", content="abcd"),
            ChatMessage(role="user", content="abcd"),
        ],
    )

    assert estimate_prompt_tokens(request) == 2


def test_rejects_no_candidates() -> None:
    with pytest.raises(ValueError, match="at least one"):
        CostRouter([], available_backends={"a"})


def test_rejects_duplicate_candidates() -> None:
    with pytest.raises(ValueError, match="twice"):
        CostRouter([candidate("a"), candidate("a")], available_backends={"a"})


def test_rejects_unknown_candidate_backend() -> None:
    with pytest.raises(ValueError, match="unknown backends"):
        CostRouter([candidate("typo")], available_backends={"a"})


def test_rejects_non_positive_default_output_tokens() -> None:
    with pytest.raises(ValueError, match="default_output_tokens"):
        CostRouter([candidate("a")], available_backends={"a"}, default_output_tokens=0)


def test_rejects_non_positive_context_window() -> None:
    with pytest.raises(ValueError, match="max_context_tokens"):
        CostRouter([candidate("a", context=0)], available_backends={"a"})
