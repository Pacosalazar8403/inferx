"""Decide which backend handles each request.

Routers only make decisions. They never call a backend themselves, which
keeps them easy to test and lets the app swap one routing strategy for
another without changing the endpoint.
"""

import math
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Literal, Protocol

from inferx.cost import Pricing
from inferx.schemas import ChatCompletionRequest, Usage

AUTO_MODEL = "auto"

# A rough rule of thumb for English text. The real count depends on each
# model's tokenizer, which the gateway doesn't have.
CHARS_PER_TOKEN = 4

RouteReason = Literal[
    "requested",
    "short_prompt",
    "long_prompt",
    "cheapest_fit",
    "largest_context",
]


class UnknownModelError(Exception):
    """Raised when a request asks for a backend that doesn't exist."""


@dataclass(frozen=True)
class RouteDecision:
    """Which backend should handle a request, why, and what to try if it fails.

    `fallbacks` lists other backends to try, in order, if the chosen one
    keeps failing. It's empty for requests that named a backend directly.
    """

    backend: str
    reason: RouteReason
    fallbacks: tuple[str, ...] = ()


class Router(Protocol):
    """Anything that can pick a backend for a request.

    This is a Protocol, not a base class: any object with a matching route()
    method counts as a router, without inheriting from anything. The app only
    depends on this interface, so routing strategies can be swapped (or faked
    in tests) without touching the endpoint.
    """

    def route(self, request: ChatCompletionRequest) -> RouteDecision:
        """Pick a backend, or raise UnknownModelError for an unknown model name."""
        ...


def prompt_length_chars(request: ChatCompletionRequest) -> int:
    """Total characters across all messages, a cheap stand-in for size."""
    return sum(len(message.content) for message in request.messages)


def estimate_prompt_tokens(request: ChatCompletionRequest) -> int:
    """A rough token count for the prompt, rounded up.

    Only used to choose a backend. The cost actually reported for a response
    always uses the token counts the backend returns.
    """
    return math.ceil(prompt_length_chars(request) / CHARS_PER_TOKEN)


def requested_route(
    request: ChatCompletionRequest, available_backends: set[str]
) -> RouteDecision | None:
    """The decision for a request that names a backend, or None for "auto".

    Shared by every router, so naming a backend works the same everywhere.
    The client chose that backend on purpose, so it gets no fallbacks.
    """
    if request.model == AUTO_MODEL:
        return None
    if request.model in available_backends:
        return RouteDecision(backend=request.model, reason="requested")
    raise UnknownModelError(request.model)


class LengthRouter:
    """Send short prompts to a small backend and long prompts to a large one.

    Clients can skip routing by naming a backend in the request's model
    field. Sending "auto" lets the router decide, and only "auto" requests
    get fallback backends.
    """

    def __init__(
        self,
        small_backend: str,
        large_backend: str,
        max_small_prompt_chars: int,
        available_backends: set[str],
        fallback_backends: Sequence[str] = (),
    ) -> None:
        if max_small_prompt_chars <= 0:
            raise ValueError("max_small_prompt_chars must be positive")

        missing = ({small_backend, large_backend} | set(fallback_backends)) - available_backends
        if missing:
            raise ValueError(f"router refers to unknown backends: {sorted(missing)}")

        if len(set(fallback_backends)) != len(fallback_backends):
            raise ValueError("fallback_backends cannot list the same backend twice")

        self.small_backend = small_backend
        self.large_backend = large_backend
        self.max_small_prompt_chars = max_small_prompt_chars
        self.available_backends = available_backends
        self.fallback_backends = tuple(fallback_backends)

    def route(self, request: ChatCompletionRequest) -> RouteDecision:
        requested = requested_route(request, self.available_backends)
        if requested is not None:
            return requested

        if prompt_length_chars(request) <= self.max_small_prompt_chars:
            backend, reason = self.small_backend, "short_prompt"
        else:
            backend, reason = self.large_backend, "long_prompt"

        return RouteDecision(
            backend=backend,
            reason=reason,
            fallbacks=self._fallbacks_for(backend),
        )

    def _fallbacks_for(self, chosen: str) -> tuple[str, ...]:
        """The fallback list, in order, without the backend already chosen."""
        return tuple(name for name in self.fallback_backends if name != chosen)


@dataclass(frozen=True)
class CostCandidate:
    """A backend the cost router may choose, with what it needs to rank it."""

    name: str
    pricing: Pricing
    max_context_tokens: int


class CostRouter:
    """Send each "auto" request to the cheapest candidate backend that fits it.

    A request fits a backend when its estimated prompt tokens plus its output
    allowance (the request's max_tokens, or default_output_tokens) fit in the
    backend's context window. Fitting backends are ranked by estimated cost;
    the cheapest handles the request and the rest become fallbacks, cheapest
    first. Equal costs keep the configured candidate order.

    If no candidate fits, the request goes to the one with the largest context
    instead of being rejected: the token count is only an estimate, and the
    backend, which knows the real count, makes the final call.
    """

    def __init__(
        self,
        candidates: Sequence[CostCandidate],
        available_backends: set[str],
        default_output_tokens: int = 512,
    ) -> None:
        if not candidates:
            raise ValueError("the cost router needs at least one candidate backend")

        names = [candidate.name for candidate in candidates]
        if len(set(names)) != len(names):
            raise ValueError("cost router candidates cannot list the same backend twice")

        missing = set(names) - available_backends
        if missing:
            raise ValueError(f"router refers to unknown backends: {sorted(missing)}")

        if default_output_tokens <= 0:
            raise ValueError("default_output_tokens must be positive")

        for candidate in candidates:
            if candidate.max_context_tokens <= 0:
                raise ValueError(
                    f"max_context_tokens must be positive for backend '{candidate.name}'"
                )

        self.candidates = tuple(candidates)
        self.available_backends = available_backends
        self.default_output_tokens = default_output_tokens

    def output_allowance(self, request: ChatCompletionRequest) -> int:
        """The most output tokens this request could produce."""
        if request.max_tokens is not None:
            return request.max_tokens
        return self.default_output_tokens

    def route(self, request: ChatCompletionRequest) -> RouteDecision:
        requested = requested_route(request, self.available_backends)
        if requested is not None:
            return requested

        prompt_tokens = estimate_prompt_tokens(request)
        output_tokens = self.output_allowance(request)
        needed_tokens = prompt_tokens + output_tokens

        fitting = [c for c in self.candidates if c.max_context_tokens >= needed_tokens]
        if not fitting:
            # max() returns the first of equal values, so ties keep config order.
            largest = max(self.candidates, key=lambda c: c.max_context_tokens)
            return RouteDecision(backend=largest.name, reason="largest_context")

        # The same formula that prices real responses, applied to the estimate.
        # The output side is a worst case, since most replies stop earlier.
        estimate = Usage(
            prompt_tokens=prompt_tokens,
            completion_tokens=output_tokens,
            total_tokens=needed_tokens,
        )
        # sorted() is stable, so equal costs keep the configured order.
        ranked = sorted(fitting, key=lambda c: c.pricing.cost_usd(estimate))

        return RouteDecision(
            backend=ranked[0].name,
            reason="cheapest_fit",
            fallbacks=tuple(c.name for c in ranked[1:]),
        )
