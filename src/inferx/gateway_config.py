"""Gateway configuration: which backends exist, what they cost, how requests
are routed, how failures are retried and contained, and how long a request
may take.

Loaded from a TOML file so several backends can be described in one place.
Secrets never go in this file: a backend names the environment variable
that holds its API key, and the key is read from the environment.
"""

import os
import tomllib
from pathlib import Path
from typing import Annotated, Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

from inferx.backends.base import Backend
from inferx.backends.circuit_breaking import CircuitBreakerBackend
from inferx.backends.mock import MockBackend
from inferx.backends.openai_compatible import OpenAICompatibleBackend
from inferx.backends.retrying import RetryingBackend, RetryPolicy
from inferx.circuit_breaker import CircuitBreaker
from inferx.cost import Pricing
from inferx.metrics import Metrics
from inferx.router import CostCandidate, CostRouter, LengthRouter, Router


class PricingConfig(BaseModel):
    """A backend's prices, in US dollars per million tokens.

    Both prices are required, so a backend is either fully priced or not
    priced at all. TOML allows inf and nan as floats, which make no sense
    as prices, so they're rejected.
    """

    model_config = ConfigDict(extra="forbid", allow_inf_nan=False)

    usd_per_million_input_tokens: float = Field(ge=0)
    usd_per_million_output_tokens: float = Field(ge=0)

    def to_pricing(self) -> Pricing:
        return Pricing(
            usd_per_million_input_tokens=self.usd_per_million_input_tokens,
            usd_per_million_output_tokens=self.usd_per_million_output_tokens,
        )


class MockBackendConfig(BaseModel):
    model_config = ConfigDict(extra="forbid")

    type: Literal["mock"]
    name: str = Field(min_length=1)
    latency_seconds: float = Field(default=0.0, ge=0)
    fail: bool = False
    retryable_failures: bool = True
    # Streams only: the wait between words, and how many words to send
    # before failing on purpose (left out: never).
    chunk_delay_seconds: float = Field(default=0.0, ge=0)
    fail_after_chunks: int | None = Field(default=None, ge=0)
    # How many tokens (prompt plus reply) one request may use. Required for
    # backends the cost router can choose.
    max_context_tokens: int | None = Field(default=None, gt=0)
    # Without prices, this backend's cost is unknown (not zero).
    pricing: PricingConfig | None = None


class OpenAIBackendConfig(BaseModel):
    model_config = ConfigDict(extra="forbid")

    type: Literal["openai"]
    name: str = Field(min_length=1)
    base_url: str = Field(min_length=1)
    model: str = Field(min_length=1)
    api_key_env: str | None = None
    timeout_seconds: float = Field(default=30.0, gt=0)
    # How many tokens (prompt plus reply) one request may use. Required for
    # backends the cost router can choose.
    max_context_tokens: int | None = Field(default=None, gt=0)
    # Without prices, this backend's cost is unknown (not zero).
    pricing: PricingConfig | None = None


# The "type" field decides which of the two models above validates a backend.
BackendConfig = Annotated[
    MockBackendConfig | OpenAIBackendConfig,
    Field(discriminator="type"),
]


class LengthRoutingConfig(BaseModel):
    """Route "auto" requests by prompt length: short to small, long to large."""

    model_config = ConfigDict(extra="forbid")

    strategy: Literal["length"] = "length"
    small_backend: str
    large_backend: str
    max_small_prompt_chars: int = Field(gt=0)
    # Backends to try, in order, when the routed backend keeps failing.
    fallback_backends: list[str] = Field(default_factory=list)


class CostRoutingConfig(BaseModel):
    """Route "auto" requests to the cheapest candidate that fits them.

    Fallbacks aren't configured here: they're the other fitting candidates,
    from cheapest to most expensive. default_output_tokens is the reply size
    assumed for requests without max_tokens, capped at the API's own
    max_tokens limit.
    """

    model_config = ConfigDict(extra="forbid")

    strategy: Literal["cost"]
    candidates: list[str] = Field(min_length=1)
    default_output_tokens: int = Field(default=512, gt=0, le=4096)


# The "strategy" field decides which routing model validates [routing].
RoutingConfig = Annotated[
    LengthRoutingConfig | CostRoutingConfig,
    Field(discriminator="strategy"),
]


class RetryConfig(BaseModel):
    """Retry settings applied to every backend.

    max_attempts is capped at 10, so a typo can't turn one failing request
    into a flood of retries against a struggling server.
    """

    model_config = ConfigDict(extra="forbid")

    max_attempts: int = Field(default=3, ge=1, le=10)
    base_delay_seconds: float = Field(default=0.1, ge=0)
    max_delay_seconds: float = Field(default=2.0, ge=0)

    @model_validator(mode="after")
    def check_delays(self) -> "RetryConfig":
        if self.max_delay_seconds < self.base_delay_seconds:
            raise ValueError("max_delay_seconds cannot be less than base_delay_seconds")
        return self

    def to_policy(self) -> RetryPolicy:
        return RetryPolicy(
            max_attempts=self.max_attempts,
            base_delay_seconds=self.base_delay_seconds,
            max_delay_seconds=self.max_delay_seconds,
        )


class CircuitBreakerConfig(BaseModel):
    """Circuit breaker settings applied to every backend.

    A backend's circuit opens after failure_threshold requests in a row fail
    (each after its retries), and stays open for cooldown_seconds.
    """

    model_config = ConfigDict(extra="forbid")

    failure_threshold: int = Field(default=5, ge=1)
    cooldown_seconds: float = Field(default=30.0, gt=0)


class LimitsConfig(BaseModel):
    """Limits on how long a single request may take.

    request_timeout_seconds is a total budget for the whole request, across
    every retry, backoff wait, and fallback. The default leaves room for a
    model's cold start, which was observed at about 25 seconds locally.
    """

    model_config = ConfigDict(extra="forbid")

    request_timeout_seconds: float = Field(default=60.0, gt=0, le=600)


class GatewayConfig(BaseModel):
    model_config = ConfigDict(extra="forbid")

    backends: list[BackendConfig] = Field(min_length=1)
    routing: RoutingConfig
    retry: RetryConfig = Field(default_factory=RetryConfig)
    circuit_breaker: CircuitBreakerConfig = Field(default_factory=CircuitBreakerConfig)
    limits: LimitsConfig = Field(default_factory=LimitsConfig)

    @field_validator("routing", mode="before")
    @classmethod
    def default_to_length_routing(cls, value: object) -> object:
        """Treat a [routing] table without a strategy as "length".

        Configs written before the cost router existed keep working unchanged.
        """
        if isinstance(value, dict) and "strategy" not in value:
            return {**value, "strategy": "length"}
        return value

    @model_validator(mode="after")
    def check_backend_names_are_unique(self) -> "GatewayConfig":
        names = [backend.name for backend in self.backends]
        duplicates = sorted({name for name in names if names.count(name) > 1})
        if duplicates:
            raise ValueError(f"duplicate backend names: {duplicates}")
        return self

    @model_validator(mode="after")
    def check_backend_timeouts_fit_the_request_deadline(self) -> "GatewayConfig":
        deadline = self.limits.request_timeout_seconds
        too_slow = sorted(
            backend.name
            for backend in self.backends
            if isinstance(backend, OpenAIBackendConfig) and backend.timeout_seconds > deadline
        )
        if too_slow:
            raise ValueError(
                f"backends {too_slow} have a timeout_seconds longer than "
                f"request_timeout_seconds ({deadline}), so a slow attempt could never finish"
            )
        return self

    @model_validator(mode="after")
    def check_cost_candidates(self) -> "GatewayConfig":
        """Every cost router candidate must exist and have prices and a context size.

        The router can only rank backends it knows enough about, and a backend
        with unknown cost must never win by looking free.
        """
        if not isinstance(self.routing, CostRoutingConfig):
            return self

        names = self.routing.candidates
        duplicates = sorted({name for name in names if names.count(name) > 1})
        if duplicates:
            raise ValueError(f"routing candidates are listed more than once: {duplicates}")

        by_name = {backend.name: backend for backend in self.backends}
        unknown = sorted(name for name in names if name not in by_name)
        if unknown:
            raise ValueError(f"routing candidates refer to unknown backends: {unknown}")

        unpriced = sorted(name for name in names if by_name[name].pricing is None)
        if unpriced:
            raise ValueError(
                f"routing candidates {unpriced} have no [backends.pricing] table, "
                "so the cost router can't compare them"
            )

        no_context = sorted(name for name in names if by_name[name].max_context_tokens is None)
        if no_context:
            raise ValueError(
                f"routing candidates {no_context} have no max_context_tokens, "
                "so the cost router can't tell which requests fit them"
            )
        return self


# Used when no config file is given, so tests and CI need no setup. The prices
# are made up, so cost tracking works out of the box. They don't describe any
# real model, only a cheap small backend and a pricier large one.
DEFAULT_CONFIG = GatewayConfig(
    backends=[
        MockBackendConfig(
            type="mock",
            name="mock-small",
            pricing=PricingConfig(
                usd_per_million_input_tokens=0.15,
                usd_per_million_output_tokens=0.60,
            ),
        ),
        MockBackendConfig(
            type="mock",
            name="mock-large",
            pricing=PricingConfig(
                usd_per_million_input_tokens=2.50,
                usd_per_million_output_tokens=10.00,
            ),
        ),
    ],
    routing=LengthRoutingConfig(
        small_backend="mock-small",
        large_backend="mock-large",
        max_small_prompt_chars=200,
    ),
)


def load_config(path: Path) -> GatewayConfig:
    """Read and validate a TOML config file."""
    with path.open("rb") as file:
        data = tomllib.load(file)
    return GatewayConfig.model_validate(data)


def build_backend(config: MockBackendConfig | OpenAIBackendConfig) -> Backend:
    """Create one backend from its config, without retries or a breaker."""
    if isinstance(config, MockBackendConfig):
        return MockBackend(
            name=config.name,
            latency_seconds=config.latency_seconds,
            fail=config.fail,
            retryable_failures=config.retryable_failures,
            chunk_delay_seconds=config.chunk_delay_seconds,
            fail_after_chunks=config.fail_after_chunks,
        )

    api_key = None
    if config.api_key_env:
        api_key = os.environ.get(config.api_key_env)
        if not api_key:
            raise ValueError(
                f"backend '{config.name}' needs the environment variable "
                f"{config.api_key_env}, but it is not set"
            )

    return OpenAICompatibleBackend(
        name=config.name,
        base_url=config.base_url,
        model=config.model,
        api_key=api_key,
        timeout_seconds=config.timeout_seconds,
    )


def build_backends(config: GatewayConfig, metrics: Metrics | None = None) -> dict[str, Backend]:
    """Create every configured backend with retries and a circuit breaker.

    The breaker wraps the retries, so one breaker failure means one request
    that still failed after all of its retries. If metrics are given, every
    retry, and every retry skipped for lack of time, is counted per backend.
    """
    policy = config.retry.to_policy()
    backends: dict[str, Backend] = {}
    for backend_config in config.backends:
        # Look up this backend's retry counters now, inside the loop. A lambda
        # here would look up the name only when called, after the loop ended,
        # and every backend would count its retries under the last name.
        on_retry = on_retry_skipped = None
        if metrics is not None:
            on_retry = metrics.backend_retries.labels(backend=backend_config.name).inc
            on_retry_skipped = metrics.backend_retries_skipped.labels(
                backend=backend_config.name
            ).inc
        retrying = RetryingBackend(
            build_backend(backend_config),
            policy,
            on_retry=on_retry,
            on_retry_skipped=on_retry_skipped,
        )
        breaker = CircuitBreaker(
            name=backend_config.name,
            failure_threshold=config.circuit_breaker.failure_threshold,
            cooldown_seconds=config.circuit_breaker.cooldown_seconds,
        )
        backends[backend_config.name] = CircuitBreakerBackend(retrying, breaker)
    return backends


def build_prices(config: GatewayConfig) -> dict[str, Pricing]:
    """Each priced backend's prices, keyed by backend name.

    Backends without a pricing table are left out, because their cost is
    unknown, which is different from free. Counting unknown as zero would
    make those backends look like the cheapest choice.
    """
    return {
        backend.name: backend.pricing.to_pricing()
        for backend in config.backends
        if backend.pricing is not None
    }


def build_router(config: GatewayConfig) -> Router:
    """Create the configured router, checking that it only refers to real backends."""
    available = {backend.name for backend in config.backends}
    routing = config.routing

    if isinstance(routing, CostRoutingConfig):
        # check_cost_candidates already confirmed that every candidate exists
        # and has prices and a context size.
        by_name = {backend.name: backend for backend in config.backends}
        candidates = []
        for name in routing.candidates:
            backend = by_name[name]
            if backend.pricing is None or backend.max_context_tokens is None:
                raise AssertionError(f"candidate '{name}' passed validation incomplete")
            candidates.append(
                CostCandidate(
                    name=name,
                    pricing=backend.pricing.to_pricing(),
                    max_context_tokens=backend.max_context_tokens,
                )
            )
        return CostRouter(
            candidates,
            available_backends=available,
            default_output_tokens=routing.default_output_tokens,
        )

    return LengthRouter(
        small_backend=routing.small_backend,
        large_backend=routing.large_backend,
        max_small_prompt_chars=routing.max_small_prompt_chars,
        available_backends=available,
        fallback_backends=routing.fallback_backends,
    )
