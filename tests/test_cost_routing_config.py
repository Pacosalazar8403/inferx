"""Tests for choosing the cost router in the config, end to end through the app."""

import textwrap
from collections.abc import Callable
from pathlib import Path

import pytest
from fastapi.testclient import TestClient
from pydantic import ValidationError

from inferx.app import app
from inferx.gateway_config import build_router, load_config
from inferx.router import CostRouter, LengthRouter

StartClient = Callable[[str], TestClient]

# "cheap" has a small context window, so long prompts must go to "pricey".
# "unpriced" exists but isn't a candidate. No retries, so no real waits.
COST_CONFIG = """
[routing]
strategy = "cost"
candidates = ["pricey", "cheap"]
default_output_tokens = 100

[retry]
max_attempts = 1

[[backends]]
type = "mock"
name = "cheap"
max_context_tokens = 1000

[backends.pricing]
usd_per_million_input_tokens = 0.15
usd_per_million_output_tokens = 0.60

[[backends]]
type = "mock"
name = "pricey"
max_context_tokens = 100000

[backends.pricing]
usd_per_million_input_tokens = 2.50
usd_per_million_output_tokens = 10.00

[[backends]]
type = "mock"
name = "unpriced"
"""


def write_config(tmp_path: Path, text: str) -> Path:
    path = tmp_path / "gateway.toml"
    path.write_text(textwrap.dedent(text))
    return path


@pytest.fixture
def start_client(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> StartClient:
    """Return a function that starts the app with the given TOML config."""

    def start(config_text: str) -> TestClient:
        monkeypatch.setenv("INFERX_CONFIG_PATH", str(write_config(tmp_path, config_text)))
        return TestClient(app)

    return start


def chat(client: TestClient, content: str, model: str = "auto") -> object:
    return client.post(
        "/v1/chat/completions",
        json={"model": model, "messages": [{"role": "user", "content": content}]},
    )


def test_builds_a_cost_router(tmp_path: Path) -> None:
    router = build_router(load_config(write_config(tmp_path, COST_CONFIG)))

    assert isinstance(router, CostRouter)
    assert [c.name for c in router.candidates] == ["pricey", "cheap"]
    assert router.candidates[1].max_context_tokens == 1000
    assert router.default_output_tokens == 100


def test_routing_without_a_strategy_is_length(tmp_path: Path) -> None:
    text = """
    [routing]
    small_backend = "a"
    large_backend = "b"
    max_small_prompt_chars = 100

    [[backends]]
    type = "mock"
    name = "a"

    [[backends]]
    type = "mock"
    name = "b"
    """
    config = load_config(write_config(tmp_path, text))

    assert config.routing.strategy == "length"
    assert isinstance(build_router(config), LengthRouter)


@pytest.mark.parametrize(
    ("old", "new", "message"),
    [
        pytest.param(
            '["pricey", "cheap"]', '["pricey", "typo"]', "unknown backends", id="unknown-candidate"
        ),
        pytest.param(
            '["pricey", "cheap"]', '["pricey", "unpriced"]', "no \\[backends.pricing\\]", id="unpriced"
        ),
        pytest.param(
            "max_context_tokens = 1000\n", "", "no max_context_tokens", id="no-context-size"
        ),
        pytest.param(
            '["pricey", "cheap"]', '["cheap", "cheap"]', "more than once", id="duplicate"
        ),
        pytest.param('["pricey", "cheap"]', "[]", "at least 1", id="no-candidates"),
        pytest.param(
            "default_output_tokens = 100", "default_output_tokens = 0", "greater than 0",
            id="zero-output-tokens",
        ),
        pytest.param(
            "default_output_tokens = 100", "default_output_tokens = 5000", "less than or equal",
            id="output-tokens-above-api-limit",
        ),
        pytest.param(
            "max_context_tokens = 1000\n", "max_context_tokens = 0\n", "greater than 0",
            id="zero-context-size",
        ),
        pytest.param(
            'strategy = "cost"', 'strategy = "cheapest"', "strategy", id="unknown-strategy"
        ),
        pytest.param(
            "default_output_tokens = 100",
            'default_output_tokens = 100\nfallback_backends = ["cheap"]',
            "fallback_backends",
            id="fallbacks-not-allowed",
        ),
    ],
)
def test_rejects_invalid_cost_routing(tmp_path: Path, old: str, new: str, message: str) -> None:
    text = COST_CONFIG.replace(old, new)
    assert text != COST_CONFIG, "the replacement did not change the config"

    with pytest.raises(ValidationError, match=message):
        load_config(write_config(tmp_path, text))


def test_short_prompt_goes_to_the_cheapest_backend(start_client: StartClient) -> None:
    with start_client(COST_CONFIG) as client:
        response = chat(client, "hello there")

    assert response.status_code == 200
    assert response.headers["X-InferX-Backend"] == "cheap"
    assert response.headers["X-InferX-Route-Reason"] == "cheapest_fit"


def test_prompt_too_big_for_the_cheap_backend_goes_to_the_next(start_client: StartClient) -> None:
    with start_client(COST_CONFIG) as client:
        # About 1,250 estimated tokens: too many for "cheap" (1,000).
        response = chat(client, "word " * 1_000)

    assert response.headers["X-InferX-Backend"] == "pricey"
    assert response.headers["X-InferX-Route-Reason"] == "cheapest_fit"


def test_falls_back_to_the_next_cheapest_backend(start_client: StartClient) -> None:
    failing_cheap = COST_CONFIG.replace(
        "max_context_tokens = 1000\n", "max_context_tokens = 1000\nfail = true\n"
    )

    with start_client(failing_cheap) as client:
        response = chat(client, "hello there")

    assert response.status_code == 200
    assert response.headers["X-InferX-Backend"] == "pricey"
    assert response.headers["X-InferX-Fallback-From"] == "cheap"


def test_a_named_backend_is_still_allowed(start_client: StartClient) -> None:
    with start_client(COST_CONFIG) as client:
        response = chat(client, "hello there", model="unpriced")

    assert response.status_code == 200
    assert response.headers["X-InferX-Backend"] == "unpriced"
    assert response.headers["X-InferX-Route-Reason"] == "requested"
