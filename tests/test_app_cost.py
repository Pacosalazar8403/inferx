"""End-to-end tests for cost tracking: header, request log, and metrics.

The mock backend counts tokens as words. The built-in default config prices
mock-small at $0.15 / $0.60 and mock-large at $2.50 / $10.00 per million
input / output tokens.
"""

import logging
import textwrap
from collections.abc import Callable
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from inferx.app import COST_HEADER, app

StartClient = Callable[[str], TestClient]

# "small" always fails (retryable) and falls back to "large", which costs
# 100 times more. No retries, so no real backoff waits.
FALLBACK_CONFIG = """
[routing]
small_backend = "small"
large_backend = "large"
max_small_prompt_chars = 200
fallback_backends = ["large", "small"]

[retry]
max_attempts = 1

[[backends]]
type = "mock"
name = "small"
fail = true

[backends.pricing]
usd_per_million_input_tokens = 1.0
usd_per_million_output_tokens = 1.0

[[backends]]
type = "mock"
name = "large"

[backends.pricing]
usd_per_million_input_tokens = 100.0
usd_per_million_output_tokens = 100.0
"""

UNPRICED_CONFIG = """
[routing]
small_backend = "small"
large_backend = "large"
max_small_prompt_chars = 200

[[backends]]
type = "mock"
name = "small"

[[backends]]
type = "mock"
name = "large"
"""


@pytest.fixture
def start_client(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> StartClient:
    """Return a function that starts the app with the given TOML config."""

    def start(config_text: str) -> TestClient:
        path = tmp_path / "gateway.toml"
        path.write_text(textwrap.dedent(config_text))
        monkeypatch.setenv("INFERX_CONFIG_PATH", str(path))
        return TestClient(app)

    return start


def chat(client: TestClient, content: str = "one two three", model: str = "auto") -> object:
    return client.post(
        "/v1/chat/completions",
        json={"model": model, "messages": [{"role": "user", "content": content}]},
    )


def sample(client: TestClient, name: str, labels: dict[str, str]) -> float | None:
    """The current value of one metric series, or None if it was never recorded."""
    return client.app.state.metrics.registry.get_sample_value(name, labels)


def test_successful_response_reports_its_cost(client: TestClient) -> None:
    response = chat(client, "one two three")

    # 3 prompt tokens, and the reply "Mock reply to: one two three" is 6 tokens:
    # (3 * 0.15 + 6 * 0.60) / 1,000,000 = 0.00000405 dollars
    assert response.status_code == 200
    assert response.headers["X-InferX-Backend"] == "mock-small"
    assert response.headers[COST_HEADER] == "0.0000040500"


def test_long_prompt_on_large_backend_costs_more(client: TestClient) -> None:
    short = chat(client, "one two three")
    long = chat(client, "word " * 60)

    assert long.headers["X-InferX-Backend"] == "mock-large"
    assert float(long.headers[COST_HEADER]) > float(short.headers[COST_HEADER])


def test_cost_and_tokens_are_counted_in_metrics(client: TestClient) -> None:
    chat(client, "one two three")
    chat(client, "one two three")

    labels = {"backend": "mock-small"}
    assert sample(client, "inferx_tokens_total", {**labels, "kind": "prompt"}) == 6
    assert sample(client, "inferx_tokens_total", {**labels, "kind": "completion"}) == 12
    assert sample(client, "inferx_cost_usd_total", labels) == pytest.approx(2 * 0.00000405)


def test_cost_is_in_the_request_log(
    client: TestClient, caplog: pytest.LogCaptureFixture
) -> None:
    caplog.set_level(logging.INFO, logger="inferx")

    chat(client, "one two three")

    (completed,) = [r for r in caplog.records if r.getMessage() == "request completed"]
    assert completed.prompt_tokens == 3
    assert completed.completion_tokens == 6
    assert completed.cost_usd == pytest.approx(0.00000405)


def test_fallback_charges_the_backend_that_answered(start_client: StartClient) -> None:
    with start_client(FALLBACK_CONFIG) as client:
        response = chat(client, "hi")

        # "hi" is 1 prompt token, and "Mock reply to: hi" is 4 tokens, all at
        # the large backend's $100 per million: 5 * 100 / 1,000,000 = 0.0005
        assert response.headers["X-InferX-Backend"] == "large"
        assert response.headers["X-InferX-Fallback-From"] == "small"
        assert response.headers[COST_HEADER] == "0.0005000000"
        assert sample(client, "inferx_cost_usd_total", {"backend": "large"}) == pytest.approx(
            0.0005
        )
        assert sample(client, "inferx_cost_usd_total", {"backend": "small"}) is None


def test_failed_request_has_no_cost(start_client: StartClient) -> None:
    with start_client(FALLBACK_CONFIG) as client:
        # Naming a backend directly skips fallback, so this ends in a 502.
        response = chat(client, "hi", model="small")

        assert response.status_code == 502
        assert COST_HEADER not in response.headers
        assert sample(client, "inferx_cost_usd_total", {"backend": "small"}) is None
        assert sample(client, "inferx_tokens_total", {"backend": "small", "kind": "prompt"}) is None


def test_unpriced_backend_reports_tokens_but_no_cost(
    start_client: StartClient, caplog: pytest.LogCaptureFixture
) -> None:
    caplog.set_level(logging.INFO, logger="inferx")

    with start_client(UNPRICED_CONFIG) as client:
        response = chat(client, "hi")

        # Unknown cost is left out, never reported as zero.
        assert response.status_code == 200
        assert COST_HEADER not in response.headers
        assert sample(client, "inferx_cost_usd_total", {"backend": "small"}) is None
        assert sample(client, "inferx_tokens_total", {"backend": "small", "kind": "prompt"}) == 1

    (completed,) = [r for r in caplog.records if r.getMessage() == "request completed"]
    assert completed.cost_usd is None
    assert completed.prompt_tokens == 1
