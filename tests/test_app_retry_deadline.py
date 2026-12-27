"""End-to-end tests for retries that skip themselves near the deadline."""

import functools
import textwrap
import time
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

import inferx.gateway_config
from inferx.app import app
from inferx.backends.retrying import RetryingBackend

CONFIG = """
[routing]
small_backend = "small"
large_backend = "large"
max_small_prompt_chars = 200
fallback_backends = ["large"]

# The wait before a retry is 10 seconds, far longer than the 0.5 second
# budget, so a retry could never run before the deadline.
[retry]
max_attempts = 2
base_delay_seconds = 10.0
max_delay_seconds = 10.0

[limits]
request_timeout_seconds = 0.5

[[backends]]
type = "mock"
name = "small"
fail = true

[[backends]]
type = "mock"
name = "large"
"""


@pytest.fixture
def client(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> TestClient:
    config_path = tmp_path / "gateway.toml"
    config_path.write_text(textwrap.dedent(CONFIG))
    monkeypatch.setenv("INFERX_CONFIG_PATH", str(config_path))
    # Full jitter picks a random wait up to the cap. Always take the full
    # cap, so the wait is exactly 10 seconds and the test is deterministic.
    monkeypatch.setattr(
        inferx.gateway_config,
        "RetryingBackend",
        functools.partial(RetryingBackend, random_fraction=lambda: 1.0),
    )
    return TestClient(app)


def chat(client: TestClient):
    return client.post(
        "/v1/chat/completions",
        json={"model": "auto", "messages": [{"role": "user", "content": "hi"}]},
    )


def test_skipped_retry_leaves_time_for_the_fallback(client: TestClient) -> None:
    with client:
        start = time.perf_counter()
        response = chat(client)
        elapsed = time.perf_counter() - start
        metrics = client.get("/metrics").text

    # Before, the retry's 10 second wait ran into the deadline and the
    # client got a 504. Now the retry is skipped and the fallback answers.
    assert response.status_code == 200
    assert response.headers["X-InferX-Backend"] == "large"
    assert response.headers["X-InferX-Fallback-From"] == "small"
    assert elapsed < 0.5
    assert 'inferx_backend_retries_skipped_total{backend="small"} 1.0' in metrics
    assert 'inferx_backend_retries_total{backend="small"} 0.0' in metrics


def test_streams_fall_back_the_same_way(client: TestClient) -> None:
    with client, client.stream(
        "POST",
        "/v1/chat/completions",
        json={"model": "auto", "stream": True, "messages": [{"role": "user", "content": "hi"}]},
    ) as response:
        body = response.read().decode()

    assert response.status_code == 200
    assert response.headers["X-InferX-Backend"] == "large"
    assert response.headers["X-InferX-Fallback-From"] == "small"
    assert body.rstrip().endswith("data: [DONE]")
