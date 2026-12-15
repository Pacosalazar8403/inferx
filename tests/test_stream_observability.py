"""Tests for what streams record: the request log line, metrics, and cost.

A stream's "request completed" line is written when the stream ends, not when
its first chunk is ready, so it can report the whole duration and how the
stream ended.
"""

import logging
import textwrap
from collections.abc import AsyncIterator, Callable
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest
from fastapi.testclient import TestClient

from inferx.app import app, relay_stream
from inferx.metrics import Metrics
from inferx.schemas import ChatCompletionChunk, ChoiceDelta, ChunkChoice

StartClient = Callable[[str], TestClient]


@pytest.fixture
def start_client(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> StartClient:
    """Start the app with one priced mock backend, given extra TOML lines for it."""

    def start(extra: str = "", timeout: float = 5.0) -> TestClient:
        text = f"""
        [routing]
        small_backend = "small"
        large_backend = "small"
        max_small_prompt_chars = 200

        [retry]
        max_attempts = 1

        [limits]
        request_timeout_seconds = {timeout}

        [[backends]]
        type = "mock"
        name = "small"
        {extra}

        [backends.pricing]
        usd_per_million_input_tokens = 1.0
        usd_per_million_output_tokens = 2.0
        """
        path = tmp_path / "gateway.toml"
        path.write_text(textwrap.dedent(text))
        monkeypatch.setenv("INFERX_CONFIG_PATH", str(path))
        return TestClient(app)

    return start


def stream_chat(client: TestClient, request_id: str = "stream-test") -> list[str]:
    body = {
        "model": "auto",
        "messages": [{"role": "user", "content": "one two three"}],
        "stream": True,
    }
    with client.stream(
        "POST", "/v1/chat/completions", json=body, headers={"X-Request-ID": request_id}
    ) as response:
        return list(response.iter_lines())


def sample(client: TestClient, name: str, labels: dict[str, str]) -> float | None:
    return client.app.state.metrics.registry.get_sample_value(name, labels)


def records(caplog: pytest.LogCaptureFixture, message: str) -> list[logging.LogRecord]:
    return [record for record in caplog.records if record.getMessage() == message]


def test_completed_stream_is_logged_once_it_ends_with_tokens_and_cost(
    start_client: StartClient, caplog: pytest.LogCaptureFixture
) -> None:
    caplog.set_level(logging.INFO, logger="inferx")

    with start_client("chunk_delay_seconds = 0.05") as client:
        stream_chat(client)

    (completed,) = records(caplog, "request completed")
    assert completed.request_id == "stream-test"
    assert completed.status == 200
    assert completed.stream_outcome == "completed"
    # 3 prompt tokens and 6 reply tokens, at $1 and $2 per million.
    assert completed.prompt_tokens == 3
    assert completed.completion_tokens == 6
    assert completed.cost_usd == pytest.approx((3 * 1.0 + 6 * 2.0) / 1_000_000)
    # 5 waits of 0.05 s between the 6 words: the line covers the whole stream,
    # while the first word came almost at once.
    assert completed.latency_ms >= 200
    assert completed.time_to_first_token_ms < completed.latency_ms


def test_completed_stream_is_counted_in_metrics(start_client: StartClient) -> None:
    with start_client() as client:
        stream_chat(client)

        labels = {"backend": "small"}
        assert sample(client, "inferx_streams_total", {**labels, "outcome": "completed"}) == 1
        assert sample(client, "inferx_time_to_first_token_seconds_count", labels) == 1
        assert sample(client, "inferx_tokens_total", {**labels, "kind": "completion"}) == 6
        assert sample(client, "inferx_cost_usd_total", labels) == pytest.approx(15 / 1_000_000)
        assert (
            sample(
                client,
                "inferx_http_requests_total",
                {"method": "POST", "route": "/v1/chat/completions", "status": "200"},
            )
            == 1
        )


def test_interrupted_stream_is_logged_after_its_warning_and_not_charged(
    start_client: StartClient, caplog: pytest.LogCaptureFixture
) -> None:
    caplog.set_level(logging.INFO, logger="inferx")

    with start_client("fail_after_chunks = 2") as client:
        stream_chat(client, request_id="broken-stream")

        outcome = {"backend": "small", "outcome": "backend_error"}
        assert sample(client, "inferx_streams_total", outcome) == 1
        assert sample(client, "inferx_cost_usd_total", {"backend": "small"}) is None

    (warning,) = records(caplog, "stream interrupted")
    (completed,) = records(caplog, "request completed")
    assert caplog.records.index(warning) < caplog.records.index(completed)
    assert warning.request_id == completed.request_id == "broken-stream"
    assert completed.stream_outcome == "backend_error"
    assert completed.cost_usd is None
    assert completed.completion_tokens is None


def test_stream_that_runs_out_of_time_records_its_outcome(
    start_client: StartClient, caplog: pytest.LogCaptureFixture
) -> None:
    caplog.set_level(logging.INFO, logger="inferx")

    with start_client("chunk_delay_seconds = 0.15", timeout=0.4) as client:
        stream_chat(client)

        outcome = {"backend": "small", "outcome": "deadline_exceeded"}
        assert sample(client, "inferx_streams_total", outcome) == 1
        assert sample(client, "inferx_deadline_exceeded_total", {"backend": "small"}) == 1

    (completed,) = records(caplog, "request completed")
    assert completed.stream_outcome == "deadline_exceeded"


def test_requests_that_do_not_stream_log_as_before(
    client: TestClient, caplog: pytest.LogCaptureFixture
) -> None:
    caplog.set_level(logging.INFO, logger="inferx")

    client.post(
        "/v1/chat/completions",
        json={"model": "auto", "messages": [{"role": "user", "content": "hi"}]},
    )

    (completed,) = records(caplog, "request completed")
    assert completed.stream_outcome is None
    assert completed.time_to_first_token_ms is None
    assert completed.cost_usd is not None


def word(text: str) -> ChatCompletionChunk:
    return ChatCompletionChunk(
        id="chatcmpl-1",
        created=1700000000,
        model="m",
        choices=[ChunkChoice(index=0, delta=ChoiceDelta(content=text))],
    )


@pytest.mark.anyio
async def test_a_client_that_disconnects_closes_the_backend_stream() -> None:
    closed: list[bool] = []

    async def backend_stream() -> AsyncIterator[ChatCompletionChunk]:
        try:
            for text in [" two", " three", " four"]:
                yield word(text)
        finally:
            closed.append(True)

    metrics = Metrics()
    http_request: Any = SimpleNamespace(state=SimpleNamespace())
    body = relay_stream(
        word("one"),
        backend_stream(),
        http_request=http_request,
        backend_name="small",
        started=0.0,
        deadline=float("inf"),
        include_usage=False,
        prices={},
        metrics=metrics,
    )

    await anext(body)
    await anext(body)
    await body.aclose()

    assert closed == [True]
    assert http_request.state.stream_outcome == "client_disconnected"
    labels = {"backend": "small", "outcome": "client_disconnected"}
    assert metrics.registry.get_sample_value("inferx_streams_total", labels) == 1
