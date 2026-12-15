"""End-to-end tests for streamed chat replies ("stream": true).

Until the first chunk, a stream gets retries, fallbacks, and the deadline like
any request, and a failure is a normal 502 or 504. After the first chunk the
status is already sent, so a failure ends the stream with an error event.
"""

import json
import textwrap
from collections.abc import Callable
from pathlib import Path
from typing import Any

import pytest
from fastapi.testclient import TestClient
from pydantic import ValidationError

from inferx.app import app
from inferx.gateway_config import load_config

StartClient = Callable[..., TestClient]


def write_config(tmp_path: Path, small: str = "", large: str = "", timeout: float = 5.0) -> Path:
    """Two mock backends; extra TOML lines go into each one. Fallback: large, then small."""
    text = f"""
    [routing]
    small_backend = "small"
    large_backend = "large"
    max_small_prompt_chars = 200
    fallback_backends = ["large", "small"]

    [retry]
    max_attempts = 1

    [limits]
    request_timeout_seconds = {timeout}

    [[backends]]
    type = "mock"
    name = "small"
    {small}

    [[backends]]
    type = "mock"
    name = "large"
    {large}
    """
    path = tmp_path / "gateway.toml"
    path.write_text(textwrap.dedent(text))
    return path


@pytest.fixture
def start_client(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> StartClient:
    def start(**kwargs: Any) -> TestClient:
        monkeypatch.setenv("INFERX_CONFIG_PATH", str(write_config(tmp_path, **kwargs)))
        return TestClient(app)

    return start


def stream_chat(
    client: TestClient, model: str = "auto", **extra: Any
) -> tuple[int, dict[str, str], list[str]]:
    """Send a streamed request; return the status, headers, and each event's data."""
    body = {
        "model": model,
        "messages": [{"role": "user", "content": "one two three"}],
        "stream": True,
        **extra,
    }
    with client.stream("POST", "/v1/chat/completions", json=body) as response:
        lines = list(response.iter_lines())
        headers = dict(response.headers)
        status = response.status_code
    events = [line.removeprefix("data: ") for line in lines if line.startswith("data: ")]
    return status, headers, events


def text_of(events: list[str]) -> str:
    chunks = [json.loads(event) for event in events if event != "[DONE]"]
    return "".join(
        choice["delta"].get("content", "")
        for chunk in chunks
        for choice in chunk.get("choices", [])
    )


def test_streams_the_reply_as_server_sent_events(client: TestClient) -> None:
    status, headers, events = stream_chat(client)

    assert status == 200
    assert headers["content-type"].startswith("text/event-stream")
    assert headers["cache-control"] == "no-cache"
    assert headers["x-inferx-backend"] == "mock-small"
    assert headers["x-inferx-route-reason"] == "short_prompt"
    assert text_of(events) == "Mock reply to: one two three"
    assert events[-1] == "[DONE]"
    assert all(json.loads(event)["object"] == "chat.completion.chunk" for event in events[:-1])


def test_usage_is_sent_only_when_asked_for(client: TestClient) -> None:
    _, _, without = stream_chat(client)
    _, _, with_usage = stream_chat(client, stream_options={"include_usage": True})

    assert all("usage" not in json.loads(event) for event in without[:-1])
    last = json.loads(with_usage[-2])
    assert last["choices"] == []
    assert last["usage"] == {"prompt_tokens": 3, "completion_tokens": 6, "total_tokens": 9}


def test_named_backend_can_be_streamed(client: TestClient) -> None:
    status, headers, events = stream_chat(client, model="mock-large")

    assert status == 200
    assert headers["x-inferx-backend"] == "mock-large"
    assert headers["x-inferx-route-reason"] == "requested"


def test_unknown_model_is_a_404_before_streaming(client: TestClient) -> None:
    status, _, events = stream_chat(client, model="typo")

    assert status == 404
    assert events == []


def test_falls_back_when_the_routed_backend_fails_before_the_first_chunk(
    start_client: StartClient,
) -> None:
    with start_client(small="fail = true") as client:
        status, headers, events = stream_chat(client)

    assert status == 200
    assert headers["x-inferx-backend"] == "large"
    assert headers["x-inferx-fallback-from"] == "small"
    assert text_of(events) == "Mock reply to: one two three"
    assert events[-1] == "[DONE]"


def test_every_backend_failing_before_the_first_chunk_is_a_502(start_client: StartClient) -> None:
    with start_client(small="fail = true", large="fail = true") as client:
        status, headers, events = stream_chat(client)

    assert status == 502
    assert headers["content-type"] == "application/json"
    assert headers["x-inferx-backend"] == "large"
    assert events == []


def test_permanent_failure_before_the_first_chunk_does_not_fall_back(
    start_client: StartClient,
) -> None:
    with start_client(small="fail = true\nretryable_failures = false") as client:
        status, headers, _ = stream_chat(client)

    assert status == 502
    assert headers["x-inferx-backend"] == "small"
    assert "x-inferx-fallback-from" not in headers


def test_failure_after_the_first_chunk_ends_the_stream_with_an_error_event(
    start_client: StartClient,
) -> None:
    # "large" is a configured fallback, but it must not be used: the client
    # already has the start of small's reply.
    with start_client(small="fail_after_chunks = 2") as client:
        status, headers, events = stream_chat(client)

    assert status == 200
    assert headers["x-inferx-backend"] == "small"
    assert "x-inferx-fallback-from" not in headers
    assert text_of(events[:-1]) == "Mock reply"
    assert json.loads(events[-1])["error"]["type"] == "backend_error"
    assert "[DONE]" not in events
    assert "failed on purpose" not in events[-1]


def test_deadline_before_the_first_chunk_is_a_504(start_client: StartClient) -> None:
    with start_client(small="latency_seconds = 1.0", timeout=0.2) as client:
        status, headers, events = stream_chat(client)

    assert status == 504
    assert headers["x-inferx-backend"] == "small"
    assert events == []


def test_deadline_during_the_stream_ends_it_with_an_error_event(
    start_client: StartClient,
) -> None:
    # The first word arrives at once, then each next word takes 0.15 s, so a
    # 0.4 s budget runs out partway through the reply.
    with start_client(small="chunk_delay_seconds = 0.15", timeout=0.4) as client:
        status, _, events = stream_chat(client)

    assert status == 200
    assert 1 <= len(events) - 1 < 6
    assert text_of(events[:-1]).startswith("Mock")
    assert json.loads(events[-1])["error"]["type"] == "deadline_exceeded"
    assert "[DONE]" not in events


def test_non_streamed_requests_are_unchanged(client: TestClient) -> None:
    response = client.post(
        "/v1/chat/completions",
        json={"model": "auto", "messages": [{"role": "user", "content": "one two three"}]},
    )

    assert response.status_code == 200
    assert response.headers["content-type"] == "application/json"
    assert response.json()["choices"][0]["message"]["content"] == "Mock reply to: one two three"


@pytest.mark.parametrize("line", ["chunk_delay_seconds = -1", "fail_after_chunks = -1"])
def test_rejects_negative_streaming_settings(tmp_path: Path, line: str) -> None:
    with pytest.raises(ValidationError):
        load_config(write_config(tmp_path, small=line))
