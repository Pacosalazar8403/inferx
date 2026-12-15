"""Tests for streaming from an OpenAI-compatible server, with a mock transport."""

import json
from collections.abc import AsyncIterator, Callable
from typing import Any

import httpx2
import pytest

from inferx.backends.base import BackendError
from inferx.backends.openai_compatible import OpenAICompatibleBackend, sse_data
from inferx.schemas import ChatCompletionChunk, ChatCompletionRequest, ChatMessage, Usage

Handler = Callable[[httpx2.Request], httpx2.Response]


def make_request(stream: bool = True) -> ChatCompletionRequest:
    return ChatCompletionRequest(
        model="auto",
        messages=[ChatMessage(role="user", content="Hello")],
        stream=stream,
    )


def chunk(
    content: str | None = None, finish: str | None = None, usage: bool = False
) -> dict[str, Any]:
    choices = (
        []
        if usage
        else [
            {
                "index": 0,
                "delta": {} if content is None else {"content": content},
                "finish_reason": finish,
            }
        ]
    )
    body: dict[str, Any] = {
        "id": "chatcmpl-1",
        "object": "chat.completion.chunk",
        "created": 1700000000,
        "model": "test-model",
        "choices": choices,
    }
    if usage:
        body["usage"] = {"prompt_tokens": 5, "completion_tokens": 2, "total_tokens": 7}
    return body


def sse(*events: dict[str, Any] | str) -> bytes:
    """A server-sent event body: each event as a data line and a blank line."""
    lines = [
        f"data: {event if isinstance(event, str) else json.dumps(event)}\n\n" for event in events
    ]
    return "".join(lines).encode("utf-8")


FULL_STREAM = sse(chunk("Hi"), chunk(" there"), chunk(finish="stop"), chunk(usage=True), "[DONE]")


def make_backend(handler: Handler) -> OpenAICompatibleBackend:
    return OpenAICompatibleBackend(
        name="test-backend",
        base_url="http://model-server.test/v1",
        model="test-model",
        transport=httpx2.MockTransport(handler),
    )


async def collect(backend: OpenAICompatibleBackend) -> list[ChatCompletionChunk]:
    try:
        return [received async for received in backend.stream(make_request())]
    finally:
        await backend.aclose()


@pytest.mark.anyio
async def test_streams_chunks_until_done() -> None:
    sent: list[dict[str, Any]] = []

    def handler(request: httpx2.Request) -> httpx2.Response:
        sent.append(json.loads(request.content))
        return httpx2.Response(200, content=FULL_STREAM)

    chunks = await collect(make_backend(handler))

    text = "".join(c.choices[0].delta.content or "" for c in chunks if c.choices)
    assert text == "Hi there"
    assert chunks[-1].usage == Usage(prompt_tokens=5, completion_tokens=2, total_tokens=7)
    assert sent[0]["stream"] is True
    assert sent[0]["stream_options"] == {"include_usage": True}
    assert sent[0]["model"] == "test-model"


@pytest.mark.anyio
async def test_complete_never_asks_for_a_stream() -> None:
    sent: list[dict[str, Any]] = []

    def handler(request: httpx2.Request) -> httpx2.Response:
        sent.append(json.loads(request.content))
        return httpx2.Response(
            200,
            json={
                "id": "chatcmpl-1",
                "object": "chat.completion",
                "created": 1700000000,
                "model": "test-model",
                "choices": [
                    {
                        "index": 0,
                        "message": {"role": "assistant", "content": "Hi"},
                        "finish_reason": "stop",
                    }
                ],
                "usage": {"prompt_tokens": 5, "completion_tokens": 1, "total_tokens": 6},
            },
        )

    backend = make_backend(handler)
    try:
        await backend.complete(make_request(stream=True))
    finally:
        await backend.aclose()

    assert "stream" not in sent[0]
    assert "stream_options" not in sent[0]


@pytest.mark.anyio
@pytest.mark.parametrize(("status", "retryable"), [(503, True), (429, True), (400, False)])
async def test_error_status_before_the_stream(status: int, retryable: bool) -> None:
    backend = make_backend(lambda request: httpx2.Response(status, json={"error": "nope"}))

    with pytest.raises(BackendError) as caught:
        await collect(backend)

    assert caught.value.status_code == status
    assert caught.value.retryable is retryable


@pytest.mark.anyio
async def test_unreachable_server_is_retryable() -> None:
    def handler(request: httpx2.Request) -> httpx2.Response:
        raise httpx2.ConnectError("connection refused", request=request)

    with pytest.raises(BackendError) as caught:
        await collect(make_backend(handler))

    assert caught.value.retryable is True


@pytest.mark.anyio
async def test_invalid_chunk_is_a_permanent_error() -> None:
    backend = make_backend(lambda request: httpx2.Response(200, content=sse("{not json", "[DONE]")))

    with pytest.raises(BackendError, match="invalid stream chunk") as caught:
        await collect(backend)

    assert caught.value.retryable is False


@pytest.mark.anyio
async def test_stream_cut_off_before_done_is_retryable() -> None:
    backend = make_backend(lambda request: httpx2.Response(200, content=sse(chunk("Hi"))))

    with pytest.raises(BackendError, match=r"before \[DONE\]") as caught:
        await collect(backend)

    assert caught.value.retryable is True


@pytest.mark.anyio
async def test_connection_dropped_mid_stream_after_some_chunks() -> None:
    async def body() -> AsyncIterator[bytes]:
        yield sse(chunk("Hi"))
        raise httpx2.RemoteProtocolError("peer closed connection")

    backend = make_backend(lambda request: httpx2.Response(200, content=body()))
    received: list[ChatCompletionChunk] = []

    with pytest.raises(BackendError) as caught:
        async for received_chunk in backend.stream(make_request()):
            received.append(received_chunk)
    await backend.aclose()

    assert [c.choices[0].delta.content for c in received] == ["Hi"]
    assert caught.value.retryable is True


async def lines_of(text: str) -> AsyncIterator[str]:
    for line in text.split("\n"):
        yield line


@pytest.mark.anyio
async def test_sse_parsing_skips_comments_and_other_fields() -> None:
    text = ": keep-alive\n\nevent: message\nid: 7\ndata: one\n\ndata:two\n\n"

    events = [data async for data in sse_data(lines_of(text))]

    assert events == ["one", "two"]


@pytest.mark.anyio
async def test_sse_parsing_joins_multi_line_data() -> None:
    events = [data async for data in sse_data(lines_of("data: a\ndata: b\n\ndata: c"))]

    assert events == ["a\nb", "c"]
