"""Tests for streamed replies from backends: the chunk format, the default
stream every backend gets, and the mock backend's word-by-word stream."""

import pytest

from inferx.backends.base import Backend, BackendError, chunks_from_response
from inferx.backends.mock import MockBackend
from inferx.schemas import (
    ChatCompletionChunk,
    ChatCompletionRequest,
    ChatCompletionResponse,
    ChatMessage,
    Choice,
    Usage,
)


def make_request(content: str = "one two three") -> ChatCompletionRequest:
    return ChatCompletionRequest(
        model="mock",
        messages=[ChatMessage(role="user", content=content)],
    )


def text_of(chunks: list[ChatCompletionChunk]) -> str:
    """The reply a client would show: every delta's content, in order."""
    return "".join(
        choice.delta.content or "" for chunk in chunks for choice in chunk.choices
    )


async def collect(backend: Backend, request: ChatCompletionRequest) -> list[ChatCompletionChunk]:
    return [chunk async for chunk in backend.stream(request)]


class CompleteOnlyBackend(Backend):
    """A backend that only implements complete(), like a simple third-party one."""

    name = "complete-only"

    async def complete(self, request: ChatCompletionRequest) -> ChatCompletionResponse:
        return ChatCompletionResponse(
            id="chatcmpl-1",
            created=1700000000,
            model=self.name,
            choices=[
                Choice(
                    index=0,
                    message=ChatMessage(role="assistant", content="The whole reply."),
                    finish_reason="length",
                )
            ],
            usage=Usage(prompt_tokens=3, completion_tokens=3, total_tokens=6),
        )


def test_request_does_not_stream_by_default() -> None:
    request = make_request()

    assert request.stream is False
    assert request.stream_options is None


def test_request_accepts_openai_stream_options() -> None:
    request = ChatCompletionRequest.model_validate(
        {
            "model": "auto",
            "messages": [{"role": "user", "content": "hi"}],
            "stream": True,
            "stream_options": {"include_usage": True},
        }
    )

    assert request.stream is True
    assert request.stream_options is not None
    assert request.stream_options.include_usage is True


def test_parses_openai_style_chunks() -> None:
    content_chunk = ChatCompletionChunk.model_validate(
        {
            "id": "chatcmpl-1",
            "object": "chat.completion.chunk",
            "created": 1700000000,
            "model": "m",
            "choices": [{"index": 0, "delta": {"content": "Hi"}, "finish_reason": None}],
        }
    )
    usage_chunk = ChatCompletionChunk.model_validate(
        {
            "id": "chatcmpl-1",
            "object": "chat.completion.chunk",
            "created": 1700000000,
            "model": "m",
            "choices": [],
            "usage": {"prompt_tokens": 5, "completion_tokens": 1, "total_tokens": 6},
        }
    )

    assert content_chunk.choices[0].delta.content == "Hi"
    assert usage_chunk.usage is not None
    assert usage_chunk.usage.total_tokens == 6


@pytest.mark.anyio
async def test_default_stream_sends_the_whole_reply_as_chunks() -> None:
    chunks = await collect(CompleteOnlyBackend(), make_request())

    assert text_of(chunks) == "The whole reply."
    assert chunks[0].choices[0].delta.role == "assistant"
    assert chunks[-2].choices[0].finish_reason == "length"
    assert chunks[-1].choices == []
    assert chunks[-1].usage == Usage(prompt_tokens=3, completion_tokens=3, total_tokens=6)
    assert len({chunk.id for chunk in chunks}) == 1


@pytest.mark.anyio
async def test_mock_streams_one_word_per_chunk() -> None:
    backend = MockBackend(name="mock")

    chunks = await collect(backend, make_request("one two three"))

    words = [chunk.choices[0].delta.content for chunk in chunks if chunk.choices][:-1]
    assert words == ["Mock", " reply", " to:", " one", " two", " three"]
    assert chunks[0].choices[0].delta.role == "assistant"
    assert all(chunk.choices[0].delta.role is None for chunk in chunks[1:-2])


@pytest.mark.anyio
async def test_mock_stream_matches_its_complete_reply() -> None:
    backend = MockBackend(name="mock")
    request = make_request("one two three")

    chunks = await collect(backend, request)
    response = await backend.complete(request)

    assert text_of(chunks) == response.choices[0].message.content
    assert chunks[-2].choices[0].finish_reason == "stop"
    assert chunks[-1].usage == response.usage
    assert len({chunk.id for chunk in chunks}) == 1
    assert all(chunk.model == "mock" for chunk in chunks)


@pytest.mark.anyio
async def test_mock_stream_fails_before_the_first_chunk() -> None:
    backend = MockBackend(name="broken", fail=True)
    received: list[ChatCompletionChunk] = []

    with pytest.raises(BackendError) as caught:
        async for chunk in backend.stream(make_request()):
            received.append(chunk)

    assert received == []
    assert caught.value.retryable is True


@pytest.mark.anyio
async def test_mock_stream_can_fail_partway_through() -> None:
    backend = MockBackend(name="flaky", fail_after_chunks=2, retryable_failures=False)
    received: list[ChatCompletionChunk] = []

    with pytest.raises(BackendError, match="after 2 chunks") as caught:
        async for chunk in backend.stream(make_request()):
            received.append(chunk)

    assert text_of(received) == "Mock reply"
    assert caught.value.retryable is False


def test_chunks_from_response_keep_the_order_of_a_real_stream() -> None:
    response = ChatCompletionResponse(
        id="chatcmpl-1",
        created=1700000000,
        model="m",
        choices=[
            Choice(
                index=0,
                message=ChatMessage(role="assistant", content="Hi"),
                finish_reason="stop",
            )
        ],
        usage=Usage(prompt_tokens=1, completion_tokens=1, total_tokens=2),
    )

    first, last_content, usage = chunks_from_response(response)

    assert first.choices[0].delta.content == "Hi"
    assert last_content.choices[0].finish_reason == "stop"
    assert usage.usage == response.usage


@pytest.mark.parametrize(
    "kwargs",
    [{"latency_seconds": -1}, {"chunk_delay_seconds": -1}, {"fail_after_chunks": -1}],
)
def test_mock_rejects_negative_settings(kwargs: dict[str, float]) -> None:
    with pytest.raises(ValueError):
        MockBackend(**kwargs)
