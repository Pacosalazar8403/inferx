"""Tests for a model server that closes the connection without answering.

Found while evaluating the routers: Ollama dropped one connection mid-request,
and InferX returned a 502 instead of retrying, because httpx raises
RemoteProtocolError there, which is not a NetworkError.
"""

from typing import Any

import httpx2
import pytest

from inferx.backends.base import BackendError
from inferx.backends.openai_compatible import OpenAICompatibleBackend
from inferx.backends.retrying import RetryingBackend, RetryPolicy
from inferx.schemas import ChatCompletionRequest, ChatMessage


def make_request() -> ChatCompletionRequest:
    return ChatCompletionRequest(
        model="auto",
        messages=[ChatMessage(role="user", content="Hello")],
    )


def openai_response() -> dict[str, Any]:
    return {
        "id": "chatcmpl-test",
        "object": "chat.completion",
        "created": 1700000000,
        "model": "test-model",
        "choices": [
            {
                "index": 0,
                "message": {"role": "assistant", "content": "Hi there"},
                "finish_reason": "stop",
            }
        ],
        "usage": {"prompt_tokens": 5, "completion_tokens": 2, "total_tokens": 7},
    }


def make_backend(transport: httpx2.MockTransport) -> OpenAICompatibleBackend:
    return OpenAICompatibleBackend(
        name="test-backend",
        base_url="http://model-server.test/v1",
        model="test-model",
        transport=transport,
    )


async def no_sleep(seconds: float) -> None:
    """Skip backoff waits, so the test runs instantly."""


@pytest.mark.anyio
async def test_dropped_connection_is_retryable() -> None:
    def handler(request: httpx2.Request) -> httpx2.Response:
        raise httpx2.RemoteProtocolError(
            "Server disconnected without sending a response.", request=request
        )

    backend = make_backend(httpx2.MockTransport(handler))
    try:
        with pytest.raises(BackendError) as caught:
            await backend.complete(make_request())
    finally:
        await backend.aclose()

    assert caught.value.retryable is True
    assert caught.value.status_code is None
    assert "RemoteProtocolError" in str(caught.value)


@pytest.mark.anyio
async def test_our_own_protocol_error_is_not_retryable() -> None:
    """LocalProtocolError means InferX sent something invalid, so it would repeat."""

    def handler(request: httpx2.Request) -> httpx2.Response:
        raise httpx2.LocalProtocolError("invalid request", request=request)

    backend = make_backend(httpx2.MockTransport(handler))
    try:
        with pytest.raises(BackendError) as caught:
            await backend.complete(make_request())
    finally:
        await backend.aclose()

    assert caught.value.retryable is False


@pytest.mark.anyio
async def test_request_succeeds_when_the_retry_after_a_dropped_connection_works() -> None:
    calls = 0

    def handler(request: httpx2.Request) -> httpx2.Response:
        nonlocal calls
        calls += 1
        if calls == 1:
            raise httpx2.RemoteProtocolError(
                "Server disconnected without sending a response.", request=request
            )
        return httpx2.Response(200, json=openai_response())

    inner = make_backend(httpx2.MockTransport(handler))
    backend = RetryingBackend(inner, RetryPolicy(max_attempts=3), sleep=no_sleep)
    try:
        response = await backend.complete(make_request())
    finally:
        await backend.aclose()

    assert calls == 2
    assert response.choices[0].message.content == "Hi there"
