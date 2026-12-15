"""Tests for streams through the retry and circuit breaker wrappers.

Streams may be retried only until their first chunk; after that, the client
may already have part of the reply. The circuit breaker judges a stream by
how it ends.
"""

import asyncio
from collections.abc import AsyncIterator

import pytest

from inferx.backends.base import Backend, BackendError
from inferx.backends.circuit_breaking import CircuitBreakerBackend, CircuitOpenError
from inferx.backends.retrying import RetryingBackend, RetryPolicy
from inferx.circuit_breaker import CircuitBreaker, CircuitState
from inferx.schemas import (
    ChatCompletionChunk,
    ChatCompletionRequest,
    ChatCompletionResponse,
    ChatMessage,
    ChoiceDelta,
    ChunkChoice,
)

WORDS = ["Hello", " there", " friend"]


def make_request() -> ChatCompletionRequest:
    return ChatCompletionRequest(model="auto", messages=[ChatMessage(role="user", content="hi")])


def word_chunk(word: str) -> ChatCompletionChunk:
    return ChatCompletionChunk(
        id="chatcmpl-1",
        created=1700000000,
        model="scripted",
        choices=[ChunkChoice(index=0, delta=ChoiceDelta(content=word))],
    )


def transient() -> BackendError:
    return BackendError("temporary failure", retryable=True, status_code=503)


def permanent() -> BackendError:
    return BackendError("bad request", retryable=False, status_code=400)


class ScriptedStreamBackend(Backend):
    """Each stream() call follows the next script entry.

    An entry is (error, after): send `after` words, then raise `error`. An
    error of None means the stream completes normally.
    """

    name = "scripted"

    def __init__(self, script: list[tuple[BaseException | None, int]]) -> None:
        self.script = script
        self.calls = 0
        self.closed_streams = 0

    async def complete(self, request: ChatCompletionRequest) -> ChatCompletionResponse:
        raise NotImplementedError

    async def stream(self, request: ChatCompletionRequest) -> AsyncIterator[ChatCompletionChunk]:
        error, after = self.script[self.calls]
        self.calls += 1
        try:
            for word in WORDS[:after] if error is not None else WORDS:
                yield word_chunk(word)
            if error is not None:
                raise error
        finally:
            self.closed_streams += 1


class FakeSleep:
    def __init__(self) -> None:
        self.delays: list[float] = []

    async def __call__(self, seconds: float) -> None:
        self.delays.append(seconds)


class FakeClock:
    def __init__(self) -> None:
        self.now = 1000.0

    def __call__(self) -> float:
        return self.now


def retrying(inner: Backend, sleep: FakeSleep, retries: list[str] | None = None) -> RetryingBackend:
    on_retry = (lambda: retries.append("retry")) if retries is not None else None
    return RetryingBackend(
        inner,
        RetryPolicy(max_attempts=3, base_delay_seconds=0.1, max_delay_seconds=1.0),
        sleep=sleep,
        random_fraction=lambda: 0.5,
        on_retry=on_retry,
    )


def breaking(inner: Backend, clock: FakeClock, threshold: int = 1) -> CircuitBreakerBackend:
    breaker = CircuitBreaker(
        name=inner.name, failure_threshold=threshold, cooldown_seconds=30.0, clock=clock
    )
    return CircuitBreakerBackend(inner, breaker)


async def read_all(backend: Backend) -> list[str]:
    return [chunk.choices[0].delta.content or "" async for chunk in backend.stream(make_request())]


async def read_until_error(backend: Backend) -> tuple[list[str], BaseException]:
    received: list[str] = []
    with pytest.raises(BaseException) as caught:
        async for chunk in backend.stream(make_request()):
            received.append(chunk.choices[0].delta.content or "")
    return received, caught.value


# Retries


@pytest.mark.anyio
async def test_retries_a_stream_that_fails_before_its_first_chunk() -> None:
    inner = ScriptedStreamBackend([(transient(), 0), (transient(), 0), (None, 0)])
    sleep = FakeSleep()
    retries: list[str] = []

    words = await read_all(retrying(inner, sleep, retries))

    assert words == WORDS
    assert inner.calls == 3
    assert retries == ["retry", "retry"]
    assert sleep.delays == [0.05, 0.1]


@pytest.mark.anyio
async def test_does_not_retry_after_the_first_chunk() -> None:
    inner = ScriptedStreamBackend([(transient(), 2), (None, 0)])
    sleep = FakeSleep()

    received, error = await read_until_error(retrying(inner, sleep))

    assert received == WORDS[:2]
    assert isinstance(error, BackendError) and error.retryable
    assert inner.calls == 1
    assert sleep.delays == []


@pytest.mark.anyio
async def test_does_not_retry_a_permanent_failure() -> None:
    inner = ScriptedStreamBackend([(permanent(), 0), (None, 0)])

    received, error = await read_until_error(retrying(inner, FakeSleep()))

    assert received == []
    assert error is inner.script[0][0]
    assert inner.calls == 1


@pytest.mark.anyio
async def test_gives_up_after_max_attempts() -> None:
    inner = ScriptedStreamBackend([(transient(), 0)] * 3)

    _, error = await read_until_error(retrying(inner, FakeSleep()))

    assert isinstance(error, BackendError)
    assert inner.calls == 3


@pytest.mark.anyio
async def test_every_failed_attempt_is_closed() -> None:
    inner = ScriptedStreamBackend([(transient(), 0), (None, 0)])

    await read_all(retrying(inner, FakeSleep()))

    assert inner.closed_streams == 2


@pytest.mark.anyio
async def test_stopping_early_closes_the_inner_stream() -> None:
    inner = ScriptedStreamBackend([(None, 0)])
    chunks = retrying(inner, FakeSleep()).stream(make_request())

    await anext(chunks)
    await chunks.aclose()

    assert inner.closed_streams == 1


# Circuit breaker


@pytest.mark.anyio
async def test_a_completed_stream_counts_as_a_success() -> None:
    inner = ScriptedStreamBackend([(None, 0)])
    backend = breaking(inner, FakeClock())

    assert await read_all(backend) == WORDS
    assert backend.breaker.state is CircuitState.CLOSED


@pytest.mark.anyio
async def test_a_stream_broken_midway_counts_as_a_failure() -> None:
    inner = ScriptedStreamBackend([(transient(), 2)])
    backend = breaking(inner, FakeClock(), threshold=1)

    received, _ = await read_until_error(backend)

    assert received == WORDS[:2]
    assert backend.breaker.state is CircuitState.OPEN


@pytest.mark.anyio
async def test_open_circuit_rejects_a_stream_without_calling_the_backend() -> None:
    inner = ScriptedStreamBackend([(transient(), 0), (None, 0)])
    backend = breaking(inner, FakeClock(), threshold=1)
    await read_until_error(backend)

    _, error = await read_until_error(backend)

    assert isinstance(error, CircuitOpenError)
    assert inner.calls == 1


@pytest.mark.anyio
async def test_a_permanent_stream_failure_does_not_open_the_circuit() -> None:
    inner = ScriptedStreamBackend([(permanent(), 1)])
    backend = breaking(inner, FakeClock(), threshold=1)

    await read_until_error(backend)

    assert backend.breaker.state is CircuitState.CLOSED


@pytest.mark.anyio
async def test_a_client_that_stops_reading_frees_the_probe_slot() -> None:
    clock = FakeClock()
    inner = ScriptedStreamBackend([(transient(), 0), (None, 0)])
    backend = breaking(inner, clock, threshold=1)
    await read_until_error(backend)
    clock.now += 30.0

    # The probe request starts, then its client goes away after one chunk.
    chunks = backend.stream(make_request())
    await anext(chunks)
    await chunks.aclose()

    # Without release_probe, the breaker would reject every request from now on.
    assert backend.breaker.state is CircuitState.HALF_OPEN
    assert backend.breaker.allow_request()


@pytest.mark.anyio
async def test_a_cancelled_stream_frees_the_probe_slot() -> None:
    clock = FakeClock()
    inner = ScriptedStreamBackend([(transient(), 0), (asyncio.CancelledError(), 0)])
    backend = breaking(inner, clock, threshold=1)
    await read_until_error(backend)
    clock.now += 30.0

    _, error = await read_until_error(backend)

    assert isinstance(error, asyncio.CancelledError)
    assert backend.breaker.allow_request()


# Both, in the order the gateway builds them


@pytest.mark.anyio
async def test_breaker_sees_one_success_after_retries_recover() -> None:
    inner = ScriptedStreamBackend([(transient(), 0), (None, 0)])
    backend = breaking(retrying(inner, FakeSleep()), FakeClock(), threshold=1)

    assert await read_all(backend) == WORDS
    assert backend.breaker.state is CircuitState.CLOSED
