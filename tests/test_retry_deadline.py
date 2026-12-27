"""Tests for retries that skip themselves when the deadline is too close."""

import asyncio
import logging
from collections.abc import Iterator
from contextlib import contextmanager

import pytest

from inferx.backends.base import Backend, BackendError
from inferx.backends.mock import MockBackend
from inferx.backends.retrying import RetryingBackend, RetryPolicy
from inferx.deadline import current_deadline, deadline_scope, reset_deadline, set_deadline
from inferx.schemas import ChatCompletionRequest, ChatCompletionResponse, ChatMessage


def make_request() -> ChatCompletionRequest:
    return ChatCompletionRequest(
        model="auto",
        messages=[ChatMessage(role="user", content="Hello")],
    )


def transient() -> BackendError:
    return BackendError("temporary failure", retryable=True, status_code=503)


class FlakyBackend(Backend):
    """Fails with the given errors, in order, then succeeds."""

    def __init__(self, failures: list[BackendError]) -> None:
        self.name = "flaky"
        self.calls = 0
        self._failures = list(failures)

    async def complete(self, request: ChatCompletionRequest) -> ChatCompletionResponse:
        self.calls += 1
        if self._failures:
            raise self._failures.pop(0)
        return await MockBackend(name=self.name).complete(request)


class FakeClock:
    """A clock that only moves when the fake sleep says so."""

    def __init__(self) -> None:
        self.now = 0.0

    def __call__(self) -> float:
        return self.now


class FakeSleep:
    """Records requested delays and moves the fake clock instead of waiting."""

    def __init__(self, clock: FakeClock) -> None:
        self.clock = clock
        self.delays: list[float] = []

    async def __call__(self, seconds: float) -> None:
        self.delays.append(seconds)
        self.clock.now += seconds


class Counter:
    def __init__(self) -> None:
        self.count = 0

    def __call__(self) -> None:
        self.count += 1


@contextmanager
def deadline_at(deadline: float) -> Iterator[None]:
    """Set the deadline directly, on the fake clock, without enforcing it."""
    token = set_deadline(deadline)
    try:
        yield
    finally:
        reset_deadline(token)


def make_retrying(
    inner: Backend,
    clock: FakeClock,
    sleep: FakeSleep,
    retries: Counter | None = None,
    skipped: Counter | None = None,
    max_attempts: int = 3,
) -> RetryingBackend:
    # A random fraction of 1.0 means every wait is the full cap: 0.1, then 0.2.
    return RetryingBackend(
        inner,
        RetryPolicy(max_attempts=max_attempts, base_delay_seconds=0.1, max_delay_seconds=2.0),
        sleep=sleep,
        random_fraction=lambda: 1.0,
        on_retry=retries,
        on_retry_skipped=skipped,
        clock=clock,
    )


@pytest.mark.anyio
async def test_retries_as_before_without_a_deadline() -> None:
    clock = FakeClock()
    sleep = FakeSleep(clock)
    inner = FlakyBackend(failures=[transient(), transient()])

    await make_retrying(inner, clock, sleep).complete(make_request())

    assert inner.calls == 3
    assert sleep.delays == pytest.approx([0.1, 0.2])


@pytest.mark.anyio
async def test_retries_when_there_is_time_left() -> None:
    clock = FakeClock()
    sleep = FakeSleep(clock)
    inner = FlakyBackend(failures=[transient(), transient()])

    with deadline_at(10.0):
        await make_retrying(inner, clock, sleep).complete(make_request())

    assert inner.calls == 3
    assert sleep.delays == pytest.approx([0.1, 0.2])


@pytest.mark.anyio
async def test_skips_a_retry_whose_wait_would_pass_the_deadline() -> None:
    clock = FakeClock()
    sleep = FakeSleep(clock)
    retries, skipped = Counter(), Counter()
    inner = FlakyBackend(failures=[transient()])

    # The first wait would be 0.1 seconds, but only 0.05 are left.
    with deadline_at(0.05), pytest.raises(BackendError, match="temporary failure") as raised:
        await make_retrying(inner, clock, sleep, retries, skipped).complete(make_request())

    # The original error, still retryable, so the endpoint can fall back.
    assert raised.value.retryable is True
    assert inner.calls == 1
    assert sleep.delays == []
    assert retries.count == 0
    assert skipped.count == 1


@pytest.mark.anyio
async def test_skips_a_retry_whose_wait_would_end_exactly_at_the_deadline() -> None:
    clock = FakeClock()
    sleep = FakeSleep(clock)
    inner = FlakyBackend(failures=[transient()])

    # The retry would start the moment the deadline cancels it.
    with deadline_at(0.1), pytest.raises(BackendError):
        await make_retrying(inner, clock, sleep).complete(make_request())

    assert inner.calls == 1
    assert sleep.delays == []


@pytest.mark.anyio
async def test_retries_until_the_time_runs_low() -> None:
    clock = FakeClock()
    sleep = FakeSleep(clock)
    retries, skipped = Counter(), Counter()
    inner = FlakyBackend(failures=[transient(), transient()])

    # The first wait (0.1) fits. After it, 0.15 is left, and the second wait
    # (0.2) doesn't fit, so the second retry is skipped.
    with deadline_at(0.25), pytest.raises(BackendError):
        await make_retrying(inner, clock, sleep, retries, skipped).complete(make_request())

    assert inner.calls == 2
    assert sleep.delays == pytest.approx([0.1])
    assert retries.count == 1
    assert skipped.count == 1


@pytest.mark.anyio
async def test_skips_immediately_when_the_deadline_has_passed() -> None:
    clock = FakeClock()
    clock.now = 5.0
    sleep = FakeSleep(clock)
    inner = FlakyBackend(failures=[transient()])

    with deadline_at(1.0), pytest.raises(BackendError):
        await make_retrying(inner, clock, sleep).complete(make_request())

    assert sleep.delays == []


@pytest.mark.anyio
async def test_permanent_failures_are_unaffected() -> None:
    clock = FakeClock()
    sleep = FakeSleep(clock)
    skipped = Counter()
    inner = FlakyBackend(failures=[BackendError("bad request", retryable=False, status_code=400)])

    with deadline_at(0.05), pytest.raises(BackendError, match="bad request"):
        await make_retrying(inner, clock, sleep, skipped=skipped).complete(make_request())

    # Not retried anyway, so not counted as a skipped retry.
    assert skipped.count == 0


@pytest.mark.anyio
async def test_skipped_retry_is_logged(caplog: pytest.LogCaptureFixture) -> None:
    caplog.set_level(logging.INFO, logger="inferx")
    clock = FakeClock()
    sleep = FakeSleep(clock)
    inner = FlakyBackend(failures=[transient()])

    with deadline_at(0.05), pytest.raises(BackendError):
        await make_retrying(inner, clock, sleep).complete(make_request())

    (record,) = [
        r for r in caplog.records if r.getMessage() == "skipping retry, not enough time left"
    ]
    assert record.backend == "flaky"
    assert record.attempt == 1
    assert record.delay_seconds == 0.1
    assert record.remaining_seconds == 0.05
    assert record.backend_status_code == 503
    assert not [r for r in caplog.records if r.getMessage() == "retrying backend request"]


@pytest.mark.anyio
async def test_streams_skip_retries_too() -> None:
    clock = FakeClock()
    sleep = FakeSleep(clock)
    skipped = Counter()
    inner = FlakyBackend(failures=[transient()])

    with deadline_at(0.05), pytest.raises(BackendError):
        async for _ in make_retrying(inner, clock, sleep, skipped=skipped).stream(make_request()):
            pass

    assert inner.calls == 1
    assert skipped.count == 1


@pytest.mark.anyio
async def test_uses_the_event_loop_clock_by_default() -> None:
    # No fake clock: the wrapper must compare against loop.time(), the clock
    # asyncio.timeout_at uses, or it would misjudge the time left.
    inner = FlakyBackend(failures=[transient()])
    wrapper = RetryingBackend(
        inner,
        RetryPolicy(max_attempts=3, base_delay_seconds=0.1, max_delay_seconds=2.0),
        sleep=FakeSleep(FakeClock()),
        random_fraction=lambda: 1.0,
    )
    loop_now = asyncio.get_running_loop().time()

    with deadline_at(loop_now + 0.05), pytest.raises(BackendError):
        await wrapper.complete(make_request())

    assert inner.calls == 1


@pytest.mark.anyio
async def test_deadline_scope_sets_and_restores_the_deadline() -> None:
    deadline = asyncio.get_running_loop().time() + 10.0
    assert current_deadline() is None

    async with deadline_scope(deadline):
        assert current_deadline() == deadline

    assert current_deadline() is None


@pytest.mark.anyio
async def test_deadline_scope_enforces_the_deadline() -> None:
    deadline = asyncio.get_running_loop().time() + 0.01

    with pytest.raises(TimeoutError):
        async with deadline_scope(deadline):
            await asyncio.sleep(5)

    assert current_deadline() is None
