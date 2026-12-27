"""Retries for backends, with exponential backoff and full jitter.

RetryingBackend wraps any other backend. When the inner backend fails with
a retryable error, it waits a random amount of time and tries again, up to
a fixed number of attempts. Permanent failures are raised immediately.

Streams are retried only until their first chunk arrives. After that, part
of the reply may already be on its way to the client, and a second attempt
would produce a different reply, so later failures are raised as they are.

Retries also respect the request's deadline. If the wait before a retry
would end at or after the deadline, the retry could never run, so it's
skipped and the failure is raised right away. That leaves the remaining time
for a fallback backend instead of spending it asleep.
"""

import asyncio
import logging
import random
from collections.abc import AsyncIterator, Awaitable, Callable
from dataclasses import dataclass

from inferx.backends.base import Backend, BackendError
from inferx.deadline import current_deadline
from inferx.schemas import ChatCompletionChunk, ChatCompletionRequest, ChatCompletionResponse

logger = logging.getLogger(__name__)

SleepFunction = Callable[[float], Awaitable[None]]
RandomFunction = Callable[[], float]
RetryCallback = Callable[[], None]
Clock = Callable[[], float]


@dataclass(frozen=True)
class RetryPolicy:
    """How many times to try, and how long to wait between tries.

    max_attempts counts every attempt, including the first one, so
    max_attempts=3 means one try plus up to two retries.
    """

    max_attempts: int = 3
    base_delay_seconds: float = 0.1
    max_delay_seconds: float = 2.0

    def __post_init__(self) -> None:
        if self.max_attempts < 1:
            raise ValueError("max_attempts must be at least 1")
        if self.base_delay_seconds < 0:
            raise ValueError("base_delay_seconds cannot be negative")
        if self.max_delay_seconds < self.base_delay_seconds:
            raise ValueError("max_delay_seconds cannot be less than base_delay_seconds")

    def backoff_cap(self, attempt: int) -> float:
        """The longest wait after a failed attempt (attempts start at 1).

        Doubles with every attempt, up to max_delay_seconds.
        """
        return min(self.max_delay_seconds, self.base_delay_seconds * 2 ** (attempt - 1))

    def delay_for(self, attempt: int, random_fraction: float) -> float:
        """Full jitter: a random wait between zero and the backoff cap.

        random_fraction is a number in [0, 1), usually from random.random().
        """
        return self.backoff_cap(attempt) * random_fraction


class RetryingBackend(Backend):
    """A backend that retries another backend's retryable failures.

    on_retry, if given, is called once for every retry, and on_retry_skipped
    once for every retry skipped because the deadline is too close. They let
    other code (like metrics) count them without this class knowing about it.

    clock must be the clock the deadline is on. It defaults to the event
    loop's clock, which is the one asyncio.timeout_at uses.
    """

    def __init__(
        self,
        inner: Backend,
        policy: RetryPolicy,
        sleep: SleepFunction = asyncio.sleep,
        random_fraction: RandomFunction = random.random,
        on_retry: RetryCallback | None = None,
        on_retry_skipped: RetryCallback | None = None,
        clock: Clock | None = None,
    ) -> None:
        self.name = inner.name
        self._inner = inner
        self._policy = policy
        self._sleep = sleep
        self._random_fraction = random_fraction
        self._on_retry = on_retry
        self._on_retry_skipped = on_retry_skipped
        self._clock = clock

    async def complete(self, request: ChatCompletionRequest) -> ChatCompletionResponse:
        attempt = 1
        while True:
            try:
                return await self._inner.complete(request)
            except BackendError as error:
                await self._wait_or_raise(error, attempt)
                attempt += 1

    async def stream(self, request: ChatCompletionRequest) -> AsyncIterator[ChatCompletionChunk]:
        """Retry opening the stream until its first chunk, then relay the rest."""
        attempt = 1
        while True:
            chunks = self._inner.stream(request)
            try:
                first = await anext(chunks)
            except StopAsyncIteration:
                # An empty stream has nothing to relay.
                return
            except BackendError as error:
                await chunks.aclose()
                await self._wait_or_raise(error, attempt)
                attempt += 1
                continue
            break

        try:
            yield first
            # From here on, failures are not retried: the client may already
            # have part of this reply.
            async for chunk in chunks:
                yield chunk
        finally:
            # Release the inner stream (and its connection) even when the
            # client stops reading early.
            await chunks.aclose()

    async def _wait_or_raise(self, error: BackendError, attempt: int) -> None:
        """Re-raise a failure that shouldn't be retried, or wait before the next attempt."""
        out_of_attempts = attempt >= self._policy.max_attempts
        if not error.retryable or out_of_attempts:
            raise error

        delay = self._policy.delay_for(attempt, self._random_fraction())
        deadline = current_deadline()
        if deadline is not None:
            remaining = deadline - self._now()
            if delay >= remaining:
                # The deadline would cancel this retry before it started.
                logger.warning(
                    "skipping retry, not enough time left",
                    extra={
                        "backend": self.name,
                        "attempt": attempt,
                        "delay_seconds": round(delay, 3),
                        "remaining_seconds": round(max(remaining, 0.0), 3),
                        "backend_status_code": error.status_code,
                    },
                )
                if self._on_retry_skipped is not None:
                    self._on_retry_skipped()
                raise error

        logger.warning(
            "retrying backend request",
            extra={
                "backend": self.name,
                "attempt": attempt,
                "max_attempts": self._policy.max_attempts,
                "delay_seconds": round(delay, 3),
                "backend_status_code": error.status_code,
            },
        )
        if self._on_retry is not None:
            self._on_retry()
        await self._sleep(delay)

    def _now(self) -> float:
        if self._clock is not None:
            return self._clock()
        return asyncio.get_running_loop().time()

    async def aclose(self) -> None:
        await self._inner.aclose()
