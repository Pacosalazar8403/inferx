"""Retries for backends, with exponential backoff and full jitter.

RetryingBackend wraps any other backend. When the inner backend fails with
a retryable error, it waits a random amount of time and tries again, up to
a fixed number of attempts. Permanent failures are raised immediately.

Streams are retried only until their first chunk arrives. After that, part
of the reply may already be on its way to the client, and a second attempt
would produce a different reply, so later failures are raised as they are.
"""

import asyncio
import logging
import random
from collections.abc import AsyncIterator, Awaitable, Callable
from dataclasses import dataclass

from inferx.backends.base import Backend, BackendError
from inferx.schemas import ChatCompletionChunk, ChatCompletionRequest, ChatCompletionResponse

logger = logging.getLogger(__name__)

SleepFunction = Callable[[float], Awaitable[None]]
RandomFunction = Callable[[], float]
RetryCallback = Callable[[], None]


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

    on_retry, if given, is called once for every retry. It lets other code
    (like metrics) count retries without this class knowing about it.
    """

    def __init__(
        self,
        inner: Backend,
        policy: RetryPolicy,
        sleep: SleepFunction = asyncio.sleep,
        random_fraction: RandomFunction = random.random,
        on_retry: RetryCallback | None = None,
    ) -> None:
        self.name = inner.name
        self._inner = inner
        self._policy = policy
        self._sleep = sleep
        self._random_fraction = random_fraction
        self._on_retry = on_retry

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

    async def aclose(self) -> None:
        await self._inner.aclose()
