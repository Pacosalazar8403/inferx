"""A backend wrapper that skips a backend while its circuit is open.

CircuitBreakerBackend asks its CircuitBreaker before every request. While the
circuit is open, it fails immediately with a retryable error, so the gateway
falls back to another backend instead of waiting on one that's down.

A stream's outcome is known only when it ends: it counts as a success if it
finishes, and as a failure if the backend breaks it partway with a retryable
error. A stream the client stops reading says nothing about the backend.
"""

from collections.abc import AsyncIterator

from inferx.backends.base import Backend, BackendError
from inferx.circuit_breaker import CircuitBreaker
from inferx.schemas import ChatCompletionChunk, ChatCompletionRequest, ChatCompletionResponse


class CircuitOpenError(BackendError):
    """Raised instead of calling a backend whose circuit is open."""


class CircuitBreakerBackend(Backend):
    """A backend that stops calling another backend while it keeps failing."""

    def __init__(self, inner: Backend, breaker: CircuitBreaker) -> None:
        self.name = inner.name
        self.breaker = breaker
        self._inner = inner

    async def complete(self, request: ChatCompletionRequest) -> ChatCompletionResponse:
        if not self.breaker.allow_request():
            raise CircuitOpenError(
                f"circuit open for backend '{self.name}'",
                retryable=True,
            )

        try:
            response = await self._inner.complete(request)
        except BackendError as error:
            self._record_error(error)
            raise
        except BaseException:
            # Cancelled or crashed: this says nothing about the backend's
            # health, but a probe slot must never stay taken forever.
            self.breaker.release_probe()
            raise

        self.breaker.record_success()
        return response

    async def stream(self, request: ChatCompletionRequest) -> AsyncIterator[ChatCompletionChunk]:
        if not self.breaker.allow_request():
            raise CircuitOpenError(
                f"circuit open for backend '{self.name}'",
                retryable=True,
            )

        chunks = self._inner.stream(request)
        try:
            async for chunk in chunks:
                yield chunk
        except BackendError as error:
            self._record_error(error)
            raise
        except BaseException:
            # Cancelled, or the client stopped reading (GeneratorExit): this
            # says nothing about the backend, but the probe slot must be freed.
            self.breaker.release_probe()
            raise
        else:
            self.breaker.record_success()
        finally:
            await chunks.aclose()

    def _record_error(self, error: BackendError) -> None:
        if error.retryable:
            self.breaker.record_failure()
        else:
            # The backend answered, so it's alive. The request was the
            # problem, not the backend's health.
            self.breaker.record_success()

    async def aclose(self) -> None:
        await self._inner.aclose()
