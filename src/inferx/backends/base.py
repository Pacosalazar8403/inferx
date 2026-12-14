"""The interface every model backend must implement."""

from abc import ABC, abstractmethod
from collections.abc import AsyncIterator

from inferx.schemas import (
    ChatCompletionChunk,
    ChatCompletionRequest,
    ChatCompletionResponse,
    ChoiceDelta,
    ChunkChoice,
)


class BackendError(Exception):
    """Raised when a backend fails to produce a response.

    `retryable` says whether trying again might succeed (like a timeout or
    a 503), as opposed to a failure that will repeat (like a 401 or a bad
    request). Retry and fallback logic rely on it, so the default is the
    safe choice: not retryable.
    """

    def __init__(
        self,
        message: str,
        *,
        retryable: bool = False,
        status_code: int | None = None,
    ) -> None:
        super().__init__(message)
        self.retryable = retryable
        self.status_code = status_code


def chunks_from_response(response: ChatCompletionResponse) -> list[ChatCompletionChunk]:
    """A complete response, as the chunks a stream would have sent.

    The whole reply arrives in one chunk, then a chunk that ends it, then one
    with the usage, the same order a real stream uses.
    """
    choice = response.choices[0]

    def chunk(choices: list[ChunkChoice], **extra: object) -> ChatCompletionChunk:
        return ChatCompletionChunk(
            id=response.id,
            created=response.created,
            model=response.model,
            choices=choices,
            **extra,
        )

    return [
        chunk(
            [
                ChunkChoice(
                    index=0,
                    delta=ChoiceDelta(role="assistant", content=choice.message.content),
                )
            ]
        ),
        chunk([ChunkChoice(index=0, delta=ChoiceDelta(), finish_reason=choice.finish_reason)]),
        chunk([], usage=response.usage),
    ]


class Backend(ABC):
    """A service that can generate chat completions.

    InferX talks to every model through this interface, so the rest of
    the system never needs to know whether it's calling a local model,
    a hosted API, or a fake backend in a test.
    """

    name: str

    @abstractmethod
    async def complete(self, request: ChatCompletionRequest) -> ChatCompletionResponse:
        """Generate a reply for the given conversation."""

    async def stream(self, request: ChatCompletionRequest) -> AsyncIterator[ChatCompletionChunk]:
        """Generate a reply as a stream of chunks.

        The last chunk carries the usage when the backend reports it. This
        default waits for the whole reply and sends it as one chunk, so every
        backend can stream; backends that can do better override it.
        """
        response = await self.complete(request)
        for chunk in chunks_from_response(response):
            yield chunk

    async def aclose(self) -> None:
        """Release resources the backend holds, like open connections.

        Backends with nothing to clean up can rely on this default.
        """
