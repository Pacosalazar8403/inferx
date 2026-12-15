"""A backend for any server that speaks the OpenAI Chat Completions API.

Ollama, vLLM, and most hosted model APIs expose this format, so one class
covers all of them. Only the URL, model name, and API key change.
"""

import json
from collections.abc import AsyncIterator

import httpx2
from pydantic import ValidationError

from inferx.backends.base import Backend, BackendError
from inferx.schemas import ChatCompletionChunk, ChatCompletionRequest, ChatCompletionResponse

# Statuses that usually mean "try again later": request timeout, too early,
# rate limited, and temporary server-side failures.
RETRYABLE_STATUS_CODES = frozenset({408, 425, 429, 500, 502, 503, 504})

# The server-sent event that ends an OpenAI stream.
DONE = "[DONE]"


async def sse_data(lines: AsyncIterator[str]) -> AsyncIterator[str]:
    """The data of each server-sent event, from a stream of text lines.

    An event is one or more "data:" lines ended by a blank line; several data
    lines are joined with newlines. Comments (lines starting with ":") and
    other fields, like "event:" or "id:", are ignored.
    """
    data: list[str] = []
    async for line in lines:
        if line == "":
            if data:
                yield "\n".join(data)
                data = []
        elif line.startswith("data:"):
            value = line[len("data:") :]
            data.append(value[1:] if value.startswith(" ") else value)
    if data:
        yield "\n".join(data)


class OpenAICompatibleBackend(Backend):
    """Sends chat requests to an OpenAI-compatible server over HTTP."""

    def __init__(
        self,
        name: str,
        base_url: str,
        model: str,
        api_key: str | None = None,
        timeout_seconds: float = 30.0,
        transport: httpx2.AsyncBaseTransport | None = None,
    ) -> None:
        if timeout_seconds <= 0:
            raise ValueError("timeout_seconds must be positive")

        self.name = name
        self.model = model

        headers = {"Authorization": f"Bearer {api_key}"} if api_key else {}

        # One client for the backend's whole lifetime, so connections to the
        # model server are reused instead of reopened for every request. For a
        # stream, the timeout applies to each read, so it limits the wait
        # between chunks, not the length of the whole reply.
        self._client = httpx2.AsyncClient(
            base_url=base_url,
            headers=headers,
            timeout=timeout_seconds,
            transport=transport,
        )

    def _payload(self, request: ChatCompletionRequest, *, stream: bool) -> dict[str, object]:
        """The client's request, with this backend's real model name.

        Whether to stream is decided by the method called, not by the client's
        request, so complete() never receives a stream by accident. Streams
        always ask for usage, which cost tracking needs.
        """
        payload = request.model_dump(exclude_none=True, exclude={"stream", "stream_options"})
        payload["model"] = self.model
        if stream:
            payload["stream"] = True
            payload["stream_options"] = {"include_usage": True}
        return payload

    def _transport_error(self, error: httpx2.HTTPError) -> BackendError:
        """A BackendError for a request that got no usable HTTP response."""
        if isinstance(
            error,
            (httpx2.TimeoutException, httpx2.NetworkError, httpx2.RemoteProtocolError),
        ):
            # The server was unreachable, too slow, or closed the connection
            # without answering (RemoteProtocolError, for example when a model
            # server restarts or drops a busy connection). Trying again may work.
            # RemoteProtocolError is not a NetworkError in httpx, so it's listed
            # on its own; LocalProtocolError (our side broke the protocol) is not.
            return BackendError(
                f"backend '{self.name}' could not be reached: {error!r}",
                retryable=True,
            )
        # Anything else (like an invalid URL) will fail the same way again.
        return BackendError(f"backend '{self.name}' request failed: {error!r}")

    def _status_error(self, status_code: int) -> BackendError:
        return BackendError(
            f"backend '{self.name}' returned HTTP {status_code}",
            retryable=status_code in RETRYABLE_STATUS_CODES,
            status_code=status_code,
        )

    async def complete(self, request: ChatCompletionRequest) -> ChatCompletionResponse:
        try:
            response = await self._client.post(
                "/chat/completions", json=self._payload(request, stream=False)
            )
        except httpx2.HTTPError as error:
            raise self._transport_error(error) from error

        if response.status_code >= 400:
            raise self._status_error(response.status_code)

        try:
            return ChatCompletionResponse.model_validate(response.json())
        except ValueError as error:
            raise BackendError(
                f"backend '{self.name}' returned an invalid response"
            ) from error

    async def stream(self, request: ChatCompletionRequest) -> AsyncIterator[ChatCompletionChunk]:
        """Relay the server's stream of chunks as they arrive.

        A stream that ends without the final [DONE] event was cut off, so it
        fails with a retryable error instead of looking like a short reply.
        """
        payload = self._payload(request, stream=True)
        try:
            async with self._client.stream("POST", "/chat/completions", json=payload) as response:
                if response.status_code >= 400:
                    raise self._status_error(response.status_code)

                async for data in sse_data(response.aiter_lines()):
                    if data == DONE:
                        return
                    try:
                        yield ChatCompletionChunk.model_validate(json.loads(data))
                    except (ValueError, ValidationError) as error:
                        raise BackendError(
                            f"backend '{self.name}' sent an invalid stream chunk"
                        ) from error
        except httpx2.HTTPError as error:
            raise self._transport_error(error) from error

        raise BackendError(
            f"backend '{self.name}' ended its stream before [DONE]",
            retryable=True,
        )

    async def aclose(self) -> None:
        """Close the connection pool. Call this when shutting down."""
        await self._client.aclose()
