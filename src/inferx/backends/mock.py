"""A fake backend for development and testing.

It returns a predictable reply after a configurable delay, and can be told
to fail on purpose, either temporarily (retryable) or permanently. It can
also stream its reply word by word, and fail partway through a stream. This
lets us test routing, retries, timeouts, and streaming without a GPU or a
paid API.
"""

import asyncio
import time
import uuid
from collections.abc import AsyncIterator

from inferx.backends.base import Backend, BackendError
from inferx.schemas import (
    ChatCompletionChunk,
    ChatCompletionRequest,
    ChatCompletionResponse,
    ChatMessage,
    Choice,
    ChoiceDelta,
    ChunkChoice,
    Usage,
)


def approximate_tokens(text: str) -> int:
    """Roughly count tokens as words.

    Real backends report exact token counts. This approximation is only
    good enough for a fake backend.
    """
    return len(text.split())


class MockBackend(Backend):
    """A backend that echoes the last message back to the caller."""

    def __init__(
        self,
        name: str = "mock",
        latency_seconds: float = 0.0,
        fail: bool = False,
        retryable_failures: bool = True,
        chunk_delay_seconds: float = 0.0,
        fail_after_chunks: int | None = None,
    ) -> None:
        if latency_seconds < 0 or chunk_delay_seconds < 0:
            raise ValueError("latency_seconds and chunk_delay_seconds cannot be negative")
        if fail_after_chunks is not None and fail_after_chunks < 0:
            raise ValueError("fail_after_chunks cannot be negative")

        self.name = name
        self.latency_seconds = latency_seconds
        self.fail = fail
        self.retryable_failures = retryable_failures
        # Only for streams: the wait between words, and how many words to
        # send before failing (None means never).
        self.chunk_delay_seconds = chunk_delay_seconds
        self.fail_after_chunks = fail_after_chunks

    def _failure(self, detail: str) -> BackendError:
        return BackendError(
            f"backend '{self.name}' failed on purpose{detail}",
            retryable=self.retryable_failures,
        )

    async def _start(self, request: ChatCompletionRequest) -> tuple[str, Usage]:
        """Wait like a model would, then return the reply and its usage."""
        # Simulate the time a real model spends before its first token. This
        # uses asyncio.sleep, so other requests keep running while we wait.
        await asyncio.sleep(self.latency_seconds)

        if self.fail:
            raise self._failure("")

        reply = f"Mock reply to: {request.messages[-1].content}"
        prompt_tokens = sum(approximate_tokens(m.content) for m in request.messages)
        completion_tokens = approximate_tokens(reply)
        usage = Usage(
            prompt_tokens=prompt_tokens,
            completion_tokens=completion_tokens,
            total_tokens=prompt_tokens + completion_tokens,
        )
        return reply, usage

    async def complete(self, request: ChatCompletionRequest) -> ChatCompletionResponse:
        reply, usage = await self._start(request)
        return ChatCompletionResponse(
            id=f"chatcmpl-{uuid.uuid4().hex}",
            created=int(time.time()),
            model=self.name,
            choices=[
                Choice(
                    index=0,
                    message=ChatMessage(role="assistant", content=reply),
                    finish_reason="stop",
                )
            ],
            usage=usage,
        )

    async def stream(self, request: ChatCompletionRequest) -> AsyncIterator[ChatCompletionChunk]:
        """Send the reply one word per chunk, then a chunk that ends it, then the usage."""
        reply, usage = await self._start(request)
        chunk_id = f"chatcmpl-{uuid.uuid4().hex}"
        created = int(time.time())

        def chunk(choices: list[ChunkChoice], usage: Usage | None = None) -> ChatCompletionChunk:
            return ChatCompletionChunk(
                id=chunk_id, created=created, model=self.name, choices=choices, usage=usage
            )

        words = reply.split(" ")
        for index, word in enumerate(words):
            if self.fail_after_chunks is not None and index >= self.fail_after_chunks:
                raise self._failure(f" after {index} chunks")
            if index > 0:
                await asyncio.sleep(self.chunk_delay_seconds)
            # Every word but the first carries its leading space, so joining
            # the chunks gives back the exact reply.
            text = word if index == 0 else f" {word}"
            # The first chunk also says who is speaking, as OpenAI's streams do.
            role = "assistant" if index == 0 else None
            delta = ChoiceDelta(role=role, content=text)
            yield chunk([ChunkChoice(index=0, delta=delta)])

        yield chunk([ChunkChoice(index=0, delta=ChoiceDelta(), finish_reason="stop")])
        yield chunk([], usage=usage)
