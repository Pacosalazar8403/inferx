from typing import Literal

from pydantic import BaseModel, Field


class ChatMessage(BaseModel):
    """One message in a conversation."""

    role: Literal["system", "user", "assistant"]
    content: str


class StreamOptions(BaseModel):
    """Options for streamed responses, as in OpenAI's API."""

    # Send a final chunk with the request's token counts before [DONE].
    include_usage: bool = False


class ChatCompletionRequest(BaseModel):
    """What a client sends to POST /v1/chat/completions."""

    model: str = Field(min_length=1)
    messages: list[ChatMessage] = Field(min_length=1)
    max_tokens: int | None = Field(default=None, ge=1, le=4096)
    temperature: float = Field(default=1.0, ge=0.0, le=2.0)
    # With stream, the reply is sent as server-sent events, one chunk at a time.
    stream: bool = False
    stream_options: StreamOptions | None = None


class Usage(BaseModel):
    """Token counts for one request, used for cost tracking.

    Negative counts are rejected, so a buggy backend can't produce a
    negative cost.
    """

    prompt_tokens: int = Field(ge=0)
    completion_tokens: int = Field(ge=0)
    total_tokens: int = Field(ge=0)


class Choice(BaseModel):
    """One generated reply."""

    index: int
    message: ChatMessage
    finish_reason: Literal["stop", "length"]


class ChatCompletionResponse(BaseModel):
    """What InferX returns for a chat request."""

    id: str
    object: Literal["chat.completion"] = "chat.completion"
    created: int
    model: str
    choices: list[Choice]
    usage: Usage


class ChoiceDelta(BaseModel):
    """The part of a reply that one streamed chunk adds."""

    role: Literal["assistant"] | None = None
    content: str | None = None


class ChunkChoice(BaseModel):
    """One reply's progress in a streamed chunk."""

    index: int
    delta: ChoiceDelta
    # Set only on the chunk that ends the reply.
    finish_reason: Literal["stop", "length"] | None = None


class ChatCompletionChunk(BaseModel):
    """One piece of a streamed reply, sent as one server-sent event.

    A stream is a series of chunks that share an id. The reply's text is the
    deltas' content joined in order. The last chunk usually has no choices,
    only the request's usage.
    """

    id: str
    object: Literal["chat.completion.chunk"] = "chat.completion.chunk"
    created: int
    model: str
    choices: list[ChunkChoice]
    usage: Usage | None = None
