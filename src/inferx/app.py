"""InferX HTTP application.

This module creates the FastAPI app and defines its routes.
"""

import asyncio
import json
import logging
import re
import time
import uuid
from collections.abc import AsyncIterator, Awaitable, Callable, Mapping
from contextlib import asynccontextmanager
from importlib.metadata import version
from typing import Annotated

from fastapi import Depends, FastAPI, HTTPException, Request, Response, status
from fastapi.responses import StreamingResponse
from starlette.routing import Match

from inferx.backends.base import Backend, BackendError
from inferx.backends.circuit_breaking import CircuitOpenError
from inferx.backends.openai_compatible import DONE
from inferx.config import Settings, load_gateway_config
from inferx.cost import Pricing, format_cost_usd
from inferx.deadline import deadline_scope
from inferx.gateway_config import build_backends, build_prices, build_router
from inferx.metrics import CONTENT_TYPE, UNMATCHED_ROUTE, Metrics
from inferx.observability import configure_logging, reset_request_id, set_request_id
from inferx.router import RouteDecision, Router, UnknownModelError
from inferx.schemas import (
    ChatCompletionChunk,
    ChatCompletionRequest,
    ChatCompletionResponse,
    Usage,
)

# Read the version from the installed package metadata (which comes from
# pyproject.toml), so the version number lives in exactly one place.
APP_VERSION = version("inferx")

REQUEST_ID_HEADER = "X-Request-ID"

# Estimated cost of a successful response, in US dollars. Only sent when the
# backend that answered has prices configured.
COST_HEADER = "X-InferX-Cost"

# Streams are sent as server-sent events. Caches and proxies must pass each
# event on as soon as it arrives instead of holding the response back.
STREAM_HEADERS = {"Cache-Control": "no-cache", "X-Accel-Buffering": "no"}

# Accept a caller's request ID only if it's short and uses safe characters,
# so it can't be used to inject fake entries into the logs.
_VALID_REQUEST_ID = re.compile(r"[A-Za-z0-9._-]{1,64}")

# Called constantly by Docker and Prometheus. Logged at DEBUG so they don't
# drown out real traffic in the logs. They're still counted in the metrics.
_PROBE_PATHS = frozenset({"/health", "/metrics"})

logger = logging.getLogger(__name__)


def elapsed_ms(start: float) -> float:
    """Milliseconds since `start`, a value from time.perf_counter()."""
    return round((time.perf_counter() - start) * 1000, 2)


def get_or_create_request_id(incoming: str | None) -> str:
    """Reuse a safe incoming request ID, or create a new one."""
    if incoming and _VALID_REQUEST_ID.fullmatch(incoming):
        return incoming
    return uuid.uuid4().hex


def route_template(request: Request) -> str:
    """The route's path template, like "/v1/chat/completions".

    Metrics are labeled with this instead of the raw URL, so requests to
    random paths all count as one "unmatched" series.
    """
    for route in request.app.routes:
        match, _ = route.matches(request.scope)
        if match is Match.FULL:
            return route.path
    return UNMATCHED_ROUTE


def failure_outcome(error: BackendError) -> str:
    """A bounded label value describing why a backend attempt failed."""
    if isinstance(error, CircuitOpenError):
        return "circuit_open"
    return "retryable_failure" if error.retryable else "permanent_failure"


def routing_headers(backend: str, reason: str, fallback_from: str | None) -> dict[str, str]:
    """Headers telling the caller which backend answered, why, and if it was a fallback."""
    headers = {
        "X-InferX-Backend": backend,
        "X-InferX-Route-Reason": reason,
    }
    if fallback_from is not None:
        headers["X-InferX-Fallback-From"] = fallback_from
    return headers


def response_cost(backend: str, usage: Usage, prices: Mapping[str, Pricing]) -> float | None:
    """Estimated cost of a response, or None if the backend has no prices.

    None means unknown, not free, so it's never reported as zero.
    """
    pricing = prices.get(backend)
    if pricing is None:
        return None
    return pricing.cost_usd(usage)


@asynccontextmanager
async def lifespan(app: FastAPI) -> AsyncIterator[None]:
    """Build the router and backends at startup, close backends at shutdown."""
    settings = Settings()
    configure_logging(settings.log_level)
    gateway_config = load_gateway_config(settings)

    # Build the router first: it validates the routing rules before any
    # backend opens a connection.
    app.state.router = build_router(gateway_config)
    app.state.metrics = Metrics()
    app.state.backends = build_backends(gateway_config, metrics=app.state.metrics)
    app.state.prices = build_prices(gateway_config)
    app.state.metrics.watch_circuit_breakers(app.state.backends)
    app.state.request_timeout_seconds = gateway_config.limits.request_timeout_seconds
    logger.info(
        "inferx started",
        extra={
            "backends": sorted(app.state.backends),
            "priced_backends": sorted(app.state.prices),
            "request_timeout_seconds": app.state.request_timeout_seconds,
        },
    )
    try:
        yield
    finally:
        for backend in app.state.backends.values():
            await backend.aclose()
        logger.info("inferx stopped")


app = FastAPI(
    title="InferX",
    description=(
        "LLM inference gateway with cost-aware routing, "
        "fault tolerance, and reproducible benchmarks"
    ),
    version=APP_VERSION,
    lifespan=lifespan,
)


def finish_request(request: Request, status_code: int, start: float) -> None:
    """Record a finished request's metrics and write its "request completed" log line."""
    duration_seconds = time.perf_counter() - start
    route = route_template(request)
    metrics: Metrics = request.app.state.metrics
    metrics.http_requests.labels(
        method=request.method,
        route=route,
        status=str(status_code),
    ).inc()
    metrics.http_request_duration.labels(method=request.method, route=route).observe(
        duration_seconds
    )

    level = logging.DEBUG if request.url.path in _PROBE_PATHS else logging.INFO
    logger.log(
        level,
        "request completed",
        extra={
            "method": request.method,
            "path": request.url.path,
            "status": status_code,
            "latency_ms": round(duration_seconds * 1000, 2),
            # Set by the chat endpoint. Other routes leave these empty.
            "backend": getattr(request.state, "backend", None),
            "route_reason": getattr(request.state, "route_reason", None),
            "fallback_from": getattr(request.state, "fallback_from", None),
            "backend_latency_ms": getattr(request.state, "backend_latency_ms", None),
            # Only set on success. cost_usd stays empty for unpriced backends.
            "prompt_tokens": getattr(request.state, "prompt_tokens", None),
            "completion_tokens": getattr(request.state, "completion_tokens", None),
            "cost_usd": getattr(request.state, "cost_usd", None),
            # Only set for streams.
            "time_to_first_token_ms": getattr(request.state, "time_to_first_token_ms", None),
            "stream_outcome": getattr(request.state, "stream_outcome", None),
        },
    )


async def finish_after_body(
    body: AsyncIterator[bytes], request: Request, start: float, request_id: str
) -> AsyncIterator[bytes]:
    """Send a streamed body, then record the request once the stream has ended.

    For a stream, the endpoint returns as soon as the first chunk is ready, so
    logging at that point would report the time to the first chunk as the
    request's latency, and couldn't say how the stream ended.
    """
    try:
        async for part in body:
            yield part
    finally:
        # The middleware has already reset the request ID by the time the
        # body is sent, so this log line sets it again.
        token = set_request_id(request_id)
        try:
            finish_request(request, 200, start)
        finally:
            reset_request_id(token)


@app.middleware("http")
async def log_requests(
    request: Request,
    call_next: Callable[[Request], Awaitable[Response]],
) -> Response:
    """Give every request an ID, record its metrics, and log it when it finishes."""
    request_id = get_or_create_request_id(request.headers.get(REQUEST_ID_HEADER))
    request.state.request_id = request_id

    # Every log line written while handling this request gets this ID.
    token = set_request_id(request_id)
    try:
        start = time.perf_counter()
        response = await call_next(request)
        response.headers[REQUEST_ID_HEADER] = request_id

        if response.headers.get("content-type", "").startswith("text/event-stream"):
            # call_next returns a streaming response with a body_iterator.
            response.body_iterator = finish_after_body(  # type: ignore[attr-defined]
                response.body_iterator,  # type: ignore[attr-defined]
                request,
                start,
                request_id,
            )
            return response

        finish_request(request, response.status_code, start)
        return response
    finally:
        reset_request_id(token)


def get_router(request: Request) -> Router:
    """Provide the router created at startup.

    The endpoint only knows the Router interface, so any routing strategy
    (or a fake one in tests) works here.
    """
    return request.app.state.router


def get_backends(request: Request) -> dict[str, Backend]:
    """Provide the backends created at startup, keyed by name.

    Endpoints receive backends through this function instead of creating
    them, so tests can swap in different ones.
    """
    return request.app.state.backends


def get_prices(request: Request) -> dict[str, Pricing]:
    """Provide each priced backend's prices, keyed by backend name."""
    return request.app.state.prices


def get_request_timeout(request: Request) -> float:
    """Provide the total time budget, in seconds, for one request."""
    return request.app.state.request_timeout_seconds


def get_metrics(request: Request) -> Metrics:
    """Provide the metrics created at startup."""
    return request.app.state.metrics


@app.get("/health")
def health() -> dict[str, str]:
    """Report that the service is running.

    Load balancers, Docker, and monitoring tools call this endpoint
    to check whether the service is alive.
    """
    return {"status": "ok", "version": APP_VERSION}


@app.get("/metrics", include_in_schema=False)
def metrics_endpoint(request: Request) -> Response:
    """Current metrics in Prometheus's text format, for Prometheus to scrape."""
    metrics: Metrics = request.app.state.metrics
    return Response(content=metrics.render(), media_type=CONTENT_TYPE)


def handle_backend_error(
    error: BackendError,
    *,
    index: int,
    candidates: list[str],
    headers: dict[str, str],
    metrics: Metrics,
) -> None:
    """Count a failed attempt, then return to try the next candidate, or raise a 502.

    Only fall back when the backend's health is the problem. A permanent
    failure would likely repeat, and silently moving traffic elsewhere could
    hide a misconfiguration.
    """
    backend_name = candidates[index]
    metrics.backend_attempts.labels(backend=backend_name, outcome=failure_outcome(error)).inc()

    if error.retryable and index + 1 < len(candidates):
        next_backend = candidates[index + 1]
        metrics.fallbacks.labels(from_backend=backend_name, to_backend=next_backend).inc()
        logger.warning(
            "falling back to another backend",
            exc_info=error,
            extra={
                "backend": backend_name,
                "fallback_to": next_backend,
                "backend_status_code": error.status_code,
            },
        )
        return

    # The full error goes to the server's logs. The client only gets a
    # generic message, so internal details never leak.
    logger.warning(
        "backend request failed",
        exc_info=error,
        extra={
            "backend": backend_name,
            "retryable": error.retryable,
            "backend_status_code": error.status_code,
        },
    )
    raise HTTPException(
        status_code=status.HTTP_502_BAD_GATEWAY,
        detail="The model backend failed to respond.",
        headers=headers,
    ) from error


def deadline_exceeded(
    http_request: Request,
    decision: RouteDecision,
    request_timeout_seconds: float,
    metrics: Metrics,
) -> HTTPException:
    """Count and log a request that ran out of time, and build its 504."""
    metrics.deadlines_exceeded.labels(backend=http_request.state.backend).inc()
    logger.warning(
        "request deadline exceeded",
        extra={
            "backend": http_request.state.backend,
            "request_timeout_seconds": request_timeout_seconds,
        },
    )
    return HTTPException(
        status_code=status.HTTP_504_GATEWAY_TIMEOUT,
        detail="The request took too long to complete.",
        headers=routing_headers(
            http_request.state.backend,
            decision.reason,
            http_request.state.fallback_from,
        ),
    )


def sse_event(data: str) -> str:
    """One server-sent event."""
    return f"data: {data}\n\n"


def stream_error_event(message: str, error_type: str) -> str:
    """The event that ends a stream that failed after it started.

    The status code and headers were sent with the first chunk, so an error
    can only be reported inside the stream. It has no [DONE] after it, so
    clients can't mistake a cut-off reply for a complete one.
    """
    return sse_event(json.dumps({"error": {"message": message, "type": error_type}}))


def client_event(chunk: ChatCompletionChunk, include_usage: bool) -> str | None:
    """A chunk as the client should see it, or None to skip it.

    Backends always end with a usage chunk, which cost tracking needs. The
    client only gets usage if it asked for it with stream_options.
    """
    if not include_usage:
        if not chunk.choices:
            return None
        if chunk.usage is not None:
            chunk = chunk.model_copy(update={"usage": None})
    return sse_event(chunk.model_dump_json(exclude_none=True))


async def relay_stream(
    first: ChatCompletionChunk,
    chunks: AsyncIterator[ChatCompletionChunk],
    *,
    http_request: Request,
    backend_name: str,
    started: float,
    deadline: float,
    include_usage: bool,
    prices: Mapping[str, Pricing],
    metrics: Metrics,
) -> AsyncIterator[str]:
    """Send a committed stream to the client, chunk by chunk.

    There are no retries or fallbacks from here on: the client already has
    part of the reply, and another backend would write a different one. A
    failure ends the stream with an error event instead.

    When the stream ends, its outcome, tokens, and cost are recorded. Only a
    completed stream is charged, since the backend reports usage at the end.
    """
    # Until the stream ends some other way, assume the client went away.
    outcome = "client_disconnected"
    usage: Usage | None = None
    try:
        chunk = first
        while True:
            if chunk.usage is not None:
                usage = chunk.usage
            event = client_event(chunk, include_usage)
            if event is not None:
                yield event
            try:
                # The same deadline as the whole request. It never spans a
                # yield, so the time the client takes to read doesn't count.
                async with asyncio.timeout_at(deadline):
                    chunk = await anext(chunks)
            except StopAsyncIteration:
                break
        outcome = "completed"
        yield sse_event(DONE)
    except BackendError as error:
        outcome = "backend_error"
        logger.warning(
            "stream interrupted",
            exc_info=error,
            extra={"backend": backend_name, "retryable": error.retryable},
        )
        yield stream_error_event("The model backend failed during the response.", "backend_error")
    except TimeoutError:
        outcome = "deadline_exceeded"
        metrics.deadlines_exceeded.labels(backend=backend_name).inc()
        logger.warning("request deadline exceeded during stream", extra={"backend": backend_name})
        yield stream_error_event("The request took too long to complete.", "deadline_exceeded")
    finally:
        # Close the backend's stream (and its connection) on every path,
        # including a client that disconnects.
        await chunks.aclose()

        metrics.streams.labels(backend=backend_name, outcome=outcome).inc()
        state = http_request.state
        state.stream_outcome = outcome
        state.backend_latency_ms = elapsed_ms(started)
        if outcome == "completed" and usage is not None:
            cost_usd = response_cost(backend_name, usage, prices)
            metrics.record_usage(
                backend_name, usage.prompt_tokens, usage.completion_tokens, cost_usd
            )
            state.prompt_tokens = usage.prompt_tokens
            state.completion_tokens = usage.completion_tokens
            state.cost_usd = cost_usd


async def start_stream(
    chat_request: ChatCompletionRequest,
    http_request: Request,
    decision: RouteDecision,
    candidates: list[str],
    backends: dict[str, Backend],
    deadline: float,
    request_timeout_seconds: float,
    prices: Mapping[str, Pricing],
    metrics: Metrics,
) -> StreamingResponse:
    """Open a stream from the first candidate that sends a first chunk.

    Until a first chunk arrives nothing has been sent to the client, so
    retries, fallbacks, and the deadline work exactly as for a normal request
    and end in a 502 or 504. The first chunk is the commit point.
    """
    start = time.perf_counter()
    try:
        # Enforces the deadline and tells the retry wrappers about it, so they
        # can skip a retry that couldn't finish in time.
        async with deadline_scope(deadline):
            for index, backend_name in enumerate(candidates):
                fallback_from = decision.backend if index > 0 else None
                http_request.state.backend = backend_name
                http_request.state.fallback_from = fallback_from
                headers = routing_headers(backend_name, decision.reason, fallback_from)

                chunks = backends[backend_name].stream(chat_request)
                try:
                    first = await anext(chunks)
                except StopAsyncIteration:
                    empty = BackendError(f"backend '{backend_name}' sent an empty stream")
                    handle_backend_error(
                        empty, index=index, candidates=candidates, headers=headers, metrics=metrics
                    )
                    continue
                except BackendError as error:
                    await chunks.aclose()
                    handle_backend_error(
                        error, index=index, candidates=candidates, headers=headers, metrics=metrics
                    )
                    continue
                break
            else:
                # The loop always breaks or raises, because there is always at
                # least one candidate. This line only exists to make that explicit.
                raise AssertionError("no backend candidates")
    except TimeoutError as error:
        raise deadline_exceeded(http_request, decision, request_timeout_seconds, metrics) from error
    finally:
        http_request.state.backend_latency_ms = elapsed_ms(start)

    metrics.backend_attempts.labels(backend=backend_name, outcome="success").inc()
    # Time to first token, from the request's arrival: what a user waits
    # before anything appears, including any retries and fallbacks.
    time_to_first_token = time.perf_counter() - start
    metrics.time_to_first_token.labels(backend=backend_name).observe(time_to_first_token)
    http_request.state.time_to_first_token_ms = round(time_to_first_token * 1000, 2)

    options = chat_request.stream_options
    body = relay_stream(
        first,
        chunks,
        http_request=http_request,
        backend_name=backend_name,
        started=start,
        deadline=deadline,
        include_usage=options is not None and options.include_usage,
        prices=prices,
        metrics=metrics,
    )
    return StreamingResponse(
        body, media_type="text/event-stream", headers={**headers, **STREAM_HEADERS}
    )


@app.post("/v1/chat/completions", response_model=ChatCompletionResponse)
async def chat_completions(
    chat_request: ChatCompletionRequest,
    http_request: Request,
    response: Response,
    router: Annotated[Router, Depends(get_router)],
    backends: Annotated[dict[str, Backend], Depends(get_backends)],
    prices: Annotated[dict[str, Pricing], Depends(get_prices)],
    request_timeout_seconds: Annotated[float, Depends(get_request_timeout)],
    metrics: Annotated[Metrics, Depends(get_metrics)],
) -> ChatCompletionResponse | StreamingResponse:
    """Route a chat request to a backend, falling back if it keeps failing.

    Everything (retries, backoff waits, and fallbacks) must finish within
    the request's time budget, or the request ends with a 504. With
    "stream": true, the reply is sent as server-sent events.
    """
    try:
        decision = router.route(chat_request)
    except UnknownModelError as error:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Unknown model '{chat_request.model}'. Use 'auto' or a configured backend name.",
        ) from error

    http_request.state.route_reason = decision.reason
    http_request.state.backend = decision.backend
    http_request.state.fallback_from = None

    # The routed backend first, then any fallbacks, in order.
    candidates = [decision.backend, *decision.fallbacks]
    # One absolute deadline for the whole request, so it also covers a stream
    # after its first chunk.
    deadline = asyncio.get_running_loop().time() + request_timeout_seconds

    if chat_request.stream:
        return await start_stream(
            chat_request,
            http_request,
            decision,
            candidates,
            backends,
            deadline,
            request_timeout_seconds,
            prices,
            metrics,
        )

    start = time.perf_counter()
    try:
        # Enforces the deadline and tells the retry wrappers about it, so they
        # can skip a retry that couldn't finish in time.
        async with deadline_scope(deadline):
            for index, backend_name in enumerate(candidates):
                fallback_from = decision.backend if index > 0 else None

                # Shared with the logging middleware, which writes them in its log line.
                http_request.state.backend = backend_name
                http_request.state.fallback_from = fallback_from
                headers = routing_headers(backend_name, decision.reason, fallback_from)

                try:
                    result = await backends[backend_name].complete(chat_request)
                except BackendError as error:
                    handle_backend_error(
                        error, index=index, candidates=candidates, headers=headers, metrics=metrics
                    )
                    continue

                metrics.backend_attempts.labels(backend=backend_name, outcome="success").inc()

                # Charge the backend that actually answered, which after a
                # fallback is not the one the router picked.
                usage = result.usage
                cost_usd = response_cost(backend_name, usage, prices)
                metrics.record_usage(
                    backend_name, usage.prompt_tokens, usage.completion_tokens, cost_usd
                )
                http_request.state.prompt_tokens = usage.prompt_tokens
                http_request.state.completion_tokens = usage.completion_tokens
                http_request.state.cost_usd = cost_usd
                if cost_usd is not None:
                    headers[COST_HEADER] = format_cost_usd(cost_usd)

                response.headers.update(headers)
                return result

            # The loop always returns or raises, because there is always at least
            # one candidate. This line only exists to make that explicit.
            raise AssertionError("no backend candidates")
    except TimeoutError as error:
        # The budget ran out. asyncio.timeout already cancelled whatever was
        # in progress (an HTTP call, a backoff wait), all the way down.
        raise deadline_exceeded(http_request, decision, request_timeout_seconds, metrics) from error
    finally:
        http_request.state.backend_latency_ms = elapsed_ms(start)
