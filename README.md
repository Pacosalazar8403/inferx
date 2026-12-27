# InferX

[![CI](https://github.com/Pacosalazar8403/inferx/actions/workflows/ci.yml/badge.svg)](https://github.com/Pacosalazar8403/inferx/actions/workflows/ci.yml)

An LLM inference gateway with cost-aware routing, fault tolerance, and reproducible benchmarks.

> **Status:** working end to end. Features listed under *Planned* are not built yet.

## What it does

InferX sits between client applications and multiple language model backends. Each request is routed to a backend by a configurable strategy (by prompt length, or to the cheapest backend that fits), while the gateway handles failures and records latency, token usage, and estimated cost for every request.

### Current features

- OpenAI-compatible `POST /v1/chat/completions` endpoint (subset of the format)
- Streaming with `"stream": true`: the reply arrives as server-sent events in OpenAI's chunk format, with retries and fallback only until the first chunk (see [Streaming](#streaming))
- Multiple backends at once, described in a TOML config file
- Two routing strategies behind one `Router` interface, chosen in the config; with `"model": "auto"` the router decides, and clients can also name a backend directly
  - Length router (the default and the baseline): short prompts go to a small backend and long prompts go to a large one
  - Cost router: each request goes to the cheapest candidate backend whose context window fits the estimated prompt plus the reply allowance; the other fitting candidates become fallbacks, cheapest first
- Retries with exponential backoff and full jitter for transient failures (timeouts, connection errors, connections the server drops without answering, `408`, `429`, `5xx`); permanent failures (other `4xx`, malformed responses) are never retried
- Fallback to other backends, in a configured order (or cheapest first with the cost router), when the routed backend keeps failing with transient errors (only for `"auto"` requests)
- Circuit breakers per backend: after repeated failures, a backend is skipped instantly for a cooldown period, then tested with a single probe request before traffic returns
- A total time budget per request across retries, backoff waits, and fallbacks; when it runs out, in-progress work is cancelled and the client gets a `504`. A retry whose wait would outlast the budget is skipped, so the time left goes to a fallback instead
- Cost tracking: per-backend prices (US dollars per million input and output tokens) in the config, with the estimated cost of every successful response in an `X-InferX-Cost` header, the request log, and a Prometheus counter. Backends without prices report unknown cost, never zero
- Prometheus metrics at `/metrics`: request rate and latency histograms, backend outcomes, retries, fallbacks, deadlines, current circuit breaker states, tokens, estimated cost, time to first token, and how streams ended
- Docker Compose setup that runs InferX and Prometheus together, with a traffic script to try it out
- An open-loop load generator and rate sweep script, with measured results and their method in [`benchmarks/`](benchmarks/README.md)
- Router evaluation with [TrustBench](https://github.com/Pacosalazar8403/trustbench): a script that runs both routers over the same questions and compares answer quality and cost (see [Router evaluation](#router-evaluation))
- `X-InferX-Backend`, `X-InferX-Route-Reason`, and `X-InferX-Fallback-From` response headers show which backend answered, why, and whether it was a fallback, including on failures; `X-InferX-Cost` shows the estimated cost of a successful response
- Structured JSON logs with one line per request: request ID, status, route decision, fallback, total latency, backend latency, token counts, and estimated cost, plus time to first token and how the stream ended for streams
- Request IDs on every log line, including retries, fallbacks, circuit breaker changes, and deadlines, generated per request or reused from a safe incoming `X-Request-ID` header, and returned to the caller
- OpenAI-compatible HTTP backend that works with Ollama, vLLM, and hosted model APIs
- Mock backend with simulated latency and forced failures (retryable or permanent), used for tests and CI
- Strict config validation at startup: typos, unknown backend types, duplicate names, invalid retry, fallback, circuit breaker, time limit, or price settings, backend timeouts longer than the request budget, and missing API key variables are rejected before the server accepts traffic
- Clear errors: `422` for invalid requests, `404` for unknown models, `502` when backends fail, `504` when the time budget runs out (full details go to the server logs, not to the client)
- Docker image: multi-stage build with locked dependencies, runs as a non-root user, and has a built-in health check
- `/health` endpoint and auto-generated OpenAPI docs
- Automated tests with pytest, plus Docker, Compose, and Prometheus config checks, run in CI on every pull request

### Planned

- Repeated benchmark runs per configuration, to separate small effects from run-to-run variation
- Multiple worker processes with shared metrics and circuit breaker state
- Ollama in its own container in the Compose setup
- Grafana dashboards for the metrics
- Routing by cost budget and latency target
- A router that uses a quality signal, not only price and context size, evaluated the same way
- Per-key rate limiting and response caching (Redis)
- Persistent usage and cost history per client (PostgreSQL)

## Benchmarks

Measured with InferX's own open-loop load generator against zero-latency mock backends, so these numbers describe the gateway itself, not model performance. One Uvicorn worker on a laptop (i7-12650H, WSL2), with InferX and the generator pinned to separate CPUs. The full method, all raw results, and the limitations are in [`benchmarks/README.md`](benchmarks/README.md).

| target rps | p50 ms | p95 ms | p99 ms | success |
|---|---|---|---|---|
| 100 | 4.49 | 5.98 | 6.68 | 100.0% |
| 200 | 4.41 | 8.09 | 15.32 | 100.0% |
| 240 | 5.2 | 7.72 | 28.47 | 100.0% |
| 260 | 7 | 31.47 | 92.1 | 100.0% |
| 280 | 119.28 | 807.06 | 863.17 | 100.0% |
| 320 | 2683.65 | 4195.16 | 4305.68 | 100.0% |

- **Capacity is about 270 requests per second on one process.** Below that, the median stays near 5 ms; above it, requests queue and latency grows by orders of magnitude.
- **p99 rises well before the median.** Between 200 and 240 requests per second, p50 barely moves while p99 roughly quadruples.
- **Logging volume matters more than its CPU cost.** Logging every request produced about 370 bytes per request, roughly 8.6 GB per day at full capacity from one instance. Its CPU cost below capacity was too small to separate from run-to-run variation with one run per configuration.
- **The gateway is unlikely to be the bottleneck with real models.** A local GPU serves a handful of model requests per second, about 100 times fewer than InferX's measured capacity.

Run your own sweep against a running InferX:

```bash
scripts/rate_sweep.sh benchmarks/results/my-run
```

## Router evaluation

Does routing to the cheapest model that fits save money without hurting answers? Both routers were evaluated with [TrustBench](https://github.com/Pacosalazar8403/trustbench), a statistical regression gate for LLM systems, on its 158 dev questions about UCCS policies. Each prompt holds 5 retrieved document chunks and asks for an answer from them only, or an exact "the documents don't say" sentence when they don't contain it.

- **Setup:** llama3.2:1b and llama3.2:3b on Ollama, on one laptop. [`config/eval-length.toml`](config/eval-length.toml) and [`config/eval-cost.toml`](config/eval-cost.toml) differ only in `[routing]`.
- **Method:** [`scripts/eval_routers.sh`](scripts/eval_routers.sh) starts InferX with each config, sends every question through it with `"model": "auto"`, records the backend, route reason, and `X-InferX-Cost` of every answer, and runs TrustBench's comparison (McNemar's exact test on the 43 questions its deterministic scorers can grade). Raw outputs are in [`benchmarks/router-eval/`](benchmarks/router-eval/), and the answers are committed in TrustBench.
- **Sanity checks:** the length router matched 3B called directly, and the cost router matched 1B called directly, with no disagreements on the 43 graded questions. Going through the gateway didn't change a single result.

| Router | Routed to | Graded questions passed | Unanswerable questions handled | Cost of 158 answers* |
|---|---|---|---|---|
| Length | 3B for all 158 | 24 / 43 (56%) | 7 / 9 | $0.0396 |
| Cost | 1B for all 158 | 12 / 43 (28%) | 2 / 9 | $0.0136 |

\* Hypothetical prices. Both models run locally for free, so the configs price 1B at $0.10 / $0.20 and 3B at $0.30 / $0.60 per million input / output tokens. The saving depends on that 3 to 1 ratio; the routing and token counts don't.

- **The cost router cut the cost by two thirds and is a significant regression.** It won 0 and lost 12 graded questions (p = 0.0005), and the paired bootstrap puts the change at -27.9 points (95% interval -41.9 to -14.0). TrustBench's gate would block it.
- **The largest group of losses (5 of 12) was questions the documents don't answer.** 3B says so for 7 of 9 of them; 1B makes up an answer for 7 of 9. The cheap model's failure is overconfidence, not just weaker answers.
- **Each router sent everything to one model.** Every prompt is longer than the length router's 200-character threshold, so all of them went to 3B, and 1B's context window fits every prompt plus a 512-token reply, so the cost router sent all of them to 1B (157 as the cheapest fit, and one as `largest_context`, where the rough token estimate overshot both windows). So this result also restates 1B against 3B.
- **Conclusion:** price and context size alone aren't a safe basis for routing on this task. A router needs a quality signal, and a router that splits traffic is the next thing to evaluate.
- **It also found a bug.** One request failed with a `502` when Ollama dropped the connection mid-request, because InferX treated that error (httpx's `RemoteProtocolError`) as permanent and didn't retry it. It went through on a rerun, and dropped connections are now retried.

Limitations: one run of each router on one laptop; 43 of 158 questions graded automatically, so the result holds for factual lookups and unanswerable questions, not for prose answers; hypothetical prices; and InferX sends no seed, so determinism relies on temperature 0 (the sanity checks matched the seeded direct runs).

To rerun it (Ollama running with both models, and a TrustBench checkout with its corpus built):

```bash
TRUSTBENCH_DIR=~/projects/trustbench scripts/eval_routers.sh benchmarks/router-eval
```

## Quickstart

Requirements: [uv](https://docs.astral.sh/uv/), which installs the correct Python version automatically.

```bash
git clone https://github.com/Pacosalazar8403/inferx.git
cd inferx
uv sync
uv run uvicorn inferx.app:app --reload --no-access-log
```

Without a config file, InferX starts with two mock backends (`mock-small` and `mock-large`). In another terminal:

```bash
curl -s -i http://127.0.0.1:8000/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{"model": "auto", "messages": [{"role": "user", "content": "Hello InferX"}]}'
```

The `x-inferx-backend`, `x-inferx-route-reason`, `x-inferx-cost`, and `x-request-id` headers show which backend handled the request, why, its estimated cost in US dollars, and the ID to search for in the logs. The built-in mock backends have made-up prices, so the cost header works without any setup. Interactive API docs are available at http://127.0.0.1:8000/docs, and metrics at http://127.0.0.1:8000/metrics.

To stream the reply, add `"stream": true`. `-N` makes curl print each event as it arrives:

```bash
curl -s -N http://127.0.0.1:8000/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{"model": "auto", "stream": true, "messages": [{"role": "user", "content": "Hello InferX"}]}'
```

Each event is a `chat.completion.chunk` holding the next piece of the reply, and the stream ends with `data: [DONE]`.

### Using real models with Ollama

Install [Ollama](https://ollama.com), download two sizes of the same model family, and start InferX with the example config:

```bash
ollama pull llama3.2:1b
ollama pull llama3.2:3b
INFERX_CONFIG_PATH=config/ollama.toml uv run uvicorn inferx.app:app --reload --no-access-log
```

Short prompts now go to `llama3.2:1b` and longer prompts to `llama3.2:3b`. If one model keeps failing, requests fall back to the other.

To route by cost instead, use [`config/ollama-cost.toml`](config/ollama-cost.toml). Both local models cost `0` per token, so the 1B model handles every request that fits its context window; give the models different prices to see the router trade cost against size.

## Monitoring with Prometheus

[`compose.yaml`](compose.yaml) runs InferX and Prometheus together. InferX uses [`config/compose-demo.toml`](config/compose-demo.toml): a fast `small` mock backend, a slower `large` one, and a `broken` one that always fails and is only used when a request names it.

```bash
docker compose up --build -d
docker compose ps
```

- InferX: http://127.0.0.1:8000
- Prometheus: http://127.0.0.1:9090 (scrape status at http://127.0.0.1:9090/targets)

Both are published only to your own machine. The services share a private Compose network, so Prometheus reaches InferX by its service name, `inferx:8000`. Prometheus starts only after InferX passes its health check, and its data is kept in the `prometheus-data` volume, so history survives restarts.

Send a mix of traffic (6 short prompts, 3 long prompts, and 1 request to `broken` out of every 10):

```bash
scripts/demo_traffic.sh
REQUESTS=500 scripts/demo_traffic.sh
```

Then try the example queries from the [Metrics](#metrics) section at http://127.0.0.1:9090/query.

Stop everything with `docker compose down`. Add `-v` to also delete the Prometheus data volume.

### Observed in the Compose demo

One run of `scripts/demo_traffic.sh` (200 requests) returned 180 `200` responses and 20 `502` responses. Querying `sum by (backend, outcome) (inferx_backend_attempts_total)` afterward showed:

| Backend | Outcome | Count |
|---|---|---|
| `small` | `success` | 120 |
| `large` | `success` | 60 |
| `broken` | `retryable_failure` | 5 |
| `broken` | `circuit_open` | 15 |

Every short prompt went to `small` and every long prompt to `large`. The first 5 requests to `broken` failed after their retries, which reached the circuit breaker's `failure_threshold` of 5, so the remaining 15 were rejected without calling the backend. Requests that named `broken` directly did not fall back, so they returned `502`. These are mock backends, so the numbers show behavior, not real model performance.

## Running with Docker

Build the image:

```bash
docker build -t inferx:dev .
```

Run it with the built-in mock backends:

```bash
docker run --rm -p 127.0.0.1:8000:8000 inferx:dev
```

`-p 127.0.0.1:8000:8000` publishes the port only to your own machine. Plain `-p 8000:8000` would expose InferX to every network the machine is connected to.

The image:

- uses a multi-stage build, so uv and build caches never reach the final image
- installs exactly the versions in `uv.lock`
- runs as an unprivileged `inferx` user, not root
- has a `HEALTHCHECK` that calls `/health`, so `docker ps` shows whether the container is healthy

### Reaching Ollama from the container

Every container has its own network, so inside the container `127.0.0.1` means the container itself, not your machine. With the example config, InferX can't reach an Ollama server running on your machine, and requests fail with `502` after retries and fallback.

For local development on Linux, share your machine's network with `--network host`:

```bash
docker run --rm --network host -e INFERX_CONFIG_PATH=config/ollama.toml inferx:dev \
  uvicorn inferx.app:app --host 127.0.0.1 --port 8000 --no-access-log
```

With host networking, the container has no network boundary of its own, so the command is overridden to listen only on `127.0.0.1`. Running Ollama in its own container on the Compose network is the planned long-term setup.

## How failures are handled

Each backend is wrapped in layers, from the outside in:

```
CircuitBreakerBackend  ->  RetryingBackend  ->  backend (Ollama, vLLM, mock, ...)
```

1. **Circuit breaker:** if the backend's circuit is open, fail immediately without calling it
2. **Retries:** on a transient failure, wait (exponential backoff with full jitter) and try again, up to `max_attempts`
3. **Fallback:** if the backend still fails with a transient error, the endpoint tries the next fallback backend
4. **Deadline:** all of the above must finish within `request_timeout_seconds`. If time runs out, whatever is in progress (an HTTP call or a backoff wait) is cancelled, and the client gets a `504`. The retry layer also knows the deadline: when the wait before a retry would reach it, the retry is skipped and the request moves on to its fallbacks right away

Each layer only counts a failure as "unhealthy" if it's transient. Permanent failures (like a `400` caused by the request) are not retried, don't trigger fallback, and count as a healthy response for the circuit breaker, since the backend did respond. A cancelled request (for example, from the deadline) doesn't count for or against a backend's health.

There are two kinds of timeout:

- **`timeout_seconds`** (per backend): how long one attempt may take
- **`request_timeout_seconds`** (per request): the total budget for every attempt, wait, and fallback

The circuit breaker has three states:

- **closed:** requests go through, and consecutive failures are counted
- **open:** after `failure_threshold` requests in a row fail (each after its retries), requests skip the backend for `cooldown_seconds`
- **half-open:** after the cooldown, exactly one probe request is sent. If it succeeds the circuit closes; if it fails the circuit opens again

## Streaming

With `"stream": true`, the reply is sent as server-sent events (`text/event-stream`) in OpenAI's chunk format, ending with `data: [DONE]`. Clients that also send `"stream_options": {"include_usage": true}` get a last chunk with the token counts, as in OpenAI's API.

Streaming changes one thing about failures: once the first chunk has been sent, the status code and headers are already on their way to the client. So **the first chunk is the commit point**:

- **Before the first chunk,** nothing has been sent, so retries, fallback, circuit breakers, and the deadline work exactly as for any request, and a failure is a normal `502` or `504` with the usual headers.
- **After the first chunk,** there are no retries or fallbacks: the client already has part of one model's reply, and another attempt would write a different one. If the backend fails or the time budget runs out, InferX sends a last event, `data: {"error": {"message": ..., "type": "backend_error"}}` (or `"deadline_exceeded"`), and no `[DONE]`, so clients can tell the reply was cut off.
- **One time budget** (`request_timeout_seconds`) covers the whole request, stream included. For OpenAI-compatible backends, `timeout_seconds` limits each wait between chunks, so a model that keeps streaming isn't cut off just for being slow overall.
- **Cost comes at the end.** Headers are sent before the reply exists, so streams have no `X-InferX-Cost` header. Tokens and cost come from the backend's last chunk, and go in the log line and the metrics when the stream completes.
- **The log line is written when the stream ends,** with the whole duration and how it ended: `completed`, `backend_error`, `deadline_exceeded`, or `client_disconnected`.

Measured once through InferX on a laptop (RTX 3060 Laptop GPU, 6 GB) with Ollama, warm models, and the prompt "In five sentences, explain what a circuit breaker does in software.":

| Model | First token | Whole reply | Tokens out | Outcome |
|---|---|---|---|---|
| `llama3.2:1b` | 20 ms | 1,193 ms | 170 | `completed` |
| `llama3.2:3b` | 44 ms | 1,250 ms | 112 | `completed` |
| `llama3.2:3b`, client hung up after 1 s | 65 ms | 1,000 ms | not charged | `client_disconnected` |

With streaming, text starts appearing after tens of milliseconds instead of after the whole reply. Ollama reports usage at the end of a stream, so streamed requests are charged like any other.

## Observed behavior with real models

A manual run with `ollama-small` pointed at an unused port (so it always fails), retries with a `0.5` second base delay, and a circuit breaker that opens after 2 failures. Four identical short prompts were sent in a row:

| Request | Time | What happened |
|---|---|---|
| 1 | 24.99 s | Retries on the failing backend, then fallback to `llama3.2:3b`, which was not loaded yet (cold start) |
| 2 | 1.13 s | Retries on the failing backend, then fallback to the warm `llama3.2:3b`. The circuit opened after this request |
| 3 | 0.15 s | Circuit open: the failing backend was skipped, straight to `llama3.2:3b` |
| 4 | 0.18 s | Same as request 3 |

Requests 2 to 4 are the fair comparison, since the model was warm for all of them. Request 1 is dominated by loading the model onto the GPU. This is a single run on one laptop (RTX 3060 Laptop GPU, 6 GB), not a benchmark.

## Metrics

`GET /metrics` serves metrics in Prometheus's text format:

| Metric | Type | Labels | Meaning |
|---|---|---|---|
| `inferx_http_requests_total` | counter | `method`, `route`, `status` | HTTP requests handled |
| `inferx_http_request_duration_seconds` | histogram | `method`, `route` | Time to handle each request |
| `inferx_backend_attempts_total` | counter | `backend`, `outcome` | Requests sent to each backend (after its retries), by `success`, `retryable_failure`, `permanent_failure`, or `circuit_open` |
| `inferx_backend_retries_total` | counter | `backend` | Retries of transient failures |
| `inferx_backend_retries_skipped_total` | counter | `backend` | Retries skipped because their wait would outlast the request's time budget |
| `inferx_fallbacks_total` | counter | `from_backend`, `to_backend` | Requests moved to another backend |
| `inferx_deadline_exceeded_total` | counter | `backend` | Requests that ran out of their time budget |
| `inferx_circuit_breaker_state` | gauge | `backend`, `state` | `1` for each backend's current circuit state (`closed`, `open`, `half_open`), `0` for the others |
| `inferx_tokens_total` | counter | `backend`, `kind` | Tokens in successful responses, by `prompt` or `completion`, as reported by the backend that answered |
| `inferx_cost_usd_total` | counter | `backend` | Estimated cost of successful responses, in US dollars. Backends without prices are not counted |
| `inferx_time_to_first_token_seconds` | histogram | `backend` | For streams, the time from the request's arrival to its first chunk, including retries and fallbacks |
| `inferx_streams_total` | counter | `backend`, `outcome` | Streams after their first chunk, by how they ended: `completed`, `backend_error`, `deadline_exceeded`, or `client_disconnected` |

Labels only ever hold a small, fixed set of values. Requests to unknown paths are counted under `route="unmatched"` rather than their raw path, so random URLs can't create unlimited time series. The latency buckets span 10 milliseconds to 60 seconds, since model requests range from milliseconds to a cold start of about 25 seconds.

Example Prometheus queries:

```promql
# Requests per second over the last 5 minutes, by status
sum by (status) (rate(inferx_http_requests_total[5m]))

# p95 latency of chat requests
histogram_quantile(0.95, sum by (le) (rate(inferx_http_request_duration_seconds_bucket{route="/v1/chat/completions"}[5m])))

# What happened at each backend
sum by (backend, outcome) (inferx_backend_attempts_total)

# p95 time to first token for streams
histogram_quantile(0.95, sum by (le) (rate(inferx_time_to_first_token_seconds_bucket[5m])))

# Streams that didn't complete, by how they ended
sum by (outcome) (rate(inferx_streams_total{outcome!="completed"}[5m]))

# Estimated spend per backend over the last hour, in US dollars
sum by (backend) (increase(inferx_cost_usd_total[1h]))

# Backends whose circuit is open right now
inferx_circuit_breaker_state{state="open"} == 1
```

`/health` and `/metrics` requests are counted in the metrics but logged at `DEBUG`, so frequent health checks and scrapes don't flood the logs.

## Logs

InferX writes JSON logs to the terminal, one object per line. Every log line written while handling a request includes that request's ID. Every request produces one `request completed` line, for example:

```json
{"timestamp": "2026-11-04T23:24:02.285421+00:00", "level": "INFO", "logger": "inferx.app", "message": "request completed", "request_id": "juan-test-002", "method": "POST", "path": "/v1/chat/completions", "status": 200, "latency_ms": 269.69, "backend": "ollama-small", "route_reason": "short_prompt", "fallback_from": null, "backend_latency_ms": 267.84, "prompt_tokens": 31, "completion_tokens": 9, "cost_usd": 0.0}
```

`latency_ms` is the total time inside InferX, and `backend_latency_ms` is the time spent waiting on backends (including retries and fallbacks), so the difference is the gateway's own overhead. `backend` is the backend that answered (or was being tried when the request ended), and `fallback_from` is the routed backend it replaced, if any. `prompt_tokens` and `completion_tokens` come from the backend's response, and `cost_usd` is the estimated cost, charged to the backend that answered. They're empty when the request failed, and `cost_usd` is also empty when that backend has no prices.

For a stream, the line is written when the stream ends, so `latency_ms` covers the whole stream. Two more fields are set: `time_to_first_token_ms`, the time to the first chunk (including retries and fallbacks), and `stream_outcome`, which is `completed`, `backend_error`, `deadline_exceeded`, or `client_disconnected`. Tokens and cost are only set for completed streams.

Other log lines:

- `retrying backend request`: a transient failure is being retried, with the attempt number, the wait before the next attempt, and the backend's status code
- `skipping retry, not enough time left`: a retry was skipped because its wait would reach the deadline, with the wait, the time that was left, and the backend's status code
- `falling back to another backend`: a backend kept failing with transient errors (or its circuit was open), with the failing backend, the next one to try, and the full error
- `backend request failed`: the request failed for good, with the full error, whether it was `retryable`, and the backend's status code
- `request deadline exceeded`: the time budget ran out, with the backend being tried and the budget
- `circuit breaker state changed`: a backend's circuit moved between `closed`, `open`, and `half_open`

`--no-access-log` turns off Uvicorn's plain-text request lines, since the JSON request logs replace them.

## Configuration

InferX reads these environment variables:

| Variable | Default | Description |
|---|---|---|
| `INFERX_CONFIG_PATH` | none | Path to a TOML config file. Without one, InferX uses two built-in mock backends. |
| `INFERX_LOG_LEVEL` | `INFO` | `DEBUG`, `INFO`, `WARNING`, or `ERROR` |

In Docker, pass them with `-e`, for example `-e INFERX_CONFIG_PATH=config/ollama.toml`. The image includes the `config` folder at `/app/config`.

The config file lists the backends, the routing rules, the retry policy, the circuit breaker settings, and the time limits. See [`config/ollama.toml`](config/ollama.toml) for a complete example.

```toml
[routing]
small_backend = "ollama-small"
large_backend = "ollama-large"
max_small_prompt_chars = 200
fallback_backends = ["ollama-large", "ollama-small"]

[retry]
max_attempts = 3
base_delay_seconds = 0.1
max_delay_seconds = 2.0

[circuit_breaker]
failure_threshold = 5
cooldown_seconds = 30.0

[limits]
request_timeout_seconds = 60.0

[[backends]]
type = "openai"
name = "ollama-small"
base_url = "http://127.0.0.1:11434/v1"
model = "llama3.2:1b"

[backends.pricing]
usd_per_million_input_tokens = 0
usd_per_million_output_tokens = 0
```

Backend types:

- `mock`: fields `name`, optional `latency_seconds`, optional `fail`, optional `retryable_failures` (default true)
- `openai`: fields `name`, `base_url`, `model`, optional `timeout_seconds` (default 30, at most `request_timeout_seconds`), optional `api_key_env`
- Both types: optional `max_context_tokens`, the most tokens (prompt plus reply) one request may use; required for cost router candidates. Use the window the server actually serves, which can be smaller than the model's maximum (Ollama's comes from its `num_ctx` option)

Routing settings:

- `strategy` (optional): `"length"` (the default) or `"cost"`

With `strategy = "length"`:

- `small_backend`, `large_backend`, `max_small_prompt_chars`: where `"auto"` requests go, by prompt length
- `fallback_backends` (optional): backends to try, in order, when the routed backend keeps failing with transient errors. The routed backend is skipped. Leave it out to disable fallback.

With `strategy = "cost"`:

- `candidates`: the backends `"auto"` requests may go to. Each one needs a `[backends.pricing]` table and `max_context_tokens`, which are checked at startup. Backends left out (like a test backend) are only used when a request names them
- `default_output_tokens` (optional): the reply size assumed for requests without `max_tokens`, from 1 to 4096 (default 512)
- Fallbacks aren't configured: they're the other candidates that fit, from cheapest to most expensive, so `fallback_backends` is rejected

For each `"auto"` request, the cost router estimates the prompt at one token per 4 characters and adds the reply allowance (`max_tokens`, or `default_output_tokens`). Candidates whose context window holds that total are ranked by estimated cost, using the same formula as the `X-InferX-Cost` header; ties keep the order of `candidates`. If no candidate fits, the request goes to the one with the largest context window instead of being rejected, since the token count is only an estimate. The route reason is `cheapest_fit` or `largest_context`.

```toml
[routing]
strategy = "cost"
candidates = ["ollama-small", "ollama-large"]
default_output_tokens = 512

[[backends]]
type = "openai"
name = "ollama-small"
base_url = "http://127.0.0.1:11434/v1"
model = "llama3.2:1b"
max_context_tokens = 2048

[backends.pricing]
usd_per_million_input_tokens = 0
usd_per_million_output_tokens = 0
```

Retry settings (all optional, applied to every backend):

- `max_attempts`: total attempts including the first, from 1 to 10 (default 3)
- `base_delay_seconds`: the first backoff cap (default 0.1); each later cap doubles
- `max_delay_seconds`: the largest backoff cap (default 2.0)

Each wait is a random amount between zero and the current cap ("full jitter"), so retries from many requests spread out instead of arriving at the same moment.

Retries never wait past the request's deadline (`request_timeout_seconds`). If the wait before a retry would end at or after it, the retry could never run, so it's skipped, and the request moves on to its fallbacks with the time that's left instead of sleeping until it's cancelled.

Circuit breaker settings (all optional, applied to every backend):

- `failure_threshold`: consecutive failed requests (each after its retries) before the circuit opens (default 5)
- `cooldown_seconds`: how long the circuit stays open before a probe request is allowed (default 30)

Limits (optional):

- `request_timeout_seconds`: total time budget per request, up to 600 (default 60). The default leaves room for a model's cold start, which took about 25 seconds in local testing.

Prices (optional, per backend), in a `[backends.pricing]` table placed right after its `[[backends]]` entry:

- `usd_per_million_input_tokens` and `usd_per_million_output_tokens`: both required when the table is present, at least 0, and finite
- Leave the table out when a backend's price isn't known. Its cost is then reported as unknown (no `X-InferX-Cost` header, no cost metric), not as zero, so it never looks like the cheapest option. Local models like Ollama have no per-token charge, so the example config prices them at `0`

API keys never go in the config file. Set `api_key_env` to the name of an environment variable, and InferX reads the key from that variable at startup.

The `max_small_prompt_chars` threshold in the example is a starting guess, not a tuned value. Choosing it from measured cost and quality data is part of the planned work.

## Known limitations

- **One worker process.** Measured capacity is about 270 requests per second. Running several workers would raise it, but each worker would have its own metrics registry and circuit breakers, so Prometheus would see per-worker numbers and circuits would open independently in each one.
- **A retry is skipped only when its wait alone would reach the deadline.** InferX can't know how long the attempt itself will take, so a retry that starts with little time left can still be cancelled partway through.
- **Circuit breaker state is per process and in memory.** A restart resets every circuit to closed.
- **The circuit breaker counts consecutive failures.** A backend that fails intermittently (for example, every other request) never trips it. A failure rate over a time window would catch that case.
- **The circuit breaker metric shows the last known state.** A circuit only moves from `open` to `half_open` when a request arrives after its cooldown, so with no traffic, the metric keeps reporting `open`.
- **`/metrics` and the Prometheus UI have no authentication.** Metrics reveal backend names and traffic patterns. Both are published only to `127.0.0.1` in the Compose setup; anything exposed beyond a private network would need access control.
- **Benchmarks are one run per configuration on one laptop,** against mock backends. See [`benchmarks/README.md`](benchmarks/README.md) for the full list of caveats.
- **The Compose setup uses mock backends.** Prometheus scrapes every 5 seconds to make the demo feel live; 15 to 60 seconds is more typical in production.
- **Permanent failures don't fall back.** This is deliberate, so a misconfigured backend (like a bad API key) shows up as errors instead of silently shifting traffic, but it means some requests fail that another backend could have answered.
- **One retry and circuit breaker policy for all backends.** A hosted API might deserve different settings than a local model.
- **Retries can stack with other layers.** If clients and model servers also retry, attempts multiply. Keep `max_attempts` small.
- **The cost router estimates tokens from characters.** One token per 4 characters is a rough rule for English; other languages and code can differ a lot. The estimate only picks a backend: reported costs always use the backend's real token counts.
- **The cost router plans for the worst case reply.** It prices the full `max_tokens` (or `default_output_tokens`), but most replies are shorter, so estimates run high, more so for backends with expensive output.
- **The cost router knows nothing about quality or latency.** It always prefers the cheapest model that fits, even if a pricier one would answer better or faster. On TrustBench's questions this cut the cost by two thirds and halved the graded pass rate (see [Router evaluation](#router-evaluation)).
- **The cost router doesn't skip unhealthy backends up front.** If the cheapest candidate's circuit is open, the request fails over to the next one immediately, without calling it, but the decision is still made by price alone.
- **The Docker setup reaches a local Ollama only through host networking.** That works on Linux for development but gives up network isolation. The image is also not published to a registry yet.
- **Costs are estimates, not billing.** They use the token counts each backend reports and the prices in the config file, so prices must be updated by hand when a provider changes them, and discounts like cached input tokens or batch pricing aren't modeled. Floats are used, which is fine for estimates but not for invoices.
- **Only successful responses are charged.** Failed attempts, retries, and timed-out requests are counted as free, but some hosted APIs bill for them, so real spend can be higher.
- **Interrupted streams aren't charged.** Usage arrives in a stream's last chunk, so a stream that breaks, runs out of time, or loses its client has unknown cost, even though the backend may bill for the tokens it already sent.
- **Streams aren't retried after their first chunk.** This is deliberate, so a client never gets two models' replies spliced together, but a backend that fails mid-reply costs the client that reply.
- **A stream's HTTP status is `200` once it starts,** even if it's cut off later, so `inferx_http_requests_total` counts interrupted streams as successes. `inferx_streams_total` shows how they really ended.
- **The mid-stream error event is InferX's own.** It's shaped like OpenAI's error object, but a client that doesn't look for it only sees a reply that stops without `[DONE]`.
- **The mock backend counts tokens as words.** Its costs only show the mechanics, not real token counts.
- **Cost lives in in-memory counters.** It resets on restart and isn't broken down per client; long-term history comes from Prometheus or the logs.

## Running tests

```bash
uv run pytest -v
```

Tests use mock backends, a mock HTTP transport, a fake sleep function, and a fake clock, so they never need a model server. The deadline tests use short real timeouts (about 0.2 seconds) to check that cancellation really happens. Each test starts its own app with its own metrics registry, so tests never share state.
