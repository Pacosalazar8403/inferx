#!/usr/bin/env bash
# Evaluates InferX's routers with TrustBench. For each router config, it starts
# InferX, waits until it's healthy, answers TrustBench's dev questions through
# it, and stops it. Then it runs two comparisons:
#
#   1. llama3.2:3b called directly vs. the length router (a sanity check: the
#      length router sends every TrustBench prompt to 3B, so the answers should
#      match, which shows the gateway itself doesn't change them)
#   2. the length router vs. the cost router (the actual experiment)
#
# Answers are cached by TrustBench, so an interrupted run resumes where it
# stopped. Needs Ollama running with llama3.2:1b and llama3.2:3b, and a
# TrustBench checkout with its corpus built.
#
#   scripts/eval_routers.sh benchmarks/router-eval
#   TRUSTBENCH_DIR=~/code/trustbench PORT=8001 scripts/eval_routers.sh benchmarks/router-eval

set -euo pipefail

OUTPUT_DIR="${1:?usage: scripts/eval_routers.sh OUTPUT_DIR}"
TRUSTBENCH_DIR="${TRUSTBENCH_DIR:-$HOME/projects/trustbench}"
PORT="${PORT:-8000}"
INFERX_DIR="$(cd "$(dirname "$0")/.." && pwd)"
URL="http://127.0.0.1:$PORT"

mkdir -p "$OUTPUT_DIR"
OUTPUT_DIR="$(cd "$OUTPUT_DIR" && pwd)"

server_pid=""

stop_server() {
  if [[ -n "$server_pid" ]]; then
    kill "$server_pid" 2>/dev/null || true
    wait "$server_pid" 2>/dev/null || true
    server_pid=""
  fi
}

# Stop InferX however the script ends: success, error, or Ctrl+C.
trap stop_server EXIT

start_server() {
  local config="$1" log="$2"
  if curl -sf "$URL/health" > /dev/null; then
    echo "Something is already running on port $PORT. Stop it, or set PORT." >&2
    return 1
  fi
  # exec makes the background process InferX itself, so stop_server can kill it.
  # The log is appended to, so a rerun never erases the logs of a failed run.
  (cd "$INFERX_DIR" && INFERX_CONFIG_PATH="$config" exec .venv/bin/uvicorn inferx.app:app \
    --host 127.0.0.1 --port "$PORT" --no-access-log) >> "$log" 2>&1 &
  server_pid=$!
  for _ in $(seq 1 60); do
    if curl -sf "$URL/health" > /dev/null; then
      return 0
    fi
    if ! kill -0 "$server_pid" 2>/dev/null; then
      echo "InferX exited during startup. See $log" >&2
      return 1
    fi
    sleep 0.5
  done
  echo "InferX did not become healthy within 30 seconds. See $log" >&2
  return 1
}

run_router() {
  local label="$1"
  echo "=== $label router: starting InferX with config/eval-$label.toml" >&2
  echo "=== $(date -u +%Y-%m-%dT%H:%M:%SZ) starting InferX" >> "$OUTPUT_DIR/inferx-$label.log"
  start_server "$INFERX_DIR/config/eval-$label.toml" "$OUTPUT_DIR/inferx-$label.log"
  (cd "$TRUSTBENCH_DIR" && uv run python -m trustbench.runner data/uccs.jsonl corpus/uccs \
    --model "inferx:$label" --inferx-url "$URL") 2>&1 | tee "$OUTPUT_DIR/run-$label.txt"
  stop_server
}

# compare exits 1 on a significant regression, which is a valid result here, so
# only exit code 2 (the comparison could not run) stops the script.
compare() {
  local output="$1"
  shift
  set +e
  (cd "$TRUSTBENCH_DIR" && uv run python -m trustbench.compare data/uccs.jsonl corpus/uccs "$@") \
    2>&1 | tee "$output"
  local status="${PIPESTATUS[0]}"
  set -e
  if [[ "$status" -eq 2 ]]; then
    echo "The comparison could not run. See $output" >&2
    exit 2
  fi
}

run_router length
run_router cost

echo "=== sanity check: llama3.2:3b directly vs. the length router" >&2
compare "$OUTPUT_DIR/compare-direct-vs-length.txt" --baseline llama3.2:3b --candidate inferx:length
echo "=== experiment: length router vs. cost router" >&2
compare "$OUTPUT_DIR/compare-length-vs-cost.txt" --baseline inferx:length --candidate inferx:cost

echo "Done. Everything is in $OUTPUT_DIR" >&2
