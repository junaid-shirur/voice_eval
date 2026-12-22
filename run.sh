#!/usr/bin/env bash
# run.sh — execute the 11-language STT quality eval.
# Contract: bash run.sh [GRID_AI_KEY] <run_id> [--flags]
set -u

ROOT="$(cd "$(dirname "$0")" && pwd)"
DATA_DIR="${STT_DATA_DIR:-/tmp/voice-evals/stt-primary-v1}"
OUTPUT_ROOT="${EVAL_RUNNER_OUTPUT_DIR:-$ROOT/output}"
MODEL="${STT_MODEL:-openai/juspay_stt_alpha_v1}"
BASE_URL="${STT_BASE_URL:-https://grid.ai.juspay.net/v1}"
CONCURRENCY="${STT_CONCURRENCY:-8}"
LANGUAGES="${STT_LANGUAGES:-all}"
LIMIT="${STT_LIMIT:-0}"
MIN_COVERAGE="${STT_MIN_COVERAGE:-0.99}"

KEY="${GRID_AI_API:-}"
RUN_ID=""

# The dashboard may pass the Grid key positionally; local runs usually use GRID_AI_API.
if [ "$#" -ge 2 ] && [[ "${2:-}" != --* ]]; then
  KEY="$1"
  RUN_ID="$2"
  shift 2
elif [ "$#" -ge 1 ] && [[ "${1:-}" != --* ]]; then
  RUN_ID="$1"
  shift
fi

while [ "$#" -gt 0 ]; do
  case "$1" in
    --model) MODEL="${2:-$MODEL}"; shift 2 ;;
    --base-url) BASE_URL="${2:-$BASE_URL}"; shift 2 ;;
    --concurrency) CONCURRENCY="${2:-$CONCURRENCY}"; shift 2 ;;
    --languages) LANGUAGES="${2:-$LANGUAGES}"; shift 2 ;;
    --limit) LIMIT="${2:-$LIMIT}"; shift 2 ;;
    --min-coverage) MIN_COVERAGE="${2:-$MIN_COVERAGE}"; shift 2 ;;
    --data-dir) DATA_DIR="${2:-$DATA_DIR}"; shift 2 ;;
    --help|-h)
      echo "usage: bash run.sh [GRID_AI_KEY] <run_id> [--model M] [--concurrency N] [--languages all|hi,bn] [--limit N]"
      exit 0
      ;;
    *)
      echo "run.sh: ignoring unknown flag $1" >&2
      shift
      ;;
  esac
done

if [ -z "$RUN_ID" ]; then
  RUN_ID="run-$(date -u +%Y%m%dT%H%M%SZ)"
fi
if [ -z "$KEY" ]; then
  echo "run.sh: GRID_AI_API is empty (pass it as the first argument or set the env var)" >&2
  exit 1
fi
if [ ! -f "$DATA_DIR/dataset.json" ]; then
  echo "run.sh: dataset not found at $DATA_DIR; run setup.sh first" >&2
  exit 1
fi

mkdir -p "$OUTPUT_ROOT" "$OUTPUT_ROOT/preds"
RESULTS="$OUTPUT_ROOT/${RUN_ID}_results.json"
export PYTHONPATH="$ROOT${PYTHONPATH:+:$PYTHONPATH}"
cd "$ROOT"

cleanup() {
  rc=$?
  trap - EXIT
  if [ ! -s "$RESULTS" ]; then
    if [ "$rc" -eq 0 ]; then
      rc=1
    fi
    python3 - "$RESULTS" "$RUN_ID" "run.sh failed before writing results" <<'PY' 2>/dev/null || \
      printf '{"metrics":{"main":{"name":"STT Quality Score (100 - macro WER)","value":0},"secondary":{"failed_utterances":0},"additional":{"status":"failed"}}}\n' > "$RESULTS"
import sys
from stt_quality.results import write_failed
write_failed(sys.argv[1], sys.argv[2], sys.argv[3])
PY
  fi
  exit "$rc"
}
trap cleanup EXIT

echo "==> run_id=$RUN_ID model=$MODEL concurrency=$CONCURRENCY languages=$LANGUAGES limit=$LIMIT"
GRID_AI_API="$KEY" python3 -m stt_quality.run \
  --data-dir "$DATA_DIR" \
  --out "$RESULTS" \
  --preds-dir "$OUTPUT_ROOT/preds" \
  --model "$MODEL" \
  --base-url "$BASE_URL" \
  --concurrency "$CONCURRENCY" \
  --languages "$LANGUAGES" \
  --limit "$LIMIT" \
  --min-coverage "$MIN_COVERAGE"
rc=$?
if [ "$rc" -ne 0 ]; then
  echo "run.sh: eval failed (exit $rc)" >&2
  exit "$rc"
fi
if [ ! -s "$RESULTS" ]; then
  echo "run.sh: eval exited 0 but wrote no results" >&2
  exit 1
fi

trap - EXIT
echo "==> results: $RESULTS"
