#!/usr/bin/env bash
# setup.sh — install CPU-side dependencies and fetch the STT primary dataset from S3.
# Contract: `bash setup.sh` with no arguments. Safe to re-run.
set -u

ROOT="$(cd "$(dirname "$0")" && pwd)"
DATA_DIR="${STT_DATA_DIR:-/tmp/voice-evals/stt-primary-v1}"
S3_PREFIX="${STT_S3_PREFIX:-evals-resource/testfile/juspay_stt_primary_v1}"
S3_PREFIX="${S3_PREFIX%/}"

# Keep package-manager and download progress visible in the dashboard log.
if command -v stdbuf >/dev/null 2>&1 && [ -z "${_STT_SETUP_REEXEC:-}" ]; then
  export _STT_SETUP_REEXEC=1
  exec stdbuf -oL -eL bash "$0" "$@"
fi

SUDO=""
if [ "$(id -u)" -ne 0 ]; then
  if command -v sudo >/dev/null 2>&1; then
    SUDO="sudo"
  else
    echo "setup.sh: neither root nor sudo is available" >&2
    exit 1
  fi
fi

export DEBIAN_FRONTEND=noninteractive
echo "==> installing base packages"
$SUDO apt-get update -y
$SUDO apt-get install -y --no-install-recommends \
  ca-certificates curl python3 python3-pip zstd

echo "==> installing python dependencies"
if ! python3 -m pip install --no-cache-dir -r "$ROOT/requirements.txt"; then
  # Debian/Ubuntu images with PEP 668 need this fallback.
  python3 -m pip install --no-cache-dir --break-system-packages -r "$ROOT/requirements.txt"
fi
python3 - <<'PY'
import regex
import requests
print(f"regex={regex.__version__} requests={requests.__version__}")
PY

: "${S3__ENDPOINT:?S3__ENDPOINT is required for setup.sh}"
: "${S3__BUCKET:?S3__BUCKET is required for setup.sh}"
: "${S3__ACCESS_KEY:?S3__ACCESS_KEY is required for setup.sh}"
: "${S3__SECRET_KEY:?S3__SECRET_KEY is required for setup.sh}"

mkdir -p "$DATA_DIR" "$DATA_DIR/_archives"
DATASET_JSON="$DATA_DIR/dataset.json"

echo "==> fetching dataset metadata from s3://$S3__BUCKET/$S3_PREFIX"
bash "$ROOT/scripts/s3_get.sh" "$S3_PREFIX/dataset.json" "$DATASET_JSON"

python3 - "$DATASET_JSON" > "$DATA_DIR/languages.tsv" <<'PY'
import json
import sys

with open(sys.argv[1], encoding="utf-8") as f:
    dataset = json.load(f)

for entry in dataset["languages"]:
    print(
        entry["lang"],
        entry["n"],
        entry["archive"],
        entry["archive_sha256"],
        sep="\t",
    )
PY

total_expected=0
while IFS=$'\t' read -r lang expected archive sha; do
  [ -n "$lang" ] || continue
  total_expected=$((total_expected + expected))
  archive_path="$DATA_DIR/_archives/$lang.tar.zst"
  target="$DATA_DIR/$lang"

  actual=""
  if [ -s "$archive_path" ]; then
    actual="$(sha256sum "$archive_path" | awk '{print $1}')"
  fi
  if [ "$actual" != "$sha" ]; then
    echo "==> downloading $lang archive ($archive)"
    rm -f "$archive_path"
    if ! bash "$ROOT/scripts/s3_get.sh" "$S3_PREFIX/$archive" "$archive_path"; then
      echo "setup.sh: failed to download $S3_PREFIX/$archive" >&2
      exit 1
    fi
    actual="$(sha256sum "$archive_path" | awk '{print $1}')"
    if [ "$actual" != "$sha" ]; then
      echo "setup.sh: checksum mismatch for $archive" >&2
      echo "  expected $sha" >&2
      echo "  actual   $actual" >&2
      exit 1
    fi
  else
    echo "==> $lang archive already present and verified"
  fi

  if [ -f "$target/manifest.jsonl" ] && [ "$(wc -l < "$target/manifest.jsonl")" -eq "$expected" ]; then
    echo "==> $lang already extracted"
    continue
  fi

  case "$target" in
    "$DATA_DIR"/*) ;;
    *) echo "setup.sh: refusing to remove unexpected path $target" >&2; exit 1 ;;
  esac
  rm -rf "$target"
  mkdir -p "$target"
  echo "==> extracting $lang"
  tar -I zstd -xf "$archive_path" -C "$target"

  n="$(wc -l < "$target/manifest.jsonl" 2>/dev/null || echo 0)"
  if [ "$n" -ne "$expected" ]; then
    echo "setup.sh: $lang expected $expected manifest rows, found $n" >&2
    exit 1
  fi
done < "$DATA_DIR/languages.tsv"

actual_total=0
while IFS=$'\t' read -r lang expected archive sha; do
  [ -n "$lang" ] || continue
  n="$(wc -l < "$DATA_DIR/$lang/manifest.jsonl")"
  actual_total=$((actual_total + n))
done < "$DATA_DIR/languages.tsv"

if [ "$actual_total" -ne "$total_expected" ]; then
  echo "setup.sh: expected $total_expected rows, found $actual_total" >&2
  exit 1
fi

echo "==> dataset ready: $actual_total utterances in $DATA_DIR"
