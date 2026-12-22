#!/usr/bin/env bash
# s3_get.sh — signed S3 GET using the credentials the dashboard injects.
# Usage: s3_get.sh <key> <dest>
set -u

KEY="${1:?usage: s3_get.sh <key> <dest>}"
DEST="${2:?usage: s3_get.sh <key> <dest>}"

: "${S3__ENDPOINT:?S3__ENDPOINT is required}"
: "${S3__BUCKET:?S3__BUCKET is required}"
: "${S3__ACCESS_KEY:?S3__ACCESS_KEY is required}"
: "${S3__SECRET_KEY:?S3__SECRET_KEY is required}"

ENDPOINT="${S3__ENDPOINT%/}"
BUCKET="${S3__BUCKET%/}"
REGION="${S3__REGION:-us-east-1}"
HOST="${ENDPOINT#*://}"
HOST="${HOST%%/*}"
export NO_PROXY="${NO_PROXY:+$NO_PROXY,}$HOST"

mkdir -p "$(dirname "$DEST")"
TMP="$DEST.part"
rm -f "$TMP"
trap 'rm -f "$TMP"' EXIT

CA_ARGS=()
if [ -n "${EVAL_CA_BUNDLE:-}" ] && [ -f "${EVAL_CA_BUNDLE}" ]; then
  CA_ARGS=(--cacert "$EVAL_CA_BUNDLE")
fi

if ! curl --fail --silent --show-error --location \
  --retry 5 --retry-delay 2 \
  --connect-timeout 20 --max-time 1800 \
  --aws-sigv4 "aws:amz:${REGION}:s3" \
  "${CA_ARGS[@]}" \
  --config - \
  -o "$TMP" \
  "${ENDPOINT}/${BUCKET}/${KEY}" <<EOF
user = "${S3__ACCESS_KEY}:${S3__SECRET_KEY}"
EOF
then
  echo "s3_get.sh: failed to fetch ${ENDPOINT}/${BUCKET}/${KEY}" >&2
  exit 1
fi

mv "$TMP" "$DEST"
trap - EXIT
