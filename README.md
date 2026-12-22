# Juspay Voice Evals — STT Quality

Dashboard eval for the Juspay STT model, covering the 11 primary Indian-language
test sets.  This repo is intentionally **quality-only**: it does not measure
TTFA, latency, RTF, tok/s or any other performance metric.

## Eval

- **Name:** `stt_quality_11lang`
- **Model under test:** `openai/juspay_stt_alpha_v1` (Grid)
- **Endpoint:** `POST https://grid.ai.juspay.net/v1/audio/transcriptions`
- **Languages:** HI, BN, TA, KN, GU, TE, ML, AS, PA, MR, OR
- **Data:** `juspay_stt_primary_v1` — 19,306 utterances, 3.44 GiB uncompressed
- **Main metric:** `100 - macro WER` (higher is better)
- **Secondary:** per-language WER, CER, n, scored, missing
- **Additional:** per-language S/D/I, reference units, 95% CI, failures

### Why the main metric is `100 - macro WER`

The dashboard leaderboard currently upserts `main.value` only when it is higher.
WER is lower-is-better, so the eval emits a bounded-direction score:

```text
main = 100 - mean(per-language corpus WER)
```

Raw WER and CER are always in `secondary`; if the platform adds a
lower-is-better direction, switch `main` to `macro_wer` without changing the
scoring code.

## Dataset

The full primary package is:

```text
juspay_stt_primary_v1/
  archives/
    hi.tar.zst  bn.tar.zst  ta.tar.zst  kn.tar.zst  gu.tar.zst  te.tar.zst
    ml.tar.zst  as.tar.zst  pa.tar.zst  mr.tar.zst  or.tar.zst
  dataset.json
  README.md
  SHA256SUMS
  manifests/          # optional, for inspection
  sample_11/          # optional, one smoke clip per language
```

Each archive contains `manifest.jsonl` plus `audio/*.wav`.  The manifest
`audio` fields are relative to the extracted directory.

### S3 resource (dashboard-managed)

The dataset is stored through the eval page's **Resources** section; S3
credentials and the endpoint are injected into the run pod, not configured on a
laptop.  The uploaded resource set is `testfile`, and the 37 keys are recorded
in [`RESOURCES.txt`](RESOURCES.txt).

Key prefix:

```text
evals-resource/testfile/juspay_stt_primary_v1/
```

`setup.sh` defaults `STT_S3_PREFIX` to this prefix.  It fetches
`dataset.json` and `archives/*.tar.zst`; the manifests, sample and checksum
file are optional extras.  Keep the bucket private — these are internal/sealed
evaluation sets.

The dashboard/SRE team owns the bucket.  If the resource path changes, set
`STT_S3_PREFIX` when running `setup.sh`.

## Scripts

### `setup.sh`

No arguments.  Install CPU dependencies, fetch `dataset.json`, download and
checksum each per-language archive, extract it under `/tmp/voice-evals`, and
validate every manifest count.

Required environment (injected by the dashboard):

```text
S3__ENDPOINT
S3__BUCKET
S3__ACCESS_KEY
S3__SECRET_KEY
S3__REGION             # optional, default default
EVAL_CA_BUNDLE         # optional
STT_S3_PREFIX          # optional, default evals-resource/testfile/juspay_stt_primary_v1
STT_DATA_DIR           # optional, default /tmp/voice-evals/stt-primary-v1
```

### `run.sh`

Contract:

```bash
bash run.sh [GRID_AI_KEY] <run_id> [--flags]
```

Examples:

```bash
# one clip per language, 11 requests
bash run.sh "$GRID_AI_API" smoke-1 --limit 1

# full primary
bash run.sh "$GRID_AI_API" full-baseline-1

# local run, key already in the environment
GRID_AI_API=... bash run.sh local-1 --languages hi,bn --limit 20
```

Flags:

| Flag | Default | Meaning |
|---|---|---|
| `--model` | `openai/juspay_stt_alpha_v1` | Grid model id |
| `--base-url` | `https://grid.ai.juspay.net/v1` | Grid API root |
| `--concurrency` | `8` | parallel transcription requests |
| `--languages` | `all` | `all` or comma-separated ISO codes |
| `--limit` | `0` | per-language cap; `0` = all |
| `--min-coverage` | `0.99` | fail if fewer clips were scored |
| `--data-dir` | `/tmp/voice-evals/stt-primary-v1` | extracted dataset |

`run.sh` writes `${EVAL_RUNNER_OUTPUT_DIR:-output}/<run_id>_results.json` and
checkpointed predictions under `output/preds/`.  Re-running the same run id
resumes from the prediction checkpoints.

## Results schema

```json
{
  "metrics": {
    "main": {
      "name": "STT Quality Score (100 - macro WER)",
      "value": 80.81
    },
    "secondary": {
      "macro_wer": 19.19,
      "macro_cer": 7.4,
      "wer_hi": 10.39,
      "cer_hi": 3.1,
      "n_hi": 4598,
      "scored_hi": 4598,
      "missing_hi": 0
    },
    "additional": {
      "dataset": "juspay_stt_primary_v1",
      "model": "openai/juspay_stt_alpha_v1",
      "endpoint": "https://grid.ai.juspay.net/v1/audio/transcriptions",
      "normalizer": "voiceai-norm-1.0",
      "coverage": 1.0,
      "languages": {
        "hi": {
          "n": 4598,
          "scored": 4598,
          "wer": 10.39,
          "cer": 3.1,
          "sub": 0,
          "del": 0,
          "ins": 0,
          "ref_units": 0,
          "ci95_wer": [9.8, 11.0]
        }
      },
      "failures": {
        "hi": {"count": 0, "sample": {}}
      }
    }
  }
}
```

Only `main.value` feeds the leaderboard.  Per-language detail goes in
`additional`; `secondary` stays flat.

## Scoring protocol

- **WER:** `multiref_align` — best of the available human references after
  `vistaar_normalize`, corpus-level `(S+D+I)/ref_units`.
- **CER:** `char_multiref` — same references, spaces removed, character-level
  alignment.
- **Normalizer:** `voiceai-norm-1.0`, applied identically to reference and
  hypothesis.  Vistaar normalization uses `indic-nlp-library==0.92`; do not
  replace it with the NFC fallback when reproducing yotta scores.
- **Empty `refs`:** `test_vaani_*` sets have no `refs` array; the scorer uses
  `[ref]` as a one-reference multiref.
- **Audio:** 16 kHz, mono, 16-bit PCM WAV.  Grid `response_format=verbose_json`.
- **No performance measurement.**  TTFA, latency and RTF belong on the yotta
  GPU rig, not this dashboard eval.

## Caveats

- The 7 Dec PDF labels HI/BN/TA as `n=1000`; the full manifests are
  `4,598 / 1,926 / 827`.  A full-primary run is a **new baseline**, not an exact
  reproduction of the PDF.
- The report's AS row is `test_vaani_as` (2,000), not
  `vaani_bench_assamese` (393).
- `stt_12lang_verified.json` labels PA/MR as FLEURS; the report's PA/MR rows are
  Vaani-Test.  Do not use that file as the canonical full-primary source.
- These are sealed test sets.  Prefer a small fixed dev subset for iteration and
  reserve the full primary run for release decisions.

## Registration

Suggested dashboard fields:

```text
name:        Juspay STT Quality — 11 Indian Languages (Primary v1)
repo_url:    <this repo>
branch:      main
commit_sha:  <pinned commit>
machine_type: n2-standard-4
model:       openai/juspay_stt_alpha_v1
input_params: see input_params.json
```

`input_params.json` is the reference dashboard form schema. The dashboard stores
the authoritative copy in the eval row; keep them in sync. It exposes `model`,
`base_url`, `concurrency`, `languages`, `limit`, and `min_coverage`.

The dashboard's standard `model` field binds to the selected model version.  If
`openai/juspay_stt_alpha_v1` is not in the model catalog, create/link that alias
before registering the eval.
