"""Run the 11-language STT quality eval against Grid and emit dashboard results."""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timezone

from voiceai.eval.normalize import NORMALIZER_VERSION
from voiceai.eval.runner import read_manifest

from .adapter import (
    DEFAULT_BASE_URL,
    DEFAULT_MODEL,
    FatalTranscriptionError,
    GridTranscriptionAdapter,
    TranscriptionError,
)
from .results import write_results
from .score import macro_cer, macro_wer, score_language

ORDER = ["hi", "bn", "ta", "kn", "gu", "te", "ml", "as", "pa", "mr", "or"]


def _read_predictions(path: str) -> dict[str, str]:
    preds: dict[str, str] = {}
    if not os.path.exists(path):
        return preds
    with open(path, encoding="utf-8") as f:
        for line in f:
            try:
                row = json.loads(line)
                if row.get("id") and isinstance(row.get("pred"), str):
                    preds[row["id"]] = row["pred"]
            except (ValueError, TypeError):
                continue
    return preds


def _append_prediction(path: str, item_id: str, text: str, lock: threading.Lock) -> None:
    with lock:
        with open(path, "a", encoding="utf-8") as f:
            f.write(json.dumps({"id": item_id, "pred": text}, ensure_ascii=False) + "\n")
            f.flush()


def _predict_language(
    adapter: GridTranscriptionAdapter,
    rows: list[dict],
    lang: str,
    data_dir: str,
    predictions_path: str,
    concurrency: int,
) -> tuple[dict[str, str], dict[str, str]]:
    os.makedirs(os.path.dirname(os.path.abspath(predictions_path)), exist_ok=True)
    predictions = _read_predictions(predictions_path)
    todo = [row for row in rows if row.get("id") not in predictions]
    failures: dict[str, str] = {}
    if not todo:
        print(f"[{lang}] all {len(rows)} predictions resumed", file=sys.stderr, flush=True)
        return predictions, failures

    print(
        f"[{lang}] {len(todo)} to transcribe ({len(predictions)} resumed), "
        f"concurrency={concurrency}",
        file=sys.stderr,
        flush=True,
    )
    lock = threading.Lock()
    started = time.time()
    fatal: Exception | None = None
    futures = {}

    with ThreadPoolExecutor(max_workers=max(1, min(concurrency, len(todo)))) as pool:
        for row in todo:
            audio_path = os.path.join(data_dir, lang, row["audio"])
            futures[pool.submit(adapter.transcribe, audio_path, lang)] = row

        for done, future in enumerate(as_completed(futures), 1):
            row = futures[future]
            try:
                text = future.result()
            except FatalTranscriptionError as exc:
                fatal = exc
                for pending in futures:
                    pending.cancel()
                break
            except (TranscriptionError, Exception) as exc:  # noqa: BLE001 - recorded per clip
                failures[row["id"]] = str(exc)[:500]
                if len(failures) <= 5:
                    print(f"[{lang}] failed {row['id']}: {exc}", file=sys.stderr, flush=True)
            else:
                predictions[row["id"]] = text
                _append_prediction(predictions_path, row["id"], text, lock)

            if done % 100 == 0 or done == len(todo):
                elapsed = time.time() - started
                rate = done / elapsed if elapsed else 0.0
                eta = (len(todo) - done) / rate / 60 if rate else 0.0
                print(
                    f"[{lang}] {done}/{len(todo)}  {rate:.2f} clip/s  "
                    f"eta {eta:.1f} min  failures={len(failures)}",
                    file=sys.stderr,
                    flush=True,
                )

    if fatal is not None:
        raise fatal
    return predictions, failures


def _parse_languages(raw: str, available: list[str]) -> list[str]:
    if not raw or raw.strip().lower() == "all":
        return list(available)
    requested = [part.strip().lower() for part in raw.split(",") if part.strip()]
    unknown = [lang for lang in requested if lang not in available]
    if unknown:
        raise SystemExit(f"unknown language(s): {', '.join(unknown)}; available: {', '.join(available)}")
    return requested


def _sha256_predictions(languages: list[str], preds_dir: str) -> str:
    digest = hashlib.sha256()
    for lang in languages:
        path = os.path.join(preds_dir, f"{lang}.jsonl")
        if not os.path.exists(path):
            continue
        with open(path, "rb") as f:
            for chunk in iter(lambda: f.read(1 << 20), b""):
                digest.update(chunk)
    return digest.hexdigest()


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", default="/tmp/voice-evals/stt-primary-v1")
    parser.add_argument("--out", required=True, help="final <run_id>_results.json")
    parser.add_argument("--preds-dir", default=None)
    parser.add_argument("--model", default=DEFAULT_MODEL)
    parser.add_argument("--base-url", default=DEFAULT_BASE_URL)
    parser.add_argument("--concurrency", type=int, default=8)
    parser.add_argument("--languages", default="all")
    parser.add_argument("--limit", type=int, default=0, help="per-language cap; 0 = all")
    parser.add_argument("--min-coverage", type=float, default=0.99)
    args = parser.parse_args()

    data_dir = os.path.abspath(args.data_dir)
    dataset_path = os.path.join(data_dir, "dataset.json")
    if not os.path.exists(dataset_path):
        raise SystemExit(f"dataset.json not found at {dataset_path}; run setup.sh first")
    with open(dataset_path, encoding="utf-8") as f:
        dataset = json.load(f)

    available = [entry["lang"] for entry in dataset.get("languages", []) if entry.get("lang")]
    languages = _parse_languages(args.languages, available)
    if args.limit < 0:
        raise SystemExit("--limit must be >= 0")
    if args.concurrency < 1:
        raise SystemExit("--concurrency must be >= 1")

    out_path = os.path.abspath(args.out)
    preds_dir = os.path.abspath(args.preds_dir or os.path.join(os.path.dirname(out_path), "preds"))
    os.makedirs(preds_dir, exist_ok=True)

    adapter = GridTranscriptionAdapter(base_url=args.base_url, model=args.model)
    started = time.time()
    scores: dict[str, dict] = {}
    failures_by_lang: dict[str, dict] = {}
    warnings: list[str] = []

    for lang in languages:
        manifest_path = os.path.join(data_dir, lang, "manifest.jsonl")
        if not os.path.exists(manifest_path):
            raise SystemExit(f"manifest not found: {manifest_path}")
        rows = read_manifest(manifest_path)
        if args.limit:
            rows = rows[: args.limit]
        if not rows:
            raise SystemExit(f"{lang}: empty manifest")

        predictions_path = os.path.join(preds_dir, f"{lang}.jsonl")
        predictions, failures = _predict_language(
            adapter, rows, lang, data_dir, predictions_path, args.concurrency
        )
        score = score_language(rows, predictions, lang)
        coverage = score["scored"] / score["n"] if score["n"] else 0.0
        score["coverage"] = round(coverage, 4)
        scores[lang] = score
        failures_by_lang[lang] = {
            "count": len(failures),
            "sample": dict(list(failures.items())[:20]),
        }
        if failures:
            warnings.append(f"{lang}: {len(failures)} clip(s) failed")
        if coverage < args.min_coverage:
            raise RuntimeError(
                f"{lang}: coverage {coverage:.2%} below minimum {args.min_coverage:.2%}"
            )
        print(
            f"[{lang}] n={score['n']} scored={score['scored']} "
            f"WER={score['wer']:.2f}% CER={score['cer']:.2f}%",
            file=sys.stderr,
            flush=True,
        )

    macro_w = macro_wer(scores)
    macro_c = macro_cer(scores)
    main_value = 100.0 - macro_w
    total_n = sum(s["n"] for s in scores.values())
    total_scored = sum(s["scored"] for s in scores.values())
    total_missing = sum(s["missing"] for s in scores.values())

    secondary: dict[str, float | int | str] = {
        "macro_wer": round(macro_w, 4),
        "macro_cer": round(macro_c, 4),
        "total_n": total_n,
        "total_scored": total_scored,
        "total_missing": total_missing,
        "languages": len(scores),
    }
    for lang in languages:
        score = scores[lang]
        secondary[f"wer_{lang}"] = score["wer"]
        secondary[f"cer_{lang}"] = score["cer"]
        secondary[f"n_{lang}"] = score["n"]
        secondary[f"scored_{lang}"] = score["scored"]
        secondary[f"missing_{lang}"] = score["missing"]

    additional = {
        "dataset": dataset.get("dataset", "juspay_stt_primary_v1"),
        "model": args.model,
        "endpoint": args.base_url.rstrip("/") + "/audio/transcriptions",
        "normalizer": NORMALIZER_VERSION,
        "concurrency": args.concurrency,
        "limit_per_language": args.limit,
        "selected_languages": languages,
        "generated_utc": datetime.now(timezone.utc).isoformat(),
        "elapsed_seconds": round(time.time() - started, 2),
        "coverage": round(total_scored / total_n, 4) if total_n else 0.0,
        "min_coverage": args.min_coverage,
        "predictions_sha256": _sha256_predictions(languages, preds_dir),
        "languages": scores,
        "failures": failures_by_lang,
        "warnings": warnings,
    }

    write_results(
        out_path,
        "STT Quality Score (100 - macro WER)",
        main_value,
        secondary,
        additional,
    )
    print(
        json.dumps(
            {
                "main": round(main_value, 2),
                "macro_wer": round(macro_w, 4),
                "macro_cer": round(macro_c, 4),
                "total_n": total_n,
                "scored": total_scored,
                "missing": total_missing,
                "results": out_path,
            },
            ensure_ascii=False,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
