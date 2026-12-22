"""Scoring for the 11-language STT quality eval.

WER uses the best of the available human references (multiref) after Vistaar
normalisation, matching the yotta `lang_screen_report.py` protocol.  CER uses
the same references at character level with spaces removed.
"""
from __future__ import annotations

from typing import Iterable

from voiceai.eval.metrics import EditStats, align, bootstrap_ci
from voiceai.eval.normalize import NORMALIZER_VERSION, vistaar_normalize
from voiceai.eval.runner import multiref_align, strip_lid


def char_multiref(refs: list[str], hyp: str, lang: str) -> EditStats:
    """Character-level counterpart of multiref_align (from lang_screen_report.py)."""
    h = list(vistaar_normalize(hyp, lang).replace(" ", ""))
    candidates = [
        align(list(vistaar_normalize(ref, lang).replace(" ", "")), h, keep_ops=False)
        for ref in refs
        if ref
    ]
    if not candidates:
        raise ValueError("no non-empty reference for CER")
    return min(candidates, key=lambda st: (st.errors, -st.ref_len))


def _pct(value: float) -> float:
    return round(100.0 * value, 4)


def score_language(
    rows: Iterable[dict],
    predictions: dict[str, str],
    lang: str,
) -> dict:
    """Score one language.  Predictions is {id: transcript}."""
    rows = list(rows)
    per_word: list[EditStats] = []
    per_char: list[EditStats] = []
    missing: list[str] = []

    for ex in rows:
        pred = predictions.get(ex.get("id"))
        if pred is None:
            missing.append(ex.get("id", ""))
            continue
        _, hyp = strip_lid(str(pred))
        refs = [r for r in (ex.get("refs") or [ex.get("ref")]) if r]
        if not refs:
            missing.append(ex.get("id", ""))
            continue
        per_word.append(multiref_align(refs, hyp, lang))
        per_char.append(char_multiref(refs, hyp, lang))

    total_word = sum(per_word, EditStats())
    total_char = sum(per_char, EditStats())
    n = len(rows)
    scored = len(per_word)

    if total_word.ref_len:
        wer = _pct(total_word.rate)
    else:
        wer = 0.0
    if total_char.ref_len:
        cer = _pct(total_char.rate)
    else:
        cer = 0.0

    ci_word = bootstrap_ci(per_word, n_boot=1000) if per_word else (0.0, 0.0)
    ci_char = bootstrap_ci(per_char, n_boot=1000) if per_char else (0.0, 0.0)

    return {
        "lang": lang,
        "n": n,
        "scored": scored,
        "missing": len(missing),
        "missing_ids_sample": missing[:20],
        "wer": wer,
        "cer": cer,
        "sub": total_word.sub,
        "del": total_word.dele,
        "ins": total_word.ins,
        "ref_units": total_word.ref_len,
        "cer_sub": total_char.sub,
        "cer_del": total_char.dele,
        "cer_ins": total_char.ins,
        "cer_ref_units": total_char.ref_len,
        "ci95_wer": [round(100.0 * ci_word[0], 2), round(100.0 * ci_word[1], 2)],
        "ci95_cer": [round(100.0 * ci_char[0], 2), round(100.0 * ci_char[1], 2)],
        "normalizer": NORMALIZER_VERSION,
    }


def macro_wer(language_scores: dict[str, dict]) -> float:
    values = [v["wer"] for v in language_scores.values() if v.get("scored", 0) > 0]
    if not values:
        return 0.0
    return round(sum(values) / len(values), 4)


def macro_cer(language_scores: dict[str, dict]) -> float:
    values = [v["cer"] for v in language_scores.values() if v.get("scored", 0) > 0]
    if not values:
        return 0.0
    return round(sum(values) / len(values), 4)
