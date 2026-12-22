"""Evaluation runner: JSONL manifests -> model adapter -> versioned scores.

Manifest line (ASR):  {"id": "...", "audio": "/path.wav", "ref": "text", "lang": "hi", "slice": {"snr": "0-5"}}
Manifest line (MCQ):  {"id": "...", "audio": "...", "question": "...", "options": [...], "gold": 2}
Manifest line (non-speech): {"id": "...", "audio": "...", "task": "nonspeech", "lang": "en"}

Adapters talk to an OpenAI-compatible server (vLLM-Omni / SGLang-Omni expose
/v1/audio/transcriptions and /v1/chat/completions with input_audio), or any callable.
"""
from __future__ import annotations

import base64
import json
import os
import sys
import time
import urllib.request
from collections import defaultdict
from typing import Callable, Iterable

from .metrics import EditStats, align, bootstrap_ci, hallucination_report, lattice_align
from .mcq import parse_choice
from .normalize import (NORMALIZER_VERSION, english_whisper_normalizer, normalize, orthography_loose, units,
                        vistaar_backend, vistaar_normalize)

ASR_PROMPT = ("Please recognize the language of this speech and transcribe it, placing a `\t` "
              "between the identified language and the transcribe.")


def strip_lid(text: str) -> tuple[str | None, str]:
    """Ming ASR output is '<Language>\\t<transcript>'; split it."""
    if "\t" in text:
        lid, rest = text.split("\t", 1)
        if lid.isascii() and lid.isalpha() and len(lid) <= 16:   # Ming labels are ASCII language names
            return lid, rest
    return None, text


class OpenAIChatAdapter:
    """Sends audio + instruction to /v1/chat/completions (greedy, thinking off)."""

    def __init__(self, base_url: str, model: str, api_key: str | None = None, max_tokens: int = 512,
                 timeout: float = 600.0):
        self.base_url, self.model, self.max_tokens, self.timeout = base_url.rstrip("/"), model, max_tokens, timeout
        self.api_key = api_key or os.environ.get("OPENAI_API_KEY", "EMPTY")

    def __call__(self, audio_path: str, instruction: str) -> str:
        with open(audio_path, "rb") as f:
            b64 = base64.b64encode(f.read()).decode()
        fmt = os.path.splitext(audio_path)[1].lstrip(".") or "wav"
        body = {"model": self.model, "temperature": 0.0, "max_tokens": self.max_tokens,
                "messages": [{"role": "user", "content": [
                    {"type": "input_audio", "input_audio": {"data": b64, "format": fmt}},
                    {"type": "text", "text": instruction}]}],
                "chat_template_kwargs": {"enable_thinking": False}}
        req = urllib.request.Request(self.base_url + "/v1/chat/completions", data=json.dumps(body).encode(),
                                     headers={"Content-Type": "application/json",
                                              "Authorization": f"Bearer {self.api_key}"})
        with urllib.request.urlopen(req, timeout=self.timeout) as r:
            return json.load(r)["choices"][0]["message"]["content"]


_EN_NORM = []


def multiref_align(refs: list, hyp: str, lg: str) -> EditStats:
    """Best of several human references (Vaani-Benchmark has three per clip): the alignment with the fewest
    errors after Vistaar normalisation. Close to, but not the same as, the benchmark's official word-level
    union rule (an error must be wrong against all three), which is slightly more lenient."""
    h = vistaar_normalize(hyp, lg).split()
    return min((align(vistaar_normalize(r, lg).split(), h) for r in refs if r), key=lambda st: (st.errors, -st.ref_len))


def score_pair(ex: dict, hyp: str, lg: str, mode: str = "auto") -> EditStats:
    """English: official Whisper EnglishTextNormalizer on the FLEURS normalised reference when
    available (the protocol behind published en numbers; it deletes parenthesised text, so raw
    FLEURS references would be unfairly penalised). Rows with protocol='vistaar': AI4Bharat's Vistaar
    normalisation (comparable with IndicWhisper). Other languages: voiceai normaliser on raw ref."""
    if ex.get("protocol") == "vistaar":
        return align(vistaar_normalize(ex["ref"], lg).split(), vistaar_normalize(hyp, lg).split())
    if lg == "en":
        if not _EN_NORM:
            _EN_NORM.append(english_whisper_normalizer())
        n = _EN_NORM[0]
        if n is not None:
            return align(n(ex.get("ref_norm") or ex["ref"]).split(), n(hyp).split())
    return align(units(normalize(ex["ref"], lg), lg, mode=mode), units(normalize(hyp, lg), lg, mode=mode))


def read_manifest(path: str) -> list[dict]:
    """Reads a jsonl manifest and refuses one whose ids or audio paths repeat: a repeated audio path means
    clips overwrote each other on disk (Lahaja, 2026-11-22: 6,152 rows, 2,243 distinct files)."""
    with open(path, encoding="utf-8") as f:
        rows = [json.loads(l) for l in f if l.strip()]
    check_unique(rows, path)
    return rows


def check_unique(rows: list[dict], where: str = "manifest") -> None:
    for key in ("id", "audio"):
        vals = [r[key] for r in rows if key in r]
        if len(set(vals)) != len(vals):
            dup = len(vals) - len(set(vals))
            raise ValueError(f"{where}: {dup} repeated {key!r} values in {len(vals)} rows")


def run(manifest: Iterable[dict], model: Callable[[str, str], str], *, task: str = "asr",
        lang: str | None = None, mode: str = "auto", out_jsonl: str | None = None,
        prompt: str | None = None, batch_size: int = 1) -> dict:
    """Run one suite. Returns a score dict including per-slice breakdowns and 95 % CI."""
    rows = list(manifest)
    per_utt = []
    slices: dict[str, list[EditStats]] = defaultdict(list)
    t0 = time.time()
    # Resume: predictions already in <out>.partial (from a run that was interrupted) are reused for the rows they cover,
    # so a killed decode restarts where it stopped. The .partial is rewritten cleanly first (a line cut off by the
    # kill is dropped). The out dir is per model and decoding setting, so its partial belongs to the same system.
    resumed = {}
    if out_jsonl and os.path.exists(out_jsonl + ".partial"):
        with open(out_jsonl + ".partial", encoding="utf-8") as f:
            for line in f:
                try:
                    r = json.loads(line)
                    resumed[r["id"]] = r["pred"]
                except (ValueError, KeyError):
                    continue
    preds = [ex["hyp"] if "hyp" in ex else resumed.get(ex.get("id")) for ex in rows]
    todo = [i for i, p in enumerate(preds) if p is None]
    live = open(out_jsonl + ".partial", "w", encoding="utf-8") if out_jsonl else None
    if live:
        for ex, p in zip(rows, preds):
            if p is not None and "hyp" not in ex:
                live.write(json.dumps({"id": ex.get("id"), "pred": p}, ensure_ascii=False) + "\n")
        live.flush()
        if len(rows) - len(todo) and any("hyp" not in ex for ex in rows):
            print(f"resumed {len(rows) - len(todo)} of {len(rows)} from {out_jsonl}.partial", file=sys.stderr, flush=True)

    def instruction(ex):
        if task == "mcq":
            return ex["question"] + "\n" + "\n".join(f"({chr(65+i)}) {o}" for i, o in enumerate(ex["options"])) \
                + "\nAnswer with the option letter."
        return ex.get("prompt") or prompt or ASR_PROMPT

    if todo and batch_size > 1 and hasattr(model, "batch"):
        done = [0]

        def on_done(k, out):
            done[0] += 1
            if live:
                live.write(json.dumps({"id": rows[todo[k]].get("id"), "pred": out}, ensure_ascii=False) + "\n"); live.flush()
            if done[0] % 100 == 0:
                el = time.time() - t0
                print(f"[{done[0]}/{len(todo)}] {el / done[0]:.2f}s/utt, eta {el / done[0] * (len(todo) - done[0]) / 60:.1f} min",
                      file=sys.stderr, flush=True)
        outs = model.batch([(rows[i]["audio"], instruction(rows[i])) for i in todo], max_batch=batch_size, on_done=on_done)
        for i, out in zip(todo, outs):
            preds[i] = out
    else:
        for n, i in enumerate(todo):
            ex = rows[i]
            preds[i] = model(ex["audio"], instruction(ex))
            if live:
                live.write(json.dumps({"id": ex.get("id"), "pred": preds[i]}, ensure_ascii=False) + "\n"); live.flush()
            if (n + 1) % 25 == 0:
                el = time.time() - t0
                print(f"[{n + 1}/{len(todo)}] {el / (n + 1):.2f}s/utt, eta {el / (n + 1) * (len(todo) - n - 1) / 60:.1f} min",
                      file=sys.stderr, flush=True)
    if live:
        live.close()
    result = {"task": task, "n": len(rows), "normalizer": NORMALIZER_VERSION, "seconds": round(time.time() - t0, 2)}
    if task == "asr":
        lid_ok = 0
        loose = []
        lattice = []
        multiref = []
        for ex, out in zip(rows, preds):
            lid, text = strip_lid(out)
            lg = ex.get("lang", lang)
            if ex.get("protocol") == "vistaar":
                loose.append(align(orthography_loose(ex["ref"], lg).split(), orthography_loose(text, lg).split()))
            if ex.get("lattice"):
                slots = [{vistaar_normalize(alt, lg) for alt in slot} for slot in ex["lattice"] if slot]
                lattice.append(lattice_align(slots, vistaar_normalize(text, lg).split()))
            if ex.get("refs"):
                multiref.append(multiref_align(ex["refs"], text, lg))
            if lid and ex.get("lang_name"):
                lid_ok += int(lid.lower() == ex["lang_name"].lower())
            st = score_pair(ex, text, lg, mode)
            per_utt.append(st)
            for k, v in (ex.get("slice") or {}).items():
                slices[f"{k}={v}"].append(st)
        tot = sum(per_utt, EditStats())
        lo, hi = bootstrap_ci(per_utt, n_boot=500) if per_utt else (None, None)
        if vistaar_backend():
            result["vistaar_backend"] = vistaar_backend()
        result.update({"error_rate": tot.rate, "sub": tot.sub, "del": tot.dele, "ins": tot.ins,
                       "ref_units": tot.ref_len, "ci95": [lo, hi],
                       "lid_accuracy": lid_ok / len(rows) if any(r.get("lang_name") for r in rows) else None,
                       "slices": {k: sum(v, EditStats()).rate for k, v in sorted(slices.items())}})
        if loose:
            result["error_rate_orthography_loose"] = sum(loose, EditStats()).rate
        if lattice:
            result["error_rate_lattice"] = sum(lattice, EditStats()).rate   # approx. OIWER (variant-aware)
        if multiref:
            result["error_rate_multiref"] = sum(multiref, EditStats()).rate  # best of the human references
    elif task == "mcq":
        sel = [parse_choice(p, ex["options"]) for p, ex in zip(preds, rows)]
        result.update({"accuracy": sum(s == ex["gold"] for s, ex in zip(sel, rows)) / max(1, len(rows)),
                       "unparsed": sum(s is None for s in sel)})
    elif task == "nonspeech":
        result.update(hallucination_report([strip_lid(p)[1] for p in preds], lang or rows[0].get("lang", "en")))
    else:
        raise ValueError(task)
    if out_jsonl:
        with open(out_jsonl, "w", encoding="utf-8") as f:
            for ex, p in zip(rows, preds):
                f.write(json.dumps({"id": ex.get("id"), "pred": p}, ensure_ascii=False) + "\n")
    return result
