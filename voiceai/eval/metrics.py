"""ASR / diarization / hallucination metrics with error breakdowns.

Everything is corpus-level (sum of errors / sum of reference units), which is what published
leaderboards report, plus per-slice and bootstrap-CI helpers.
"""
from __future__ import annotations

import itertools
import random
from dataclasses import dataclass, field

from .normalize import normalize, units


@dataclass
class EditStats:
    sub: int = 0
    dele: int = 0
    ins: int = 0
    ref_len: int = 0
    ops: list = field(default_factory=list)  # per ref/hyp alignment: ('C'|'S'|'D'|'I', ref_idx, hyp_idx)

    @property
    def errors(self) -> int:
        return self.sub + self.dele + self.ins

    @property
    def rate(self) -> float:
        return self.errors / self.ref_len if self.ref_len else (0.0 if self.ins == 0 else float("inf"))

    def __add__(self, o: "EditStats") -> "EditStats":
        return EditStats(self.sub + o.sub, self.dele + o.dele, self.ins + o.ins, self.ref_len + o.ref_len)


def align(ref: list[str], hyp: list[str], *, keep_ops: bool = True) -> EditStats:
    """Minimum-edit (Levenshtein) alignment with S/D/I counts. The total S+D+I is the minimum edit
    distance (so WER equals Vistaar's/jiwer's). Among minimum-edit paths, the one with the fewest
    substitutions (most correct words) is chosen: "A पर आरोप B" vs "A आरोप C B" is D(पर) + I(C) with
    आरोप correct, not S(पर→आरोप) + S(आरोप→C). Costs are lexicographic: W*errors + substitutions."""
    W = 1 << 20
    n, m = len(ref), len(hyp)
    prev = [j * W for j in range(m + 1)]
    back = [[0] * (m + 1) for _ in range(n + 1)]
    for j in range(1, m + 1):
        back[0][j] = 3  # insertion
    for i in range(1, n + 1):
        cur = [i * W] + [0] * m
        back[i][0] = 2  # deletion
        ri = ref[i - 1]
        for j in range(1, m + 1):
            if ri == hyp[j - 1]:
                c, b = prev[j - 1], 0
            else:
                c, b = prev[j - 1] + W + 1, 1
            d = prev[j] + W
            if d < c:
                c, b = d, 2
            ins = cur[j - 1] + W
            if ins < c:
                c, b = ins, 3
            cur[j] = c
            back[i][j] = b
        prev = cur
    st = EditStats(ref_len=n)
    i, j, ops = n, m, []
    while i > 0 or j > 0:
        b = back[i][j]
        if i > 0 and j > 0 and b in (0, 1):
            ops.append(("C" if b == 0 else "S", i - 1, j - 1))
            if b == 1:
                st.sub += 1
            i, j = i - 1, j - 1
        elif i > 0 and (b == 2 or j == 0):
            ops.append(("D", i - 1, None)); st.dele += 1; i -= 1
        else:
            ops.append(("I", None, j - 1)); st.ins += 1; j -= 1
    st.ops = ops[::-1]
    return st


def error_rate(refs: list[str], hyps: list[str], lang: str, *, mode: str = "auto",
               normalized: bool = False) -> EditStats:
    """Corpus WER/CER/MER. ``mode``: 'word' | 'char' | 'mixed' | 'auto'."""
    total = EditStats()
    if len(refs) != len(hyps):
        raise ValueError("refs and hyps differ in length")
    for r, h in zip(refs, hyps):
        if not normalized:
            r, h = normalize(r, lang), normalize(h, lang)
        s = align(units(r, lang, mode=mode), units(h, lang, mode=mode))
        total = total + s
    return total


def bootstrap_ci(per_utt: list[EditStats], n_boot: int = 1000, alpha: float = 0.05, seed: int = 0):
    """Percentile bootstrap CI of corpus error rate over utterances."""
    rng = random.Random(seed)
    k = len(per_utt)
    rates = []
    for _ in range(n_boot):
        e = r = 0
        for _ in range(k):
            s = per_utt[rng.randrange(k)]
            e += s.errors; r += s.ref_len
        rates.append(e / r if r else 0.0)
    rates.sort()
    lo = rates[int(alpha / 2 * n_boot)]
    hi = rates[min(n_boot - 1, int((1 - alpha / 2) * n_boot))]
    return lo, hi


# ----------------------------------------------------------------------------- speaker metrics
def cp_error_rate(ref_by_spk: dict[str, str], hyp_by_spk: dict[str, str], lang: str,
                  mode: str = "auto") -> EditStats:
    """Concatenated minimum-permutation WER (cpWER, CHiME-6): best speaker mapping of
    per-speaker concatenated transcripts. Unmatched speakers count as all-deletion/insertion."""
    rs = {k: units(normalize(v, lang), lang, mode=mode) for k, v in ref_by_spk.items()}
    hs = {k: units(normalize(v, lang), lang, mode=mode) for k, v in hyp_by_spk.items()}
    rk, hk = list(rs), list(hs)
    size = max(len(rk), len(hk))
    rk += [None] * (size - len(rk)); hk += [None] * (size - len(hk))
    cache = {}
    def cost(a, b):
        if (a, b) not in cache:
            cache[(a, b)] = align(rs.get(a, []) if a else [], hs.get(b, []) if b else [])
        return cache[(a, b)]
    if size > 8:
        raise ValueError("cpWER brute force supports <= 8 speakers; use a Hungarian solver")
    best = None
    for perm in itertools.permutations(hk):
        tot = EditStats()
        for a, b in zip(rk, perm):
            tot = tot + cost(a, b)
        if best is None or tot.errors < best.errors:
            best = tot
    return best


def der(ref: list[tuple[float, float, str]], hyp: list[tuple[float, float, str]],
        step: float = 0.01, collar: float = 0.0) -> dict:
    """Frame-based diarization error rate (NIST definition, overlap-aware) with optimal
    one-to-one speaker mapping. Segments are (start_s, end_s, speaker)."""
    end = max([e for _, e, _ in ref] + [e for _, e, _ in hyp] + [0.0])
    nf = int(end / step) + 1
    rspk = sorted({s for *_, s in ref}); hspk = sorted({s for *_, s in hyp})
    def frames(segs, spk):
        fr = [set() for _ in range(nf)]
        for s, e, k in segs:
            for f in range(int(round(s / step)), min(nf, int(round(e / step)))):
                fr[f].add(k)
        return fr
    R, H = frames(ref, rspk), frames(hyp, hspk)
    skip = set()
    if collar > 0:
        c = int(round(collar / step))
        for s, e, _ in ref:
            for t in (s, e):
                f0 = int(round(t / step))
                skip.update(range(max(0, f0 - c), min(nf, f0 + c)))
    # co-occurrence matrix for mapping
    co = {(a, b): 0 for a in rspk for b in hspk}
    for f in range(nf):
        if f in skip:
            continue
        for a in R[f]:
            for b in H[f]:
                co[(a, b)] += 1
    size = max(len(rspk), len(hspk))
    rr = rspk + [None] * (size - len(rspk)); hh = hspk + [None] * (size - len(hspk))
    best_map, best_score = {}, -1
    if size <= 8:
        for perm in itertools.permutations(hh):
            sc = sum(co.get((a, b), 0) for a, b in zip(rr, perm) if a and b)
            if sc > best_score:
                best_score, best_map = sc, {b: a for a, b in zip(rr, perm) if a and b}
    else:  # greedy fallback
        used = set()
        for (a, b), v in sorted(co.items(), key=lambda x: -x[1]):
            if a not in best_map.values() and b not in used:
                best_map[b] = a; used.add(b)
    miss = fa = conf = total = 0
    for f in range(nf):
        if f in skip:
            continue
        nr, nh = len(R[f]), len(H[f])
        correct = len(R[f] & {best_map.get(b) for b in H[f]})
        total += nr
        miss += max(0, nr - nh); fa += max(0, nh - nr); conf += min(nr, nh) - correct
    d = (miss + fa + conf) / total if total else 0.0
    return {"der": d, "miss": miss * step, "false_alarm": fa * step, "confusion": conf * step,
            "scored_speech": total * step, "mapping": best_map}


# ----------------------------------------------------------------------------- long-form / robustness
def boundary_error_profile(ref_words: list[str], ref_times: list[float], hyp: list[str],
                           chunk_s: float = 30.0, window_s: float = 2.0) -> dict:
    """Error rate for reference words within ±window of encoder chunk boundaries vs elsewhere.
    ``ref_times`` are word centre times (s). Insertions are charged to the preceding ref word."""
    st = align(ref_words, hyp)
    near = [abs(t - round(t / chunk_s) * chunk_s) <= window_s and t > window_s for t in ref_times]
    err = [0] * len(ref_words)
    last = 0
    for op, i, _ in st.ops:
        if i is not None:
            last = i
            if op in ("S", "D"):
                err[i] += 1
        elif op == "I" and ref_words:
            err[last] += 1
    n_near = sum(near); n_far = len(near) - n_near
    e_near = sum(e for e, nb in zip(err, near) if nb); e_far = sum(e for e, nb in zip(err, near) if not nb)
    return {"near_boundary_rate": e_near / n_near if n_near else None,
            "elsewhere_rate": e_far / n_far if n_far else None, "near_words": n_near, "far_words": n_far}


def repetition_loop(text: str, n: int = 3, min_repeats: int = 3) -> bool:
    """True if some n-gram repeats consecutively >= min_repeats times (decoder loop signature)."""
    toks = text.split() if " " in text.strip() else list(text.replace(" ", ""))
    for size in range(1, n + 1):
        for start in range(0, max(0, len(toks) - size * min_repeats) + 1):
            gram = toks[start:start + size]
            k = 1
            while toks[start + k * size:start + (k + 1) * size] == gram:
                k += 1
            if k >= min_repeats:
                return True
    return False


def hallucination_report(nonspeech_outputs: list[str], lang: str) -> dict:
    """Outputs produced for non-speech inputs (music, noise, silence). Ideal: all empty."""
    normed = [normalize(o, lang) for o in nonspeech_outputs]
    non_empty = sum(1 for o in normed if o)
    loops = sum(1 for o in normed if o and repetition_loop(o))
    return {"n": len(normed), "non_empty_rate": non_empty / max(1, len(normed)),
            "loop_rate": loops / max(1, len(normed)),
            "mean_units": sum(len(units(o, lang)) for o in normed) / max(1, len(normed))}


def lattice_align(slots: list, hyp: list, match=None) -> EditStats:
    """Minimum-edit alignment of hypothesis words against a reference lattice: slot i is a set of accepted
    spellings (already normalised); a hypothesis word matches the slot if it equals any of them, or, when
    `match(word, slot)` is given, if that returns True. Same lexicographic tie-break as `align`. Approximates
    OIWER (Voice of India / OAL Hindi), which also allows spelling, segmentation and transliteration variants;
    multi-word alternatives are matched only whole."""
    W = 1 << 20
    n, m = len(slots), len(hyp)
    prev = [j * W for j in range(m + 1)]
    back = [[0] * (m + 1) for _ in range(n + 1)]
    for j in range(1, m + 1):
        back[0][j] = 3
    for i in range(1, n + 1):
        cur = [i * W] + [0] * m
        back[i][0] = 2
        si = slots[i - 1]
        for j in range(1, m + 1):
            if hyp[j - 1] in si or (match is not None and match(hyp[j - 1], si)):
                c, b = prev[j - 1], 0
            else:
                c, b = prev[j - 1] + W + 1, 1
            d = prev[j] + W
            if d < c:
                c, b = d, 2
            ins = cur[j - 1] + W
            if ins < c:
                c, b = ins, 3
            cur[j] = c
            back[i][j] = b
        prev = cur
    st = EditStats(ref_len=n)
    i, j = n, m
    while i > 0 or j > 0:
        b = back[i][j]
        if i > 0 and j > 0 and b in (0, 1):
            st.sub += b == 1; i, j = i - 1, j - 1
        elif i > 0 and (b == 2 or j == 0):
            st.dele += 1; i -= 1
        else:
            st.ins += 1; j -= 1
    return st
