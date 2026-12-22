"""Language-aware text normalisation for ASR scoring.

Design rules (see report §12, §20):
* One versioned normaliser per language, applied identically to reference and hypothesis.
* Never strip combining marks (Indic vowel signs, viramas, Arabic harakat are meaningful);
  Whisper's BasicTextNormalizer does, which under-reports Indic error rates.
* CJK and unspaced South-East-Asian scripts are scored per character (CER); others per word.
"""
from __future__ import annotations

import os
import re
import unicodedata

import regex

NORMALIZER_VERSION = "voiceai-norm-1.0"

# Scripts written without spaces between words -> score with characters.
CHAR_LEVEL_LANGS = {"zh", "yue", "ja", "th", "lo", "km", "my", "bo"}
_CJK = r"\p{Han}\p{Hiragana}\p{Katakana}"
_UNSPACED = r"\p{Thai}\p{Lao}\p{Khmer}\p{Myanmar}\p{Tibetan}"

# Bracketed annotations that are not speech: [noise], (laughs), <unk>, {..}
_BRACKETS = re.compile(r"\[[^\]]*\]|<[^>]*>|\{[^}]*\}")
_PARENS = re.compile(r"\([^)]*\)|（[^）]*）")

_CN_DIGITS = "零一二三四五六七八九"
_CN_UNITS = ["", "十", "百", "千"]
_CN_BIG = ["", "万", "亿", "万亿"]


def _int_to_chinese(n: int) -> str:
    if n == 0:
        return _CN_DIGITS[0]
    groups = []
    while n > 0:
        groups.append(n % 10000)
        n //= 10000
    out = ""
    need_zero = False
    for gi in range(len(groups) - 1, -1, -1):
        g = groups[gi]
        if g == 0:
            need_zero = bool(out)
            continue
        s = ""
        zero = False
        for ui in range(3, -1, -1):
            d = (g // (10 ** ui)) % 10
            if d == 0:
                zero = bool(s)
                continue
            if zero:
                s += _CN_DIGITS[0]
                zero = False
            s += _CN_DIGITS[d] + _CN_UNITS[ui]
        if (need_zero or (out and g < 1000)) and out:
            s = _CN_DIGITS[0] + s
        out += s + _CN_BIG[gi]
        need_zero = False
    if out.startswith("一十"):
        out = out[1:]  # 一十五 -> 十五
    return out


def arabic_to_chinese_numerals(text: str) -> str:
    """Convert Arabic numerals (integers, decimals, percentages) to Chinese reading form.

    '50' -> '五十', '3.14' -> '三点一四', '20%' -> '百分之二十'. Applied to both sides so that
    '50' and '五十' score as equal (the dominant cause of the 8.1 % vs 3.45 % FLEURS-zh gap).
    """
    def conv(m: re.Match) -> str:
        num, pct = m.group(1), m.group(2)
        if "." in num:
            a, b = num.split(".", 1)
            s = _int_to_chinese(int(a)) + "点" + "".join(_CN_DIGITS[int(c)] for c in b)
        elif len(num) > 1 and num.startswith("0"):
            s = "".join(_CN_DIGITS[int(c)] for c in num)  # codes / phone numbers read digit by digit
        else:
            s = _int_to_chinese(int(num))
        return ("百分之" + s) if pct else s
    text = re.sub(r"(?<=\d),(?=\d{3})", "", text)
    return re.sub(r"(\d+(?:\.\d+)?)(%?)", conv, text)


def _strip_punct_symbols(text: str) -> str:
    # Unicode punctuation (P*) and symbols (S*) -> space; keeps letters, marks (M*), numbers.
    return regex.sub(r"[\p{P}\p{S}]+", " ", text)


def _collapse(text: str) -> str:
    return " ".join(text.split())


def normalize(text: str, lang: str, *, remove_parenthetical: bool = False) -> str:
    """Normalise a transcript for scoring in language ``lang`` (ISO-639-1/3 code)."""
    lang = (lang or "").lower().split("-")[0].split("_")[0]
    t = unicodedata.normalize("NFKC" if lang in {"zh", "yue", "ja", "ko"} else "NFC", text)
    t = _BRACKETS.sub(" ", t)
    if remove_parenthetical:
        t = _PARENS.sub(" ", t)
    t = t.replace("​", "").replace("﻿", "")  # zero-width space / BOM (keep ZWJ/ZWNJ)
    if lang in {"zh", "yue"}:
        t = arabic_to_chinese_numerals(t)
    t = _strip_punct_symbols(t)
    t = t.casefold()
    t = _collapse(t)
    if lang in CHAR_LEVEL_LANGS:
        # remove spaces between CJK / unspaced-script characters, keep spaces around Latin words
        t = regex.sub(rf"(?<=[{_CJK}{_UNSPACED}])\s+(?=[{_CJK}{_UNSPACED}])", "", t)
    return t


def units(text: str, lang: str, *, mode: str = "auto") -> list[str]:
    """Split normalised text into scoring units.

    mode='word' -> whitespace tokens; 'char' -> characters without spaces;
    'mixed' -> CJK/unspaced characters individually + other words (MER for code-switching);
    'auto' -> 'mixed' for char-level languages, else 'word'.
    """
    lang = (lang or "").lower().split("-")[0]
    if mode == "auto":
        mode = "mixed" if lang in CHAR_LEVEL_LANGS else "word"
    if mode == "word":
        return text.split()
    if mode == "char":
        return [c for c in regex.findall(r"\X", text) if not c.isspace()]
    if mode == "mixed":
        return regex.findall(rf"[{_CJK}]|[{_UNSPACED}]\p{{M}}*|[^\s{_CJK}{_UNSPACED}]+", text)
    raise ValueError(mode)


_VISTAAR_DELETE = str.maketrans("", "", __import__("string").punctuation + "।۔'-॥")
_INDIC_NORM: dict = {}
_BACKEND: set = set()


def vistaar_backend() -> str:
    """Which normaliser backend(s) vistaar_normalize has used in this process ("" if not used yet)."""
    return "+".join(sorted(_BACKEND))


def vistaar_normalize(text: str, lang: str) -> str:
    """AI4Bharat Vistaar protocol (vistaar/evaluation.py), used for IndicWhisper's published numbers:
    delete ASCII punctuation and । ۔ ' - ॥ (deleted, not replaced by a space), apply the
    indic-nlp-library normaliser for every language except Urdu, collapse spaces. Without
    indic-nlp-library it raises, unless VOICEAI_ALLOW_NFC_FALLBACK=1 (then NFC is used and
    vistaar_backend() reports "nfc-fallback", which the runner records in every result file)."""
    lang = (lang or "").lower()[:2]
    t = text.translate(_VISTAAR_DELETE)
    if lang != "ur":
        if lang not in _INDIC_NORM:
            try:
                from indicnlp.normalize.indic_normalize import IndicNormalizerFactory
                _INDIC_NORM[lang] = IndicNormalizerFactory().get_normalizer(lang).normalize
                _BACKEND.add("indicnlp")
            except Exception as e:  # missing dependency: scores would silently differ from Vistaar's
                if os.environ.get("VOICEAI_ALLOW_NFC_FALLBACK") != "1":
                    raise RuntimeError("indic-nlp-library is required for the Vistaar protocol "
                                       "(set VOICEAI_ALLOW_NFC_FALLBACK=1 to score with NFC instead)") from e
                _INDIC_NORM[lang] = lambda s: unicodedata.normalize("NFC", s)
                _BACKEND.add("nfc-fallback")
        t = _INDIC_NORM[lang](t)
    return re.sub(" +", " ", t).strip()


def orthography_loose(text: str, lang: str) -> str:
    """Secondary, convention-insensitive view for Indic scripts (diagnostic, never the headline):
    Vistaar normalisation, then remove all Unicode punctuation (curly quotes survive Vistaar's ASCII
    list), drop nukta (U+093C) and map chandrabindu to anusvara. These differences are spelling
    conventions of a dataset (e.g. CommonVoice-hi writes no nukta), not recognition errors."""
    t = regex.sub(r"\p{P}+", " ", vistaar_normalize(text, lang))
    t = unicodedata.normalize("NFD", t).replace("\u093c", "").replace("\u0901", "\u0902")
    return " ".join(unicodedata.normalize("NFC", t).split())


def english_whisper_normalizer():
    """Return OpenAI's EnglishTextNormalizer if `openai-whisper` is installed (for parity with
    published English numbers), else None. Use it for en only."""
    try:  # pragma: no cover - optional dependency
        from whisper.normalizers import EnglishTextNormalizer
        return EnglishTextNormalizer()
    except Exception:
        return None
