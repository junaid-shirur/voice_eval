from __future__ import annotations

import json
import os
import tempfile
import unittest

from stt_quality.score import char_multiref, macro_wer, score_language
from stt_quality.results import write_results


class ScoreTest(unittest.TestCase):
    def test_wer_and_cer_single_reference(self) -> None:
        rows = [
            {
                "id": "a",
                "audio": "a.wav",
                "ref": "hello world",
                "refs": ["hello world"],
                "lang": "en",
            }
        ]
        out = score_language(rows, {"a": "hello word"}, "hi")
        self.assertEqual(out["n"], 1)
        self.assertEqual(out["scored"], 1)
        self.assertAlmostEqual(out["wer"], 50.0, places=4)
        self.assertGreater(out["cer"], 0.0)

    def test_no_refs_uses_ref(self) -> None:
        rows = [{"id": "a", "audio": "a.wav", "ref": "hello world", "lang": "en"}]
        out = score_language(rows, {"a": "hello world"}, "hi")
        self.assertEqual(out["wer"], 0.0)
        self.assertEqual(out["cer"], 0.0)

    def test_missing_prediction_is_counted(self) -> None:
        rows = [
            {"id": "a", "audio": "a.wav", "ref": "one", "lang": "en"},
            {"id": "b", "audio": "b.wav", "ref": "two", "lang": "en"},
        ]
        out = score_language(rows, {"a": "one"}, "hi")
        self.assertEqual(out["n"], 2)
        self.assertEqual(out["scored"], 1)
        self.assertEqual(out["missing"], 1)

    def test_macro_is_unweighted(self) -> None:
        scores = {
            "hi": {"wer": 10.0, "scored": 1},
            "ta": {"wer": 20.0, "scored": 1},
            "bn": {"wer": 0.0, "scored": 0},
        }
        self.assertEqual(macro_wer(scores), 15.0)

    def test_char_multiref_chooses_best_reference(self) -> None:
        st = char_multiref(["abc", "abd"], "abc", "hi")
        self.assertEqual(st.errors, 0)


class ResultsTest(unittest.TestCase):
    def test_schema(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            path = os.path.join(td, "r_results.json")
            write_results(
                path,
                "STT Quality Score (100 - macro WER)",
                80.81,
                {"macro_wer": 19.19, "n_hi": 4598},
                {"languages": {"hi": {"wer": 10.39}}},
            )
            with open(path, encoding="utf-8") as f:
                payload = json.load(f)
        self.assertEqual(payload["metrics"]["main"]["value"], 80.81)
        self.assertEqual(payload["metrics"]["secondary"]["macro_wer"], 19.19)
        self.assertIn("hi", payload["metrics"]["additional"]["languages"])


if __name__ == "__main__":
    unittest.main()
