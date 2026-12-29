"""Unit tests for Milestone 2 multilingual tokenizer experiments."""

import os
import unittest

from bpe import BPETokenizer
from run_experiments import (
    BASE_DIR,
    EVAL_DATASET_PATH,
    TRAIN_EN_PATH,
    TRAIN_HI_PATH,
    _aggregate_rows,
    check_leakage,
    compute_metrics,
    derive_prefix_tokenizer,
    load_eval_dataset,
)


class TestMilestone2Experiments(unittest.TestCase):

    def test_prefix_derived_matches_standalone_training(self):
        corpus = (
            "the quick brown fox jumps over the lazy dog. "
            "the cat sat on the mat while the dog watched. "
            "नमस्ते दुनिया, यह एक बहुभाषी परीक्षण पाठ है। "
            "हम अलग अलग शब्दों और मात्राओं की जाँच कर रहे हैं। "
        ) * 8

        base_tok = BPETokenizer()
        base_tok.train(corpus, vocab_size=340)

        probe_texts = [
            "the quick cat sat on the mat.",
            "नमस्ते दुनिया, यह परीक्षण है।",
            "mixed English और हिंदी 123!",
            "",
        ]

        for target_vocab in (260, 280, 300, 320):
            with self.subTest(target_vocab=target_vocab):
                standalone = BPETokenizer()
                standalone.train(corpus, vocab_size=target_vocab)

                derived = derive_prefix_tokenizer(base_tok, target_vocab)

                self.assertEqual(list(derived.merges.items()), list(standalone.merges.items()))
                self.assertEqual(derived.vocab, standalone.vocab)
                for text in probe_texts:
                    self.assertEqual(derived.encode(text), standalone.encode(text))
                    self.assertEqual(derived.decode(derived.encode(text)), text)

    def test_derive_prefix_rejects_invalid_vocab_size(self):
        tok = BPETokenizer()
        with self.assertRaises(ValueError):
            derive_prefix_tokenizer(tok, 255)

    def test_compute_metrics_and_empty_input(self):
        text = "hello नमस्ते"
        # 5 + 1 + 18 = 24 UTF-8 bytes; 5 + 1 + 6 = 12 chars; 2 whitespace-delimited units
        ids = [1, 2, 3, 4, 5, 6]
        m = compute_metrics(text, ids)
        self.assertEqual(m["bytes"], 24)
        self.assertEqual(m["characters"], 12)
        self.assertEqual(m["ws_units"], 2)
        self.assertEqual(m["tokens"], 6)
        self.assertAlmostEqual(m["bytes_per_token"], 4.0)
        self.assertAlmostEqual(m["chars_per_token"], 2.0)
        self.assertAlmostEqual(m["tokens_per_ws_unit"], 3.0)

        empty = compute_metrics("", [])
        self.assertEqual(empty["bytes"], 0)
        self.assertEqual(empty["ws_units"], 0)
        self.assertEqual(empty["bytes_per_token"], 0.0)
        self.assertEqual(empty["chars_per_token"], 0.0)
        self.assertEqual(empty["tokens_per_ws_unit"], 0.0)

    def test_aggregate_rows_uses_cumulative_sums(self):
        rows = [
            {"bytes": 10, "characters": 10, "ws_units": 1, "tokens": 5},
            {"bytes": 100, "characters": 50, "ws_units": 10, "tokens": 20},
        ]
        agg = _aggregate_rows(rows)
        self.assertEqual(agg["bytes"], 110)
        self.assertEqual(agg["characters"], 60)
        self.assertEqual(agg["ws_units"], 11)
        self.assertEqual(agg["tokens"], 25)
        self.assertEqual(agg["bytes_per_token"], round(110 / 25, 4))
        self.assertEqual(agg["chars_per_token"], round(60 / 25, 4))
        self.assertEqual(agg["tokens_per_ws_unit"], round(25 / 11, 4))

    def test_leakage_detector_catches_exact_and_unseen_word_overlap(self):
        fake_eval = {
            "categories": {
                "Test": [
                    {
                        "id": "t1",
                        "text": "Exact line in training corpus.",
                        "target_unseen_words": ["धूमकेतु"],
                    }
                ]
            }
        }
        result = check_leakage(
            train_en="Exact line in training corpus.\nOther line.",
            train_hi="यह धूमकेतु बहुत चमकीला है।",
            eval_data=fake_eval,
        )
        self.assertFalse(result["passed"])
        self.assertEqual(len(result["exact_overlaps"]), 1)
        self.assertEqual(result["exact_overlaps"][0]["line"], "Exact line in training corpus.")
        self.assertEqual(len(result["unseen_word_violations"]), 1)
        self.assertEqual(result["unseen_word_violations"][0]["word"], "धूमकेतु")

    def test_leakage_detector_catches_embedded_multiline_overlap(self):
        copied_line = "A line copied from training."
        fake_eval = {
            "categories": {
                "Multiline": [
                    {
                        "id": "ml1",
                        "text": f"A wrapper sentence.\n{copied_line}\nAnother sentence.",
                    }
                ]
            }
        }
        result = check_leakage(
            train_en=f"{copied_line}\nSome unrelated line.",
            train_hi="",
            eval_data=fake_eval,
        )
        self.assertFalse(result["passed"])
        self.assertEqual(
            result["exact_overlaps"],
            [{"sample_id": "ml1", "category": "Multiline", "line": copied_line}],
        )

    def test_leakage_seen_vs_unseen_tracking(self):
        fake_eval = {
            "categories": {
                "Mix": [
                    {"id": "m1", "text": "seenword unseenword, another!"},
                ]
            }
        }
        result = check_leakage(
            train_en="seenword is present here.",
            train_hi="",
            eval_data=fake_eval,
        )
        self.assertTrue(result["passed"])
        counts = result["seen_vs_unseen_by_category"]["Mix"]
        self.assertEqual(counts["seen_ws_units"], 1)
        self.assertEqual(counts["unseen_ws_units"], 2)
        self.assertEqual(counts["total_ws_units"], 3)

    def test_real_dataset_schema_and_zero_leakage(self):
        self.assertTrue(os.path.exists(TRAIN_EN_PATH))
        self.assertTrue(os.path.exists(TRAIN_HI_PATH))
        self.assertTrue(os.path.exists(EVAL_DATASET_PATH))

        with open(TRAIN_EN_PATH, "r", encoding="utf-8") as f:
            train_en = f.read()
        with open(TRAIN_HI_PATH, "r", encoding="utf-8") as f:
            train_hi = f.read()
        eval_data = load_eval_dataset(EVAL_DATASET_PATH)

        self.assertEqual(len(eval_data["categories"]), 6)
        seen_ids: set[str] = set()
        for cat, samples in eval_data["categories"].items():
            self.assertEqual(len(samples), 10, f"Expected 10 samples in {cat}")
            for sample in samples:
                self.assertNotIn(sample["id"], seen_ids)
                seen_ids.add(sample["id"])
                if cat == "Hindi Unseen / Rare Words":
                    self.assertTrue(sample.get("target_unseen_words"))

        leakage = check_leakage(train_en, train_hi, eval_data)
        self.assertTrue(leakage["passed"], f"Leakage detected: {leakage}")

    def test_original_baseline_untouched(self):
        # Confirm baseline files remain present alongside Milestone 2 assets.
        self.assertTrue(os.path.exists(os.path.join(BASE_DIR, "analyze_tokenizer.py")))
        self.assertTrue(os.path.exists(os.path.join(BASE_DIR, "analysis_results.csv")))
        self.assertTrue(os.path.exists(os.path.join(BASE_DIR, "merges.json")))


if __name__ == "__main__":
    unittest.main()
