"""Unit tests for the tokenizer analysis phase."""

import csv
import os
import tempfile
import unittest
import tiktoken
from analyze_tokenizer import (
    DEMO_CORPUS_OVERLAP,
    EVAL_DATASET,
    TIKTOKEN_ENCODING,
    calculate_metrics,
    evaluate_sample,
    run_analysis,
)
from bpe import BPETokenizer


def _save_temp_tokenizer(temp_dir: str) -> tuple[str, BPETokenizer]:
    """Train and save a small deterministic tokenizer inside temp_dir."""
    tokenizer = BPETokenizer()
    tokenizer.train("the cat sat on the mat. नमस्ते दुनिया, नमस्ते दोस्त!", vocab_size=275)
    path = os.path.join(temp_dir, "merges.json")
    tokenizer.save(path)
    return path, tokenizer


class TestTokenizerAnalysis(unittest.TestCase):

    def test_calculate_metrics_normal(self):
        text = "hello world"  # 11 bytes, 11 chars
        tokens = [1, 2, 3, 4]  # 4 tokens
        metrics = calculate_metrics(text, tokens)

        self.assertEqual(metrics["bytes"], 11)
        self.assertEqual(metrics["characters"], 11)
        self.assertEqual(metrics["tokens"], 4)
        self.assertAlmostEqual(metrics["bytes_per_token"], 11 / 4, places=4)
        self.assertAlmostEqual(metrics["chars_per_token"], 11 / 4, places=4)

    def test_calculate_metrics_empty(self):
        metrics = calculate_metrics("", [])

        self.assertEqual(metrics["bytes"], 0)
        self.assertEqual(metrics["characters"], 0)
        self.assertEqual(metrics["tokens"], 0)
        self.assertEqual(metrics["bytes_per_token"], 0.0)
        self.assertEqual(metrics["chars_per_token"], 0.0)

    def test_dataset_categories_and_multiplicity(self):
        required_categories = [
            "English Prose",
            "Hindi Text (Devanagari)",
            "Python / Code",
            "Numbers and Punctuation",
            "Mixed English-Hindi",
            "Whitespace-heavy Text",
        ]
        for cat in required_categories:
            self.assertIn(cat, EVAL_DATASET)
            self.assertGreaterEqual(
                len(EVAL_DATASET[cat]),
                2,
                f"Category {cat} must contain multiple samples.",
            )
            for sample in EVAL_DATASET[cat]:
                self.assertIn("id", sample)
                self.assertIn("desc", sample)
                self.assertIn("text", sample)
                self.assertTrue(len(sample["text"]) > 0)

    def test_unique_sample_ids_and_overlap_notes(self):
        seen_ids: set[str] = set()
        for cat, samples in EVAL_DATASET.items():
            for sample in samples:
                sid = sample["id"]
                self.assertNotIn(sid, seen_ids, f"Duplicate sample_id {sid!r} in {cat}")
                seen_ids.add(sid)

        for sid in DEMO_CORPUS_OVERLAP:
            self.assertIn(sid, seen_ids, f"Overlap note references unknown sample_id {sid!r}")

    def test_evaluate_sample_empty_text(self):
        tokenizer = BPETokenizer()
        tik_enc = tiktoken.get_encoding(TIKTOKEN_ENCODING)
        empty_sample = {"id": "empty", "desc": "Empty input", "text": ""}

        row = evaluate_sample("Empty", empty_sample, tokenizer, tik_enc)

        self.assertEqual(row["bytes"], 0)
        self.assertEqual(row["characters"], 0)
        self.assertEqual(row["our_tokens"], 0)
        self.assertEqual(row["our_bytes_per_tok"], 0.0)
        self.assertEqual(row["our_chars_per_tok"], 0.0)
        self.assertEqual(row["tik_tokens"], 0)
        self.assertEqual(row["tik_bytes_per_tok"], 0.0)
        self.assertEqual(row["tik_chars_per_tok"], 0.0)
        self.assertEqual(row["token_ratio"], 0.0)

    def test_tokenizer_immutability(self):
        # Ensure that running analysis does not alter tokenizer vocabulary or merges
        tokenizer = BPETokenizer()
        tokenizer.train("the cat sat on the mat. नमस्ते", vocab_size=270)

        initial_merges = dict(tokenizer.merges)
        initial_vocab = dict(tokenizer.vocab)

        tik_enc = tiktoken.get_encoding(TIKTOKEN_ENCODING)
        sample = EVAL_DATASET["English Prose"][0]
        evaluate_sample("English Prose", sample, tokenizer, tik_enc)

        self.assertEqual(tokenizer.merges, initial_merges)
        self.assertEqual(tokenizer.vocab, initial_vocab)

    def test_tokenizer_immutability_during_run_analysis(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            tok_path, tokenizer = _save_temp_tokenizer(temp_dir)
            csv_path = os.path.join(temp_dir, "out.csv")

            with open(tok_path, "rb") as f:
                artifact_before = f.read()

            run_analysis(
                dataset=EVAL_DATASET,
                tokenizer_path=tok_path,
                csv_path=csv_path,
            )

            with open(tok_path, "rb") as f:
                artifact_after = f.read()

            self.assertEqual(artifact_after, artifact_before)
            reloaded = BPETokenizer.load(tok_path)
            self.assertEqual(reloaded.merges, tokenizer.merges)
            self.assertEqual(reloaded.vocab, tokenizer.vocab)

    def test_missing_tokenizer_raises_file_not_found(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            missing_path = os.path.join(temp_dir, "does_not_exist.json")
            csv_path = os.path.join(temp_dir, "out.csv")

            with self.assertRaises(FileNotFoundError):
                run_analysis(
                    dataset=EVAL_DATASET,
                    tokenizer_path=missing_path,
                    csv_path=csv_path,
                )
            self.assertFalse(os.path.exists(csv_path))

    def test_category_aggregation_uses_cumulative_sums(self):
        # Unequal-length samples so ratio-of-sums differs clearly from mean of ratios.
        custom_dataset = {
            "Test Cat": [
                {"id": "s1", "desc": "Short", "text": "a"},
                {"id": "s2", "desc": "Longer", "text": "the cat sat on the mat " * 6},
            ]
        }
        with tempfile.TemporaryDirectory() as temp_dir:
            tok_path, _ = _save_temp_tokenizer(temp_dir)
            csv_path = os.path.join(temp_dir, "agg.csv")

            rows, summaries = run_analysis(
                dataset=custom_dataset,
                tokenizer_path=tok_path,
                csv_path=csv_path,
            )

            total_bytes = sum(r["bytes"] for r in rows)
            total_chars = sum(r["characters"] for r in rows)
            total_our = sum(r["our_tokens"] for r in rows)
            total_tik = sum(r["tik_tokens"] for r in rows)

            s = summaries["Test Cat"]
            self.assertEqual(s["bytes"], total_bytes)
            self.assertEqual(s["characters"], total_chars)
            self.assertEqual(s["our_tokens"], total_our)
            self.assertEqual(s["tik_tokens"], total_tik)
            self.assertEqual(s["our_bytes_per_tok"], round(total_bytes / total_our, 2))
            self.assertEqual(s["our_chars_per_tok"], round(total_chars / total_our, 2))
            self.assertEqual(s["tik_bytes_per_tok"], round(total_bytes / total_tik, 2))
            self.assertEqual(s["tik_chars_per_tok"], round(total_chars / total_tik, 2))
            self.assertEqual(s["token_ratio"], round(total_our / total_tik, 2))

            # Confirm it is distinct from an unweighted mean of per-sample ratios.
            mean_ratio = round(sum(r["token_ratio"] for r in rows) / len(rows), 2)
            self.assertNotEqual(s["token_ratio"], mean_ratio)

    def test_csv_generation_and_exact_values(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            tok_path, _ = _save_temp_tokenizer(temp_dir)
            csv_path = os.path.join(temp_dir, "test_results.csv")
            rows, _ = run_analysis(
                dataset=EVAL_DATASET,
                tokenizer_path=tok_path,
                csv_path=csv_path,
            )

            self.assertTrue(os.path.exists(csv_path))
            total_samples = sum(len(samples) for samples in EVAL_DATASET.values())
            self.assertEqual(len(rows), total_samples)

            expected_fields = [
                "category",
                "sample_id",
                "description",
                "preview",
                "bytes",
                "characters",
                "our_tokens",
                "our_bytes_per_tok",
                "our_chars_per_tok",
                "tik_tokens",
                "tik_bytes_per_tok",
                "tik_chars_per_tok",
                "token_ratio",
            ]
            with open(csv_path, "r", newline="", encoding="utf-8") as f:
                reader = csv.DictReader(f)
                self.assertEqual(reader.fieldnames, expected_fields)
                csv_rows = list(reader)

            self.assertEqual(len(csv_rows), total_samples)
            for expected, actual in zip(rows, csv_rows):
                self.assertEqual(actual["category"], expected["category"])
                self.assertEqual(actual["sample_id"], expected["sample_id"])
                self.assertEqual(int(actual["bytes"]), expected["bytes"])
                self.assertEqual(int(actual["characters"]), expected["characters"])
                self.assertEqual(int(actual["our_tokens"]), expected["our_tokens"])
                self.assertEqual(float(actual["our_bytes_per_tok"]), expected["our_bytes_per_tok"])
                self.assertEqual(float(actual["our_chars_per_tok"]), expected["our_chars_per_tok"])
                self.assertEqual(int(actual["tik_tokens"]), expected["tik_tokens"])
                self.assertEqual(float(actual["tik_bytes_per_tok"]), expected["tik_bytes_per_tok"])
                self.assertEqual(float(actual["tik_chars_per_tok"]), expected["tik_chars_per_tok"])
                self.assertEqual(float(actual["token_ratio"]), expected["token_ratio"])


if __name__ == "__main__":
    unittest.main()
