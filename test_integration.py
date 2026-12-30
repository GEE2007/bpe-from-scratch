"""End-to-end integration tests for BPETokenizer, CLI, artifacts, and trainers."""

import contextlib
import io
import json
import os
import tempfile
import unittest

import cli
from bpe import BPETokenizer

BASE_DIR = os.path.dirname(os.path.abspath(__file__))


def _invoke_cli(argv: list[str]) -> tuple[int, str, str]:
    stdout_buf = io.StringIO()
    stderr_buf = io.StringIO()
    with contextlib.redirect_stdout(stdout_buf), contextlib.redirect_stderr(stderr_buf):
        code = cli.main(argv)
    return code, stdout_buf.getvalue(), stderr_buf.getvalue()


class TestBPEIntegration(unittest.TestCase):

    def test_python_api_multilingual_workflow(self):
        corpus = (
            "Hello world! It's 2026, user_name_123 is ready. "
            "नमस्ते दुनिया, नमस्ते दोस्त! यह हिंदी और English का मिश्रण है। "
            "Hello world! It's 2026, user_name_123 is ready. "
        ) * 3

        with tempfile.TemporaryDirectory() as temp_dir:
            corpus_path = os.path.join(temp_dir, "train.txt")
            model_path = os.path.join(temp_dir, "model.json")
            with open(corpus_path, "w", encoding="utf-8") as f:
                f.write(corpus)

            with open(corpus_path, "r", encoding="utf-8") as f:
                train_text = f.read()

            tok = BPETokenizer()
            tok.train(train_text, vocab_size=300)
            tok.register_special_tokens(["<|endoftext|>", "<|pad|>", "<|unk|>"])
            tok.save(model_path)

            loaded = BPETokenizer.load(model_path)
            self.assertEqual(loaded.merges, tok.merges)
            self.assertEqual(loaded.vocab, tok.vocab)
            self.assertEqual(loaded.special_tokens, tok.special_tokens)

            samples = [
                "Hello world! It's 2026.",
                "नमस्ते दुनिया, नमस्ते दोस्त!",
                "Mix: user_name_123 और हिंदी — 100% ok?!",
                "<|endoftext|>Hello नमस्ते<|pad|><|pad|>दुनिया<|unk|><|endoftext|>",
                "<|unregistered|> stays ordinary text.",
            ]
            for text in samples:
                with self.subTest(text=text):
                    ids = loaded.encode(text)
                    self.assertTrue(all(isinstance(i, int) for i in ids))
                    self.assertEqual(loaded.decode(ids), text)

    def test_cli_end_to_end_workflow(self):
        corpus = (
            "the cat sat on the mat. the cat ate the rat. "
            "नमस्ते दुनिया, नमस्ते दोस्त! python_3_14 ready. "
        ) * 4

        with tempfile.TemporaryDirectory() as temp_dir:
            corpus_path = os.path.join(temp_dir, "train.txt")
            model_path = os.path.join(temp_dir, "cli_model.json")
            with open(corpus_path, "w", encoding="utf-8") as f:
                f.write(corpus)

            code, train_out, train_err = _invoke_cli([
                "train",
                "--input", corpus_path,
                "--output", model_path,
                "--vocab-size", "285",
                "--special-token", "<|endoftext|>",
                "--special-token", "<|pad|>",
            ])
            self.assertEqual(code, 0, train_err)
            self.assertEqual(train_err, "")
            self.assertIn("Saved tokenizer", train_out)

            sample = "<|endoftext|>the cat नमस्ते<|pad|>python_3_14"
            code, enc_out, enc_err = _invoke_cli([
                "encode", "--model", model_path, "--text", sample,
            ])
            self.assertEqual(code, 0, enc_err)
            self.assertEqual(enc_err, "")
            ids = json.loads(enc_out)

            code, dec_out, dec_err = _invoke_cli([
                "decode", "--model", model_path, "--ids", json.dumps(ids),
            ])
            self.assertEqual(code, 0, dec_err)
            self.assertEqual(dec_err, "")
            self.assertEqual(dec_out.rstrip("\n"), sample)

            code, insp_out, insp_err = _invoke_cli([
                "inspect", "--model", model_path,
            ])
            self.assertEqual(code, 0, insp_err)
            self.assertEqual(insp_err, "")
            loaded = BPETokenizer.load(model_path)
            self.assertIn(f"Ordinary vocab size: {len(loaded.vocab)}", insp_out)
            self.assertIn(f"{len(loaded.merges)} learned merges", insp_out)
            self.assertIn("Special tokens: 2", insp_out)
            self.assertIn("'<|endoftext|>'", insp_out)
            self.assertIn("'<|pad|>'", insp_out)
            self.assertIn(
                f"Total tokens: {len(loaded.vocab) + len(loaded.special_tokens)}",
                insp_out,
            )

    def test_backward_compatibility_with_tracked_artifacts(self):
        artifact_paths = [
            os.path.join(BASE_DIR, "merges.json"),
            os.path.join(BASE_DIR, "artifacts", "bpe_v512.json"),
            os.path.join(BASE_DIR, "artifacts", "bpe_v1024.json"),
            os.path.join(BASE_DIR, "artifacts", "bpe_v2048.json"),
            os.path.join(BASE_DIR, "artifacts", "bpe_v4096.json"),
        ]
        probe_texts = [
            "the cat sat on the mat",
            "नमस्ते दुनिया",
            "hello_world 123 !?",
        ]

        with tempfile.TemporaryDirectory() as temp_dir:
            for path in artifact_paths:
                with self.subTest(artifact=os.path.basename(path)):
                    self.assertTrue(os.path.exists(path))
                    tok = BPETokenizer.load(path)
                    self.assertEqual(tok.special_tokens, {})
                    self.assertEqual(tok.reserved_special_ids, set())

                    expected_encodings = {t: tok.encode(t) for t in probe_texts}
                    for t, ids in expected_encodings.items():
                        self.assertEqual(tok.decode(ids), t)

                    # Re-saving an old-format model must not add "special_tokens"
                    resaved_path = os.path.join(temp_dir, os.path.basename(path))
                    tok.save(resaved_path)
                    with open(resaved_path, "r", encoding="utf-8") as f:
                        saved_json = json.load(f)
                    self.assertEqual(list(saved_json.keys()), ["merges"])

                    reloaded = BPETokenizer.load(resaved_path)
                    for t, ids in expected_encodings.items():
                        self.assertEqual(reloaded.encode(t), ids)

        # Verify exact known baseline encoding for merges.json
        demo = BPETokenizer.load(os.path.join(BASE_DIR, "merges.json"))
        self.assertEqual(demo.encode("नमस्ते दुनिया"), [275, 32, 286])

    def test_trainer_parity_across_special_token_regimes(self):
        corpus = (
            "the cat sat on the mat. the cat ate the rat. "
            "नमस्ते दुनिया, नमस्ते दोस्त! "
        ) * 3

        scenarios = [
            ("no_special", {}, 265),
            ("reserved_inside_range", {"<|eot|>": 256, "<|pad|>": 259}, 264),
            ("tight_budget_two_slots", {"<|a|>": 256, "<|b|>": 257, "<|c|>": 259}, 261),
        ]

        for label, special_map, vocab_size in scenarios:
            with self.subTest(scenario=label):
                tok_inc = BPETokenizer()
                tok_naive = BPETokenizer()
                if special_map:
                    tok_inc.register_special_tokens(special_map)
                    tok_naive.register_special_tokens(special_map)

                tok_inc.train(corpus, vocab_size=vocab_size)
                tok_naive.train_naive(corpus, vocab_size=vocab_size)

                self.assertEqual(tok_inc.merges, tok_naive.merges)
                self.assertEqual(tok_inc.vocab, tok_naive.vocab)
                self.assertTrue(all(tid < vocab_size for tid in tok_inc.vocab))
                for reserved_id in special_map.values():
                    self.assertNotIn(reserved_id, tok_inc.vocab)

    def test_end_to_end_error_cases(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            missing_train = os.path.join(temp_dir, "missing_train.txt")
            corpus_path = os.path.join(temp_dir, "corpus.txt")
            out_model = os.path.join(temp_dir, "out.json")
            bad_model = os.path.join(temp_dir, "bad.json")

            with open(corpus_path, "w", encoding="utf-8") as f:
                f.write("hello world hello world")
            with open(bad_model, "w", encoding="utf-8") as f:
                f.write("{corrupted json")

            # Missing training input file
            code, _, err = _invoke_cli([
                "train", "--input", missing_train, "--output", out_model, "--vocab-size", "260",
            ])
            self.assertEqual(code, 1)
            self.assertIn("Error:", err)
            self.assertFalse(os.path.exists(out_model))

            # Invalid vocab size
            code, _, err = _invoke_cli([
                "train", "--input", corpus_path, "--output", out_model, "--vocab-size", "100",
            ])
            self.assertEqual(code, 1)
            self.assertIn("Error:", err)

            # Duplicate special tokens during CLI training
            code, _, err = _invoke_cli([
                "train",
                "--input", corpus_path,
                "--output", out_model,
                "--vocab-size", "260",
                "--special-token", "<|dup|>",
                "--special-token", "<|dup|>",
            ])
            self.assertEqual(code, 1)
            self.assertIn("Duplicate special token", err)

            # Malformed model JSON on encode
            code, _, err = _invoke_cli([
                "encode", "--model", bad_model, "--text", "hello",
            ])
            self.assertEqual(code, 1)
            self.assertIn("Invalid model JSON", err)

            # Unknown token ID during decode via valid saved model
            tok = BPETokenizer()
            tok.train("hello world hello world", vocab_size=260)
            tok.save(out_model)
            code, _, err = _invoke_cli([
                "decode", "--model", out_model, "--ids", "[123456]",
            ])
            self.assertEqual(code, 1)
            self.assertIn("Unknown token ID: 123456", err)


if __name__ == "__main__":
    unittest.main()
