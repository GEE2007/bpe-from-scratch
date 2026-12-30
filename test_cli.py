"""Unit tests for the command-line interface (cli.py)."""

import contextlib
import io
import json
import os
import tempfile
import unittest

import cli
from bpe import BPETokenizer


def _run_cli(argv: list[str]) -> tuple[int, str, str]:
    stdout_buf = io.StringIO()
    stderr_buf = io.StringIO()
    with contextlib.redirect_stdout(stdout_buf), contextlib.redirect_stderr(stderr_buf):
        code = cli.main(argv)
    return code, stdout_buf.getvalue(), stderr_buf.getvalue()


class TestCLI(unittest.TestCase):

    def test_train_with_and_without_special_tokens(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            corpus_path = os.path.join(temp_dir, "corpus.txt")
            plain_out = os.path.join(temp_dir, "plain.json")
            special_out = os.path.join(temp_dir, "special.json")
            with open(corpus_path, "w", encoding="utf-8") as f:
                f.write("the cat sat on the mat. नमस्ते दुनिया, नमस्ते दोस्त! " * 5)

            code, out, err = _run_cli([
                "train",
                "--input", corpus_path,
                "--output", plain_out,
                "--vocab-size", "270",
            ])
            self.assertEqual(code, 0)
            self.assertEqual(err, "")
            self.assertIn("Saved tokenizer", out)
            plain_tok = BPETokenizer.load(plain_out)
            self.assertEqual(plain_tok.special_tokens, {})

            code, out, err = _run_cli([
                "train",
                "--input", corpus_path,
                "--output", special_out,
                "--vocab-size", "270",
                "--special-token", "<|endoftext|>",
                "--special-token", "<|pad|>",
            ])
            self.assertEqual(code, 0)
            self.assertEqual(err, "")
            self.assertIn("special tokens=2", out)
            sp_tok = BPETokenizer.load(special_out)
            self.assertEqual(sp_tok.merges, plain_tok.merges)
            self.assertEqual(set(sp_tok.special_tokens.keys()), {"<|endoftext|>", "<|pad|>"})
            self.assertTrue(all(tid >= max(sp_tok.vocab) + 1 for tid in sp_tok.special_tokens.values()))

    def test_encode_and_decode_inline_file_unicode_and_special_tokens(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            corpus_path = os.path.join(temp_dir, "corpus.txt")
            model_path = os.path.join(temp_dir, "model.json")
            text_path = os.path.join(temp_dir, "sample.txt")
            ids_path = os.path.join(temp_dir, "ids.txt")

            with open(corpus_path, "w", encoding="utf-8") as f:
                f.write("the cat sat. नमस्ते दुनिया, नमस्ते दोस्त! " * 4)

            code, _, err = _run_cli([
                "train",
                "--input", corpus_path,
                "--output", model_path,
                "--vocab-size", "272",
                "--special-token", "<|endoftext|>",
                "--special-token", "<|pad|>",
            ])
            self.assertEqual(code, 0, err)

            sample = "<|endoftext|>the cat नमस्ते दुनिया<|pad|>"
            # Encode inline
            code, out, err = _run_cli(["encode", "--model", model_path, "--text", sample])
            self.assertEqual(code, 0)
            self.assertEqual(err, "")
            ids = json.loads(out)
            self.assertIsInstance(ids, list)
            self.assertTrue(all(isinstance(i, int) for i in ids))

            tok = BPETokenizer.load(model_path)
            self.assertEqual(ids[0], tok.special_tokens["<|endoftext|>"])
            self.assertEqual(ids[-1], tok.special_tokens["<|pad|>"])

            # Encode from file produces identical IDs
            with open(text_path, "w", encoding="utf-8") as f:
                f.write(sample)
            code, out_file, err = _run_cli(["encode", "--model", model_path, "--input", text_path])
            self.assertEqual(code, 0)
            self.assertEqual(err, "")
            self.assertEqual(json.loads(out_file), ids)

            # Decode JSON array, whitespace-separated, comma-separated, and from file
            json_str = json.dumps(ids)
            space_str = " ".join(str(i) for i in ids)
            comma_str = ",".join(str(i) for i in ids)
            comma_space_str = ", ".join(str(i) for i in ids)

            for raw in (json_str, space_str, comma_str, comma_space_str):
                with self.subTest(raw=raw):
                    code, dec_out, dec_err = _run_cli([
                        "decode", "--model", model_path, "--ids", raw
                    ])
                    self.assertEqual(code, 0)
                    self.assertEqual(dec_err, "")
                    self.assertEqual(dec_out.rstrip("\n"), sample)

            with open(ids_path, "w", encoding="utf-8") as f:
                f.write(json_str)
            code, dec_file_out, dec_file_err = _run_cli([
                "decode", "--model", model_path, "--input", ids_path
            ])
            self.assertEqual(code, 0)
            self.assertEqual(dec_file_err, "")
            self.assertEqual(dec_file_out.rstrip("\n"), sample)

            # Empty JSON array decodes cleanly to empty text
            code, empty_out, empty_err = _run_cli([
                "decode", "--model", model_path, "--ids", "[]"
            ])
            self.assertEqual(code, 0)
            self.assertEqual(empty_err, "")
            self.assertEqual(empty_out, "\n")

    def test_parse_token_ids_rejects_invalid_inputs(self):
        bad_inputs = [
            "",
            "   ",
            "[true]",
            "[false, 1]",
            "[1.5]",
            "[-1]",
            "[[1, 2]]",
            '["1"]',
            "[1, 2",
            "{}",
            "1 -2 3",
            "1.5 2",
            "1, , 2",
            "1,2,",
            "abc",
        ]
        for raw in bad_inputs:
            with self.subTest(raw=raw):
                with self.assertRaises(ValueError):
                    cli.parse_token_ids(raw)

    def test_inspect_plain_and_special_models(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            plain_path = os.path.join(temp_dir, "plain.json")
            sp_path = os.path.join(temp_dir, "sp.json")

            tok = BPETokenizer()
            tok.train("the cat sat. the cat sat.", vocab_size=260)
            tok.save(plain_path)

            code, out, err = _run_cli(["inspect", "--model", plain_path])
            self.assertEqual(code, 0)
            self.assertEqual(err, "")
            self.assertIn(f"Model: {plain_path}", out)
            self.assertIn(f"Ordinary vocab size: {len(tok.vocab)}", out)
            self.assertIn("Special tokens: 0 (none)", out)

            tok.register_special_tokens(["<|endoftext|>"])
            tok.save(sp_path)

            code, out, err = _run_cli(["inspect", "--model", sp_path])
            self.assertEqual(code, 0)
            self.assertEqual(err, "")
            self.assertIn("Special tokens: 1", out)
            self.assertIn("'<|endoftext|>'", out)
            self.assertIn(f"Total tokens: {len(tok.vocab) + 1}", out)

    def test_error_handling_and_exit_codes(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            missing = os.path.join(temp_dir, "missing.json")
            bad_json = os.path.join(temp_dir, "bad.json")
            bad_schema = os.path.join(temp_dir, "bad_schema.json")
            valid_model = os.path.join(temp_dir, "valid.json")
            corpus = os.path.join(temp_dir, "corpus.txt")
            out_model = os.path.join(temp_dir, "out.json")

            with open(bad_json, "w", encoding="utf-8") as f:
                f.write("{not valid json")
            with open(bad_schema, "w", encoding="utf-8") as f:
                f.write(json.dumps({"not_merges": []}))
            with open(corpus, "w", encoding="utf-8") as f:
                f.write("hello world hello world")

            tok = BPETokenizer()
            tok.save(valid_model)

            # Missing model file
            code, _, err = _run_cli(["inspect", "--model", missing])
            self.assertEqual(code, 1)
            self.assertIn("Error:", err)

            # Malformed JSON model
            code, _, err = _run_cli(["inspect", "--model", bad_json])
            self.assertEqual(code, 1)
            self.assertIn("Error:", err)

            # Missing merges field
            code, _, err = _run_cli(["encode", "--model", bad_schema, "--text", "hi"])
            self.assertEqual(code, 1)
            self.assertIn("Error:", err)

            # Invalid vocab_size
            code, _, err = _run_cli([
                "train", "--input", corpus, "--output", out_model, "--vocab-size", "255"
            ])
            self.assertEqual(code, 1)
            self.assertIn("Error:", err)

            # Unknown token ID on decode
            code, _, err = _run_cli([
                "decode", "--model", valid_model, "--ids", "[999999]"
            ])
            self.assertEqual(code, 1)
            self.assertIn("Unknown token ID: 999999", err)

            # Invalid ID format on decode
            code, _, err = _run_cli([
                "decode", "--model", valid_model, "--ids", "[1.5]"
            ])
            self.assertEqual(code, 1)
            self.assertIn("Error:", err)


if __name__ == "__main__":
    unittest.main()
