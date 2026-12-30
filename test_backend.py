"""Tests for the FastAPI BPE tokenizer backend (backend/app.py)."""

import os
import tempfile
import unittest

from fastapi.testclient import TestClient

from backend.app import app, create_app
from bpe import BPETokenizer


class TestBackendAPI(unittest.TestCase):

    def test_health_and_models_list(self):
        with TestClient(app) as client:
            health = client.get("/api/health")
            self.assertEqual(health.status_code, 200)
            h_data = health.json()
            self.assertEqual(h_data["status"], "ok")
            self.assertEqual(h_data["tiktoken_encoding"], "cl100k_base")
            self.assertGreaterEqual(h_data["models_loaded"], 5)

            models_resp = client.get("/api/models")
            self.assertEqual(models_resp.status_code, 200)
            models = models_resp.json()["models"]
            ids = {m["id"] for m in models}
            self.assertEqual(
                ids,
                {"demo_v289", "bpe_v512", "bpe_v1024", "bpe_v2048", "bpe_v4096"},
            )

    def test_tokenize_all_available_models_english_hindi_mixed(self):
        samples = [
            "Hello world! It's 2026.",
            "नमस्ते दुनिया, आप कैसे हैं?",
            "Mix: hello_world और हिंदी 😀",
        ]
        with TestClient(app) as client:
            model_ids = [m["id"] for m in client.get("/api/models").json()["models"]]
            for model_id in model_ids:
                for text in samples:
                    with self.subTest(model=model_id, text=text):
                        resp = client.post(
                            "/api/tokenize",
                            json={"text": text, "model": model_id},
                        )
                        self.assertEqual(resp.status_code, 200)
                        data = resp.json()
                        self.assertEqual(data["model"], model_id)
                        self.assertEqual(data["text"], text)
                        self.assertEqual(data["token_count"], len(data["token_ids"]))
                        self.assertEqual(len(data["tokens"]), data["token_count"])
                        self.assertEqual(data["byte_count"], len(text.encode("utf-8")))
                        self.assertEqual(data["char_count"], len(text))
                        for tok_info in data["tokens"]:
                            self.assertIsInstance(tok_info["id"], int)
                            self.assertIsInstance(tok_info["display"], str)
                            self.assertIsInstance(tok_info["bytes_hex"], list)
                            self.assertIsInstance(tok_info["is_valid_utf8"], bool)
                            self.assertIsInstance(tok_info["is_special"], bool)
                            if not tok_info["is_valid_utf8"]:
                                self.assertIsNone(tok_info["text"])
                                self.assertTrue(tok_info["display"].startswith("0x"))

    def test_tokenize_empty_and_invalid_model_or_path_traversal(self):
        with TestClient(app) as client:
            empty_resp = client.post(
                "/api/tokenize", json={"text": "", "model": "bpe_v512"}
            )
            self.assertEqual(empty_resp.status_code, 200)
            empty_data = empty_resp.json()
            self.assertEqual(empty_data["token_ids"], [])
            self.assertEqual(empty_data["token_count"], 0)
            self.assertEqual(empty_data["byte_count"], 0)
            self.assertEqual(empty_data["char_count"], 0)
            self.assertEqual(empty_data["bytes_per_token"], 0.0)
            self.assertEqual(empty_data["chars_per_token"], 0.0)

            for bad_model in ("nonexistent", "../merges.json", "artifacts/bpe_v512.json"):
                with self.subTest(model=bad_model):
                    resp = client.post(
                        "/api/tokenize", json={"text": "hi", "model": bad_model}
                    )
                    self.assertEqual(resp.status_code, 404)

    def test_compare_with_tiktoken_and_empty_input(self):
        with TestClient(app) as client:
            resp = client.post(
                "/api/compare",
                json={"text": "Hello नमस्ते दुनिया!", "model": "bpe_v4096"},
            )
            self.assertEqual(resp.status_code, 200)
            data = resp.json()
            self.assertEqual(data["custom"]["model"], "bpe_v4096")
            self.assertEqual(data["tiktoken"]["encoding"], "cl100k_base")
            self.assertEqual(data["tiktoken"]["vocab_size"], 100277)
            self.assertEqual(
                data["token_ratio"],
                round(data["custom"]["token_count"] / data["tiktoken"]["token_count"], 4),
            )

            empty = client.post(
                "/api/compare", json={"text": "", "model": "bpe_v512"}
            )
            self.assertEqual(empty.status_code, 200)
            self.assertEqual(empty.json()["token_ratio"], 0.0)

    def test_special_tokens_and_graceful_bad_registry_handling(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            sp_path = os.path.join(temp_dir, "sp.json")
            bad_path = os.path.join(temp_dir, "bad.json")
            missing_path = os.path.join(temp_dir, "missing.json")

            tok = BPETokenizer()
            tok.train("the cat sat. नमस्ते दुनिया", vocab_size=265)
            tok.register_special_tokens(["<|endoftext|>", "<|pad|>"])
            tok.save(sp_path)

            with open(bad_path, "w", encoding="utf-8") as f:
                f.write("{broken json")

            custom_app = create_app(
                model_registry={
                    "special": {"label": "Special Model", "path": sp_path},
                    "broken": {"label": "Broken", "path": bad_path},
                    "missing": {"label": "Missing", "path": missing_path},
                }
            )
            with TestClient(custom_app) as client:
                models = client.get("/api/models").json()["models"]
                self.assertEqual([m["id"] for m in models], ["special"])
                self.assertEqual(models[0]["special_tokens"], tok.special_tokens)

                resp = client.post(
                    "/api/tokenize",
                    json={"text": "<|endoftext|>the cat<|pad|>", "model": "special"},
                )
                self.assertEqual(resp.status_code, 200)
                tokens = resp.json()["tokens"]
                self.assertTrue(tokens[0]["is_special"])
                self.assertEqual(tokens[0]["text"], "<|endoftext|>")
                self.assertTrue(tokens[-1]["is_special"])
                self.assertEqual(tokens[-1]["text"], "<|pad|>")

    def test_malformed_requests_and_openapi_schema(self):
        with TestClient(app) as client:
            # Wrong type for text
            resp = client.post("/api/tokenize", json={"text": 123, "model": "bpe_v512"})
            self.assertEqual(resp.status_code, 422)

            # Empty model string
            resp = client.post("/api/tokenize", json={"text": "hi", "model": ""})
            self.assertEqual(resp.status_code, 422)

            # Swagger UI & OpenAPI JSON
            docs = client.get("/docs")
            self.assertEqual(docs.status_code, 200)
            openapi = client.get("/openapi.json")
            self.assertEqual(openapi.status_code, 200)
            paths = openapi.json()["paths"]
            for route in ("/api/health", "/api/models", "/api/tokenize", "/api/compare"):
                self.assertIn(route, paths)


if __name__ == "__main__":
    unittest.main()
