
import unittest
from bpe import BPETokenizer


class TestBPETokenizer(unittest.TestCase):

    def test_count_pairs(self):
        ids = [1, 2, 3, 1, 2]

        result = BPETokenizer.count_pairs(ids)

        self.assertEqual(result[(1, 2)], 2)
        self.assertEqual(result[(2, 3)], 1)
        self.assertEqual(result[(3, 1)], 1)

    def test_merge_pair(self):
        ids = [1, 2, 3, 1, 2]

        result = BPETokenizer.merge_pair(ids, (1, 2), 99)

        self.assertEqual(result, [99, 3, 99])

    
    def test_round_trip(self):
        tokenizer = BPETokenizer()
        tokenizer.train("the cat sat. the cat slept.", vocab_size=270)

        samples = [
            "",
            "Hello, world!",
            "नमस्ते दुनिया",
            "Hello 🌍 नमस्ते",
            "café",
            "line one\nline two",
        ]

        for text in samples:
            with self.subTest(text=text):
                self.assertEqual(tokenizer.decode(tokenizer.encode(text)), text)

    def test_encode_returns_integer_ids(self):
        tokenizer = BPETokenizer()
        tokenizer.train("the cat sat. the cat slept.", vocab_size=270)

        ids = tokenizer.encode("the cat")

        self.assertTrue(all(isinstance(token_id, int) for token_id in ids))
        self.assertTrue(all(token_id in tokenizer.vocab for token_id in ids))

    
    def test_save_load_preserves_encoding(self):
        import os
        import tempfile

        tokenizer = BPETokenizer()
        tokenizer.train("the cat sat. the cat slept.", vocab_size=270)
        sample = "the cat sat 🌍"

        with tempfile.TemporaryDirectory() as temp_dir:
            path = os.path.join(temp_dir, "tokenizer.json")
            tokenizer.save(path)

            loaded = BPETokenizer.load(path)

            self.assertEqual(loaded.encode(sample), tokenizer.encode(sample))
            self.assertEqual(loaded.decode(loaded.encode(sample)), sample)



if __name__ == "__main__":
    unittest.main()
