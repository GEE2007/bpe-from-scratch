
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

    def test_train_min_vocab_size(self):
        tokenizer = BPETokenizer()
        tokenizer.train("hello", vocab_size=256)

        self.assertEqual(len(tokenizer.merges), 0)
        self.assertEqual(len(tokenizer.vocab), 256)
        self.assertEqual(tokenizer.decode(tokenizer.encode("hello")), "hello")

    def test_train_invalid_vocab_size(self):
        tokenizer = BPETokenizer()
        with self.assertRaises(ValueError):
            tokenizer.train("hello", vocab_size=255)

    def test_repeated_characters(self):
        tokenizer = BPETokenizer()
        tokenizer.train("aaaa", vocab_size=257)

        # In "aaaa", ('a', 'a') appears 3 times in count_pairs,
        # but greedy left-to-right merging performs 2 non-overlapping replacements.
        self.assertEqual(len(tokenizer.merges), 1)
        a_id = ord("a")
        self.assertEqual(tokenizer.merges[(a_id, a_id)], 256)
        self.assertEqual(tokenizer.vocab[256], b"aa")

        # "aaaa" encodes to [256, 256]
        self.assertEqual(tokenizer.encode("aaaa"), [256, 256])

        # Verify round-trips for repeated sequences
        for sample in ["a", "aa", "aaa", "aaaa", "aaaaa"]:
            with self.subTest(sample=sample):
                self.assertEqual(tokenizer.decode(tokenizer.encode(sample)), sample)



if __name__ == "__main__":
    unittest.main()
