import random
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

    # ------------------------------------------------------------------
    # Pre-tokenization tests
    # ------------------------------------------------------------------
    def test_pre_tokenize_english_words_and_contractions(self):
        text = "It's simple, don't worry, they'll come."
        chunks = BPETokenizer.pre_tokenize(text)

        self.assertEqual("".join(chunks), text)
        self.assertIn("It", chunks)
        self.assertIn("'s", chunks)
        self.assertIn("don", chunks)
        self.assertIn("'t", chunks)
        self.assertIn("they", chunks)
        self.assertIn("'ll", chunks)

    def test_pre_tokenize_numbers(self):
        text = "Cost is 100 dollars and 50 cents."
        chunks = BPETokenizer.pre_tokenize(text)

        self.assertEqual("".join(chunks), text)
        self.assertIn("100", chunks)
        self.assertIn("50", chunks)

    def test_pre_tokenize_punctuation(self):
        text = "Hello, world! ... (foo : bar)"
        chunks = BPETokenizer.pre_tokenize(text)

        self.assertEqual("".join(chunks), text)
        self.assertIn(",", chunks)
        self.assertIn("!", chunks)
        self.assertIn("...", chunks)
        self.assertIn("(", chunks)
        self.assertIn(")", chunks)

    def test_pre_tokenize_whitespace(self):
        text = "spaces   between\t\nlines  here"
        chunks = BPETokenizer.pre_tokenize(text)

        self.assertEqual("".join(chunks), text)
        self.assertIn("   ", chunks)
        self.assertIn("\t\n", chunks)
        self.assertIn("  ", chunks)

    def test_pre_tokenize_hindi(self):
        text = "नमस्ते दुनिया, नमस्ते दोस्त!"
        chunks = BPETokenizer.pre_tokenize(text)

        self.assertEqual("".join(chunks), text)
        # Hindi words with matras and virama must remain whole words
        self.assertIn("नमस्ते", chunks)
        self.assertIn("दुनिया", chunks)
        self.assertIn("दोस्त", chunks)
        self.assertIn(",", chunks)
        self.assertIn("!", chunks)

    def test_pre_tokenize_emoji(self):
        text = "Hello 😀🎉 world 🌍 !"
        chunks = BPETokenizer.pre_tokenize(text)

        self.assertEqual("".join(chunks), text)
        self.assertIn("Hello", chunks)
        self.assertIn("😀🎉", chunks)
        self.assertIn("🌍", chunks)

    def test_pre_tokenize_empty_string(self):
        self.assertEqual(BPETokenizer.pre_tokenize(""), [])

    def test_pre_tokenize_lossless_reconstruction(self):
        samples = [
            "",
            "hello",
            "123 456",
            "   ",
            "\n\t\r",
            "!@#$%^&*()",
            "Mixed English और हिंदी with 123 numbers!",
            "café ñandú résumé",
            "emoji: 😀 😃 😄 😁",
            "multi   spaces  and\nnewlines\t\twith punctuation!!",
        ]
        for s in samples:
            with self.subTest(sample=s):
                chunks = BPETokenizer.pre_tokenize(s)
                self.assertEqual("".join(chunks), s)

    def test_merges_do_not_cross_pretoken_boundaries(self):
        # Repeated pattern where word and space or word and period are frequent
        corpus = "the cat. the cat. the cat. " * 10
        tokenizer = BPETokenizer()
        tokenizer.train(corpus, vocab_size=280)

        # In pre-tokenized BPE, words and whitespace/punctuation never merge
        vocab_pieces = set(tokenizer.vocab.values())
        self.assertNotIn(b"the ", vocab_pieces)
        self.assertNotIn(b"cat.", vocab_pieces)
        self.assertNotIn(b" .", vocab_pieces)
        self.assertNotIn(b". ", vocab_pieces)

    def test_round_trip_with_pretokenization(self):
        corpus = (
            "the cat sat on the mat. the cat ate the rat. "
            "the rat sat on the cat. नमस्ते दुनिया, नमस्ते दोस्त! "
            "count 123 and 456. It's great, they'll see. "
        ) * 5
        tokenizer = BPETokenizer()
        tokenizer.train(corpus, vocab_size=300)

        test_sentences = [
            "",
            "a",
            "hello world",
            "It's working, don't worry!",
            "Price: 123.45 dollars",
            "नमस्ते दुनिया, नमस्ते दोस्त!",
            "mixed English और हिंदी 123 !?",
            "spaces   and\tnewlines\n",
            "café ñandú",
            "emoji: 😀🎉🚀",
            "hello_world user_name_123 __init__",
        ]
        for sentence in test_sentences:
            with self.subTest(sentence=sentence):
                encoded = tokenizer.encode(sentence)
                decoded = tokenizer.decode(encoded)
                self.assertEqual(decoded, sentence)

    def test_pre_tokenize_underscores(self):
        # Specific regression cases requested
        cases = [
            ("hello_world", ["hello", "_", "world"]),
            ("user_name_123", ["user", "_", "name", "_", "123"]),
            ("__init__", ["__", "init", "__"]),
        ]
        for text, expected_chunks in cases:
            with self.subTest(text=text):
                chunks = BPETokenizer.pre_tokenize(text)
                self.assertEqual(chunks, expected_chunks)
                self.assertEqual("".join(chunks), text)

        # Lossless reconstruction of various underscore strings
        more_samples = [
            "_",
            "___",
            "_private",
            "trailing_",
            "__main__",
            "foo_bar_baz_42",
            "a_b_c_d",
            "func_name(arg_1, arg_2)",
            "mixed_English_और_हिंदी_123",
        ]
        for s in more_samples:
            with self.subTest(sample=s):
                chunks = BPETokenizer.pre_tokenize(s)
                self.assertEqual("".join(chunks), s)

    def test_round_trip_with_underscores(self):
        corpus = (
            "hello_world user_name_123 __init__ "
            "def get_user_id(user_name): return user_id "
        ) * 5
        tokenizer = BPETokenizer()
        tokenizer.train(corpus, vocab_size=280)

        samples = [
            "hello_world",
            "user_name_123",
            "__init__",
            "_private_var",
            "get_user_id(user_name)",
            "a_b_c",
            "___",
        ]
        for s in samples:
            with self.subTest(sample=s):
                encoded = tokenizer.encode(s)
                decoded = tokenizer.decode(encoded)
                self.assertEqual(decoded, s)

    # ------------------------------------------------------------------
    # Incremental pair counting tests
    # ------------------------------------------------------------------
    def test_incremental_matches_naive_reference(self):
        corpora = [
            ("the cat sat on the mat. the cat ate the rat.", 280),
            ("banana bandana", 262),
            ("mississippi mississippi", 265),
            ("hello_world user_name_123 __init__ hello_world", 270),
            ("नमस्ते दुनिया नमस्ते दोस्त", 270),
            ("123 123 123 456 456", 265),
        ]
        for text, v_size in corpora:
            with self.subTest(text=text[:20]):
                tok_inc = BPETokenizer()
                tok_inc.train(text, vocab_size=v_size)

                tok_naive = BPETokenizer()
                tok_naive.train_naive(text, vocab_size=v_size)

                self.assertEqual(tok_inc.merges, tok_naive.merges)
                self.assertEqual(tok_inc.vocab, tok_naive.vocab)
                self.assertEqual(tok_inc.encode(text), tok_naive.encode(text))

    def test_repeated_adjacent_pairs(self):
        tokenizer = BPETokenizer()
        tokenizer.train("aaaaaaaa", vocab_size=260)

        # 'aa' is merged first -> new token id 256
        a_id = ord("a")
        self.assertIn((a_id, a_id), tokenizer.merges)
        self.assertEqual(tokenizer.merges[(a_id, a_id)], 256)
        # 'aaaa' then merges into (256, 256) -> 257
        if (256, 256) in tokenizer.merges:
            self.assertEqual(tokenizer.merges[(256, 256)], 257)

        # Round-trip check
        self.assertEqual(tokenizer.decode(tokenizer.encode("aaaaaaaa")), "aaaaaaaa")

    def test_overlapping_pair_occurrences(self):
        tokenizer = BPETokenizer()
        tokenizer.train("aaa", vocab_size=258)

        # In "aaa", greedy left-to-right merge replaces first pair into 256
        # resulting in [256, ord('a')]; remaining pair has frequency 1 so training stops
        a_id = ord("a")
        self.assertEqual(len(tokenizer.merges), 1)
        self.assertEqual(tokenizer.merges[(a_id, a_id)], 256)
        self.assertEqual(tokenizer.encode("aaa"), [256, a_id])
        self.assertEqual(tokenizer.decode(tokenizer.encode("aaa")), "aaa")

    def test_pairs_in_multiple_pretokenized_segments(self):
        text = "banana bandana"
        tok_inc = BPETokenizer()
        tok_inc.train(text, vocab_size=265)

        tok_naive = BPETokenizer()
        tok_naive.train_naive(text, vocab_size=265)

        self.assertEqual(tok_inc.merges, tok_naive.merges)
        self.assertEqual(tok_inc.encode(text), tok_naive.encode(text))
        self.assertEqual(tok_inc.decode(tok_inc.encode(text)), text)

    def test_first_and_last_positions(self):
        # Pairs located at the boundary of chunks (very first and very last tokens)
        text = "ab xyz ab pq ab"
        tokenizer = BPETokenizer()
        tokenizer.train(text, vocab_size=260)

        a_id, b_id = ord("a"), ord("b")
        self.assertIn((a_id, b_id), tokenizer.merges)
        self.assertEqual(tokenizer.decode(tokenizer.encode(text)), text)

    def test_empty_and_short_inputs(self):
        short_inputs = ["", "a", "aa", "ab"]
        for text in short_inputs:
            with self.subTest(text=text):
                tok_inc = BPETokenizer()
                tok_inc.train(text, vocab_size=260)

                tok_naive = BPETokenizer()
                tok_naive.train_naive(text, vocab_size=260)

                self.assertEqual(tok_inc.merges, tok_naive.merges)
                self.assertEqual(tok_inc.encode(text), tok_naive.encode(text))
                self.assertEqual(tok_inc.decode(tok_inc.encode(text)), text)

    def test_deterministic_randomized_fuzzing(self):
        """Differential fuzz test comparing incremental vs naive across 300+ inputs."""
        rng = random.Random(42)
        alphabet = ["a", "b", "c", "d", " "]

        for trial in range(300):
            # Generate varied patterns: repeated characters, alternating pairs, or mixed words
            pattern_type = trial % 4
            if pattern_type == 0:
                # Repeated characters: e.g. "aaaaa"
                char = rng.choice(["a", "b", "c", "d"])
                text = char * rng.randint(2, 20)
            elif pattern_type == 1:
                # Alternating pairs: e.g. "abababab" or "cdcdcd"
                pair = rng.choice(["ab", "ba", "cd", "dc", "aa", "bb"])
                text = pair * rng.randint(2, 10)
            elif pattern_type == 2:
                # Repeated blocks: e.g. "abc abc abc"
                block = "".join(rng.choices(["a", "b", "c", "d"], k=rng.randint(2, 4)))
                text = (block + " ") * rng.randint(2, 6)
            else:
                # Random mix from small alphabet including whitespace
                length = rng.randint(4, 30)
                text = "".join(rng.choices(alphabet, k=length))

            # Vocabulary sizes >= 256
            vocab_size = rng.randint(256, 268)

            tok_inc = BPETokenizer()
            tok_inc.train(text, vocab_size=vocab_size)

            tok_naive = BPETokenizer()
            tok_naive.train_naive(text, vocab_size=vocab_size)

            # Assert complete equivalence
            self.assertEqual(tok_inc.merges, tok_naive.merges)
            self.assertEqual(tok_inc.vocab, tok_naive.vocab)
            self.assertEqual(tok_inc.encode(text), tok_naive.encode(text))
            self.assertEqual(tok_inc.decode(tok_inc.encode(text)), text)

    # ------------------------------------------------------------------
    # Special token tests
    # ------------------------------------------------------------------
    def test_special_tokens_auto_id_assignment(self):
        tok = BPETokenizer()
        tok.train("the cat sat on the mat. the cat sat.", vocab_size=262)
        next_expected = max(tok.vocab) + 1

        tok.register_special_tokens(["<|endoftext|>", "<|pad|>", "<|unk|>"])

        self.assertEqual(tok.special_tokens["<|endoftext|>"], next_expected)
        self.assertEqual(tok.special_tokens["<|pad|>"], next_expected + 1)
        self.assertEqual(tok.special_tokens["<|unk|>"], next_expected + 2)
        self.assertEqual(
            tok.inverse_special_tokens[next_expected], "<|endoftext|>"
        )
        # Special tokens stay separate from self.vocab
        for tid in tok.special_tokens.values():
            self.assertNotIn(tid, tok.vocab)
            self.assertIn(tid, tok.reserved_special_ids)

    def test_special_tokens_explicit_id_assignment(self):
        tok = BPETokenizer()
        tok.train("the cat sat on the mat. the cat sat.", vocab_size=260)

        tok.register_special_tokens({"<|endoftext|>": 500, "<|pad|>": 501})

        self.assertEqual(tok.special_tokens, {"<|endoftext|>": 500, "<|pad|>": 501})
        self.assertEqual(tok.inverse_special_tokens, {500: "<|endoftext|>", 501: "<|pad|>"})
        self.assertEqual(tok.reserved_special_ids, {500, 501})

    def test_special_tokens_validation_errors(self):
        tok = BPETokenizer()
        tok.train("the cat sat on the mat. the cat sat.", vocab_size=260)

        # Invalid container type
        with self.assertRaises(ValueError):
            tok.register_special_tokens(("<|pad|>",))  # type: ignore[arg-type]

        # Empty or non-string token names
        for bad in ([""], ["" , "<|pad|>"], [123]):
            with self.subTest(bad=bad):
                with self.assertRaises(ValueError):
                    tok.register_special_tokens(bad)  # type: ignore[arg-type]

        # ID below 256, bool ID, colliding with merge ID
        for bad_map in (
            {"<|pad|>": 0},
            {"<|pad|>": 255},
            {"<|pad|>": True},
            {"<|pad|>": 256},
        ):
            with self.subTest(bad_map=bad_map):
                with self.assertRaises(ValueError):
                    tok.register_special_tokens(bad_map)

        # Duplicate IDs within a single call
        with self.assertRaises(ValueError):
            tok.register_special_tokens({"<|a|>": 300, "<|b|>": 300})

        # Ensure failed calls did not mutate state
        self.assertEqual(tok.special_tokens, {})
        self.assertEqual(tok.reserved_special_ids, set())

        # Duplicate ID against an already registered token
        tok.register_special_tokens({"<|a|>": 300})
        with self.assertRaises(ValueError):
            tok.register_special_tokens({"<|b|>": 300})

        # Duplicate token string
        with self.assertRaises(ValueError):
            tok.register_special_tokens(["<|a|>"])

    def test_special_tokens_before_training_skips_reserved_ids(self):
        corpus = (
            "the cat sat on the mat. the cat ate the rat. "
            "the rat sat on the cat. "
        ) * 3

        tok_inc = BPETokenizer()
        tok_inc.register_special_tokens({"<|endoftext|>": 256, "<|pad|>": 258})
        tok_inc.train(corpus, vocab_size=262)

        tok_naive = BPETokenizer()
        tok_naive.register_special_tokens({"<|endoftext|>": 256, "<|pad|>": 258})
        tok_naive.train_naive(corpus, vocab_size=262)

        # Neither trainer may allocate 256 or 258 or any ID >= vocab_size (262)
        for tok in (tok_inc, tok_naive):
            self.assertNotIn(256, tok.vocab)
            self.assertNotIn(258, tok.vocab)
            self.assertEqual(tok.special_tokens["<|endoftext|>"], 256)
            self.assertEqual(tok.special_tokens["<|pad|>"], 258)
            self.assertEqual(len(tok.merges), 4)
            self.assertEqual(list(tok.merges.values()), [257, 259, 260, 261])
            self.assertTrue(all(tid < 262 for tid in tok.vocab))

        self.assertEqual(tok_inc.merges, tok_naive.merges)
        self.assertEqual(tok_inc.vocab, tok_naive.vocab)
        sample = "<|pad|>the cat<|endoftext|>"
        self.assertEqual(tok_inc.encode(sample), tok_naive.encode(sample))
        self.assertEqual(tok_inc.decode(tok_inc.encode(sample)), sample)

    def test_training_stops_when_all_ids_below_vocab_size_are_reserved(self):
        corpus = "the cat sat on the mat. the cat sat on the mat."

        tok_inc = BPETokenizer()
        tok_inc.register_special_tokens({"<|a|>": 256, "<|b|>": 257})
        tok_inc.train(corpus, vocab_size=258)

        tok_naive = BPETokenizer()
        tok_naive.register_special_tokens({"<|a|>": 256, "<|b|>": 257})
        tok_naive.train_naive(corpus, vocab_size=258)

        for tok in (tok_inc, tok_naive):
            self.assertEqual(tok.merges, {})
            self.assertEqual(len(tok.vocab), 256)
            self.assertNotIn(256, tok.vocab)
            self.assertNotIn(257, tok.vocab)

        self.assertEqual(tok_inc.encode("<|a|>the<|b|>"), [256, *b"the", 257])
        self.assertEqual(tok_naive.encode("<|a|>the<|b|>"), [256, *b"the", 257])

    def test_special_tokens_isolated_repeated_and_mixed_round_trip(self):
        tok = BPETokenizer()
        tok.train("the cat sat. नमस्ते दुनिया, नमस्ते दोस्त!", vocab_size=270)
        tok.register_special_tokens(["<|endoftext|>", "<|pad|>", "<|unk|>"])

        eot = tok.special_tokens["<|endoftext|>"]
        pad = tok.special_tokens["<|pad|>"]
        unk = tok.special_tokens["<|unk|>"]

        # Adjacent and repeated special tokens emit dedicated IDs only
        self.assertEqual(tok.encode("<|pad|><|pad|><|unk|>"), [pad, pad, unk])

        # Special tokens attached directly to ordinary text are never split/merged
        mixed = "<|endoftext|>the cat नमस्ते<|pad|><|pad|>दुनिया<|unk|><|endoftext|>"
        ids = tok.encode(mixed)
        self.assertEqual(ids[0], eot)
        self.assertEqual(ids[-1], eot)
        self.assertEqual(ids.count(pad), 2)
        self.assertEqual(ids.count(unk), 1)
        self.assertEqual(tok.decode(ids), mixed)

        # Longest-match priority prevents prefix shadowing
        tok_prefix = BPETokenizer()
        tok_prefix.register_special_tokens(["<|end|>", "<|endoftext|>"])
        self.assertEqual(
            tok_prefix.encode("<|endoftext|>"),
            [tok_prefix.special_tokens["<|endoftext|>"]],
        )
        self.assertEqual(
            tok_prefix.encode("<|end|>"),
            [tok_prefix.special_tokens["<|end|>"]],
        )

    def test_unregistered_special_like_string_is_ordinary_text(self):
        tok = BPETokenizer()
        tok.train("hello world hello world", vocab_size=260)
        tok.register_special_tokens(["<|endoftext|>"])

        fake = "<|not_registered|>"
        ids = tok.encode(fake)
        self.assertNotIn(tok.special_tokens["<|endoftext|>"], ids)
        self.assertTrue(len(ids) > 1)
        self.assertEqual(tok.decode(ids), fake)

    def test_special_tokens_save_load_and_backward_compatibility(self):
        import json
        import os
        import tempfile

        sample = "<|endoftext|>the cat नमस्ते<|pad|>"
        with tempfile.TemporaryDirectory() as temp_dir:
            # With special tokens
            tok = BPETokenizer()
            tok.train("the cat sat. नमस्ते दुनिया", vocab_size=268)
            tok.register_special_tokens({"<|endoftext|>": 400, "<|pad|>": 401})

            with_special_path = os.path.join(temp_dir, "with_special.json")
            tok.save(with_special_path)
            with open(with_special_path, "r", encoding="utf-8") as f:
                data = json.load(f)
            self.assertIn("merges", data)
            self.assertIn("special_tokens", data)

            loaded = BPETokenizer.load(with_special_path)
            self.assertEqual(loaded.special_tokens, tok.special_tokens)
            self.assertEqual(loaded.encode(sample), tok.encode(sample))
            self.assertEqual(loaded.decode(loaded.encode(sample)), sample)

            # Without special tokens: legacy JSON shape preserved exactly
            plain = BPETokenizer()
            plain.train("the cat sat. the cat slept.", vocab_size=262)
            plain_path = os.path.join(temp_dir, "plain.json")
            plain.save(plain_path)
            with open(plain_path, "r", encoding="utf-8") as f:
                plain_data = json.load(f)
            self.assertEqual(list(plain_data.keys()), ["merges"])

            loaded_plain = BPETokenizer.load(plain_path)
            self.assertEqual(loaded_plain.special_tokens, {})
            self.assertEqual(loaded_plain.encode("the cat"), plain.encode("the cat"))

        # Existing tracked merges.json loads cleanly with no special tokens
        if os.path.exists("merges.json"):
            repo_tok = BPETokenizer.load("merges.json")
            self.assertEqual(repo_tok.special_tokens, {})
            self.assertEqual(repo_tok.reserved_special_ids, set())
            self.assertEqual(repo_tok.decode(repo_tok.encode("नमस्ते दुनिया")), "नमस्ते दुनिया")

    def test_decode_unknown_token_id_raises_key_error(self):
        tok = BPETokenizer()
        tok.register_special_tokens(["<|endoftext|>"])
        with self.assertRaises(KeyError):
            tok.decode([999999])


if __name__ == "__main__":
    unittest.main()
