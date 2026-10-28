"""Byte-level BPE tokenizer, first version (deliberately simple).

How BPE works, in plain words
-----------------------------
1. Turn text into bytes (UTF-8). Every byte is a number 0-255, so we start
   with 256 basic tokens and can represent ANY text, in any language or emoji.
2. Count which pair of neighbouring tokens appears most often.
3. Give that pair a brand-new token id (256, then 257, ...) and replace every
   occurrence of the pair with it. Remember this "merge".
4. Repeat until we have the vocabulary size we want.

Encoding new text = start from bytes, apply the remembered merges in the
same order they were learned. Decoding = turn ids back into bytes, then text.

This version is naive on purpose (it recounts every pair after every merge).
Later you will make training faster and add regex pre-splitting.

Usage:
    python bpe.py            # runs a small demo and self-checks
"""
import json
from collections import Counter


class BPETokenizer:
    def __init__(self):
        # merges: (id_a, id_b) -> new_id, in the order they were learned
        self.merges: dict[tuple[int, int], int] = {}
        # vocab: token id -> the bytes that token stands for
        self.vocab: dict[int, bytes] = {i: bytes([i]) for i in range(256)}

    # ------------------------------------------------------------------
    # Helpers
    # ------------------------------------------------------------------
    @staticmethod
    def count_pairs(ids: list[int]) -> Counter:
        """Count how often each neighbouring pair appears.

        [1, 2, 3, 1, 2] -> {(1, 2): 2, (2, 3): 1, (3, 1): 1}
        """
        return Counter(zip(ids, ids[1:]))

    @staticmethod
    def merge_pair(ids: list[int], pair: tuple[int, int], new_id: int) -> list[int]:
        """Replace every occurrence of `pair` in `ids` with `new_id`.

        merge_pair([1, 2, 3, 1, 2], (1, 2), 99) -> [99, 3, 99]
        """
        out = []
        i = 0
        while i < len(ids):
            if i < len(ids) - 1 and ids[i] == pair[0] and ids[i + 1] == pair[1]:
                out.append(new_id)
                i += 2  # skip both tokens we just merged
            else:
                out.append(ids[i])
                i += 1
        return out

    # ------------------------------------------------------------------
    # Training
    # ------------------------------------------------------------------
    def train(self, text: str, vocab_size: int, verbose: bool = False) -> None:
        """Learn (vocab_size - 256) merges from `text`."""
        if vocab_size < 256:
            raise ValueError("vocab_size must be at least 256 (the raw bytes)")

        ids = list(text.encode("utf-8"))
        self.merges = {}
        self.vocab = {i: bytes([i]) for i in range(256)}

        for new_id in range(256, vocab_size):
            pairs = self.count_pairs(ids)
            if not pairs:
                break  # nothing left to merge (text too short)
            best = max(pairs, key=pairs.get)
            if pairs[best] < 2:
                break  # a pair seen only once is not worth a token
            ids = self.merge_pair(ids, best, new_id)
            self.merges[best] = new_id
            self.vocab[new_id] = self.vocab[best[0]] + self.vocab[best[1]]
            if verbose:
                print(f"merge {new_id - 255}/{vocab_size - 256}: {best} -> {new_id} "
                      f"({self.vocab[new_id]!r}), seen {pairs[best]}x")

    # ------------------------------------------------------------------
    # Encode / decode
    # ------------------------------------------------------------------
    def encode(self, text: str) -> list[int]:
        """Text -> token ids."""
        ids = list(text.encode("utf-8"))
        while len(ids) >= 2:
            pairs = self.count_pairs(ids)
            # Pick the pair that was learned EARLIEST (lowest new id).
            # Pairs we never learned get infinity, so they lose.
            best = min(pairs, key=lambda p: self.merges.get(p, float("inf")))
            if best not in self.merges:
                break  # no more learned merges apply
            ids = self.merge_pair(ids, best, self.merges[best])
        return ids

    def decode(self, ids: list[int]) -> str:
        """Token ids -> text."""
        data = b"".join(self.vocab[i] for i in ids)
        # errors="replace": if the ids were cut in the middle of a character,
        # show a replacement mark instead of crashing.
        return data.decode("utf-8", errors="replace")

    # ------------------------------------------------------------------
    # Save / load
    # ------------------------------------------------------------------
    def save(self, path: str) -> None:
        """Only the merges are needed: the vocab can be rebuilt from them."""
        data = {"merges": [[a, b, new] for (a, b), new in self.merges.items()]}
        with open(path, "w", encoding="utf-8") as f:
            json.dump(data, f)

    @classmethod
    def load(cls, path: str) -> "BPETokenizer":
        tok = cls()
        with open(path, encoding="utf-8") as f:
            data = json.load(f)
        for a, b, new in data["merges"]:  # saved in learning order
            tok.merges[(a, b)] = new
            tok.vocab[new] = tok.vocab[a] + tok.vocab[b]
        return tok


# ----------------------------------------------------------------------
# Demo and self-checks
# ----------------------------------------------------------------------
if __name__ == "__main__":
    corpus = (
        "the cat sat on the mat. the cat ate the rat. "
        "the rat sat on the cat. नमस्ते दुनिया, नमस्ते दोस्त! "
    ) * 20

    tok = BPETokenizer()
    tok.train(corpus, vocab_size=300, verbose=False)
    print(f"learned {len(tok.merges)} merges, vocab size {len(tok.vocab)}")

    sample = "the cat sat on the mat"
    ids = tok.encode(sample)
    print(f"\ntext   : {sample!r}")
    print(f"bytes  : {len(sample.encode('utf-8'))}")
    print(f"tokens : {len(ids)}  {ids}")
    print(f"pieces : {[tok.vocab[i].decode('utf-8', 'replace') for i in ids]}")

    # Self-checks: decode(encode(x)) must give x back, for anything.
    tests = [
        "", "a", "hello world", sample, "नमस्ते दुनिया", "emoji 😀🎉 ok",
        "mixed English और हिंदी 123 !?", "\n\t  spaces  \n", "ñandú café",
    ]
    for t in tests:
        assert tok.decode(tok.encode(t)) == t, f"round-trip failed for {t!r}"
    print(f"\nround-trip OK on {len(tests)} strings")

    # Merges are applied in learned order, so encoding is repeatable.
    assert tok.encode(sample) == tok.encode(sample)

    # Save and load must give identical behaviour.
    tok.save("merges.json")
    tok2 = BPETokenizer.load("merges.json")
    for t in tests:
        assert tok2.encode(t) == tok.encode(t)
    print("save/load OK")

    # Compression: the corpus should shrink into fewer tokens than bytes.
    n_bytes = len(corpus.encode("utf-8"))
    n_tokens = len(tok.encode(corpus))
    print(f"\ncorpus: {n_bytes} bytes -> {n_tokens} tokens "
          f"({n_bytes / n_tokens:.2f} bytes per token)")