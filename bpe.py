"""Byte-level BPE tokenizer with regex pre-tokenization.

How BPE works, in plain words
-----------------------------
1. Pre-tokenize text into chunks using regex to enforce word, number,
   punctuation, and whitespace boundaries (merges never cross chunks).
2. Turn chunks into bytes (UTF-8). Every byte is a number 0-255, so we start
   with 256 basic tokens and can represent ANY text, in any language or emoji.
3. Count which pair of neighbouring tokens appears most often within chunks.
4. Give that pair a brand-new token id (256, then 257, ...) and replace every
   occurrence of the pair with it. Remember this "merge".
5. Repeat until we have the vocabulary size we want.

Encoding new text = pre-tokenize into chunks, apply the remembered merges in the
same order they were learned within each chunk. Decoding = turn ids back into bytes, then text.

Usage:
    python bpe.py            # runs a small demo and self-checks
"""
import json
import re
from collections import Counter


class _Node:
    """Doubly-linked list node representing a token in a pre-tokenized chunk."""
    __slots__ = ("val", "prev", "next", "deleted", "pos")

    def __init__(self, val: int, pos: int):
        self.val = val
        self.pos = pos
        self.prev: _Node | None = None
        self.next: _Node | None = None
        self.deleted = False


class BPETokenizer:
    # Pre-tokenization regex pattern tailored for English and Devanagari.
    # Splits text into words (including English contractions and Devanagari matras/viramas),
    # numbers, punctuation/symbols/emoji, and whitespace.
    SPLIT_PATTERN = re.compile(
        r"""'(?:[sStT]|re|ve|m|ll|d)"""
        r"""|(?:[^\W\d_]|[\u0300-\u036f\u0900-\u0963\u0971-\u097f])+"""
        r"""|\d+"""
        r"""|(?:[^\w\s\u0900-\u0963\u0971-\u097f]|_)+"""
        r"""|\s+"""
    )

    def __init__(self):
        # merges: (id_a, id_b) -> new_id, in the order they were learned
        self.merges: dict[tuple[int, int], int] = {}
        # vocab: token id -> the bytes that token stands for (base bytes + merges only)
        self.vocab: dict[int, bytes] = {i: bytes([i]) for i in range(256)}
        # Special tokens are kept separate from self.vocab so merge/byte mappings stay clean.
        self.special_tokens: dict[str, int] = {}
        self.inverse_special_tokens: dict[int, str] = {}
        self.reserved_special_ids: set[int] = set()

    # ------------------------------------------------------------------
    # Special tokens
    # ------------------------------------------------------------------
    def register_special_tokens(
        self, special_tokens: list[str] | dict[str, int]
    ) -> None:
        """Register special tokens with either auto-assigned or explicit IDs.

        Accepts:
            - list[str]: automatically assigns unused IDs starting after the
              highest existing vocab/reserved ID (always >= 256).
            - dict[str, int]: uses explicitly provided IDs after validating
              that they do not collide with base bytes (0-255), existing merge
              IDs, or other special-token IDs.
        """
        pending: dict[str, int] = {}
        used_ids: set[int] = set(self.reserved_special_ids)

        if isinstance(special_tokens, list):
            next_id = max(
                max(self.vocab, default=255),
                max(used_ids, default=255),
            ) + 1
            for tok in special_tokens:
                if not isinstance(tok, str) or not tok:
                    raise ValueError("Special token strings must be non-empty strings")
                if tok in pending or tok in self.special_tokens:
                    raise ValueError(f"Duplicate special token: {tok!r}")
                while next_id in self.vocab or next_id in used_ids:
                    next_id += 1
                pending[tok] = next_id
                used_ids.add(next_id)
                next_id += 1
        elif isinstance(special_tokens, dict):
            for tok, token_id in special_tokens.items():
                if not isinstance(tok, str) or not tok:
                    raise ValueError("Special token strings must be non-empty strings")
                if not isinstance(token_id, int) or isinstance(token_id, bool):
                    raise ValueError(
                        f"Special token ID for {tok!r} must be an int, got {type(token_id).__name__}"
                    )
                if token_id < 256:
                    raise ValueError(
                        f"Special token ID {token_id} for {tok!r} must be >= 256 (reserved for raw bytes)"
                    )
                if token_id in self.vocab:
                    raise ValueError(
                        f"Special token ID {token_id} for {tok!r} collides with an existing merge ID"
                    )
                if tok in self.special_tokens:
                    raise ValueError(f"Duplicate special token: {tok!r}")
                if token_id in used_ids:
                    raise ValueError(
                        f"Duplicate special token ID {token_id} for {tok!r}"
                    )
                pending[tok] = token_id
                used_ids.add(token_id)
        else:
            raise ValueError("special_tokens must be a list[str] or dict[str, int]")

        for tok, token_id in pending.items():
            self.special_tokens[tok] = token_id
            self.inverse_special_tokens[token_id] = tok
            self.reserved_special_ids.add(token_id)

    # ------------------------------------------------------------------
    # Pre-tokenization
    # ------------------------------------------------------------------
    @classmethod
    def pre_tokenize(cls, text: str) -> list[str]:
        """Split text into chunks using regex before byte encoding.

        Preserves all whitespace and original characters so that
        "".join(chunks) == text. Focuses on English and Devanagari.
        """
        if not text:
            return []
        return cls.SPLIT_PATTERN.findall(text)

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
        """Learn (vocab_size - 256) merges from `text` using incremental pair updates.

        Maintains pair frequencies and occurrences using doubly-linked list nodes
        for each chunk. After selecting the most frequent pair, only the adjacent
        neighboring pairs affected by each merge occurrence are updated, avoiding
        full corpus recounting.
        """
        if vocab_size < 256:
            raise ValueError("vocab_size must be at least 256 (the raw bytes)")

        chunks = self.pre_tokenize(text)
        self.merges = {}
        self.vocab = {i: bytes([i]) for i in range(256)}

        pair_counts: dict[tuple[int, int], int] = {}
        pair_locs: dict[tuple[int, int], list[_Node]] = {}

        global_pos = 0
        for chunk in chunks:
            raw_bytes = list(chunk.encode("utf-8"))
            if len(raw_bytes) < 2:
                global_pos += len(raw_bytes)
                continue
            nodes = [_Node(b, global_pos + i) for i, b in enumerate(raw_bytes)]
            global_pos += len(raw_bytes)

            for i in range(len(nodes) - 1):
                nodes[i].next = nodes[i + 1]
                nodes[i + 1].prev = nodes[i]
                p = (nodes[i].val, nodes[i + 1].val)
                pair_counts[p] = pair_counts.get(p, 0) + 1
                if p not in pair_locs:
                    pair_locs[p] = []
                pair_locs[p].append(nodes[i])

        def get_first_pos(p: tuple[int, int]) -> int | float:
            locs = pair_locs.get(p, [])
            i = 0
            while i < len(locs):
                node = locs[i]
                if not node.deleted and node.next is not None and not node.next.deleted:
                    if node.val == p[0] and node.next.val == p[1]:
                        return node.pos
                i += 1
            return float("inf")

        available_ids = [
            i for i in range(256, vocab_size) if i not in self.reserved_special_ids
        ]
        num_merges = len(available_ids)
        for step, new_id in enumerate(available_ids):
            if not pair_counts:
                break

            # Select pair with highest frequency; break ties by earliest corpus appearance
            best = None
            max_count = 0
            min_pos = float("inf")
            for p, count in pair_counts.items():
                if count > max_count:
                    max_count = count
                    best = p
                    min_pos = get_first_pos(p)
                elif count == max_count:
                    p_pos = get_first_pos(p)
                    if p_pos < min_pos:
                        best = p
                        min_pos = p_pos

            if best is None or max_count < 2:
                break

            locs = pair_locs.get(best, [])
            del pair_counts[best]
            del pair_locs[best]

            for node in locs:
                if node.deleted:
                    continue
                next_node = node.next
                if next_node is None or next_node.deleted:
                    continue
                if node.val != best[0] or next_node.val != best[1]:
                    continue

                # 1. Decrement left neighbor pair: (node.prev.val, node.val)
                if node.prev is not None:
                    prev_p = (node.prev.val, node.val)
                    if prev_p != best:
                        pair_counts[prev_p] -= 1
                        if pair_counts[prev_p] == 0:
                            del pair_counts[prev_p]

                # 2. Decrement right neighbor pair: (next_node.val, next_node.next.val)
                if next_node.next is not None:
                    next_p = (next_node.val, next_node.next.val)
                    if next_p != best:
                        pair_counts[next_p] -= 1
                        if pair_counts[next_p] == 0:
                            del pair_counts[next_p]

                # 3. Merge: node takes new_id, next_node is deleted and unlinked
                node.val = new_id
                next_node.deleted = True
                node.next = next_node.next
                if next_node.next is not None:
                    next_node.next.prev = node

                # 4. Increment new left neighbor pair: (node.prev.val, new_id)
                if node.prev is not None:
                    new_prev_p = (node.prev.val, new_id)
                    pair_counts[new_prev_p] = pair_counts.get(new_prev_p, 0) + 1
                    if new_prev_p not in pair_locs:
                        pair_locs[new_prev_p] = []
                    pair_locs[new_prev_p].append(node.prev)

                # 5. Increment new right neighbor pair: (new_id, node.next.val)
                if node.next is not None:
                    new_next_p = (new_id, node.next.val)
                    pair_counts[new_next_p] = pair_counts.get(new_next_p, 0) + 1
                    if new_next_p not in pair_locs:
                        pair_locs[new_next_p] = []
                    pair_locs[new_next_p].append(node)

            self.merges[best] = new_id
            self.vocab[new_id] = self.vocab[best[0]] + self.vocab[best[1]]
            if verbose:
                print(f"merge {step + 1}/{num_merges}: {best} -> {new_id} "
                      f"({self.vocab[new_id]!r}), seen {max_count}x")

    def train_naive(self, text: str, vocab_size: int, verbose: bool = False) -> None:
        """Learn (vocab_size - 256) merges from `text` using naive pair recounting.

        Recounts every pair across the entire corpus after each merge.
        Kept as a baseline reference for correctness and benchmarking.
        """
        if vocab_size < 256:
            raise ValueError("vocab_size must be at least 256 (the raw bytes)")

        chunks = self.pre_tokenize(text)
        chunks_ids = [list(chunk.encode("utf-8")) for chunk in chunks]
        self.merges = {}
        self.vocab = {i: bytes([i]) for i in range(256)}

        available_ids = [
            i for i in range(256, vocab_size) if i not in self.reserved_special_ids
        ]
        num_merges = len(available_ids)
        for step, new_id in enumerate(available_ids):
            pairs = Counter()
            for c_ids in chunks_ids:
                pairs.update(self.count_pairs(c_ids))
            if not pairs:
                break  # nothing left to merge (text too short)
            best = max(pairs, key=pairs.get)
            if pairs[best] < 2:
                break  # a pair seen only once is not worth a token
            chunks_ids = [self.merge_pair(c_ids, best, new_id) for c_ids in chunks_ids]
            self.merges[best] = new_id
            self.vocab[new_id] = self.vocab[best[0]] + self.vocab[best[1]]
            if verbose:
                print(f"merge {step + 1}/{num_merges}: {best} -> {new_id} "
                      f"({self.vocab[new_id]!r}), seen {pairs[best]}x")

    # ------------------------------------------------------------------
    # Encode / decode
    # ------------------------------------------------------------------
    def _encode_ordinary(self, text: str) -> list[int]:
        """Encode ordinary text (no special-token splitting) -> token ids."""
        chunks = self.pre_tokenize(text)
        all_ids = []
        for chunk in chunks:
            ids = list(chunk.encode("utf-8"))
            while len(ids) >= 2:
                pairs = self.count_pairs(ids)
                # Pick the pair that was learned EARLIEST (lowest new id).
                # Pairs we never learned get infinity, so they lose.
                best = min(pairs, key=lambda p: self.merges.get(p, float("inf")))
                if best not in self.merges:
                    break  # no more learned merges apply
                ids = self.merge_pair(ids, best, self.merges[best])
            all_ids.extend(ids)
        return all_ids

    def encode(self, text: str) -> list[int]:
        """Text -> token ids, recognizing registered special tokens verbatim."""
        if not self.special_tokens:
            return self._encode_ordinary(text)

        pattern = (
            "("
            + "|".join(
                re.escape(tok)
                for tok in sorted(self.special_tokens, key=len, reverse=True)
            )
            + ")"
        )
        all_ids: list[int] = []
        for part in re.split(pattern, text):
            if not part:
                continue
            if part in self.special_tokens:
                all_ids.append(self.special_tokens[part])
            else:
                all_ids.extend(self._encode_ordinary(part))
        return all_ids

    def decode(self, ids: list[int]) -> str:
        """Token ids -> text, restoring registered special tokens directly."""
        out: list[str] = []
        byte_buf: list[bytes] = []
        for i in ids:
            if i in self.inverse_special_tokens:
                if byte_buf:
                    out.append(b"".join(byte_buf).decode("utf-8", errors="replace"))
                    byte_buf.clear()
                out.append(self.inverse_special_tokens[i])
            elif i in self.vocab:
                byte_buf.append(self.vocab[i])
            else:
                raise KeyError(i)
        if byte_buf:
            # errors="replace": if the ids were cut in the middle of a character,
            # show a replacement mark instead of crashing.
            out.append(b"".join(byte_buf).decode("utf-8", errors="replace"))
        return "".join(out)

    # ------------------------------------------------------------------
    # Save / load
    # ------------------------------------------------------------------
    def save(self, path: str) -> None:
        """Save merges (and special tokens, if any) to JSON."""
        data: dict[str, object] = {
            "merges": [[a, b, new] for (a, b), new in self.merges.items()]
        }
        if self.special_tokens:
            data["special_tokens"] = dict(self.special_tokens)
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
        special_tokens = data.get("special_tokens", {})
        if special_tokens:
            tok.register_special_tokens(special_tokens)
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
