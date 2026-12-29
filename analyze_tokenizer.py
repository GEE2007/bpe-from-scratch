"""Tokenizer efficiency analysis and comparison against tiktoken (cl100k_base).

Notes on the current demo artifact (merges.json):
- Training in bpe.py requests vocab_size=300 (up to 44 merges), but stops early
  at 33 merges (vocab size 289) via `if not pair_counts: break`. Because regex
  pre-tokenization forbids merges across chunk boundaries, every unique chunk
  in the small repeated demo corpus collapses into a single token after 33 merges,
  leaving zero adjacent within-chunk pairs to merge.
- Evaluation samples `hi_1` and `mix_1` contain words that also appear verbatim
  in the demo training corpus (`DEMO_CORPUS_OVERLAP`). They are kept unchanged
  for baseline continuity and flagged here so results are interpreted accurately.
"""

import csv
import os
from typing import Any
import tiktoken
from bpe import BPETokenizer

TIKTOKEN_ENCODING = "cl100k_base"

# Samples in EVAL_DATASET that share exact words with the demo training corpus in bpe.py.
# Kept separate from CSV columns to preserve existing CSV schema and compatibility.
DEMO_CORPUS_OVERLAP: dict[str, tuple[str, ...]] = {
    "hi_1": ("नमस्ते", "दुनिया"),
    "mix_1": ("दोस्त",),
}

# ----------------------------------------------------------------------
# 1. Representative Evaluation Dataset
# ----------------------------------------------------------------------
EVAL_DATASET: dict[str, list[dict[str, str]]] = {
    "English Prose": [
        {
            "id": "en_1",
            "desc": "Short narrative",
            "text": "The quick brown fox jumps over the lazy dog. A gentle breeze stirred the autumn leaves on the quiet forest path.",
        },
        {
            "id": "en_2",
            "desc": "Technical explanation",
            "text": "Byte-level tokenization provides universal character coverage while subword merges compress frequent byte sequences into single tokens.",
        },
        {
            "id": "en_3",
            "desc": "Conversational dialogue",
            "text": "Good morning! Could you please let me know if the team meeting is still scheduled for tomorrow afternoon?",
        },
    ],
    "Hindi Text (Devanagari)": [
        {
            "id": "hi_1",
            "desc": "Common greeting & phrase",
            "text": "नमस्ते दुनिया, आप कैसे हैं? आज का दिन बहुत सुंदर और सुहावना है।",
        },
        {
            "id": "hi_2",
            "desc": "Informative prose",
            "text": "भारत एक विशाल और विविधतापूर्ण देश है जहाँ अनेक भाषाएँ और संस्कृतियाँ एक साथ फलती-फूलती हैं।",
        },
        {
            "id": "hi_3",
            "desc": "Nuktas & conjuncts",
            "text": "ज़िंदगी की इस यात्रा में कठिन परिश्रम और सच्ची निष्ठा ही सफलता की कुंजी है।",
        },
    ],
    "Python / Code": [
        {
            "id": "code_1",
            "desc": "Recursive function",
            "text": "def fibonacci(n: int) -> int:\n    if n <= 1:\n        return n\n    return fibonacci(n - 1) + fibonacci(n - 2)\n",
        },
        {
            "id": "code_2",
            "desc": "Class with list comprehension",
            "text": "class DataProcessor:\n    def clean(self, items: list[str]) -> list[str]:\n        return [x.strip().lower() for x in items if x]\n",
        },
        {
            "id": "code_3",
            "desc": "Dictionary iteration & formatted print",
            "text": "config = {'host': 'localhost', 'port': 8080, 'debug': True}\nfor k, v in config.items():\n    print(f'{k}: {v}')\n",
        },
    ],
    "Numbers and Punctuation": [
        {
            "id": "num_1",
            "desc": "Math equations & stats",
            "text": "Equation: y = 2.5 * x + 10.75; Confidence Interval: [95.0%, 99.9%], p-value < 0.001.",
        },
        {
            "id": "num_2",
            "desc": "Transaction & currency",
            "text": "Transaction ID #98765-ABC processed on 2026-11-15 at 14:30:45 UTC for $1,249.99 (fee: $3.50).",
        },
        {
            "id": "num_3",
            "desc": "Punctuation clusters & symbols",
            "text": "---> Ready? [Yes / No] ... Status: (OK/FAIL) {Code: #404} :: @user!?",
        },
    ],
    "Mixed English-Hindi": [
        {
            "id": "mix_1",
            "desc": "Bilingual dialogue / Hinglish",
            "text": "Hello दोस्त, please check this document and मुझे feedback भेज देना।",
        },
        {
            "id": "mix_2",
            "desc": "Technical bilingual",
            "text": "Python programming में functions और classes का उपयोग code को modular बनाता है।",
        },
        {
            "id": "mix_3",
            "desc": "Scheduling / workplace mixture",
            "text": "The meeting is at 5 PM. कृपया समय पर आना, we will discuss the project roadmap.",
        },
    ],
    "Whitespace-heavy Text": [
        {
            "id": "ws_1",
            "desc": "Deeply indented code blocks",
            "text": "def outer():\n        for i in range(10):\n            if i % 2 == 0:\n                print(i)\n",
        },
        {
            "id": "ws_2",
            "desc": "Table with repeated spaces",
            "text": "Name        Age    City\n-------------------------\nAlice       30     New York\nBob         25     London\nCharlie     35     Tokyo\n",
        },
        {
            "id": "ws_3",
            "desc": "Consecutive tabs & newlines",
            "text": "\t\tSection 1\n\n\n\t\t\tSubsection A\n\n\t\t\t\tDetails here...\n",
        },
    ],
}


# ----------------------------------------------------------------------
# 2. Metric Calculations
# ----------------------------------------------------------------------
def calculate_metrics(text: str, token_ids: list[int]) -> dict[str, Any]:
    """Calculate tokenization efficiency metrics for a given text and token sequence.

    Formulas:
    - bytes: Total UTF-8 encoded byte count of the text.
    - characters: Length of unicode character string.
    - tokens: Count of token IDs produced.
    - bytes_per_token: bytes / tokens (compression density; higher is denser).
    - chars_per_token: characters / tokens (characters per token).

    Safely returns 0.0 for empty text.
    """
    n_bytes = len(text.encode("utf-8"))
    n_chars = len(text)
    n_tokens = len(token_ids)

    bpt = (n_bytes / n_tokens) if n_tokens > 0 else 0.0
    cpt = (n_chars / n_tokens) if n_tokens > 0 else 0.0

    return {
        "bytes": n_bytes,
        "characters": n_chars,
        "tokens": n_tokens,
        "bytes_per_token": bpt,
        "chars_per_token": cpt,
    }


def evaluate_sample(
    category: str,
    sample: dict[str, str],
    our_tok: BPETokenizer,
    tik_enc: Any,
) -> dict[str, Any]:
    """Evaluate a single text sample with both tokenizers."""
    text = sample["text"]

    our_ids = our_tok.encode(text)
    tik_ids = tik_enc.encode(text)

    our_metrics = calculate_metrics(text, our_ids)
    tik_metrics = calculate_metrics(text, tik_ids)

    token_ratio = (
        (our_metrics["tokens"] / tik_metrics["tokens"])
        if tik_metrics["tokens"] > 0
        else 0.0
    )

    preview = text.replace("\n", "\\n").replace("\t", "\\t")
    if len(preview) > 40:
        preview = preview[:37] + "..."

    return {
        "category": category,
        "sample_id": sample["id"],
        "description": sample["desc"],
        "preview": preview,
        "bytes": our_metrics["bytes"],
        "characters": our_metrics["characters"],
        "our_tokens": our_metrics["tokens"],
        "our_bytes_per_tok": round(our_metrics["bytes_per_token"], 2),
        "our_chars_per_tok": round(our_metrics["chars_per_token"], 2),
        "tik_tokens": tik_metrics["tokens"],
        "tik_bytes_per_tok": round(tik_metrics["bytes_per_token"], 2),
        "tik_chars_per_tok": round(tik_metrics["chars_per_token"], 2),
        "token_ratio": round(token_ratio, 2),
    }


# ----------------------------------------------------------------------
# 3. Aggregation & Reporting
# ----------------------------------------------------------------------
def load_tokenizer(tokenizer_path: str) -> BPETokenizer:
    """Load a trained BPETokenizer from disk, raising clearly if missing."""
    if not os.path.exists(tokenizer_path):
        raise FileNotFoundError(
            f"Tokenizer artifact not found: {tokenizer_path!r}. "
            "Run `py bpe.py` first to generate merges.json, or pass a valid path."
        )
    return BPETokenizer.load(tokenizer_path)


def run_analysis(
    dataset: dict[str, list[dict[str, str]]] = EVAL_DATASET,
    tokenizer_path: str = "merges.json",
    csv_path: str = "analysis_results.csv",
) -> tuple[list[dict[str, Any]], dict[str, dict[str, Any]]]:
    """Execute analysis across all dataset categories and write CSV output."""
    our_tok = load_tokenizer(tokenizer_path)
    tik_enc = tiktoken.get_encoding(TIKTOKEN_ENCODING)

    rows: list[dict[str, Any]] = []
    category_summaries: dict[str, dict[str, Any]] = {}

    for cat_name, samples in dataset.items():
        cat_bytes = 0
        cat_chars = 0
        cat_our_tokens = 0
        cat_tik_tokens = 0

        for sample in samples:
            row = evaluate_sample(cat_name, sample, our_tok, tik_enc)
            rows.append(row)
            cat_bytes += row["bytes"]
            cat_chars += row["characters"]
            cat_our_tokens += row["our_tokens"]
            cat_tik_tokens += row["tik_tokens"]

        our_bpt = (cat_bytes / cat_our_tokens) if cat_our_tokens > 0 else 0.0
        our_cpt = (cat_chars / cat_our_tokens) if cat_our_tokens > 0 else 0.0
        tik_bpt = (cat_bytes / cat_tik_tokens) if cat_tik_tokens > 0 else 0.0
        tik_cpt = (cat_chars / cat_tik_tokens) if cat_tik_tokens > 0 else 0.0
        ratio = (cat_our_tokens / cat_tik_tokens) if cat_tik_tokens > 0 else 0.0

        category_summaries[cat_name] = {
            "bytes": cat_bytes,
            "characters": cat_chars,
            "our_tokens": cat_our_tokens,
            "our_bytes_per_tok": round(our_bpt, 2),
            "our_chars_per_tok": round(our_cpt, 2),
            "tik_tokens": cat_tik_tokens,
            "tik_bytes_per_tok": round(tik_bpt, 2),
            "tik_chars_per_tok": round(tik_cpt, 2),
            "token_ratio": round(ratio, 2),
        }

    # Write CSV
    if csv_path:
        fieldnames = [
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
        with open(csv_path, "w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=fieldnames)
            writer.writeheader()
            writer.writerows(rows)

    return rows, category_summaries


def print_terminal_summary(
    category_summaries: dict[str, dict[str, Any]],
    our_vocab_size: int | None = None,
    our_merges: int | None = None,
    tik_encoding: str = TIKTOKEN_ENCODING,
    tik_vocab_size: int | None = None,
    overlap_notes: dict[str, tuple[str, ...]] | None = None,
) -> None:
    """Print readable category-level summary to terminal."""
    our_label = (
        f"vocab={our_vocab_size:,}, merges={our_merges:,}"
        if our_vocab_size is not None and our_merges is not None
        else "vocab=unknown"
    )
    tik_label = (
        f"{tik_encoding}, vocab={tik_vocab_size:,}"
        if tik_vocab_size is not None
        else tik_encoding
    )

    width = 114
    print("=" * width)
    print(f" TOKENIZER EFFICIENCY ANALYSIS: OUR BPE ({our_label}) vs. TIKTOKEN ({tik_label})")
    print("=" * width)
    print(
        f"{'Category':<26} {'Bytes':<7} {'Chars':<7} "
        f"{'Our Tok':<8} {'Our B/T':<8} {'Our C/T':<8} "
        f"{'Tik Tok':<8} {'Tik B/T':<8} {'Tik C/T':<8} {'Our/Tik':<9}"
    )
    print("-" * width)

    total_bytes = 0
    total_chars = 0
    total_our = 0
    total_tik = 0

    for cat, s in category_summaries.items():
        total_bytes += s["bytes"]
        total_chars += s["characters"]
        total_our += s["our_tokens"]
        total_tik += s["tik_tokens"]
        ratio_str = f"{s['token_ratio']:.2f}x"
        print(
            f"{cat:<26} {s['bytes']:<7} {s['characters']:<7} "
            f"{s['our_tokens']:<8} {s['our_bytes_per_tok']:<8.2f} {s['our_chars_per_tok']:<8.2f} "
            f"{s['tik_tokens']:<8} {s['tik_bytes_per_tok']:<8.2f} {s['tik_chars_per_tok']:<8.2f} "
            f"{ratio_str:<9}"
        )

    print("=" * width)
    overall_our_bpt = (total_bytes / total_our) if total_our > 0 else 0.0
    overall_our_cpt = (total_chars / total_our) if total_our > 0 else 0.0
    overall_tik_bpt = (total_bytes / total_tik) if total_tik > 0 else 0.0
    overall_tik_cpt = (total_chars / total_tik) if total_tik > 0 else 0.0
    overall_ratio = (total_our / total_tik) if total_tik > 0 else 0.0
    overall_ratio_str = f"{overall_ratio:.2f}x"

    print(
        f"{'OVERALL TOTAL':<26} {total_bytes:<7} {total_chars:<7} "
        f"{total_our:<8} {overall_our_bpt:<8.2f} {overall_our_cpt:<8.2f} "
        f"{total_tik:<8} {overall_tik_bpt:<8.2f} {overall_tik_cpt:<8.2f} "
        f"{overall_ratio_str:<9}"
    )
    print("=" * width)
    if overlap_notes:
        details = ", ".join(
            f"{sid} ({', '.join(words)})" for sid, words in overlap_notes.items()
        )
        print(f"Note: Demo training-corpus overlap present in samples: {details}.")


if __name__ == "__main__":
    default_path = "merges.json"
    tok = load_tokenizer(default_path)
    tik = tiktoken.get_encoding(TIKTOKEN_ENCODING)
    _, summaries = run_analysis(tokenizer_path=default_path)
    print_terminal_summary(
        summaries,
        our_vocab_size=len(tok.vocab),
        our_merges=len(tok.merges),
        tik_encoding=TIKTOKEN_ENCODING,
        tik_vocab_size=tik.n_vocab,
        overlap_notes=DEMO_CORPUS_OVERLAP,
    )
