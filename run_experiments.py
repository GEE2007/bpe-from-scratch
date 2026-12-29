"""Milestone 2: Reproducible multilingual BPE evaluation pipeline.

Trains one byte-level BPETokenizer at vocab_size=4096 on the self-contained
English + Hindi corpus under data/, derives prefix artifacts for 512, 1024,
and 2048, verifies train/eval separation, evaluates all 6 models on
data/eval_v2.json, writes CSV/JSON results, and renders comparison charts.

Note on T/W metric:
    "T/W" stands for "tokens per whitespace-delimited unit", computed as
    len(token_ids) / len(text.split()). It is NOT a linguistically exact
    word count (punctuation attached to words and Hindi compound/postposition
    spacing affect whitespace-delimited counts).

Note on BPB:
    Bits-per-byte (BPB) is intentionally excluded because this experiment
    evaluates standalone tokenization without language-model probabilities.
"""

from __future__ import annotations

import csv
import hashlib
import json
import os
import string
import time
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import tiktoken

from bpe import BPETokenizer

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.join(BASE_DIR, "data")
ARTIFACTS_DIR = os.path.join(BASE_DIR, "artifacts")
RESULTS_DIR = os.path.join(BASE_DIR, "results")

TRAIN_EN_PATH = os.path.join(DATA_DIR, "train_en.txt")
TRAIN_HI_PATH = os.path.join(DATA_DIR, "train_hi.txt")
EVAL_DATASET_PATH = os.path.join(DATA_DIR, "eval_v2.json")
DEMO_ARTIFACT_PATH = os.path.join(BASE_DIR, "merges.json")

VOCAB_SIZES = (512, 1024, 2048, 4096)
TIKTOKEN_ENCODING = "cl100k_base"

# Strip common ASCII and Devanagari punctuation when comparing complete units.
_STRIP_CHARS = string.punctuation + "“”‘’—–…।॥"


def _normalize_unit(token: str) -> str:
    return token.strip(_STRIP_CHARS).lower()


def _split_units(text: str) -> list[str]:
    """Whitespace-delimited units used for T/W and word-overlap checks."""
    return text.split()


def _file_sha256(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def load_eval_dataset(path: str = EVAL_DATASET_PATH) -> dict[str, Any]:
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def derive_prefix_tokenizer(base_tok: BPETokenizer, target_vocab_size: int) -> BPETokenizer:
    """Create a BPETokenizer containing only the first (target_vocab_size - 256) merges.

    Because BPE merges are learned deterministically in sequence, taking a merge
    prefix is equivalent to stopping training early at `target_vocab_size`.
    """
    if target_vocab_size < 256:
        raise ValueError("target_vocab_size must be at least 256")
    max_merges = target_vocab_size - 256
    derived = BPETokenizer()
    for i, ((a, b), new_id) in enumerate(base_tok.merges.items()):
        if i >= max_merges:
            break
        derived.merges[(a, b)] = new_id
        derived.vocab[new_id] = derived.vocab[a] + derived.vocab[b]
    return derived


def compute_metrics(text: str, token_ids: list[int]) -> dict[str, Any]:
    """Compute bytes, chars, whitespace-delimited units, tokens, B/T, C/T, and T/W."""
    n_bytes = len(text.encode("utf-8"))
    n_chars = len(text)
    n_ws_units = len(_split_units(text))
    n_tokens = len(token_ids)

    bpt = (n_bytes / n_tokens) if n_tokens > 0 else 0.0
    cpt = (n_chars / n_tokens) if n_tokens > 0 else 0.0
    tpw = (n_tokens / n_ws_units) if n_ws_units > 0 else 0.0

    return {
        "bytes": n_bytes,
        "characters": n_chars,
        "ws_units": n_ws_units,
        "tokens": n_tokens,
        "bytes_per_token": bpt,
        "chars_per_token": cpt,
        "tokens_per_ws_unit": tpw,
    }


def check_leakage(
    train_en: str,
    train_hi: str,
    eval_data: dict[str, Any],
) -> dict[str, Any]:
    """Verify strict separation between training corpora and eval_v2 samples.

    Checks:
    1. Exact sample/line overlap (non-empty trimmed lines).
    2. Complete-word absence of designated `target_unseen_words` in train_hi.
    3. Seen vs. unseen whitespace-delimited unit counts across all eval categories.
       Note: an unseen complete word may still share subword byte patterns with
       training words.
    """
    combined_train = train_en + "\n" + train_hi
    train_lines = {line.strip() for line in combined_train.splitlines() if line.strip()}
    train_hi_units = {_normalize_unit(u) for u in _split_units(train_hi) if _normalize_unit(u)}
    all_train_units = {
        _normalize_unit(u) for u in _split_units(combined_train) if _normalize_unit(u)
    }

    exact_overlaps: list[dict[str, str]] = []
    unseen_word_violations: list[dict[str, str]] = []
    total_target_unseen = 0
    seen_vs_unseen_by_category: dict[str, dict[str, int]] = {}

    for category, samples in eval_data["categories"].items():
        cat_seen = 0
        cat_unseen = 0
        for sample in samples:
            text = sample["text"]
            matched_lines = False
            for eval_line in text.splitlines():
                norm_line = eval_line.strip()
                if norm_line and norm_line in train_lines:
                    exact_overlaps.append({
                        "sample_id": sample["id"],
                        "category": category,
                        "line": norm_line,
                    })
                    matched_lines = True

            stripped = text.strip()
            if stripped and not matched_lines and stripped in combined_train:
                exact_overlaps.append({
                    "sample_id": sample["id"],
                    "category": category,
                    "line": stripped,
                })

            for target_word in sample.get("target_unseen_words", []):
                total_target_unseen += 1
                norm_target = _normalize_unit(target_word)
                if norm_target in train_hi_units:
                    unseen_word_violations.append({
                        "sample_id": sample["id"],
                        "word": target_word,
                    })

            for u in _split_units(text):
                norm_u = _normalize_unit(u)
                if not norm_u:
                    continue
                if norm_u in all_train_units:
                    cat_seen += 1
                else:
                    cat_unseen += 1

        seen_vs_unseen_by_category[category] = {
            "seen_ws_units": cat_seen,
            "unseen_ws_units": cat_unseen,
            "total_ws_units": cat_seen + cat_unseen,
        }

    return {
        "exact_overlaps": exact_overlaps,
        "unseen_word_violations": unseen_word_violations,
        "total_target_unseen_words_checked": total_target_unseen,
        "passed": len(exact_overlaps) == 0 and len(unseen_word_violations) == 0,
        "seen_vs_unseen_by_category": seen_vs_unseen_by_category,
        "note": (
            "Unseen complete words may still contain subword byte patterns "
            "or affixes that appeared in the training corpus."
        ),
    }


def _aggregate_rows(rows: list[dict[str, Any]]) -> dict[str, Any]:
    """Compute cumulative-sum aggregate metrics from a list of sample rows."""
    tot_bytes = sum(r["bytes"] for r in rows)
    tot_chars = sum(r["characters"] for r in rows)
    tot_ws = sum(r["ws_units"] for r in rows)
    tot_tok = sum(r["tokens"] for r in rows)
    return {
        "bytes": tot_bytes,
        "characters": tot_chars,
        "ws_units": tot_ws,
        "tokens": tot_tok,
        "bytes_per_token": round(tot_bytes / tot_tok, 4) if tot_tok > 0 else 0.0,
        "chars_per_token": round(tot_chars / tot_tok, 4) if tot_tok > 0 else 0.0,
        "tokens_per_ws_unit": round(tot_tok / tot_ws, 4) if tot_ws > 0 else 0.0,
    }


def _write_csv(path: str, fieldnames: list[str], rows: list[dict[str, Any]]) -> None:
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def generate_charts(
    summary_rows: list[dict[str, Any]],
    model_meta: list[dict[str, Any]],
    out_dir: str = RESULTS_DIR,
) -> list[str]:
    """Generate comparison charts with clear vocabulary-size labels."""
    os.makedirs(out_dir, exist_ok=True)
    meta_map = {m["model_id"]: m for m in model_meta}

    model_order = [
        "demo_v289",
        "bpe_v512",
        "bpe_v1024",
        "bpe_v2048",
        "bpe_v4096",
        "tiktoken_cl100k",
    ]
    categories = []
    for r in summary_rows:
        if r["category"] != "OVERALL" and r["category"] not in categories:
            categories.append(r["category"])

    lookup = {(r["model_id"], r["category"]): r for r in summary_rows}

    def _label(mid: str) -> str:
        v = meta_map[mid]["actual_vocab_size"]
        if mid == "demo_v289":
            return f"demo\n(v={v:,})"
        if mid == "tiktoken_cl100k":
            return f"cl100k\n(v={v:,})"
        return f"bpe\n(v={v:,})"

    colors = ["#9e9e9e", "#64b5f6", "#2196f3", "#1976d2", "#0d47a1", "#ef6c00"]
    saved_paths: list[str] = []

    # 1. Grouped bar chart: Bytes per Token
    fig, ax = plt.subplots(figsize=(13, 6))
    x = np.arange(len(categories))
    width = 0.13
    for i, mid in enumerate(model_order):
        vals = [lookup[(mid, cat)]["bytes_per_token"] for cat in categories]
        offset = (i - (len(model_order) - 1) / 2) * width
        hatch = "//" if mid == "demo_v289" else None
        ax.bar(x + offset, vals, width, label=_label(mid), color=colors[i], hatch=hatch, edgecolor="white")
    ax.set_ylabel("Bytes per Token (higher = denser)")
    ax.set_title("Bytes per Token by Category — Demo Baseline, Multilingual BPE (512–4,096) & cl100k_base")
    ax.set_xticks(x)
    ax.set_xticklabels(categories, rotation=15, ha="right")
    ax.legend(ncol=3, fontsize=8.5, frameon=True)
    ax.grid(axis="y", linestyle="--", alpha=0.4)
    fig.tight_layout()
    p1 = os.path.join(out_dir, "chart_bytes_per_token.png")
    fig.savefig(p1, dpi=150)
    plt.close(fig)
    saved_paths.append(p1)

    # 2. Grouped bar chart: Tokens per Whitespace-Delimited Unit (T/W)
    fig, ax = plt.subplots(figsize=(13, 6))
    for i, mid in enumerate(model_order):
        vals = [lookup[(mid, cat)]["tokens_per_ws_unit"] for cat in categories]
        offset = (i - (len(model_order) - 1) / 2) * width
        hatch = "//" if mid == "demo_v289" else None
        ax.bar(x + offset, vals, width, label=_label(mid), color=colors[i], hatch=hatch, edgecolor="white")
    ax.set_ylabel("Tokens per Whitespace-Delimited Unit (lower = fewer tokens)")
    ax.set_title("Tokens per Whitespace-Delimited Unit (T/W) by Category\n(Note: whitespace-delimited units, not exact linguistic words)")
    ax.set_xticks(x)
    ax.set_xticklabels(categories, rotation=15, ha="right")
    ax.legend(ncol=3, fontsize=8.5, frameon=True)
    ax.grid(axis="y", linestyle="--", alpha=0.4)
    fig.tight_layout()
    p2 = os.path.join(out_dir, "chart_tokens_per_word.png")
    fig.savefig(p2, dpi=150)
    plt.close(fig)
    saved_paths.append(p2)

    # 3. Vocab scaling line chart for key language slices
    focus_cats = [
        "English Common",
        "Hindi Common",
        "Hindi Conjuncts & Nuktas",
        "Hindi Unseen / Rare Words",
    ]
    focus_colors = ["#2e7d32", "#1565c0", "#6a1b9a", "#c62828"]
    bpe_ids = ["bpe_v512", "bpe_v1024", "bpe_v2048", "bpe_v4096"]
    bpe_vocabs = [meta_map[m]["actual_vocab_size"] for m in bpe_ids]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13, 5.5))
    for cat, col in zip(focus_cats, focus_colors):
        bpt_vals = [lookup[(m, cat)]["bytes_per_token"] for m in bpe_ids]
        tpw_vals = [lookup[(m, cat)]["tokens_per_ws_unit"] for m in bpe_ids]
        ax1.plot(bpe_vocabs, bpt_vals, marker="o", color=col, linewidth=2, label=cat)
        ax2.plot(bpe_vocabs, tpw_vals, marker="o", color=col, linewidth=2, label=cat)

        # Dashed horizontal reference for cl100k_base (vocab=100,277)
        ax1.axhline(lookup[("tiktoken_cl100k", cat)]["bytes_per_token"], color=col, linestyle=":", alpha=0.55)
        ax2.axhline(lookup[("tiktoken_cl100k", cat)]["tokens_per_ws_unit"], color=col, linestyle=":", alpha=0.55)

    for ax, ylabel, title in (
        (ax1, "Bytes per Token (higher = denser)", "Bytes per Token vs. Vocab Size"),
        (ax2, "Tokens per WS Unit (lower = fewer tokens)", "Tokens per WS Unit vs. Vocab Size"),
    ):
        ax.set_xscale("log", base=2)
        ax.set_xticks(bpe_vocabs)
        ax.set_xticklabels([f"{v:,}" for v in bpe_vocabs])
        ax.set_xlabel("Actual Vocabulary Size (log2 scale)")
        ax.set_ylabel(ylabel)
        ax.set_title(title)
        ax.grid(True, linestyle="--", alpha=0.4)

    handles, labels = ax1.get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", bbox_to_anchor=(0.5, 1.02), ncol=2, fontsize=9)
    fig.suptitle(
        "Multilingual BPE Vocabulary Scaling (dotted lines = tiktoken cl100k_base, vocab=100,277)",
        y=-0.01,
        fontsize=9.5,
        color="#444444",
    )
    fig.tight_layout(rect=[0, 0.02, 1, 0.92])
    p3 = os.path.join(out_dir, "chart_vocab_scaling.png")
    fig.savefig(p3, dpi=150, bbox_inches="tight")
    plt.close(fig)
    saved_paths.append(p3)

    return saved_paths


def run_pipeline() -> dict[str, Any]:
    os.makedirs(ARTIFACTS_DIR, exist_ok=True)
    os.makedirs(RESULTS_DIR, exist_ok=True)

    # 1. Load corpora & eval dataset
    with open(TRAIN_EN_PATH, "r", encoding="utf-8") as f:
        train_en = f.read()
    with open(TRAIN_HI_PATH, "r", encoding="utf-8") as f:
        train_hi = f.read()
    eval_data = load_eval_dataset(EVAL_DATASET_PATH)

    bytes_en = len(train_en.encode("utf-8"))
    bytes_hi = len(train_hi.encode("utf-8"))
    chars_en = len(train_en)
    chars_hi = len(train_hi)
    combined_train = train_en + "\n" + train_hi
    bytes_total = len(combined_train.encode("utf-8"))
    chars_total = len(combined_train)

    # 2. Leakage check (fail loudly if violated)
    leakage = check_leakage(train_en, train_hi, eval_data)
    leakage["train_stats"] = {
        "en_bytes": bytes_en,
        "en_chars": chars_en,
        "en_ws_units": len(_split_units(train_en)),
        "hi_bytes": bytes_hi,
        "hi_chars": chars_hi,
        "hi_ws_units": len(_split_units(train_hi)),
        "total_bytes": bytes_total,
        "total_chars": chars_total,
        "eval_sha256": _file_sha256(EVAL_DATASET_PATH),
        "tiktoken_version": tiktoken.__version__,
    }
    leakage_path = os.path.join(RESULTS_DIR, "eval_v2_leakage.json")
    with open(leakage_path, "w", encoding="utf-8") as f:
        json.dump(leakage, f, ensure_ascii=False, indent=2)
    if not leakage["passed"]:
        raise ValueError(
            f"Leakage check failed! exact_overlaps={leakage['exact_overlaps']}, "
            f"unseen_word_violations={leakage['unseen_word_violations']}"
        )

    # 3. Train once at vocab_size=4096 and derive prefix models
    max_vocab = max(VOCAB_SIZES)
    base_tok = BPETokenizer()
    t0 = time.perf_counter()
    base_tok.train(combined_train, vocab_size=max_vocab)
    train_time_4096 = time.perf_counter() - t0

    tokenizers: dict[str, Any] = {}
    run_rows: list[dict[str, Any]] = []

    # Historical demo baseline
    if not os.path.exists(DEMO_ARTIFACT_PATH):
        raise FileNotFoundError(f"Demo artifact not found: {DEMO_ARTIFACT_PATH}")
    demo_tok = BPETokenizer.load(DEMO_ARTIFACT_PATH)
    tokenizers["demo_v289"] = demo_tok
    run_rows.append({
        "model_id": "demo_v289",
        "source": "merges.json (historical demo corpus)",
        "target_vocab_size": 300,
        "actual_vocab_size": len(demo_tok.vocab),
        "learned_merges": len(demo_tok.merges),
        "stopped_early": len(demo_tok.vocab) < 300,
        "train_bytes_en": "",
        "train_bytes_hi": "",
        "train_bytes_total": "",
        "train_chars_en": "",
        "train_chars_hi": "",
        "train_chars_total": "",
        "training_time_sec": "",
        "notes": "Historical 1-sentence repeated demo baseline; early stop at 33 merges.",
    })

    # Prefix-derived multilingual models
    for vs in VOCAB_SIZES:
        model_id = f"bpe_v{vs}"
        tok = base_tok if vs == max_vocab else derive_prefix_tokenizer(base_tok, vs)
        artifact_path = os.path.join(ARTIFACTS_DIR, f"{model_id}.json")
        tok.save(artifact_path)
        tokenizers[model_id] = tok
        run_rows.append({
            "model_id": model_id,
            "source": f"artifacts/{model_id}.json ({'trained' if vs == max_vocab else 'prefix of bpe_v4096'})",
            "target_vocab_size": vs,
            "actual_vocab_size": len(tok.vocab),
            "learned_merges": len(tok.merges),
            "stopped_early": len(tok.vocab) < vs,
            "train_bytes_en": bytes_en,
            "train_bytes_hi": bytes_hi,
            "train_bytes_total": bytes_total,
            "train_chars_en": chars_en,
            "train_chars_hi": chars_hi,
            "train_chars_total": chars_total,
            "training_time_sec": round(train_time_4096, 3) if vs == max_vocab else "derived",
            "notes": (
                "Full single training run."
                if vs == max_vocab
                else f"Exact merge prefix of bpe_v{max_vocab} (first {vs - 256} merges)."
            ),
        })

    # tiktoken reference
    tik_enc = tiktoken.get_encoding(TIKTOKEN_ENCODING)
    tokenizers["tiktoken_cl100k"] = tik_enc
    run_rows.append({
        "model_id": "tiktoken_cl100k",
        "source": f"tiktoken {tiktoken.__version__} ({TIKTOKEN_ENCODING})",
        "target_vocab_size": tik_enc.n_vocab,
        "actual_vocab_size": tik_enc.n_vocab,
        "learned_merges": "",
        "stopped_early": False,
        "train_bytes_en": "",
        "train_bytes_hi": "",
        "train_bytes_total": "",
        "train_chars_en": "",
        "train_chars_hi": "",
        "train_chars_total": "",
        "training_time_sec": "",
        "notes": "External reference tokenizer trained on vastly larger corpora.",
    })

    # 4. Evaluate all models on eval_v2
    sample_rows: list[dict[str, Any]] = []
    summary_rows: list[dict[str, Any]] = []
    meta_map = {r["model_id"]: r for r in run_rows}

    for model_id, tok in tokenizers.items():
        actual_vocab = meta_map[model_id]["actual_vocab_size"]
        model_sample_rows: list[dict[str, Any]] = []
        for category, samples in eval_data["categories"].items():
            cat_rows: list[dict[str, Any]] = []
            for sample in samples:
                text = sample["text"]
                ids = tok.encode(text)
                m = compute_metrics(text, ids)
                row = {
                    "model_id": model_id,
                    "actual_vocab_size": actual_vocab,
                    "category": category,
                    "sample_id": sample["id"],
                    "bytes": m["bytes"],
                    "characters": m["characters"],
                    "ws_units": m["ws_units"],
                    "tokens": m["tokens"],
                    "bytes_per_token": round(m["bytes_per_token"], 4),
                    "chars_per_token": round(m["chars_per_token"], 4),
                    "tokens_per_ws_unit": round(m["tokens_per_ws_unit"], 4),
                }
                cat_rows.append(row)
                model_sample_rows.append(row)
                sample_rows.append(row)

            agg = _aggregate_rows(cat_rows)
            summary_rows.append({
                "model_id": model_id,
                "actual_vocab_size": actual_vocab,
                "category": category,
                **agg,
            })

        overall_agg = _aggregate_rows(model_sample_rows)
        summary_rows.append({
            "model_id": model_id,
            "actual_vocab_size": actual_vocab,
            "category": "OVERALL",
            **overall_agg,
        })

    # 5. Write CSV outputs
    _write_csv(
        os.path.join(RESULTS_DIR, "eval_v2_runs.csv"),
        [
            "model_id", "source", "target_vocab_size", "actual_vocab_size",
            "learned_merges", "stopped_early", "train_bytes_en", "train_bytes_hi",
            "train_bytes_total", "train_chars_en", "train_chars_hi",
            "train_chars_total", "training_time_sec", "notes",
        ],
        run_rows,
    )
    _write_csv(
        os.path.join(RESULTS_DIR, "eval_v2_samples.csv"),
        [
            "model_id", "actual_vocab_size", "category", "sample_id",
            "bytes", "characters", "ws_units", "tokens",
            "bytes_per_token", "chars_per_token", "tokens_per_ws_unit",
        ],
        sample_rows,
    )
    _write_csv(
        os.path.join(RESULTS_DIR, "eval_v2_summary.csv"),
        [
            "model_id", "actual_vocab_size", "category",
            "bytes", "characters", "ws_units", "tokens",
            "bytes_per_token", "chars_per_token", "tokens_per_ws_unit",
        ],
        summary_rows,
    )

    # 6. Generate charts
    chart_paths = generate_charts(summary_rows, run_rows, RESULTS_DIR)

    return {
        "leakage": leakage,
        "runs": run_rows,
        "summary": summary_rows,
        "charts": chart_paths,
    }


def _print_summary(result: dict[str, Any]) -> None:
    print("=" * 98)
    print(" MILESTONE 2: MULTILINGUAL BPE EVALUATION SUMMARY (OVERALL CUMULATIVE-SUM TOTALS)")
    print("=" * 98)
    print(f"{'Model':<18} {'Vocab':<10} {'Merges':<9} {'Tokens':<9} {'B/T':<8} {'C/T':<8} {'T/W*':<8}")
    print("-" * 98)
    meta_map = {r["model_id"]: r for r in result["runs"]}
    for row in result["summary"]:
        if row["category"] != "OVERALL":
            continue
        m = meta_map[row["model_id"]]
        merges_str = str(m["learned_merges"]) if m["learned_merges"] != "" else "—"
        print(
            f"{row['model_id']:<18} {row['actual_vocab_size']:<10,} {merges_str:<9} "
            f"{row['tokens']:<9,} {row['bytes_per_token']:<8.2f} "
            f"{row['chars_per_token']:<8.2f} {row['tokens_per_ws_unit']:<8.2f}"
        )
    print("=" * 98)
    print("* T/W = tokens per whitespace-delimited unit (len(tokens) / len(text.split())).")
    print(f"Leakage check passed: {result['leakage']['passed']} "
          f"(target unseen Hindi words checked: {result['leakage']['total_target_unseen_words_checked']}).")
    for p in result["charts"]:
        print(f"Chart saved: {os.path.relpath(p, BASE_DIR)}")


if __name__ == "__main__":
    _print_summary(run_pipeline())
