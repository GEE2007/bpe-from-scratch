"""Benchmark comparing naive pair recounting vs incremental pair updates in BPE training."""

import statistics
import time
from bpe import BPETokenizer


def run_benchmark(repetitions: int = 3):
    base_text = (
        "the cat sat on the mat. the cat ate the rat. "
        "the rat sat on the cat. नमस्ते दुनिया, नमस्ते दोस्त! "
        "Python 3.12 includes asyncio, collections, re, and json. "
        "hello_world user_name_123 __init__ def calculate_total(): return 42\n"
    )

    configs = [
        ("Small", base_text * 15, 300),
        ("Medium", base_text * 70, 320),
        ("Large", base_text * 250, 340),
    ]

    print("=" * 82)
    print(" BPE Training Benchmark: Naive Recounting vs. Incremental Updates")
    print(f" Measured across {repetitions} repetitions (with 1 initial warm-up run)")
    print("=" * 82)
    print(
        f"{'Scale':<8} {'Bytes':<9} {'Merges':<8} "
        f"{'Naive Med (s)':<15} {'Incr Med (s)':<15} {'Speedup':<10} {'Match?'}"
    )
    print("-" * 82)

    # Warm-up run to eliminate interpreter / initial module loading overhead
    warmup_text = base_text * 5
    tok_warmup = BPETokenizer()
    tok_warmup.train_naive(warmup_text, vocab_size=270)
    tok_warmup.train(warmup_text, vocab_size=270)

    for name, corpus, vocab_size in configs:
        n_bytes = len(corpus.encode("utf-8"))
        naive_times: list[float] = []
        inc_times: list[float] = []
        merges_match = True
        n_merges = 0

        for _ in range(repetitions):
            # Naive measurement
            tok_naive = BPETokenizer()
            t0 = time.perf_counter()
            tok_naive.train_naive(corpus, vocab_size=vocab_size)
            naive_times.append(time.perf_counter() - t0)

            # Incremental measurement
            tok_inc = BPETokenizer()
            t0 = time.perf_counter()
            tok_inc.train(corpus, vocab_size=vocab_size)
            inc_times.append(time.perf_counter() - t0)

            if list(tok_naive.merges.items()) != list(tok_inc.merges.items()):
                merges_match = False
            n_merges = len(tok_inc.merges)

        med_naive = statistics.median(naive_times)
        med_inc = statistics.median(inc_times)
        speedup = med_naive / med_inc if med_inc > 0 else float("inf")

        print(
            f"{name:<8} {n_bytes:<9,} {n_merges:<8} "
            f"{med_naive:<15.4f} {med_inc:<15.4f} {speedup:<9.1f}x {str(merges_match):<7}"
        )

    print("=" * 82)


if __name__ == "__main__":
    run_benchmark(repetitions=3)
