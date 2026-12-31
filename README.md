# BPE Tokenizer from Scratch

A byte-level Byte Pair Encoding (BPE) tokenizer in Python, trained on English and Hindi text, with a web playground. Built with AI assistance.

- **Live demo:** https://bpe-tokenizer-playground.vercel.app/
- **API docs:** https://bpe-tokenizer-api.onrender.com/docs

The API runs on Render, so the first request may be slow.

## How it works

1. **Pre-tokenize:** a regex splits text into words, numbers, punctuation and whitespace. Merges never cross these chunks.
2. **Convert to bytes:** each chunk becomes UTF-8 bytes (IDs 0–255), so any text can be encoded without an unknown token.
3. **Train:** the most frequent neighbouring pair gets a new ID. Ties go to the pair that appears first. Training stops at the target size, or when no pair appears twice.
4. **Encode:** learned merges are applied in the order they were learned.
5. **Decode:** IDs are turned back into bytes, then text.

`train()` updates only the pair counts next to each merge. `train_naive()` recounts everything and is kept as a baseline. Special tokens are also supported.

## Models

One model was trained with a target of 4,096. The smaller models use prefixes of the merge sequence learned by the 4,096-target model. Vocabulary size includes the 256 byte tokens and all learned merges.

| Model | Merges | Vocabulary |
| --- | --- | --- |
| `bpe_v512` | 256 | 512 |
| `bpe_v1024` | 768 | 1,024 |
| `bpe_v2048` | 1,792 | 2,048 |
| `bpe_v4096` | 3,572 | 3,828 |

The last one stops at 3,828 because the small training set (about 104 KB) ran out of pairs that appear at least twice.

## Comparison with cl100k_base

Token counts on the project's own evaluation set, `data/eval_v2.json` (fewer is better):

| Category | `bpe_v4096` | `cl100k_base` |
| --- | --- | --- |
| English Common | 504 | 198 |
| Hindi Common | 408 | 763 |
| Hindi Conjuncts & Nuktas | 452 | 876 |
| Hindi Unseen / Rare Words | 498 | 873 |
| Mixed English-Hindi | 405 | 431 |
| Numbers & Punctuation | 580 | 380 |
| **Overall** | **2,847** | **3,521** |

This does **not** mean this tokenizer is better than `cl100k_base`. It uses fewer tokens on the Hindi samples, but far more on English and on numbers. The evaluation set is small and written for this project, and `cl100k_base` is a general-purpose vocabulary of about 100,000 tokens.

## Training speed

Run `python benchmark.py`. The largest configuration is a 67 KB sample of repeated English, Hindi and code, with 84 merges. Each run reports the speedup from the median of 3 timings per method. In four runs on one Windows machine (Python 3.14.5), incremental training was 60–65× faster than naive recounting, with identical merges. Smaller configurations showed smaller speedups. This is a synthetic benchmark, and timings vary by machine.

## Run locally

Developed with Python 3.14.5. The tokenizer and benchmark use only the standard library.

```bash
python bpe.py          # demo and self-checks; overwrites merges.json
python benchmark.py
```

Tests, API and evaluation scripts:

```bash
pip install -r requirements.txt pytest
pytest
uvicorn backend.app:app --reload --port 8000
```

`cl100k_base` is downloaded on first use, so comparison tests need an internet connection.

Frontend:

```bash
cd frontend
npm install
npm run dev
```

Set `VITE_API_BASE_URL` (see `frontend/.env.example`) to point at a different API.

## Limitations

- The regex is designed for English and Devanagari only.
- The training and evaluation data are small.
- Encoding is written for clarity, not speed.