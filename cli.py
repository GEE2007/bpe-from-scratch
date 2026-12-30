"""Command-line interface for the byte-level BPE tokenizer.

Usage examples:
    python cli.py train --input data/train_en.txt --output tok.json --vocab-size 512
    python cli.py encode --model merges.json --text "hello world"
    python cli.py decode --model merges.json --ids "[104, 101, 108, 108, 111]"
    python cli.py inspect --model merges.json
"""

import argparse
import json
import sys

from bpe import BPETokenizer


def _is_non_negative_int_text(value: str) -> bool:
    """Return True only for plain ASCII non-negative integer strings."""
    return bool(value) and value.isascii() and value.isdigit()


def parse_token_ids(raw: str) -> list[int]:
    """Parse token IDs from a JSON array, whitespace-separated, or comma-separated string.

    Strictly rejects booleans, floats, negative integers, nested arrays, and
    non-integer tokens.
    """
    stripped = raw.strip()
    if not stripped:
        raise ValueError("No token IDs provided.")

    if stripped.startswith("["):
        try:
            parsed = json.loads(stripped)
        except json.JSONDecodeError as exc:
            raise ValueError(f"Invalid JSON token ID array: {exc.msg}") from exc
        if not isinstance(parsed, list):
            raise ValueError("Token ID JSON must be a flat array of integers.")
        ids: list[int] = []
        for idx, item in enumerate(parsed):
            if not isinstance(item, int) or isinstance(item, bool) or item < 0:
                raise ValueError(
                    f"Invalid token ID at index {idx}: {item!r} "
                    "(expected a non-negative integer)."
                )
            ids.append(item)
        return ids

    # Comma-separated (with optional whitespace) or whitespace-separated integers.
    if "," in stripped:
        parts = [p.strip() for p in stripped.split(",")]
        if any(not p for p in parts):
            raise ValueError("Malformed comma-separated token ID list.")
    else:
        parts = stripped.split()

    ids = []
    for part in parts:
        if not _is_non_negative_int_text(part):
            raise ValueError(
                f"Invalid token ID: {part!r} (expected a non-negative integer)."
            )
        ids.append(int(part))
    return ids


def _load_model(path: str) -> BPETokenizer:
    """Load a saved BPETokenizer and surface model-format errors clearly."""
    try:
        return BPETokenizer.load(path)
    except json.JSONDecodeError as exc:
        raise ValueError(f"Invalid model JSON in {path!r}: {exc.msg}") from exc
    except (KeyError, TypeError) as exc:
        raise ValueError(f"Invalid model format in {path!r}: missing or malformed data ({exc}).") from exc


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="cli.py",
        description="Train, encode, decode, and inspect a byte-level BPE tokenizer.",
    )
    subparsers = parser.add_subparsers(dest="command", required=True)

    # train
    train_parser = subparsers.add_parser(
        "train",
        help="Train a tokenizer from a UTF-8 text file and save it as JSON.",
    )
    train_parser.add_argument("--input", required=True, help="Path to UTF-8 training text file.")
    train_parser.add_argument("--output", required=True, help="Path to save the trained tokenizer JSON.")
    train_parser.add_argument(
        "--vocab-size",
        required=True,
        type=int,
        help="Maximum ordinary vocabulary ID range (must be >= 256).",
    )
    train_parser.add_argument(
        "--special-token",
        action="append",
        default=[],
        help="Special token string to register after training (repeatable).",
    )
    train_parser.add_argument(
        "--verbose",
        action="store_true",
        help="Print merge progress during training.",
    )

    # encode
    encode_parser = subparsers.add_parser(
        "encode",
        help="Encode text with a saved tokenizer and print token IDs as JSON.",
    )
    encode_parser.add_argument("--model", required=True, help="Path to saved tokenizer JSON.")
    enc_group = encode_parser.add_mutually_exclusive_group(required=True)
    enc_group.add_argument("--text", help="Inline text string to encode.")
    enc_group.add_argument("--input", help="Path to UTF-8 text file to encode.")

    # decode
    decode_parser = subparsers.add_parser(
        "decode",
        help="Decode token IDs with a saved tokenizer and print text.",
    )
    decode_parser.add_argument("--model", required=True, help="Path to saved tokenizer JSON.")
    dec_group = decode_parser.add_mutually_exclusive_group(required=True)
    dec_group.add_argument(
        "--ids",
        help="Token IDs as JSON array, whitespace-separated, or comma-separated integers.",
    )
    dec_group.add_argument("--input", help="Path to UTF-8 file containing token IDs.")

    # inspect
    inspect_parser = subparsers.add_parser(
        "inspect",
        help="Display vocabulary size, merge count, and special tokens for a saved model.",
    )
    inspect_parser.add_argument("--model", required=True, help="Path to saved tokenizer JSON.")

    return parser


def main(argv: list[str] | None = None) -> int:
    parser = _build_parser()
    args = parser.parse_args(argv)

    try:
        if args.command == "train":
            with open(args.input, "r", encoding="utf-8") as f:
                text = f.read()
            tok = BPETokenizer()
            tok.train(text, vocab_size=args.vocab_size, verbose=args.verbose)
            if args.special_token:
                tok.register_special_tokens(args.special_token)
            tok.save(args.output)
            print(
                f"Saved tokenizer to {args.output} "
                f"(ordinary vocab={len(tok.vocab)}, merges={len(tok.merges)}, "
                f"special tokens={len(tok.special_tokens)})"
            )
            return 0

        if args.command == "encode":
            tok = _load_model(args.model)
            if args.text is not None:
                text = args.text
            else:
                with open(args.input, "r", encoding="utf-8") as f:
                    text = f.read()
            ids = tok.encode(text)
            print(json.dumps(ids))
            return 0

        if args.command == "decode":
            tok = _load_model(args.model)
            if args.ids is not None:
                raw_ids = args.ids
            else:
                with open(args.input, "r", encoding="utf-8") as f:
                    raw_ids = f.read()
            ids = parse_token_ids(raw_ids)
            try:
                text = tok.decode(ids)
            except KeyError as exc:
                print(f"Error: Unknown token ID: {exc.args[0]}", file=sys.stderr)
                return 1
            print(text)
            return 0

        if args.command == "inspect":
            tok = _load_model(args.model)
            print(f"Model: {args.model}")
            print(
                f"Ordinary vocab size: {len(tok.vocab)} "
                f"(256 base bytes + {len(tok.merges)} learned merges)"
            )
            if tok.special_tokens:
                print(f"Special tokens: {len(tok.special_tokens)}")
                for name, tid in tok.special_tokens.items():
                    print(f"  {name!r} -> {tid}")
            else:
                print("Special tokens: 0 (none)")
            print(f"Total tokens: {len(tok.vocab) + len(tok.special_tokens)}")
            return 0

    except (FileNotFoundError, IsADirectoryError) as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1
    except ValueError as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1

    return 1


if __name__ == "__main__":
    raise SystemExit(main())
