"""Command-line entry point for Stage 2 data preparation."""

from __future__ import annotations

import argparse
from pathlib import Path

from src.data_prep import prepare_dataset


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Convert PGN games to FEN-to-UCI JSONL examples.")
    parser.add_argument("--input", type=Path, required=True, help="Input .pgn or .pgn.gz file")
    parser.add_argument("--output-dir", type=Path, default=Path("data/processed"))
    parser.add_argument("--max-games", type=int, default=None, help="Optional cap for a quick run")
    parser.add_argument("--max-examples", type=int, default=None, help="Optional cap for a quick run")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--train-ratio", type=float, default=0.8)
    parser.add_argument("--validation-ratio", type=float, default=0.1)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if not args.input.is_file():
        raise SystemExit(f"Input PGN not found: {args.input}")
    stats = prepare_dataset(
        args.input,
        args.output_dir,
        max_games=args.max_games,
        max_examples=args.max_examples,
        seed=args.seed,
        train_ratio=args.train_ratio,
        validation_ratio=args.validation_ratio,
    )
    print(f"Read {stats['games_read']} games and wrote {stats['total_examples']} examples to {args.output_dir}")
    print(f"train={stats.get('train', 0)}, validation={stats.get('validation', 0)}, test={stats.get('test', 0)}")


if __name__ == "__main__":
    main()
