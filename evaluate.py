"""Evaluate a saved ChessLM adapter against a held-out JSONL split."""

from __future__ import annotations

import argparse
import json
import random
from pathlib import Path

import chess

from src.model_player import load_fine_tuned_model, model_or_fallback_move
from src.training import read_jsonl


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Measure exact-move accuracy and legal-model-move coverage.")
    parser.add_argument("--model-dir", type=Path, required=True, help="Fine-tuned model/adapter directory")
    parser.add_argument("--data-dir", type=Path, default=Path("data/processed/lichess_50k"))
    parser.add_argument("--split", choices=("validation", "test"), default="test")
    parser.add_argument("--limit", type=int, default=None, help="Optional example cap for a smoke evaluation")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--predictions-output", type=Path, default=None, help="Optional path for per-position JSONL")
    return parser.parse_args()


def summarize_predictions(predictions: list[dict[str, str | None]]) -> dict[str, int | float]:
    """Summarize model-only exact accuracy and legal-move coverage."""
    examples = len(predictions)
    model_moves = sum(prediction["source"] == "model" for prediction in predictions)
    exact_matches = sum(
        prediction["source"] == "model"
        and prediction["predicted_move"] == prediction["target_move"]
        for prediction in predictions
    )
    fallback_moves = examples - model_moves
    return {
        "examples": examples,
        "model_legal_move_rate": model_moves / examples if examples else 0.0,
        "fallback_rate": fallback_moves / examples if examples else 0.0,
        "exact_match_accuracy": exact_matches / examples if examples else 0.0,
        "exact_match_accuracy_on_model_moves": exact_matches / model_moves if model_moves else 0.0,
        "exact_matches": exact_matches,
        "model_legal_moves": model_moves,
        "fallback_moves": fallback_moves,
    }


def main() -> None:
    args = parse_args()
    if args.limit is not None and args.limit < 1:
        raise SystemExit("--limit must be positive.")
    random.seed(args.seed)

    split_path = args.data_dir / f"{args.split}.jsonl"
    if not split_path.is_file():
        raise SystemExit(f"Dataset split not found: {split_path}")
    records = read_jsonl(split_path, args.limit)
    if not records:
        raise SystemExit(f"Dataset split is empty: {split_path}")
    for index, record in enumerate(records, start=1):
        if "fen" not in record:
            raise ValueError(f"Missing fen in {split_path} record {index}")
        board = chess.Board(record["fen"])
        target = chess.Move.from_uci(record["move_uci"])
        if target not in board.legal_moves:
            raise ValueError(f"Illegal target move in {split_path} record {index}: {record['move_uci']}")

    model, tokenizer, device = load_fine_tuned_model(args.model_dir)
    predictions: list[dict[str, str | None]] = []
    for record in records:
        board = chess.Board(record["fen"])
        response = model_or_fallback_move(board, model, tokenizer, device)
        predictions.append({
            "fen": record["fen"],
            "target_move": record["move_uci"],
            "predicted_move": response.move.uci() if response.source == "model" else None,
            "source": response.source,
            "generated_text": response.generated_text,
        })

    result = {
        "model_dir": str(args.model_dir),
        "data_dir": str(args.data_dir),
        "split": args.split,
        "seed": args.seed,
        "metrics": summarize_predictions(predictions),
    }
    results_path = args.model_dir / f"{args.split}_evaluation.json"
    results_path.parent.mkdir(parents=True, exist_ok=True)
    results_path.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    if args.predictions_output is not None:
        args.predictions_output.parent.mkdir(parents=True, exist_ok=True)
        args.predictions_output.write_text(
            "".join(json.dumps(prediction) + "\n" for prediction in predictions),
            encoding="utf-8",
        )
    print(json.dumps(result, indent=2))
    print(f"Saved metrics to {results_path}")


if __name__ == "__main__":
    main()
