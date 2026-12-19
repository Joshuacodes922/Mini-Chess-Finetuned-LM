"""Convert PGN chess games into FEN-position to UCI-move examples.

PGN is only an input source.  The files produced by this module are JSONL
records containing the model input (a FEN) and target (a UCI move).
"""

from __future__ import annotations

import gzip
import hashlib
import json
from collections import Counter
from pathlib import Path
from typing import TextIO

import chess.pgn


def training_prompt(fen: str) -> str:
    """Return the exact prompt template that Stage 3 will fine-tune on."""
    return f"FEN: {fen}\nMove:"


def _open_pgn(path: Path) -> TextIO:
    if path.suffix.lower() == ".gz":
        return gzip.open(path, "rt", encoding="utf-8", errors="replace")
    return path.open("r", encoding="utf-8", errors="replace")


def _split_for_game(game_number: int, seed: int, train_ratio: float, validation_ratio: float) -> str:
    """Deterministically assign a whole game to one split, avoiding leakage."""
    key = f"{seed}:{game_number}".encode("utf-8")
    value = int.from_bytes(hashlib.sha256(key).digest()[:8], "big") / 2**64
    if value < train_ratio:
        return "train"
    if value < train_ratio + validation_ratio:
        return "validation"
    return "test"


def prepare_dataset(
    input_path: Path,
    output_dir: Path,
    *,
    max_games: int | None = None,
    max_examples: int | None = None,
    seed: int = 42,
    train_ratio: float = 0.8,
    validation_ratio: float = 0.1,
) -> dict[str, int]:
    """Create train/validation/test JSONL files from a PGN or .pgn.gz file.

    Each example represents the board *before* a played move.  Splits occur at
    game level, so positions from the same game never appear in two splits.
    """
    if not 0 < train_ratio < 1 or not 0 < validation_ratio < 1 or train_ratio + validation_ratio >= 1:
        raise ValueError("train_ratio and validation_ratio must be positive and total less than 1")
    if max_games is not None and max_games < 1:
        raise ValueError("max_games must be at least 1")
    if max_examples is not None and max_examples < 1:
        raise ValueError("max_examples must be at least 1")

    output_dir.mkdir(parents=True, exist_ok=True)
    paths = {name: output_dir / f"{name}.jsonl" for name in ("train", "validation", "test")}
    counts: Counter[str] = Counter({"train": 0, "validation": 0, "test": 0})
    games_read = 0

    with _open_pgn(input_path) as pgn_file, \
            paths["train"].open("w", encoding="utf-8") as train_file, \
            paths["validation"].open("w", encoding="utf-8") as validation_file, \
            paths["test"].open("w", encoding="utf-8") as test_file:
        writers = {"train": train_file, "validation": validation_file, "test": test_file}
        while max_games is None or games_read < max_games:
            game = chess.pgn.read_game(pgn_file)
            if game is None:
                break
            games_read += 1
            split = _split_for_game(games_read, seed, train_ratio, validation_ratio)
            board = game.board()
            for ply, move in enumerate(game.mainline_moves()):
                if max_examples is not None and sum(counts.values()) >= max_examples:
                    break
                record = {
                    "fen": board.fen(),
                    "move_uci": move.uci(),
                    "prompt": training_prompt(board.fen()),
                    "game_id": games_read,
                    "ply": ply,
                }
                writers[split].write(json.dumps(record) + "\n")
                counts[split] += 1
                board.push(move)
            if max_examples is not None and sum(counts.values()) >= max_examples:
                break

    metadata = {
        "source": str(input_path),
        "games_read": games_read,
        "examples": dict(counts),
        "total_examples": sum(counts.values()),
        "seed": seed,
        "split_ratios": {"train": train_ratio, "validation": validation_ratio, "test": 1 - train_ratio - validation_ratio},
        "format": {"input": "FEN", "target": "UCI", "prompt_template": "FEN: {fen}\\nMove:"},
    }
    (output_dir / "metadata.json").write_text(json.dumps(metadata, indent=2) + "\n", encoding="utf-8")
    return {"games_read": games_read, "total_examples": sum(counts.values()), **dict(counts)}
