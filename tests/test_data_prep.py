import json

import chess

from src.data_prep import prepare_dataset, training_prompt


PGN = """[Event \"Sample 1\"]

1. e4 e5 2. Nf3 Nc6 3. Bb5 a6 1-0

[Event \"Sample 2\"]

1. d4 d5 2. c4 e6 1/2-1/2
"""


def test_prepare_dataset_creates_valid_fen_to_uci_records(tmp_path):
    source = tmp_path / "games.pgn"
    source.write_text(PGN, encoding="utf-8")
    output = tmp_path / "processed"

    stats = prepare_dataset(source, output, seed=1)

    assert stats["games_read"] == 2
    assert stats["total_examples"] == 10
    records = []
    for name in ("train", "validation", "test"):
        records.extend(json.loads(line) for line in (output / f"{name}.jsonl").read_text(encoding="utf-8").splitlines())
    assert len(records) == 10
    assert records[0]["prompt"] == training_prompt(records[0]["fen"])
    for record in records:
        board = chess.Board(record["fen"])
        assert chess.Move.from_uci(record["move_uci"]) in board.legal_moves


def test_game_records_do_not_cross_splits(tmp_path):
    source = tmp_path / "games.pgn"
    source.write_text(PGN, encoding="utf-8")
    output = tmp_path / "processed"
    prepare_dataset(source, output, seed=20)

    locations = {}
    for name in ("train", "validation", "test"):
        for line in (output / f"{name}.jsonl").read_text(encoding="utf-8").splitlines():
            game_id = json.loads(line)["game_id"]
            assert game_id not in locations or locations[game_id] == name
            locations[game_id] = name
