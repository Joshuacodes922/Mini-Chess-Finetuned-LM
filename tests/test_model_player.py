import chess

from src.model_player import find_legal_generated_move


def test_extracts_a_legal_generated_uci_move():
    board = chess.Board()
    assert find_legal_generated_move(board, " e2e4") == chess.Move.from_uci("e2e4")


def test_rejects_invalid_or_illegal_generated_moves():
    board = chess.Board()
    assert find_legal_generated_move(board, "e2e5") is None
    assert find_legal_generated_move(board, "nothing useful") is None


def test_skips_invalid_candidate_and_uses_later_legal_candidate():
    board = chess.Board()
    assert find_legal_generated_move(board, "e2e5 then d2d4") == chess.Move.from_uci("d2d4")
