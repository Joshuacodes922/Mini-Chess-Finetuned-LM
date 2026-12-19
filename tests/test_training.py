import json

from src.training import read_jsonl, target_text


def test_read_jsonl_and_target_format(tmp_path):
    path = tmp_path / "train.jsonl"
    path.write_text(json.dumps({"prompt": "FEN: position\nMove:", "move_uci": "e2e4"}) + "\n", encoding="utf-8")

    assert read_jsonl(path) == [{"prompt": "FEN: position\nMove:", "move_uci": "e2e4"}]
    assert target_text("e2e4", "<eos>") == " e2e4<eos>"
