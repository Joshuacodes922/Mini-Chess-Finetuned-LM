"""Dataset and collation helpers for ChessLM causal-language-model training."""

from __future__ import annotations

import json
from pathlib import Path


def read_jsonl(path: Path, limit: int | None = None) -> list[dict[str, str]]:
    """Read validated FEN/UCI records from one Stage 2 JSONL split."""
    records: list[dict[str, str]] = []
    with path.open(encoding="utf-8") as handle:
        for line in handle:
            record = json.loads(line)
            if "prompt" not in record or "move_uci" not in record:
                raise ValueError(f"Missing prompt or move_uci in {path}")
            records.append(record)
            if limit is not None and len(records) >= limit:
                break
    return records


def target_text(move_uci: str, eos_token: str) -> str:
    """Text appended to a prompt; the leading space cleanly separates Move: and UCI."""
    return f" {move_uci}{eos_token}"
