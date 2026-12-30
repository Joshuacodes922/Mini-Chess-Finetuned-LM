"""FastAPI backend for the React ChessLM interface."""

from __future__ import annotations

import os
import random
from functools import lru_cache
from pathlib import Path
from typing import Literal

import chess
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel

from src.model_player import AIResponse, load_fine_tuned_model, model_or_fallback_move

app = FastAPI(title="ChessLM API", version="1.0.0")
MODEL_DIR = Path(os.environ.get("CHESSLM_MODEL_DIR", "models/chesslm-qwen2.5-1.5b-qlora"))
ModelId = Literal["distilgpt2", "distilgpt2-matched", "qwen2.5-1.5b-qlora"]
MODEL_CATALOG = (
    {
        "id": "distilgpt2",
        "name": "DistilGPT2 · original",
        "description": "LoRA · 3 epochs",
        "directory": Path("models/chesslm-distilgpt2"),
    },
    {
        "id": "distilgpt2-matched",
        "name": "DistilGPT2 · matched",
        "description": "LoRA · 0.5 epoch",
        "directory": Path("models/chesslm-distilgpt2-matched"),
    },
    {
        "id": "qwen2.5-1.5b-qlora",
        "name": "Qwen2.5 · 1.5B",
        "description": "QLoRA · 3 epochs",
        "directory": Path("models/chesslm-qwen2.5-1.5b-qlora"),
    },
)
MODEL_DIRS = {model["id"]: model["directory"] for model in MODEL_CATALOG}
app.add_middleware(
    CORSMiddleware,
    allow_origins=["http://localhost:5173"],
    allow_origin_regex=r"^https?://(localhost|127\.0\.0\.1)(:\d+)?$",
    allow_credentials=False,
    allow_methods=["*"],
    allow_headers=["*"],
)


class MoveRequest(BaseModel):
    fen: str
    model_id: ModelId | None = None


class MoveResponse(BaseModel):
    move: str
    source: str
    generated_text: str
    detail: str
    model_id: ModelId | None = None


def available_models() -> list[dict[str, str | bool]]:
    """Return the supported models and whether each adapter is present."""
    return [
        {
            "id": model["id"],
            "name": model["name"],
            "description": model["description"],
            "available": (
                (model["directory"] / "adapter_config.json").is_file()
                and (
                    (model["directory"] / "adapter_model.safetensors").is_file()
                    or (model["directory"] / "adapter_model.bin").is_file()
                )
            ),
        }
        for model in MODEL_CATALOG
    ]


@lru_cache(maxsize=1)
def chesslm(model_id: ModelId | None = None):
    """Load only the selected adapter to limit GPU memory use."""
    model_dir = MODEL_DIR if model_id is None else MODEL_DIRS[model_id]
    return load_fine_tuned_model(model_dir)


@app.get("/api/health")
def health() -> dict[str, str]:
    return {"status": "ok"}


@app.get("/api/models")
def list_models() -> list[dict[str, str | bool]]:
    return available_models()


def choose_fallback_move(board: chess.Board) -> chess.Move | None:
    moves = list(board.legal_moves)
    return random.choice(moves) if moves else None


@app.post("/api/ai-move", response_model=MoveResponse)
def ai_move(request: MoveRequest) -> MoveResponse:
    """Return one legal Black move for the supplied FEN, never an engine move."""
    try:
        board = chess.Board(request.fen)
    except ValueError as error:
        raise HTTPException(status_code=400, detail=f"Invalid FEN: {error}") from error
    if board.is_game_over(claim_draw=True):
        raise HTTPException(status_code=409, detail="The game is already over.")
    if board.turn != chess.BLACK:
        raise HTTPException(status_code=409, detail="ChessLM plays Black; expected Black to move.")

    try:
        model, tokenizer, device = chesslm(request.model_id)
        response = model_or_fallback_move(board, model, tokenizer, device)
    except Exception as error:
        move = choose_fallback_move(board)
        if move is None:
            raise HTTPException(status_code=409, detail="No legal move is available.") from error
        response = AIResponse(
            move,
            "fallback",
            "",
            f"ChessLM could not be loaded ({error}); selected a random legal fallback instead.",
        )
    return MoveResponse(
        move=response.move.uci(),
        source=response.source,
        generated_text=response.generated_text,
        detail=response.detail,
        model_id=request.model_id,
    )
