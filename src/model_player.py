"""Fine-tuned ChessLM inference with explicit legal-move validation.

The model proposes text; python-chess is the rule authority.  A random legal
fallback is deliberately exposed to the caller and must never be described as
a model prediction.
"""

from __future__ import annotations

import random
import re
from dataclasses import dataclass
from pathlib import Path

import chess

UCI_PATTERN = re.compile(r"(?<![a-h1-8])([a-h][1-8][a-h][1-8][qrbn]?)(?![a-h1-8])")


@dataclass(frozen=True)
class AIResponse:
    move: chess.Move
    source: str
    generated_text: str
    detail: str


def find_legal_generated_move(board: chess.Board, generated_text: str) -> chess.Move | None:
    """Return the first legal UCI move found in generated text, if any."""
    for candidate in UCI_PATTERN.findall(generated_text.lower()):
        try:
            move = chess.Move.from_uci(candidate)
        except ValueError:
            continue
        if move in board.legal_moves:
            return move
    return None


def load_fine_tuned_model(model_dir: str | Path):
    """Load a saved LoRA adapter with its pretrained causal base model."""
    from peft import PeftModel
    from transformers import AutoModelForCausalLM, AutoTokenizer
    import torch

    directory = Path(model_dir)
    adapter_config = directory / "adapter_config.json"
    if not adapter_config.is_file():
        raise FileNotFoundError(f"Fine-tuned LoRA adapter not found: {adapter_config}")

    tokenizer = AutoTokenizer.from_pretrained(directory)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    # The training script records this base-model reference in adapter_config.
    import json
    base_model_name = json.loads(adapter_config.read_text(encoding="utf-8"))["base_model_name_or_path"]
    # Training has already downloaded this base checkpoint. Loading from the
    # local Hugging Face cache keeps the game usable without a network request.
    device = "cuda" if torch.cuda.is_available() else "cpu"
    base_model = AutoModelForCausalLM.from_pretrained(
        base_model_name,
        local_files_only=True,
        torch_dtype=torch.float16 if device == "cuda" else torch.float32,
        use_kernels=False,
    )
    model = PeftModel.from_pretrained(base_model, directory)
    model.config.pad_token_id = tokenizer.pad_token_id
    model.config.use_cache = True
    model.to(device)
    model.eval()
    return model, tokenizer, device


def model_or_fallback_move(board: chess.Board, model, tokenizer, device: str) -> AIResponse:
    """Generate a model move, validating it or returning an explicit fallback."""
    import torch

    prompt = f"FEN: {board.fen()}\nMove:"
    encoded = tokenizer(prompt, return_tensors="pt")
    encoded = {name: value.to(device) for name, value in encoded.items()}
    with torch.no_grad():
        output_ids = model.generate(
            **encoded,
            max_new_tokens=12,
            # Try several deterministic candidates instead of one greedy
            # completion; short UCI targets benefit substantially from this.
            num_beams=5,
            num_return_sequences=5,
            early_stopping=True,
            pad_token_id=tokenizer.pad_token_id,
            eos_token_id=tokenizer.eos_token_id,
        )
    generated_options = [
        tokenizer.decode(sequence[encoded["input_ids"].shape[1]:], skip_special_tokens=True).strip()
        for sequence in output_ids
    ]
    for generated_text in generated_options:
        predicted = find_legal_generated_move(board, generated_text)
        if predicted is not None:
            return AIResponse(
                predicted,
                "model",
                generated_text,
                f"Fine-tuned model predicted legal move `{predicted.uci()}`.",
            )

    legal_moves = list(board.legal_moves)
    if not legal_moves:
        raise ValueError("Cannot choose an AI move in a terminal position.")
    fallback = random.choice(legal_moves)
    return AIResponse(
        fallback,
        "fallback",
        " | ".join(option or "(empty)" for option in generated_options),
        "None of the model's five generated candidates was legal; selected a random legal fallback instead.",
    )
