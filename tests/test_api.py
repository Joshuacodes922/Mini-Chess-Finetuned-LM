from pathlib import Path

import chess
import pytest
from fastapi.testclient import TestClient
from pydantic import ValidationError

import api
from src.model_player import AIResponse


@pytest.mark.parametrize(
    ("model_id", "directory"),
    [
        ("distilgpt2", Path("models/chesslm-distilgpt2")),
        ("distilgpt2-matched", Path("models/chesslm-distilgpt2-matched")),
        ("qwen2.5-1.5b-qlora", Path("models/chesslm-qwen2.5-1.5b-qlora")),
    ],
)
def test_model_id_loads_its_allowlisted_adapter(monkeypatch, model_id, directory):
    loaded_directories = []
    monkeypatch.setattr(
        api,
        "load_fine_tuned_model",
        lambda model_dir: loaded_directories.append(Path(model_dir)) or ("model", "tokenizer", "cpu"),
    )
    api.chesslm.cache_clear()
    try:
        assert api.chesslm(model_id) == ("model", "tokenizer", "cpu")
        assert loaded_directories == [directory]
        assert api.chesslm.cache_info().maxsize == 1
    finally:
        api.chesslm.cache_clear()


def test_move_request_rejects_unregistered_model_id():
    with pytest.raises(ValidationError):
        api.MoveRequest(fen="start", model_id="../outside-model")


def test_ai_move_passes_selected_model_id_to_loader(monkeypatch):
    loaded_ids = []
    board = chess.Board()
    board.push_uci("e2e4")
    monkeypatch.setattr(
        api,
        "chesslm",
        lambda model_id: loaded_ids.append(model_id) or ("model", "tokenizer", "cpu"),
    )
    monkeypatch.setattr(
        api,
        "model_or_fallback_move",
        lambda *_: AIResponse(chess.Move.from_uci("e7e5"), "model", "e7e5", "Predicted e7e5."),
    )

    response = api.ai_move(api.MoveRequest(fen=board.fen(), model_id="qwen2.5-1.5b-qlora"))

    assert loaded_ids == ["qwen2.5-1.5b-qlora"]
    assert response.model_id == "qwen2.5-1.5b-qlora"
    assert response.move == "e7e5"


def test_qwen_3_epoch_adapter_is_the_default():
    qwen = next(model for model in api.MODEL_CATALOG if model["id"] == "qwen2.5-1.5b-qlora")

    assert api.MODEL_DIR == Path("models/chesslm-qwen2.5-1.5b-qlora")
    assert qwen["description"] == "QLoRA · 3 epochs"


def test_available_models_requires_adapter_config_and_weights(monkeypatch, tmp_path):
    incomplete_dir = tmp_path / "incomplete"
    incomplete_dir.mkdir()
    complete_dir = tmp_path / "complete"
    complete_dir.mkdir()
    (complete_dir / "adapter_config.json").touch()
    (complete_dir / "adapter_model.safetensors").touch()
    monkeypatch.setattr(
        api,
        "MODEL_CATALOG",
        (
            {"id": "incomplete", "name": "Incomplete", "description": "", "directory": incomplete_dir},
            {"id": "complete", "name": "Complete", "description": "", "directory": complete_dir},
        ),
    )

    models = api.available_models()

    assert [model["available"] for model in models] == [False, True]
    assert all("directory" not in model for model in models)


@pytest.mark.parametrize("origin", ["http://localhost:5174", "http://127.0.0.1:5180"])
def test_cors_allows_vite_fallback_ports(origin):
    client = TestClient(api.app)
    response = client.get("/api/models", headers={"Origin": origin})
    preflight = client.options(
        "/api/ai-move",
        headers={
            "Origin": origin,
            "Access-Control-Request-Method": "POST",
            "Access-Control-Request-Headers": "content-type",
        },
    )

    assert response.headers["access-control-allow-origin"] == origin
    assert preflight.status_code == 200
    assert preflight.headers["access-control-allow-origin"] == origin


def test_cors_does_not_allow_remote_origins():
    response = TestClient(api.app).get(
        "/api/models",
        headers={"Origin": "https://example.com"},
    )

    assert "access-control-allow-origin" not in response.headers
