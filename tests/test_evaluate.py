from evaluate import summarize_predictions


def test_evaluation_metrics_do_not_count_fallbacks_as_model_predictions():
    predictions = [
        {"source": "model", "predicted_move": "e2e4", "target_move": "e2e4"},
        {"source": "model", "predicted_move": "d2d4", "target_move": "c2c4"},
        {"source": "fallback", "predicted_move": None, "target_move": "g1f3"},
    ]

    metrics = summarize_predictions(predictions)

    assert metrics["model_legal_move_rate"] == 2 / 3
    assert metrics["fallback_rate"] == 1 / 3
    assert metrics["exact_match_accuracy"] == 1 / 3
    assert metrics["exact_match_accuracy_on_model_moves"] == 1 / 2
