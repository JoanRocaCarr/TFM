import pytest

torch = pytest.importorskip("torch")

from epipred.deep_models import LSTMRegressor, TransformerRegressor


def test_lstm_forward_shape():
    model = LSTMRegressor(n_features=5, hidden=16, layers=1)
    result = model(torch.randn(4, 8, 5))
    assert result.shape == (4,)


def test_transformer_forward_and_attention_shape():
    model = TransformerRegressor(n_features=5, d_model=16, heads=4, layers=2, max_length=12)
    x = torch.randn(3, 8, 5)
    prediction = model(x)
    prediction_with_attention, attention = model(x, return_attention=True)
    assert prediction.shape == (3,)
    assert prediction_with_attention.shape == (3,)
    assert attention.shape == (3, 8, 8)


def test_sequence_builder_never_crosses_countries_or_missing_weeks():
    import numpy as np
    import pandas as pd
    from epipred.deep_training import _make_sequences

    dates = pd.to_datetime([
        "2020-01-06", "2020-01-13", "2020-01-27", "2020-02-03",
        "2020-01-06", "2020-01-13", "2020-01-27", "2020-02-03",
    ])
    frame = pd.DataFrame({
        "iso3": ["ESP"] * 4 + ["FRA"] * 4,
        "week_start": dates,
        "target": np.arange(8, dtype=float),
    })
    transformed = np.arange(8, dtype=float).reshape(-1, 1)
    sequences, targets, metadata = _make_sequences(frame, transformed, ["x"], 2, "target")
    assert sequences.shape == (4, 2, 1)
    assert targets.tolist() == [1.0, 3.0, 5.0, 7.0]
    assert metadata["iso3"].tolist() == ["ESP", "ESP", "FRA", "FRA"]
    assert sequences[:, :, 0].tolist() == [[0.0, 1.0], [2.0, 3.0], [4.0, 5.0], [6.0, 7.0]]
