import pandas as pd

from epipred.features import make_xy


def test_target_config_exists():
    from epipred.config import load_yaml
    assert load_yaml("configs/target.yaml")["target"]["name"]


def test_make_xy_excludes_target_and_contemporary_counts():
    frame = pd.DataFrame({
        "iso3": ["ESP", "ESP"],
        "week_start": pd.to_datetime(["2020-01-06", "2020-01-13"]),
        "year": [2020, 2020], "week": [2, 3],
        "new_cases": [3, 4], "new_deaths": [1, 2],
        "new_cases_lag1": [None, 3], "new_deaths_lag1": [None, 1],
        "future_deaths_per_100k_4w": [0.5, 0.7],
    })
    _, X, y, features = make_xy(frame)
    assert "new_cases" not in features
    assert "new_deaths" not in features
    assert "future_deaths_per_100k_4w" not in features
    assert "new_deaths_lag1" in features
    assert len(X) == len(y) == 2
