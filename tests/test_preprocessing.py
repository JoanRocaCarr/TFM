import pandas as pd

from epipred.preprocessing import _aggregate_who, _create_target


def test_aggregate_who_preserves_missing_week_as_na():
    frame = pd.DataFrame({
        "iso3": ["ESP", "ESP", "ESP"],
        "week_start": pd.to_datetime(["2020-01-06", "2020-01-06", "2020-01-20"]),
        "country": ["Spain"] * 3,
        "who_region": ["EURO"] * 3,
        "new_cases": [2, 3, 7],
        "new_deaths": [1, 2, 4],
    })
    weekly = _aggregate_who(frame).sort_values("week_start").reset_index(drop=True)
    assert weekly["new_cases"].iloc[0] == 5
    assert pd.isna(weekly["new_cases"].iloc[1])
    assert weekly["new_cases"].iloc[2] == 7
    assert weekly["week"].tolist() == [2, 3, 4]


def test_future_death_target_uses_next_weeks_only_and_requires_complete_horizon():
    frame = pd.DataFrame({
        "iso3": ["ESP"] * 5,
        "new_deaths": [100, 1, 2, 3, 4],
        "population": [100000] * 5,
    })
    result = _create_target(frame, {
        "name": "future_deaths_per_100k_4w",
        "type": "regression",
        "horizon_weeks": 2,
        "population_column": "population",
    })
    assert result["future_deaths_per_100k_4w"].iloc[0] == 3
    assert result["future_deaths_per_100k_4w"].iloc[1] == 5
    assert pd.isna(result["future_deaths_per_100k_4w"].iloc[-1])


def test_world_bank_release_lag_avoids_same_year_values(tmp_path, monkeypatch):
    from epipred import preprocessing

    raw_dir = tmp_path / "data/raw/worldbank"
    raw_dir.mkdir(parents=True)
    pd.DataFrame({"iso3": ["ESP"], "year": [2020], "population": [47_000_000]}).to_csv(
        raw_dir / "population.csv", index=False,
    )
    monkeypatch.setattr(preprocessing, "ROOT", tmp_path)
    monkeypatch.setattr(
        preprocessing,
        "load_yaml",
        lambda _: {"world_bank": {"release_lag_years": 1}},
    )
    weekly = pd.DataFrame({"iso3": ["ESP", "ESP"], "year": [2020, 2021]})
    merged = preprocessing._merge_world_bank(weekly)
    assert pd.isna(merged.loc[0, "population"])
    assert merged.loc[1, "population"] == 47_000_000
