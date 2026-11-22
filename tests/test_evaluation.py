import numpy as np
import pandas as pd

from epipred.evaluation import (
    bootstrap_ci, loro_splits, regression_metrics,
    temporal_cv_splits, temporal_holdout_masks,
)


def test_perfect_regression_metrics():
    metrics = regression_metrics([1, 2, 3], [1, 2, 3])
    assert metrics["rmse"] == 0
    assert metrics["mae"] == 0
    assert metrics["r2"] == 1
    assert metrics["n"] == 3


def test_bootstrap_bounds_and_cluster_resampling():
    ci = bootstrap_ci([1, 2, 3, 4], [1, 2, 2, 4], repetitions=50, seed=7,
                      groups=["A", "A", "B", "B"])
    assert ci["rmse"][0] <= ci["rmse"][1]
    assert ci["mae"][0] <= ci["mae"][1]


def test_temporal_holdout_purges_label_horizon():
    dates = pd.date_range("2020-01-06", "2024-12-30", freq="W-MON")
    frame = pd.DataFrame({"week_start": dates, "year": dates.isocalendar().year.astype(int)})
    train, test = temporal_holdout_masks(frame, [2020, 2021, 2022], [2023, 2024], horizon_weeks=4)
    first_test = frame.loc[test, "week_start"].min()
    last_train = frame.loc[train, "week_start"].max()
    assert (first_test - last_train).days > 28
    assert test.any() and train.any()


def test_temporal_cv_splits_do_not_share_week_and_have_purge_gap():
    dates = pd.date_range("2020-01-06", periods=120, freq="W-MON")
    frame = pd.DataFrame({"week_start": dates})
    splits = temporal_cv_splits(frame, n_splits=4, horizon_weeks=4)
    assert len(splits) == 4
    for train_idx, valid_idx in splits:
        assert frame.loc[train_idx, "week_start"].max() + pd.Timedelta(weeks=4) < frame.loc[valid_idx, "week_start"].min()


def test_loro_uses_each_available_region_once():
    frame = pd.DataFrame({"who_region": ["AFRO", "AFRO", "EURO", "EURO", "WPRO"]})
    folds = list(loro_splits(frame))
    assert {fold[0] for fold in folds} == {"AFRO", "EURO", "WPRO"}
    for region, train, test in folds:
        assert (frame.iloc[test]["who_region"] == region).all()
        assert (frame.iloc[train]["who_region"] != region).all()
