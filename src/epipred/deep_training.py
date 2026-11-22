"""Leakage-aware sequence construction and PyTorch experiment runner."""
from __future__ import annotations

import json
import random
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
import torch
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

from .config import ROOT, ensure_dirs, load_yaml
from .deep_models import build_deep_model
from .evaluation import loro_splits, regression_metrics, temporal_holdout_masks
from .features import make_xy
from .transfer import adapt_encoder


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    try:
        torch.use_deterministic_algorithms(True, warn_only=True)
    except AttributeError:  # pragma: no cover - older torch
        pass


def _device(config: dict) -> torch.device:
    requested = str(config.get("device", "auto")).lower()
    if requested == "auto":
        requested = "cuda" if torch.cuda.is_available() else "cpu"
    if requested.startswith("cuda") and not torch.cuda.is_available():
        raise RuntimeError("S'ha sol·licitat CUDA però PyTorch no detecta cap GPU disponible.")
    return torch.device(requested)


def _make_sequences(data: pd.DataFrame, transformed: np.ndarray, feature_names: list[str],
                    sequence_length: int, target_name: str):
    """Create country-bounded windows and keep only uninterrupted weekly sequences."""
    frame = data[["iso3", "week_start", target_name]].copy()
    frame["_row"] = np.arange(len(frame))
    values: list[np.ndarray] = []
    targets: list[float] = []
    metadata: list[dict[str, Any]] = []
    for iso3, group in frame.groupby("iso3", sort=False):
        group = group.sort_values("week_start")
        row_ids = group["_row"].to_numpy(dtype=int)
        dates = pd.to_datetime(group["week_start"]).to_numpy()
        ys = pd.to_numeric(group[target_name], errors="coerce").to_numpy(dtype=float)
        for end in range(sequence_length - 1, len(group)):
            start = end - sequence_length + 1
            window_dates = dates[start:end + 1]
            if not np.all(np.diff(window_dates).astype("timedelta64[D]") == np.timedelta64(7, "D")):
                continue
            target = ys[end]
            if not np.isfinite(target):
                continue
            selected_rows = row_ids[start:end + 1]
            values.append(transformed[selected_rows])
            targets.append(float(target))
            metadata.append({
                "iso3": iso3,
                "week_start": pd.Timestamp(dates[end]),
                "row_index": int(row_ids[end]),
            })
    if not values:
        raise ValueError("No s'han pogut generar seqüències. Redueix sequence_length o revisa la continuïtat setmanal.")
    return np.stack(values), np.asarray(targets, dtype=np.float32), pd.DataFrame(metadata)


def _make_model(name: str, n_features: int, learning_cfg: dict, sequence_length: int):
    return build_deep_model(name, n_features, learning_cfg, sequence_length)


def _fit_model(
    model,
    train_x: np.ndarray,
    train_y: np.ndarray,
    valid_x: np.ndarray,
    valid_y: np.ndarray,
    learning_cfg: dict,
    device: torch.device,
):
    batch_size = int(learning_cfg.get("batch_size", 64))
    epochs = int(learning_cfg.get("epochs", 30))
    patience = int(learning_cfg.get("patience", 6))
    learning_rate = float(learning_cfg.get("learning_rate", 0.001))
    weight_decay = float(learning_cfg.get("weight_decay", 1e-5))
    workers = int(learning_cfg.get("num_workers", 0))

    train_dataset = TensorDataset(
        torch.tensor(train_x, dtype=torch.float32),
        torch.tensor(train_y, dtype=torch.float32),
    )
    generator = torch.Generator().manual_seed(int(learning_cfg.get("random_state", 42)))
    loader = DataLoader(
        train_dataset, batch_size=batch_size, shuffle=True,
        num_workers=workers, generator=generator,
    )
    valid_inputs = torch.tensor(valid_x, dtype=torch.float32, device=device)
    valid_targets = torch.tensor(valid_y, dtype=torch.float32, device=device)
    optimizer = torch.optim.AdamW(
        [parameter for parameter in model.parameters() if parameter.requires_grad],
        lr=learning_rate,
        weight_decay=weight_decay,
    )
    loss_function = nn.MSELoss()
    history = []
    best_loss = float("inf")
    best_state = None
    best_epoch = 0
    stale_epochs = 0

    for epoch in range(1, epochs + 1):
        model.train()
        running = []
        for batch_x, batch_y in loader:
            batch_x, batch_y = batch_x.to(device), batch_y.to(device)
            optimizer.zero_grad(set_to_none=True)
            prediction = model(batch_x)
            loss = loss_function(prediction, batch_y)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()
            running.append(float(loss.detach().cpu()))

        model.eval()
        with torch.no_grad():
            valid_prediction = model(valid_inputs)
            valid_loss = float(loss_function(valid_prediction, valid_targets).cpu())
        train_loss = float(np.mean(running)) if running else float("nan")
        history.append({"epoch": epoch, "train_loss": train_loss, "validation_loss": valid_loss})

        if valid_loss < best_loss - float(learning_cfg.get("min_delta", 1e-6)):
            best_loss = valid_loss
            best_epoch = epoch
            best_state = {key: value.detach().cpu().clone() for key, value in model.state_dict().items()}
            stale_epochs = 0
        else:
            stale_epochs += 1
            if stale_epochs >= patience:
                break

    if best_state is not None:
        model.load_state_dict(best_state)
    return model, history, best_epoch


def fit_deep_model(
    data: pd.DataFrame,
    X: pd.DataFrame,
    y: pd.Series,
    feature_names: list[str],
    *,
    model_name: str,
    train_mask: np.ndarray,
    test_mask: np.ndarray,
    target_name: str,
    output_prefix: str,
    initial_state: dict | None = None,
    transfer_strategy: str = "scratch",
    source_feature_names: list[str] | None = None,
    save_artifacts: bool = True,
):
    """Fit one LSTM/Transformer on temporally separated sequences.

    Validation is the final portion of the training period. A purge gap of the
    target horizon is imposed between the fit and validation windows, mirroring
    the external temporal holdout.
    """
    cfg = load_yaml("configs/model.yaml")
    learning_cfg = {**cfg.get("learning", {}), "random_state": int(cfg.get("random_state", 42))}
    target_cfg = load_yaml("configs/target.yaml")["target"]
    horizon = int(target_cfg.get("horizon_weeks", 4))
    sequence_length = int(learning_cfg.get("sequence_length", 8))
    seed = int(cfg.get("random_state", 42))
    set_seed(seed)
    device = _device(learning_cfg)

    train_mask = np.asarray(train_mask, dtype=bool)
    test_mask = np.asarray(test_mask, dtype=bool)
    if train_mask.sum() < sequence_length + horizon or not test_mask.any():
        raise ValueError("Mostres insuficients per crear seqüències train/test.")

    # Determine the inner temporal validation boundary before fitting any transform.
    # Imputation/scaling must not inspect validation covariates: fit only on rows
    # whose target week is safely before the purge boundary.
    training_dates = np.array(sorted(pd.to_datetime(data.loc[train_mask, "week_start"]).dropna().unique()))
    if len(training_dates) < 3:
        raise ValueError("No hi ha prou dates de training per separar entrenament i validació.")
    valid_position = min(max(int(np.floor(len(training_dates) * 0.8)), 1), len(training_dates) - 1)
    valid_start = pd.Timestamp(training_dates[valid_position])
    train_cutoff = valid_start - pd.Timedelta(weeks=horizon)
    row_dates = pd.to_datetime(data["week_start"])
    fit_row_mask = train_mask & (row_dates < train_cutoff).to_numpy()
    if fit_row_mask.sum() < sequence_length:
        raise ValueError("Mostres insuficients per ajustar el preprocessament abans de la validació.")

    imputer = SimpleImputer(strategy="median", keep_empty_features=True)
    scaler = StandardScaler()
    imputed_train = imputer.fit_transform(X.loc[fit_row_mask])
    scaler.fit(imputed_train)
    transformed = scaler.transform(imputer.transform(X))

    seq_x, seq_y, seq_meta = _make_sequences(
        data.reset_index(drop=True), transformed, feature_names,
        sequence_length, target_name,
    )
    sample_dates = pd.to_datetime(seq_meta["week_start"])
    row_indices = seq_meta["row_index"].to_numpy(dtype=int)
    train_samples = train_mask[row_indices]
    test_samples = test_mask[row_indices]
    fit_samples = train_samples & (sample_dates < train_cutoff).to_numpy()
    valid_samples = train_samples & (sample_dates >= valid_start).to_numpy()

    if not fit_samples.any() or not valid_samples.any() or not test_samples.any():
        raise ValueError(
            "No hi ha seqüències suficients després del purge temporal. "
            "Revisa train_years, test_years i sequence_length."
        )

    model = _make_model(model_name, transformed.shape[1], learning_cfg, sequence_length)
    if initial_state is not None:
        if source_feature_names is not None and source_feature_names != feature_names:
            raise ValueError(
                "Transfer learning bloquejat: les característiques (noms/ordre) del domini font "
                "i objectiu no coincideixen. Harmonitza-les abans de transferir pesos."
            )
        source_model = _make_model(model_name, transformed.shape[1], learning_cfg, sequence_length)
        source_model.load_state_dict(initial_state, strict=True)
        model = adapt_encoder(source_model, model, strategy=transfer_strategy)
    elif transfer_strategy != "scratch":
        raise ValueError("transfer_strategy ha de ser scratch si no es proporcionen pesos font.")

    model = model.to(device)
    target_scaler = StandardScaler()
    scaled_train_y = target_scaler.fit_transform(seq_y[fit_samples].reshape(-1, 1)).ravel()
    scaled_valid_y = target_scaler.transform(seq_y[valid_samples].reshape(-1, 1)).ravel()
    model, history, best_epoch = _fit_model(
        model,
        seq_x[fit_samples], scaled_train_y,
        seq_x[valid_samples], scaled_valid_y,
        learning_cfg, device,
    )
    model.eval()
    with torch.no_grad():
        test_tensor = torch.tensor(seq_x[test_samples], dtype=torch.float32, device=device)
        scaled_predictions = model(test_tensor).detach().cpu().numpy()
        predictions = target_scaler.inverse_transform(scaled_predictions.reshape(-1, 1)).ravel()
        if model_name == "transformer":
            _, attention = model(test_tensor[:1], return_attention=True)
            attention_array = attention[0].detach().cpu().numpy() if attention is not None else None
        else:
            attention_array = None

    test_y = seq_y[test_samples]
    metrics = regression_metrics(test_y, predictions)
    test_meta = seq_meta.loc[test_samples].reset_index(drop=True)
    prediction_frame = test_meta.copy()
    prediction_frame["y_true"] = test_y
    prediction_frame["y_pred"] = predictions
    history_frame = pd.DataFrame(history)

    artifacts = {
        "model": model,
        "history": history_frame,
        "predictions": prediction_frame,
        "metrics": metrics,
        "best_epoch": best_epoch,
        "imputer": imputer,
        "scaler": scaler,
        "target_scaler": target_scaler,
        "attention": attention_array,
        "feature_names": feature_names,
        "architecture": model_name,
        "sequence_length": sequence_length,
    }
    if save_artifacts:
        metrics_dir = ROOT / "results/metrics"
        metrics_dir.mkdir(parents=True, exist_ok=True)
        model_dir = ROOT / "models"
        model_dir.mkdir(parents=True, exist_ok=True)
        history_frame.to_csv(metrics_dir / f"{output_prefix}_history.csv", index=False)
        prediction_frame.to_csv(metrics_dir / f"{output_prefix}_predictions.csv", index=False)
        joblib.dump(
            {"imputer": imputer, "scaler": scaler, "target_scaler": target_scaler,
             "feature_names": feature_names},
            model_dir / f"{output_prefix}_preprocessing.joblib",
        )
        torch.save({
            "state_dict": {key: value.detach().cpu() for key, value in model.state_dict().items()},
            "architecture": model_name,
            "n_features": len(feature_names),
            "transformed_features": int(transformed.shape[1]),
            "feature_names": feature_names,
            "sequence_length": sequence_length,
            "learning_config": learning_cfg,
            "target_name": target_name,
        }, model_dir / f"{output_prefix}.pt")
        if attention_array is not None:
            pd.DataFrame(attention_array).to_csv(metrics_dir / f"{output_prefix}_attention.csv", index=False)
    return artifacts


def run_deep_experiments(*, run_loro: bool = False) -> dict[str, Any]:
    """Train LSTM and Transformer temporal models; optionally run geographical LORO."""
    ensure_dirs()
    cfg = load_yaml("configs/model.yaml")
    target_cfg = load_yaml("configs/target.yaml")["target"]
    dataset_path = ROOT / "data/processed/country_weekly.csv"
    if not dataset_path.exists():
        raise FileNotFoundError("Executa primer python scripts/build_dataset.py.")
    raw = pd.read_csv(dataset_path, parse_dates=["week_start"])
    data, X, y, feature_names = make_xy(raw)
    data, X, y = data.reset_index(drop=True), X.reset_index(drop=True), y.reset_index(drop=True)
    train_mask, test_mask = temporal_holdout_masks(
        data, cfg["train_years"], cfg["test_years"],
        horizon_weeks=int(target_cfg.get("horizon_weeks", 4)),
    )
    output_rows = []
    summaries = {}
    for model_name in ("lstm", "transformer"):
        result = fit_deep_model(
            data, X, y, feature_names,
            model_name=model_name,
            train_mask=train_mask,
            test_mask=test_mask,
            target_name=target_cfg["name"],
            output_prefix=f"deep_{model_name}",
        )
        row = {"model": model_name, "protocol": "temporal_holdout", **result["metrics"],
               "best_epoch": result["best_epoch"]}
        output_rows.append(row)
        summaries[model_name] = row
        if run_loro:
            for region, region_train, region_test in loro_splits(
                data, train_mask=train_mask, test_mask=test_mask,
            ):
                region_result = fit_deep_model(
                    data, X, y, feature_names,
                    model_name=model_name,
                    train_mask=np.isin(np.arange(len(data)), region_train),
                    test_mask=np.isin(np.arange(len(data)), region_test),
                    target_name=target_cfg["name"],
                    output_prefix=f"deep_{model_name}_loro_{region.lower()}",
                )
                output_rows.append({
                    "model": model_name, "protocol": "loro", "held_out_region": region,
                    **region_result["metrics"], "best_epoch": region_result["best_epoch"],
                })
    frame = pd.DataFrame(output_rows)
    frame.to_csv(ROOT / "results/metrics/deep_metrics.csv", index=False)
    (ROOT / "results/metrics/deep_metrics.json").write_text(
        json.dumps(summaries, indent=2, ensure_ascii=False, default=str), encoding="utf-8",
    )
    return {"summary": summaries, "all_metrics": output_rows}
