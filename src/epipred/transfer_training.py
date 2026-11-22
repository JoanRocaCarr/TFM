"""Transfer-learning experiments for disease-specific country-week datasets."""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pandas as pd
import torch

from .config import ROOT, ensure_dirs, load_yaml
from .deep_training import fit_deep_model
from .evaluation import temporal_holdout_masks
from .features import make_xy


def run_transfer_experiments() -> dict[str, Any]:
    ensure_dirs()
    transfer_cfg = load_yaml("configs/transfer.yaml")
    target_cfg_default = load_yaml("configs/target.yaml")["target"]
    results: list[dict[str, Any]] = []
    skipped: list[dict[str, str]] = []

    for disease, disease_cfg in transfer_cfg.get("targets", {}).items():
        if not disease_cfg.get("enabled", True):
            continue
        dataset_path = ROOT / disease_cfg["dataset"]
        if not dataset_path.exists():
            skipped.append({"target": disease, "reason": f"No existeix {disease_cfg['dataset']}"})
            continue
        train_years = disease_cfg.get("train_years", [])
        test_years = disease_cfg.get("test_years", [])
        if not train_years or not test_years:
            skipped.append({"target": disease, "reason": "Cal configurar train_years i test_years amb anys presents al CSV."})
            continue

        raw = pd.read_csv(dataset_path, parse_dates=["week_start"])
        target_name = disease_cfg.get("target", target_cfg_default["name"])
        data, X, y, feature_names = make_xy(raw, target_name=target_name)
        data, X, y = data.reset_index(drop=True), X.reset_index(drop=True), y.reset_index(drop=True)
        train_mask, test_mask = temporal_holdout_masks(
            data, train_years, test_years,
            horizon_weeks=int(target_cfg_default.get("horizon_weeks", 4)),
        )
        if not train_mask.any() or not test_mask.any():
            skipped.append({"target": disease, "reason": "La separació temporal configurada no té mostres train i test."})
            continue

        for architecture in ("lstm", "transformer"):
            checkpoint_path = ROOT / transfer_cfg["source_checkpoints"][architecture]
            if not checkpoint_path.exists():
                skipped.append({"target": disease, "reason": f"Falta el checkpoint font {checkpoint_path.relative_to(ROOT)}"})
                continue
            try:
                checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
            except TypeError:  # pragma: no cover - old PyTorch
                checkpoint = torch.load(checkpoint_path, map_location="cpu")
            source_features = checkpoint.get("feature_names", [])
            if source_features != feature_names:
                skipped.append({
                    "target": f"{disease}/{architecture}",
                    "reason": "Els noms o l'ordre de predictors no coincideixen amb el domini font.",
                })
                continue
            initial_state = checkpoint["state_dict"]
            for strategy in transfer_cfg.get("strategies", ["scratch", "frozen_encoder", "full_finetuning"]):
                if strategy == "scratch":
                    state = None
                    mode = "scratch"
                else:
                    state = initial_state
                    mode = strategy
                prefix = f"transfer_{disease}_{architecture}_{mode}"
                fit = fit_deep_model(
                    data, X, y, feature_names,
                    model_name=architecture,
                    train_mask=train_mask,
                    test_mask=test_mask,
                    target_name=target_name,
                    output_prefix=prefix,
                    initial_state=state,
                    transfer_strategy=mode,
                    source_feature_names=source_features if state is not None else None,
                )
                results.append({
                    "target": disease,
                    "architecture": architecture,
                    "strategy": mode,
                    **fit["metrics"],
                    "best_epoch": fit["best_epoch"],
                })

    metrics_dir = ROOT / "results/metrics"
    metrics_dir.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(results).to_csv(metrics_dir / "transfer_metrics.csv", index=False)
    report = {"results": results, "skipped": skipped}
    (metrics_dir / "transfer_metrics.json").write_text(
        json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8",
    )
    return report
