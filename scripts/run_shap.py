"""Generate SHAP artefacts for the available tree and sequence models."""
import joblib
import pandas as pd
import torch

from epipred.config import ROOT, load_yaml
from epipred.deep_models import build_deep_model
from epipred.deep_training import _make_sequences
from epipred.features import make_xy
from epipred.interpretability import explain_deep_model, explain_tree_model


def main():
    data_path = ROOT / "data/processed/country_weekly.csv"
    if not data_path.exists():
        raise FileNotFoundError("Executa primer python scripts/build_dataset.py.")
    raw = pd.read_csv(data_path, parse_dates=["week_start"])
    data, X, y, _ = make_xy(raw)
    data, X = data.reset_index(drop=True), X.reset_index(drop=True)

    # Tree SHAP
    for name in ("random_forest", "xgboost"):
        path = ROOT / f"models/{name}.joblib"
        if path.exists():
            model = joblib.load(path)
            explain_tree_model(
                model, X, ROOT / f"results/figures/shap/{name}", model_name=name,
            )
            print(f"Tree SHAP generat per {name}.")
        else:
            print(f"S'omet {name}: encara no existeix {path.name}.")

    # Gradient SHAP for LSTM and Transformer; optional because it is more expensive.
    learning_cfg = load_yaml("configs/model.yaml").get("learning", {})
    for architecture in ("lstm", "transformer"):
        checkpoint_path = ROOT / f"models/deep_{architecture}.pt"
        prep_path = ROOT / f"models/deep_{architecture}_preprocessing.joblib"
        if not checkpoint_path.exists() or not prep_path.exists():
            print(f"S'omet SHAP profund per {architecture}: falta checkpoint o preprocessament.")
            continue
        checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
        prep = joblib.load(prep_path)
        feature_names = checkpoint["feature_names"]
        if feature_names != prep["feature_names"] or list(X.columns) != feature_names:
            print(f"S'omet SHAP profund per {architecture}: predictors desalineats.")
            continue
        transformed = prep["scaler"].transform(prep["imputer"].transform(X))
        seq_x, _, seq_meta = _make_sequences(
            data, transformed, feature_names,
            int(checkpoint["sequence_length"]), checkpoint["target_name"],
        )
        years = pd.to_datetime(seq_meta["week_start"]).dt.isocalendar().year.astype(int)
        background_idx = (years <= max(load_yaml("configs/model.yaml")["train_years"])).to_numpy()
        test_years = set(load_yaml("configs/model.yaml")["test_years"])
        explained_idx = years.isin(test_years).to_numpy()
        if not background_idx.any() or not explained_idx.any():
            print(f"S'omet SHAP profund per {architecture}: sense mostres train/test.")
            continue
        model = build_deep_model(
            architecture,
            n_features=transformed.shape[1],
            config=checkpoint["learning_config"],
            sequence_length=int(checkpoint["sequence_length"]),
        )
        model.load_state_dict(checkpoint["state_dict"], strict=True)
        model.eval()
        explain_deep_model(
            model,
            seq_x[background_idx][:50],
            seq_x[explained_idx][:200],
            feature_names,
            ROOT / f"results/figures/shap/{architecture}",
            model_name=architecture,
        )
        print(f"Gradient SHAP generat per {architecture}.")


if __name__ == "__main__":
    main()
