"""Export empirical PGFPlots snippets consumed by the TFM's TeX source.

The script never generates synthetic observations. A fragment is written only
when its corresponding real experiment artefact exists and contains usable data.
"""
from __future__ import annotations

import re
from pathlib import Path

import numpy as np
import pandas as pd

from epipred.config import ROOT, ensure_dirs, load_yaml

OUT = ROOT / "results/figures/tikz"


def tex_escape(value) -> str:
    text = str(value)
    for old, new in (("\\", r"\textbackslash{}"), ("&", r"\&"), ("%", r"\%"),
                     ("$", r"\$"), ("#", r"\#"), ("_", r"\_"),
                     ("{", r"\{"), ("}", r"\}")):
        text = text.replace(old, new)
    return text


def number(value) -> str:
    if not np.isfinite(float(value)):
        return "0"
    return f"{float(value):.6g}"


def write(name: str, body: str) -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / f"{name}.tex").write_text(body.strip() + "\n", encoding="utf-8")


def axis(body: str, *, width="0.92\\textwidth", height="6.0cm", options="") -> str:
    return rf"""\begin{{tikzpicture}}
\begin{{axis}}[
  width={width}, height={height},
  grid=both, major grid style={{gray!30}}, minor grid style={{gray!12}},
  tick label style={{font=\small}}, label style={{font=\small}},
  legend style={{font=\small, at={{(0.5,-0.22)}}, anchor=north, legend columns=2}},
  {options}
]
{body}
\end{{axis}}
\end{{tikzpicture}}"""


def read_csv(relative: str) -> pd.DataFrame | None:
    path = ROOT / relative
    if not path.exists():
        return None
    try:
        frame = pd.read_csv(path)
    except Exception:
        return None
    return frame if not frame.empty else None


def plot_predictions(model_name: str, label: str) -> None:
    frame = read_csv("results/metrics/baseline_predictions.csv")
    if frame is None:
        return
    frame = frame[(frame["model"] == model_name) & (frame["protocol"] == "temporal_holdout")].copy()
    if frame.empty or not {"y_true", "y_pred", "week_start", "iso3"}.issubset(frame.columns):
        return
    configured_country = load_yaml("configs/figures.yaml").get("example_country_iso3")
    if configured_country and (frame["iso3"] == configured_country).any():
        selected_country = configured_country
    else:
        selected_country = frame["iso3"].value_counts().index[0]
    frame = frame[frame["iso3"] == selected_country].copy()
    frame["week_start"] = pd.to_datetime(frame["week_start"], errors="coerce")
    frame = frame.dropna(subset=["week_start", "y_true", "y_pred"]).sort_values("week_start").tail(52)
    if frame.empty:
        return
    coordinates_true = " ".join(f"({i},{number(v)})" for i, v in enumerate(frame["y_true"]))
    coordinates_pred = " ".join(f"({i},{number(v)})" for i, v in enumerate(frame["y_pred"]))
    body = rf"""\addplot+[thick, mark=none] coordinates {{{coordinates_true}}};
\addlegendentry{{Observat}}
\addplot+[thick, dashed, mark=none] coordinates {{{coordinates_pred}}};
\addlegendentry{{Predicció}}
\node[anchor=north east, font=\scriptsize] at (rel axis cs:0.99,0.99) {{{tex_escape(selected_country)}}};"""
    write(label, axis(body, options=r"xlabel={Setmanes del període de test}, ylabel={Morts futures per 100.000 habitants}"))


def plot_importance(relative: str, label: str) -> None:
    frame = read_csv(relative)
    if frame is None or not {"feature", "importance"}.issubset(frame.columns):
        return
    frame = frame.sort_values("importance", ascending=True).tail(10)
    labels = [tex_escape(value) for value in frame["feature"]]
    coordinates = " ".join(f"({number(value)},{i})" for i, value in enumerate(frame["importance"]))
    yticks = ",".join(str(i) for i in range(len(labels)))
    ylabels = ",".join("{" + label + "}" for label in labels)
    body = rf"\addplot+[xbar, fill=blue!55, draw=blue!70] coordinates {{{coordinates}}};"
    write(label, axis(body, height="6.8cm", options=rf"xlabel={{Importància del model}}, ytick={{{yticks}}}, yticklabels={{{ylabels}}}, y dir=reverse, yticklabel style={{font=\scriptsize, align=right}}, enlarge y limits=0.08"))


def _protocol_summary(frame: pd.DataFrame, models: list[str]) -> pd.DataFrame:
    subset = frame[frame["model"].isin(models)].copy()
    if subset.empty:
        return subset
    return subset.groupby(["protocol", "model"], as_index=False)["rmse"].mean()


def plot_protocol_comparison(frame: pd.DataFrame, models: list[str], label: str) -> None:
    if frame.empty:
        return
    summary = _protocol_summary(frame, models)
    protocols = [protocol for protocol in ("temporal_holdout", "temporal_cv", "loro")
                 if protocol in set(summary["protocol"])]
    if not protocols:
        return
    model_names = [model for model in models if model in set(summary["model"])]
    body_parts = []
    for model in model_names:
        coords = []
        for index, protocol in enumerate(protocols):
            val = summary.loc[(summary.model == model) & (summary.protocol == protocol), "rmse"]
            if len(val):
                coords.append(f"({index},{number(val.iloc[0])})")
        body_parts += [rf"\addplot+[ybar, bar width=8pt] coordinates {{{' '.join(coords)}}};",
                       rf"\addlegendentry{{{tex_escape(model)}}}"]
    xlabels = ["Holdout", "CV temporal", "LORO"]
    body = "\n".join(body_parts)
    x_positions = ",".join(str(i) for i in range(len(protocols)))
    labels = ",".join("{" + xlabels[("temporal_holdout", "temporal_cv", "loro").index(p)] + "}" for p in protocols)
    ticks = ",".join(str(i) for i in range(len(protocols)))
    write(label, axis(body, options=rf"ybar, bar width=8pt, ymin=0, ylabel={{RMSE}}, xtick={{{ticks}}}, xticklabels={{{labels}}}, enlarge x limits=0.25"))


def plot_learning_curve(relative: str, label: str) -> None:
    frame = read_csv(relative)
    if frame is None or not {"epoch", "train_loss", "validation_loss"}.issubset(frame.columns):
        return
    train = " ".join(f"({int(row.epoch)},{number(row.train_loss)})" for row in frame.itertuples())
    valid = " ".join(f"({int(row.epoch)},{number(row.validation_loss)})" for row in frame.itertuples())
    body = rf"""\addplot+[thick, mark=none] coordinates {{{train}}};
\addlegendentry{{Entrenament}}
\addplot+[thick, dashed, mark=none] coordinates {{{valid}}};
\addlegendentry{{Validació}}"""
    write(label, axis(body, options=r"xlabel={Època}, ylabel={MSE de validació (objectiu estandarditzat)}"))


def plot_attention(label: str) -> None:
    frame = read_csv("results/metrics/deep_transformer_attention.csv")
    if frame is None:
        return
    matrix = frame.to_numpy(dtype=float)
    if matrix.ndim != 2 or matrix.shape[0] != matrix.shape[1]:
        return
    commands = []
    for row in range(matrix.shape[0]):
        for col in range(matrix.shape[1]):
            value = float(np.clip(matrix[row, col], 0.0, 1.0))
            tint = int(round(value * 85))
            commands.append(rf"\fill[blue!{tint}] ({col},{matrix.shape[0]-row-1}) rectangle ++(1,1);")
    n = matrix.shape[0]
    body = rf"""\begin{{tikzpicture}}[x=0.48cm,y=0.48cm]
{chr(10).join(commands)}
\draw[step=1, white, thin] (0,0) grid ({n},{n});
\draw[->] (0,0) -- ({n+0.3},0) node[right] {{Posició clau}};
\draw[->] (0,0) -- (0,{n+0.3}) node[above] {{Posició consulta}};
\node[font=\scriptsize, below] at ({n/2},-0.6) {{Índex dins de la finestra temporal}};
\end{{tikzpicture}}"""
    write(label, body)


def plot_transfer_target(relative_name: str, label: str) -> None:
    frame = read_csv("results/metrics/transfer_metrics.csv")
    if frame is None or not {"target", "architecture", "strategy", "rmse"}.issubset(frame.columns):
        return
    frame = frame[frame["target"] == relative_name]
    if frame.empty:
        return
    strategies = [s for s in ("scratch", "frozen_encoder", "full_finetuning") if s in set(frame.strategy)]
    architectures = [a for a in ("lstm", "transformer") if a in set(frame.architecture)]
    if not strategies or not architectures:
        return
    body_parts = []
    for architecture in architectures:
        coords = []
        for index, strategy in enumerate(strategies):
            values = frame.loc[(frame.architecture == architecture) & (frame.strategy == strategy), "rmse"]
            if len(values):
                coords.append(f"({index},{number(values.mean())})")
        body_parts += [rf"\addplot+[ybar, bar width=8pt] coordinates {{{' '.join(coords)}}};",
                       rf"\addlegendentry{{{tex_escape(architecture)}}}"]
    ticks = ",".join(str(i) for i in range(len(strategies)))
    labels = ",".join("{" + tex_escape(s) + "}" for s in strategies)
    write(label, axis("\n".join(body_parts), options=rf"ybar, bar width=8pt, ylabel={{RMSE}}, xtick={{{ticks}}}, xticklabels={{{labels}}}, enlarge x limits=0.25"))


def plot_transfer_comparison(label: str) -> None:
    frame = read_csv("results/metrics/transfer_metrics.csv")
    if frame is None or not {"target", "architecture", "strategy", "rmse"}.issubset(frame.columns):
        return
    base = frame[frame.strategy == "scratch"][["target", "architecture", "rmse"]].rename(columns={"rmse": "scratch_rmse"})
    merged = frame.merge(base, on=["target", "architecture"], how="inner")
    merged = merged[merged.strategy != "scratch"].copy()
    if merged.empty:
        return
    merged["improvement"] = (merged["scratch_rmse"] - merged["rmse"]) / merged["scratch_rmse"].replace(0, np.nan) * 100
    diseases = list(merged["target"].drop_duplicates())
    body_parts = []
    for strategy in ("frozen_encoder", "full_finetuning"):
        values = []
        for index, disease in enumerate(diseases):
            item = merged.loc[merged.target.eq(disease) & merged.strategy.eq(strategy), "improvement"]
            if len(item):
                values.append(f"({index},{number(item.mean())})")
        body_parts += [rf"\addplot+[ybar, bar width=8pt] coordinates {{{' '.join(values)}}};",
                       rf"\addlegendentry{{{tex_escape(strategy)}}}"]
    ticks = ",".join(str(i) for i in range(len(diseases)))
    labels = ",".join("{" + tex_escape(d) + "}" for d in diseases)
    write(label, axis("\n".join(body_parts), options=rf"ybar, bar width=8pt, ylabel={{Millora relativa de RMSE (\%)}}, xtick={{{ticks}}}, xticklabels={{{labels}}}, enlarge x limits=0.25"))


def plot_shap_importance(relative: str, label: str) -> None:
    frame = read_csv(relative)
    if frame is None or not {"feature", "mean_abs_shap"}.issubset(frame.columns):
        return
    frame = frame.sort_values("mean_abs_shap", ascending=True).tail(12)
    coords = " ".join(f"({number(row.mean_abs_shap)},{i})" for i, row in enumerate(frame.itertuples()))
    ticks = ",".join(str(i) for i in range(len(frame)))
    labels = ",".join("{" + tex_escape(name) + "}" for name in frame.feature)
    body = rf"\addplot+[xbar, fill=teal!55, draw=teal!70] coordinates {{{coords}}};"
    write(label, axis(body, height="7cm", options=rf"xlabel={{Mitjana del valor absolut de SHAP}}, ytick={{{ticks}}}, yticklabels={{{labels}}}, y dir=reverse, yticklabel style={{font=\scriptsize, align=right}}, enlarge y limits=0.08"))


def plot_shap_comparison(label: str) -> None:
    models = ("xgboost", "random_forest", "lstm", "transformer")
    frames = []
    for model in models:
        path = f"results/figures/shap/{model}/{model}_importance.csv"
        frame = read_csv(path)
        if frame is not None and {"feature", "mean_abs_shap"}.issubset(frame.columns):
            frame = frame[["feature", "mean_abs_shap"]].copy()
            frame["model"] = model
            frames.append(frame)
    if len(frames) < 2:
        return
    combined = pd.concat(frames, ignore_index=True)
    top_features = (combined.groupby("feature")["mean_abs_shap"].mean()
                    .sort_values(ascending=False).head(8).index.tolist())
    body_parts = []
    for model in models:
        sub = combined[combined.model.eq(model)]
        coords = []
        for index, feature in enumerate(top_features):
            row = sub.loc[sub.feature.eq(feature), "mean_abs_shap"]
            if len(row):
                coords.append(f"({index},{number(row.iloc[0])})")
        if coords:
            body_parts += [rf"\addplot+[mark=*] coordinates {{{' '.join(coords)}}};",
                           rf"\addlegendentry{{{tex_escape(model)}}}"]
    body = "\n".join(body_parts)
    ticks = ",".join(str(i) for i in range(len(top_features)))
    labels = ",".join("{" + tex_escape(feature) + "}" for feature in top_features)
    write(label, axis(body, height="7cm", options=rf"xlabel={{Mitjana del valor absolut de SHAP}}, ytick={{{ticks}}}, yticklabels={{{labels}}}, y dir=reverse, yticklabel style={{font=\scriptsize}}"))


def plot_shap_dependence(feature: str, label: str) -> None:
    frame = read_csv("results/figures/shap/xgboost/xgboost_dependence_data.csv")
    if frame is None:
        frame = read_csv("results/figures/shap/xgboost/xgboost_transformed_features.csv")
        shap_values = read_csv("results/figures/shap/xgboost/xgboost_shap_values.csv")
        if frame is None or shap_values is None:
            return
        if feature not in frame or feature not in shap_values:
            return
        frame = pd.DataFrame({"x": frame[feature], "shap": shap_values[feature]})
    else:
        xcol, shapcol = f"value__{feature}", f"shap__{feature}"
        if xcol not in frame or shapcol not in frame:
            return
        frame = frame[[xcol, shapcol]].rename(columns={xcol: "x", shapcol: "shap"})
    frame = frame.replace([np.inf, -np.inf], np.nan).dropna().head(500)
    if frame.empty:
        return
    coords = " ".join(f"({number(x)},{number(y)})" for x, y in zip(frame.x, frame.shap))
    body = rf"\addplot+[only marks, mark=*, mark size=1.2pt, opacity=0.55] coordinates {{{coords}}};"
    write(label, axis(body, options=rf"xlabel={{{tex_escape(feature)}}}, ylabel={{Contribució SHAP agregada}}"))


def plot_shap_force(high: bool, label: str) -> None:
    base = ROOT / "results/figures/shap/xgboost"
    values_path = base / "xgboost_shap_values.csv"
    predictions_path = base / "xgboost_predictions.csv"
    if not values_path.exists() or not predictions_path.exists():
        return
    values = pd.read_csv(values_path)
    predictions = pd.read_csv(predictions_path)["prediction"]
    if values.empty or len(predictions) != len(values):
        return
    row_id = int(predictions.idxmax() if high else predictions.idxmin())
    contributions = values.iloc[row_id]
    top = contributions.abs().sort_values(ascending=False).head(8).index
    selected = contributions.loc[top].sort_values(ascending=True)
    labels = [tex_escape(name) for name in selected.index]
    coords = " ".join(f"({number(value)},{i})" for i, value in enumerate(selected.values))
    ticks = ",".join(str(i) for i in range(len(labels)))
    ylabels = ",".join("{" + name + "}" for name in labels)
    body = rf"\addplot+[xbar, fill=orange!55, draw=orange!70] coordinates {{{coords}}};"
    write(label, axis(body, height="6.8cm", options=rf"xlabel={{Contribució SHAP (signe)}}, ytick={{{ticks}}}, yticklabels={{{ylabels}}}, y dir=reverse, yticklabel style={{font=\scriptsize}}"))


def main():
    ensure_dirs()
    OUT.mkdir(parents=True, exist_ok=True)
    for stale in OUT.glob("*.tex"):
        stale.unlink()
    generated = []

    # Predictions and native feature importance for the baseline models.
    for model_name, label in (("xgboost", "xgboost_pred_vs_real"), ("random_forest", "rf_pred_vs_real")):
        before = (OUT / f"{label}.tex").exists()
        plot_predictions(model_name, label)
        if (OUT / f"{label}.tex").exists() and not before:
            generated.append(label)
    for model_name, label in (("xgboost", "xgboost_importance"), ("random_forest", "rf_importance")):
        plot_importance(f"results/metrics/{model_name}_feature_importance.csv", label)
        if (OUT / f"{label}.tex").exists(): generated.append(label)

    # Protocol comparisons.
    baseline = read_csv("results/metrics/baseline_metrics.csv")
    if baseline is not None:
        plot_protocol_comparison(baseline, ["xgboost", "random_forest"], "comparativa_baseline")
        generated.append("comparativa_baseline")
    deep = read_csv("results/metrics/deep_metrics.csv")
    if deep is not None:
        combined = pd.concat([baseline, deep], ignore_index=True) if baseline is not None else deep
        plot_protocol_comparison(combined, ["xgboost", "random_forest", "lstm", "transformer"], "comparativa_avancats")
        generated.append("comparativa_avancats")

    # Deep learning curves and attention.
    for model in ("lstm", "transformer"):
        label = f"{model}_learning_curve"
        plot_learning_curve(f"results/metrics/deep_{model}_history.csv", label)
        if (OUT / f"{label}.tex").exists(): generated.append(label)
    plot_attention("transformer_attention")
    if (OUT / "transformer_attention.tex").exists(): generated.append("transformer_attention")

    # Transfer-learning comparisons. These are created only for actually trained targets.
    transfer = read_csv("results/metrics/transfer_metrics.csv")
    if transfer is not None:
        for disease, label in (("influenza_a", "transfer_grip_a"),
                               ("spanish_flu", "transfer_grip_espanyola"),
                               ("hantavirus", "transfer_hantavirus")):
            plot_transfer_target(disease, label)
            if (OUT / f"{label}.tex").exists(): generated.append(label)
        plot_transfer_comparison("comparativa_transfer")
        if (OUT / "comparativa_transfer.tex").exists(): generated.append("comparativa_transfer")
        plot_learning_curve("results/metrics/transfer_influenza_a_lstm_frozen_encoder_history.csv", "corba_finetuning")
        if (OUT / "corba_finetuning.tex").exists(): generated.append("corba_finetuning")

    # SHAP plots for each model.
    for model, label in (("xgboost", "shap_summary_xgboost"),):
        plot_shap_importance(f"results/figures/shap/{model}/{model}_importance.csv", label)
        if (OUT / f"{label}.tex").exists(): generated.append(label)
    plot_shap_comparison("shap_summary_comparativa")
    if (OUT / "shap_summary_comparativa.tex").exists(): generated.append("shap_summary_comparativa")
    for feature, label in (("temperature_mean", "shap_dependence_temp"),
                           ("gdp_per_capita_usd", "shap_dependence_pib")):
        plot_shap_dependence(feature, label)
        if (OUT / f"{label}.tex").exists(): generated.append(label)
    for high, label in ((True, "shap_force_exemple1"), (False, "shap_force_exemple2")):
        plot_shap_force(high, label)
        if (OUT / f"{label}.tex").exists(): generated.append(label)

    print(f"Fragments TikZ generats/actualitzats: {len(set(generated))}")
    for item in sorted(set(generated)):
        print(f" - {item}.tex")
    print("Les figures sense artefact experimental es mantenen com a avisos a la memòria; no s'han generat valors sintètics.")


if __name__ == "__main__":
    main()
