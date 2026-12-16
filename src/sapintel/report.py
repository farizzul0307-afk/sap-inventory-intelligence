"""Charts and the markdown summary."""
from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from .anomaly import RULES  # noqa: E402
from .forecast import MODELS  # noqa: E402

# Okabe-Ito colour-blind-safe palette
COLORS = {
    "seasonal_naive": "#999999",
    "ma28": "#E69F00",
    "ridge": "#009E73",
    "hgb": "#0072B2",
    "raw": "#D55E00",
    "cleaned": "#0072B2",
    "true": "#222222",
    "rules": "#0072B2",
    "isolation_forest": "#E69F00",
    "combined": "#009E73",
}
LABELS = {"seasonal_naive": "Seasonal naive", "ma28": "28-day mean", "ridge": "Ridge", "hgb": "Gradient boosting"}


def _style(ax):
    ax.grid(axis="y", alpha=0.25)
    ax.spines[["top", "right"]].set_visible(False)


def fig_forecast_examples(preds: pd.DataFrame, master: pd.DataFrame, path: Path, horizon: int = 7) -> Path:
    """Actual vs forecast for the largest raw-material and finished-goods series."""
    chosen = []
    for cat in ("Raw material", "Finished goods"):
        sub = master[master["category"] == cat].sort_values("base_daily", ascending=False)
        if len(sub):
            chosen.append(sub.iloc[0]["series"])
    fig, axes = plt.subplots(len(chosen), 1, figsize=(10, 3.6 * len(chosen)), sharex=True)
    axes = np.atleast_1d(axes)
    for ax, series in zip(axes, chosen):
        g = preds[(preds["series"] == series) & (preds["horizon"] == horizon)]
        truth = g[g["model"] == "hgb"].sort_values("target_date")
        ax.plot(truth["target_date"], truth["y_true"], color=COLORS["true"], lw=1.4, label="Actual consumption")
        for model in ("seasonal_naive", "hgb"):
            p = g[g["model"] == model].sort_values("target_date")
            ax.plot(p["target_date"], p["y_pred"], color=COLORS[model], lw=1.2,
                    ls="--" if model == "seasonal_naive" else "-", label=LABELS[model])
        cat = master.set_index("series").at[series, "category"]
        ax.set_title(f"{series} ({cat}): {horizon}-day-ahead forecast, last 90 days", loc="left", fontsize=10)
        ax.set_ylabel("Units per day")
        _style(ax)
    axes[0].legend(frameon=False, ncol=3, fontsize=8)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)
    return path


def fig_model_comparison(metrics: pd.DataFrame, path: Path) -> Path:
    """Left: WAPE by model and horizon. Right: effect of anomaly cleaning on gradient boosting."""
    fig, (a, b) = plt.subplots(1, 2, figsize=(11, 4.2))
    cleaned = metrics[metrics["scenario"] == "cleaned"]
    horizons = sorted(cleaned["horizon"].unique())
    width = 0.2
    for i, model in enumerate(MODELS):
        vals = [cleaned[(cleaned["model"] == model) & (cleaned["horizon"] == h)]["wape"].iloc[0] * 100 for h in horizons]
        a.bar(np.arange(len(horizons)) + (i - 1.5) * width, vals, width, color=COLORS[model], label=LABELS[model])
    a.set_xticks(range(len(horizons)), [f"{h} day" + ("s" if h > 1 else "") for h in horizons])
    a.set_ylabel("WAPE (%), lower is better")
    a.set_title("Forecast error by model (cleaned data)", loc="left", fontsize=10)
    a.legend(frameon=False, fontsize=8)
    _style(a)
    for j, scenario in enumerate(("raw", "cleaned")):
        sub = metrics[(metrics["scenario"] == scenario) & (metrics["model"] == "hgb")]
        vals = [sub[sub["horizon"] == h]["wape"].iloc[0] * 100 for h in horizons]
        b.bar(np.arange(len(horizons)) + (j - 0.5) * 0.35, vals, 0.35, color=COLORS[scenario],
              label="Trained on raw documents" if scenario == "raw" else "Trained on rule-cleaned documents")
    b.set_xticks(range(len(horizons)), [f"{h} day" + ("s" if h > 1 else "") for h in horizons])
    b.set_ylabel("WAPE (%), lower is better")
    b.set_title("Gradient boosting: effect of anomaly cleaning", loc="left", fontsize=10)
    b.legend(frameon=False, fontsize=8)
    _style(b)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)
    return path


def fig_anomaly_recall(by_type: pd.DataFrame, path: Path) -> Path:
    fig, ax = plt.subplots(figsize=(9, 4.2))
    width = 0.26
    x = np.arange(len(by_type))
    for i, method in enumerate(("rules", "isolation_forest", "combined")):
        ax.bar(x + (i - 1) * width, by_type[f"recall_{method}"] * 100, width, color=COLORS[method],
               label={"rules": "Rules", "isolation_forest": "Isolation Forest (top 1%)", "combined": "Rules or Forest"}[method])
    ax.set_xticks(x, [t.replace("_", " ") for t in by_type["anomaly_type"]])
    ax.set_ylabel("Share of injected anomalies caught (%)")
    ax.set_ylim(0, 105)
    ax.set_title("Anomaly recall by type", loc="left", fontsize=10)
    ax.legend(frameon=False, fontsize=8, loc="lower left")
    _style(ax)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)
    return path


def fig_flag_timeline(docs: pd.DataFrame, det: pd.DataFrame, path: Path) -> Path:
    frame = det.merge(docs[["doc_id", "posting_datetime"]], on="doc_id")
    frame["week"] = frame["posting_datetime"].dt.to_period("W").dt.start_time
    fig, ax = plt.subplots(figsize=(10, 3.8))
    bottom = np.zeros(frame["week"].nunique())
    weeks = sorted(frame["week"].unique())
    palette = ["#0072B2", "#E69F00", "#009E73", "#D55E00", "#CC79A7"]
    for rule, color in zip(RULES, palette):
        counts = frame[frame[rule]].groupby("week").size().reindex(weeks, fill_value=0).to_numpy()
        ax.bar(weeks, counts, width=6, bottom=bottom, color=color, label=rule.replace("_", " "))
        bottom += counts
    ax.set_ylabel("Documents flagged per week")
    ax.set_title("Rule-based flags over time", loc="left", fontsize=10)
    ax.legend(frameon=False, fontsize=8, ncol=5)
    _style(ax)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)
    return path


def md_table(df: pd.DataFrame, floatfmt: str = "{:.3f}") -> str:
    """Render a DataFrame as a GitHub-flavoured markdown table."""
    cols = list(df.columns)
    lines = ["| " + " | ".join(str(c) for c in cols) + " |", "| " + " | ".join("---" for _ in cols) + " |"]
    for _, row in df.iterrows():
        cells = []
        for c in cols:
            v = row[c]
            cells.append(floatfmt.format(v) if isinstance(v, (float, np.floating)) and not pd.isna(v)
                         else ("" if pd.isna(v) else str(v)))
        lines.append("| " + " | ".join(cells) + " |")
    return "\n".join(lines)


def write_summary(path: Path, info: dict, metrics: pd.DataFrame, overall: pd.DataFrame,
                  by_type: pd.DataFrame, by_rule: pd.DataFrame) -> Path:
    m = metrics.copy()
    m["wape_pct"] = (m["wape"] * 100).round(1)
    m["bias_pct"] = (m["bias"] * 100).round(1)
    forecast_table = m[["scenario", "horizon", "model", "wape_pct", "mae", "rmse", "bias_pct"]]
    text = f"""# Run summary

Generated by `python -m sapintel run` (seed {info['seed']}). All figures come from synthetic data.

## Data
- {info['n_docs']:,} material documents, {info['n_series']} material-plant series, {info['days']} days
- {info['n_anomalies']} injected anomalies ({info['anomaly_pct']:.2f}% of documents)
- Backtest window: last {info['test_days']} days; models trained only on earlier target dates

## Anomaly detection
{md_table(overall)}

Recall by anomaly type:

{md_table(by_type)}

Rule diagnostics:

{md_table(by_rule)}

## Forecasting (scored against the true, anomaly-free consumption)
{md_table(forecast_table, "{:.2f}")}
"""
    path.write_text(text)
    return path
