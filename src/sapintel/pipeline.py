"""End-to-end pipeline: generate -> detect -> clean -> forecast -> report."""
from __future__ import annotations

from pathlib import Path

import pandas as pd

from . import anomaly, forecast, report
from .config import DetectConfig, GenConfig
from .generate import clean_documents, generate


def run_all(cfg: GenConfig | None = None, dcfg: DetectConfig | None = None,
            out_dir: str | Path = "outputs", test_days: int = 90, quiet: bool = False) -> dict:
    cfg = cfg or GenConfig()
    dcfg = dcfg or DetectConfig(seed=cfg.seed)
    out = Path(out_dir)
    fig_dir = out / "figures"
    fig_dir.mkdir(parents=True, exist_ok=True)

    def log(msg):
        if not quiet:
            print(msg, flush=True)

    log("1/5 generating synthetic SAP material documents")
    docs, master, truth = generate(cfg)
    dates = pd.date_range(cfg.start, periods=cfg.days, freq="D")
    keys = master["series"].tolist()
    docs.to_csv(out / "material_documents.csv", index=False)
    master.to_csv(out / "master_data.csv", index=False)
    truth.to_csv(out / "ground_truth.csv", index=False)

    log("2/5 detecting anomalies")
    det = anomaly.detect(docs, dcfg)
    overall, by_type, by_rule = anomaly.evaluate(det, truth)
    det[det["flagged"]].to_csv(out / "flagged_documents.csv", index=False)
    overall.to_csv(out / "anomaly_metrics.csv", index=False)
    by_type.to_csv(out / "anomaly_recall_by_type.csv", index=False)
    by_rule.to_csv(out / "anomaly_rule_diagnostics.csv", index=False)

    log("3/5 building daily consumption panels")
    panel_true = forecast.build_panel(clean_documents(docs, truth), dates, keys)
    panel_raw = forecast.build_panel(docs, dates, keys)
    panel_clean = forecast.build_panel(anomaly.apply_cleaning(docs, det), dates, keys)

    log("4/5 running the forecasting backtest (raw vs cleaned)")
    preds_raw = forecast.backtest(panel_raw, panel_true, master, test_days, seed=cfg.seed)
    preds_clean = forecast.backtest(panel_clean, panel_true, master, test_days, seed=cfg.seed)
    metrics = pd.concat(
        [forecast.summarize(preds_raw).assign(scenario="raw"),
         forecast.summarize(preds_clean).assign(scenario="cleaned")], ignore_index=True)
    metrics.to_csv(out / "forecast_metrics.csv", index=False)
    preds_clean.assign(scenario="cleaned").to_csv(out / "forecast_predictions_cleaned.csv", index=False)
    rop = forecast.reorder_points(panel_clean, preds_clean, master)
    rop.to_csv(out / "reorder_points.csv", index=False)

    log("5/5 writing charts and summary")
    report.fig_forecast_examples(preds_clean, master, fig_dir / "forecast_examples.png")
    report.fig_model_comparison(metrics, fig_dir / "model_comparison.png")
    report.fig_anomaly_recall(by_type, fig_dir / "anomaly_recall.png")
    report.fig_flag_timeline(docs, det, fig_dir / "flag_timeline.png")
    info = {
        "seed": cfg.seed, "n_docs": len(docs), "n_series": len(master), "days": cfg.days,
        "n_anomalies": len(truth), "anomaly_pct": 100 * len(truth) / max(len(docs) - len(truth), 1),
        "test_days": test_days,
    }
    report.write_summary(out / "summary.md", info, metrics, overall, by_type, by_rule)
    log(f"done: results in {out.resolve()}")
    return {"info": info, "metrics": metrics, "anomaly_overall": overall, "anomaly_by_type": by_type,
            "anomaly_by_rule": by_rule, "reorder_points": rop}
