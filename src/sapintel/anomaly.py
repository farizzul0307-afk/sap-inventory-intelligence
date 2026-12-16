"""Anomaly detection on SAP material documents.

Two complementary approaches:

* Business rules that mirror what an SAP key user would check (orphan reversals,
  duplicate postings, quantity outliers, bursts of 501 receipts, night postings).
* An unsupervised Isolation Forest on document-level features.

Ground-truth labels are used only in :func:`evaluate`, never for detection.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.ensemble import IsolationForest
from sklearn.metrics import average_precision_score, roc_auc_score

from .config import ANOMALY_TYPES, DetectConfig, REVERSAL_TYPES

RULES = ("orphan_reversal", "duplicate", "qty_outlier", "burst_501", "offhours")
_SERIES_MVT = ["material", "plant", "movement_type"]


def _group_median(docs: pd.DataFrame, values: pd.Series) -> pd.Series:
    return values.groupby([docs[c] for c in _SERIES_MVT]).transform("median")


def apply_rules(docs: pd.DataFrame, cfg: DetectConfig | None = None) -> pd.DataFrame:
    """Evaluate each rule. Returns one boolean column per rule, aligned with ``docs``."""
    cfg = cfg or DetectConfig()
    d = docs.reset_index(drop=True)
    out = pd.DataFrame(index=d.index)

    is_reversal = d["movement_type"].isin(REVERSAL_TYPES)
    out["orphan_reversal"] = is_reversal & ~d["reference_doc"].isin(set(d["doc_id"]))

    key = ["plant", "material", "movement_type", "quantity", "user"]
    ordered = d.sort_values("posting_datetime", kind="stable")
    gap = ordered["posting_datetime"] - ordered.groupby(key)["posting_datetime"].shift()
    is_dup = (gap.dt.total_seconds() <= 3600) & (ordered["quantity"] >= cfg.min_dup_qty)
    out["duplicate"] = is_dup.reindex(d.index).fillna(False)

    log_q = np.log1p(d["quantity"])
    med = _group_median(d, log_q)
    mad = _group_median(d, (log_q - med).abs()).clip(lower=cfg.mad_floor)
    size = log_q.groupby([d[c] for c in _SERIES_MVT]).transform("size")
    modz = 0.6745 * (log_q - med) / mad
    q_med = _group_median(d, d["quantity"])
    out["qty_outlier"] = (
        (modz > cfg.outlier_z) & (size >= cfg.min_group) & (d["quantity"] >= cfg.min_qty_ratio * q_med)
        & ~is_reversal
    )

    day = d["posting_datetime"].dt.normalize()
    per_day = d.groupby([day, d["material"], d["plant"], d["movement_type"]])["doc_id"].transform("size")
    out["burst_501"] = (d["movement_type"] == "501") & (per_day >= cfg.burst_min)

    hour = d["posting_datetime"].dt.hour
    out["offhours"] = (hour < cfg.night_end) & (d["quantity"] >= cfg.offhours_qty_ratio * q_med) & ~is_reversal
    return out.astype(bool)


def _isolation_features(docs: pd.DataFrame) -> pd.DataFrame:
    d = docs.reset_index(drop=True)
    log_q = np.log1p(d["quantity"])
    med = _group_median(d, log_q)
    ts = d["posting_datetime"]
    day = ts.dt.normalize()
    per_day = d.groupby([day, d["material"], d["plant"], d["movement_type"]])["doc_id"].transform("size")
    mad = _group_median(d, (log_q - med).abs()).clip(lower=0.15)
    modz = (0.6745 * (log_q - med) / mad).clip(-10, 10)
    key = ["plant", "material", "movement_type", "quantity", "user"]
    ordered = d.sort_values("posting_datetime", kind="stable")
    gap_min = (ordered["posting_datetime"] - ordered.groupby(key)["posting_datetime"].shift()).dt.total_seconds() / 60
    since_same = np.log1p(gap_min.reindex(d.index).fillna(1e5).clip(upper=1e5))
    feats = pd.DataFrame(
        {
            "log_qty": log_q,
            "qty_vs_median": log_q - med,
            "robust_z": modz,
            "minutes_since_same_posting": since_same,
            "night": (ts.dt.hour < 5).astype(int),
            "hour_sin": np.sin(2 * np.pi * ts.dt.hour / 24),
            "hour_cos": np.cos(2 * np.pi * ts.dt.hour / 24),
            "weekend": (ts.dt.dayofweek >= 5).astype(int),
            "is_reversal": d["movement_type"].isin(REVERSAL_TYPES).astype(int),
            "ref_known": d["reference_doc"].isin(set(d["doc_id"])).astype(int),
            "docs_same_day": np.log1p(per_day),
        }
    )
    for mvt in sorted(d["movement_type"].unique()):
        feats[f"mvt_{mvt}"] = (d["movement_type"] == mvt).astype(int)
    return feats


def detect(docs: pd.DataFrame, cfg: DetectConfig | None = None) -> pd.DataFrame:
    """Run rules and Isolation Forest. Returns a per-document result table."""
    cfg = cfg or DetectConfig()
    rules = apply_rules(docs, cfg)
    feats = _isolation_features(docs)
    forest = IsolationForest(n_estimators=200, contamination=cfg.if_contamination,
                             random_state=cfg.seed, n_jobs=1)
    forest.fit(feats)
    result = pd.DataFrame({"doc_id": docs["doc_id"].to_numpy()})
    for rule in RULES:
        result[rule] = rules[rule].to_numpy()
    result["if_score"] = -forest.score_samples(feats)
    result["if_flag"] = forest.predict(feats) == -1
    result["rules_flag"] = rules.any(axis=1).to_numpy()
    result["flagged"] = result["rules_flag"] | result["if_flag"]
    result["reasons"] = result[list(RULES)].apply(
        lambda r: ",".join(name for name in RULES if r[name]), axis=1)
    return result


def evaluate(det: pd.DataFrame, truth: pd.DataFrame):
    """Compare detections with the injected ground truth.

    Returns (overall, by_type, by_rule) DataFrames.
    """
    is_true = det["doc_id"].isin(truth["doc_id"])
    overall = []
    methods = {"rules": det["rules_flag"], "isolation_forest": det["if_flag"], "combined": det["flagged"]}
    for name, mask in methods.items():
        tp = int((mask & is_true).sum())
        fp = int((mask & ~is_true).sum())
        fn = int((~mask & is_true).sum())
        precision = tp / (tp + fp) if tp + fp else 0.0
        recall = tp / (tp + fn) if tp + fn else 0.0
        f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
        row = {"method": name, "flagged": tp + fp, "true_positives": tp, "false_positives": fp,
               "missed": fn, "precision": precision, "recall": recall, "f1": f1,
               "roc_auc": float("nan"), "average_precision": float("nan")}
        if name == "isolation_forest":  # threshold-free ranking quality of the anomaly score
            row["roc_auc"] = float(roc_auc_score(is_true, det["if_score"]))
            row["average_precision"] = float(average_precision_score(is_true, det["if_score"]))
        overall.append(row)

    by_type = []
    for kind in ANOMALY_TYPES:
        ids = truth.loc[truth["anomaly_type"] == kind, "doc_id"]
        sel = det["doc_id"].isin(ids)
        row = {"anomaly_type": kind, "injected": int(sel.sum())}
        for name, mask in methods.items():
            row[f"recall_{name}"] = float(mask[sel].mean()) if sel.any() else float("nan")
        by_type.append(row)

    by_rule = []
    for rule in RULES:
        mask = det[rule]
        ids = truth.loc[truth["anomaly_type"] == rule, "doc_id"]
        own = det["doc_id"].isin(ids)
        by_rule.append({
            "rule": rule, "flagged": int(mask.sum()),
            "precision_any_anomaly": float((mask & is_true).sum() / mask.sum()) if mask.any() else float("nan"),
            "recall_own_type": float(mask[own].mean()) if own.any() else float("nan"),
        })
    return pd.DataFrame(overall), pd.DataFrame(by_type), pd.DataFrame(by_rule)


def apply_cleaning(docs: pd.DataFrame, det: pd.DataFrame) -> pd.DataFrame:
    """Clean documents using rule detections only (no ground truth).

    Quantity outliers are capped to the series median; documents flagged by any
    other rule are dropped.
    """
    d = docs.reset_index(drop=True)
    flags = det.reset_index(drop=True)
    drop_rules = [r for r in RULES if r != "qty_outlier"]
    drop = flags[drop_rules].any(axis=1)
    cap = flags["qty_outlier"] & ~drop
    out = d.copy()
    out.loc[cap, "quantity"] = _group_median(d, d["quantity"])[cap]
    return out[~drop].reset_index(drop=True)
