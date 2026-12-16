"""Synthetic SAP material-document generator.

The simulator mimics the shape of SAP MM/WM goods movements (a flattened
MKPF/MSEG view): daily consumption with weekly and yearly seasonality, trend and
demand spikes, an (s, S) replenishment policy with lead times, goods receipts,
reversals, and a small number of labelled anomalies injected on top.

No real company data is used anywhere in this project.
"""
from __future__ import annotations

import itertools
from datetime import timedelta

import numpy as np
import pandas as pd

from .config import (
    ANOMALY_TYPES,
    CATEGORIES,
    GenConfig,
    ISSUE_TYPES,
    REVERSAL_TYPES,
)

DOC_COLUMNS = [
    "doc_id",
    "posting_datetime",
    "plant",
    "storage_location",
    "material",
    "movement_type",
    "quantity",
    "uom",
    "user",
    "reference_doc",
    "po_number",
]

_WEEKLY = np.array([1.00, 1.08, 1.10, 1.06, 1.02, 0.45, 0.08])  # Monday..Sunday


def _hour_weights() -> dict[int, np.ndarray]:
    """Posting-hour distributions by weekday group (0 = weekday, 5 = Saturday, 6 = Sunday)."""
    weekday = np.zeros(24)
    weekday[6:8] = 0.02
    weekday[8:18] = [0.06, 0.10, 0.11, 0.10, 0.07, 0.09, 0.10, 0.10, 0.08, 0.05]
    weekday[18:21] = 0.02
    weekday[0:5] = 0.0003
    saturday = np.zeros(24)
    saturday[8:14] = 1.0
    saturday[0:5] = 0.0003
    sunday = np.zeros(24)
    sunday[9:17] = 1.0
    sunday[0:5] = 0.0003
    return {w: weekday / weekday.sum() for w in range(5)} | {
        5: saturday / saturday.sum(),
        6: sunday / sunday.sum(),
    }


_HOUR_W = _hour_weights()


def make_master(cfg: GenConfig, rng: np.random.Generator) -> pd.DataFrame:
    """Material-plant master data with demand and replenishment parameters."""
    cats = list(CATEGORIES)
    rows = []
    for m in range(cfg.n_materials):
        material = f"MAT{100000 + m}"
        category = cats[m % len(cats)]
        _, uom, typical = CATEGORIES[category]
        n_plants = int(rng.integers(1, len(cfg.plants) + 1))
        plants = sorted(rng.choice(cfg.plants, size=n_plants, replace=False))
        for plant in plants:
            base = float(typical * np.exp(rng.normal(0.0, 0.5)))
            lead = int(rng.integers(2, 9))
            rows.append(
                {
                    "material": material,
                    "plant": str(plant),
                    "category": category,
                    "uom": uom,
                    "base_daily": round(base, 2),
                    "lead_time_days": lead,
                    "annual_amp": round(float(rng.uniform(0.05, 0.30)), 3),
                    "phase": round(float(rng.uniform(0, 2 * np.pi)), 3),
                    "trend": round(float(rng.uniform(-0.10, 0.25)), 3),
                    "reorder_point": int(np.ceil(base * (lead + 7))),
                    "order_up_to": int(np.ceil(base * (lead + 21))),
                }
            )
    master = pd.DataFrame(rows)
    master["series"] = master["material"] + "|" + master["plant"]
    return master


def _sample_time(date: pd.Timestamp, rng: np.random.Generator) -> pd.Timestamp:
    hour = int(rng.choice(24, p=_HOUR_W[date.weekday()]))
    return date + timedelta(hours=hour, minutes=int(rng.integers(60)), seconds=int(rng.integers(60)))


def _simulate(master: pd.DataFrame, cfg: GenConfig, rng: np.random.Generator):
    dates = pd.date_range(cfg.start, periods=cfg.days, freq="D")
    n = len(dates)
    dow = dates.dayofweek.to_numpy()
    doy = dates.dayofyear.to_numpy()
    counter = itertools.count(1)
    docs: list[dict] = []

    def post(ts, plant, material, mvt, qty, uom, user, ref=None, po=None):
        uid = f"u{next(counter)}"
        docs.append(
            {
                "doc_id": uid,
                "posting_datetime": ts,
                "plant": plant,
                "storage_location": "0001",
                "material": material,
                "movement_type": mvt,
                "quantity": float(qty),
                "uom": uom,
                "user": user,
                "reference_doc": ref,
                "po_number": po,
            }
        )
        return uid

    for row in master.itertuples(index=False):
        issue_mvt = CATEGORIES[row.category][0]
        users = [f"{row.plant}_WH{j}" for j in range(1, 5)]
        seasonal = 1.0 + row.annual_amp * np.sin(2 * np.pi * doy / 365.25 + row.phase)
        trend = 1.0 + row.trend * np.arange(n) / 365.0
        spike = np.ones(n)
        for _ in range(int(rng.integers(2, 5))):
            start = int(rng.integers(30, n - 15))
            spike[start : start + int(rng.integers(3, 11))] = rng.uniform(1.6, 2.6)
        mean = row.base_daily * _WEEKLY[dow] * seasonal * trend * spike
        demand = rng.poisson(mean)

        stock = float(row.order_up_to)
        pipeline: dict[int, float] = {}
        on_order = 0.0
        for i, day in enumerate(dates):
            # 1) goods receipt of an order that arrives today
            if i in pipeline:
                qty = pipeline.pop(i)
                on_order -= qty
                ts = _sample_time(day, rng)
                user = users[int(rng.integers(4))]
                gr = post(ts, row.plant, row.material, "101", qty, row.uom, user,
                          po=f"45{int(rng.integers(10**7, 10**8))}")
                stock += qty
                if rng.random() < 0.01:  # goods receipt reversed the next day
                    post(ts + timedelta(days=1), row.plant, row.material, "102", qty, row.uom,
                         user, ref=gr)
                    stock = max(0.0, stock - qty)

            # 2) receipt without PO (rare) and its occasional reversal
            if rng.random() < 0.002:
                qty = max(1, round(row.base_daily * rng.uniform(0.1, 0.5)))
                ts = _sample_time(day, rng)
                user = users[int(rng.integers(4))]
                r501 = post(ts, row.plant, row.material, "501", qty, row.uom, user)
                stock += qty
                if rng.random() < 0.3:
                    post(ts + timedelta(days=1), row.plant, row.material, "502", qty, row.uom,
                         user, ref=r501)
                    stock = max(0.0, stock - qty)

            # 3) consumption, limited by stock on hand
            issued = int(min(demand[i], stock))
            if issued > 0:
                k = int(min(issued, rng.integers(1, 4)))
                parts = rng.multinomial(issued, np.ones(k) / k)
                for part in parts:
                    if part <= 0:
                        continue
                    ts = _sample_time(day, rng)
                    user = users[int(rng.integers(4))]
                    gi = post(ts, row.plant, row.material, issue_mvt, part, row.uom, user)
                    if issue_mvt == "261" and rng.random() < 0.008:
                        post(ts + timedelta(hours=int(rng.integers(1, 6))), row.plant,
                             row.material, "262", part, row.uom, user, ref=gi)
                        stock += part  # the reversal returns the quantity to stock
                stock -= issued

            # 4) (s, S) replenishment
            position = stock + on_order
            if position <= row.reorder_point:
                qty = float(row.order_up_to - position)
                arrival = i + int(row.lead_time_days)
                if arrival < n and qty > 0:
                    pipeline[arrival] = pipeline.get(arrival, 0.0) + qty
                    on_order += qty
    return pd.DataFrame(docs), dates


def _inject_anomalies(docs: pd.DataFrame, master: pd.DataFrame, dates, cfg: GenConfig,
                      rng: np.random.Generator):
    """Inject labelled anomalies. Returns the new documents and a ground-truth table."""
    docs = docs.copy()
    n_total = max(10, int(len(docs) * cfg.anomaly_rate))
    per = max(2, n_total // len(ANOMALY_TYPES))
    truth: list[dict] = []
    new_rows: list[dict] = []
    counter = itertools.count(10**9)  # temporary ids for injected rows
    referenced = set(docs["reference_doc"].dropna())
    candidates = docs[~docs["movement_type"].isin(REVERSAL_TYPES) & ~docs["doc_id"].isin(referenced)]
    used: set = set()

    def pick(n):
        pool = candidates.index.difference(list(used))
        chosen = rng.choice(pool.to_numpy(), size=min(n, len(pool)), replace=False)
        used.update(chosen.tolist())
        return chosen

    series = master.set_index("series")
    series_median = docs[docs["movement_type"].isin(ISSUE_TYPES)].groupby(
        ["material", "plant"])["quantity"].median()

    # 1) quantity outliers: a decimal / unit slip multiplies the quantity
    for i in pick(per):
        original = float(docs.at[i, "quantity"])
        docs.at[i, "quantity"] = float(round(original * rng.uniform(8, 25)))
        truth.append({"doc_id": docs.at[i, "doc_id"], "anomaly_type": "qty_outlier",
                      "original_quantity": original})

    # 2) duplicates: the same posting entered twice a few minutes apart
    for i in pick(per):
        row = docs.loc[i].to_dict()
        uid = f"x{next(counter)}"
        row["doc_id"] = uid
        row["posting_datetime"] = row["posting_datetime"] + timedelta(minutes=int(rng.integers(1, 46)))
        new_rows.append(row)
        truth.append({"doc_id": uid, "anomaly_type": "duplicate", "original_quantity": np.nan})

    # 3) orphan reversals: a reversal that points to no original document
    for _ in range(per):
        m = series.iloc[int(rng.integers(len(series)))]
        material, plant = m["material"], m["plant"]
        if m["category"] == "Finished goods":
            mvt = "102"  # finished goods have no 262 in the simulator
        else:
            mvt = str(rng.choice(["262", "102"]))
        day = dates[int(rng.integers(len(dates) - 2))]
        uid = f"x{next(counter)}"
        qty = max(1.0, round(float(series_median.get((material, plant), 5)) * rng.uniform(0.5, 1.5)))
        new_rows.append({
            "doc_id": uid, "posting_datetime": _sample_time(day, rng), "plant": plant,
            "storage_location": "0001", "material": material, "movement_type": mvt,
            "quantity": qty, "uom": m["uom"], "user": f"{plant}_WH{int(rng.integers(1, 5))}",
            "reference_doc": None if rng.random() < 0.5 else "4999999999", "po_number": None,
        })
        truth.append({"doc_id": uid, "anomaly_type": "orphan_reversal", "original_quantity": np.nan})

    # 4) bursts of receipts without PO (movement 501) by one user in half an hour
    for _ in range(max(1, per // 7)):
        m = series.iloc[int(rng.integers(len(series)))]
        day = dates[int(rng.integers(5, len(dates) - 2))]
        while day.weekday() >= 5:
            day = day + timedelta(days=1)
        start = _sample_time(day, rng)
        user = f"{m['plant']}_WH{int(rng.integers(1, 5))}"
        for _k in range(int(rng.integers(5, 11))):
            uid = f"x{next(counter)}"
            new_rows.append({
                "doc_id": uid, "posting_datetime": start + timedelta(minutes=int(rng.integers(0, 30))),
                "plant": m["plant"], "storage_location": "0001", "material": m["material"],
                "movement_type": "501", "quantity": max(1.0, round(m["base_daily"] * rng.uniform(1, 3))),
                "uom": m["uom"], "user": user, "reference_doc": None, "po_number": None,
            })
            truth.append({"doc_id": uid, "anomaly_type": "burst_501", "original_quantity": np.nan})

    # 5) night postings of unusually large goods issues
    for _ in range(per):
        m = series.iloc[int(rng.integers(len(series)))]
        day = dates[int(rng.integers(len(dates) - 2))]
        mvt = CATEGORIES[m["category"]][0]
        uid = f"x{next(counter)}"
        ts = day + timedelta(hours=int(rng.integers(0, 5)), minutes=int(rng.integers(60)))
        qty = max(2.0, round(float(series_median.get((m["material"], m["plant"]), 5)) * rng.uniform(2, 5)))
        new_rows.append({
            "doc_id": uid, "posting_datetime": ts, "plant": m["plant"], "storage_location": "0001",
            "material": m["material"], "movement_type": mvt, "quantity": qty, "uom": m["uom"],
            "user": f"{m['plant']}_WH{int(rng.integers(1, 5))}", "reference_doc": None, "po_number": None,
        })
        truth.append({"doc_id": uid, "anomaly_type": "offhours", "original_quantity": np.nan})

    docs = pd.concat([docs, pd.DataFrame(new_rows)], ignore_index=True)
    return docs, pd.DataFrame(truth)


def generate(cfg: GenConfig | None = None):
    """Generate (documents, master_data, ground_truth)."""
    cfg = cfg or GenConfig()
    rng = np.random.default_rng(cfg.seed)
    master = make_master(cfg, rng)
    docs, dates = _simulate(master, cfg, rng)
    docs, truth = _inject_anomalies(docs, master, dates, cfg, rng)

    # Final document numbers follow posting time, like a real number range.
    docs = docs.sort_values("posting_datetime", kind="stable").reset_index(drop=True)
    mapping = {old: str(4_900_000_001 + i) for i, old in enumerate(docs["doc_id"])}
    docs["reference_doc"] = docs["reference_doc"].map(lambda r: mapping.get(r, r) if isinstance(r, str) else None)
    docs["doc_id"] = docs["doc_id"].map(mapping)
    truth["doc_id"] = truth["doc_id"].map(mapping)
    return docs[DOC_COLUMNS], master, truth


def clean_documents(docs: pd.DataFrame, truth: pd.DataFrame) -> pd.DataFrame:
    """Return the documents as they would be without any injected anomaly (ground truth)."""
    outliers = truth[truth["anomaly_type"] == "qty_outlier"].set_index("doc_id")["original_quantity"]
    others = truth.loc[truth["anomaly_type"] != "qty_outlier", "doc_id"]
    out = docs[~docs["doc_id"].isin(others)].copy()
    mask = out["doc_id"].isin(outliers.index)
    out.loc[mask, "quantity"] = out.loc[mask, "doc_id"].map(outliers)
    return out
