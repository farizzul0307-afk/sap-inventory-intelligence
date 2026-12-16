"""Daily demand forecasting per material-plant, with a leakage-safe backtest.

Models
------
* ``seasonal_naive``: the value one (or more) full weeks before the target date.
* ``ma28``: the mean of the last 28 days.
* ``ridge``: regularised linear model on lag, rolling and calendar features.
* ``hgb``: gradient boosting (scikit-learn HistGradientBoostingRegressor).

Every model forecasts demand ``h`` days ahead using only information available
at the forecast origin. Training rows use target dates strictly before the test
window, so no future information leaks into training.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.stats import norm
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.linear_model import Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from .config import ISSUE_REVERSAL_TYPES, ISSUE_TYPES

HORIZONS = (1, 7, 14)
LAGS = (0, 1, 2, 3, 6, 13, 20, 27)
VOLUME = (
    [f"lag_{l}" for l in LAGS]
    + ["roll_mean_7", "roll_mean_14", "roll_mean_28", "roll_std_7", "roll_std_28"]
    + ["snaive_1", "snaive_2", "snaive_3"]
)
CALENDAR = ["dow", "month", "dom", "month_end", "doy_sin", "doy_cos"]
STATIC = ["category", "plant"]
FEATURES = VOLUME + CALENDAR + STATIC
MODELS = ("seasonal_naive", "ma28", "ridge", "hgb")


def build_panel(docs: pd.DataFrame, dates: pd.DatetimeIndex, series_keys: list[str]) -> pd.DataFrame:
    """Daily net consumption (issues minus issue reversals), one column per series."""
    d = docs.assign(date=docs["posting_datetime"].dt.normalize())
    key = ["date", "material", "plant"]
    issued = d[d["movement_type"].isin(ISSUE_TYPES)].groupby(key)["quantity"].sum()
    reversed_ = d[d["movement_type"].isin(ISSUE_REVERSAL_TYPES)].groupby(key)["quantity"].sum()
    net = issued.sub(reversed_, fill_value=0.0)
    panel = net.unstack(["material", "plant"]).reindex(dates).fillna(0.0)
    panel.columns = [f"{m}|{p}" for m, p in panel.columns]
    return panel.reindex(columns=series_keys, fill_value=0.0).clip(lower=0.0)


def make_features(panel: pd.DataFrame, horizon: int, master: pd.DataFrame) -> pd.DataFrame:
    """One row per (series, forecast origin). Features use data up to the origin only."""
    cat_code = {c: i for i, c in enumerate(sorted(master["category"].unique()))}
    plant_code = {p: i for i, p in enumerate(sorted(master["plant"].unique()))}
    meta = master.set_index("series")
    k = int(np.ceil(horizon / 7))
    n = len(panel)
    frames = []
    for col in panel.columns:
        y = panel[col].to_numpy()
        s = pd.Series(y)
        origins = np.arange(27, n - horizon)
        target = origins + horizon
        f = {
            "series": col,
            "origin_date": panel.index[origins],
            "target_date": panel.index[target],
            "y": y[target],
        }
        for lag in LAGS:
            f[f"lag_{lag}"] = y[origins - lag]
        for w in (7, 14, 28):
            f[f"roll_mean_{w}"] = s.rolling(w).mean().to_numpy()[origins]
        for w in (7, 28):
            f[f"roll_std_{w}"] = s.rolling(w).std().to_numpy()[origins]
        for q in (1, 2, 3):
            f[f"snaive_{q}"] = y[target - 7 * (k + q - 1)]
        td = panel.index[target]
        f["dow"] = td.dayofweek.to_numpy()
        f["month"] = td.month.to_numpy()
        f["dom"] = td.day.to_numpy()
        f["month_end"] = td.is_month_end.astype(int)
        f["doy_sin"] = np.sin(2 * np.pi * td.dayofyear.to_numpy() / 365.25)
        f["doy_cos"] = np.cos(2 * np.pi * td.dayofyear.to_numpy() / 365.25)
        f["category"] = cat_code[meta.at[col, "category"]]
        f["plant"] = plant_code[meta.at[col, "plant"]]
        frames.append(pd.DataFrame(f))
    return pd.concat(frames, ignore_index=True)


def _x_tree(df: pd.DataFrame) -> pd.DataFrame:
    x = df[FEATURES].copy()
    x[VOLUME] = np.log1p(x[VOLUME].clip(lower=0))
    return x


def _x_linear(df: pd.DataFrame) -> pd.DataFrame:
    x = df[VOLUME + ["doy_sin", "doy_cos"]].copy()
    x[VOLUME] = np.log1p(x[VOLUME].clip(lower=0))
    for d in range(7):
        x[f"dow_{d}"] = (df["dow"] == d).astype(float)
    return x


def error_metrics(y_true, y_pred) -> dict:
    y_true = np.asarray(y_true, dtype=float)
    err = np.asarray(y_pred, dtype=float) - y_true
    total = max(float(y_true.sum()), 1e-9)
    return {
        "wape": float(np.abs(err).sum() / total),
        "mae": float(np.abs(err).mean()),
        "rmse": float(np.sqrt((err ** 2).mean())),
        "bias": float(err.sum() / total),
    }


def backtest(panel_obs: pd.DataFrame, panel_true: pd.DataFrame, master: pd.DataFrame,
             test_days: int = 90, horizons=HORIZONS, seed: int = 0) -> pd.DataFrame:
    """Train on ``panel_obs`` before the test window and score against ``panel_true``.

    Returns a long table of test-period predictions: one row per series, target
    date, horizon and model.
    """
    test_start = panel_obs.index[-test_days]
    parts = []
    for h in horizons:
        obs = make_features(panel_obs, h, master)
        tru = make_features(panel_true, h, master)
        assert (obs["series"].to_numpy() == tru["series"].to_numpy()).all()
        train_mask = (obs["target_date"] < test_start).to_numpy()
        test_mask = ~train_mask
        train, test = obs[train_mask], obs[test_mask]
        y_true = tru.loc[test_mask, "y"].to_numpy()

        preds = {
            "seasonal_naive": test["snaive_1"].to_numpy(),
            "ma28": test["roll_mean_28"].to_numpy(),
        }
        y_log = np.log1p(train["y"].to_numpy())
        ridge = make_pipeline(StandardScaler(), Ridge(alpha=3.0))
        ridge.fit(_x_linear(train), y_log)
        preds["ridge"] = np.expm1(ridge.predict(_x_linear(test)))
        hgb = HistGradientBoostingRegressor(
            max_iter=300, learning_rate=0.05, max_leaf_nodes=31, min_samples_leaf=40,
            l2_regularization=1.0, early_stopping=False, random_state=seed)
        hgb.fit(_x_tree(train), y_log)
        preds["hgb"] = np.expm1(hgb.predict(_x_tree(test)))

        for name, p in preds.items():
            parts.append(pd.DataFrame({
                "series": test["series"].to_numpy(), "target_date": test["target_date"].to_numpy(),
                "horizon": h, "model": name, "y_true": y_true, "y_pred": np.clip(p, 0.0, None),
            }))
    return pd.concat(parts, ignore_index=True)


def summarize(preds: pd.DataFrame, master: pd.DataFrame | None = None) -> pd.DataFrame:
    """WAPE / MAE / RMSE / bias per model and horizon."""
    rows = []
    for (model, h), g in preds.groupby(["model", "horizon"], sort=False):
        rows.append({"model": model, "horizon": h, **error_metrics(g["y_true"], g["y_pred"])})
    out = pd.DataFrame(rows)
    out["model"] = pd.Categorical(out["model"], categories=list(MODELS), ordered=True)
    return out.sort_values(["horizon", "model"]).reset_index(drop=True)


def reorder_points(panel: pd.DataFrame, preds: pd.DataFrame, master: pd.DataFrame,
                   service_level: float = 0.95, model: str = "hgb") -> pd.DataFrame:
    """Reorder point = expected lead-time demand + safety stock.

    Safety stock = z * sigma_daily * sqrt(lead time), with sigma_daily the standard
    deviation of one-day-ahead forecast errors in the backtest.
    """
    z = float(norm.ppf(service_level))
    one_day = preds[(preds["model"] == model) & (preds["horizon"] == 1)].copy()
    one_day["err"] = one_day["y_pred"] - one_day["y_true"]
    sigma = one_day.groupby("series")["err"].std()
    mean_daily = panel.tail(28).mean()
    out = master.set_index("series")[["material", "plant", "category", "lead_time_days", "reorder_point"]].copy()
    out = out.rename(columns={"reorder_point": "current_reorder_point"})
    out["mean_daily_demand"] = mean_daily.reindex(out.index).round(2)
    out["sigma_daily_error"] = sigma.reindex(out.index).round(2)
    out["safety_stock"] = (z * out["sigma_daily_error"] * np.sqrt(out["lead_time_days"])).round(0)
    out["suggested_reorder_point"] = (out["mean_daily_demand"] * out["lead_time_days"] + out["safety_stock"]).round(0)
    out["service_level"] = service_level
    return out.reset_index(drop=True)
