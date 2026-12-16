import numpy as np
import pandas as pd
import pytest

from sapintel import forecast
from sapintel.generate import clean_documents


def _panel(small):
    cfg, docs, master, truth = small
    dates = pd.date_range(cfg.start, periods=cfg.days, freq="D")
    clean = clean_documents(docs, truth)
    return forecast.build_panel(clean, dates, list(master["series"])), master


def test_error_metrics():
    m = forecast.error_metrics([10, 20, 30], [12, 18, 30])
    assert m["mae"] == pytest.approx(4 / 3)
    assert m["wape"] == pytest.approx(4 / 60)
    assert m["bias"] == pytest.approx(0.0)
    assert m["rmse"] == pytest.approx(np.sqrt(8 / 3))


def test_panel_nonnegative_and_complete(small):
    panel, master = _panel(small)
    assert (panel.to_numpy() >= 0).all()
    assert list(panel.columns) == list(master["series"])
    assert len(panel) == small[0].days


@pytest.mark.parametrize("horizon", [1, 7, 14])
def test_features_do_not_leak_the_future(small, horizon):
    panel, master = _panel(small)
    base = forecast.make_features(panel, horizon, master)
    # Rewrite everything after a cut-off; rows whose target is before it must not change.
    cut = panel.index[150]
    shuffled = panel.copy()
    shuffled.loc[shuffled.index > cut] = 12345.0
    changed = forecast.make_features(shuffled, horizon, master)
    keep = base["origin_date"] <= cut
    cols = [c for c in base.columns if c not in ("y", "target_date")]
    safe = keep & (base["target_date"] <= cut)
    # snaive/lag features must only use dates at or before the origin
    lag_cols = [c for c in cols if c.startswith(("lag_", "roll_"))]
    pd.testing.assert_frame_equal(base.loc[keep, lag_cols].reset_index(drop=True),
                                  changed.loc[keep, lag_cols].reset_index(drop=True))
    snaive_cols = [c for c in cols if c.startswith("snaive_")]
    pd.testing.assert_frame_equal(base.loc[safe, snaive_cols].reset_index(drop=True),
                                  changed.loc[safe, snaive_cols].reset_index(drop=True))


def test_backtest_and_reorder_points(small):
    panel, master = _panel(small)
    preds = forecast.backtest(panel, panel, master, test_days=30, horizons=(1, 7))
    assert set(preds["horizon"]) == {1, 7}
    assert preds["target_date"].min() >= panel.index[-30]
    table = forecast.summarize(preds)
    best = table[table["horizon"] == 1].set_index("model")["wape"]
    assert best["hgb"] < best["ma28"]
    rp = forecast.reorder_points(panel, preds, master)
    assert len(rp) == len(master)
    assert (rp["safety_stock"].dropna() >= 0).all()
    row = rp.dropna().iloc[0]
    expected = round(row["mean_daily_demand"] * row["lead_time_days"] + row["safety_stock"])
    assert row["suggested_reorder_point"] == pytest.approx(expected, abs=1)
