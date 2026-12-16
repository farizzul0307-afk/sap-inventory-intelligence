import pandas as pd

from sapintel.config import REVERSAL_TYPES, GenConfig
from sapintel.generate import clean_documents, generate


def test_deterministic(small):
    cfg, docs, _, truth = small
    docs2, _, truth2 = generate(cfg)
    pd.testing.assert_frame_equal(docs, docs2)
    pd.testing.assert_frame_equal(truth, truth2)


def test_seed_changes_data(small):
    cfg, docs, _, _ = small
    other, _, _ = generate(GenConfig(seed=cfg.seed + 1, days=cfg.days, n_materials=cfg.n_materials))
    assert not docs["quantity"].head(200).equals(other["quantity"].head(200))


def test_schema_and_ids(small):
    _, docs, master, truth = small
    assert docs["doc_id"].is_unique
    assert docs["posting_datetime"].is_monotonic_increasing
    assert (docs["quantity"] > 0).all()
    assert {"doc_id", "anomaly_type", "original_quantity"} <= set(truth.columns)
    assert set(truth["doc_id"]) <= set(docs["doc_id"])
    assert set(docs["material"]) <= set(master["material"])


def test_reversals_reference_existing_documents(small):
    _, docs, _, truth = small
    rev = docs[docs["movement_type"].isin(REVERSAL_TYPES)]
    orphan_ids = set(truth.loc[truth["anomaly_type"] == "orphan_reversal", "doc_id"])
    normal = rev[~rev["doc_id"].isin(orphan_ids)]
    assert len(normal) > 0
    assert normal["reference_doc"].isin(set(docs["doc_id"])).all()


def test_every_anomaly_type_is_injected(small):
    _, _, _, truth = small
    assert truth["anomaly_type"].nunique() == 5


def test_clean_documents_removes_anomalies(small):
    _, docs, _, truth = small
    clean = clean_documents(docs, truth)
    dropped = set(docs["doc_id"]) - set(clean["doc_id"])
    assert dropped == set(truth.loc[truth["anomaly_type"] != "qty_outlier", "doc_id"])
    out = truth[truth["anomaly_type"] == "qty_outlier"].set_index("doc_id")["original_quantity"]
    restored = clean.set_index("doc_id").loc[out.index, "quantity"]
    assert (restored.to_numpy() == out.to_numpy()).all()
