import pandas as pd

from sapintel import anomaly
from sapintel.config import DetectConfig


def test_detect_shape(small):
    _, docs, _, _ = small
    det = anomaly.detect(docs, DetectConfig())
    assert len(det) == len(docs)
    assert (det["doc_id"].to_numpy() == docs["doc_id"].to_numpy()).all()
    assert det["if_score"].notna().all()


def test_rules_catch_most_injected_anomalies(small):
    _, docs, _, truth = small
    det = anomaly.detect(docs, DetectConfig())
    overall, by_type, _ = anomaly.evaluate(det, truth)
    rules = overall.set_index("method").loc["rules"]
    assert rules["recall"] > 0.6
    assert rules["precision"] > 0.4
    by_type = by_type.set_index("anomaly_type")
    for kind in ("orphan_reversal", "burst_501", "offhours"):
        assert by_type.loc[kind, "recall_rules"] > 0.9


def test_cleaning_does_not_touch_unflagged_documents(small):
    _, docs, _, _ = small
    det = anomaly.detect(docs, DetectConfig())
    cleaned = anomaly.apply_cleaning(docs, det)
    assert len(cleaned) <= len(docs)
    kept = docs[docs["doc_id"].isin(cleaned["doc_id"])].set_index("doc_id")
    cleaned = cleaned.set_index("doc_id")
    untouched = ~det.set_index("doc_id").loc[cleaned.index, "rules_flag"]
    pd.testing.assert_series_equal(kept.loc[untouched[untouched].index, "quantity"],
                                   cleaned.loc[untouched[untouched].index, "quantity"])


def test_orphan_reversal_rule_on_handmade_data():
    docs = pd.DataFrame({
        "doc_id": ["1", "2", "3"],
        "posting_datetime": pd.to_datetime(["2024-01-01 10:00", "2024-01-02 10:00", "2024-01-03 10:00"]),
        "plant": "P101", "storage_location": "0001", "material": "M1",
        "movement_type": ["101", "102", "102"], "quantity": [10.0, 10.0, 10.0],
        "uom": "PC", "user": "u", "reference_doc": [None, "1", "999"], "po_number": [None] * 3,
    })
    rules = anomaly.apply_rules(docs, DetectConfig())
    assert rules["orphan_reversal"].tolist() == [False, False, True]
