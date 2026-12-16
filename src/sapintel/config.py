"""Shared constants and configuration objects for the pipeline."""
from __future__ import annotations

from dataclasses import dataclass

# SAP MM/WM movement types used by the simulator.
MOVEMENT_TYPES = {
    "101": "Goods receipt for purchase order",
    "102": "Reversal of goods receipt (101)",
    "261": "Goods issue to production order",
    "262": "Reversal of goods issue (261)",
    "601": "Goods issue for delivery",
    "501": "Receipt without purchase order",
    "502": "Reversal of receipt without purchase order (501)",
}
ISSUE_TYPES = ("261", "601")
ISSUE_REVERSAL_TYPES = ("262",)
REVERSAL_TYPES = ("102", "262", "502")

# Material category -> (issue movement type, unit of measure, typical daily demand)
CATEGORIES = {
    "Raw material": ("261", "KG", 220.0),
    "Packaging": ("261", "PC", 120.0),
    "Chemical": ("261", "L", 90.0),
    "Spare part": ("261", "PC", 6.0),
    "Finished goods": ("601", "CAR", 60.0),
}

ANOMALY_TYPES = (
    "qty_outlier",
    "duplicate",
    "orphan_reversal",
    "burst_501",
    "offhours",
)


@dataclass(frozen=True)
class GenConfig:
    """Settings for the synthetic data generator."""

    seed: int = 42
    start: str = "2024-01-01"
    days: int = 730
    n_materials: int = 30
    plants: tuple = ("P101", "P102", "P103")
    anomaly_rate: float = 0.004  # injected anomalies as a share of normal documents


@dataclass(frozen=True)
class DetectConfig:
    """Thresholds for the anomaly detectors."""

    outlier_z: float = 4.0  # modified z-score on log quantity
    mad_floor: float = 0.15  # lower bound for the log-scale MAD
    min_group: int = 30  # minimum documents in a series before the outlier rule applies
    min_qty_ratio: float = 3.0  # outlier must also be this many times the series median
    min_dup_qty: float = 10.0  # repeats of tiny quantities are usually genuine, so they are ignored
    burst_min: int = 4  # 501 documents per material-plant-day
    night_end: int = 5  # postings before this hour count as night postings
    offhours_qty_ratio: float = 1.5
    if_contamination: float = 0.01
    seed: int = 42
