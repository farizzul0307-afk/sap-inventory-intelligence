import pytest

from sapintel.config import GenConfig
from sapintel.generate import generate


@pytest.fixture(scope="session")
def small():
    """A small, fast dataset shared by the tests."""
    cfg = GenConfig(seed=7, days=240, n_materials=10)
    docs, master, truth = generate(cfg)
    return cfg, docs, master, truth
