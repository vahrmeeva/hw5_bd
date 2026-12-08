import hashlib
from pathlib import Path

import numpy as np
import pandas as pd

from src.kmeans import KMeansConfig, fit, lloyd_local

CONTROL = Path("tests/data/control_10k.csv")
CHECKSUM = Path("results/control_checksum.txt")
COLS = [f"f{i}" for i in range(8)]


def test_control_set_checksum():
    expected = CHECKSUM.read_text().split()[0]
    assert hashlib.sha256(CONTROL.read_bytes()).hexdigest() == expected


def test_control_set_local_vs_distributed(make_points):
    X = pd.read_csv(CONTROL)[COLS].to_numpy()
    assert 0 < len(X) <= 10_000 and np.isfinite(X).all()
    C0 = X[:6].copy()
    cfg = KMeansConfig(k=6, tol=1e-9, max_iter=200, num_partitions=4)
    res = fit(make_points(X), cfg, init_centers=C0)
    Cl, _ = lloyd_local(X, C0, tol=1e-9, max_iter=200)
    assert np.allclose(res.centers, Cl, atol=1e-8)
    assert sum(res.final_counts) == len(X)
    assert all(h["counts_total"] == len(X) for h in res.history)
