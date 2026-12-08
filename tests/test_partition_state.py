"""Ручной пример: состояние раздела, слияние, пересчёт центров. Spark не нужен."""
import numpy as np
import pytest

from src.kmeans import _merge, _partition_stats, _update_centers

C = np.array([[0.0, 0.0], [10.0, 10.0]])
P1 = np.array([[1.0, 0.0], [0.0, 2.0], [9.0, 10.0], [10.0, 12.0]])
P2 = np.array([[2.0, 2.0], [11.0, 10.0]])


def stats_of(P, centers, far=False):
    return dict(_partition_stats(iter([(np.arange(len(P)), P)]), centers, far))


def combine(a, b):
    out = dict(a)
    for key, v in b.items():
        out[key] = _merge(out[key], v) if key in out else v
    return out


def test_partition_state_hand_computed():
    s = stats_of(P1, C)
    assert len(s) == 2  # размер состояния: k записей (count, sum[d], cost)
    assert s[0][0] == 2 and np.allclose(s[0][1], [1, 2]) and s[0][2] == pytest.approx(1 + 4)
    assert s[1][0] == 2 and np.allclose(s[1][1], [19, 22]) and s[1][2] == pytest.approx(1 + 4)
    s2 = stats_of(P2, C)
    assert s2[0][0] == 1 and np.allclose(s2[0][1], [2, 2]) and s2[0][2] == pytest.approx(8)
    assert s2[1][0] == 1 and np.allclose(s2[1][1], [11, 10]) and s2[1][2] == pytest.approx(1)


def test_merge_and_recompute_hand_computed():
    st = combine(stats_of(P1, C), stats_of(P2, C))
    assert st[0][0] == 3 and np.allclose(st[0][1], [3, 4]) and st[0][2] == pytest.approx(13)
    assert st[1][0] == 3 and np.allclose(st[1][1], [30, 32]) and st[1][2] == pytest.approx(6)
    new, counts, wcss, empty = _update_centers(C, st, "keep")
    assert counts.sum() == len(P1) + len(P2) and empty == []
    assert np.allclose(new, [[1.0, 4 / 3], [10.0, 32 / 3]])
    assert wcss == pytest.approx(19)


def test_empty_cluster_state_hand_computed():
    C3 = np.vstack([C, [100.0, 100.0]])
    st = combine(stats_of(P1, C3, True), stats_of(P2, C3, True))
    assert st[2][0] == 0 and st[2][2] == 0.0  # пустой кластер: count = 0
    assert st[-1][0] == pytest.approx(8) and np.allclose(st[-1][1], [2, 2])  # самая дальняя точка
    new, counts, _, empty = _update_centers(C3, st, "keep")
    assert empty == [2] and list(counts) == [3, 3, 0] and np.allclose(new[2], [100, 100])
    new, _, _, _ = _update_centers(C3, st, "farthest")
    assert np.allclose(new[2], [2, 2])
