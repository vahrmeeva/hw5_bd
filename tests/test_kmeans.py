import numpy as np
import pytest

from src.kmeans import KMeansConfig, _assign_chunk, fit, load_points, lloyd_local, write_predictions


def cfg(**kw):
    base = dict(k=2, seed=1, tol=1e-9, max_iter=100, init="kmeans++", num_partitions=4)
    base.update(kw)
    return KMeansConfig(**base)


# 1. один очевидный кластер
def test_one_obvious_cluster(make_points):
    rng = np.random.default_rng(0)
    X = np.array([1.0, 2.0, 3.0]) + rng.normal(0, 0.5, (200, 3))
    res = fit(make_points(X), cfg(k=1, init="random"))
    mean = X.mean(axis=0)
    assert np.allclose(res.centers[0], mean, atol=1e-9)
    assert res.final_wcss == pytest.approx(((X - mean) ** 2).sum(), rel=1e-9)
    assert res.final_counts == [200]
    assert res.stop_reason == "converged_tol"


# 2. два хорошо разделённых кластера
@pytest.mark.parametrize("init", ["random", "kmeans++"])
def test_two_separated_clusters(make_points, init):
    rng = np.random.default_rng(1)
    A = rng.normal(0, 1, (60, 2))
    B = rng.normal(100, 1, (40, 2))
    res = fit(make_points(np.vstack([A, B])), cfg(init=init, seed=3))
    got = res.centers[np.argsort(res.centers[:, 0])]
    assert np.allclose(got, [A.mean(axis=0), B.mean(axis=0)], atol=1e-8)
    assert sorted(res.final_counts) == [40, 60]


# 3. одинаковые точки
def test_identical_points(make_points):
    X = np.tile([2.0, 2.0], (50, 1))
    res = fit(make_points(X), cfg(k=1, init="random"))
    assert np.allclose(res.centers, [[2.0, 2.0]])
    assert res.final_wcss == pytest.approx(0.0, abs=1e-12)


@pytest.mark.parametrize("init", ["random", "kmeans++"])
def test_identical_points_k_gt_distinct(make_points, init):
    X = np.tile([2.0, 2.0], (50, 1))
    with pytest.raises(ValueError):
        fit(make_points(X), cfg(k=2, init=init))


# 4. пустой вход
def test_empty_input(spark):
    df = spark.createDataFrame([], "id long, features array<double>")
    with pytest.raises(ValueError, match="empty"):
        load_points(df, 4)


# 5. кластер без назначенных точек
def test_empty_cluster_keep(make_points):
    rng = np.random.default_rng(2)
    X = np.vstack([rng.normal(0, 1, (50, 2)), rng.normal(10, 1, (50, 2))])
    C0 = np.array([[0.0, 0.0], [10.0, 10.0], [1000.0, 1000.0]])
    res = fit(make_points(X), cfg(k=3, empty_policy="keep"), init_centers=C0)
    assert res.final_counts[2] == 0
    assert np.allclose(res.centers[2], [1000.0, 1000.0])  # центр сохранён
    assert sum(res.final_counts) == len(X)
    assert res.history[0]["empty_clusters"] == 1


def test_empty_cluster_farthest(make_points):
    rng = np.random.default_rng(2)
    X = np.vstack([rng.normal(0, 1, (50, 2)), rng.normal(10, 1, (50, 2))])
    C0 = np.array([[0.0, 0.0], [10.0, 10.0], [1000.0, 1000.0]])
    res = fit(make_points(X), cfg(k=3, empty_policy="farthest"), init_centers=C0)
    assert res.history[0]["empty_clusters"] == 1
    assert res.final_counts[2] > 0  # центр переехал в данные
    assert sum(res.final_counts) == len(X)
    assert np.isfinite(res.centers).all()


# 6. NaN или бесконечность
@pytest.mark.parametrize("bad", [float("nan"), float("inf"), float("-inf")])
def test_non_finite_rejected(make_points, bad):
    X = np.random.default_rng(3).normal(size=(20, 3))
    X[7, 1] = bad
    with pytest.raises(ValueError, match="NaN|infinite"):
        make_points(X)


# 7. локальный и распределённый результаты совпадают
def test_local_matches_distributed(make_points, spark, tmp_path):
    rng = np.random.default_rng(4)
    X = np.vstack([rng.normal(c, 1.0, (150, 3)) for c in (0, 6, 12)])
    C0 = X[[0, 200, 400]].copy()
    res = fit(make_points(X), cfg(k=3), init_centers=C0)
    Cl, wcss_hist = lloyd_local(X, C0, tol=1e-9, max_iter=100)

    assert np.allclose(res.centers, Cl, atol=1e-8)
    m = min(len(wcss_hist), len(res.history))
    assert np.allclose([h["WCSS"] for h in res.history[:m]], wcss_hist[:m], rtol=1e-9)
    assert all(h["counts_total"] == len(X) for h in res.history)  # инвариант счётчиков

    lab, dist = _assign_chunk(X, res.centers, np.einsum("ij,ij->i", res.centers, res.centers))
    assert res.final_wcss == pytest.approx(float(dist.sum()), rel=1e-9)

    path = str(tmp_path / "pred.parquet")
    write_predictions(make_points(X), res.centers, path)
    got = {r["id"]: r["cluster"] for r in spark.read.parquet(path).collect()}
    assert len(got) == len(X)
    assert all(got[i] == lab[i] for i in range(len(X)))


# 8. воспроизводимость при одном seed
@pytest.mark.parametrize("init", ["random", "kmeans++"])
def test_reproducible_same_seed(make_points, init):
    rng = np.random.default_rng(5)
    X = np.vstack([rng.normal(c, 1.5, (120, 4)) for c in (0, 5, 10, 15)])
    c = cfg(k=4, init=init, seed=11)
    r1 = fit(make_points(X), c)
    r2 = fit(make_points(X), c)  # заново загруженные и разбитые данные
    assert np.allclose(r1.centers, r2.centers, rtol=1e-9, atol=1e-12)
    assert [h["WCSS"] for h in r1.history] == pytest.approx([h["WCSS"] for h in r2.history], rel=1e-9)
    assert r1.iterations == r2.iterations
