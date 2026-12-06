"""Распределённый K-Means (итерация Ллойда) на PySpark без MLlib.

Контракт: вход - DataFrame с колонками id и features (array<double>).
Точки остаются на исполнителях (кешированные numpy-блоки по разделам),
на драйвер приходят только k центров и k агрегатов (count, sum, cost).
"""
from __future__ import annotations

import csv
import json
import time
from dataclasses import dataclass, asdict
from pathlib import Path

import numpy as np

CHUNK = 50_000
INIT_METHODS = ("random", "kmeans++")
EMPTY_POLICIES = ("keep", "farthest")


@dataclass
class KMeansConfig:
    k: int = 8
    seed: int = 42
    tol: float = 1e-4            # остановка: max сдвиг центра <= tol
    max_iter: int = 50
    init: str = "kmeans++"       # "random" | "kmeans++"
    num_partitions: int = 8
    empty_policy: str = "keep"   # "keep" | "farthest"
    wcss_rel_tol: float = 1e-9   # допуск на невозрастание WCSS


@dataclass
class KMeansResult:
    centers: np.ndarray
    history: list
    stop_reason: str
    iterations: int
    final_wcss: float
    final_counts: list
    init_seconds: float
    fit_seconds: float
    config: dict


class Points:
    def __init__(self, df, blocks, n, dim):
        self.df, self.blocks, self.n, self.dim = df, blocks, n, dim

    def unpersist(self):
        self.blocks.unpersist()
        self.df.unpersist()


# ----------------------------------------------------------------- подготовка
def _to_block(rows):
    ids, feats = [], []
    for r in rows:
        ids.append(r[0])
        feats.append(r[1])
    if ids:
        yield np.asarray(ids, dtype=np.int64), np.asarray(feats, dtype=np.float64)


def load_points(df, num_partitions, features_col="features"):
    """Проверка, фиксированное разбиение, кеширование и материализация."""
    from pyspark.sql import functions as F

    inf = float("inf")
    sel = df.select(F.col("id"), F.col(features_col).cast("array<double>").alias("features"))
    # хеш-разбиение по id + сортировка внутри раздела => порядок строк воспроизводим
    pts = sel.repartition(num_partitions, "id").sortWithinPartitions("id").cache()
    n = pts.count()  # материализует кеш до измеряемых итераций
    if n == 0:
        pts.unpersist()
        raise ValueError("empty input: no rows")
    bad = (
        pts.where(
            F.col("id").isNull()
            | F.col("features").isNull()
            | F.exists(
                "features",
                lambda x: x.isNull() | F.isnan(x) | (x == F.lit(inf)) | (x == F.lit(-inf)),
            )
        )
        .limit(1)
        .count()
    )
    if bad:
        pts.unpersist()
        raise ValueError("features/id contain null, NaN or infinite values")
    lo, hi = pts.agg(F.min(F.size("features")), F.max(F.size("features"))).first()
    if lo != hi or lo == 0:
        pts.unpersist()
        raise ValueError(f"inconsistent or zero vector dimension: {lo}..{hi}")
    blocks = pts.rdd.mapPartitions(_to_block).cache()
    blocks.count()
    return Points(pts, blocks, n, int(lo))


# ------------------------------------------------------------ локальные куски
def _d2(x, C, c2=None):
    if c2 is None:
        c2 = np.einsum("ij,ij->i", C, C)
    d2 = np.einsum("ij,ij->i", x, x)[:, None] - 2.0 * (x @ C.T) + c2[None, :]
    np.maximum(d2, 0.0, out=d2)
    return d2


def _assign_chunk(x, C, c2):
    d2 = _d2(x, C, c2)
    lab = d2.argmin(axis=1)  # при ничьей берётся меньший индекс: воспроизводимо
    return lab, d2[np.arange(len(x)), lab]


def _partition_stats(blocks, C, farthest):
    """Агрегаты раздела: для каждого кластера (count, sum, cost); O(k*d) состояния."""
    k, d = C.shape
    c2 = np.einsum("ij,ij->i", C, C)
    counts = np.zeros(k, dtype=np.int64)
    sums = np.zeros((k, d))
    costs = np.zeros(k)
    far_d, far_x, seen = -1.0, None, False
    for _, X in blocks:
        seen = True
        for s in range(0, len(X), CHUNK):
            x = X[s : s + CHUNK]
            lab, dist = _assign_chunk(x, C, c2)
            counts += np.bincount(lab, minlength=k)
            costs += np.bincount(lab, weights=dist, minlength=k)
            for c in np.unique(lab):
                sums[c] += x[lab == c].sum(axis=0)
            if farthest:
                j = int(dist.argmax())
                if dist[j] > far_d:
                    far_d, far_x = float(dist[j]), x[j].copy()
    if not seen:
        return
    for c in range(k):
        yield c, (int(counts[c]), sums[c].copy(), float(costs[c]))
    if far_x is not None:
        yield -1, (far_d, far_x)


def _merge(a, b):
    if len(a) == 2:  # (расстояние, точка): берём самую дальнюю
        return a if a[0] >= b[0] else b
    return a[0] + b[0], a[1] + b[1], a[2] + b[2]


def _assign_rows(blocks, C):
    c2 = np.einsum("ij,ij->i", C, C)
    for ids, X in blocks:
        for s in range(0, len(X), CHUNK):
            lab, dist = _assign_chunk(X[s : s + CHUNK], C, c2)
            yield from zip(ids[s : s + CHUNK].tolist(), lab.tolist(), dist.tolist())


# ------------------------------------------------------------- задания Spark
def _stats_job(points, centers, farthest=False):
    """Один проход: broadcast центров -> агрегаты по разделам -> reduceByKey -> collectAsMap."""
    bc = points.blocks.context.broadcast(np.asarray(centers, dtype=np.float64))
    far = bool(farthest)
    try:
        return (
            points.blocks.mapPartitions(lambda it: _partition_stats(it, bc.value, far))
            .reduceByKey(_merge)
            .collectAsMap()  # k агрегатов (+1 для farthest)
        )
    finally:
        bc.destroy()


def _update_centers(centers, stats, policy):
    k, d = centers.shape
    new = centers.copy()
    counts = np.zeros(k, dtype=np.int64)
    wcss = 0.0
    for c in range(k):
        cnt, s, cost = stats[c]
        counts[c] = cnt
        wcss += cost
        if cnt > 0:
            new[c] = s / cnt
    empty = [c for c in range(k) if counts[c] == 0]
    if empty and policy == "farthest" and -1 in stats:
        new[empty[0]] = stats[-1][1]  # пустой центр -> самая дальняя точка (один за итерацию)
    return new, counts, wcss, empty


# ------------------------------------------------------------- инициализация
def init_random(points, k, seed):
    rows = points.df.rdd.takeSample(False, k, seed)  # на драйвер приходят k точек
    C = np.asarray([r[1] for r in rows], dtype=np.float64)
    if len(C) < k or len(np.unique(C, axis=0)) < k:
        raise ValueError("cannot pick k distinct initial centers (n < k or duplicates)")
    return C


def _kpp_round(points, centers, seed, r):
    """Один выбор k-means++: точка с вероятностью ~ D(x)^2 (ключ Эфраимидиса-Спиракиса)."""
    bc = points.blocks.context.broadcast(centers)

    def best(idx, it):
        rng = np.random.default_rng([seed, r, idx])
        C = bc.value
        out = None
        for _, X in it:
            if len(C):
                w = _d2(X, C).min(axis=1)
                w[w < 1e-10 * (1.0 + np.einsum("ij,ij->i", X, X))] = 0.0
            else:
                w = np.ones(len(X))
            u = np.clip(rng.random(len(X)), 1e-300, None)
            with np.errstate(divide="ignore"):
                key = np.where(w > 0, np.log(u) / np.where(w > 0, w, 1.0), -np.inf)
            j = int(key.argmax())
            if out is None or key[j] > out[0]:
                out = (float(key[j]), X[j].copy())
        if out is not None:
            yield out

    try:
        res = points.blocks.mapPartitionsWithIndex(best).reduce(
            lambda a, b: a if a[0] >= b[0] else b
        )
    finally:
        bc.destroy()
    if not np.isfinite(res[0]):
        raise ValueError("fewer than k distinct points: k-means++ cannot continue")
    return res[1]


def init_kmeanspp(points, k, seed):
    centers = np.empty((0, points.dim))
    for r in range(k):
        centers = np.vstack([centers, _kpp_round(points, centers, seed, r)])
    return centers


# ----------------------------------------------------------------- обучение
def fit(points, cfg, init_centers=None, out_dir=None):
    if cfg.init not in INIT_METHODS:
        raise ValueError(f"init must be one of {INIT_METHODS}")
    if cfg.empty_policy not in EMPTY_POLICIES:
        raise ValueError(f"empty_policy must be one of {EMPTY_POLICIES}")
    if not 1 <= cfg.k <= points.n:
        raise ValueError("k must satisfy 1 <= k <= n")

    t0 = time.perf_counter()
    if init_centers is not None:
        centers = np.asarray(init_centers, dtype=np.float64).copy()
        if centers.shape != (cfg.k, points.dim):
            raise ValueError(f"init_centers must have shape {(cfg.k, points.dim)}")
    elif cfg.init == "random":
        centers = init_random(points, cfg.k, cfg.seed)
    else:
        centers = init_kmeanspp(points, cfg.k, cfg.seed)
    init_seconds = time.perf_counter() - t0

    history, prev_wcss, stop_reason = [], None, "max_iter"
    t_fit = time.perf_counter()
    try:
        for it in range(1, cfg.max_iter + 1):
            t_it = time.perf_counter()
            stats = _stats_job(points, centers, cfg.empty_policy == "farthest")
            new, counts, wcss, empty = _update_centers(centers, stats, cfg.empty_policy)

            # инварианты
            if int(counts.sum()) != points.n:
                raise RuntimeError(f"sum of counts {counts.sum()} != n {points.n}")
            if new.shape != centers.shape or not np.isfinite(new).all():
                raise RuntimeError("non-finite or wrong-shaped centers")
            if prev_wcss is not None and wcss > prev_wcss * (1 + cfg.wcss_rel_tol) + 1e-12:
                raise RuntimeError(f"WCSS increased: {prev_wcss} -> {wcss}")

            shift = float(np.sqrt(((new - centers) ** 2).sum(axis=1)).max())
            history.append(
                {
                    "iteration": it,
                    "WCSS": wcss,  # относится к центрам ДО обновления на этой итерации
                    "center_shift": shift,
                    "elapsed_seconds": time.perf_counter() - t_it,  # время итерации
                    "counts_total": int(counts.sum()),
                    "empty_clusters": len(empty),
                    "wcss_centers": "input_of_iteration",
                }
            )
            prev_wcss, centers = wcss, new
            if shift <= cfg.tol:
                stop_reason = "converged_tol"
                break
    except Exception:
        if out_dir:
            Path(out_dir).mkdir(parents=True, exist_ok=True)
            with open(Path(out_dir) / "centers_failed.json", "w") as f:
                json.dump({"centers": centers.tolist(), "history": history}, f)
        raise
    fit_seconds = time.perf_counter() - t_fit

    # итоговая оценка по финальным центрам
    stats = _stats_job(points, centers)
    final_counts = [int(stats[c][0]) for c in range(cfg.k)]
    final_wcss = float(sum(stats[c][2] for c in range(cfg.k)))
    if sum(final_counts) != points.n:
        raise RuntimeError("final counts do not sum to n")
    return KMeansResult(
        centers, history, stop_reason, len(history), final_wcss, final_counts,
        init_seconds, fit_seconds, asdict(cfg),
    )


# -------------------------------------------------------------------- выход
def save_results(res, centers_path, history_path):
    Path(centers_path).parent.mkdir(parents=True, exist_ok=True)
    with open(centers_path, "w") as f:
        json.dump(
            {
                "config": res.config,
                "k": len(res.centers),
                "dim": int(res.centers.shape[1]),
                "stop_reason": res.stop_reason,
                "iterations": res.iterations,
                "final_wcss": res.final_wcss,
                "final_wcss_refers_to": "final centers (extra pass after last update)",
                "history_wcss_refers_to": "centers entering each iteration (before update)",
                "final_counts": res.final_counts,
                "init_seconds": res.init_seconds,
                "fit_seconds": res.fit_seconds,
                "centers": res.centers.tolist(),
            },
            f, indent=2,
        )
    Path(history_path).parent.mkdir(parents=True, exist_ok=True)
    with open(history_path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(res.history[0].keys()))
        w.writeheader()
        w.writerows(res.history)


def write_predictions(points, centers, path):
    from pyspark.sql import types as T

    spark = points.df.sparkSession
    bc = points.blocks.context.broadcast(np.asarray(centers, dtype=np.float64))
    schema = T.StructType(
        [
            T.StructField("id", T.LongType()),
            T.StructField("cluster", T.IntegerType()),
            T.StructField("dist2", T.DoubleType()),
        ]
    )
    try:
        rdd = points.blocks.mapPartitions(lambda it: _assign_rows(it, bc.value))
        spark.createDataFrame(rdd, schema).write.mode("overwrite").parquet(path)
    finally:
        bc.destroy()


# ------------------------------------------------- локальный эталон (для тестов)
def lloyd_local(X, centers, tol=1e-4, max_iter=50, empty_policy="keep"):
    X = np.asarray(X, dtype=np.float64)
    C = np.asarray(centers, dtype=np.float64).copy()
    wcss_hist = []
    for _ in range(max_iter):
        lab, dist = _assign_chunk(X, C, np.einsum("ij,ij->i", C, C))
        new = C.copy()
        counts = np.bincount(lab, minlength=len(C))
        for c in range(len(C)):
            if counts[c] > 0:
                new[c] = X[lab == c].mean(axis=0)
        empty = np.flatnonzero(counts == 0)
        if len(empty) and empty_policy == "farthest":
            new[empty[0]] = X[int(dist.argmax())]
        wcss_hist.append(float(dist.sum()))
        shift = float(np.sqrt(((new - C) ** 2).sum(axis=1)).max())
        C = new
        if shift <= tol:
            break
    return C, wcss_hist