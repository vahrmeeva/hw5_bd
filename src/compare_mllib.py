"""Задание 5: сравнение с Spark MLlib.
Запуск (по процессу на реализацию и N):
    python -m src.compare_mllib --impl ours  --n 1000000
    python -m src.compare_mllib --impl mllib --n 1000000
    python -m src.compare_mllib --summarize
"""
import argparse
import os
import threading
import time
from dataclasses import replace
from pathlib import Path

import numpy as np

from src.experiments import silhouette
from src.kmeans import KMeansConfig, _assign_chunk

RAW = Path("results/raw_measurements.csv")
SEEDS = list(range(20))


class PeakMem:
    """Пиковая суммарная RSS дерева процессов (драйвер + JVM + Python-воркеры), МБ."""

    def __enter__(self):
        import psutil

        self.psutil = psutil
        self.proc = psutil.Process(os.getpid())
        self.peak = 0
        self.stop = threading.Event()

        def loop():
            while not self.stop.is_set():
                rss = 0
                try:
                    for q in [self.proc] + self.proc.children(recursive=True):
                        try:
                            rss += q.memory_info().rss
                        except psutil.Error:
                            pass
                except psutil.Error:
                    pass
                self.peak = max(self.peak, rss)
                time.sleep(0.2)

        self.t = threading.Thread(target=loop, daemon=True)
        self.t.start()
        return self

    def __exit__(self, *a):
        self.stop.set()
        self.t.join()

    @property
    def peak_mb(self):
        return self.peak / 2**20


def assign_sum_ours(points, centers):
    """Назначить кластер каждой точке и свернуть в сумму меток (то же действие, что у MLlib)."""
    bc = points.blocks.context.broadcast(np.asarray(centers, dtype=np.float64))

    def part(it):
        C = bc.value
        c2 = np.einsum("ij,ij->i", C, C)
        s = 0
        for _, X in it:
            for i in range(0, len(X), 50_000):
                lab, _d = _assign_chunk(X[i : i + 50_000], C, c2)
                s += int(lab.sum())
        yield s

    try:
        return sum(points.blocks.mapPartitions(part).collect())
    finally:
        bc.destroy()


def sample_matrix(df, cols, step):
    from pyspark.sql import functions as F

    rows = df.where(F.col("id") % step == 0).orderBy("id").select(*cols).collect()
    return np.asarray([list(r) for r in rows], dtype=np.float64)


def sil_of(X, centers):
    C = np.asarray(centers, dtype=np.float64)
    lab, _ = _assign_chunk(X, C, np.einsum("ij,ij->i", C, C))
    return silhouette(X, lab, len(C))


def run_ours(df, cols, kc, X, base):
    from pyspark.sql import functions as F
    from src.kmeans import fit, load_points

    vec = df.select("id", F.array(*cols).alias("features"))
    t = time.perf_counter()
    points = load_points(vec, kc.num_partitions)
    prep = time.perf_counter() - t
    fit(points, replace(kc, seed=0))  # прогрев
    assign_sum_ours(points, np.zeros((kc.k, points.dim)))
    rows = []
    for rep, seed in enumerate(SEEDS, 1):
        r = fit(points, replace(kc, seed=seed))
        t = time.perf_counter()
        assign_sum_ours(points, r.centers)
        assign = time.perf_counter() - t
        rows.append(dict(base, seed=seed, repeat=rep, iterations=r.iterations, stop_reason=r.stop_reason,
                         prep_seconds=prep, init_seconds=r.init_seconds, fit_seconds=r.fit_seconds,
                         train_seconds=r.init_seconds + r.fit_seconds, assign_seconds=assign,
                         wcss=r.final_wcss, silhouette=sil_of(X, r.centers), mllib_training_cost=np.nan))
    points.unpersist()
    return rows, None


def run_mllib(df, cols, kc, X, base):
    from pyspark.ml.clustering import KMeans
    from pyspark.ml.feature import VectorAssembler
    from pyspark.sql import functions as F

    t = time.perf_counter()
    d = (VectorAssembler(inputCols=cols, outputCol="features").transform(df).select("id", "features")
         .repartition(kc.num_partitions, "id").sortWithinPartitions("id").cache())
    d.count()
    prep = time.perf_counter() - t

    def one(seed):
        est = KMeans(k=kc.k, seed=seed, maxIter=kc.max_iter, tol=kc.tol, initMode="k-means||",
                     distanceMeasure="euclidean", featuresCol="features", predictionCol="prediction")
        t0 = time.perf_counter()
        model = est.fit(d)
        train = time.perf_counter() - t0
        t0 = time.perf_counter()
        model.transform(d).agg(F.sum("prediction")).collect()
        return model, train, time.perf_counter() - t0

    one(0)  # прогрев
    rows, centers = [], []
    for rep, seed in enumerate(SEEDS, 1):
        model, train, assign = one(seed)
        C = np.asarray(model.clusterCenters(), dtype=np.float64)
        centers.append(C)
        it = int(model.summary.numIter)
        rows.append(dict(base, seed=seed, repeat=rep, iterations=it,
                         stop_reason="max_iter" if it >= kc.max_iter else "converged_tol",
                         prep_seconds=prep, init_seconds=np.nan, fit_seconds=np.nan, train_seconds=train,
                         assign_seconds=assign, wcss=np.nan, silhouette=sil_of(X, C),
                         mllib_training_cost=float(model.summary.trainingCost)))
    d.unpersist()
    return rows, centers


def main():
    import pandas as pd
    import yaml

    from src.spark_utils import get_spark

    ap = argparse.ArgumentParser()
    ap.add_argument("--impl", choices=["ours", "mllib"])
    ap.add_argument("--n", type=int, default=1_000_000)
    ap.add_argument("--summarize", action="store_true")
    ap.add_argument("--kmeans-config", default="configs/kmeans.yaml")
    ap.add_argument("--data-config", default="configs/data.yaml")
    a = ap.parse_args()
    if a.summarize:
        return summarize()

    kcfg = yaml.safe_load(open(a.kmeans_config))
    dcfg = yaml.safe_load(open(a.data_config))
    kc = KMeansConfig(**kcfg["kmeans"])
    cols = dcfg["features"]
    spark = get_spark("compare_" + a.impl, kcfg["spark"]["cores"], kcfg["spark"]["driver_memory"], kc.num_partitions)
    from pyspark.sql import functions as F

    df = spark.read.parquet(dcfg["paths"]["full"]).select("id", *cols).where(F.col("id") < a.n)
    X = sample_matrix(df, cols, max(1, a.n // 4000))  # одна и та же выборка для обеих реализаций
    base = dict(impl="pyspark_own" if a.impl == "ours" else "spark_mllib", n=a.n, d=len(cols), k=kc.k,
                partitions=kc.num_partitions, tol=kc.tol, max_iter=kc.max_iter)

    with PeakMem() as pm:  # подготовка + прогрев + измеряемые запуски
        rows, centers = (run_ours if a.impl == "ours" else run_mllib)(df, cols, kc, X, base)
    for r in rows:
        r["peak_mem_mb"] = pm.peak_mb

    if centers is not None:  # WCSS для центров MLlib считаем нашей функцией (одинаковая метрика)
        from src.kmeans import _stats_job, load_points

        pts = load_points(df.select("id", F.array(*cols).alias("features")), kc.num_partitions)
        for r, C in zip(rows, centers):
            st = _stats_job(pts, C)
            r["wcss"] = float(sum(st[c][2] for c in range(kc.k)))
        pts.unpersist()

    new = pd.DataFrame(rows)
    RAW.parent.mkdir(exist_ok=True)
    if RAW.exists():
        old = pd.read_csv(RAW)
        old = old[~((old["impl"] == base["impl"]) & (old["n"] == a.n))]
        new = pd.concat([old, new], ignore_index=True)
    new.to_csv(RAW, index=False)
    print(new[(new["impl"] == base["impl"]) & (new["n"] == a.n)][
        ["seed", "iterations", "train_seconds", "assign_seconds", "wcss", "silhouette", "peak_mem_mb"]].round(3).to_string(index=False))
    spark.stop()


def summarize():
    import pandas as pd

    raw = pd.read_csv(RAW)
    out = []
    for (impl, n), d in raw.groupby(["impl", "n"]):
        out.append(dict(
            impl=impl, N=int(n), d=int(d["d"].iloc[0]), k=int(d["k"].iloc[0]), partitions=int(d["partitions"].iloc[0]),
            runs=len(d), converged=int(d["stop_reason"].isin(["converged_tol"]).sum()),
            iterations_median=d["iterations"].median(),
            train_s_median=d["train_seconds"].median(), train_s_min=d["train_seconds"].min(), train_s_max=d["train_seconds"].max(),
            assign_s_median=d["assign_seconds"].median(), prep_s=d["prep_seconds"].median(),
            wcss_median=d["wcss"].median(), wcss_min=d["wcss"].min(), wcss_max=d["wcss"].max(),
            silhouette_median=d["silhouette"].median(), peak_mem_mb=d["peak_mem_mb"].iloc[0]))
    res = pd.DataFrame(out).sort_values(["N", "impl"], ascending=[False, True])
    res.to_csv("results/mllib_comparison.csv", index=False)
    print(res.round(3).to_string(index=False))


if __name__ == "__main__":
    main()
