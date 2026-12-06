"""Задание 4: инициализации, кривая локтя, силуэт. Запуск: python -m src.experiments"""
import argparse
import json
from dataclasses import replace
from pathlib import Path

import numpy as np


def silhouette(X, labels, k, chunk=500):
    """Средний силуэт (евклидово расстояние), по блокам: память O(chunk*n)."""
    n = len(X)
    onehot = np.eye(k)[labels]
    sizes = onehot.sum(axis=0)
    sq = np.einsum("ij,ij->i", X, X)
    s = np.zeros(n)
    for i in range(0, n, chunk):
        x = X[i : i + chunk]
        D = np.sqrt(np.maximum(sq[i : i + chunk, None] - 2.0 * x @ X.T + sq[None, :], 0.0))
        sums = D @ onehot
        lab = labels[i : i + chunk]
        idx = np.arange(len(x))
        own = sizes[lab]
        a = np.where(own > 1, sums[idx, lab] / np.maximum(own - 1, 1), 0.0)
        other = sums / np.maximum(sizes, 1)[None, :]
        other[idx, lab] = np.inf
        other[:, sizes == 0] = np.inf
        b = other.min(axis=1)
        s[i : i + chunk] = np.where(own > 1, (b - a) / np.maximum(np.maximum(a, b), 1e-300), 0.0)
    return float(s.mean())


def knee(ks, w):
    """Точка локтя: максимальное удаление кривой от хорды (после нормировки)."""
    ks, w = np.asarray(ks, float), np.asarray(w, float)
    x = (ks - ks[0]) / (ks[-1] - ks[0])
    y = (w - w[-1]) / (w[0] - w[-1])
    return int(ks[int(np.argmax((1.0 - x - y) / np.sqrt(2.0)))])


def _plots(init_df, elbow_df, k_elbow, chosen, out):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(5, 3.5))
    for name, g in init_df.groupby("init"):
        ax.plot(g["seed"], g["wcss"], "o-", label=name)
    ax.set_xlabel("seed"); ax.set_ylabel("final WCSS"); ax.legend(); ax.grid(alpha=0.3)
    ax.set_title("Инициализация: WCSS по seed")
    fig.tight_layout(); fig.savefig(out / "init_comparison.png", dpi=150); plt.close(fig)

    fig, (a1, a2) = plt.subplots(1, 2, figsize=(10, 3.8))
    a1.plot(elbow_df["k"], elbow_df["wcss_best"], "o-", label="лучший из seed")
    a1.errorbar(elbow_df["k"], elbow_df["wcss_mean"], yerr=elbow_df["wcss_std"], fmt="s--", capsize=3, alpha=0.6, label="среднее ± std")
    a1.axvline(k_elbow, ls="--", c="gray", label=f"локоть k={k_elbow}")
    a1.set_xlabel("k"); a1.set_ylabel("WCSS"); a1.legend(); a1.grid(alpha=0.3)
    a2.plot(elbow_df["k"], elbow_df["silhouette"], "o-", c="tab:green")
    a2.axvline(chosen, ls="--", c="gray", label=f"выбран k={chosen}")
    a2.set_xlabel("k"); a2.set_ylabel("силуэт (фиксированная выборка)"); a2.legend(); a2.grid(alpha=0.3)
    fig.tight_layout(); fig.savefig(out / "elbow.png", dpi=150); plt.close(fig)


def main():
    import pandas as pd
    import yaml
    from pyspark.sql import functions as F

    from src.kmeans import KMeansConfig, _assign_chunk, fit, load_points
    from src.spark_utils import get_spark

    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/experiments.yaml")
    ap.add_argument("--kmeans-config", default="configs/kmeans.yaml")
    ap.add_argument("--data-config", default="configs/data.yaml")
    a = ap.parse_args()
    ex = yaml.safe_load(open(a.config))
    kcfg = yaml.safe_load(open(a.kmeans_config))
    dcfg = yaml.safe_load(open(a.data_config))
    base = KMeansConfig(**kcfg["kmeans"])
    base = replace(base, max_iter=ex.get("max_iter", base.max_iter))
    out = Path("results"); out.mkdir(exist_ok=True)

    spark = get_spark("experiments", kcfg["spark"]["cores"], kcfg["spark"]["driver_memory"], base.num_partitions)
    df = spark.read.parquet(dcfg["paths"]["full"]).select("id", F.array(*dcfg["features"]).alias("features"))
    points = load_points(df, base.num_partitions)
    print(f"n={points.n} d={points.dim}", flush=True)

    # ---- A. случайная инициализация против k-means++ -------------------------------
    ic = ex["init_comparison"]
    rows = []
    for init in ("random", "kmeans++"):
        for seed in ic["seeds"]:
            r = fit(points, replace(base, k=ic["k"], init=init, seed=seed))
            rows.append(dict(init=init, seed=seed, k=ic["k"], wcss=r.final_wcss, iterations=r.iterations,
                             stop_reason=r.stop_reason, init_seconds=r.init_seconds,
                             fit_seconds=r.fit_seconds, total_seconds=r.init_seconds + r.fit_seconds))
            print(f"init={init} seed={seed} wcss={r.final_wcss:.1f} iters={r.iterations}", flush=True)
    init_df = pd.DataFrame(rows)
    init_df.to_csv(out / "init_comparison.csv", index=False)
    summ = init_df.groupby("init").agg(
        wcss_mean=("wcss", "mean"), wcss_std=("wcss", "std"), wcss_min=("wcss", "min"), wcss_max=("wcss", "max"),
        iterations_mean=("iterations", "mean"), total_seconds_mean=("total_seconds", "mean")).reset_index()
    summ.to_csv(out / "init_summary.csv", index=False)

    # ---- B. кривая локтя: k x seed (k-means++), лучший запуск хранится для силуэта --
    el = ex["elbow"]
    runs, best = [], {}
    for k in el["k_values"]:
        for seed in el["seeds"]:
            r = fit(points, replace(base, k=k, init=el["init"], seed=seed))
            runs.append(dict(k=k, seed=seed, wcss=r.final_wcss, iterations=r.iterations, stop_reason=r.stop_reason))
            if k not in best or r.final_wcss < best[k].final_wcss:
                best[k] = r
            print(f"k={k} seed={seed} wcss={r.final_wcss:.1f} iters={r.iterations}", flush=True)
    runs_df = pd.DataFrame(runs)
    runs_df.to_csv(out / "elbow_runs.csv", index=False)
    g = runs_df.groupby("k").agg(wcss_best=("wcss", "min"), wcss_mean=("wcss", "mean"),
                                 wcss_std=("wcss", "std"), iterations_mean=("iterations", "mean"),
                                 converged=("stop_reason", lambda x: int((x == "converged_tol").sum()))).reset_index()
    g["wcss_std"] = g["wcss_std"].fillna(0.0)
    g["rel_std"] = g["wcss_std"] / g["wcss_mean"]
    g["drop_per_step"] = (g["wcss_mean"].shift(1) - g["wcss_mean"]) / g["wcss_mean"].shift(1) / g["k"].diff()

    # ---- C. силуэт на одной фиксированной выборке (id % step == 0) -----------------
    step = ex["silhouette"]["sample_step"]
    srows = points.df.where(F.col("id") % step == 0).orderBy("id").collect()  # ограниченная выборка
    X = np.asarray([r[1] for r in srows], dtype=np.float64)
    print(f"silhouette sample: {len(X)} points", flush=True)
    sil, minshare = [], []
    for k in g["k"]:
        C = best[k].centers
        lab, _ = _assign_chunk(X, C, np.einsum("ij,ij->i", C, C))
        sil.append(silhouette(X, lab, k))
        minshare.append(float(np.bincount(lab, minlength=k).min() / len(X)))
    g["silhouette"], g["min_cluster_share_sample"] = sil, minshare
    g.to_csv(out / "elbow_table.csv", index=False)

    # ---- D. выбор k ---------------------------------------------------------------
    ks = [int(k) for k in g["k"]]
    k_elbow = knee(ks, g["wcss_best"].to_numpy())
    cand = [k_elbow, k_elbow + 1] if k_elbow + 1 in ks else [k_elbow - 1, k_elbow]
    s = dict(zip(ks, sil))
    chosen = max(cand, key=lambda k: s[k])
    if abs(s[cand[0]] - s[cand[1]]) < 0.02:  # силуэты неразличимы -> меньший k
        chosen = min(cand)
    sel = dict(k_elbow=k_elbow, candidates=cand, silhouette={str(k): s[k] for k in ks}, chosen_k=chosen,
               rule="elbow on best-of-seeds WCSS; candidates = elbow k and k+1; max silhouette; if |diff|<0.02 take smaller k",
               silhouette_sample_size=int(len(X)), silhouette_sample_rule=f"id % {step} == 0")
    json.dump(sel, open(out / "k_selection.json", "w"), indent=2)

    # профиль кластеров выбранного k (в стандартизованных и исходных единицах)
    sc = json.load(open(dcfg["paths"]["scaler"]))
    mean = np.array([sc["mean"][c] for c in dcfg["features"]]); std = np.array([sc["std"][c] for c in dcfg["features"]])
    b = best[chosen]
    prof = pd.DataFrame({"cluster": range(chosen), "count": b.final_counts})
    prof["share"] = prof["count"] / points.n
    for j, c in enumerate(dcfg["features"]):
        prof[f"{c}_scaled"] = b.centers[:, j]
        prof[f"{c}_raw"] = b.centers[:, j] * std[j] + mean[j]
    prof.to_csv(out / "cluster_profile.csv", index=False)

    _plots(init_df, g, k_elbow, chosen, out)
    print("\n== init summary =="); print(summ.to_string(index=False))
    print("\n== elbow table =="); print(g.round(4).to_string(index=False))
    print(f"\nelbow k={k_elbow}, candidates={cand}, chosen k={chosen}")
    spark.stop()


if __name__ == "__main__":
    main()
