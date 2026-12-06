"""Генерация, очистка и масштабирование данных. Запуск: python -m src.prepare_data"""
import hashlib, json
from pathlib import Path
import numpy as np, pandas as pd, yaml


def generate(cfg):
    g = cfg["generator"]
    rng = np.random.default_rng(g["seed"])
    n, d, c = g["n_rows"], g["n_features"], g["n_true_clusters"]
    lo, hi = g["center_box"]
    centers = rng.uniform(lo, hi, (c, d))
    weights = rng.dirichlet(np.ones(c) * 5)
    labels = rng.choice(c, size=n, p=weights)
    X = centers[labels] + rng.normal(0, g["cluster_std"], (n, d))
    m = int(n * g["outlier_fraction"])
    idx = rng.choice(n, m, replace=False)
    X[idx] += rng.normal(0, g["outlier_scale"], (m, d))
    return X, rng


def main(config_path="configs/data.yaml"):
    cfg = yaml.safe_load(open(config_path))
    cols, pp = cfg["features"], cfg["preprocessing"]
    X, rng = generate(cfg)
    df = pd.DataFrame(X, columns=cols)
    df.insert(0, cfg["id_column"], np.arange(len(df), dtype=np.int64))
    n_raw = len(df)

    # 1) NaN / inf -> drop
    finite = np.isfinite(df[cols].to_numpy()).all(axis=1)
    df = df[finite].reset_index(drop=True)
    n_dropped = n_raw - len(df)

    # 2) рабочая часть (по ней учим clip и scaler)
    work = rng.random(len(df)) < pp["work_fraction"]
    q_lo, q_hi = pp["clip_quantiles"]
    lo = df.loc[work, cols].quantile(q_lo)
    hi = df.loc[work, cols].quantile(q_hi)
    df[cols] = df[cols].clip(lower=lo, upper=hi, axis=1)

    mean = df.loc[work, cols].mean()
    std = df.loc[work, cols].std(ddof=0).replace(0, 1.0)
    df[cols] = (df[cols] - mean) / std

    Path("results").mkdir(exist_ok=True); Path("data").mkdir(exist_ok=True)
    Path("tests/data").mkdir(parents=True, exist_ok=True)
    json.dump({"clip_lo": lo.to_dict(), "clip_hi": hi.to_dict(),
               "mean": mean.to_dict(), "std": std.to_dict(),
               "fit_on_rows": int(work.sum())},
              open(cfg["paths"]["scaler"], "w"), indent=2)

    df.to_parquet(cfg["paths"]["full"], index=False)

    # 3) контрольный набор + контрольная сумма
    ctrl = df.sample(cfg["control_set_size"], random_state=cfg["generator"]["seed"]).sort_values("id")
    ctrl.to_csv(cfg["paths"]["control"], index=False, float_format="%.8f")
    sha = hashlib.sha256(Path(cfg["paths"]["control"]).read_bytes()).hexdigest()
    Path(cfg["paths"]["checksum"]).write_text(f"{sha}  {cfg['paths']['control']}\n")

    # 4) профиль через Spark (чтобы получить реальное число разделов)
    from pyspark.sql import SparkSession
    spark = SparkSession.builder.master("local[*]").appName("profile").getOrCreate()
    sdf = spark.read.parquet(cfg["paths"]["full"]).repartition(cfg["num_partitions"])
    profile = {
        "rows_generated": n_raw,
        "rows_dropped_non_finite": int(n_dropped),
        "rows": sdf.count(),
        "dimension": len(cols),
        "num_partitions": sdf.rdd.getNumPartitions(),
        "summary": df[cols].describe().round(6).to_dict(),
        "control_sha256": sha,
    }
    json.dump(profile, open(cfg["paths"]["profile"], "w"), indent=2, ensure_ascii=False)
    spark.stop()
    print("rows:", profile["rows"], "partitions:", profile["num_partitions"], "sha256:", sha[:12])


if __name__ == "__main__":
    main()
