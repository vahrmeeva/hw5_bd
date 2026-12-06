"""Основной запуск: python -m src.run_kmeans [--config configs/kmeans.yaml]"""
import argparse
import yaml
from pyspark.sql import functions as F

from src.kmeans import KMeansConfig, fit, load_points, save_results, write_predictions
from src.spark_utils import get_spark


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/kmeans.yaml")
    ap.add_argument("--data-config", default="configs/data.yaml")
    a = ap.parse_args()
    cfg = yaml.safe_load(open(a.config))
    dcfg = yaml.safe_load(open(a.data_config))
    kc = KMeansConfig(**cfg["kmeans"])

    spark = get_spark("kmeans", cfg["spark"]["cores"], cfg["spark"]["driver_memory"], kc.num_partitions)
    df = spark.read.parquet(dcfg["paths"]["full"]).select("id", F.array(*dcfg["features"]).alias("features"))
    points = load_points(df, kc.num_partitions)
    print(f"n={points.n} d={points.dim} partitions={points.blocks.getNumPartitions()}")

    res = fit(points, kc, out_dir="results")
    save_results(res, cfg["paths"]["centers"], cfg["paths"]["history"])
    write_predictions(points, res.centers, cfg["paths"]["predictions"])
    print(f"stop={res.stop_reason} iters={res.iterations} final_WCSS={res.final_wcss:.2f} "
          f"init={res.init_seconds:.1f}s fit={res.fit_seconds:.1f}s counts={res.final_counts}")
    spark.stop()


if __name__ == "__main__":
    main()
