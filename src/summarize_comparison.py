"""Сводка сравнения по запускам с одинаковым качеством. python -m src.summarize_comparison"""
import pandas as pd

raw = pd.read_csv("results/raw_measurements.csv")
best = raw.groupby("n")["wcss"].min()
raw["at_optimum"] = raw.apply(lambda r: r["wcss"] <= best[r["n"]] * (1 + 1e-6), axis=1)
raw["e2e_single_run"] = raw["prep_seconds"] + raw["train_seconds"]
rows = []
for (impl, n), d in raw.groupby(["impl", "n"]):
    o = d[d["at_optimum"]]
    q = o["train_seconds"].quantile([.25, .5, .75])
    rows.append(dict(impl=impl, N=n, runs=len(d), at_optimum=len(o), success_rate=len(o) / len(d),
                     wcss_all_median=d["wcss"].median(), wcss_all_max=d["wcss"].max(),
                     silhouette_at_optimum=o["silhouette"].median(),
                     iters_median_opt=o["iterations"].median(),
                     train_q25_opt=q[.25], train_median_opt=q[.5], train_q75_opt=q[.75],
                     assign_s_median=d["assign_seconds"].median(), prep_s=d["prep_seconds"].median(),
                     e2e_single_run_s=o["e2e_single_run"].median(), peak_mem_mb=d["peak_mem_mb"].iloc[0]))
res = pd.DataFrame(rows).sort_values(["N", "impl"], ascending=[False, True])
res.to_csv("results/mllib_comparison_same_quality.csv", index=False)
print(res.round(3).to_string(index=False))
