"""Robustness of the accuracy-vs-value gap to battery sizing (primary tariff).
For a stratified subset, recompute capture under several battery sizes and report
whether RMSE still mis-ranks operational value.

Run after 04 (accuracy) + forecasts. Output: results/battery_sensitivity.csv,
figures/fig7_battery_sensitivity.png
"""
import os
import numpy as np
import pandas as pd
from scipy.stats import spearmanr
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

import dataio as D
import operational as OP
import models as M

FC_DIR = os.path.join(D.PROC, "forecasts")
TARIFF = "TOU_DC"
SUBSET_N = 60
SIZES = [(0.25, 2, "base 25%/2h"), (0.15, 2, "small 15%/2h"),
         (0.40, 2, "large 40%/2h"), (0.25, 1, "25%/1h"), (0.25, 4, "25%/4h")]


def bill_static(load, prices, months, rate):
    e = float(np.sum(prices * load))
    dfm = pd.DataFrame({"net": load, "m": months})
    return e + float(rate * dfm.groupby("m")["net"].max().sum())


def main():
    sample = pd.read_csv(os.path.join(D.RES, "sample_buildings.csv"))
    acc = pd.read_csv(os.path.join(D.RES, "accuracy_metrics.csv"))
    rmse = acc.pivot_table(index="building", columns="model", values="RMSE")
    load_mat = pd.read_pickle(os.path.join(D.PROC, "sample_load.pkl"))
    peak16 = load_mat[load_mat.index.year == 2016].max()

    # stratified subset
    rng = np.random.default_rng(1)
    sub = (sample.groupby("primaryspaceusage", group_keys=False)
           .apply(lambda g: g.sample(min(len(g), max(1, round(SUBSET_N * len(g) / len(sample)))),
                                      random_state=1)))
    bids = [b for b in sub["building_id"]
            if os.path.exists(os.path.join(FC_DIR, f"{b}.pkl"))][:SUBSET_N]

    test_idx = D.FULL_INDEX[D.FULL_INDEX.year == D.TEST_YEAR]
    prices = OP.price_series(test_idx, TARIFF)
    months = np.asarray(test_idx.month)
    rate = OP.TARIFFS[TARIFF]["demand"]

    rows = []
    for pf, hrs, label in SIZES:
        caps = {}  # building -> {model: capture}
        for bid in bids:
            fc = pd.read_pickle(os.path.join(FC_DIR, f"{bid}.pkl"))
            actual = fc["actual"].values.astype(float)
            bat = OP.size_battery(float(peak16[bid]), power_frac=pf, hours=hrs)
            nb = bill_static(actual, prices, months, rate)
            orc = OP.simulate_year(actual, actual, test_idx, bat, prices, rate)["total"]
            if nb - orc < 1e-6:
                continue
            d = {}
            for name in M.MODEL_NAMES:
                tot = OP.simulate_year(actual, fc[name].values.astype(float),
                                       test_idx, bat, prices, rate)["total"]
                d[name] = (nb - tot) / (nb - orc)
            caps[bid] = d
        # accuracy-vs-value gap stats
        rhos, agree = [], 0
        for bid, d in caps.items():
            cap = np.array([d[m] for m in M.MODEL_NAMES])
            rm = np.array([rmse.loc[bid, m] for m in M.MODEL_NAMES])
            if np.std(cap) < 1e-9:
                continue
            rhos.append(spearmanr(-rm, cap).correlation)
            agree += int(M.MODEL_NAMES[int(np.argmin(rm))] ==
                         M.MODEL_NAMES[int(np.argmax(cap))])
        rows.append(dict(size=label, n=len(caps),
                         mean_spearman=float(np.nanmean(rhos)),
                         agree_pct=100 * agree / max(len(caps), 1)))
        print(label, rows[-1], flush=True)

    res = pd.DataFrame(rows)
    res.to_csv(os.path.join(D.RES, "battery_sensitivity.csv"), index=False)

    fig, ax1 = plt.subplots(figsize=(7, 4))
    x = np.arange(len(res))
    ax1.bar(x - 0.2, res["mean_spearman"], 0.4, color="#1b9e77", label="mean Spearman(RMSE,value)")
    ax2 = ax1.twinx()
    ax2.bar(x + 0.2, res["agree_pct"], 0.4, color="#d95f02", label="RMSE-best = value-best (%)")
    ax1.set_xticks(x); ax1.set_xticklabels(res["size"], rotation=15)
    ax1.set_ylabel("mean Spearman"); ax2.set_ylabel("agreement %")
    ax1.set_title("Accuracy–value gap is robust to battery sizing")
    fig.tight_layout(); fig.savefig(os.path.join(D.FIG, "fig7_battery_sensitivity.png"))
    print("saved results/battery_sensitivity.csv and figure")


if __name__ == "__main__":
    main()
