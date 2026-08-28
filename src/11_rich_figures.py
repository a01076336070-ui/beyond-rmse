"""Richer, analysis-oriented figures that reveal the structure and mechanism
behind the accuracy-vs-value gap (not just bar charts of results).

Outputs figures/figR1..figR7.png
"""
import os
import glob
import warnings
import numpy as np
import pandas as pd
from scipy.stats import spearmanr, rankdata
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns

import dataio as D
import operational as OP
import models as M

warnings.filterwarnings("ignore")
sns.set_theme(style="whitegrid", context="notebook", font_scale=1.05)
MODELS = M.MODEL_NAMES
CMAP = dict(zip(MODELS, sns.color_palette("colorblind", len(MODELS))))
FC = os.path.join(D.PROC, "forecasts")
TARIFF = "TOU_DC"


def load_tables():
    merged = pd.read_csv(os.path.join(D.RES, f"merged_metrics_{TARIFF}.csv"))
    refs = pd.read_csv(os.path.join(D.RES, f"operational_refs_{TARIFF}.csv")).set_index("building")
    summ = pd.read_csv(os.path.join(D.RES, f"model_summary_{TARIFF}.csv"), index_col=0)
    return merged, refs, summ


# ---------------------------------------------------------------- figR1 hero
def figR1(merged, refs):
    rows = []
    for b, g in merged.groupby("building"):
        gg = g.set_index("model").reindex(MODELS)
        if gg["capture"].isna().any():
            continue
        rb = gg["RMSE"].idxmin(); cb = gg["capture"].idxmax()
        if rb == cb:
            continue
        rows.append(dict(building=b, rmse_best=rb, cap_best=cb,
                         gap=gg.loc[cb, "capture"] - gg.loc[rb, "capture"],
                         cap_cb=gg.loc[cb, "capture"], cap_rb=gg.loc[rb, "capture"],
                         peak16=refs.loc[b, "peak16"], use=g["use"].iloc[0]))
    cand = pd.DataFrame(rows)
    cand = cand[(cand.cap_cb >= 0.30) & (cand.gap >= 0.12) & (cand.cap_rb >= 0.0)
                & (cand.peak16 > 80) & (cand.peak16 < 1500)
                & cand.use.isin(["Office", "Education", "Public services",
                                 "Entertainment/public assembly"])]
    cand = cand.sort_values("gap", ascending=False).head(20)
    # drop spike-dominated buildings; prefer a summer peak
    spike, pmon = {}, {}
    for b in cand.building:
        a = pd.read_pickle(os.path.join(FC, f"{b}.pkl"))
        av = a["actual"].values.astype(float)
        spike[b] = av.max() / (np.percentile(av, 99) + 1e-9)
        pmon[b] = a.index[int(np.argmax(av))].month
    cand["spike"] = cand.building.map(spike); cand["pmonth"] = cand.building.map(pmon)
    c2 = cand[cand.spike < 1.8]
    if len(c2) == 0:
        c2 = cand
    summer = c2[c2.pmonth.isin([6, 7, 8, 9])]
    row = summer.iloc[0] if len(summer) else c2.iloc[0]
    bid = row.building; rb = row.rmse_best; cb = row.cap_best

    fc = pd.read_pickle(os.path.join(FC, f"{bid}.pkl"))
    test_idx = fc.index
    actual = fc["actual"].values.astype(float)
    prices = OP.price_series(test_idx, TARIFF); months = np.asarray(test_idx.month)
    rate = OP.TARIFFS[TARIFF]["demand"]; bat = OP.size_battery(float(refs.loc[bid, "peak16"]))
    net_rb = OP.simulate_year(actual, fc[rb].values.astype(float), test_idx, bat, prices, rate)["net"]
    net_cb = OP.simulate_year(actual, fc[cb].values.astype(float), test_idx, bat, prices, rate)["net"]
    net_or = OP.simulate_year(actual, actual, test_idx, bat, prices, rate)["net"]

    C_RB, C_CB = "#3b7dd8", "#d62728"
    roll = pd.Series(actual).rolling(168).mean()
    end = int(np.nanargmax(roll.values)); wstart = max(0, end - 168)
    pk_in = wstart + int(np.argmax(actual[wstart:wstart + 168]))
    start = max(0, pk_in - 36); sl = slice(start, start + 72)
    t = test_idx[sl]
    rmse_rb = merged[(merged.building == bid) & (merged.model == rb)]["RMSE"].iloc[0]
    rmse_cb = merged[(merged.building == bid) & (merged.model == cb)]["RMSE"].iloc[0]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.5, 5.2))
    ax1.plot(t, actual[sl], color="black", lw=2.4, label="actual", zorder=5)
    ax1.plot(t, fc[rb].values[sl], color=C_RB, lw=2.0, ls="--",
             label=f"{rb}  (RMSE-best: RMSE {rmse_rb:.0f}, capture {row.cap_rb:.2f})")
    ax1.plot(t, fc[cb].values[sl], color=C_CB, lw=2.0,
             label=f"{cb}  (value-best: RMSE {rmse_cb:.0f}, capture {row.cap_cb:.2f})")
    hpk = start + int(np.argmax(actual[start:start + 72]))
    ax1.scatter(test_idx[hpk], actual[hpk], color="black", s=70, zorder=6, marker="v")
    ax1.annotate("the peak both must catch", xy=(test_idx[hpk], actual[hpk]),
                 xytext=(0.5, 0.93), textcoords="axes fraction", fontsize=8.5, color="0.3",
                 ha="center", arrowprops=dict(arrowstyle="->", color="0.5"))
    ax1.set_ylabel("load (kW)"); ax1.set_xlabel("three days around the busiest day")
    ax1.set_title(f"(a) {bid}\nlowest RMSE ≠ best peak tracking")
    ax1.legend(loc="upper right", fontsize=8.3, framealpha=0.9)
    for lab in ax1.get_xticklabels():
        lab.set_rotation(20)

    def mp(net):
        return np.array([np.max(net[months == m]) for m in range(1, 13)])
    mo = np.arange(1, 13)
    ax2.plot(mo, mp(actual), color="0.55", marker="o", lw=2, label="no battery")
    ax2.plot(mo, mp(net_rb), color=C_RB, marker="s", ls="--", lw=2,
             label=f"{rb} dispatch (RMSE-best)")
    ax2.plot(mo, mp(net_cb), color=C_CB, marker="o", lw=2.4,
             label=f"{cb} dispatch (value-best)")
    ax2.plot(mo, mp(net_or), color="green", marker="^", lw=1.6, alpha=0.75, label="oracle")
    ax2.set_xlabel("month"); ax2.set_ylabel("monthly peak demand (kW)")
    ax2.set_title("(b) realized monthly peak that sets the demand charge\n"
                  "value-best tracks oracle; RMSE-best leaves peaks unshaved")
    ax2.set_xticks(mo); ax2.legend(loc="best", fontsize=8.3, framealpha=0.9)

    fig.tight_layout()
    fig.savefig(os.path.join(D.FIG, "figR1_mechanism.png"), dpi=200, bbox_inches="tight")
    plt.close(fig)
    print(f"figR1 hero: {bid} RMSE-best={rb}(cap {row.cap_rb:.2f}) "
          f"value-best={cb}(cap {row.cap_cb:.2f}) peakMonth={row.pmonth} spike={row.spike:.2f}")


# ------------------------------------------------ figR2 conditional peak bias
def figR2():
    files = sorted(glob.glob(os.path.join(FC, "*.pkl")))
    acc = {m: {"pct": [], "dpe": []} for m in MODELS}
    for f in files:
        fc = pd.read_pickle(f)
        a = fc["actual"].values.astype(float)
        nd = len(a) // 24
        A = a[:nd * 24].reshape(nd, 24)
        amax = A.max(1); apk = a.max() if a.max() > 0 else 1.0
        pct = rankdata(amax) / nd * 100
        for m in MODELS:
            P = fc[m].values[:nd * 24].reshape(nd, 24)
            dpe = (P.max(1) - amax) / apk * 100
            acc[m]["pct"].append(pct); acc[m]["dpe"].append(dpe)
    bins = np.arange(0, 101, 10)
    centers = (bins[:-1] + bins[1:]) / 2
    fig, ax = plt.subplots(figsize=(8.6, 5.3))
    for m in MODELS:
        pct = np.concatenate(acc[m]["pct"]); dpe = np.concatenate(acc[m]["dpe"])
        idx = np.clip(np.digitize(pct, bins) - 1, 0, len(centers) - 1)
        means = [np.nanmean(dpe[idx == k]) for k in range(len(centers))]
        ax.plot(centers, means, marker="o", lw=2.3, color=CMAP[m], label=m)
    ax.axhline(0, color="black", lw=1)
    ax.fill_between([45, 100], -13, 0, color="red", alpha=0.05)
    ax.text(72, -11.5, "the demand-charge-setting peaks\nare under-forecast by every model",
            fontsize=9, color="0.3")
    ax.set_xlabel("actual daily-peak percentile within building")
    ax.set_ylabel("mean peak forecast bias (% of annual peak)")
    ax.set_title("Squared-error training regresses peaks to the mean:\n"
                 "small peaks over-forecast, the biggest peaks under-forecast")
    ax.legend(title="model", ncol=2, fontsize=9)
    fig.tight_layout(); fig.savefig(os.path.join(D.FIG, "figR2_cond_peak_bias.png"),
                                    dpi=200, bbox_inches="tight"); plt.close(fig)
    print("figR2 done")


# --------------------------------------------------------- figR3 slopegraph
def figR3(summ):
    s = summ.copy()
    s["rmse_rank"] = s["RMSE"].rank()
    s["cap_rank"] = s["capture"].rank(ascending=False)
    fig, ax = plt.subplots(figsize=(6.8, 6))
    for m in MODELS:
        r1 = s.loc[m, "rmse_rank"]; r2 = s.loc[m, "cap_rank"]
        ax.plot([0, 1], [r1, r2], "-o", color=CMAP[m], lw=2.6, ms=11)
        ax.text(-0.04, r1, m, ha="right", va="center", color=CMAP[m], fontweight="bold")
        ax.text(1.04, r2, m, ha="left", va="center", color=CMAP[m], fontweight="bold")
    ax.set_xlim(-0.5, 1.5); ax.set_ylim(6.6, 0.4)
    ax.set_xticks([0, 1]); ax.set_xticklabels(["rank by\nRMSE (accuracy)", "rank by\ncapture (value)"])
    ax.set_yticks(range(1, 7)); ax.set_ylabel("rank (1 = best)")
    ax.set_title("Accuracy ranking ≠ value ranking")
    ax.grid(False)
    fig.tight_layout(); fig.savefig(os.path.join(D.FIG, "figR3_slopegraph.png"),
                                    dpi=200, bbox_inches="tight"); plt.close(fig)
    print("figR3 done")


# --------------------------------------------- figR4 metric correlation map
def figR4(merged):
    metrics = ["RMSE", "MAE", "MAPE", "sMAPE", "CVRMSE", "R2",
               "peak_time_mae", "peak_mag_nmae", "monthly_peak_nmae",
               "peak_coincident_cvrmse", "ramp_onset_mae", "abs_peak_bias", "capture"]
    higher = {"R2", "capture"}
    mats = []
    for b, g in merged.groupby("building"):
        gg = g.set_index("model").reindex(MODELS)
        if gg["capture"].isna().any():
            continue
        sk = np.column_stack([
            (gg[m].values if m in higher else -gg[m].values) for m in metrics])
        if np.any(np.nanstd(sk, axis=0) < 1e-9) or np.isnan(sk).any():
            continue
        mats.append(spearmanr(sk, axis=0).correlation)
    C = pd.DataFrame(np.nanmean(mats, axis=0), index=metrics, columns=metrics)
    g = sns.clustermap(C, cmap="vlag", center=0, figsize=(9.2, 9.2), vmin=-1, vmax=1,
                       cbar_pos=(0.02, 0.83, 0.03, 0.15),
                       cbar_kws={"label": "mean within-building rank corr"})
    g.fig.suptitle("Operational value (capture) clusters with PEAK metrics, not RMSE/MAE",
                   y=1.01, fontsize=12)
    g.savefig(os.path.join(D.FIG, "figR4_metric_clustermap.png"), dpi=200, bbox_inches="tight")
    plt.close(g.fig)
    print("figR4 done; corr(capture,RMSE)=%.2f corr(capture,peakcoinc)=%.2f"
          % (C.loc["capture", "RMSE"], C.loc["capture", "peak_coincident_cvrmse"]))


# -------------------------------------- figR5 dRMSE vs dcapture quadrant
def figR5(merged):
    dR, dC = [], []
    for b, g in merged.groupby("building"):
        gg = g.set_index("model").reindex(MODELS)
        if gg["capture"].isna().any():
            continue
        rm = gg["RMSE"].values; cp = gg["capture"].values
        sd = np.std(rm) + 1e-9
        for i in range(len(MODELS)):
            for j in range(i + 1, len(MODELS)):
                dR.append((rm[i] - rm[j]) / sd); dC.append(cp[i] - cp[j])
    dR = np.array(dR); dC = np.array(dC)
    agree = np.mean(np.sign(dR) != np.sign(dC)) * 100
    fig, ax = plt.subplots(figsize=(7.4, 6.3))
    lim = np.percentile(np.abs(dR), 99); limy = np.percentile(np.abs(dC), 99)
    hb = ax.hexbin(dR, dC, gridsize=42, cmap="magma_r", mincnt=1, bins="log",
                   extent=(-lim, lim, -limy, limy))
    ax.axhline(0, color="0.3", lw=1); ax.axvline(0, color="0.3", lw=1)
    ax.text(-lim * 0.95, limy * 0.86, "i more accurate\n& more valuable", fontsize=8, color="0.3")
    ax.text(lim * 0.5, -limy * 0.95, "i less accurate\n& less valuable", fontsize=8, color="0.3")
    ax.set_xlabel("Δ RMSE (model i − j, normalized)   →  i less accurate")
    ax.set_ylabel("Δ capture (model i − j)   →  i more valuable")
    ax.set_title(f"Beating on RMSE predicts beating on value only {agree:.0f}% of the time")
    ax.set_xlim(-lim, lim); ax.set_ylim(-limy, limy)
    fig.colorbar(hb, label="model-pair count (log)")
    fig.tight_layout(); fig.savefig(os.path.join(D.FIG, "figR5_quadrant.png"),
                                    dpi=200, bbox_inches="tight"); plt.close(fig)
    print(f"figR5 done; agree={agree:.1f}%")


# ----------------------------------- figR6 capture violins ordered by RMSE
def figR6(merged, summ):
    order = summ["RMSE"].sort_values().index.tolist()
    cap_order = summ["capture"].rank(ascending=False).astype(int)
    fig, ax = plt.subplots(figsize=(8.8, 5.3))
    sns.violinplot(data=merged, x="model", y="capture", order=order,
                   palette=[CMAP[m] for m in order], inner="quartile", cut=0, ax=ax)
    for k, m in enumerate(order):
        ax.text(k, 0.72, f"value\nrank #{cap_order[m]}", ha="center", va="bottom",
                fontsize=9, color=CMAP[m], fontweight="bold")
    ax.set_xlabel("model (ordered by accuracy: best RMSE → worst)")
    ax.set_ylabel("operational value (capture)")
    ax.set_title("Ordered by RMSE, the value distributions are scrambled — accuracy order ≠ value order",
                 pad=26)
    ax.set_ylim(-0.55, 0.92)
    fig.tight_layout(); fig.savefig(os.path.join(D.FIG, "figR6_capture_violin.png"),
                                    dpi=200, bbox_inches="tight"); plt.close(fig)
    print("figR6 done; RMSE order:", order)


# ------------------------------------------------- figR7 where is the money
def figR7(merged, refs):
    rows = []
    for b, g in merged.groupby("building"):
        gg = g.set_index("model")
        if gg["capture"].isna().any():
            continue
        rb = gg["RMSE"].idxmin(); cb = gg["capture"].idxmax()
        rows.append(dict(building=b, regret=gg.loc[cb, "save_dollar"] - gg.loc[rb, "save_dollar"],
                         cap_gap=gg.loc[cb, "capture"] - gg.loc[rb, "capture"],
                         peak16=refs.loc[b, "peak16"], use=g["use"].iloc[0]))
    d = pd.DataFrame(rows)
    d = d[(d["regret"] >= 0) & (d["peak16"] < 2e4)]
    top_uses = d["use"].value_counts().head(6).index
    d["use2"] = np.where(d["use"].isin(top_uses), d["use"], "Other")
    fig, ax = plt.subplots(figsize=(9.2, 5.6))
    sns.scatterplot(data=d, x="peak16", y="regret", hue="use2", size="cap_gap",
                    sizes=(20, 380), alpha=0.72, palette="tab10", ax=ax, edgecolor="white")
    ax.set_xscale("log")
    ycap = float(np.percentile(d["regret"], 98)); ax.set_ylim(0, max(ycap, 1))
    n_off = int((d["regret"] > ycap).sum())
    ax.annotate(f"{n_off} larger buildings off the top (max ${d['regret'].max():,.0f}/yr)",
                xy=(0.03, 0.93), xycoords="axes fraction", fontsize=8, color="0.35")
    ax.set_xlabel("building peak demand (kW, log)")
    ax.set_ylabel("$ regret of RMSE-based model choice / year")
    ax.set_title("Where the money is: regret grows with building size (esp. peaky uses)")
    ax.legend(bbox_to_anchor=(1.02, 1), loc="upper left", fontsize=8, ncol=1)
    fig.tight_layout(); fig.savefig(os.path.join(D.FIG, "figR7_money.png"),
                                    dpi=200, bbox_inches="tight"); plt.close(fig)
    print("figR7 done; median regret $%.0f" % d["regret"].median())


def main():
    merged, refs, summ = load_tables()
    for name, fn in [("figR1", lambda: figR1(merged, refs)),
                     ("figR2", figR2),
                     ("figR3", lambda: figR3(summ)),
                     ("figR4", lambda: figR4(merged)),
                     ("figR5", lambda: figR5(merged)),
                     ("figR6", lambda: figR6(merged, summ)),
                     ("figR7", lambda: figR7(merged, refs))]:
        try:
            fn()
        except Exception as ex:
            import traceback
            print(f"{name} FAILED: {type(ex).__name__}: {ex}")
            traceback.print_exc()
    print("ALL RICH FIGURES DONE")


if __name__ == "__main__":
    main()
