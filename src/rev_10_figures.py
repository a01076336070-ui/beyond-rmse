"""Regenerate manuscript figures for the revision.

Changes vs the submitted versions:
  - all in-figure editorial titles removed (Energy & Buildings style; captions
    carry the message instead)  [R1-1]
  - Fig 7 (metric clustermap): reader-friendly metric names, colorbar moved
    outside the dendrogram with an unclipped label            [R2-11a]
  - Fig 10 (battery sensitivity, was Fig 9): explicit legend naming both bar
    series and their axes                                     [R2-11b]
  - NEW Fig 9: loss-function experiment (HistGBM, four losses) [R2-7, R4-3]

Outputs figures/rev/*.png
"""
import os
import sys
import glob
import warnings
import numpy as np
import pandas as pd
from scipy.stats import spearmanr, rankdata
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import dataio as D
import operational as OP
import models as M

warnings.filterwarnings("ignore")
sns.set_theme(style="whitegrid", context="notebook", font_scale=1.05)
MODELS = M.MODEL_NAMES
CMAP = dict(zip(MODELS, sns.color_palette("colorblind", len(MODELS))))
FC = os.path.join(D.PROC, "forecasts")
TARIFF = "TOU_DC"
FIGDIR = os.path.join(D.FIG, "rev")
os.makedirs(FIGDIR, exist_ok=True)

FRIENDLY = {
    "RMSE": "RMSE", "MAE": "MAE", "MAPE": "MAPE", "sMAPE": "sMAPE",
    "CVRMSE": "CV-RMSE", "R2": "R²",
    "peak_time_mae": "Peak-timing error",
    "peak_mag_nmae": "Peak-magnitude error",
    "monthly_peak_nmae": "Monthly-peak error",
    "peak_coincident_cvrmse": "Peak-coincident CV-RMSE",
    "ramp_onset_mae": "Ramp-onset timing error",
    "abs_peak_bias": "|Peak bias|",
    "capture": "Operational value (capture)",
}


def load_tables():
    merged = pd.read_csv(os.path.join(D.RES, f"merged_metrics_{TARIFF}.csv"))
    refs = pd.read_csv(os.path.join(D.RES, f"operational_refs_{TARIFF}.csv")).set_index("building")
    summ = pd.read_csv(os.path.join(D.RES, f"model_summary_{TARIFF}.csv"), index_col=0)
    return merged, refs, summ


# ------------------------- Fig 2 (mechanism, one building) -------------------
def fig2(merged, refs):
    bid, rb, cb = "Rat_education_Jacob", "Ridge", "HistGBM"
    fc = pd.read_pickle(os.path.join(FC, f"{bid}.pkl"))
    test_idx = fc.index
    actual = fc["actual"].values.astype(float)
    prices = OP.price_series(test_idx, TARIFF); months = np.asarray(test_idx.month)
    rate = OP.TARIFFS[TARIFF]["demand"]; bat = OP.size_battery(float(refs.loc[bid, "peak16"]))
    net_rb = OP.simulate_year(actual, fc[rb].values.astype(float), test_idx, bat, prices, rate)["net"]
    net_cb = OP.simulate_year(actual, fc[cb].values.astype(float), test_idx, bat, prices, rate)["net"]
    net_or = OP.simulate_year(actual, actual, test_idx, bat, prices, rate)["net"]
    g = merged[merged.building == bid].set_index("model")
    cap_rb, cap_cb = g.loc[rb, "capture"], g.loc[cb, "capture"]
    rmse_rb, rmse_cb = g.loc[rb, "RMSE"], g.loc[cb, "RMSE"]

    C_RB, C_CB = "#3b7dd8", "#d62728"
    roll = pd.Series(actual).rolling(168).mean()
    end = int(np.nanargmax(roll.values)); wstart = max(0, end - 168)
    pk_in = wstart + int(np.argmax(actual[wstart:wstart + 168]))
    start = max(0, pk_in - 36); sl = slice(start, start + 72)
    t = test_idx[sl]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.5, 5.0))
    ax1.plot(t, actual[sl], color="black", lw=2.4, label="actual", zorder=5)
    ax1.plot(t, fc[rb].values[sl], color=C_RB, lw=2.0, ls="--",
             label=f"{rb} (RMSE-best: RMSE {rmse_rb:.0f}, capture {cap_rb:.2f})")
    ax1.plot(t, fc[cb].values[sl], color=C_CB, lw=2.0,
             label=f"{cb} (value-best: RMSE {rmse_cb:.0f}, capture {cap_cb:.2f})")
    hpk = start + int(np.argmax(actual[start:start + 72]))
    ax1.scatter(test_idx[hpk], actual[hpk], color="black", s=70, zorder=6, marker="v")
    ax1.set_ylabel("load (kW)"); ax1.set_xlabel("(a) three days around the peak day")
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
    ax2.set_xlabel("(b) month"); ax2.set_ylabel("monthly peak demand (kW)")
    ax2.set_xticks(mo); ax2.legend(loc="best", fontsize=8.3, framealpha=0.9)
    fig.tight_layout()
    fig.savefig(os.path.join(FIGDIR, "fig2_mechanism.png"), dpi=200, bbox_inches="tight")
    plt.close(fig); print("fig2 done")


# ------------------------- Fig 3 (slopegraph) --------------------------------
def fig3(summ):
    s = summ.copy()
    s["rmse_rank"] = s["RMSE"].rank()
    s["cap_rank"] = s["capture"].rank(ascending=False)
    fig, ax = plt.subplots(figsize=(6.4, 5.6))
    for m in MODELS:
        r1 = s.loc[m, "rmse_rank"]; r2 = s.loc[m, "cap_rank"]
        ax.plot([0, 1], [r1, r2], "-o", color=CMAP[m], lw=2.6, ms=11)
        ax.text(-0.04, r1, m, ha="right", va="center", color=CMAP[m], fontweight="bold")
        ax.text(1.04, r2, m, ha="left", va="center", color=CMAP[m], fontweight="bold")
    ax.set_xlim(-0.5, 1.5); ax.set_ylim(6.6, 0.4)
    ax.set_xticks([0, 1])
    ax.set_xticklabels(["rank by RMSE\n(accuracy)", "rank by capture\n(value)"])
    ax.set_yticks(range(1, 7)); ax.set_ylabel("rank (1 = best)")
    ax.grid(False)
    fig.tight_layout()
    fig.savefig(os.path.join(FIGDIR, "fig3_slopegraph.png"), dpi=200, bbox_inches="tight")
    plt.close(fig); print("fig3 done")


# ------------------------- Fig 4 (capture violins) ---------------------------
def fig4(merged, summ):
    order = summ["RMSE"].sort_values().index.tolist()
    cap_order = summ["capture"].rank(ascending=False).astype(int)
    fig, ax = plt.subplots(figsize=(8.8, 5.0))
    sns.violinplot(data=merged, x="model", y="capture", order=order,
                   palette=[CMAP[m] for m in order], inner="quartile", cut=0, ax=ax)
    for k, m in enumerate(order):
        ax.text(k, 0.74, f"value\nrank #{cap_order[m]}", ha="center", va="bottom",
                fontsize=9, color=CMAP[m], fontweight="bold")
    ax.set_xlabel("model, ordered by accuracy (best RMSE → worst)")
    ax.set_ylabel("operational value (capture)")
    ax.set_ylim(-0.55, 0.95)
    fig.tight_layout()
    fig.savefig(os.path.join(FIGDIR, "fig4_capture_violin.png"), dpi=200, bbox_inches="tight")
    plt.close(fig); print("fig4 done")


# ------------------------- Fig 5 (quadrant hexbin) ---------------------------
def fig5(merged):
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
    fig, ax = plt.subplots(figsize=(7.2, 6.0))
    lim = np.percentile(np.abs(dR), 99); limy = np.percentile(np.abs(dC), 99)
    hb = ax.hexbin(dR, dC, gridsize=42, cmap="magma_r", mincnt=1, bins="log",
                   extent=(-lim, lim, -limy, limy))
    ax.axhline(0, color="0.3", lw=1); ax.axvline(0, color="0.3", lw=1)
    ax.text(-lim * 0.95, limy * 0.86, "i more accurate\n& more valuable",
            fontsize=8, color="0.3")
    ax.text(lim * 0.5, -limy * 0.95, "i less accurate\n& less valuable",
            fontsize=8, color="0.3")
    ax.set_xlabel("Δ RMSE (model i − j, normalized) → i less accurate")
    ax.set_ylabel("Δ capture (model i − j) → i more valuable")
    ax.set_xlim(-lim, lim); ax.set_ylim(-limy, limy)
    fig.colorbar(hb, label="model-pair count (log scale)")
    fig.tight_layout()
    fig.savefig(os.path.join(FIGDIR, "fig5_quadrant.png"), dpi=200, bbox_inches="tight")
    plt.close(fig); print(f"fig5 done (agree={agree:.1f}%)")


# ------------------------- Fig 6 (regret map) --------------------------------
def fig6(merged, refs):
    rows = []
    for b, g in merged.groupby("building"):
        gg = g.set_index("model")
        if gg["capture"].isna().any():
            continue
        rb = gg["RMSE"].idxmin(); cb = gg["capture"].idxmax()
        rows.append(dict(building=b,
                         regret=gg.loc[cb, "save_dollar"] - gg.loc[rb, "save_dollar"],
                         cap_gap=gg.loc[cb, "capture"] - gg.loc[rb, "capture"],
                         peak16=refs.loc[b, "peak16"], use=g["use"].iloc[0]))
    d = pd.DataFrame(rows)
    d = d[(d["regret"] >= 0) & (d["peak16"] < 2e4)]
    top_uses = d["use"].value_counts().head(6).index
    d["use2"] = np.where(d["use"].isin(top_uses), d["use"], "Other")
    fig, ax = plt.subplots(figsize=(9.2, 5.4))
    sns.scatterplot(data=d, x="peak16", y="regret", hue="use2", size="cap_gap",
                    sizes=(20, 380), alpha=0.72, palette="tab10", ax=ax,
                    edgecolor="white")
    ax.set_xscale("log")
    ycap = float(np.percentile(d["regret"], 98)); ax.set_ylim(0, max(ycap, 1))
    n_off = int((d["regret"] > ycap).sum())
    ax.annotate(f"{n_off} larger buildings above the axis "
                f"(max ${d['regret'].max():,.0f}/yr)",
                xy=(0.03, 0.93), xycoords="axes fraction", fontsize=8, color="0.35")
    ax.set_xlabel("building peak demand (kW, log scale)")
    ax.set_ylabel("$ regret of RMSE-based model choice per year")
    ax.legend(bbox_to_anchor=(1.02, 1), loc="upper left", fontsize=8, ncol=1)
    fig.tight_layout()
    fig.savefig(os.path.join(FIGDIR, "fig6_money.png"), dpi=200, bbox_inches="tight")
    plt.close(fig); print("fig6 done")


# ------------------------- Fig 7 (metric clustermap, fixed) ------------------
def fig7(merged):
    metrics = list(FRIENDLY)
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
    C = pd.DataFrame(np.nanmean(mats, axis=0),
                     index=[FRIENDLY[m] for m in metrics],
                     columns=[FRIENDLY[m] for m in metrics])
    g = sns.clustermap(C, cmap="vlag", center=0, figsize=(9.6, 9.6), vmin=-1,
                       vmax=1, cbar_pos=(0.01, 0.40, 0.025, 0.36),
                       cbar_kws={"label": "mean within-building\nrank correlation"},
                       annot=False, dendrogram_ratio=0.12)
    g.ax_cbar.yaxis.set_label_position("left")
    g.ax_cbar.yaxis.set_ticks_position("right")
    g.ax_heatmap.set_xticklabels(g.ax_heatmap.get_xticklabels(), rotation=40,
                                 ha="right", fontsize=9.5)
    g.ax_heatmap.set_yticklabels(g.ax_heatmap.get_yticklabels(), fontsize=9.5)
    g.savefig(os.path.join(FIGDIR, "fig7_metric_clustermap.png"), dpi=200,
              bbox_inches="tight")
    plt.close(g.fig); print("fig7 done")


# ------------------------- Fig 8 (conditional peak bias) ---------------------
def fig8():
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
    fig, ax = plt.subplots(figsize=(8.4, 5.1))
    for m in MODELS:
        pct = np.concatenate(acc[m]["pct"]); dpe = np.concatenate(acc[m]["dpe"])
        idx = np.clip(np.digitize(pct, bins) - 1, 0, len(centers) - 1)
        means = [np.nanmean(dpe[idx == k]) for k in range(len(centers))]
        ax.plot(centers, means, marker="o", lw=2.3, color=CMAP[m], label=m)
    ax.axhline(0, color="black", lw=1)
    ax.fill_between([45, 100], -13, 0, color="red", alpha=0.05)
    ax.text(70, -11.5, "demand-charge-setting peaks", fontsize=9, color="0.3")
    ax.set_xlabel("actual daily-peak percentile within building")
    ax.set_ylabel("mean peak forecast bias (% of annual peak)")
    ax.legend(title="model", ncol=2, fontsize=9)
    fig.tight_layout()
    fig.savefig(os.path.join(FIGDIR, "fig8_cond_peak_bias.png"), dpi=200,
                bbox_inches="tight")
    plt.close(fig); print("fig8 done")


# ------------------------- Fig 9 (NEW: loss-function experiment) -------------
def fig9():
    df = pd.read_csv(os.path.join(D.RES, "rev", "loss_function_metrics.csv"))
    order = ["squared", "absolute", "q70", "q90"]
    labels = {"squared": "squared error\n(paper config)",
              "absolute": "absolute error\n(L1)",
              "q70": "pinball τ=0.7", "q90": "pinball τ=0.9"}
    g = df.groupby("loss")[["RMSE", "peak_bias", "capture"]].mean().reindex(order)
    se = df.groupby("loss")[["peak_bias", "capture"]].sem().reindex(order)
    x = np.arange(len(order))
    colors = ["#4c72b0", "#55a868", "#c44e52", "#8172b3"]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.2, 4.4))
    ax1.bar(x, g["peak_bias"], 0.62, color=colors,
            yerr=1.96 * se["peak_bias"], capsize=4)
    ax1.axhline(0, color="black", lw=1)
    ax1.set_xticks(x); ax1.set_xticklabels([labels[o] for o in order], fontsize=9)
    ax1.set_ylabel("mean signed peak bias (% of annual peak)")
    ax1.set_xlabel("(a) training loss (HistGBM, all else fixed)")
    ax2.bar(x, g["capture"], 0.62, color=colors,
            yerr=1.96 * se["capture"], capsize=4)
    ax2.set_xticks(x); ax2.set_xticklabels([labels[o] for o in order], fontsize=9)
    ax2.set_ylabel("mean operational value (capture)")
    ax2.set_xlabel("(b) training loss (HistGBM, all else fixed)")
    for k, o in enumerate(order):
        ax2.text(k, g.loc[o, "capture"] + 0.012, f"RMSE {g.loc[o,'RMSE']:.0f}",
                 ha="center", fontsize=8.5, color="0.25")
    fig.tight_layout()
    fig.savefig(os.path.join(FIGDIR, "fig9_loss_experiment.png"), dpi=200,
                bbox_inches="tight")
    plt.close(fig); print("fig9 done")


# ------------------------- Fig 10 (battery sensitivity, legend) --------------
def fig10():
    res = pd.read_csv(os.path.join(D.RES, "battery_sensitivity.csv"))
    fig, ax1 = plt.subplots(figsize=(7.4, 4.2))
    x = np.arange(len(res))
    b1 = ax1.bar(x - 0.2, res["mean_spearman"], 0.4, color="#1b9e77")
    ax2 = ax1.twinx()
    b2 = ax2.bar(x + 0.2, res["agree_pct"], 0.4, color="#d95f02")
    ax1.set_xticks(x); ax1.set_xticklabels(res["size"], rotation=15)
    ax1.set_ylabel("mean Spearman(RMSE, value)  [left axis]", color="#1b9e77")
    ax2.set_ylabel("RMSE-best = value-best agreement (%)  [right axis]",
                   color="#d95f02")
    ax1.tick_params(axis="y", colors="#1b9e77")
    ax2.tick_params(axis="y", colors="#d95f02")
    ax2.grid(False)
    ax1.legend([b1, b2],
               ["mean within-building Spearman(RMSE, value) — left axis",
                "RMSE-best = value-best agreement (%) — right axis"],
               loc="upper center", bbox_to_anchor=(0.5, -0.22), fontsize=9)
    fig.tight_layout()
    fig.savefig(os.path.join(FIGDIR, "fig10_battery_sensitivity.png"), dpi=200,
                bbox_inches="tight")
    plt.close(fig); print("fig10 done")


def main():
    merged, refs, summ = load_tables()
    for name, fn in [("fig2", lambda: fig2(merged, refs)),
                     ("fig3", lambda: fig3(summ)),
                     ("fig4", lambda: fig4(merged, summ)),
                     ("fig5", lambda: fig5(merged)),
                     ("fig6", lambda: fig6(merged, refs)),
                     ("fig7", lambda: fig7(merged)),
                     ("fig8", fig8),
                     ("fig9", fig9),
                     ("fig10", fig10)]:
        try:
            fn()
        except Exception as ex:
            import traceback
            print(f"{name} FAILED: {type(ex).__name__}: {ex}")
            traceback.print_exc()
    print("DONE")


if __name__ == "__main__":
    main()
