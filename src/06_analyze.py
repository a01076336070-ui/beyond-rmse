"""Core analysis: does the most accurate forecast deliver the most operational
value? Produces rank-correlation tables, model-selection regret, the peak-
under-forecast mechanism, and publication figures.

Run after 04 (accuracy) and 05 (operational) for a tariff (default TOU_DC).
"""
import os
import sys
import numpy as np
import pandas as pd
from scipy.stats import spearmanr
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

import dataio as D
import models as M

TARIFF = sys.argv[1] if len(sys.argv) > 1 else "TOU_DC"
MODELS = M.MODEL_NAMES
ACC_LOWER = ["RMSE", "MAE", "MAPE", "sMAPE", "CVRMSE"]      # lower = better
ACC_HIGHER = ["R2"]                                          # higher = better
PEAK_LOWER = ["peak_time_mae", "peak_mag_nmae", "monthly_peak_nmae",
              "peak_coincident_cvrmse", "ramp_onset_mae", "abs_peak_bias"]
VALUE = "capture"                                            # higher = better

plt.rcParams.update({"figure.dpi": 120, "font.size": 11, "axes.grid": True,
                     "grid.alpha": 0.3, "axes.axisbelow": True})


def skill_rank(values, higher_better):
    """Rank 1 = best. values: array over the 6 models."""
    order = np.argsort(-values if higher_better else values)
    ranks = np.empty(len(values), int)
    ranks[order] = np.arange(1, len(values) + 1)
    return ranks


def main():
    acc = pd.read_csv(os.path.join(D.RES, "accuracy_metrics.csv"))
    op = pd.read_csv(os.path.join(D.RES, f"operational_metrics_{TARIFF}.csv"))
    op = op[["building", "use", "site", "model", "tariff", "bill", "energy_cost",
             "demand_cost", "save_dollar", "save_pct", "capture"]]
    pk = pd.read_csv(os.path.join(D.RES, "peak_metrics.csv"))
    pk["abs_peak_bias"] = pk["peak_bias"].abs()
    df = (acc.merge(op, on=["building", "use", "site", "model"], how="inner")
             .merge(pk, on=["building", "use", "site", "model"], how="inner"))
    df.to_csv(os.path.join(D.RES, f"merged_metrics_{TARIFF}.csv"), index=False)

    buildings = sorted(df["building"].unique())
    out = []  # log lines

    def log(*a):
        s = " ".join(str(x) for x in a); print(s); out.append(s)

    log(f"=== Operational-value analysis  (tariff={TARIFF}) ===")
    log(f"buildings={len(buildings)}  models={len(MODELS)}\n")

    # ---- within-building Spearman: each metric vs operational value ----
    metrics = ACC_LOWER + ACC_HIGHER + PEAK_LOWER
    corr_rows = []
    per_bldg = {m: [] for m in metrics}
    valid_bldgs = []
    for b in buildings:
        g = df[df["building"] == b].set_index("model").reindex(MODELS)
        cap = g[VALUE].values
        if np.isnan(cap).any() or np.nanstd(cap) < 1e-9:
            continue  # battery gives ~no differentiated value here
        valid_bldgs.append(b)
        for m in metrics:
            v = g[m].values
            if np.isnan(v).any() or np.nanstd(v) < 1e-9:
                per_bldg[m].append(np.nan); continue
            # correlation between "more skill on metric" and capture
            hb = m in ACC_HIGHER
            rho = spearmanr(v if hb else -v, cap).correlation
            per_bldg[m].append(rho)
    log(f"buildings with differentiated battery value: {len(valid_bldgs)}/{len(buildings)}\n")

    for m in metrics:
        arr = np.array(per_bldg[m], float)
        arr = arr[~np.isnan(arr)]
        mean = float(np.mean(arr)); se = float(np.std(arr) / np.sqrt(len(arr)))
        corr_rows.append(dict(metric=m, mean_spearman_vs_capture=mean,
                              ci95_lo=mean - 1.96 * se, ci95_hi=mean + 1.96 * se,
                              n=len(arr)))
    corr = pd.DataFrame(corr_rows).sort_values("mean_spearman_vs_capture", ascending=False)
    corr.to_csv(os.path.join(D.RES, f"rank_correlations_{TARIFF}.csv"), index=False)
    log("Within-building rank correlation with operational value (capture), sorted:")
    log(corr.round(3).to_string(index=False), "\n")

    # ---- selection agreement & regret (RMSE vs capture) ----
    agree_metric = {}
    for m in ACC_LOWER + ACC_HIGHER:
        agree = 0; n = 0
        for b in valid_bldgs:
            g = df[df["building"] == b].set_index("model").reindex(MODELS)
            hb = m in ACC_HIGHER
            best_metric = g[m].idxmax() if hb else g[m].idxmin()
            best_cap = g[VALUE].idxmax()
            agree += int(best_metric == best_cap); n += 1
        agree_metric[m] = 100 * agree / n
    log("Fraction of buildings where the metric-best model is ALSO the value-best model:")
    for m, v in sorted(agree_metric.items(), key=lambda x: -x[1]):
        log(f"  {m:8s}: {v:5.1f}%")
    log("")

    # economic regret from selecting by RMSE
    reg_cap, reg_dollar, reg_pct = [], [], []
    for b in valid_bldgs:
        g = df[df["building"] == b].set_index("model").reindex(MODELS)
        pick = g["RMSE"].idxmin()
        best = g[VALUE].idxmax()
        reg_cap.append(g.loc[best, VALUE] - g.loc[pick, VALUE])
        reg_dollar.append(g.loc[best, "save_dollar"] - g.loc[pick, "save_dollar"])
        reg_pct.append(g.loc[best, "save_pct"] - g.loc[pick, "save_pct"])
    log("Model-selection regret (best-by-capture minus RMSE-pick):")
    log(f"  capture regret : mean {np.mean(reg_cap):.3f}  median {np.median(reg_cap):.3f}")
    log(f"  $ regret/bldg  : mean ${np.mean(reg_dollar):,.0f}  median ${np.median(reg_dollar):,.0f}")
    log(f"  savings%% regret: mean {np.mean(reg_pct):.2f}pp  median {np.median(reg_pct):.2f}pp")
    log(f"  buildings where RMSE-pick is value-suboptimal: "
        f"{100*np.mean(np.array(reg_cap)>1e-6):.1f}%\n")

    # ---- per-building Spearman(RMSE-skill, capture) distribution ----
    rmse_cap_rho = np.array(per_bldg["RMSE"], float)
    rmse_cap_rho = rmse_cap_rho[~np.isnan(rmse_cap_rho)]
    log(f"Per-building Spearman(RMSE-skill, capture): mean {rmse_cap_rho.mean():.3f}, "
        f"median {np.median(rmse_cap_rho):.3f}, "
        f"share<=0: {100*np.mean(rmse_cap_rho<=0):.1f}%\n")

    # ---- mechanism: peak bias by model ----
    log("Mean peak bias by model (%, negative = under-forecasts peaks):")
    pb = df.groupby("model")["peak_bias"].mean().reindex(MODELS)
    for m in MODELS:
        log(f"  {m:8s}: {pb[m]:+.1f}%")
    log("")

    # ---- model-level summary ----
    summ = df.groupby("model").agg(
        RMSE=("RMSE", "mean"), CVRMSE=("CVRMSE", "mean"), R2=("R2", "mean"),
        capture=("capture", "mean"), save_pct=("save_pct", "mean"),
        peak_time_mae=("peak_time_mae", "mean"),
        monthly_peak_nmae=("monthly_peak_nmae", "mean")).reindex(MODELS)
    # win rates
    win_rmse = {m: 0 for m in MODELS}; win_cap = {m: 0 for m in MODELS}
    for b in valid_bldgs:
        g = df[df["building"] == b].set_index("model").reindex(MODELS)
        win_rmse[g["RMSE"].idxmin()] += 1
        win_cap[g[VALUE].idxmax()] += 1
    summ["win_RMSE_%"] = [100 * win_rmse[m] / len(valid_bldgs) for m in MODELS]
    summ["win_capture_%"] = [100 * win_cap[m] / len(valid_bldgs) for m in MODELS]
    summ.to_csv(os.path.join(D.RES, f"model_summary_{TARIFF}.csv"))
    log("Model-level summary:")
    log(summ.round(3).to_string(), "\n")

    with open(os.path.join(D.RES, f"analysis_summary_{TARIFF}.txt"), "w",
              encoding="utf-8") as f:
        f.write("\n".join(out))

    # ============================ FIGURES ============================
    _figures(df, valid_bldgs, corr, rmse_cap_rho, reg_cap, reg_dollar,
             win_rmse, win_cap, summ)
    print("\nFigures written to figures/")


def _figures(df, valid_bldgs, corr, rmse_cap_rho, reg_cap, reg_dollar,
             win_rmse, win_cap, summ):
    cmap = plt.get_cmap("tab10")

    # Fig 1: RMSE-rank vs capture-rank joint distribution
    rr, cr = [], []
    for b in valid_bldgs:
        g = df[df["building"] == b].set_index("model").reindex(MODELS)
        rr.extend(skill_rank(g["RMSE"].values, False))
        cr.extend(skill_rank(g["capture"].values, True))
    fig, ax = plt.subplots(figsize=(5, 4.2))
    H = np.zeros((6, 6))
    for a, b in zip(rr, cr):
        H[a - 1, b - 1] += 1
    im = ax.imshow(H, origin="lower", cmap="viridis", extent=[0.5, 6.5, 0.5, 6.5])
    ax.plot([0.5, 6.5], [0.5, 6.5], "w--", lw=1)
    ax.set_xlabel("RMSE skill rank (1=best)")
    ax.set_ylabel("Operational-value rank (1=best)")
    ax.set_title("Accuracy rank vs operational-value rank")
    fig.colorbar(im, label="# buildings")
    fig.tight_layout(); fig.savefig(os.path.join(D.FIG, "fig1_rank_joint.png")); plt.close(fig)

    # Fig 2: distribution of per-building Spearman(RMSE, capture)
    fig, ax = plt.subplots(figsize=(5.4, 4))
    ax.hist(rmse_cap_rho, bins=20, color=cmap(0), alpha=0.85, edgecolor="white")
    ax.axvline(np.mean(rmse_cap_rho), color="k", lw=2,
               label=f"mean={np.mean(rmse_cap_rho):.2f}")
    ax.axvline(0, color="r", ls="--", lw=1)
    ax.set_xlabel("Spearman(RMSE-skill, operational value) per building")
    ax.set_ylabel("# buildings"); ax.legend()
    ax.set_title("Accuracy–value agreement varies widely across buildings")
    fig.tight_layout(); fig.savefig(os.path.join(D.FIG, "fig2_spearman_hist.png")); plt.close(fig)

    # Fig 3: which metric best predicts operational value
    fig, ax = plt.subplots(figsize=(8.0, 4.4))
    c = corr.copy()
    colors = ["#d95f02" if m in PEAK_LOWER else "#1b9e77" for m in c["metric"]]
    ax.barh(c["metric"], c["mean_spearman_vs_capture"], color=colors,
            xerr=(c["mean_spearman_vs_capture"] - c["ci95_lo"]))
    ax.set_xlabel("mean within-building Spearman with operational value (capture)")
    ax.set_title("Peak-oriented metrics (orange) predict value better than RMSE")
    ax.invert_yaxis()
    fig.tight_layout()
    fig.savefig(os.path.join(D.FIG, "fig3_metric_corr.png"), bbox_inches="tight")
    plt.close(fig)

    # Fig 4: peak bias by model
    fig, ax = plt.subplots(figsize=(6, 4))
    data = [df[df["model"] == m]["peak_bias"].dropna().values for m in MODELS]
    bp = ax.boxplot(data, tick_labels=MODELS, showfliers=False, patch_artist=True)
    for patch, i in zip(bp["boxes"], range(len(MODELS))):
        patch.set_facecolor(cmap(i)); patch.set_alpha(0.7)
    ax.axhline(0, color="k", lw=1)
    ax.set_ylabel("daily peak bias (%)")
    ax.set_title("ML models systematically under-forecast peaks (bias < 0)")
    fig.tight_layout(); fig.savefig(os.path.join(D.FIG, "fig4_peak_bias.png")); plt.close(fig)

    # Fig 5: regret distributions
    fig, axes = plt.subplots(1, 2, figsize=(9, 3.8))
    axes[0].hist(reg_cap, bins=20, color=cmap(3), alpha=0.85, edgecolor="white")
    axes[0].set_xlabel("capture regret (RMSE pick)"); axes[0].set_ylabel("# buildings")
    axes[0].set_title("Operational regret from selecting by RMSE")
    axes[1].hist(np.clip(reg_dollar, 0, np.quantile(reg_dollar, 0.97)), bins=20,
                 color=cmap(1), alpha=0.85, edgecolor="white")
    axes[1].set_xlabel("$ regret per building / year"); axes[1].set_ylabel("# buildings")
    axes[1].set_title("Annual $ left on the table")
    fig.tight_layout(); fig.savefig(os.path.join(D.FIG, "fig5_regret.png")); plt.close(fig)

    # Fig 6: win rates RMSE-best vs capture-best
    fig, ax = plt.subplots(figsize=(6.4, 4))
    x = np.arange(len(MODELS)); w = 0.38
    n = len(valid_bldgs)
    ax.bar(x - w / 2, [100 * win_rmse[m] / n for m in MODELS], w, label="RMSE-best",
           color="#1b9e77")
    ax.bar(x + w / 2, [100 * win_cap[m] / n for m in MODELS], w, label="value-best",
           color="#d95f02")
    ax.set_xticks(x); ax.set_xticklabels(MODELS); ax.set_ylabel("% of buildings")
    ax.set_title("Who wins on accuracy vs on operational value")
    ax.legend()
    fig.tight_layout(); fig.savefig(os.path.join(D.FIG, "fig6_winrates.png")); plt.close(fig)


# expose for figures
ACC_HIGHER = ["R2"]
PEAK_LOWER = ["peak_time_mae", "peak_mag_nmae", "monthly_peak_nmae",
              "peak_coincident_cvrmse", "ramp_onset_mae", "abs_peak_bias"]
if __name__ == "__main__":
    main()
