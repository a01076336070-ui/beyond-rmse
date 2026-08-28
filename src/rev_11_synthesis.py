"""Consolidated numbers for the revised manuscript + response letter.
Dumps ready-to-cite markdown tables to results/rev/synthesis_report.md.
Run after all rev_* experiments have finished (gracefully skips missing ones).
"""
import os
import sys
import numpy as np
import pandas as pd
from scipy.stats import spearmanr

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import dataio as D
import models as M

OUT = os.path.join(D.RES, "rev")
MODELS = M.MODEL_NAMES
L = []


def log(*a):
    L.append(" ".join(str(x) for x in a))


def sec(t):
    log(f"\n\n## {t}\n")


def md(df, floatfmt=3):
    log(df.round(floatfmt).to_markdown())


def main():
    # ---- sample composition ----
    sec("Sample composition (Section 3 / appendix)")
    s = pd.read_csv(os.path.join(D.RES, "sample_buildings.csv"))
    log("by primary use:")
    md(s["primaryspaceusage"].value_counts().to_frame("n"))
    log("\nby site:")
    md(s["site_id"].value_counts().to_frame("n"))
    log(f"\nfloor area range: {s['sqft'].min():.0f} - {s['sqft'].max():.0f} sqft"
        if "sqft" in s else "")
    log(f"lat range: {s['lat'].min():.1f} - {s['lat'].max():.1f}"
        if "lat" in s else "")

    # ---- CV-RMSE ----
    sec("CV-RMSE mean vs median per model (R2-2)")
    acc = pd.read_csv(os.path.join(D.RES, "accuracy_metrics.csv"))
    md(acc.groupby("model")["CVRMSE"].agg(["mean", "median"]).reindex(MODELS), 1)
    md(acc.groupby("model")[["MAPE", "sMAPE"]].median().reindex(MODELS), 1)

    # ---- comfort quantitative table ----
    sec("Comfort case quantitative table (R2-9 / R3-3 / R1-13)")
    cm = pd.read_csv(os.path.join(D.RES, "comfort_metrics.csv"))
    t = cm.groupby("model")[["cooling_energy", "precool_energy",
                             "comfort_degh", "viol_hours"]].mean()
    t = t.reindex(MODELS + ["Oracle"])
    t["cooling_vs_oracle_pct"] = 100 * (t["cooling_energy"]
                                        / t.loc["Oracle", "cooling_energy"] - 1)
    md(t, 2)
    cs = pd.read_csv(os.path.join(D.RES, "comfort_sensitivity.csv"))
    piv = cs.pivot(index="config", columns="model", values="cooling_energy")[MODELS]
    log("\nmost cooling energy per config (should be MLP in 8/8):")
    md(piv.idxmax(axis=1).to_frame("most_energy"))
    pivd = cs.pivot(index="config", columns="model", values="comfort_degh")[MODELS]
    log("\ncomfort degree-hours by config:")
    md(pivd, 2)

    # ---- ex-ante refined ----
    sec("Ex-ante selection, refined (R4-1 / R4-10)")
    try:
        ex = pd.read_csv(os.path.join(OUT, "exante_selection.csv"))
        pk = pd.read_csv(os.path.join(OUT, "exante_strategies.csv"))
        ms2 = ex[ex.window == "H2"].groupby("building")["max_save"].first()
        ok = set(ms2[ms2 >= 200].index)
        pk_ok = pk[pk.building.isin(ok)]
        summ = pk_ok.groupby("strategy").agg(
            mean_h2_capture=("h2_capture", "mean"),
            median_h2_capture=("h2_capture", "median"),
            mean_regret=("regret_dollar", "mean"),
            median_regret=("regret_dollar", "median"),
            agree_pct=("agree", lambda x: 100 * np.nanmean(x)),
            n=("building", "nunique"))
        log(f"buildings with H2 achievable saving >= $200: {len(ok)} of "
            f"{ex['building'].nunique()}")
        md(summ, 3)
    except FileNotFoundError:
        log("exante files missing")

    # ---- portfolio ----
    sec("Portfolio level (R3-5)")
    try:
        pm = pd.read_csv(os.path.join(OUT, "portfolio_metrics.csv"))
        pr = pd.read_csv(os.path.join(OUT, "portfolio_refs.csv"))
        t = pm[pm.tariff == "TOU_DC"]
        big = pr[(pr.tariff == "TOU_DC") & (pr.n_buildings >= 10)]["site"]
        md(t.groupby("model")[["RMSE", "CVRMSE", "peak_coinc", "capture"]]
           .agg(["mean", "median"]).reindex(MODELS), 2)
        tb = t[t.site.isin(big)]
        rhos, agree = [], 0
        for site, g in tb.groupby("site"):
            g = g.set_index("model").reindex(MODELS)
            rhos.append(spearmanr(-g["RMSE"].values, g["capture"].values).correlation)
            agree += int(g["RMSE"].idxmin() == g["capture"].idxmax())
        log(f"\nsites with >=10 buildings: n={len(big)}; mean Spearman "
            f"{np.mean(rhos):+.2f}; agreement {agree}/{len(big)}")
        log(f"median portfolio capture (>=10-building sites): "
            f"{tb.groupby('model')['capture'].median().round(3).to_dict()}")
        # individual-building comparison for the same tariff
        med_cv = acc.groupby("model")["CVRMSE"].median().reindex(MODELS)
        log(f"\nindividual-building median CV-RMSE: {med_cv.round(1).to_dict()}")
        log(f"portfolio median CV-RMSE: "
            f"{t.groupby('model')['CVRMSE'].median().round(1).to_dict()}")
    except FileNotFoundError:
        log("portfolio files missing")

    # ---- seeds / hparams ----
    sec("Seed & hyperparameter sensitivity (R4-4)")
    try:
        md(pd.read_csv(os.path.join(OUT, "seed_hparam_summary.csv")), 3)
    except FileNotFoundError:
        log("pending")

    # ---- weather noise ----
    sec("Weather-noise realizations (R2-8)")
    try:
        w = pd.read_csv(os.path.join(OUT, "wnoise_multi_summary.csv"))
        md(w, 3)
        g = w[w.kind != "clean"].groupby("kind")[["agreement_pct", "mean_spearman",
                                                  "mean_RMSE_all"]]
        log("\nrange across realizations:")
        md(g.agg(["min", "max"]), 3)
    except FileNotFoundError:
        log("pending")

    # ---- loss functions ----
    sec("Loss-function experiment (R2-7 / R4-3)")
    try:
        lf = pd.read_csv(os.path.join(OUT, "loss_function_metrics.csv"))
        md(lf.groupby("loss")[["RMSE", "CVRMSE", "peak_bias",
                               "peak_coincident_cvrmse", "capture",
                               "save_dollar"]].mean()
           .reindex(["squared", "absolute", "q70", "q90"]), 3)
        piv = lf.pivot(index="building", columns="loss", values="capture")
        log(f"\nq90 beats squared in "
            f"{100*np.mean(piv['q90'] > piv['squared']):.1f}% of buildings; "
            f"median capture gain {np.median(piv['q90']-piv['squared']):.3f}")
        sd = lf.pivot(index="building", columns="loss", values="save_dollar")
        log(f"median $ gain q90 vs squared: "
            f"${np.median(sd['q90']-sd['squared']):,.0f}/bldg-yr; mean "
            f"${np.mean(sd['q90']-sd['squared']):,.0f}")
    except FileNotFoundError:
        log("pending")

    with open(os.path.join(OUT, "synthesis_report.md"), "w", encoding="utf-8") as f:
        f.write("\n".join(L))
    print("saved results/rev/synthesis_report.md")
    print("\n".join(L[:5]))


if __name__ == "__main__":
    main()
