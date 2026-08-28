"""Analysis of revision experiment E1+E2 outputs (dispatch_refs_ext.csv,
dispatch_models_ext.csv): oracle horizon, terminal SoC, mid-day re-optimization,
throughput / equivalent cycles, degradation sensitivity.

Output: results/rev/dispatch_analysis.txt (+ CSV tables)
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
lines = []


def log(*a):
    s = " ".join(str(x) for x in a)
    print(s)
    lines.append(s)


def headline(df_bldg_model, value_col):
    """df: index building, columns model -> value. Returns agreement %, mean rho."""
    agree, n, rhos, reg = 0, 0, [], []
    for b, g in df_bldg_model.groupby("building"):
        g = g.set_index("model").reindex(MODELS)
        v = g[value_col]
        if v.isna().any() or v.std() < 1e-9 or g["RMSE"].isna().any():
            continue
        n += 1
        agree += int(g["RMSE"].idxmin() == v.idxmax())
        rhos.append(spearmanr(-g["RMSE"].values, v.values).correlation)
        reg.append(v.max() - v[g["RMSE"].idxmin()])
    return 100 * agree / n, float(np.mean(rhos)), n, reg


def main():
    refs = pd.read_csv(os.path.join(OUT, "dispatch_refs_ext.csv"))
    mod = pd.read_csv(os.path.join(OUT, "dispatch_models_ext.csv"))
    acc = pd.read_csv(os.path.join(D.RES, "accuracy_metrics.csv"))
    rmse = acc[["building", "model", "RMSE"]]

    # -------- consistency with the archived run --------
    old = pd.read_csv(os.path.join(D.RES, "operational_metrics_TOU_DC.csv"))
    base = mod[(mod.variant == "base") & (mod.tariff == "TOU_DC")]
    j = base.merge(old[["building", "model", "bill"]], on=["building", "model"],
                   suffixes=("_new", "_old"))
    log(f"cross-machine bill reproducibility: max |diff| = "
        f"${(j['bill_new']-j['bill_old']).abs().max():.2f} over {len(j)} runs")

    rt = refs[refs.tariff == "TOU_DC"].set_index("building")

    # -------- 1. oracle horizon --------
    log("\n=========== 1. Oracle information horizon (TOU_DC) ===========")
    for tariff in ["TOU_DC", "DC_HEAVY"]:
        r = refs[refs.tariff == tariff]
        sav_d = r["nobatt"] - r["oracle_daily"]
        sav_m = r["nobatt"] - r["oracle_monthly"]
        gap = r["oracle_daily"] - r["oracle_monthly"]
        frac = 100 * (gap / sav_m.replace(0, np.nan))
        log(f"[{tariff}] achievable savings: daily oracle mean ${sav_d.mean():,.0f} "
            f"(median ${sav_d.median():,.0f}); monthly oracle mean ${sav_m.mean():,.0f} "
            f"(median ${sav_m.median():,.0f})")
        log(f"[{tariff}] daily oracle captures "
            f"{100*sav_d.sum()/sav_m.sum():.1f}% of monthly-oracle savings in aggregate; "
            f"per-building gap median {np.nanmedian(frac):.1f}% "
            f"(p90 {np.nanpercentile(frac,90):.1f}%) of achievable savings")
        g48 = 100 * (r["oracle_daily"] - r["oracle_48h"]) / sav_m.replace(0, np.nan)
        log(f"[{tariff}] 48-h receding oracle closes "
            f"{np.nanmedian(100*(r['oracle_daily']-r['oracle_48h'])/gap.replace(0,np.nan)):.0f}% "
            f"(median) of the daily-vs-monthly gap")
        gt = r["oracle_daily_term"] - r["oracle_daily"]
        log(f"[{tariff}] terminal-SoC-constrained daily oracle bill delta: "
            f"mean ${gt.mean():,.0f} (median ${gt.median():,.0f}) - negligible")

    # capture with monthly vs daily oracle denominator; ranking invariance
    b = base.merge(rmse, on=["building", "model"])
    b = b.join(rt[["nobatt", "oracle_daily", "oracle_monthly"]], on="building")
    b["cap_daily"] = (b["nobatt"] - b["bill"]) / (b["nobatt"] - b["oracle_daily"])
    b["cap_monthly"] = (b["nobatt"] - b["bill"]) / (b["nobatt"] - b["oracle_monthly"])
    t = b.groupby("model")[["cap_daily", "cap_monthly"]].mean().reindex(MODELS)
    log("\nmean capture per model, daily-oracle vs monthly-oracle denominator:")
    log(t.round(3).to_string())
    a1 = headline(b, "cap_daily"); a2 = headline(b, "cap_monthly")
    log(f"agreement / Spearman with daily-oracle capture:   {a1[0]:.1f}% / {a1[1]:.3f}")
    log(f"agreement / Spearman with monthly-oracle capture: {a2[0]:.1f}% / {a2[1]:.3f}")
    t.to_csv(os.path.join(OUT, "capture_oracle_horizon.csv"))

    # DC_HEAVY with archived model bills
    oldh = pd.read_csv(os.path.join(D.RES, "operational_metrics_DC_HEAVY.csv"))
    rh = refs[refs.tariff == "DC_HEAVY"].set_index("building")
    bh = oldh[["building", "model", "bill"]].merge(rmse, on=["building", "model"])
    bh = bh.join(rh[["nobatt", "oracle_daily", "oracle_monthly"]], on="building")
    bh["cap_monthly"] = (bh["nobatt"] - bh["bill"]) / (bh["nobatt"] - bh["oracle_monthly"])
    a3 = headline(bh, "cap_monthly")
    log(f"[DC_HEAVY] agreement / Spearman with monthly-oracle capture: "
        f"{a3[0]:.1f}% / {a3[1]:.3f}")

    # -------- 2. dispatch variants --------
    log("\n=========== 2. Controller variants (TOU_DC) ===========")
    for variant in ["terminal", "deg05", "midday"]:
        v = mod[(mod.variant == variant)].merge(rmse, on=["building", "model"])
        v = v.join(rt[["nobatt", "oracle_daily"]], on="building")
        v["capture"] = (v["nobatt"] - v["bill"]) / (v["nobatt"] - v["oracle_daily"])
        vb = base[base.building.isin(v.building.unique())].merge(
            rmse, on=["building", "model"]).join(
            rt[["nobatt", "oracle_daily"]], on="building")
        vb["capture"] = (vb["nobatt"] - vb["bill"]) / (vb["nobatt"] - vb["oracle_daily"])
        av = headline(v, "capture"); ab = headline(vb, "capture")
        log(f"{variant:9s} (n={av[2]}): mean capture "
            f"{v.groupby('model')['capture'].mean().reindex(MODELS).round(3).to_dict()}")
        log(f"          agreement {av[0]:.1f}% (base subset {ab[0]:.1f}%), "
            f"mean Spearman {av[1]:.3f} (base {ab[1]:.3f})")
        log(f"          mean bill delta vs base: "
            f"${(v.groupby('building')['bill'].mean() - vb.groupby('building')['bill'].mean()).mean():,.0f}")
    sim = mod[mod.tariff == "TOU_DC"].groupby("variant")["simult_hours"].sum()
    tot = {v: len(mod[(mod.variant == v)]) * 8760 for v in sim.index}
    log("\nplanned simultaneous charge+discharge hours (objective-neutral "
        "degeneracy):")
    for v in sim.index:
        log(f"  {v:9s}: {sim[v]:7d} h = {100*sim[v]/tot[v]:.4f}% of planned hours")

    # -------- 3. throughput & degradation --------
    log("\n=========== 3. Throughput / equivalent cycles / degradation ===========")
    cyc = base.groupby("model")[["eq_cycles", "discharged"]].mean().reindex(MODELS)
    log("mean annual equivalent full cycles / discharged energy (kWh):")
    log(cyc.round(1).to_string())
    cyc.to_csv(os.path.join(OUT, "throughput_by_model.csv"))
    orc_dis = rt["oracle_daily_discharged"]
    log(f"oracle mean annual cycles: {rt['oracle_daily_cycles'].mean():.1f}")

    bb = base.merge(rmse, on=["building", "model"]).join(
        rt[["nobatt", "oracle_daily"]], on="building")
    bb["save"] = bb["nobatt"] - bb["bill"]
    deg_rows = []
    for cdeg in [0.0, 0.01, 0.03, 0.05, 0.10]:
        bb["net_value"] = bb["save"] - cdeg * bb["discharged"]
        a = headline(bb, "net_value")
        mean_net = bb.groupby("model")["net_value"].mean().reindex(MODELS)
        order = " > ".join(mean_net.sort_values(ascending=False).index)
        deg_rows.append(dict(c_deg=cdeg, agreement_pct=a[0], mean_spearman=a[1],
                             mean_regret=float(np.mean(a[3])),
                             ranking=order))
        log(f"c_deg=${cdeg:.2f}/kWh: agreement {a[0]:.1f}%, Spearman {a[1]:.3f}, "
            f"mean regret ${np.mean(a[3]):,.0f}, model order: {order}")
        log("   mean net value by model: " +
            ", ".join(f"{m} ${mean_net[m]:,.0f}" for m in MODELS))
    pd.DataFrame(deg_rows).to_csv(os.path.join(OUT, "degradation_sensitivity.csv"),
                                  index=False)

    # degradation-aware dispatch variant
    v = mod[mod.variant == "deg05"]
    log(f"\ndegradation-aware dispatch (c_deg in LP, $0.05/kWh): mean cycles "
        f"{v['eq_cycles'].mean():.1f} vs base {base['eq_cycles'].mean():.1f}; "
        f"mean bill delta ${ (v.groupby('building')['bill'].mean() - base.groupby('building')['bill'].mean()).mean():,.0f}")

    with open(os.path.join(OUT, "dispatch_analysis.txt"), "w",
              encoding="utf-8") as f:
        f.write("\n".join(lines))
    print("\nsaved results/rev/dispatch_analysis.txt")


if __name__ == "__main__":
    main()
