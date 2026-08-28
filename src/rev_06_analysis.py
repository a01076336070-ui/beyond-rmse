"""Revision analyses E6+E9 (no new simulation; uses archived results):

  1. Distributions behind the mean regret / capture (R2-6, R4-8): regret
     percentiles, normalized regret, achievable-savings distribution, share of
     negative captures, concentration in large buildings, trimmed means.
  2. Statistical validity of the 16.7% random-agreement benchmark (R4-2):
     independence null using the empirical win distributions + permutation test
     + Wilson CI for the observed agreement.
  3. Reliability of n=6 within-building Spearman (R4-7): exact null variance,
     z-test / permutation test for the mean over 200 buildings, sign test.
  4. Leave-one-model-out sensitivity of the agreement rate (part of R4-4).
  5. CV-RMSE context (R2-2): median/IQR per model, dependence on building size.

Output: results/rev/dist_analysis.txt + CSV tables in results/rev/.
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
os.makedirs(OUT, exist_ok=True)
MODELS = M.MODEL_NAMES
rng = np.random.default_rng(0)

lines = []


def log(*a):
    s = " ".join(str(x) for x in a)
    print(s)
    lines.append(s)


def pctl_row(x, label):
    x = np.asarray(x, float)
    q = np.percentile(x, [10, 25, 50, 75, 90, 95, 99])
    return dict(quantity=label, mean=x.mean(),
                p10=q[0], p25=q[1], p50=q[2], p75=q[3], p90=q[4], p95=q[5],
                p99=q[6])


def load_tariff(tariff):
    df = pd.read_csv(os.path.join(D.RES, f"merged_metrics_{tariff}.csv"))
    refs = pd.read_csv(os.path.join(D.RES, f"operational_refs_{tariff}.csv"))
    return df, refs.set_index("building")


def main():
    # ---------------- 1. distributions ----------------
    dist_rows = []
    for tariff in ["TOU_DC", "DC_HEAVY"]:
        df, refs = load_tariff(tariff)
        log(f"\n================ {tariff} ================")
        per_b = []
        for b, g in df.groupby("building"):
            g = g.set_index("model").reindex(MODELS)
            cap = g["capture"]
            if cap.isna().any() or cap.std() < 1e-9:
                continue
            pick = g["RMSE"].idxmin(); best = cap.idxmax()
            per_b.append(dict(
                building=b, regret=g.loc[best, "save_dollar"] - g.loc[pick, "save_dollar"],
                regret_cap=cap.max() - cap[pick],
                nobatt=refs.loc[b, "nobatt_bill"],
                max_save=refs.loc[b, "max_save"],
                peak16=refs.loc[b, "peak16"],
                any_negative=int((cap < 0).any()),
                n_negative=int((cap < 0).sum())))
        pb = pd.DataFrame(per_b)
        pb["regret_pct_bill"] = 100 * pb["regret"] / pb["nobatt"]
        pb["max_save_pct_bill"] = 100 * pb["max_save"] / pb["nobatt"]

        dist_rows.append(dict(tariff=tariff, **pctl_row(pb["regret"], "$ regret (RMSE pick)")))
        dist_rows.append(dict(tariff=tariff, **pctl_row(pb["regret_pct_bill"], "regret as % of annual bill")))
        dist_rows.append(dict(tariff=tariff, **pctl_row(pb["regret_cap"], "capture regret")))
        dist_rows.append(dict(tariff=tariff, **pctl_row(pb["max_save"], "achievable saving $ (oracle)")))
        dist_rows.append(dict(tariff=tariff, **pctl_row(pb["max_save_pct_bill"], "achievable saving % of bill")))

        # trimmed & concentration
        r = np.sort(pb["regret"].values)
        trim5 = r[: int(len(r) * 0.95)].mean()
        top10share = r[-max(1, len(r) // 10):].sum() / max(r.sum(), 1e-9)
        big = pb["peak16"] >= pb["peak16"].quantile(0.95)
        log(f"regret: mean ${pb['regret'].mean():,.0f}, median ${pb['regret'].median():,.0f}, "
            f"5%-trimmed mean ${trim5:,.0f}")
        log(f"top-10% of buildings carry {100*top10share:.1f}% of total regret")
        log(f"mean regret excluding top-5% largest buildings (by 2016 peak): "
            f"${pb.loc[~big, 'regret'].mean():,.0f}")
        log(f"Spearman(regret, 2016 peak) = "
            f"{spearmanr(pb['regret'], pb['peak16']).correlation:.2f}")
        log(f"buildings with any negative-capture model: {100*pb['any_negative'].mean():.1f}%")
        neg = df.groupby("model").apply(
            lambda g: 100 * np.mean(g["capture"] < 0), include_groups=False)
        log("share of buildings with capture < 0, by model (%):")
        log(neg.round(1).reindex(MODELS).to_string())
        log(f"buildings with achievable saving < $200/yr: "
            f"{100*np.mean(pb['max_save'] < 200):.1f}%")
        pb.to_csv(os.path.join(OUT, f"per_building_regret_{tariff}.csv"), index=False)

    pd.DataFrame(dist_rows).to_csv(os.path.join(OUT, "regret_percentiles.csv"),
                                   index=False)

    # ---------------- 2. agreement null (R4-2) ----------------
    df, _ = load_tariff("TOU_DC")
    rmse_best, val_best = [], []
    for b, g in df.groupby("building"):
        g = g.set_index("model").reindex(MODELS)
        cap = g["capture"]
        if cap.isna().any() or cap.std() < 1e-9:
            continue
        rmse_best.append(g["RMSE"].idxmin())
        val_best.append(cap.idxmax())
    rmse_best = np.array(rmse_best); val_best = np.array(val_best)
    n = len(rmse_best)
    obs = np.mean(rmse_best == val_best)
    p_r = pd.Series(rmse_best).value_counts(normalize=True).reindex(MODELS).fillna(0)
    p_v = pd.Series(val_best).value_counts(normalize=True).reindex(MODELS).fillna(0)
    null_indep = float((p_r * p_v).sum())
    # Wilson 95% CI for observed agreement
    z = 1.96
    ph = obs
    wil_lo = (ph + z**2/(2*n) - z*np.sqrt(ph*(1-ph)/n + z**2/(4*n**2))) / (1+z**2/n)
    wil_hi = (ph + z**2/(2*n) + z*np.sqrt(ph*(1-ph)/n + z**2/(4*n**2))) / (1+z**2/n)
    # permutation
    B = 20000
    perm = np.array([np.mean(rmse_best == rng.permutation(val_best))
                     for _ in range(B)])
    p_two = np.mean(np.abs(perm - null_indep) >= abs(obs - null_indep))
    log("\n================ agreement-rate inference (TOU_DC) ================")
    log(f"observed agreement: {100*obs:.1f}%  (n={n}; Wilson 95% CI "
        f"[{100*wil_lo:.1f}%, {100*wil_hi:.1f}%])")
    log(f"uniform-random benchmark: 16.7%")
    log(f"independence null with EMPIRICAL win distributions: {100*null_indep:.1f}%")
    log(f"permutation test (B={B}): mean {100*perm.mean():.1f}%, "
        f"95% range [{100*np.percentile(perm,2.5):.1f}%, "
        f"{100*np.percentile(perm,97.5):.1f}%], two-sided p={p_two:.3f}")
    log("RMSE win distribution: " + ", ".join(f"{m} {100*p_r[m]:.1f}%" for m in MODELS))
    log("value win distribution: " + ", ".join(f"{m} {100*p_v[m]:.1f}%" for m in MODELS))

    # ---------------- 3. Spearman reliability (R4-7) ----------------
    rhos = []
    for b, g in df.groupby("building"):
        g = g.set_index("model").reindex(MODELS)
        cap = g["capture"]
        if cap.isna().any() or cap.std() < 1e-9:
            continue
        rhos.append(spearmanr(-g["RMSE"].values, cap.values).correlation)
    rhos = np.array(rhos)
    n = len(rhos)
    null_sd_single = np.sqrt(1 / 5)          # exact Var of Spearman, n=6, null
    se_mean = null_sd_single / np.sqrt(n)
    zstat = rhos.mean() / se_mean
    # permutation of the mean: draw n null Spearmans from exact permutation set
    from itertools import permutations
    base = np.arange(6)
    null_rhos = np.array([spearmanr(base, np.array(p)).correlation
                          for p in permutations(range(6))])
    B = 20000
    means = rng.choice(null_rhos, size=(B, n)).mean(axis=1)
    p_perm = float(np.mean(np.abs(means) >= abs(rhos.mean())))
    log("\n================ Spearman reliability (n=6 per building) ================")
    log(f"single-building Spearman null sd = {null_sd_single:.3f} (n=6 -> individually noisy)")
    log(f"mean over {n} buildings = {rhos.mean():.3f}; null se of the mean = "
        f"{se_mean:.4f}; z = {zstat:.1f}")
    log(f"permutation p-value for the mean (B={B}): p = "
        f"{p_perm if p_perm > 0 else f'< {1/B}'}")
    log(f"share of buildings with rho > 0: {100*np.mean(rhos > 0):.1f}% "
        f"(binomial vs 50%: z = "
        f"{(np.mean(rhos>0)-0.5)/np.sqrt(0.25/n):.1f})")

    # ---------------- 4. leave-one-model-out (R4-4) ----------------
    log("\n================ leave-one-model-out agreement (TOU_DC) ================")
    loo_rows = []
    for drop in [None] + MODELS:
        keep = [m for m in MODELS if m != drop]
        agree, nn, rr = 0, 0, []
        for b, g in df.groupby("building"):
            g = g.set_index("model").reindex(keep)
            cap = g["capture"]
            if cap.isna().any() or cap.std() < 1e-9:
                continue
            nn += 1
            agree += int(g["RMSE"].idxmin() == cap.idxmax())
            rr.append(spearmanr(-g["RMSE"].values, cap.values).correlation)
        loo_rows.append(dict(dropped=drop or "(none)", n=nn,
                             agreement_pct=100 * agree / nn,
                             chance_pct=100 / len(keep),
                             mean_spearman=float(np.nanmean(rr))))
    loo = pd.DataFrame(loo_rows)
    loo.to_csv(os.path.join(OUT, "loo_agreement.csv"), index=False)
    log(loo.round(2).to_string(index=False))

    # ---------------- 5. CV-RMSE context (R2-2) ----------------
    acc = pd.read_csv(os.path.join(D.RES, "accuracy_metrics.csv"))
    sample = pd.read_csv(os.path.join(D.RES, "sample_buildings.csv"))
    log("\n================ CV-RMSE distribution (R2-2) ================")
    s = acc.groupby("model")["CVRMSE"].describe(
        percentiles=[0.25, 0.5, 0.75])[["mean", "25%", "50%", "75%"]]
    log(s.round(1).reindex(MODELS).to_string())
    cv = acc.pivot(index="building", columns="model", values="CVRMSE")
    meanload = df.groupby("building")["RMSE"].first()  # placeholder join below
    # building mean load from sample_load
    lm = pd.read_pickle(os.path.join(D.PROC, "sample_load.pkl"))
    ml = lm[lm.index.year == 2017].mean()
    joined = cv.join(ml.rename("mean_load"))
    for m in ["Ridge", "LSTM"]:
        rho = spearmanr(joined[m].dropna(),
                        joined.loc[joined[m].notna(), "mean_load"]).correlation
        log(f"Spearman(CV-RMSE_{m}, mean load) = {rho:.2f}  "
            f"(small buildings -> higher relative error)")
    small = ml[ml < 10].index
    log(f"buildings with mean load < 10 kW: {len(small)} of {len(ml)}; "
        f"their median CV-RMSE (Ridge): "
        f"{cv.loc[cv.index.isin(small), 'Ridge'].median():.0f}% vs "
        f"{cv.loc[~cv.index.isin(small), 'Ridge'].median():.0f}% for the rest")
    cvsum = acc.groupby("model")["CVRMSE"].agg(["mean", "median"])
    cvsum.to_csv(os.path.join(OUT, "cvrmse_summary.csv"))

    with open(os.path.join(OUT, "dist_analysis.txt"), "w", encoding="utf-8") as f:
        f.write("\n".join(lines))
    print("\nsaved results/rev/dist_analysis.txt")


if __name__ == "__main__":
    main()
