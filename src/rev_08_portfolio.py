"""Revision experiment E8: does the accuracy-value decoupling persist at the
building-PORTFOLIO level?

For each BDG2 site we aggregate the sampled buildings' actual loads and each
model's forecasts into one portfolio series (forecast-error cancellation acts
exactly as it would for a campus operator summing per-building forecasts), size
one shared battery by the same rule (25% of the aggregate 2016 peak, 2 h), and
repeat the dispatch evaluation. Reported per site x model: portfolio accuracy,
peak-coincident error, capture; plus the within-site Spearman(RMSE, value) and
the RMSE-best = value-best agreement across sites.

Output: results/rev/portfolio_metrics.csv, portfolio_refs.csv
"""
import os
import sys
import numpy as np
import pandas as pd
from scipy.stats import spearmanr

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import dataio as D
import models as M
import operational as OP
import rev_operational as R

FC_DIR = os.path.join(D.PROC, "forecasts")
OUT = os.path.join(D.RES, "rev")
os.makedirs(OUT, exist_ok=True)


def main():
    sample = pd.read_csv(os.path.join(D.RES, "sample_buildings.csv"))
    meta = sample.set_index("building_id")
    load_mat = pd.read_pickle(os.path.join(D.PROC, "sample_load.pkl"))
    test_idx = D.FULL_INDEX[D.FULL_INDEX.year == D.TEST_YEAR]
    months = np.asarray(test_idx.month)
    is16 = load_mat.index.year == 2016

    bids = [b for b in sample["building_id"]
            if os.path.exists(os.path.join(FC_DIR, f"{b}.pkl"))]
    sites = sorted(set(meta.loc[b, "site_id"] for b in bids))

    rows, refs = [], []
    for site in sites:
        sb = [b for b in bids if meta.loc[b, "site_id"] == site]
        agg_actual = None
        agg_pred = {m: None for m in M.MODEL_NAMES}
        agg16 = None
        for b in sb:
            fc = pd.read_pickle(os.path.join(FC_DIR, f"{b}.pkl"))
            a = fc["actual"].values.astype(float)
            agg_actual = a if agg_actual is None else agg_actual + a
            for m in M.MODEL_NAMES:
                p = fc[m].values.astype(float)
                agg_pred[m] = p if agg_pred[m] is None else agg_pred[m] + p
            s, _ = D.clean_load_series(load_mat[b])
            v = s.values[is16]
            agg16 = v if agg16 is None else agg16 + v
        # aggregate 2016 peak of the summed cleaned loads sizes the shared battery
        peak16 = float(np.max(agg16))
        bat = OP.size_battery(peak16)

        for tariff in ["TOU_DC", "DC_HEAVY"]:
            rate = OP.TARIFFS[tariff]["demand"]
            prices = OP.price_series(test_idx, tariff)
            nb = R.bill_static(agg_actual, prices, months, rate)
            orc = R.simulate_year_ext(agg_actual, agg_actual, test_idx, bat,
                                      prices, rate)
            max_save = nb - orc["total"]
            refs.append(dict(site=site, n_buildings=len(sb), tariff=tariff,
                             peak16=peak16, nobatt=nb, oracle=orc["total"],
                             max_save=max_save))
            mean_a = float(np.mean(agg_actual))
            thr = np.quantile(agg_actual, 0.95)
            pkm = agg_actual >= thr
            for m in M.MODEL_NAMES:
                p = agg_pred[m]
                err = p - agg_actual
                rmse = float(np.sqrt(np.mean(err ** 2)))
                pc = float(np.sqrt(np.mean(err[pkm] ** 2)) / mean_a * 100)
                r = R.simulate_year_ext(agg_actual, p, test_idx, bat, prices, rate)
                cap = (nb - r["total"]) / max_save if max_save > 1e-6 else np.nan
                rows.append(dict(site=site, n_buildings=len(sb), tariff=tariff,
                                 model=m, RMSE=rmse,
                                 CVRMSE=100 * rmse / mean_a,
                                 peak_coinc=pc, bill=r["total"],
                                 save_dollar=nb - r["total"], capture=cap))
        print(f"{site}: {len(sb)} buildings, agg peak16={peak16:.0f} kW", flush=True)

    df = pd.DataFrame(rows)
    rf = pd.DataFrame(refs)
    df.to_csv(os.path.join(OUT, "portfolio_metrics.csv"), index=False)
    rf.to_csv(os.path.join(OUT, "portfolio_refs.csv"), index=False)

    for tariff in ["TOU_DC", "DC_HEAVY"]:
        g = df[df.tariff == tariff]
        rhos, agree, n = [], 0, 0
        for site in sites:
            gs = g[g.site == site].set_index("model").reindex(M.MODEL_NAMES)
            if gs["capture"].isna().any() or gs["capture"].std() < 1e-9:
                continue
            rhos.append(spearmanr(-gs["RMSE"].values, gs["capture"].values).correlation)
            agree += int(gs["RMSE"].idxmin() == gs["capture"].idxmax())
            n += 1
        print(f"\n[{tariff}] portfolio level ({n} sites): "
              f"mean Spearman(RMSE,value)={np.mean(rhos):+.2f}, "
              f"RMSE-best==value-best in {agree}/{n} sites")
        print(g.groupby("model")[["RMSE", "peak_coinc", "capture"]]
              .mean().round(3).to_string())


if __name__ == "__main__":
    main()
