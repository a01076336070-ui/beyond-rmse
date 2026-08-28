"""Revision experiment E7: is value-based (or peak-metric-based) model selection
implementable EX ANTE?

Protocol: split the 2017 test year into a selection window H1 (Jan-Jun) and a
deployment window H2 (Jul-Dec). All selection statistics are computed on H1
only - information an operator would actually possess before H2 - and the
selected model is then evaluated on H2 realized value.

Selection criteria on H1: RMSE; MAE; peak-coincident CV-RMSE (top-5% hours of
H1); simulated dispatch capture on H1. Benchmarks: ex-post H2-best (upper
bound), random selection (mean over models), and the paper's full-year RMSE
pick. Demand charges are monthly, so H1/H2 bills are separable; the battery
starts each window at its initial SoC.

Output: results/rev/exante_selection.csv (per building x model x window)
"""
import os
import sys
import time
import numpy as np
import pandas as pd
from joblib import Parallel, delayed

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import dataio as D
import models as M
import operational as OP
import rev_operational as R

FC_DIR = os.path.join(D.PROC, "forecasts")
OUT = os.path.join(D.RES, "rev")
os.makedirs(OUT, exist_ok=True)
TARIFF = "TOU_DC"


def window_metrics(actual, pred, obs, idx, prices, months, bat, rate):
    """Accuracy + peak-coincident + dispatch value over one window."""
    a, p = actual[obs], pred[obs]
    err = p - a
    rmse = float(np.sqrt(np.mean(err ** 2)))
    mae = float(np.mean(np.abs(err)))
    mean_a = float(np.mean(a))
    thr = np.quantile(a, 0.95)
    m = a >= thr
    pc = float(np.sqrt(np.mean((p[m] - a[m]) ** 2)) / mean_a * 100) if mean_a > 0 else np.nan
    r = R.simulate_year_ext(actual, pred, idx, bat, prices, rate)
    return dict(RMSE=rmse, MAE=mae, peak_coinc=pc, bill=r["total"])


def one_building(bid):
    test_idx = D.FULL_INDEX[D.FULL_INDEX.year == D.TEST_YEAR]
    load_mat = pd.read_pickle(os.path.join(D.PROC, "sample_load.pkl"))
    peak16 = float(load_mat[load_mat.index.year == 2016][bid].max())
    bat = OP.size_battery(peak16)
    rate = OP.TARIFFS[TARIFF]["demand"]
    fc = pd.read_pickle(os.path.join(FC_DIR, f"{bid}.pkl"))
    actual = fc["actual"].values.astype(float)
    observed = fc["observed"].values.astype(bool)

    h1 = np.asarray(test_idx.month) <= 6
    rows = []
    for wname, mask in [("H1", h1), ("H2", ~h1)]:
        idx = test_idx[mask]
        prices = OP.price_series(idx, TARIFF)
        months = np.asarray(idx.month)
        act = actual[mask]
        obs = observed[mask]
        nb = R.bill_static(act, prices, months, rate)
        orc = R.simulate_year_ext(act, act, idx, bat, prices, rate)
        max_save = nb - orc["total"]
        for name in M.MODEL_NAMES:
            met = window_metrics(act, fc[name].values.astype(float)[mask],
                                 obs, idx, prices, months, bat, rate)
            cap = (nb - met["bill"]) / max_save if max_save > 1e-6 else np.nan
            rows.append(dict(building=bid, window=wname, model=name,
                             nobatt=nb, oracle=orc["total"],
                             max_save=max_save, capture=cap,
                             save_dollar=nb - met["bill"], **met))
    return rows


def main():
    sample = pd.read_csv(os.path.join(D.RES, "sample_buildings.csv"))
    bids = [b for b in sample["building_id"]
            if os.path.exists(os.path.join(FC_DIR, f"{b}.pkl"))]
    print(f"buildings={len(bids)}", flush=True)
    t0 = time.perf_counter()
    results = Parallel(n_jobs=4, verbose=5)(delayed(one_building)(b) for b in bids)
    print(f"done in {(time.perf_counter()-t0)/60:.1f} min", flush=True)
    df = pd.DataFrame([r for rr in results for r in rr])
    df.to_csv(os.path.join(OUT, "exante_selection.csv"), index=False)
    print("saved", df.shape)

    # ---- strategy evaluation ----
    fy = pd.read_csv(os.path.join(D.RES, "accuracy_metrics.csv"))
    picks = []
    for b in df["building"].unique():
        g1 = df[(df.building == b) & (df.window == "H1")].set_index("model")
        g2 = df[(df.building == b) & (df.window == "H2")].set_index("model")
        if g2["capture"].isna().any() or g1["capture"].isna().any():
            continue
        gfy = fy[fy.building == b].set_index("model")
        strat = {
            "RMSE_H1": g1["RMSE"].idxmin(),
            "MAE_H1": g1["MAE"].idxmin(),
            "peak_coinc_H1": g1["peak_coinc"].idxmin(),
            "capture_H1": g1["capture"].idxmax(),
            "RMSE_full_year": gfy["RMSE"].idxmin(),
            "expost_best_H2": g2["capture"].idxmax(),
        }
        best_cap = g2["capture"].max()
        best_sd = g2.loc[g2["capture"].idxmax(), "save_dollar"]
        for sname, pick in strat.items():
            picks.append(dict(building=b, strategy=sname, pick=pick,
                              h2_capture=g2.loc[pick, "capture"],
                              h2_save=g2.loc[pick, "save_dollar"],
                              regret_cap=best_cap - g2.loc[pick, "capture"],
                              regret_dollar=best_sd - g2.loc[pick, "save_dollar"],
                              agree=int(pick == strat["expost_best_H2"])))
        picks.append(dict(building=b, strategy="random", pick="-",
                          h2_capture=g2["capture"].mean(),
                          h2_save=g2["save_dollar"].mean(),
                          regret_cap=best_cap - g2["capture"].mean(),
                          regret_dollar=best_sd - g2["save_dollar"].mean(),
                          agree=np.nan))
    pk = pd.DataFrame(picks)
    pk.to_csv(os.path.join(OUT, "exante_strategies.csv"), index=False)
    summ = pk.groupby("strategy").agg(
        mean_h2_capture=("h2_capture", "mean"),
        median_h2_capture=("h2_capture", "median"),
        mean_regret_dollar=("regret_dollar", "mean"),
        median_regret_dollar=("regret_dollar", "median"),
        agree_pct=("agree", lambda x: 100 * np.nanmean(x)))
    summ.to_csv(os.path.join(OUT, "exante_summary.csv"))
    print("\nH2 deployment value by selection strategy:")
    print(summ.round(3).to_string())


if __name__ == "__main__":
    main()
