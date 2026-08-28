"""Revision experiment E1+E2: oracle horizon, terminal SoC, intra-day
re-optimization, battery throughput / equivalent cycles, degradation-aware
dispatch. Reuses the cached day-ahead forecasts (no retraining).

Per building (primary tariff TOU_DC):
  refs   : no-battery bill; oracle variants = daily (24 h receding), daily with
           terminal-SoC constraint, 48-h receding, monthly perfect-foresight
           (single LP per billing month); throughput of daily/monthly oracles.
  models : for each of the 6 forecasters, dispatch variants
           base      - the paper's controller (with throughput tracking)
           terminal  - daily LP constrained to SoC_24 = SoC_init
           deg05     - degradation-aware dispatch ($0.05/kWh discharged in LP)
           midday    - mid-day re-optimization at 12:00 (60-building subset)
Under DC_HEAVY only the oracle variants are recomputed (model bills are
identical to the archived run and are reused for capture).

Outputs: results/rev/dispatch_refs_ext.csv, results/rev/dispatch_models_ext.csv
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

DEG_COST = 0.05     # $/kWh discharged, degradation-aware dispatch variant


def one_building(bid, midday_subset):
    test_idx = D.FULL_INDEX[D.FULL_INDEX.year == D.TEST_YEAR]
    months = np.asarray(test_idx.month)
    load_mat = pd.read_pickle(os.path.join(D.PROC, "sample_load.pkl"))
    peak16 = float(load_mat[load_mat.index.year == 2016][bid].max())
    bat = OP.size_battery(peak16)
    fc = pd.read_pickle(os.path.join(FC_DIR, f"{bid}.pkl"))
    actual = fc["actual"].values.astype(float)

    refs, rows = [], []
    for tariff in ["TOU_DC", "DC_HEAVY"]:
        rate = OP.TARIFFS[tariff]["demand"]
        prices = OP.price_series(test_idx, tariff)
        nb = R.bill_static(actual, prices, months, rate)
        od = R.simulate_year_ext(actual, actual, test_idx, bat, prices, rate)
        ot = R.simulate_year_ext(actual, actual, test_idx, bat, prices, rate,
                                 terminal_eq=True)
        o48 = R.oracle_48h(actual, test_idx, bat, prices, rate)
        om = R.oracle_monthly(actual, test_idx, bat, prices, rate)
        refs.append(dict(building=bid, tariff=tariff, peak16=peak16,
                         pmax=bat["pmax"], ecap=bat["ecap"], nobatt=nb,
                         oracle_daily=od["total"],
                         oracle_daily_term=ot["total"],
                         oracle_48h=o48["total"],
                         oracle_monthly=om["total"],
                         oracle_daily_cycles=od["eq_cycles"],
                         oracle_monthly_cycles=om["eq_cycles"],
                         oracle_daily_discharged=od["discharged"],
                         oracle_monthly_discharged=om["discharged"]))
        if tariff != "TOU_DC":
            continue
        for name in M.MODEL_NAMES:
            pred = fc[name].values.astype(float)
            variants = {"base": dict(),
                        "terminal": dict(terminal_eq=True),
                        "deg05": dict(deg_cost=DEG_COST)}
            if bid in midday_subset:
                variants["midday"] = dict(midday_reopt=True)
            for vname, kw in variants.items():
                r = R.simulate_year_ext(actual, pred, test_idx, bat, prices,
                                        rate, **kw)
                rows.append(dict(building=bid, tariff=tariff, model=name,
                                 variant=vname, bill=r["total"],
                                 energy_cost=r["energy_cost"],
                                 demand_cost=r["demand_cost"],
                                 charged=r["charged"],
                                 discharged=r["discharged"],
                                 eq_cycles=r["eq_cycles"],
                                 simult_hours=r["simult_hours"]))
    return refs, rows


def main():
    sample = pd.read_csv(os.path.join(D.RES, "sample_buildings.csv"))
    bids = [b for b in sample["building_id"]
            if os.path.exists(os.path.join(FC_DIR, f"{b}.pkl"))]
    midday_subset = set(pd.read_csv(
        os.path.join(D.RES, "wnoise_subset.csv"))["building_id"])
    print(f"buildings={len(bids)}  midday subset={len(midday_subset)}", flush=True)

    t0 = time.perf_counter()
    results = Parallel(n_jobs=8, verbose=5)(
        delayed(one_building)(b, midday_subset) for b in bids)
    print(f"done in {(time.perf_counter()-t0)/60:.1f} min", flush=True)

    refs = pd.DataFrame([r for rr, _ in results for r in rr])
    rows = pd.DataFrame([r for _, mm in results for r in mm])
    refs.to_csv(os.path.join(OUT, "dispatch_refs_ext.csv"), index=False)
    rows.to_csv(os.path.join(OUT, "dispatch_models_ext.csv"), index=False)
    print("saved", refs.shape, rows.shape)

    r = refs[refs["tariff"] == "TOU_DC"]
    print("\n[TOU_DC] oracle bill vs horizon (mean $):")
    print(r[["oracle_daily", "oracle_daily_term", "oracle_48h",
             "oracle_monthly"]].mean().round(1).to_string())
    gap = (r["oracle_daily"] - r["oracle_monthly"])
    sav = (r["nobatt"] - r["oracle_monthly"])
    print(f"daily-vs-monthly oracle gap: mean ${gap.mean():.0f}, "
          f"median ${gap.median():.0f}, as % of monthly-oracle savings: "
          f"mean {100*(gap/sav.replace(0,np.nan)).mean():.2f}%")
    b = rows[(rows["variant"] == "base")]
    print("\nmean equivalent full cycles per model (year, TOU_DC):")
    print(b.groupby("model")["eq_cycles"].mean().round(1).to_string())
    print("\nplanned simultaneous charge+discharge hours (should be ~0):",
          int(b["simult_hours"].sum()))


if __name__ == "__main__":
    main()
