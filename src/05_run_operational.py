"""Compute operational-value metrics for every sampled building and model:
forecast-driven battery economics (bill, savings, capture rate) + peak metrics.

Usage:  py -3 src/05_run_operational.py [TARIFF]   (default TOU_DC)

Outputs:
  results/operational_metrics_<TARIFF>.csv   (per building x model)
  results/operational_refs_<TARIFF>.csv      (per building references)
"""
import os
import sys
import glob
import time
import numpy as np
import pandas as pd

import dataio as D
import operational as OP
import models as M

FC_DIR = os.path.join(D.PROC, "forecasts")


def bill_static(load, prices, months, rate):
    e = float(np.sum(prices * load))
    dfm = pd.DataFrame({"net": load, "m": months})
    return e + float(rate * dfm.groupby("m")["net"].max().sum())


def main():
    tariff = sys.argv[1] if len(sys.argv) > 1 else "TOU_DC"
    rate = OP.TARIFFS[tariff]["demand"]

    sample = pd.read_csv(os.path.join(D.RES, "sample_buildings.csv"))
    meta = sample.set_index("building_id")
    load_mat = pd.read_pickle(os.path.join(D.PROC, "sample_load.pkl"))
    peak16 = load_mat[load_mat.index.year == 2016].max()

    test_idx = D.FULL_INDEX[D.FULL_INDEX.year == D.TEST_YEAR]
    prices = OP.price_series(test_idx, tariff)
    months = np.asarray(test_idx.month)

    bids = [b for b in sample["building_id"]
            if os.path.exists(os.path.join(FC_DIR, f"{b}.pkl"))]
    print(f"tariff={tariff}  buildings available={len(bids)}/{len(sample)}", flush=True)

    rows, refs, failed = [], [], []
    t0 = time.perf_counter()
    for i, bid in enumerate(bids, 1):
        try:
            fc = pd.read_pickle(os.path.join(FC_DIR, f"{bid}.pkl"))
            actual = fc["actual"].values.astype(float)
            bat = OP.size_battery(float(peak16[bid]))

            nb = bill_static(actual, prices, months, rate)
            orc = OP.simulate_year(actual, actual, test_idx, bat, prices, rate)
            max_save = nb - orc["total"]
            refs.append(dict(building=bid, use=meta.loc[bid, "primaryspaceusage"],
                             site=meta.loc[bid, "site_id"], tariff=tariff,
                             peak16=float(peak16[bid]), pmax=bat["pmax"], ecap=bat["ecap"],
                             nobatt_bill=nb, oracle_bill=orc["total"], max_save=max_save))

            for name in M.MODEL_NAMES:
                pred = fc[name].values.astype(float)
                r = OP.simulate_year(actual, pred, test_idx, bat, prices, rate)
                pm = OP.peak_metrics(actual, pred, months)
                cap = (nb - r["total"]) / max_save if max_save > 1e-6 else np.nan
                rows.append(dict(building=bid, use=meta.loc[bid, "primaryspaceusage"],
                                 site=meta.loc[bid, "site_id"], tariff=tariff, model=name,
                                 bill=r["total"], energy_cost=r["energy_cost"],
                                 demand_cost=r["demand_cost"],
                                 save_dollar=nb - r["total"],
                                 save_pct=100 * (nb - r["total"]) / nb,
                                 capture=cap, **pm))
        except Exception as ex:
            failed.append(bid)
            print(f"  {bid} FAILED: {type(ex).__name__}: {ex}", flush=True)
        if i % 10 == 0 or i == len(bids):
            el = time.perf_counter() - t0
            print(f"[{i}/{len(bids)}] {el/i:4.1f}s/bldg eta {el/i*(len(bids)-i)/60:4.1f}min",
                  flush=True)
    if failed:
        print("FAILED:", failed, flush=True)

    mdf = pd.DataFrame(rows)
    rdf = pd.DataFrame(refs)
    mdf.to_csv(os.path.join(D.RES, f"operational_metrics_{tariff}.csv"), index=False)
    rdf.to_csv(os.path.join(D.RES, f"operational_refs_{tariff}.csv"), index=False)
    print("\nsaved operational metrics", mdf.shape, "refs", rdf.shape)
    print("\nmean capture / savings by model:\n",
          mdf.groupby("model")[["capture", "save_pct", "peak_time_mae",
                                "peak_bias", "monthly_peak_mape"]].mean().round(3).to_string())


if __name__ == "__main__":
    main()
