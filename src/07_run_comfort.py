"""Secondary case study driver: forecast-driven HVAC pre-cooling comfort outcomes
on warm-climate buildings. Reports, per building x model, comfort violation
degree-hours and seasonal cooling energy. Framing: with identical RMSE, the sign
of a model's peak bias decides whether it fails by DISCOMFORT (under-forecast,
too little pre-cool) or by ENERGY WASTE (over-forecast) -- RMSE cannot tell them
apart.

Usage:  py -3 src/07_run_comfort.py
Output: results/comfort_metrics.csv
"""
import os
import glob
import numpy as np
import pandas as pd

import dataio as D
import comfort as CF
import models as M

FC_DIR = os.path.join(D.PROC, "forecasts")
HOT_SUMMER_C = 32.0   # include sites whose summer peak outdoor temp reaches this


def main():
    sample = pd.read_csv(os.path.join(D.RES, "sample_buildings.csv"))
    meta = sample.set_index("building_id")
    load_mat = pd.read_pickle(os.path.join(D.PROC, "sample_load.pkl"))
    wx = D.load_weather(); sw = D.build_site_weather(wx)
    test_idx = D.FULL_INDEX[D.FULL_INDEX.year == D.TEST_YEAR]
    summer = np.isin(np.asarray(test_idx.month), [6, 7, 8])

    # warm sites only
    hot_sites = []
    for site, wsite in sw.items():
        tmax = float(np.nanmax(wsite["airTemperature"].reindex(test_idx).values[summer]))
        if tmax >= HOT_SUMMER_C:
            hot_sites.append(site)
    print("warm sites:", sorted(hot_sites))

    gains = CF.internal_gain(test_idx)
    rows = []
    bids = [b for b in sample["building_id"]
            if meta.loc[b, "site_id"] in hot_sites
            and os.path.exists(os.path.join(FC_DIR, f"{b}.pkl"))]
    print(f"warm-climate buildings available: {len(bids)}", flush=True)

    for i, bid in enumerate(bids, 1):
        site = meta.loc[bid, "site_id"]
        wsite = sw[site]
        T_out = wsite["airTemperature"].reindex(test_idx).values
        solar = CF.solar_gain(wsite, test_idx)

        col = load_mat[bid]
        op16 = col[(load_mat.index.year == 2016) & np.isin(load_mat.index.hour, CF.ONPEAK)]
        d16 = op16.groupby(op16.index.normalize()).mean()
        lo, hi = np.nanpercentile(d16, 10), np.nanpercentile(d16, 90)

        fc = pd.read_pickle(os.path.join(FC_DIR, f"{bid}.pkl"))
        for name in M.MODEL_NAMES + ["Oracle"]:
            pred = fc["actual"].values if name == "Oracle" else fc[name].values
            sp, qcap = CF.build_setpoints(pred.astype(float), test_idx, lo, hi)
            T, Q = CF.simulate(T_out, sp, qcap, gains, solar)
            cm = CF.comfort_metrics(T, Q, test_idx)
            rows.append(dict(building=bid, use=meta.loc[bid, "primaryspaceusage"],
                             site=site, model=name,
                             comfort_degh=cm["comfort_degh"],
                             viol_hours=cm["viol_hours"],
                             cooling_energy=cm["cooling_energy"],
                             precool_energy=cm["precool_energy"],
                             op_cost=CF.operational_cost(cm)))
        if i % 10 == 0 or i == len(bids):
            print(f"[{i}/{len(bids)}]", flush=True)

    df = pd.DataFrame(rows)
    df.to_csv(os.path.join(D.RES, "comfort_metrics.csv"), index=False)
    print("saved results/comfort_metrics.csv", df.shape)
    md = df[df["model"] != "Oracle"].groupby("model")[
        ["comfort_degh", "viol_hours", "cooling_energy"]].mean().reindex(M.MODEL_NAMES)
    print("\nmean comfort by model (warm buildings):\n", md.round(2).to_string())


if __name__ == "__main__":
    main()
