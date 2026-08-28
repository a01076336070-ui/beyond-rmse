"""Comfort case zone-parameter sensitivity. Re-run the pre-cooling comfort study
under several plausible zone configurations and show the qualitative mechanism is
stable: models that under-forecast on-peak severity incur the most discomfort,
while the over-forecasting model spends the most cooling energy -- regardless of
the exact thermal parameters.

Output: results/comfort_sensitivity.csv
"""
import os
import numpy as np
import pandas as pd
from scipy.stats import spearmanr

import dataio as D
import comfort as CF
import models as M

FC_DIR = os.path.join(D.PROC, "forecasts")
HOT_SUMMER_C = 32.0

CONFIGS = {
    "base (C6,R6)": {},
    "high_mass C9": {"C": 9.0},
    "low_mass C4": {"C": 4.0},
    "insulated R8": {"R": 8.0},
    "leaky R4": {"R": 4.0},
    "partial_curtail 0.2": {"curtail_frac": 0.2},
    "band 26C": {"comfort_hi": 26.0},
    "shallow precool 3": {"precool_max": 3.0},
}


def main():
    sample = pd.read_csv(os.path.join(D.RES, "sample_buildings.csv"))
    meta = sample.set_index("building_id")
    load_mat = pd.read_pickle(os.path.join(D.PROC, "sample_load.pkl"))
    wx = D.load_weather(); sw = D.build_site_weather(wx)
    test_idx = D.FULL_INDEX[D.FULL_INDEX.year == D.TEST_YEAR]
    summer = np.isin(np.asarray(test_idx.month), [6, 7, 8])
    gains = CF.internal_gain(test_idx)

    hot_sites = [s for s, w in sw.items()
                 if float(np.nanmax(w["airTemperature"].reindex(test_idx).values[summer])) >= HOT_SUMMER_C]
    bids = [b for b in sample["building_id"]
            if meta.loc[b, "site_id"] in hot_sites
            and os.path.exists(os.path.join(FC_DIR, f"{b}.pkl"))]
    print(f"warm buildings: {len(bids)}; configs: {len(CONFIGS)}", flush=True)

    # per-model peak bias (for the under-forecast -> discomfort check)
    pk = pd.read_csv(os.path.join(D.RES, "peak_metrics.csv"))
    bias = pk.groupby("model")["peak_bias"].mean().reindex(M.MODEL_NAMES).values

    rows = []
    for label, ov in CONFIGS.items():
        z = dict(CF.ZONE, **ov)
        degh = {m: [] for m in M.MODEL_NAMES}
        energy = {m: [] for m in M.MODEL_NAMES}
        for bid in bids:
            site = meta.loc[bid, "site_id"]; wsite = sw[site]
            T_out = wsite["airTemperature"].reindex(test_idx).values
            solar = CF.solar_gain(wsite, test_idx)
            col = load_mat[bid]
            op16 = col[(load_mat.index.year == 2016) & np.isin(load_mat.index.hour, CF.ONPEAK)]
            d16 = op16.groupby(op16.index.normalize()).mean()
            lo, hi = np.nanpercentile(d16, 10), np.nanpercentile(d16, 90)
            fc = pd.read_pickle(os.path.join(FC_DIR, f"{bid}.pkl"))
            for m in M.MODEL_NAMES:
                sp, qcap = CF.build_setpoints(fc[m].values.astype(float), test_idx, lo, hi, z)
                T, Q = CF.simulate(T_out, sp, qcap, gains, solar, z)
                cm = CF.comfort_metrics(T, Q, test_idx, z)
                degh[m].append(cm["comfort_degh"]); energy[m].append(cm["cooling_energy"])
        mean_degh = np.array([np.mean(degh[m]) for m in M.MODEL_NAMES])
        mean_en = np.array([np.mean(energy[m]) for m in M.MODEL_NAMES])
        rho = spearmanr(bias, mean_degh).correlation  # neg => under-forecast -> discomfort
        worst_comfort = M.MODEL_NAMES[int(np.argmax(mean_degh))]
        most_energy = M.MODEL_NAMES[int(np.argmax(mean_en))]
        for j, m in enumerate(M.MODEL_NAMES):
            rows.append(dict(config=label, model=m, comfort_degh=mean_degh[j],
                             cooling_energy=mean_en[j]))
        print(f"{label:22s} rho(bias,degh)={rho:+.2f}  worst_comfort={worst_comfort:7s}"
              f"  most_energy={most_energy}", flush=True)

    df = pd.DataFrame(rows)
    df.to_csv(os.path.join(D.RES, "comfort_sensitivity.csv"), index=False)
    print("\nmean comfort degree-hours by config x model:")
    print(df.pivot(index="config", columns="model", values="comfort_degh").round(2)
          [M.MODEL_NAMES].to_string())
    print("saved results/comfort_sensitivity.csv")


if __name__ == "__main__":
    main()
