"""Recompute (tariff-independent) peak metrics for every building x model from the
cached forecasts. Fast: no optimization. Output: results/peak_metrics.csv
"""
import os
import numpy as np
import pandas as pd

import dataio as D
import operational as OP
import models as M

FC_DIR = os.path.join(D.PROC, "forecasts")


def main():
    sample = pd.read_csv(os.path.join(D.RES, "sample_buildings.csv"))
    meta = sample.set_index("building_id")
    test_idx = D.FULL_INDEX[D.FULL_INDEX.year == D.TEST_YEAR]
    months = np.asarray(test_idx.month)

    rows = []
    bids = [b for b in sample["building_id"]
            if os.path.exists(os.path.join(FC_DIR, f"{b}.pkl"))]
    for bid in bids:
        fc = pd.read_pickle(os.path.join(FC_DIR, f"{bid}.pkl"))
        actual = fc["actual"].values.astype(float)
        for name in M.MODEL_NAMES:
            pm = OP.peak_metrics(actual, fc[name].values.astype(float), months)
            pm.update(building=bid, model=name,
                      use=meta.loc[bid, "primaryspaceusage"],
                      site=meta.loc[bid, "site_id"])
            rows.append(pm)
    df = pd.DataFrame(rows)
    df.to_csv(os.path.join(D.RES, "peak_metrics.csv"), index=False)
    print("saved results/peak_metrics.csv", df.shape)
    print(df.groupby("model")[["peak_time_mae", "peak_mag_nmae", "peak_bias",
                               "monthly_peak_nmae", "peak_coincident_cvrmse",
                               "ramp_onset_mae"]].mean().round(2).to_string())


if __name__ == "__main__":
    main()
