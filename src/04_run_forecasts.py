"""Generate day-ahead forecasts for every sampled building and all models,
cache them, and compute standard accuracy metrics.

Resumable: a building whose forecast file already exists is not re-forecast;
its metrics are recomputed from the cached forecast.

Usage:
  py -3 src/04_run_forecasts.py [LIMIT]
    LIMIT (optional): only process the first N buildings (for validation).

Outputs:
  data/processed/forecasts/<building_id>.pkl   (per-building forecast table)
  results/accuracy_metrics.csv                 (long: building, model, metrics)
"""
import os
import sys
import time
import numpy as np
import pandas as pd

import dataio as D
import models as M

FC_DIR = os.path.join(D.PROC, "forecasts")
os.makedirs(FC_DIR, exist_ok=True)


def accuracy(actual, pred):
    a = np.asarray(actual, float)
    p = np.asarray(pred, float)
    err = p - a
    rmse = float(np.sqrt(np.mean(err ** 2)))
    mae = float(np.mean(np.abs(err)))
    mean_a = float(np.mean(a))
    cvrmse = 100.0 * rmse / mean_a if mean_a > 0 else np.nan
    # MAPE on hours with non-trivial actual (avoid blow-up)
    thr = 0.01 * mean_a
    m = a > thr
    mape = 100.0 * float(np.mean(np.abs(err[m]) / a[m])) if m.any() else np.nan
    denom = np.abs(a) + np.abs(p)
    smape = 100.0 * float(np.mean(2 * np.abs(err)[denom > 0] / denom[denom > 0]))
    ss_res = float(np.sum(err ** 2))
    ss_tot = float(np.sum((a - mean_a) ** 2))
    r2 = 1 - ss_res / ss_tot if ss_tot > 0 else np.nan
    return dict(RMSE=rmse, MAE=mae, MAPE=mape, sMAPE=smape, CVRMSE=cvrmse, R2=r2)


def main():
    limit = int(sys.argv[1]) if len(sys.argv) > 1 else None

    sample = pd.read_csv(os.path.join(D.RES, "sample_buildings.csv"))
    meta = sample.set_index("building_id")
    load_mat = pd.read_pickle(os.path.join(D.PROC, "sample_load.pkl"))
    wx = D.load_weather()
    sw = D.build_site_weather(wx)

    bids = list(sample["building_id"])
    if limit:
        bids = bids[:limit]

    rows = []
    failed = []
    t_start = time.perf_counter()
    for i, bid in enumerate(bids, 1):
        try:
            site = meta.loc[bid, "site_id"]
            fc_path = os.path.join(FC_DIR, f"{bid}.pkl")
            if os.path.exists(fc_path):
                fc = pd.read_pickle(fc_path)
            else:
                s, obs = D.clean_load_series(load_mat[bid])
                feats = D.make_features(s, sw[site])
                fc = M.run_all_models(s, sw[site]["airTemperature"], feats, obs)
                fc.to_pickle(fc_path)

            obs_mask = fc["observed"].values.astype(bool)
            a = fc["actual"].values[obs_mask]
            for name in M.MODEL_NAMES:
                met = accuracy(a, fc[name].values[obs_mask])
                met.update(building=bid, model=name,
                           use=meta.loc[bid, "primaryspaceusage"], site=site)
                rows.append(met)

            el = time.perf_counter() - t_start
            print(f"[{i}/{len(bids)}] {bid:28s} {el/i:5.1f}s/bldg  "
                  f"eta {el/i*(len(bids)-i)/60:5.1f}min", flush=True)
        except Exception as ex:
            failed.append(bid)
            print(f"[{i}/{len(bids)}] {bid:28s} FAILED: {type(ex).__name__}: {ex}",
                  flush=True)

    if failed:
        print("\nFAILED buildings:", failed)

    res = pd.DataFrame(rows)[["building", "use", "site", "model",
                              "RMSE", "MAE", "MAPE", "sMAPE", "CVRMSE", "R2"]]
    out = os.path.join(D.RES, "accuracy_metrics.csv")
    res.to_csv(out, index=False)
    print("\nsaved", out, res.shape)
    print("\nmean accuracy by model:\n",
          res.groupby("model")[["RMSE", "MAE", "CVRMSE", "R2"]].mean().round(3).to_string())


if __name__ == "__main__":
    main()
