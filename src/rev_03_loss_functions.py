"""Revision experiment E3: direct evidence that the TRAINING LOSS - not model
structure or data - drives peak under-forecasting.

Design: hold the model class, features, data and every hyperparameter fixed
(HistGradientBoostingRegressor, max_iter=500, lr=0.05, l2=1.0, seed=0) and vary
ONLY the training loss:
    squared   - squared error (the paper's configuration)
    absolute  - absolute error (L1)
    q70 / q90 - pinball (quantile) loss at tau = 0.7 / 0.9 (asymmetric,
                penalizing under-forecasts more than over-forecasts)

If squared-error training causes the peak attenuation, the signed peak bias
should move from negative toward zero/positive as the loss becomes asymmetric,
with everything else unchanged - and the dispatch value should respond.

All 200 buildings; accuracy + peak metrics + TOU_DC dispatch capture.
Output: results/rev/loss_function_metrics.csv
"""
import os
import sys
import time
import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from sklearn.ensemble import HistGradientBoostingRegressor

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import dataio as D
import operational as OP
import rev_operational as R

OUT = os.path.join(D.RES, "rev")
os.makedirs(OUT, exist_ok=True)
TARIFF = "TOU_DC"

LOSSES = {
    "squared": dict(loss="squared_error"),
    "absolute": dict(loss="absolute_error"),
    "q70": dict(loss="quantile", quantile=0.7),
    "q90": dict(loss="quantile", quantile=0.9),
}

_SW = None


def site_weather():
    global _SW
    if _SW is None:
        _SW = D.build_site_weather(D.load_weather())
    return _SW


def accuracy(a, p):
    err = p - a
    rmse = float(np.sqrt(np.mean(err ** 2)))
    mean_a = float(np.mean(a))
    return dict(RMSE=rmse, MAE=float(np.mean(np.abs(err))),
                CVRMSE=100 * rmse / mean_a if mean_a > 0 else np.nan)


def one_building(bid, site):
    sw = site_weather()
    load_mat = pd.read_pickle(os.path.join(D.PROC, "sample_load.pkl"))
    s, obs = D.clean_load_series(load_mat[bid])
    feats = D.make_features(s, sw[site])
    X = feats[D.FEATURE_COLS]
    y = feats["y"]
    valid = X.notna().all(axis=1).values
    train_is = (D.FULL_INDEX.year == D.TRAIN_YEAR) & valid
    test_is = (D.FULL_INDEX.year == D.TEST_YEAR)

    test_idx = D.FULL_INDEX[test_is]
    months = np.asarray(test_idx.month)
    prices = OP.price_series(test_idx, TARIFF)
    rate = OP.TARIFFS[TARIFF]["demand"]
    actual = y[test_is].values.astype(float)
    obs_mask = obs.values[test_is].astype(bool)

    peak16 = float(s.values[D.FULL_INDEX.year == 2016].max())
    bat = OP.size_battery(peak16)
    nb = R.bill_static(actual, prices, months, rate)
    orc = R.simulate_year_ext(actual, actual, test_idx, bat, prices, rate)
    max_save = nb - orc["total"]

    rows = []
    for lname, kw in LOSSES.items():
        mdl = HistGradientBoostingRegressor(
            max_iter=500, learning_rate=0.05, l2_regularization=1.0,
            random_state=0, **kw)
        mdl.fit(X[train_is], y[train_is])
        pred = np.clip(mdl.predict(X[test_is]), 0, None)
        met = accuracy(actual[obs_mask], pred[obs_mask])
        pm = OP.peak_metrics(actual, pred, months)
        r = R.simulate_year_ext(actual, pred, test_idx, bat, prices, rate)
        cap = (nb - r["total"]) / max_save if max_save > 1e-6 else np.nan
        rows.append(dict(building=bid, site=site, loss=lname,
                         capture=cap, save_dollar=nb - r["total"],
                         bill=r["total"], **met, **pm))
    return rows


def main():
    sample = pd.read_csv(os.path.join(D.RES, "sample_buildings.csv"))
    fc_dir = os.path.join(D.PROC, "forecasts")
    tasks = [(b, s) for b, s in zip(sample["building_id"], sample["site_id"])
             if os.path.exists(os.path.join(fc_dir, f"{b}.pkl"))]
    print(f"buildings={len(tasks)}", flush=True)
    t0 = time.perf_counter()
    results = Parallel(n_jobs=6, verbose=5)(
        delayed(one_building)(b, s) for b, s in tasks)
    print(f"done in {(time.perf_counter()-t0)/60:.1f} min", flush=True)
    df = pd.DataFrame([r for rr in results for r in rr])
    df.to_csv(os.path.join(OUT, "loss_function_metrics.csv"), index=False)
    print("saved", df.shape)
    print("\nmean by loss (same model class, only the loss varies):")
    print(df.groupby("loss")[["RMSE", "CVRMSE", "peak_bias",
                              "peak_coincident_cvrmse", "capture"]]
          .mean().round(3).reindex(list(LOSSES)).to_string())


if __name__ == "__main__":
    main()
