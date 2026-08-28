"""Revision experiment E4: sensitivity of the headline results (RMSE-best =
value-best agreement, Spearman(RMSE,value), $ regret) to random seeds and to
model hyperparameters.

On the stratified 60-building subset (the same subset as the weather-noise
robustness test), the four stochastic models (RF, HistGBM, MLP, LSTM) are
retrained under:
    seed0 / seed1 / seed2 - identical hyperparameters, different random seeds
    altconfig             - seed 0 but alternative hyperparameters:
                            RF 600 trees; HistGBM lr=0.10; MLP (64,);
                            LSTM hidden=32
Naive and Ridge are deterministic and shared. For every replicate the full
6-model comparison (accuracy vs TOU_DC dispatch value) is recomputed.

Output: results/rev/seed_hparam_metrics.csv, seed_hparam_summary.csv
"""
import os
import sys
import time
from functools import partial
import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from scipy.stats import spearmanr
from sklearn.linear_model import Ridge
from sklearn.ensemble import RandomForestRegressor, HistGradientBoostingRegressor
from sklearn.neural_network import MLPRegressor
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import dataio as D
import models as M
import operational as OP
import rev_operational as R

OUT = os.path.join(D.RES, "rev")
os.makedirs(OUT, exist_ok=True)
TARIFF = "TOU_DC"
MODELS = M.MODEL_NAMES

_SW = None


def site_weather():
    global _SW
    if _SW is None:
        _SW = D.build_site_weather(D.load_weather())
    return _SW


def tabular_sets(seed):
    base = {
        "Ridge": make_pipeline(StandardScaler(), Ridge(alpha=1.0)),
        "RF": RandomForestRegressor(n_estimators=300, n_jobs=4,
                                    random_state=seed),
        "HistGBM": HistGradientBoostingRegressor(
            max_iter=500, learning_rate=0.05, l2_regularization=1.0,
            random_state=seed),
        "MLP": make_pipeline(StandardScaler(), MLPRegressor(
            hidden_layer_sizes=(128, 64), alpha=1e-3, max_iter=400,
            early_stopping=True, n_iter_no_change=15, random_state=seed)),
    }
    alt = {
        "Ridge": make_pipeline(StandardScaler(), Ridge(alpha=1.0)),
        "RF": RandomForestRegressor(n_estimators=600, n_jobs=4,
                                    random_state=0),
        "HistGBM": HistGradientBoostingRegressor(
            max_iter=500, learning_rate=0.10, l2_regularization=1.0,
            random_state=0),
        "MLP": make_pipeline(StandardScaler(), MLPRegressor(
            hidden_layer_sizes=(64,), alpha=1e-3, max_iter=400,
            early_stopping=True, n_iter_no_change=15, random_state=0)),
    }
    return base, alt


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
    train_year = (D.FULL_INDEX.year == D.TRAIN_YEAR)

    test_idx = D.FULL_INDEX[test_is]
    months = np.asarray(test_idx.month)
    prices = OP.price_series(test_idx, TARIFF)
    rate = OP.TARIFFS[TARIFF]["demand"]
    actual = y[test_is].values.astype(float)
    obs_mask = obs.values[test_is].astype(bool)
    naive = np.clip(X["lag168"][test_is].values, 0, None)

    peak16 = float(s.values[D.FULL_INDEX.year == 2016].max())
    bat = OP.size_battery(peak16)
    nb = R.bill_static(actual, prices, months, rate)
    orc = R.simulate_year_ext(actual, actual, test_idx, bat, prices, rate)
    max_save = nb - orc["total"]

    temp = sw[site]["airTemperature"]
    orig_lstm_cls = M.DayLSTM
    rows = []
    for rep in ["seed0", "seed1", "seed2", "altconfig"]:
        preds = {"Naive": naive}
        if rep.startswith("seed"):
            seed = int(rep[-1])
            tab, _ = tabular_sets(seed)
            M.SEED = seed
            M.DayLSTM = orig_lstm_cls
        else:
            seed = 0
            _, tab = tabular_sets(0)
            M.SEED = 0
            M.DayLSTM = partial(orig_lstm_cls, hidden=32)
        for name, mdl in tab.items():
            mdl.fit(X[train_is], y[train_is])
            preds[name] = np.clip(mdl.predict(X[test_is]), 0, None)
        preds["LSTM"] = M._run_lstm(s, temp, train_year)
        M.SEED = 0
        M.DayLSTM = orig_lstm_cls

        for name in MODELS:
            p = preds[name]
            a = actual[obs_mask]
            rmse = float(np.sqrt(np.mean((p[obs_mask] - a) ** 2)))
            r = R.simulate_year_ext(actual, p, test_idx, bat, prices, rate)
            cap = (nb - r["total"]) / max_save if max_save > 1e-6 else np.nan
            rows.append(dict(building=bid, replicate=rep, model=name,
                             RMSE=rmse, capture=cap,
                             save_dollar=nb - r["total"]))
    return rows


def main():
    subset = pd.read_csv(os.path.join(D.RES, "wnoise_subset.csv"))["building_id"]
    meta = pd.read_csv(os.path.join(D.RES, "sample_buildings.csv")).set_index(
        "building_id")
    tasks = [(b, meta.loc[b, "site_id"]) for b in subset]
    print(f"subset buildings={len(tasks)}", flush=True)
    t0 = time.perf_counter()
    results = Parallel(n_jobs=3, verbose=5)(
        delayed(one_building)(b, s) for b, s in tasks)
    print(f"done in {(time.perf_counter()-t0)/60:.1f} min", flush=True)
    df = pd.DataFrame([r for rr in results for r in rr])
    df.to_csv(os.path.join(OUT, "seed_hparam_metrics.csv"), index=False)

    summ_rows = []
    for rep in ["seed0", "seed1", "seed2", "altconfig"]:
        g = df[df.replicate == rep]
        agree, n, rhos, reg = 0, 0, [], []
        for b in g["building"].unique():
            gb = g[g.building == b].set_index("model").reindex(MODELS)
            if gb["capture"].isna().any() or gb["capture"].std() < 1e-9:
                continue
            n += 1
            agree += int(gb["RMSE"].idxmin() == gb["capture"].idxmax())
            rhos.append(spearmanr(-gb["RMSE"].values,
                                  gb["capture"].values).correlation)
            reg.append(gb["save_dollar"].max()
                       - gb.loc[gb["RMSE"].idxmin(), "save_dollar"])
        summ_rows.append(dict(replicate=rep, n=n,
                              agreement_pct=100 * agree / n,
                              mean_spearman=float(np.mean(rhos)),
                              mean_regret=float(np.mean(reg)),
                              median_regret=float(np.median(reg))))
    summ = pd.DataFrame(summ_rows)
    summ.to_csv(os.path.join(OUT, "seed_hparam_summary.csv"), index=False)
    print(summ.round(3).to_string(index=False))


if __name__ == "__main__":
    main()
