"""Revision experiment E5: weather-forecast-noise robustness with MULTIPLE
noise realizations and an autocorrelated-noise variant.

The paper's test (09_weather_noise_gen) used one realization of independent
zero-mean Gaussian noise added to the 2017 (test-year) weather features only:
sigma = 2.0 degC air / dew temperature, 1.0 m/s wind (clipped at 0), 1.5 degC
daily-mean temperature; training-year weather stays clean. Here we:

  - train all six models ONCE per building on clean 2016 data,
  - generate 5 independent iid realizations (the paper's process, new seeds)
    and 5 AR(1) realizations (phi = 0.8, matched marginal sigma; daily-mean
    temperature recomputed from the noisy air temperature - temporally
    correlated errors, closer to real NWP error),
  - evaluate accuracy and TOU_DC dispatch value under every realization plus
    the clean control, all from the SAME trained models.

60-building stratified subset (as in the paper).
Output: results/rev/wnoise_multi_metrics.csv, wnoise_multi_summary.csv
"""
import os
import sys
import time
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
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
SIGMA = {"airTemperature": 2.0, "dewTemperature": 2.0, "windSpeed": 1.0,
         "temp_dailymean": 1.5}
PHI = 0.8
N_REAL = 5

_SW = None


def site_weather():
    global _SW
    if _SW is None:
        _SW = D.build_site_weather(D.load_weather())
    return _SW


# ---- LSTM train / predict split (same architecture & training as models.py) --
def train_lstm(load_clean, temp_clean, train_hours, epochs=160, batch=32):
    torch.manual_seed(M.SEED); np.random.seed(M.SEED)
    enc, dec, tgt, dy, load_mean = M._day_tensors(load_clean, temp_clean,
                                                  train_hours)
    tr = dy == D.TRAIN_YEAR
    Xe, Xd, Yt = (torch.tensor(enc[tr]), torch.tensor(dec[tr]),
                  torch.tensor(tgt[tr]))
    n = len(Xe); k = max(8, int(0.12 * n))
    perm = torch.arange(n)
    tr_i, va_i = perm[: n - k], perm[n - k:]
    model = M.DayLSTM()
    opt = torch.optim.Adam(model.parameters(), lr=3e-3, weight_decay=1e-5)
    sched = torch.optim.lr_scheduler.ReduceLROnPlateau(opt, factor=0.5,
                                                       patience=6)
    lossf = nn.MSELoss()
    best, best_state, wait = 1e9, None, 0
    for ep in range(epochs):
        model.train()
        order = tr_i[torch.randperm(len(tr_i))]
        for i in range(0, len(order), batch):
            b = order[i:i + batch]
            opt.zero_grad()
            loss = lossf(model(Xe[b], Xd[b]), Yt[b])
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
        model.eval()
        with torch.no_grad():
            vl = lossf(model(Xe[va_i], Xd[va_i]), Yt[va_i]).item()
        sched.step(vl)
        if vl < best - 1e-5:
            best = vl
            best_state = {kk: v.clone() for kk, v in model.state_dict().items()}
            wait = 0
        else:
            wait += 1
            if wait >= 20:
                break
    if best_state:
        model.load_state_dict(best_state)
    model.eval()
    return model, load_mean


def predict_lstm(model, load_mean, load_clean, temp_series, train_hours):
    enc, dec, _, dy, _ = M._day_tensors(load_clean, temp_series, train_hours)
    te = dy == D.TEST_YEAR
    with torch.no_grad():
        yhat = model(torch.tensor(enc[te]), torch.tensor(dec[te])).numpy()
    return np.clip((yhat * load_mean).reshape(-1), 0, None)


def make_noise(rng, n, sigma, kind):
    if kind == "iid":
        return rng.normal(0, sigma, n)
    # AR(1) with matched marginal sigma
    e = rng.normal(0, sigma * np.sqrt(1 - PHI ** 2), n)
    out = np.empty(n)
    out[0] = rng.normal(0, sigma)
    for t in range(1, n):
        out[t] = PHI * out[t - 1] + e[t]
    return out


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
    test_rows = np.asarray(test_is)
    n_test = int(test_rows.sum())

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

    # ---- train once on clean data ----
    tab = {
        "Ridge": make_pipeline(StandardScaler(), Ridge(alpha=1.0)),
        "RF": RandomForestRegressor(n_estimators=300, n_jobs=4, random_state=0),
        "HistGBM": HistGradientBoostingRegressor(
            max_iter=500, learning_rate=0.05, l2_regularization=1.0,
            random_state=0),
        "MLP": make_pipeline(StandardScaler(), MLPRegressor(
            hidden_layer_sizes=(128, 64), alpha=1e-3, max_iter=400,
            early_stopping=True, n_iter_no_change=15, random_state=0)),
    }
    for mdl in tab.values():
        mdl.fit(X[train_is], y[train_is])
    lstm, load_mean = train_lstm(s, sw[site]["airTemperature"], train_year)

    idxn = D.FULL_INDEX.normalize()

    def eval_real(label, kind, seed):
        Xn = X.copy()
        temp = sw[site]["airTemperature"].astype(float).copy()
        if kind != "clean":
            rng = np.random.default_rng(seed)
            noise = {c: make_noise(rng, n_test, sig, kind)
                     for c, sig in SIGMA.items()}
            for col in ["airTemperature", "dewTemperature", "windSpeed"]:
                arr = Xn[col].to_numpy().astype(float)
                arr[test_rows] = arr[test_rows] + noise[col]
                Xn[col] = arr
            Xn["windSpeed"] = Xn["windSpeed"].clip(lower=0)
            tarr = temp.to_numpy(copy=True)
            tarr[test_rows] = tarr[test_rows] + noise["airTemperature"]
            temp = pd.Series(tarr, index=D.FULL_INDEX)
            if kind == "iid":       # the paper's protocol: independent column
                arr = Xn["temp_dailymean"].to_numpy().astype(float)
                arr[test_rows] = arr[test_rows] + noise["temp_dailymean"]
                Xn["temp_dailymean"] = arr
            else:                   # AR(1): recompute from noisy temperature
                dm = temp.groupby(idxn).transform("mean")
                Xn["temp_dailymean"] = dm.values
        preds = {"Naive": naive}
        for name, mdl in tab.items():
            preds[name] = np.clip(mdl.predict(Xn[test_is]), 0, None)
        preds["LSTM"] = predict_lstm(lstm, load_mean, s, temp, train_year)
        out = []
        for name in M.MODEL_NAMES:
            p = preds[name]
            rmse = float(np.sqrt(np.mean((p[obs_mask] - actual[obs_mask]) ** 2)))
            r = R.simulate_year_ext(actual, p, test_idx, bat, prices, rate)
            cap = (nb - r["total"]) / max_save if max_save > 1e-6 else np.nan
            out.append(dict(building=bid, realization=label, kind=kind,
                            model=name, RMSE=rmse, capture=cap,
                            save_dollar=nb - r["total"]))
        return out

    rows = eval_real("clean", "clean", 0)
    for k in range(N_REAL):
        rows += eval_real(f"iid{k+1}", "iid", 101 + k)
        rows += eval_real(f"ar1_{k+1}", "ar1", 201 + k)
    return rows


def main():
    subset = pd.read_csv(os.path.join(D.RES, "wnoise_subset.csv"))["building_id"]
    meta = pd.read_csv(os.path.join(D.RES, "sample_buildings.csv")).set_index(
        "building_id")
    tasks = [(b, meta.loc[b, "site_id"]) for b in subset]
    print(f"subset buildings={len(tasks)}  realizations=1+{N_REAL}+{N_REAL}",
          flush=True)
    t0 = time.perf_counter()
    results = Parallel(n_jobs=3, verbose=5)(
        delayed(one_building)(b, s) for b, s in tasks)
    print(f"done in {(time.perf_counter()-t0)/60:.1f} min", flush=True)
    df = pd.DataFrame([r for rr in results for r in rr])
    df.to_csv(os.path.join(OUT, "wnoise_multi_metrics.csv"), index=False)

    summ_rows = []
    for real in df["realization"].unique():
        g = df[df.realization == real]
        agree, n, rhos = 0, 0, []
        rmse_by_model = g.groupby("model")["RMSE"].mean()
        for b in g["building"].unique():
            gb = g[g.building == b].set_index("model").reindex(M.MODEL_NAMES)
            if gb["capture"].isna().any() or gb["capture"].std() < 1e-9:
                continue
            n += 1
            agree += int(gb["RMSE"].idxmin() == gb["capture"].idxmax())
            rhos.append(spearmanr(-gb["RMSE"].values,
                                  gb["capture"].values).correlation)
        summ_rows.append(dict(realization=real,
                              kind=g["kind"].iloc[0], n=n,
                              agreement_pct=100 * agree / n,
                              mean_spearman=float(np.mean(rhos)),
                              mean_RMSE_all=float(g["RMSE"].mean())))
    summ = pd.DataFrame(summ_rows)
    summ.to_csv(os.path.join(OUT, "wnoise_multi_summary.csv"), index=False)
    print(summ.round(3).to_string(index=False))


if __name__ == "__main__":
    main()
