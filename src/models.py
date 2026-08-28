"""Day-ahead forecasting model zoo with a unified interface.

run_all_models() returns a tidy forecast table for the test year with one column
per model plus 'actual' and 'observed'. Every model uses only day-ahead-available
information (see dataio.make_features).
"""
import numpy as np
import pandas as pd
import torch
import torch.nn as nn

from sklearn.linear_model import Ridge
from sklearn.ensemble import RandomForestRegressor, HistGradientBoostingRegressor
from sklearn.neural_network import MLPRegressor
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline

import dataio as D

SEED = 0
MODEL_NAMES = ["Naive", "Ridge", "RF", "HistGBM", "MLP", "LSTM"]


def _tabular_factories():
    return {
        "Ridge": lambda: make_pipeline(StandardScaler(), Ridge(alpha=1.0)),
        "RF": lambda: RandomForestRegressor(
            n_estimators=300, n_jobs=-1, random_state=SEED),
        "HistGBM": lambda: HistGradientBoostingRegressor(
            max_iter=500, learning_rate=0.05, l2_regularization=1.0,
            random_state=SEED),
        "MLP": lambda: make_pipeline(StandardScaler(), MLPRegressor(
            hidden_layer_sizes=(128, 64), alpha=1e-3, max_iter=400,
            early_stopping=True, n_iter_no_change=15, random_state=SEED)),
    }


# ----------------------------- LSTM (seq2seq day-ahead) ----------------------
class DayLSTM(nn.Module):
    def __init__(self, enc_dim=6, hidden=64, dec_dim=32):
        super().__init__()
        self.lstm = nn.LSTM(enc_dim, hidden, batch_first=True)
        self.head = nn.Sequential(
            nn.Linear(hidden + dec_dim, 64), nn.ReLU(), nn.Linear(64, 24))

    def forward(self, enc, dec):
        _, (h, _) = self.lstm(enc)
        return self.head(torch.cat([h[-1], dec], dim=1))


def _day_tensors(load_clean, temp, train_hours):
    idx = D.FULL_INDEX
    load_mean = float(load_clean.values[train_hours].mean()) + 1e-6
    temp_mean = float(temp.values[train_hours].mean())
    temp_std = float(temp.values[train_hours].std() + 1e-6)

    load_n = (load_clean.values / load_mean).astype("float32")
    temp_n = ((temp.values - temp_mean) / temp_std).astype("float32")
    hour = np.asarray(idx.hour); dow = np.asarray(idx.dayofweek)
    ef = np.stack([
        load_n, temp_n,
        np.sin(2 * np.pi * hour / 24), np.cos(2 * np.pi * hour / 24),
        np.sin(2 * np.pi * dow / 7), np.cos(2 * np.pi * dow / 7),
    ], axis=1).astype("float32")

    n_days = len(idx) // 24
    load_d = load_n.reshape(n_days, 24)
    temp_d = temp_n.reshape(n_days, 24)
    dow_d = dow.reshape(n_days, 24)[:, 0]
    wkend_d = (dow_d >= 5).astype("float32")
    year_d = np.asarray(idx.year).reshape(n_days, 24)[:, 0]

    enc, dec, tgt, dy = [], [], [], []
    for d in range(7, n_days):
        s = d * 24
        enc.append(ef[s - 168:s])
        oh = np.zeros(7, "float32"); oh[dow_d[d]] = 1.0
        dec.append(np.concatenate([temp_d[d], oh, [wkend_d[d]]]).astype("float32"))
        tgt.append(load_d[d]); dy.append(year_d[d])
    return (np.asarray(enc), np.asarray(dec), np.asarray(tgt),
            np.asarray(dy), load_mean)


def _run_lstm(load_clean, temp, train_hours, epochs=160, batch=32):
    torch.manual_seed(SEED); np.random.seed(SEED)
    enc, dec, tgt, dy, load_mean = _day_tensors(load_clean, temp, train_hours)
    tr = dy == D.TRAIN_YEAR
    te = dy == D.TEST_YEAR
    Xe, Xd, Yt = (torch.tensor(enc[tr]), torch.tensor(dec[tr]), torch.tensor(tgt[tr]))
    Xe_te, Xd_te = torch.tensor(enc[te]), torch.tensor(dec[te])

    n = len(Xe); k = max(8, int(0.12 * n))
    perm = torch.arange(n)
    tr_i, va_i = perm[: n - k], perm[n - k:]
    model = DayLSTM()
    opt = torch.optim.Adam(model.parameters(), lr=3e-3, weight_decay=1e-5)
    sched = torch.optim.lr_scheduler.ReduceLROnPlateau(opt, factor=0.5, patience=6)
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
            best, best_state, wait = vl, {kk: v.clone() for kk, v in model.state_dict().items()}, 0
        else:
            wait += 1
            if wait >= 20:
                break
    if best_state:
        model.load_state_dict(best_state)
    model.eval()
    with torch.no_grad():
        yhat = model(Xe_te, Xd_te).numpy() * load_mean  # (n_test_days, 24)
    return np.clip(yhat.reshape(-1), 0, None)


# ------------------------------- driver --------------------------------------
def run_all_models(load_clean, temp, feats, obs):
    """Return a forecast DataFrame indexed by the test-year hours."""
    train_is = (D.FULL_INDEX.year == D.TRAIN_YEAR)
    test_is = (D.FULL_INDEX.year == D.TEST_YEAR)
    X = feats[D.FEATURE_COLS]
    y = feats["y"]
    valid = X.notna().all(axis=1).values
    tr = train_is & valid
    te = test_is & valid  # all test rows are valid (lags reach into 2016)

    test_idx = D.FULL_INDEX[test_is]
    out = pd.DataFrame(index=test_idx)
    out["actual"] = y[test_is].values
    out["observed"] = obs.values[test_is]

    # seasonal-naive: same hour previous week
    out["Naive"] = np.clip(X["lag168"][test_is].values, 0, None)

    Xtr, ytr, Xte = X[tr], y[tr], X[te]
    for name, factory in _tabular_factories().items():
        mdl = factory()
        mdl.fit(Xtr, ytr)
        out[name] = np.clip(mdl.predict(Xte), 0, None)

    out["LSTM"] = _run_lstm(load_clean, temp, train_is)
    return out
