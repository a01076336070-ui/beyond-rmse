"""Operational-value layer: translate each forecast into operating decisions and
realized economics, plus peak-oriented operational metrics.

Two families of operational value:
  (A) Peak metrics  : forecast-vs-actual peak timing / magnitude / coincident
                      error and morning ramp (cooling) onset error.
  (B) Battery value : a forecast-driven, closed-loop day-ahead MPC dispatches a
                      behind-the-meter battery for TOU energy arbitrage + monthly
                      demand-charge peak shaving. The schedule is computed on the
                      FORECAST and applied to the ACTUAL load, so forecast quality
                      maps directly to the realized electricity bill.

References for comparison per building: no-battery bill, and an oracle (perfect-
forecast) bill that bounds achievable savings. Capture rate =
(bill_nobatt - bill_model) / (bill_nobatt - bill_oracle).
"""
import numpy as np
import pandas as pd
import scipy.sparse as sp
from scipy.optimize import linprog

H = 24
NV = 3 * H + 1            # c[24], d[24], soc[24], e
IC = np.arange(0, 24)
ID = np.arange(24, 48)
ISOC = np.arange(48, 72)
IE = 72

ETA_C = ETA_D = float(np.sqrt(0.90))   # 90% round-trip


# --------------------------------- tariffs -----------------------------------
def _tou_price_row(on=0.26, mid=0.16, off=0.09):
    p = np.full(24, off)
    for h in range(24):
        if 16 <= h <= 20:
            p[h] = on
        elif (7 <= h <= 15) or (21 <= h <= 22):
            p[h] = mid
    return p


TARIFFS = {
    # primary: commercial TOU energy + monthly demand charge
    "TOU_DC": dict(weekday=_tou_price_row(), weekend=np.full(24, 0.09), demand=18.0),
    # flat energy + demand charge
    "FLAT_DC": dict(weekday=np.full(24, 0.14), weekend=np.full(24, 0.14), demand=18.0),
    # TOU energy, no demand charge
    "TOU_ONLY": dict(weekday=_tou_price_row(), weekend=np.full(24, 0.09), demand=0.0),
    # high demand-charge / low energy (demand-dominated)
    "DC_HEAVY": dict(weekday=_tou_price_row(0.16, 0.12, 0.08),
                     weekend=np.full(24, 0.08), demand=30.0),
}


def price_series(index, tariff):
    t = TARIFFS[tariff]
    wd = np.asarray(index.dayofweek) < 5
    hours = np.asarray(index.hour)
    out = np.where(wd, t["weekday"][hours], t["weekend"][hours])
    return out.astype(float)


# ------------------------------ battery sizing -------------------------------
def size_battery(peak_kw, power_frac=0.25, hours=2.0):
    pmax = power_frac * peak_kw
    ecap = hours * pmax
    return dict(pmax=pmax, ecap=ecap, socmin=0.10 * ecap, socmax=ecap,
               soc_init=0.5 * ecap)


# --------------------------- LP structure (constant) -------------------------
def _build_matrices(eta_c=ETA_C, eta_d=ETA_D):
    r, c, v = [], [], []
    for h in range(24):                       # SOC dynamics (equalities)
        r += [h, h]; c += [ISOC[h], IC[h]]; v += [1.0, -eta_c]
        r += [h]; c += [ID[h]]; v += [1.0 / eta_d]
        if h > 0:
            r += [h]; c += [ISOC[h - 1]]; v += [-1.0]
    A_eq = sp.csr_matrix((v, (r, c)), shape=(24, NV))

    r, c, v = [], [], []
    for h in range(24):                       # no-export:  -c + d <= f
        r += [h, h]; c += [IC[h], ID[h]]; v += [-1.0, 1.0]
    for h in range(24):                       # peak:  c - d - e <= P_run - f
        r += [24 + h, 24 + h, 24 + h]
        c += [IC[h], ID[h], IE]; v += [1.0, -1.0, -1.0]
    A_ub = sp.csr_matrix((v, (r, c)), shape=(48, NV))
    return A_eq, A_ub


_A_EQ, _A_UB = _build_matrices()


def _solve_day(f, price, p_run, soc_init, bat):
    cobj = np.zeros(NV)
    cobj[IC] = price
    cobj[ID] = -price
    cobj[IE] = bat["lam"]
    b_eq = np.zeros(24); b_eq[0] = soc_init
    b_ub = np.concatenate([f, p_run - f])
    bounds = ([(0, bat["pmax"])] * 24 + [(0, bat["pmax"])] * 24 +
              [(bat["socmin"], bat["socmax"])] * 24 + [(0, None)])
    res = linprog(cobj, A_ub=_A_UB, b_ub=b_ub, A_eq=_A_EQ, b_eq=b_eq,
                  bounds=bounds, method="highs")
    if not res.success:
        return np.zeros(24), np.zeros(24)
    return res.x[IC], res.x[ID]


def _apply_actual(actual, c_plan, d_plan, soc_init, bat):
    """Apply the forecast-derived plan to the actual load with physical limits
    (no grid export, SOC bounds). Returns realized net load and ending SOC."""
    soc = soc_init
    net = np.empty(24)
    ec, ed = ETA_C, ETA_D
    for h in range(24):
        c = max(min(c_plan[h], bat["pmax"]), 0.0)
        d = max(min(d_plan[h], bat["pmax"]), 0.0)
        d = min(d, actual[h] + c)                       # no export
        soc_next = soc + ec * c - d / ed
        if soc_next > bat["socmax"]:                    # cannot overcharge
            c = max(c - (soc_next - bat["socmax"]) / ec, 0.0)
            soc_next = soc + ec * c - d / ed
        if soc_next < bat["socmin"]:                    # cannot over-discharge
            d = max(d - (bat["socmin"] - soc_next) * ed, 0.0)
            soc_next = soc + ec * c - d / ed
        soc = min(max(soc_next, bat["socmin"]), bat["socmax"])
        net[h] = actual[h] + c - d
    return net, soc


def simulate_year(actual, forecast, index, bat, prices, demand_rate):
    """Closed-loop day-ahead simulation over the test year.
    actual, forecast, prices : length-8760 arrays aligned to `index` (hourly).
    Returns dict with energy_cost, demand_cost, total, and the realized net load.
    """
    bat = dict(bat, lam=demand_rate)
    n_days = len(index) // 24
    soc = bat["soc_init"]
    net_all = np.empty(n_days * 24)
    months = np.asarray(index.month)
    cur_month, p_run = months[0], 0.0
    for d in range(n_days):
        sl = slice(d * 24, d * 24 + 24)
        if months[d * 24] != cur_month:
            cur_month, p_run = months[d * 24], 0.0
        c_plan, d_plan = _solve_day(forecast[sl], prices[sl], p_run, soc, bat)
        net, soc = _apply_actual(actual[sl], c_plan, d_plan, soc, bat)
        net_all[sl] = net
        p_run = max(p_run, float(net.max()))
    energy_cost = float(np.sum(prices * net_all))
    dfm = pd.DataFrame({"net": net_all, "m": months})
    demand_cost = float(demand_rate * dfm.groupby("m")["net"].max().sum())
    return dict(energy_cost=energy_cost, demand_cost=demand_cost,
                total=energy_cost + demand_cost, net=net_all)


# ------------------------------- peak metrics --------------------------------
def _ramp_onset(daymat, lo=4, hi=14):
    """First hour in [lo,hi] crossing 50% of the day's range; NaN if none."""
    out = np.full(daymat.shape[0], np.nan)
    dmin = daymat.min(1); dmax = daymat.max(1)
    thr = dmin + 0.5 * (dmax - dmin)
    for i in range(daymat.shape[0]):
        if dmax[i] - dmin[i] < 1e-9:
            continue
        for h in range(lo, hi + 1):
            if daymat[i, h] >= thr[i]:
                out[i] = h
                break
    return out


def peak_metrics(actual, pred, months):
    n_days = len(actual) // 24
    A = actual[: n_days * 24].reshape(n_days, 24)
    P = pred[: n_days * 24].reshape(n_days, 24)
    mean_a = float(np.mean(actual))
    apk = float(np.max(actual)) if np.max(actual) > 0 else 1.0   # annual peak: stable scale

    # daily peak-hour timing error (hours)
    timing = np.abs(A.argmax(1) - P.argmax(1))

    # daily peak magnitude error / bias, normalized by the annual peak (% of peak)
    amax, pmax = A.max(1), P.max(1)
    good = amax > 0.2 * np.median(amax)
    peak_mag_nmae = float(np.mean(np.abs(pmax - amax)[good]) / apk * 100)
    peak_bias = float(np.mean((pmax - amax)[good]) / apk * 100)   # <0 => under-forecasts peaks

    # monthly peak error (directly demand-charge relevant), normalized by annual peak
    dfm = pd.DataFrame({"a": actual, "p": pred, "m": months})
    mp = dfm.groupby("m").agg(am=("a", "max"), pm=("p", "max"))
    monthly_peak_nmae = float(np.mean(np.abs(mp["pm"] - mp["am"])) / apk * 100)

    # error during top-5% (demand-charge-coincident) hours, normalized by mean
    thr = np.quantile(actual, 0.95)
    m = actual >= thr
    coinc_cvrmse = (float(np.sqrt(np.mean((pred[m] - actual[m]) ** 2)) / mean_a * 100)
                    if mean_a > 0 else np.nan)

    # morning ramp (cooling) onset timing error (hours)
    ao, po = _ramp_onset(A), _ramp_onset(P)
    ok = ~np.isnan(ao) & ~np.isnan(po)
    onset_mae = float(np.mean(np.abs(ao[ok] - po[ok]))) if ok.any() else np.nan

    return dict(peak_time_mae=float(np.mean(timing)),
                peak_mag_nmae=peak_mag_nmae,
                peak_bias=peak_bias,
                monthly_peak_nmae=monthly_peak_nmae,
                peak_coincident_cvrmse=coinc_cvrmse,
                ramp_onset_mae=onset_mae)
