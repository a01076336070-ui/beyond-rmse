"""Extended operational layer for the Energy & Buildings major revision.

Adds, on top of operational.py:
  - generic T-hour battery LP (used for 24 h, 48 h and monthly horizons)
  - monthly perfect-foresight oracle (single LP per billing month)
  - 48-h receding-horizon oracle (solve 48 h, apply 24 h)
  - daily LP with a terminal state-of-charge constraint (SoC_24 = SoC_init)
  - simulate_year_ext: closed-loop simulation that additionally tracks battery
    throughput (charged / discharged energy), equivalent full cycles, planned
    simultaneous charge+discharge hours, optional degradation-aware dispatch
    (cost per kWh discharged inside the LP objective), and optional mid-day
    re-optimization (re-solve the remaining 12 h at 12:00 with the realized
    state of charge and running peak).

All variants share the tariffs, battery sizing and application-to-actual-load
logic of operational.py, so results are directly comparable to the paper.
"""
import numpy as np
import pandas as pd
import scipy.sparse as sp
from scipy.optimize import linprog

from operational import TARIFFS, price_series, size_battery, ETA_C, ETA_D


# ---------------- generic T-hour LP ------------------------------------------
def _build_matrices_T(T, eta_c=ETA_C, eta_d=ETA_D, terminal_eq=False):
    """Variables: c[T], d[T], soc[T], e (peak epigraph).  Returns A_eq, A_ub."""
    IC = np.arange(0, T)
    ID = np.arange(T, 2 * T)
    ISOC = np.arange(2 * T, 3 * T)
    IE = 3 * T
    NV = 3 * T + 1

    r, c, v = [], [], []
    for h in range(T):                        # SOC dynamics (equalities)
        r += [h, h]; c += [ISOC[h], IC[h]]; v += [1.0, -eta_c]
        r += [h]; c += [ID[h]]; v += [1.0 / eta_d]
        if h > 0:
            r += [h]; c += [ISOC[h - 1]]; v += [-1.0]
    n_eq = T
    if terminal_eq:                           # soc_{T-1} = soc_init
        r += [T]; c += [ISOC[T - 1]]; v += [1.0]
        n_eq = T + 1
    A_eq = sp.csr_matrix((v, (r, c)), shape=(n_eq, NV))

    r, c, v = [], [], []
    for h in range(T):                        # no-export:  -c + d <= f
        r += [h, h]; c += [IC[h], ID[h]]; v += [-1.0, 1.0]
    for h in range(T):                        # peak:  c - d - e <= P_run - f
        r += [T + h, T + h, T + h]
        c += [IC[h], ID[h], IE]; v += [1.0, -1.0, -1.0]
    A_ub = sp.csr_matrix((v, (r, c)), shape=(2 * T, NV))
    return A_eq, A_ub, (IC, ID, ISOC, IE, NV)


_MAT_CACHE = {}


def _mats(T, terminal_eq=False):
    key = (T, terminal_eq)
    if key not in _MAT_CACHE:
        _MAT_CACHE[key] = _build_matrices_T(T, terminal_eq=terminal_eq)
    return _MAT_CACHE[key]


def solve_horizon(f, price, p_run, soc_init, bat, lam, terminal_eq=False,
                  deg_cost=0.0):
    """Solve the battery LP over an arbitrary horizon of T = len(f) hours.

    min  sum_h price_h (c_h - d_h) + deg_cost * sum_h d_h + lam * e
    s.t. SoC dynamics from soc_init; no export; net load <= max(P_run, e).

    Returns (c_plan, d_plan, e, n_simultaneous_hours).
    """
    T = len(f)
    A_eq, A_ub, (IC, ID, ISOC, IE, NV) = _mats(T, terminal_eq)
    cobj = np.zeros(NV)
    cobj[IC] = price
    cobj[ID] = -price + deg_cost
    cobj[IE] = lam
    b_eq = np.zeros(A_eq.shape[0]); b_eq[0] = soc_init
    if terminal_eq:
        b_eq[-1] = soc_init
    b_ub = np.concatenate([f, p_run - f])
    bounds = ([(0, bat["pmax"])] * T + [(0, bat["pmax"])] * T +
              [(bat["socmin"], bat["socmax"])] * T + [(0, None)])
    res = linprog(cobj, A_ub=A_ub, b_ub=b_ub, A_eq=A_eq, b_eq=b_eq,
                  bounds=bounds, method="highs")
    if not res.success:
        return np.zeros(T), np.zeros(T), 0.0, 0
    cpl, dpl = res.x[IC], res.x[ID]
    simult = int(np.sum((cpl > 1e-6) & (dpl > 1e-6)))
    return cpl, dpl, float(res.x[IE]), simult


def _apply_actual_tracked(actual, c_plan, d_plan, soc_init, bat):
    """Same physical-limit application as operational._apply_actual, but also
    returns the realized charged / discharged energy (summed c and d, not the
    net difference, so simultaneous charge+discharge hours are not netted)."""
    soc = soc_init
    T = len(actual)
    net = np.empty(T)
    ec, ed = ETA_C, ETA_D
    charged = discharged = 0.0
    for h in range(T):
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
        charged += c; discharged += d
    return net, soc, charged, discharged


def simulate_year_ext(actual, forecast, index, bat, prices, demand_rate,
                      terminal_eq=False, deg_cost=0.0, midday_reopt=False):
    """Closed-loop day-ahead simulation with throughput tracking.

    terminal_eq  : add SoC_24 = SoC_init to each daily LP
    deg_cost     : $/kWh discharged, added to the LP objective (degradation-
                   aware dispatch); ex-post accounting is done by the caller
    midday_reopt : re-solve the remaining 12 h at 12:00 with the realized SoC
                   and running peak (intra-day re-optimization variant)
    """
    n_days = len(index) // 24
    soc = bat["soc_init"]
    net_all = np.empty(n_days * 24)
    months = np.asarray(index.month)
    cur_month, p_run = months[0], 0.0
    charged = discharged = 0.0
    simult_hours = 0
    for d in range(n_days):
        sl = slice(d * 24, d * 24 + 24)
        if months[d * 24] != cur_month:
            cur_month, p_run = months[d * 24], 0.0
        f = forecast[sl]; pr = prices[sl]; act = actual[sl]
        c_plan, d_plan, _, sim = solve_horizon(
            f, pr, p_run, soc, bat, demand_rate,
            terminal_eq=terminal_eq, deg_cost=deg_cost)
        simult_hours += sim
        if not midday_reopt:
            net, soc, ch, dis = _apply_actual_tracked(act, c_plan, d_plan, soc, bat)
            net_all[sl] = net
        else:
            # morning: apply plan hours 0-11
            net_am, soc_mid, ch_a, dis_a = _apply_actual_tracked(
                act[:12], c_plan[:12], d_plan[:12], soc, bat)
            p_mid = max(p_run, float(net_am.max()))
            # noon: re-solve hours 12-23 with realized SoC / running peak
            c2, d2, _, sim2 = solve_horizon(
                f[12:], pr[12:], p_mid, soc_mid, bat, demand_rate,
                terminal_eq=False, deg_cost=deg_cost)
            simult_hours += sim2
            net_pm, soc, ch_b, dis_b = _apply_actual_tracked(
                act[12:], c2, d2, soc_mid, bat)
            net_all[sl] = np.concatenate([net_am, net_pm])
            ch, dis = ch_a + ch_b, dis_a + dis_b
        charged += ch; discharged += dis
        p_run = max(p_run, float(net_all[sl].max()))
    energy_cost = float(np.sum(prices * net_all))
    dfm = pd.DataFrame({"net": net_all, "m": months})
    demand_cost = float(demand_rate * dfm.groupby("m")["net"].max().sum())
    return dict(energy_cost=energy_cost, demand_cost=demand_cost,
                total=energy_cost + demand_cost, net=net_all,
                charged=charged, discharged=discharged,
                eq_cycles=discharged / bat["ecap"],
                simult_hours=simult_hours)


def oracle_monthly(actual, index, bat, prices, demand_rate, terminal_eq=False):
    """Perfect-foresight oracle optimized jointly over each full billing month
    (single LP per month; SoC chained across month boundaries)."""
    months = np.asarray(index.month)
    soc = bat["soc_init"]
    net_all = np.empty(len(actual))
    charged = discharged = 0.0
    for m in np.unique(months):
        mask = months == m
        f = actual[mask]; pr = prices[mask]
        c_plan, d_plan, _, _ = solve_horizon(
            f, pr, 0.0, soc, bat, demand_rate, terminal_eq=terminal_eq)
        # perfect foresight: plan is feasible on the actual load by construction,
        # but apply anyway for exact comparability
        net, soc, ch, dis = _apply_actual_tracked(f, c_plan, d_plan, soc, bat)
        net_all[mask] = net
        charged += ch; discharged += dis
    energy_cost = float(np.sum(prices * net_all))
    dfm = pd.DataFrame({"net": net_all, "m": months})
    demand_cost = float(demand_rate * dfm.groupby("m")["net"].max().sum())
    return dict(energy_cost=energy_cost, demand_cost=demand_cost,
                total=energy_cost + demand_cost,
                charged=charged, discharged=discharged,
                eq_cycles=discharged / bat["ecap"])


def oracle_48h(actual, index, bat, prices, demand_rate):
    """Receding-horizon perfect-foresight oracle with a 48-h lookahead:
    each day solve 48 h ahead, apply the first 24 h."""
    n_days = len(index) // 24
    months = np.asarray(index.month)
    soc = bat["soc_init"]
    net_all = np.empty(n_days * 24)
    cur_month, p_run = months[0], 0.0
    for d in range(n_days):
        sl = slice(d * 24, d * 24 + 24)
        if months[d * 24] != cur_month:
            cur_month, p_run = months[d * 24], 0.0
        end = min((d + 2) * 24, n_days * 24)
        f = actual[d * 24:end]; pr = prices[d * 24:end]
        c_plan, d_plan, _, _ = solve_horizon(f, pr, p_run, soc, bat, demand_rate)
        net, soc, _, _ = _apply_actual_tracked(
            actual[sl], c_plan[:24], d_plan[:24], soc, bat)
        net_all[sl] = net
        p_run = max(p_run, float(net.max()))
    energy_cost = float(np.sum(prices * net_all))
    dfm = pd.DataFrame({"net": net_all, "m": months})
    demand_cost = float(demand_rate * dfm.groupby("m")["net"].max().sum())
    return dict(energy_cost=energy_cost, demand_cost=demand_cost,
                total=energy_cost + demand_cost)


def bill_static(load, prices, months, rate):
    e = float(np.sum(prices * load))
    dfm = pd.DataFrame({"net": load, "m": months})
    return e + float(rate * dfm.groupby("m")["net"].max().sum())
