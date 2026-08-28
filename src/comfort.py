"""Secondary case study: thermal comfort under forecast-driven HVAC pre-cooling.

Scenario: a representative conditioned zone (RC thermal model, driven by each
building's REAL site weather) participates in a daily on-peak demand-response
event (HVAC curtailed 16:00-21:00 to shave the electrical peak). To ride through
the curtailment the controller pre-cools beforehand; how DEEPLY it pre-cools is
sized from the day-ahead LOAD forecast of on-peak severity. A model that
under-forecasts the peak pre-cools too little, so on genuinely hot afternoons the
zone overheats -> comfort violations. This ties the SAME peak-under-forecasting
mechanism (that hurts battery savings) to occupant comfort.

Zone parameters are representative (with sensitivity); only weather and the
forecast severity assessment vary across buildings/models.
"""
import numpy as np
import pandas as pd

# representative conditioned zone with thermal mass (illustrative; sensitivity
# analysed in the paper). During the on-peak DR event HVAC is largely curtailed,
# so the zone rides on coolth stored by pre-cooling -> forecast quality bites.
ZONE = dict(
    C=6.0,        # kWh/degC thermal capacitance (mass)
    R=6.0,        # degC/kW thermal resistance to outdoor
    Qmax=12.0,    # kW cooling capacity
    base=24.0,    # normal cooling setpoint (degC)
    precool_max=5.0,   # max pre-cool depth below base (-> 19 degC)
    curtail_frac=0.0,  # HVAC fully shed during the on-peak DR event
    comfort_hi=25.0,   # upper comfort bound (occupied)
)
ONPEAK = list(range(16, 21))      # 16:00-20:59
PRECOOL = list(range(12, 16))     # 12:00-15:59
OCC = list(range(8, 19))          # occupied 08:00-18:59
COOL_MONTHS = {5, 6, 7, 8, 9}     # cooling season


def internal_gain(index):
    h = np.asarray(index.hour); wd = np.asarray(index.dayofweek) < 5
    g = np.where((h >= 8) & (h <= 18) & wd, 1.5, 0.4)   # kW occupied/base
    return g.astype(float)


def solar_gain(weather, index):
    h = np.asarray(index.hour)
    clear = np.clip(np.sin(np.pi * (h - 6) / 12), 0, None)   # daytime bell
    cloud = weather["cloudCoverage"].reindex(index).values if "cloudCoverage" in weather else 0
    cloud = np.nan_to_num(cloud, nan=np.nanmedian(cloud) if np.size(cloud) else 0.0)
    cmax = np.nanmax(cloud) if np.size(cloud) and np.nanmax(cloud) > 0 else 1.0
    return 1.5 * clear * (1 - 0.6 * cloud / cmax)           # kW


def build_setpoints(forecast_load, index, onpeak_lo, onpeak_hi, z=ZONE):
    """Daily setpoint + HVAC-capacity schedule. Pre-cool depth is scaled by the
    forecasted on-peak severity; HVAC is curtailed during the on-peak window."""
    n = len(index)
    sp = np.full(n, z["base"])
    qcap = np.full(n, z["Qmax"])
    h = np.asarray(index.hour)
    days = np.asarray(index.normalize())
    fl = pd.Series(forecast_load, index=index)
    mask_op = np.isin(h, ONPEAK)
    onp = fl[mask_op].groupby(days[mask_op]).mean()
    sev = ((onp - onpeak_lo) / max(onpeak_hi - onpeak_lo, 1e-6)).clip(0, 1)
    sev_map = pd.Series(sev).reindex(pd.Index(days)).values
    pre = np.isin(h, PRECOOL)
    sp = np.where(pre, z["base"] - z["precool_max"] * np.nan_to_num(sev_map), sp)
    qcap = np.where(mask_op, z["curtail_frac"] * z["Qmax"], qcap)
    return sp, qcap


def simulate(T_out, setpoints, qcap, gains, solar, z=ZONE):
    n = len(T_out)
    T = np.empty(n); T[0] = z["base"]
    Q = np.empty(n)
    for t in range(n):
        ingress = (T_out[t] - T[t]) / z["R"] + gains[t] + solar[t]
        T_free = T[t] + ingress / z["C"]        # dt = 1 h, no cooling
        if T_free > setpoints[t]:
            q = min(qcap[t], z["C"] * (T_free - setpoints[t]))
        else:
            q = 0.0
        Q[t] = q
        nxt = T_free - q / z["C"]
        if t + 1 < n:
            T[t + 1] = nxt
    return T, Q


def comfort_metrics(T, Q, index, z=ZONE):
    h = np.asarray(index.hour); mon = np.asarray(index.month)
    wd = np.asarray(index.dayofweek) < 5
    cool = np.isin(mon, list(COOL_MONTHS))
    occ = np.isin(h, OCC) & wd & cool
    pre = np.isin(h, PRECOOL) & wd & cool
    viol = np.clip(T - z["comfort_hi"], 0, None)
    return dict(
        comfort_degh=float(np.sum(viol[occ])),               # degree-hours (occupied)
        viol_hours=int(np.sum(viol[occ] > 0.1)),
        max_temp=float(np.max(T[occ])) if occ.any() else np.nan,
        precool_energy=float(np.sum(Q[pre])),                # kWh pre-cooling
        cooling_energy=float(np.sum(Q[cool])),               # kWh season total
    )


def operational_cost(metrics, energy_price=0.16, discomfort_penalty=3.0):
    """Combined operational cost: pre-cooling energy + discomfort penalty.
    Under-forecasting -> discomfort; over-forecasting -> wasted energy;
    an accurate forecast minimises the sum (oracle-optimal)."""
    return (energy_price * metrics["cooling_energy"]
            + discomfort_penalty * metrics["comfort_degh"])
