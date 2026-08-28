"""Precompute the compact data that Figures 1 and 2 need (these are the only
figures that depend on the 102 MB of per-building forecasts). Everything else is
already in the small metric CSVs. Writes tiny figdata_*.csv into results/ so the
package can regenerate/restyle all figures WITHOUT the forecast pickles.
"""
import os
import glob
import numpy as np
import pandas as pd
from scipy.stats import rankdata

import dataio as D
import operational as OP
import models as M

FC = os.path.join(D.PROC, "forecasts")
TARIFF = "TOU_DC"
MODELS = M.MODEL_NAMES

merged = pd.read_csv(os.path.join(D.RES, f"merged_metrics_{TARIFF}.csv"))
refs = pd.read_csv(os.path.join(D.RES, f"operational_refs_{TARIFF}.csv")).set_index("building")

# ----- Figure 1 (mechanism) : replicate the deterministic building choice -----
rows = []
for b, g in merged.groupby("building"):
    gg = g.set_index("model").reindex(MODELS)
    if gg["capture"].isna().any():
        continue
    rb = gg["RMSE"].idxmin(); cb = gg["capture"].idxmax()
    if rb == cb:
        continue
    rows.append(dict(building=b, rmse_best=rb, cap_best=cb,
                     gap=gg.loc[cb, "capture"] - gg.loc[rb, "capture"],
                     cap_cb=gg.loc[cb, "capture"], cap_rb=gg.loc[rb, "capture"],
                     peak16=refs.loc[b, "peak16"], use=g["use"].iloc[0]))
cand = pd.DataFrame(rows)
cand = cand[(cand.cap_cb >= 0.30) & (cand.gap >= 0.12) & (cand.cap_rb >= 0.0)
            & (cand.peak16 > 80) & (cand.peak16 < 1500)
            & cand.use.isin(["Office", "Education", "Public services",
                             "Entertainment/public assembly"])]
cand = cand.sort_values("gap", ascending=False).head(20)
spike, pmon = {}, {}
for b in cand.building:
    a = pd.read_pickle(os.path.join(FC, f"{b}.pkl"))
    av = a["actual"].values.astype(float)
    spike[b] = av.max() / (np.percentile(av, 99) + 1e-9)
    pmon[b] = a.index[int(np.argmax(av))].month
cand["spike"] = cand.building.map(spike); cand["pmonth"] = cand.building.map(pmon)
c2 = cand[cand.spike < 1.8]
if len(c2) == 0:
    c2 = cand
summer = c2[c2.pmonth.isin([6, 7, 8, 9])]
row = summer.iloc[0] if len(summer) else c2.iloc[0]
bid, rb, cb = row.building, row.rmse_best, row.cap_best

fc = pd.read_pickle(os.path.join(FC, f"{bid}.pkl"))
test_idx = fc.index
actual = fc["actual"].values.astype(float)
prices = OP.price_series(test_idx, TARIFF); months = np.asarray(test_idx.month)
rate = OP.TARIFFS[TARIFF]["demand"]; bat = OP.size_battery(float(refs.loc[bid, "peak16"]))
net_rb = OP.simulate_year(actual, fc[rb].values.astype(float), test_idx, bat, prices, rate)["net"]
net_cb = OP.simulate_year(actual, fc[cb].values.astype(float), test_idx, bat, prices, rate)["net"]
net_or = OP.simulate_year(actual, actual, test_idx, bat, prices, rate)["net"]

roll = pd.Series(actual).rolling(168).mean()
end = int(np.nanargmax(roll.values)); wstart = max(0, end - 168)
pk_in = wstart + int(np.argmax(actual[wstart:wstart + 168])); start = max(0, pk_in - 36)
sl = slice(start, start + 72)
hpk = start + int(np.argmax(actual[start:start + 72]))

pd.DataFrame({"ts": test_idx[sl].astype(str), "actual": actual[sl],
              "rmse_best": fc[rb].values[sl], "value_best": fc[cb].values[sl]}
             ).to_csv(os.path.join(D.RES, "figdata_figR1_panelA.csv"), index=False)

def mp(net):
    return [float(np.max(net[months == m])) for m in range(1, 13)]
pd.DataFrame({"month": list(range(1, 13)), "nobatt": mp(actual), "rmse_best": mp(net_rb),
              "value_best": mp(net_cb), "oracle": mp(net_or)}
             ).to_csv(os.path.join(D.RES, "figdata_figR1_panelB.csv"), index=False)

rmse_rb = float(merged[(merged.building == bid) & (merged.model == rb)]["RMSE"].iloc[0])
rmse_cb = float(merged[(merged.building == bid) & (merged.model == cb)]["RMSE"].iloc[0])
pd.DataFrame([dict(building=bid, rmse_best=rb, value_best=cb, rmse_rb=rmse_rb,
                   rmse_cb=rmse_cb, cap_rb=float(row.cap_rb), cap_cb=float(row.cap_cb),
                   hpk_ts=str(test_idx[hpk]), hpk_val=float(actual[hpk]),
                   peak_month=int(row.pmonth))]
             ).to_csv(os.path.join(D.RES, "figdata_figR1_meta.csv"), index=False)

# ----- Figure 2 (conditional peak bias) : binned curve (20 bins) -----
acc = {m: {"pct": [], "dpe": []} for m in MODELS}
for f in sorted(glob.glob(os.path.join(FC, "*.pkl"))):
    fcc = pd.read_pickle(f)
    a = fcc["actual"].values.astype(float); nd = len(a) // 24
    A = a[:nd * 24].reshape(nd, 24); amax = A.max(1); apk = a.max() if a.max() > 0 else 1.0
    pct = rankdata(amax) / nd * 100
    for m in MODELS:
        P = fcc[m].values[:nd * 24].reshape(nd, 24)
        acc[m]["pct"].append(pct); acc[m]["dpe"].append((P.max(1) - amax) / apk * 100)
bins = np.arange(0, 101, 5); centers = (bins[:-1] + bins[1:]) / 2
curve = {"pct_center": centers}
for m in MODELS:
    pct = np.concatenate(acc[m]["pct"]); dpe = np.concatenate(acc[m]["dpe"])
    idx = np.clip(np.digitize(pct, bins) - 1, 0, len(centers) - 1)
    curve[m] = [float(np.nanmean(dpe[idx == k])) for k in range(len(centers))]
pd.DataFrame(curve).to_csv(os.path.join(D.RES, "figdata_figR2_curve.csv"), index=False)

print("precompute_figdata done. hero building:", bid, "| rmse-best", rb, "| value-best", cb)
