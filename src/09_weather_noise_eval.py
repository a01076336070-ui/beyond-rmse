"""Evaluate the weather-noise robustness: does the accuracy-vs-value gap persist
when forecasts are made with an imperfect (noisy) weather forecast?

Compares, on the subset, the perfect-weather case (from the existing full-run
results) against the noisy-weather case (forecasts_wnoise). Reuses the already
computed clean capture and the no-battery/oracle references.

Output: results/weather_noise_comparison.csv
"""
import os
import numpy as np
import pandas as pd
from scipy.stats import spearmanr

import dataio as D
import operational as OP
import models as M

CLEAN = os.path.join(D.PROC, "forecasts")
NOISY = os.path.join(D.PROC, "forecasts_wnoise")
TARIFF = "TOU_DC"


def rmse(a, p):
    return float(np.sqrt(np.mean((np.asarray(a) - np.asarray(p)) ** 2)))


def gap_stats(rmse_tab, cap_tab):
    """rmse_tab, cap_tab: building -> {model: value}. Returns agreement%, mean rho."""
    rhos, agree, n = [], 0, 0
    for b in rmse_tab:
        if b not in cap_tab:
            continue
        rm = np.array([rmse_tab[b][m] for m in M.MODEL_NAMES])
        cp = np.array([cap_tab[b][m] for m in M.MODEL_NAMES])
        if np.isnan(cp).any() or np.nanstd(cp) < 1e-9:
            continue
        n += 1
        rhos.append(spearmanr(-rm, cp).correlation)
        agree += int(M.MODEL_NAMES[int(np.argmin(rm))] == M.MODEL_NAMES[int(np.argmax(cp))])
    return 100 * agree / max(n, 1), float(np.nanmean(rhos)), n


def main():
    sub = pd.read_csv(os.path.join(D.RES, "wnoise_subset.csv"))["building_id"].tolist()
    sub = [b for b in sub if os.path.exists(os.path.join(NOISY, f"{b}.pkl"))]
    refs = pd.read_csv(os.path.join(D.RES, f"operational_refs_{TARIFF}.csv")).set_index("building")
    op = pd.read_csv(os.path.join(D.RES, f"operational_metrics_{TARIFF}.csv"))
    acc = pd.read_csv(os.path.join(D.RES, "accuracy_metrics.csv"))
    cap_clean_tab = {b: {} for b in sub}
    rmse_clean_tab = {b: {} for b in sub}
    for _, r in op[op["building"].isin(sub)].iterrows():
        cap_clean_tab[r["building"]][r["model"]] = r["capture"]
    for _, r in acc[acc["building"].isin(sub)].iterrows():
        rmse_clean_tab[r["building"]][r["model"]] = r["RMSE"]

    test_idx = D.FULL_INDEX[D.FULL_INDEX.year == D.TEST_YEAR]
    prices = OP.price_series(test_idx, TARIFF)
    months = np.asarray(test_idx.month)
    rate = OP.TARIFFS[TARIFF]["demand"]

    cap_noisy_tab, rmse_noisy_tab = {}, {}
    rmse_by_model = {m: {"clean": [], "noisy": []} for m in M.MODEL_NAMES}

    for i, bid in enumerate(sub, 1):
        cfc = pd.read_pickle(os.path.join(CLEAN, f"{bid}.pkl"))
        nfc = pd.read_pickle(os.path.join(NOISY, f"{bid}.pkl"))
        obs = cfc["observed"].values.astype(bool)
        actual = cfc["actual"].values.astype(float)
        nb = float(refs.loc[bid, "nobatt_bill"]); orc = float(refs.loc[bid, "oracle_bill"])
        max_save = nb - orc
        bat = OP.size_battery(float(refs.loc[bid, "peak16"]))
        cap_noisy_tab[bid], rmse_noisy_tab[bid] = {}, {}
        for m in M.MODEL_NAMES:
            rn = rmse(actual[obs], nfc[m].values[obs])
            rmse_noisy_tab[bid][m] = rn
            rmse_by_model[m]["noisy"].append(rn)
            rmse_by_model[m]["clean"].append(rmse_clean_tab[bid][m])
            bill = OP.simulate_year(actual, nfc[m].values.astype(float),
                                    test_idx, bat, prices, rate)["total"]
            cap_noisy_tab[bid][m] = (nb - bill) / max_save if max_save > 1e-6 else np.nan
        if i % 10 == 0 or i == len(sub):
            print(f"[{i}/{len(sub)}]", flush=True)

    ag_c, rho_c, n_c = gap_stats(rmse_clean_tab, cap_clean_tab)
    ag_n, rho_n, n_n = gap_stats(rmse_noisy_tab, cap_noisy_tab)

    out = pd.DataFrame([
        dict(condition="perfect weather", n=n_c, agreement_pct=ag_c,
             mean_spearman_rmse_value=rho_c,
             mean_RMSE=np.mean([np.mean(rmse_by_model[m]["clean"]) for m in M.MODEL_NAMES])),
        dict(condition="noisy weather (sigT=2C)", n=n_n, agreement_pct=ag_n,
             mean_spearman_rmse_value=rho_n,
             mean_RMSE=np.mean([np.mean(rmse_by_model[m]["noisy"]) for m in M.MODEL_NAMES])),
    ])
    out.to_csv(os.path.join(D.RES, "weather_noise_comparison.csv"), index=False)
    print("\n=== Weather-noise robustness (subset n={}) ===".format(len(sub)))
    print(out.round(3).to_string(index=False))
    print("\nmean RMSE by model (clean -> noisy):")
    for m in M.MODEL_NAMES:
        print(f"  {m:8s}: {np.mean(rmse_by_model[m]['clean']):6.2f} -> "
              f"{np.mean(rmse_by_model[m]['noisy']):6.2f}")


if __name__ == "__main__":
    main()
