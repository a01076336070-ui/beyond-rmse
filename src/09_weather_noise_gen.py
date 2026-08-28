"""Weather-forecast-noise robustness: regenerate day-ahead forecasts when the
TEST-year (2017) weather is corrupted by realistic day-ahead forecast error,
while training (2016) still sees true weather. This mimics operating with an
imperfect weather forecast. Subset of buildings (for tractability).

Output: data/processed/forecasts_wnoise/<building>.pkl ; results/wnoise_subset.csv
"""
import os
import numpy as np
import pandas as pd

import dataio as D
import models as M

OUT = os.path.join(D.PROC, "forecasts_wnoise")
os.makedirs(OUT, exist_ok=True)
N_SUB = 60
# realistic day-ahead forecast error std per weather variable
NOISE = {"airTemperature": 2.0, "dewTemperature": 2.0, "windSpeed": 1.0,
         "temp_dailymean": 1.5}
rng = np.random.default_rng(42)


def stratified_subset(sample, n):
    picks = []
    counts = sample["primaryspaceusage"].value_counts()
    for use, cnt in counts.items():
        k = max(1, round(n * cnt / len(sample)))
        ids = sample[sample["primaryspaceusage"] == use]["building_id"].values
        picks.extend(rng.choice(ids, size=min(k, len(ids)), replace=False).tolist())
    return picks[:n]


def main():
    sample = pd.read_csv(os.path.join(D.RES, "sample_buildings.csv"))
    meta = sample.set_index("building_id")
    load_mat = pd.read_pickle(os.path.join(D.PROC, "sample_load.pkl"))
    wx = D.load_weather(); sw = D.build_site_weather(wx)

    bids = stratified_subset(sample, N_SUB)
    pd.DataFrame({"building_id": bids}).to_csv(
        os.path.join(D.RES, "wnoise_subset.csv"), index=False)
    test_rows = np.asarray(D.FULL_INDEX.year == D.TEST_YEAR)
    n_test = int(test_rows.sum())
    print(f"generating noisy-weather forecasts for {len(bids)} buildings", flush=True)

    for i, bid in enumerate(bids, 1):
        dest = os.path.join(OUT, f"{bid}.pkl")
        if os.path.exists(dest):
            print(f"[{i}/{len(bids)}] {bid} (skip)", flush=True); continue
        try:
            site = meta.loc[bid, "site_id"]
            s, obs = D.clean_load_series(load_mat[bid])
            feats = D.make_features(s, sw[site])
            # corrupt 2017 weather features only (training year stays clean)
            nf = feats.copy()
            for col, sig in NOISE.items():
                if col in nf.columns:
                    arr = nf[col].to_numpy().astype(float)
                    arr[test_rows] = arr[test_rows] + rng.normal(0, sig, n_test)
                    nf[col] = arr
            nf["windSpeed"] = nf["windSpeed"].clip(lower=0)
            # noisy temperature series for the LSTM
            tarr = sw[site]["airTemperature"].to_numpy().astype(float).copy()
            tarr[test_rows] = tarr[test_rows] + rng.normal(0, NOISE["airTemperature"], n_test)
            ntemp = pd.Series(tarr, index=D.FULL_INDEX)
            fc = M.run_all_models(s, ntemp, nf, obs)
            fc.to_pickle(dest)
            print(f"[{i}/{len(bids)}] {bid}", flush=True)
        except Exception as ex:
            print(f"[{i}/{len(bids)}] {bid} FAILED: {type(ex).__name__}: {ex}", flush=True)
    print("DONE", flush=True)


if __name__ == "__main__":
    main()
