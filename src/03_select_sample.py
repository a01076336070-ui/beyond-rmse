"""Select a stratified sample of buildings (by use type, spread across sites)
and cache their load matrix for fast downstream forecasting.

Outputs:
  results/sample_buildings.csv      (sampled building metadata)
  data/processed/sample_load.pkl    (hourly load matrix for the sample)
"""
import os
import numpy as np
import pandas as pd
import dataio as D

N_TARGET = 200
rng = np.random.default_rng(0)

q = D.good_buildings().reset_index(drop=True)
counts = q["primaryspaceusage"].value_counts()
total = len(q)

# proportional allocation with a floor of 3 per use type
alloc = {}
for use, cnt in counts.items():
    base = max(int(round(N_TARGET * cnt / total)), min(3, int(cnt)))
    alloc[use] = min(base, int(cnt))

def tot(a):
    return sum(a.values())

order = list(counts.index)
while tot(alloc) > N_TARGET:
    for use in sorted(order, key=lambda u: -alloc[u]):
        if alloc[use] > min(3, int(counts[use])):
            alloc[use] -= 1
            if tot(alloc) == N_TARGET:
                break
while tot(alloc) < N_TARGET:
    for use in sorted(order, key=lambda u: -int(counts[u])):
        if alloc[use] < int(counts[use]):
            alloc[use] += 1
            if tot(alloc) == N_TARGET:
                break

picked = []
for use, n in alloc.items():
    ids = q[q["primaryspaceusage"] == use]["building_id"].values
    picked.extend(rng.choice(ids, size=n, replace=False).tolist())

sample = q[q["building_id"].isin(picked)].copy()
sample.to_csv(os.path.join(D.RES, "sample_buildings.csv"), index=False)

print("sample size:", len(sample))
print("\nby primaryspaceusage:\n", sample["primaryspaceusage"].value_counts().to_string())
print("\nby site_id:\n", sample["site_id"].value_counts().to_string())
print("\nlatitude span:", round(float(sample["lat"].min()), 1), "->",
      round(float(sample["lat"].max()), 1))

print("\nextracting load matrix ...", flush=True)
ele = D.load_electricity(picked)
ele = ele[[b for b in picked if b in ele.columns]]
ele.to_pickle(os.path.join(D.PROC, "sample_load.pkl"))
print("saved data/processed/sample_load.pkl", ele.shape)
