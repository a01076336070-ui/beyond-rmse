"""Explore BDG2: structure, coverage, and a quality-filtered building list.

Outputs:
  results/building_completeness.csv  (per-building quality + metadata)
  results/eda_summary.txt            (human-readable summary)
"""
import os
import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, ".."))
RAW = os.path.join(ROOT, "data", "raw")
RES = os.path.join(ROOT, "results")
for d in [RES, os.path.join(ROOT, "data", "processed"),
          os.path.join(ROOT, "figures"), os.path.join(ROOT, "paper")]:
    os.makedirs(d, exist_ok=True)

lines = []
def log(*a):
    s = " ".join(str(x) for x in a)
    print(s, flush=True)
    lines.append(s)

# ---------- metadata ----------
meta = pd.read_csv(os.path.join(RAW, "metadata.csv"))
log("=== metadata ===")
log("shape:", meta.shape)
log("columns:", list(meta.columns))
id_col = "building_id" if "building_id" in meta.columns else meta.columns[0]
log("id column:", id_col)
if "primaryspaceusage" in meta.columns:
    log("\nprimaryspaceusage:\n", meta["primaryspaceusage"].value_counts().to_string())
if "site_id" in meta.columns:
    log("\nsite_id counts:\n", meta["site_id"].value_counts().to_string())
for c in ["timezone", "lat", "lng", "sqft", "sqm", "yearbuilt", "year_built"]:
    if c in meta.columns:
        log(f"  has column {c}: non-null {meta[c].notna().sum()}/{len(meta)}")

# ---------- weather ----------
wx = pd.read_csv(os.path.join(RAW, "weather.csv"), parse_dates=["timestamp"])
log("\n=== weather ===")
log("shape:", wx.shape)
log("columns:", list(wx.columns))
log("sites:", sorted(wx["site_id"].unique()) if "site_id" in wx.columns else "NA")
log("date range:", wx["timestamp"].min(), "->", wx["timestamp"].max())

# ---------- electricity ----------
log("\n=== electricity_cleaned ===")
ele = pd.read_csv(os.path.join(RAW, "electricity_cleaned.csv"), parse_dates=["timestamp"])
ele = ele.set_index("timestamp").sort_index()
# coerce to numeric float32
ele = ele.apply(pd.to_numeric, errors="coerce").astype("float32")
log("shape:", ele.shape, "(rows=hours, cols=buildings)")
log("date range:", ele.index.min(), "->", ele.index.max())
log("hours total:", len(ele), " expected 2016-17 hourly = 17544")

idx16 = ele.index.year == 2016
idx17 = ele.index.year == 2017
compl_all = ele.notna().mean()
compl16 = ele.loc[idx16].notna().mean()
compl17 = ele.loc[idx17].notna().mean()
mean_load = ele.mean()
std_load = ele.std()
# fraction of non-NaN values that are <= 0 (suspicious for electricity)
nonpos_frac = (ele <= 0).sum() / ele.notna().sum().replace(0, np.nan)

q = pd.DataFrame({
    "compl_2016": compl16,
    "compl_2017": compl17,
    "compl_all": compl_all,
    "mean_load": mean_load,
    "std_load": std_load,
    "nonpos_frac": nonpos_frac,
})
q.index.name = id_col
q = q.reset_index()

# merge metadata
keep_meta = [c for c in [id_col, "site_id", "primaryspaceusage", "sub_primaryspaceusage",
                         "sqft", "sqm", "timezone", "lat", "lng", "yearbuilt", "year_built"]
             if c in meta.columns]
q = q.merge(meta[keep_meta], on=id_col, how="left")

# quality flag: good coverage both years, positive variance, mostly positive load
q["is_good"] = (
    (q["compl_2016"] >= 0.90) &
    (q["compl_2017"] >= 0.90) &
    (q["std_load"] > 0) &
    (q["mean_load"] > 0) &
    (q["nonpos_frac"].fillna(1) < 0.05)
)

q.to_csv(os.path.join(RES, "building_completeness.csv"), index=False)

log("\n--- quality summary ---")
log("total building columns:", len(q))
log("good buildings (>=90% both years, positive, clean):", int(q["is_good"].sum()))
if "primaryspaceusage" in q.columns:
    log("\ngood buildings by primaryspaceusage:\n",
        q.loc[q["is_good"], "primaryspaceusage"].value_counts().to_string())
if "site_id" in q.columns:
    log("\ngood buildings by site_id:\n",
        q.loc[q["is_good"], "site_id"].value_counts().to_string())
    # crude climate proxy via latitude
if "lat" in q.columns:
    log("\nlatitude range of good buildings:",
        round(float(q.loc[q["is_good"], "lat"].min()), 2), "->",
        round(float(q.loc[q["is_good"], "lat"].max()), 2))

with open(os.path.join(RES, "eda_summary.txt"), "w", encoding="utf-8") as f:
    f.write("\n".join(lines))
log("\nSaved results/building_completeness.csv and results/eda_summary.txt")
