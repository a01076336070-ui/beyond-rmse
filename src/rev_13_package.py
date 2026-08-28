"""Assemble the remaining submission-package items: cover letter docx,
supplementary machine-readable CSV bundle, and the code archive promised in
the Data Availability Statement."""
import os
import glob
import shutil
import zipfile
import pandas as pd
import pypandoc

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, ".."))
OUT = os.path.join(ROOT, "majorRevision", "revision")

# ---- 1) cover letter ----
pypandoc.convert_file(os.path.join(ROOT, "paper_rev", "cover_letter.md"),
                      "docx", outputfile=os.path.join(OUT, "cover_letter.docx"))
print("cover_letter.docx written")

# ---- 2) supplementary machine-readable data ----
SD = os.path.join(OUT, "supplementary_data")
os.makedirs(SD, exist_ok=True)
s = pd.read_csv(os.path.join(ROOT, "results", "sample_buildings.csv"))
cols = [c for c in ["building_id", "site_id", "primaryspaceusage",
                    "sub_primaryspaceusage", "sqft", "lat", "lng", "timezone"]
        if c in s.columns]
s[cols].sort_values(["site_id", "building_id"]).to_csv(
    os.path.join(SD, "TableS1_building_sample.csv"), index=False)

MAPPING = {
    "capture_oracle_horizon.csv": "TableS4_capture_oracle_horizon.csv",
    "throughput_by_model.csv": "TableS5b_throughput_by_model.csv",
    "degradation_sensitivity.csv": "TableS5c_degradation_sensitivity.csv",
    "regret_percentiles.csv": "TableS7_regret_savings_percentiles.csv",
    "per_building_regret_TOU_DC.csv": "TableS7_per_building_regret_TOU_DC.csv",
    "per_building_regret_DC_HEAVY.csv": "TableS7_per_building_regret_DC_HEAVY.csv",
    "loo_agreement.csv": "TableS8_leave_one_model_out.csv",
    "seed_hparam_summary.csv": "TableS9_seed_hparam_summary.csv",
    "wnoise_multi_summary.csv": "TableS10_weather_noise_realizations.csv",
    "loss_function_metrics.csv": "TableS11_loss_function_per_building.csv",
    "exante_strategies.csv": "TableS12_exante_per_building.csv",
    "exante_summary.csv": "TableS12_exante_summary.csv",
    "portfolio_metrics.csv": "TableS13_portfolio_metrics.csv",
    "portfolio_refs.csv": "TableS13_portfolio_refs.csv",
}
for src, dst in MAPPING.items():
    shutil.copy(os.path.join(ROOT, "results", "rev", src),
                os.path.join(SD, dst))
shutil.copy(os.path.join(ROOT, "results", "comfort_metrics.csv"),
            os.path.join(SD, "TableS6_comfort_per_building.csv"))
shutil.copy(os.path.join(ROOT, "results", "comfort_sensitivity.csv"),
            os.path.join(SD, "TableS6b_comfort_config_sweep.csv"))

MANIFEST = """Supplementary machine-readable data for ENB-D-26-05034 (revised)

Each file corresponds to the like-numbered table of the Supplementary Material.
TableS1: the 200 sampled BDG2 buildings (identifier, site, use type, floor
area, coordinates) - together with the sampling seed in Supplementary S1 this
reproduces the sample exactly.
TableS4-S13: numerical results behind Supplementary Tables S4-S13; see the
Supplementary Material for definitions. Monetary values are USD per
building-year under the tariff stated in each table.
"""
with open(os.path.join(SD, "README.txt"), "w", encoding="utf-8") as f:
    f.write(MANIFEST)
print("supplementary_data:", len(os.listdir(SD)), "files")

# ---- 3) code package ----
README = """Analysis and dispatch code for "Beyond RMSE: Do the Most Accurate
Building Load Forecasts Deliver the Most Operational Value?" (ENB-D-26-05034)

Pipeline (original study):
  00_download_data.py -> 01_explore.py -> 03_select_sample.py
  -> 04_run_forecasts.py -> 05_run_operational.py [TARIFF]
  -> 06_analyze.py [TARIFF] -> recompute_peak.py -> 07_run_comfort.py
  -> 08_battery_sensitivity.py -> 09_weather_noise_gen.py / _eval.py
  -> 10_comfort_sensitivity.py -> 11_rich_figures.py

Revision experiments (Sections 5.5 and 5.7-5.10 of the revised paper):
  rev_01_dispatch_ext.py      oracle horizons, terminal SoC, mid-day re-opt,
                              throughput, degradation-aware dispatch
  rev_02_dispatch_analysis.py analysis of rev_01 outputs
  rev_03_loss_functions.py    loss-function experiment (squared/absolute/pinball)
  rev_04_seed_hparam.py       random seeds and alternative hyperparameters
  rev_05_wnoise_multi.py      10 weather-noise realizations (iid + AR(1))
  rev_06_analysis.py          regret distributions and statistical inference
  rev_07_exante_selection.py  ex-ante model selection (H1 -> H2)
  rev_08_portfolio.py         site-portfolio aggregation
  rev_10_figures.py           manuscript figures
  rev_11_synthesis.py         consolidated tables
  rev_12_build_docs.py        document build (references, pandoc)

Data: Building Data Genome 2
(https://github.com/buds-lab/building-data-genome-project-2);
00_download_data.py fetches electricity_cleaned.csv, weather.csv and
metadata.csv into data/raw/.

Environment: Python >= 3.11, scikit-learn 1.9, PyTorch 2.11, SciPy 1.17
(HiGHS LP solver), pandas, numpy, joblib, matplotlib, seaborn.
Random seeds: building sampling default_rng(0); all models seed 0; noise
seeds as in Supplementary S1. Dispatch results reproduce bit-identically
across machines.
"""
zp = os.path.join(OUT, "code_package.zip")
with zipfile.ZipFile(zp, "w", zipfile.ZIP_DEFLATED) as zf:
    for f in sorted(glob.glob(os.path.join(ROOT, "src", "*.py"))):
        if os.path.basename(f).startswith("_"):
            continue
        zf.write(f, "code/" + os.path.basename(f))
    zf.write(os.path.join(ROOT, "results", "sample_buildings.csv"),
             "code/results/sample_buildings.csv")
    zf.write(os.path.join(ROOT, "results", "wnoise_subset.csv"),
             "code/results/wnoise_subset.csv")
    zf.writestr("code/README.txt", README)
    n = len(zf.namelist())
print("code_package.zip:", os.path.getsize(zp), "bytes,", n, "entries")
