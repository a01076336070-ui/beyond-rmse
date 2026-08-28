# Beyond RMSE: Do the Most Accurate Building Load Forecasts Deliver the Most Operational Value?

Analysis and dispatch code for the paper *"Beyond RMSE: Do the Most Accurate
Building Load Forecasts Deliver the Most Operational Value?"* (under revision
at **Energy and Buildings**, manuscript ENB-D-26-05034).

**Question.** Building load forecasts are almost always evaluated with RMSE /
MAE / CV-RMSE — but does the lowest-RMSE model deliver the best *operating*
outcome? Across 200 buildings (Building Data Genome 2), six day-ahead
forecasters and a forecast-driven battery dispatch (TOU + demand charge), the
answer is **no**: the RMSE-best model is the value-best in only 12% of
buildings, and retraining the same model with an asymmetric pinball loss
raises captured value by 84% while *worsening* RMSE.

## Data

The study uses the open [Building Data Genome Project 2](https://github.com/buds-lab/building-data-genome-project-2)
dataset. `src/00_download_data.py` downloads `electricity_cleaned.csv`,
`weather.csv` and `metadata.csv` into `data/raw/`.

`results/sample_buildings.csv` lists the 200 sampled buildings; together with
the fixed seed (`numpy default_rng(0)`, see `src/03_select_sample.py`) the
sample is exactly reproducible. `results/wnoise_subset.csv` is the stratified
60-building subset used by the robustness experiments.

## Pipeline

Original study (run in order):

| Script | Purpose |
|---|---|
| `00_download_data.py` | fetch BDG2 data |
| `01_explore.py` | data quality screening (eligibility rules) |
| `03_select_sample.py` | stratified 200-building sample (seed 0) |
| `04_run_forecasts.py` | train 6 day-ahead forecasters per building, cache forecasts |
| `05_run_operational.py [TARIFF]` | battery LP dispatch + peak metrics |
| `06_analyze.py [TARIFF]` | accuracy-vs-value analysis, headline stats |
| `07_run_comfort.py`, `10_comfort_sensitivity.py` | pre-cooling comfort case |
| `08_battery_sensitivity.py` | battery-size robustness |
| `09_weather_noise_gen.py` / `_eval.py` | weather-noise robustness |
| `11_rich_figures.py` | figures |

Revision experiments (Sections 5.5 and 5.7–5.10 of the revised paper):

| Script | Purpose |
|---|---|
| `rev_01_dispatch_ext.py` | oracle horizons (24 h / 48 h / monthly), terminal SoC, mid-day re-optimization, throughput, degradation-aware dispatch |
| `rev_02_dispatch_analysis.py` | analysis of `rev_01` outputs |
| `rev_03_loss_functions.py` | **loss-function experiment** (squared / absolute / pinball τ=0.7, 0.9) |
| `rev_04_seed_hparam.py` | random-seed and hyperparameter sensitivity |
| `rev_05_wnoise_multi.py` | 10 weather-noise realizations (i.i.d. + AR(1)) |
| `rev_06_analysis.py` | regret distributions and statistical inference |
| `rev_07_exante_selection.py` | ex-ante model selection (Jan–Jun select, Jul–Dec deploy) |
| `rev_08_portfolio.py` | site-portfolio aggregation |
| `rev_10_figures.py` – `rev_13_package.py` | figures, synthesis tables, document build |

Tariffs: `TOU_DC` (primary), `FLAT_DC`, `TOU_ONLY`, `DC_HEAVY`
(definitions in `src/operational.py`).

## Environment

Python ≥ 3.11 with:

```
scikit-learn >= 1.9
torch >= 2.11
scipy >= 1.17     # HiGHS LP solver
pandas
numpy
joblib
matplotlib
seaborn
```

All stochastic models use seed 0; every preprocessing statistic is fitted on
the 2016 training year only. The closed-loop dispatch results reproduce
bit-identically across machines.

## License

MIT — see [LICENSE](LICENSE).

## Citation

If you use this code, please cite the paper (see `CITATION.cff`; full
reference will be updated upon publication).
