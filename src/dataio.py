"""Data loading and day-ahead feature engineering for the BDG2 forecasting study.

Design principle: every predictor used for hour t must be knowable at the
day-ahead decision time (start of the target day), i.e. only information through
the end of the previous day. Load lags are therefore >= 24 h; weather at the
target hour is treated as a perfect day-ahead forecast (a standard assumption;
sensitivity to forecast noise is tested separately).
"""
import os
import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, ".."))
RAW = os.path.join(ROOT, "data", "raw")
PROC = os.path.join(ROOT, "data", "processed")
RES = os.path.join(ROOT, "results")
FIG = os.path.join(ROOT, "figures")
for _d in (PROC, RES, FIG):
    os.makedirs(_d, exist_ok=True)

FULL_INDEX = pd.date_range("2016-01-01", "2017-12-31 23:00", freq="h")
WEATHER_COLS = ["airTemperature", "dewTemperature", "windSpeed", "cloudCoverage"]
TRAIN_YEAR, TEST_YEAR = 2016, 2017


def load_metadata():
    return pd.read_csv(os.path.join(RAW, "metadata.csv"))


def load_weather():
    return pd.read_csv(os.path.join(RAW, "weather.csv"), parse_dates=["timestamp"])


def electricity_columns():
    head = pd.read_csv(os.path.join(RAW, "electricity_cleaned.csv"), nrows=0)
    return [c for c in head.columns if c != "timestamp"]


def load_electricity(building_ids=None):
    """Load the electricity meter matrix (hourly index, columns = building_ids)."""
    usecols = None
    if building_ids is not None:
        cols = set(electricity_columns())
        usecols = ["timestamp"] + [b for b in building_ids if b in cols]
    ele = pd.read_csv(os.path.join(RAW, "electricity_cleaned.csv"),
                      parse_dates=["timestamp"], usecols=usecols)
    ele = ele.set_index("timestamp").sort_index()
    ele = ele.reindex(FULL_INDEX)
    ele = ele.apply(pd.to_numeric, errors="coerce").astype("float32")
    return ele


def clean_load_series(s, interp_limit=24):
    """Interpolate short gaps so we have a continuous series for operation/features.
    Returns (clean_series, observed_mask) where observed_mask marks originally
    non-missing hours (used to score accuracy on real observations only)."""
    s = s.astype("float64").reindex(FULL_INDEX)
    observed = s.notna()
    s = s.interpolate(method="time", limit=interp_limit, limit_direction="both")
    s = s.ffill().bfill()
    return s, observed


def build_site_weather(wx):
    """site_id -> hourly weather DataFrame on FULL_INDEX, gap-filled."""
    out = {}
    for site, g in wx.groupby("site_id"):
        g = g.set_index("timestamp").sort_index()
        g = g[~g.index.duplicated(keep="first")]
        g = g[[c for c in WEATHER_COLS if c in g.columns]].reindex(FULL_INDEX)
        g = g.interpolate(limit=12, limit_direction="both").ffill().bfill()
        g = g.fillna(g.median(numeric_only=True)).fillna(0.0)
        out[site] = g
    return out


def make_features(load_clean, wxs):
    """Build the day-ahead feature table for one building.

    load_clean : continuous hourly load Series on FULL_INDEX
    wxs        : that building's site weather DataFrame on FULL_INDEX
    Returns a DataFrame with target 'y' and predictor columns (early rows hold
    NaN where lags are undefined).
    """
    idx = FULL_INDEX
    df = pd.DataFrame(index=idx)
    df["y"] = load_clean.values

    # calendar (raw ints for trees + cyclical for linear/NN)
    df["hour"] = idx.hour
    df["dow"] = idx.dayofweek
    df["month"] = idx.month
    df["is_weekend"] = (idx.dayofweek >= 5).astype("int8")
    df["hour_sin"] = np.sin(2 * np.pi * idx.hour / 24)
    df["hour_cos"] = np.cos(2 * np.pi * idx.hour / 24)
    df["dow_sin"] = np.sin(2 * np.pi * idx.dayofweek / 7)
    df["dow_cos"] = np.cos(2 * np.pi * idx.dayofweek / 7)
    df["doy_sin"] = np.sin(2 * np.pi * idx.dayofyear / 365.25)
    df["doy_cos"] = np.cos(2 * np.pi * idx.dayofyear / 365.25)

    # weather at target hour (perfect day-ahead forecast assumption)
    for c in WEATHER_COLS:
        if c in wxs.columns:
            df[c] = wxs[c].values
    if "airTemperature" in wxs.columns:
        t = wxs["airTemperature"]
        df["temp_dailymean"] = t.groupby(idx.normalize()).transform("mean").values

    # load lags (all >= 24 h -> known at day-ahead decision time)
    y = df["y"]
    df["lag24"] = y.shift(24)
    df["lag48"] = y.shift(48)
    df["lag168"] = y.shift(168)

    # previous-day / previous-week aggregates (day D-1 fully observed)
    daily = y.resample("D").agg(["mean", "max", "min"])
    norm = idx.normalize()
    df["prevday_mean"] = daily["mean"].shift(1).reindex(norm).values
    df["prevday_max"] = daily["max"].shift(1).reindex(norm).values
    df["prevday_min"] = daily["min"].shift(1).reindex(norm).values
    df["prevweek_mean"] = daily["mean"].shift(7).reindex(norm).values
    return df


FEATURE_COLS = [
    "hour", "dow", "month", "is_weekend",
    "hour_sin", "hour_cos", "dow_sin", "dow_cos", "doy_sin", "doy_cos",
    "airTemperature", "dewTemperature", "windSpeed", "cloudCoverage", "temp_dailymean",
    "lag24", "lag48", "lag168",
    "prevday_mean", "prevday_max", "prevday_min", "prevweek_mean",
]


def good_buildings():
    """Return the quality-filtered building table from the EDA step."""
    q = pd.read_csv(os.path.join(RES, "building_completeness.csv"))
    return q[q["is_good"]].copy()


if __name__ == "__main__":
    # quick self-test on one building
    q = good_buildings()
    bid = q.iloc[0]["building_id"]
    print("test building:", bid)
    wx = load_weather()
    sw = build_site_weather(wx)
    ele = load_electricity([bid])
    site = load_metadata().set_index("building_id").loc[bid, "site_id"]
    s, obs = clean_load_series(ele[bid])
    feats = make_features(s, sw[site])
    print("feature table:", feats.shape)
    print("observed fraction:", round(float(obs.mean()), 3))
    print(feats[FEATURE_COLS].describe().T[["mean", "std", "min", "max"]].round(2).to_string())
