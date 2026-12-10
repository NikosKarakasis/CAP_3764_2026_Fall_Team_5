import pandas as pd

# Weather measured during the hour. When forecasting, these values are not known yet
# and would come from a weather forecast (or from the last observed hour).
WEATHER_COLS = ["temperature_c", "humidity", "wind_speed", "visibility",
                "dew_point_temperature_c", "solar_radiation", "rainfall", "snowfall"]

# Calendar and status columns that are known in advance (season, holidays, planned closures).
STATUS_COLS = ["season", "holiday", "functioning_day"]


def make_features(df_raw: pd.DataFrame, weather_lag: int = 0) -> pd.DataFrame:
    """Create a supervised learning feature set from the raw Seoul Bike dataframe.

    Parameters
    ----------
    df_raw : pandas.DataFrame
        Hourly data with a sorted DatetimeIndex and the snake_case columns
        from `load_seoul_bike_data`.
    weather_lag : int, default 0
        How many hours to shift the weather columns.
        0 = weather observed during the predicted hour (the deployed model; in live use
            these values must come from a weather forecast).
        1 = weather from the previous hour, which is always known at forecast time.

    Returns
    -------
    pandas.DataFrame
        Target column `count`, calendar features, lags, rolling means, weather and
        status columns, with rows that have missing values removed.
    """
    df_feat = pd.DataFrame()
    # Target series
    s = df_raw["rented_bike_count"].asfreq("h").ffill()
    df_feat["count"] = s

    # Calendar features (Seasonality)
    idx = s.index
    df_feat["hour"] = idx.hour
    df_feat["dayofweek"] = idx.dayofweek
    df_feat["month"] = idx.month

    # Lags (Autocorrelation & Seasonality)
    for lag in [1, 2, 24, 168]:
        df_feat[f"lag_{lag}"] = s.shift(lag)

    # Rolling means (Only use past information)
    df_feat["roll_mean_24"] = s.shift(1).rolling(24).mean()
    df_feat["roll_mean_168"] = s.shift(1).rolling(168).mean()

    # Weather covariates (optionally shifted to use only already-observed weather)
    for col in WEATHER_COLS:
        if col in df_raw.columns:
            df_feat[col] = df_raw[col].asfreq("h").ffill().shift(weather_lag)

    # Status covariates (known in advance, never shifted)
    for col in STATUS_COLS:
        if col in df_raw.columns:
            df_feat[col] = df_raw[col].asfreq("h").ffill()

    # Remove rows with missing values
    df_feat.dropna(inplace=True)

    return df_feat
