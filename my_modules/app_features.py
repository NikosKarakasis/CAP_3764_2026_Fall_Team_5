"""
Prepares data for the Streamlit app in the exact format the FastAPI service (main.py) expects.

Why this file exists:
    The model predicts one hour ahead and needs "recent demand" inputs (lags and rolling
    means) for every hour it predicts. Users of the app upload plain hourly history instead,
    so this file calculates those inputs. It reuses `make_features` from
    feature_engineering.py, the same function the modeling notebook used, so the app's
    inputs match the training data exactly.
"""

import pandas as pd

from my_modules.data_loader import load_seoul_bike_data
from my_modules.feature_engineering import make_features

# The 20 input fields of `InputData` in main.py, in the same order.
# Every row the app sends to the API must contain exactly these fields.
API_FIELDS = [
    "hour", "dayofweek", "month",                                             # calendar (0-2)
    "lag_1", "lag_2", "lag_24", "lag_168", "roll_mean_24", "roll_mean_168",   # recent demand (3-8)
    "temperature_c", "humidity", "wind_speed", "visibility", "dew_point_temperature_c",
    "solar_radiation", "rainfall", "snowfall",                                # weather (9-16)
    "season", "holiday", "functioning_day",                                   # categories (17-19)
]
WEATHER_FIELDS = API_FIELDS[9:17]  # the 8 weather fields (used to build the input form)
LAG_FIELDS = API_FIELDS[3:9]       # the 6 recent-demand fields


def season_from_month(month):
    """Return the season for a month number, matching the dataset's `season` column
    (Winter = Dec-Feb, Spring = Mar-May, Summer = Jun-Aug, Autumn = Sep-Nov)."""
    return {12: "Winter", 1: "Winter", 2: "Winter", 3: "Spring", 4: "Spring", 5: "Spring",
            6: "Summer", 7: "Summer", 8: "Summer"}.get(month, "Autumn")


def history_to_api_rows(history):
    """Turn hourly history into rows the API can predict.

    Input:  a DataFrame with snake_case columns (like data/sample_history.csv), containing
            `rented_bike_count`, the weather columns, and either a `datetime` column or
            `date` + `hour` columns.
    Output: one row per predictable hour with every API field, plus `datetime` and
            `actual` (the real count, used to measure the prediction error).

    Note: `make_features` drops the first 168 hours (one week), because those hours don't
    have a full week of earlier demand to calculate `lag_168` and `roll_mean_168`.
    """
    df = history.copy()  # work on a copy so the uploaded data isn't changed

    # Build a single timestamp per row if the file only has separate date and hour columns
    if "datetime" not in df.columns:
        df["datetime"] = pd.to_datetime(df["date"]) + pd.to_timedelta(df["hour"], unit="h")
    df["datetime"] = pd.to_datetime(df["datetime"])

    # The API requires a season; fill it in from the month if the file doesn't have one
    if "season" not in df.columns:
        df["season"] = df["datetime"].dt.month.map(season_from_month)

    # Calculate calendar, lag and rolling-mean features exactly like the notebook did.
    # make_features needs the rows sorted by time with the timestamp as the index.
    feats = make_features(df.set_index("datetime").sort_index())

    # make_features calls the target column "count"; we call it "actual" in the app
    feats = feats.rename(columns={"count": "actual"})
    feats["status"] = "ok"

    # Move the timestamp back into a normal column and keep only the columns the app uses
    return feats.reset_index(names="datetime")[["datetime"] + API_FIELDS + ["actual", "status"]]


def load_dataset_rows(path):
    """Load the original SeoulBikeData.csv and return API rows for every hour, indexed by
    timestamp (used by notebooks/03_create_sample_data.ipynb to build the sample files)."""
    return history_to_api_rows(load_seoul_bike_data(path)).set_index("datetime")