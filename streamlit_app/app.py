"""
Streamlit web app for predicting hourly bike rentals in Seoul.

How it works:
    The user enters data in the browser -> the app sends it to the FastAPI service
    (main.py) -> the API runs the tuned XGBoost model -> the app shows the prediction.

How to run (from the repo root, in two separate terminals, with the Conda environment active):
    1) python -m uvicorn main:app --reload --port 8000   # start the API first
    2) streamlit run streamlit_app/app.py                # then start this app
"""

import sys
from datetime import date
from pathlib import Path

import numpy as np
import pandas as pd
import streamlit as st

# Streamlit runs this file from inside streamlit_app/, so Python can't see the
# my_modules folder by default. Add the repo root (one folder up) to the search path.
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from api_client import ApiClient, ApiError  # talks to the FastAPI service
from my_modules.app_features import API_FIELDS, history_to_api_rows, load_dataset_rows, season_from_month

# ---- Page setup ----
st.set_page_config(page_title="Seoul Bike Rental Predictor", page_icon="🚲", layout="wide")
st.title("🚲 Seoul Bike Rental Predictor")
st.write("Predict how many bikes will be rented in Seoul in a given hour. Predictions come from our FastAPI service.")
@st.cache_data
def all_dataset_rows():
    """API rows for every hour of the dataset. Loaded once, then reused (cached)."""
    return load_dataset_rows(ROOT / "data" / "SeoulBikeData.csv")

# ---- Connect to the API (sidebar) ----
# The user can change the API address; the default is where uvicorn runs locally.
client = ApiClient(st.sidebar.text_input("FastAPI URL", "http://127.0.0.1:8000"))
try:
    # Call /health to confirm the API is up, and show which model it loaded
    st.sidebar.success(f"API connected · model: {client.health()['model_type']}")
except ApiError as e:
    # If the API isn't running, show why and stop here: nothing else works without it
    st.sidebar.error(str(e))
    st.stop()

# ---- Input fields for the single-prediction form ----
# Weather inputs: field name -> (label shown to the user, default value, minimum, maximum).
# The min/max limits match realistic values seen in the dataset.
WEATHER = {
    "temperature_c": ("Temperature (°C)", 15.0, -30.0, 45.0),
    "humidity": ("Humidity (%)", 55.0, 0.0, 100.0),
    "wind_speed": ("Wind speed (m/s)", 1.7, 0.0, 20.0),
    "visibility": ("Visibility (×10 m)", 1500.0, 0.0, 2000.0),
    "dew_point_temperature_c": ("Dew point (°C)", 5.0, -35.0, 30.0),
    "solar_radiation": ("Solar radiation (MJ/m²)", 0.5, 0.0, 4.0),
    "rainfall": ("Rainfall (mm)", 0.0, 0.0, 50.0),
    "snowfall": ("Snowfall (cm)", 0.0, 0.0, 10.0),
}
# Recent-demand inputs (the lag and rolling-mean features): field name -> label
DEMAND = {
    "lag_1": "Rentals 1 hour before",
    "lag_2": "Rentals 2 hours before",
    "lag_24": "Rentals same hour yesterday",
    "lag_168": "Rentals same hour last week",
    "roll_mean_24": "Avg. rentals/hour, past 24 h",
    "roll_mean_168": "Avg. rentals/hour, past week",
}

# Two tabs: one for a single hour, one for uploading many hours
single, batch = st.tabs(["Single prediction", "Batch prediction"])

# =====================================================================
# Single prediction: the user fills in one hour -> POST /predict
# =====================================================================
with single:
    # A form groups the inputs so the app only reruns when "Predict" is clicked
    with st.form("single"):
        # Row 1: when the hour is and whether it's a holiday / the system is open
        c1, c2, c3, c4 = st.columns(4)
        day = c1.date_input("Date", date(2018, 11, 30))
        hour = c2.number_input("Hour (0–23)", 0, 23, 18)
        holiday = c3.selectbox("Holiday", ["No Holiday", "Holiday"])
        functioning = c4.selectbox("Bike system operating", ["Yes", "No"])

        # Weather inputs, spread over 4 columns. The loop creates one number box per field
        # and collects the entered values in the dict `row` (field name -> value).
        # The weather of the predicted hour is not measured yet when the forecast is made,
        # so these fields should be filled from a weather forecast (see notebook 02, Section 11).
        st.markdown("**Weather forecast for this hour**")
        st.caption("Enter the forecast for the hour you are predicting. If no forecast is available, "
                   "use the most recent measured weather: in our backtest this raised the error by only about 3%.")
        cols = st.columns(4)
        row = {k: cols[i % 4].number_input(label, lo, hi, default)
               for i, (k, (label, default, lo, hi)) in enumerate(WEATHER.items())}

        # Recent-demand inputs, spread over 3 columns, added to the same dict (|= merges dicts)
        st.markdown("**Recent demand** (already observed when the forecast is made)")
        cols = st.columns(3)
        row |= {k: cols[i % 3].number_input(label, 0.0, 4000.0, 700.0)
                for i, (k, label) in enumerate(DEMAND.items())}

        submitted = st.form_submit_button("Predict", type="primary")

    if submitted:
        # Add the remaining API fields. The calendar fields are calculated from the date:
        # weekday() gives 0 = Monday ... 6 = Sunday, the same as the notebook's dayofweek.
        row |= {"hour": hour, "dayofweek": day.weekday(), "month": day.month,
                "season": season_from_month(day.month), "holiday": holiday, "functioning_day": functioning}
        try:
            # Send the 20 fields to the API and show the predicted number of bikes
            st.metric("Predicted rentals", f"{client.predict_one(row):,} bikes")
        except ApiError as e:
            st.error(str(e))

# =====================================================================
# Batch prediction: many hours -> POST /batch_predict
# =====================================================================
with batch:
    # Three ways to get data. "Pick dates" needs no file: it uses the real
    # weather and demand history from our dataset.
    source = st.radio("Data source", ["Pick dates from the dataset", "Upload a CSV",
                                      "Use the sample file (Nov 17–30, 2018)"], horizontal=True)

    rows = None  # the hours to predict, filled in by one of the three options below

    if source == "Pick dates from the dataset":
        st.write("Choose any dates between Dec 8, 2017 and Nov 30, 2018. "
                 "The app takes the weather and the recent demand for those hours from our dataset. "
                 "These are measured values, so the results show the best case (a perfect weather forecast).")
        picked = st.date_input("Dates to predict", (date(2018, 11, 24), date(2018, 11, 30)),
                               min_value=date(2017, 12, 8), max_value=date(2018, 11, 30))
        if len(picked) == 2:  # while choosing, the picker briefly returns only the start date
            start, end = picked
            rows = all_dataset_rows().loc[str(start):str(end)].reset_index()

    else:
        if source == "Upload a CSV":
            st.write("Upload **at least 8 days** of consecutive hourly data (like `data/sample_history.csv`). "
                     "The first 7 days are used as history for the recent-demand fields, and predictions "
                     "start on day 8. A CSV that already has every API field (like `data/sample_api_input.csv`) also works.")
            file = st.file_uploader("CSV file", type="csv")
        else:
            file = ROOT / "data" / "sample_history.csv"

        if file is not None:
            try:
                df = pd.read_csv(file)
                if set(API_FIELDS) <= set(df.columns):
                    # Already in API format: use as is; real counts (if any) become "actual"
                    rows = df.rename(columns={"rented_bike_count": "actual"})
                else:
                    # Hourly history: needs 7 days of history + at least 1 hour to predict
                    if len(df) < 169:
                        st.error(f"This file has {len(df)} hours. Please upload at least 8 days "
                                 "(169+ consecutive hours): the first 7 days are used as history.")
                        st.stop()
                    rows = history_to_api_rows(df)
            except Exception as e:
                # Missing columns, wrong format, etc.
                st.error(f"Couldn't use this file: {e}")
                st.stop()

    if rows is not None:
        # Rows with blank cells would make the API reject the whole batch,
        # so skip them and show the user which ones were left out.
        complete = rows[API_FIELDS].notna().all(axis=1)
        if (~complete).any():
            st.warning(f"{(~complete).sum()} row(s) have blank cells and were skipped.")
            with st.expander("Show skipped rows"):
                st.dataframe(rows.loc[~complete])
        rows = rows.loc[complete].reset_index(drop=True)

        if rows.empty:
            st.error("There are no complete rows to predict.")
            st.stop()
        st.write(f"**{len(rows):,} hours** ready to predict.")

        if st.button("Run batch prediction", type="primary"):
            try:
                # Send all rows to the API in one request; add the answers as a new column
                rows["predicted_rentals"] = client.predict_batch(rows)
            except ApiError as e:
                st.error(str(e))
                st.stop()

            # If the data has real counts, measure how far off the predictions are
            if "actual" in rows:
                err = rows["predicted_rentals"] - rows["actual"]
                c1, c2 = st.columns(2)
                c1.metric("MAE", f"{err.abs().mean():.1f}")                 # average error in bikes
                c2.metric("RMSE", f"{np.sqrt((err ** 2).mean()):.1f}")      # penalizes big errors more
                # Line chart of actual vs. predicted rentals over time
                chart = rows.set_index("datetime") if "datetime" in rows else rows
                st.line_chart(chart[["actual", "predicted_rentals"]])

            # Show the full table and let the user download it.
            # on_click="ignore" keeps the results on screen after downloading.
            st.dataframe(rows)
            st.download_button("Download predictions (CSV)", rows.to_csv(index=False),
                               "predictions.csv", "text/csv", on_click="ignore")