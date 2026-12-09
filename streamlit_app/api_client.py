"""
Handles all communication between the Streamlit app and the FastAPI service (main.py).

The app never loads the model itself. It sends the input data to the API over HTTP
and displays the predictions that come back. Endpoints used:
    GET  /health         -> checks that the API is running and the model is loaded
    POST /predict        -> one hour in, one prediction out
    POST /batch_predict  -> a list of hours in, a list of predictions out
"""

import pandas as pd
import requests  # library for sending HTTP requests

from my_modules.app_features import API_FIELDS


class ApiError(Exception):
    """Raised when the API can't be reached or returns an error.
    The app catches it and shows the message to the user in a red box."""


def to_payload(rows):
    """Convert table rows into a list of dictionaries the API can read as JSON.

    pandas stores numbers as its own number types, which can't be sent as JSON,
    so each value is converted to a plain Python int or float first.
    """
    records = rows[API_FIELDS].to_dict("records")  # one dict per row, only the API fields
    for r in records:
        for k in API_FIELDS[:17]:  # the first 17 fields are numeric (the last 3 are text)
            # hour, dayofweek and month must be whole numbers; everything else is a decimal
            r[k] = int(r[k]) if k in ("hour", "dayofweek", "month") else float(r[k])
    return records


class ApiClient:
    """A small helper object that knows the API's address and how to call each endpoint."""

    def __init__(self, base_url):
        # Store the address, e.g. "http://127.0.0.1:8000" (remove a trailing "/" if typed)
        self.base_url = base_url.rstrip("/")

    def _request(self, method, path, payload=None):
        """Send one request to the API and return its JSON response.
        All endpoints go through here, so errors are handled in one place."""
        try:
            r = requests.request(method, self.base_url + path, json=payload, timeout=30)
        except requests.ConnectionError:
            # Nothing is running at that address (the API was not started)
            raise ApiError(f"Can't reach the API at {self.base_url}. "
                           "Start it with: uvicorn main:app --reload --port 8000")
        if r.status_code != 200:
            # The API answered with an error, e.g. 422 = invalid input
            raise ApiError(f"API error {r.status_code}: {r.text[:300]}")
        return r.json()

    def health(self):
        """Ask the API if it is running. Returns e.g.
        {"status": "ok", "model_loaded": True, "model_type": "XGBRegressor"}"""
        return self._request("GET", "/health")

    def predict_one(self, row):
        """Predict a single hour. `row` is a dict with all 20 API fields.
        Returns the predicted number of rented bikes (an int)."""
        payload = to_payload(pd.DataFrame([dict(row)]))[0]  # 1-row table -> 1 dict
        return self._request("POST", "/predict", payload)["predicted_rentals"]

    def predict_batch(self, rows):
        """Predict many hours in one request. `rows` is a DataFrame with all API fields.
        Returns a list of predictions in the same order as the rows."""
        result = self._request("POST", "/batch_predict", to_payload(rows))
        # Each prediction comes back with its position ("index"); sort by it to keep the order
        return [p["predicted_rentals"] for p in sorted(result["predictions"], key=lambda p: p["index"])]