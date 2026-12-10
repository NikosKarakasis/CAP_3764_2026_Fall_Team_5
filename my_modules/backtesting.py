"""
Evaluation helpers for the time-series models.

`regression_metrics` scores one forecast. `backtest_weeks` repeats the train/test
procedure for several test weeks across the year (rolling-origin evaluation), so the
results do not depend on a single held-out week.
"""

import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score


def regression_metrics(y_true, y_pred):
    """Return MAE, RMSE and R² for one forecast as a dict."""
    return {
        "MAE": mean_absolute_error(y_true, y_pred),
        "RMSE": np.sqrt(mean_squared_error(y_true, y_pred)),
        "R2": r2_score(y_true, y_pred),
    }


def backtest_weeks(model, X, y, week_starts, baselines=("lag_1", "lag_24", "lag_168")):
    """Rolling-origin backtest over several one-week test windows.

    For every start date in `week_starts`, the model is trained on all hours before
    that date and predicts the following 168 hours. Baselines copy a lag column as the
    forecast (e.g. `lag_1` = "same as last hour").

    Parameters
    ----------
    model : scikit-learn compatible regressor
        Unfitted template; a fresh copy is trained for every window.
    X, y : pandas.DataFrame, pandas.Series
        Encoded features and target with a sorted DatetimeIndex.
    week_starts : list of str or Timestamp
        First hour of each test week.
    baselines : tuple of str
        Lag columns of X to score as naive baseline forecasts.

    Returns
    -------
    pandas.DataFrame
        One row per (week, model) with columns week_start, model, MAE, RMSE, R2,
        train_hours and mean_demand.
    """
    rows = []
    for start in pd.to_datetime(week_starts):
        end = start + pd.Timedelta(hours=167)
        train = X.index < start
        test = (X.index >= start) & (X.index <= end)
        X_tr, y_tr, X_te, y_te = X[train], y[train], X[test], y[test]

        fitted = clone(model).fit(X_tr, y_tr)
        forecasts = {"XGBoost (tuned)": fitted.predict(X_te)}
        forecasts.update({f"Naive {col}": X_te[col] for col in baselines})

        for name, pred in forecasts.items():
            rows.append({"week_start": start.date(), "model": name,
                         **regression_metrics(y_te, pred),
                         "train_hours": len(y_tr), "mean_demand": y_te.mean()})
    return pd.DataFrame(rows)
