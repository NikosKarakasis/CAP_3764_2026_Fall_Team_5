# Seoul Bike Sharing Demand — Team 5
A CAP 3764 Fall 2026 project analyzing and forecasting hourly bike rental demand in Seoul.

**Team:** Hayla Medina, Alexia Lucas, Nikos Karakasis

## Project Overview
The project uses the Seoul Bike Sharing Demand dataset, which contains 8,760 hourly records and 14 weather, calendar, and rental-demand variables from December 2017 through November 2018. We explore the drivers of demand and then build time-series models that forecast the number of bikes rented each hour.

## Repository Structure
```
├── data/
│   ├── SeoulBikeData.csv              # raw dataset
│   ├── sample_history.csv             # batch demo: hourly history, Nov 17–30, 2018
│   └── sample_api_input.csv           # batch demo: ready-made API input, Nov 24–30, 2018
├── my_modules/
│   ├── data_loader.py                 # data loading + column renaming
│   ├── lower_upper_limits.py          # IQR (Tukey's fences) outlier limits
│   ├── feature_engineering.py         # time-series feature builder (lags, rolling means, calendar, weather_lag option)
│   ├── backtesting.py                 # evaluation metrics + rolling-origin backtest over many test weeks
│   ├── app_input_converter.py         # API input schema (Pydantic) + conversion to the model's 23 columns
│   └── app_features.py                # turns hourly history into API input rows (used by the app)
├── notebooks/
│   ├── 01_eda.ipynb                   # cleaning and exploratory data analysis
│   ├── 02_time_series_modeling.ipynb  # forecasting, baselines, forecast-time input check, backtest, SHAP; saves model.pkl and features.pkl
│   ├── 03_create_sample_data.ipynb    # creates the two sample CSVs for the app's batch demo
│   ├── model.pkl                      # saved tuned XGBoost model
│   └── features.pkl                   # the model's 23 input columns, in training order
├── figures/                           # report figures, saved by 02_time_series_modeling.ipynb
├── streamlit_app/
│   ├── app.py                         # Streamlit web app (single + batch predictions)
│   └── api_client.py                  # sends requests from the app to the FastAPI service
├── main.py                            # FastAPI service: /health, /predict, /batch_predict
├── bike_dataset_packages_cap3764-seoul-bike.yml  # Conda environment
└── README.md
```

## Setup
```bash
conda env create -f bike_dataset_packages_cap3764-seoul-bike.yml
conda activate bike_dataset_packages_cap3764-seoul-bike
jupyter lab
```
Every package is pinned to a major.minor version (e.g. `pandas=3.0`), so conda installs the same versions on every operating system while choosing the right build for each. The file resolves on Windows, macOS (Intel and Apple Silicon) and Linux. The environment includes the modeling libraries (`scikit-learn`, `xgboost`, `shap`) and the deployment libraries (`fastapi`, `uvicorn`, `pydantic`, `streamlit`, `requests`). If you created the environment earlier, update it with `conda env update -f bike_dataset_packages_cap3764-seoul-bike.yml --prune`.

## Data Preparation
`load_seoul_bike_data`:
- Reads the Korean-encoded CSV using `cp949`
- Converts dates to datetime
- Renames columns to snake_case

Initial checks found 0 missing values and 0 duplicate rows, so all 8,760 rows were kept.

For modeling:
- `date` and `hour` are combined into a single hourly `datetime` index.
- Wind speed outliers (above Tukey's upper fence of ≈ 4.4 m/s, found with `quartile_limits`; 161 hours) are **kept as-is**. Dropping them would leave gaps in the hourly series and break the lag features, and clipping them did not change model performance. SHAP later showed that these high-wind hours carry real signal (strong wind lowers demand).

## Key EDA Findings
- Bike rentals are right-skewed.
- Summer has the highest average demand; Winter has the lowest.
- Demand is highest around 6 PM (1,503 rentals/hour).
- Non-functioning days have 0 rentals.
- Temperature has the strongest weather correlation with rentals (r = 0.54).
- Dew point is highly correlated with temperature (r = 0.91).

## Time-Series Modeling
**Features** (`make_features`):
- Calendar: `hour`, `dayofweek`, `month`
- Lags: demand 1 h, 2 h, 24 h, and 168 h earlier
- Rolling means: past 24 h and 168 h (computed from past values only to avoid leakage)
- Weather/status covariates: temperature, humidity, wind, visibility, dew point, solar radiation, rainfall, snowfall, season, holiday, functioning day (categoricals one-hot encoded)

**Validation:** chronological split. The last 7 days (Nov 24–30, 2018; 168 hours) are the test set and the remaining 8,424 hours are for training. XGBoost hyperparameters were tuned with `TimeSeriesSplit` (5 folds, each validating on 4 weeks) + `GridSearchCV`. Best: `learning_rate=0.03`, `max_depth=6`, `n_estimators=400`; CV RMSE ≈ 147 (folds: 112–168).

An earlier 3-fold split gave a CV RMSE of ≈ 270, four times the test RMSE, because its first fold trained on winter only and could not extrapolate to spring demand. With 4-week folds every fold trains on at least Dec – early July. The remaining gap to the test RMSE (≈ 67) is because the test week has low demand (mean ≈ 597 bikes/hour vs. 680–990 in the validation folds).

**Results on the test week:**

| Model | MAE | RMSE | R² |
|---|---|---|---|
| Persistence (same as last hour) | 161.5 | 258.2 | 0.504 |
| Daily naive (same hour yesterday) | 167.6 | 292.3 | 0.364 |
| Seasonal naive (same hour last week) | 126.3 | 205.5 | 0.686 |
| Linear Regression | 130.9 | 198.4 | 0.707 |
| Random Forest | 53.5 | 76.1 | 0.957 |
| **XGBoost (tuned)** | **49.0** | **67.0** | **0.967** |

On the test week, tuned XGBoost cuts the MAE of the strongest baseline (seasonal naive) by about 61% and that of persistence by about 70%. Linear Regression barely beats the seasonal naive baseline.

**Backtest across the year:** the train/test procedure was repeated for the last week of every month (January – November), each time training on all earlier hours (`backtest_weeks` in `my_modules/backtesting.py`).

| Model | Average MAE (± std) over 11 weeks | Average R² |
|---|---|---|
| Persistence (same as last hour) | 189.7 (± 77.4) | 0.65 |
| Daily naive (same hour yesterday) | 294.1 (± 226.6) | 0.17 |
| Seasonal naive (same hour last week) | 305.6 (± 207.0) | 0.04 |
| **XGBoost (tuned)** | **86.8 (± 41.7)** | **0.91** |

XGBoost beat all three baselines in every one of the 11 weeks and cut the MAE of persistence (the strongest baseline over the year) by about 54%. Errors grow with demand (average MAE: winter ≈ 37, autumn ≈ 73, summer ≈ 105, spring ≈ 116). The Nov 24–30 test week is the third-easiest of the 11 weeks, so a realistic year-round error is ≈ 87 bikes/hour (RMSE ≈ 136).

**Are the inputs available at forecast time?** Calendar, holiday, operating status, lags and rolling means are all known before the predicted hour. The **weather of the predicted hour is not**: the model uses measured weather, which assumes a perfect weather forecast. Retraining the tuned model with weather that is always available gave these average backtest MAEs:

| Weather input | Average MAE over 11 weeks |
|---|---|
| Weather of the predicted hour (deployed model) | 86.8 |
| Last hour's weather (`make_features(df, weather_lag=1)`) | 89.6 (+3%) |
| No weather | 91.1 (+5%) |

Most of the accuracy comes from inputs that are always available. In live use, the weather fields should be filled from a short-range weather forecast, or from the last measured hour if no forecast is available.

Temperature and dew point were **not** combined with PCA: doing so without leakage during cross-validation would require a scikit-learn `Pipeline` (so the PCA is re-fit inside each fold), and tree models handle the correlated pair well.

**SHAP interpretation (XGBoost):**
- `lag_1` (previous hour's demand) is by far the most important feature, followed by `lag_2`, `solar_radiation`, `hour`, `lag_168`, and `lag_24`.
- `hour` captures the commuting rush (7–8 AM and 5–6 PM boost the forecast; 9–10 AM pulls it down after the morning peak).
- Temperatures below ~15 °C lower demand and warmer temperatures raise it, with the benefit shrinking above 30 °C. Rainfall, high humidity, and strong wind (above ~4 m/s) reduce demand.

**Figures:** running the notebook saves the report figures to `figures/`:

| File | Shows |
|---|---|
| `fig1_forecast_vs_actual.png` | Forecast vs. actual demand, test week |
| `fig2_shap_beeswarm.png` | SHAP impact of each feature |
| `fig3_hour_effect.png` | Effect of hour of day |
| `fig4_temperature_effect.png` | Effect of temperature |
| `fig5_wind_effect.png` | Effect of wind speed |
| `fig6_backtest_mae.png` | Backtest error per month, XGBoost vs. the three baselines |

## Deployment

The tuned XGBoost model is deployed as a **FastAPI** web service, and a **Streamlit** web app lets users get individual and batch predictions from it.

```
User (browser) ──▶ Streamlit app (streamlit_app/app.py)
                        │  HTTP requests (JSON)
                        ▼
                   FastAPI service (main.py) ──▶ notebooks/model.pkl (tuned XGBoost)
```

The Streamlit app never loads the model itself. It sends the inputs to the API and displays the predictions that come back.

### FastAPI service (`main.py`)
At startup, it loads `notebooks/model.pkl` and `notebooks/features.pkl`. Every request is validated with Pydantic and converted into the model's 23 columns, with the same one-hot encoding as the notebook.

| Endpoint | Input | Output |
|---|---|---|
| `GET /health` | – | `{"status", "model_loaded", "model_type"}` |
| `POST /predict` | one hour: `hour`, `dayofweek`, `month`, lags, rolling means, weather, `season`, `holiday`, `functioning_day` | `{"predicted_rentals": int}` |
| `POST /batch_predict` | a list of those objects | `{"predictions": [{"index", "predicted_rentals"}]}` |

Interactive API documentation is generated automatically at `http://127.0.0.1:8000/docs`.

### Streamlit app (`streamlit_app/`)
- **Sidebar:** shows whether the app is connected to the API and which model is loaded.
- **Single prediction:** choose a date and hour, then enter the weather forecast for that hour and the recent demand (rentals 1 h, 2 h, 24 h and 168 h before, plus the 24 h and 168 h averages). The app calculates `dayofweek`, `month` and `season` from the date and calls `/predict`.
- **Batch prediction:** upload a CSV, or tick the box to use `data/sample_history.csv`. Two layouts are accepted:
  1. **Hourly history** (snake_case columns like the cleaned dataset). The app calculates the lag and rolling-mean features with the notebook's own `make_features` function. The first 168 hours only serve as history, so they aren't predicted.
  2. **Ready-made API input** (like `data/sample_api_input.csv`) with every API field already filled in.
  
  The app sends all rows to `/batch_predict`, then shows MAE/RMSE and an actual-vs-predicted chart when real counts are included. The results can be downloaded as a CSV.

### How to run
You need **two terminals** (in JupyterLab: File → New → Terminal), both in the repo root folder with the Conda environment active.

**Terminal 1: start the API (start this one first)**
```bash
conda activate bike_dataset_packages_cap3764-seoul-bike
cd path/to/CAP_3764_2026_Fall_Team_5
python -m uvicorn main:app --reload --port 8000
```
Wait for `Application startup complete`. Check it at `http://127.0.0.1:8000/health`, which should show `"model_loaded": true`.

**Terminal 2: start the Streamlit app**
```bash
conda activate bike_dataset_packages_cap3764-seoul-bike
cd path/to/CAP_3764_2026_Fall_Team_5
streamlit run streamlit_app/app.py
```
The app opens at `http://localhost:8501`. Keep both terminals running while you use it, and press **Ctrl + C** in each to stop.

**Try it**
1. The sidebar should show **API connected · model: XGBRegressor**.
2. **Single prediction:** keep the defaults and click **Predict**.
3. **Batch prediction:** tick **Or use the sample file** and click **Run batch prediction**. The app predicts the 168 hours of the test week (Nov 24–30, 2018) and reports the error against the real counts.

If the sample files are missing, run `notebooks/03_create_sample_data.ipynb` once to create them.

### Troubleshooting
| Problem | Fix |
|---|---|
| `ModuleNotFoundError: No module named 'fastapi'` (or `streamlit`) | The terminal is in the `(base)` environment. Run `conda activate bike_dataset_packages_cap3764-seoul-bike` in **each** terminal. |
| `[Errno 48] Address already in use` | An old API is still running on port 8000. Stop it with Ctrl + C in its terminal, or run `lsof -ti :8000 \| xargs kill`. |
| Sidebar says "Can't reach the API" | Start the API (Terminal 1) first, then refresh the app. |
| `NameError: name 'null' is not defined` | A `.py` file was saved as a notebook. Recreate it with File → New → Text File and paste the code again. |
| "No such file or directory: data/sample_history.csv" | Run `notebooks/03_create_sample_data.ipynb`. |

## Limitations
- The test week (Nov 24–30) is one of the easiest weeks of the year, so its metrics are optimistic. The backtest gives a more realistic year-round error of ≈ 87 bikes/hour, with larger errors in busy spring and summer weeks.
- The deployed model uses the weather measured during the predicted hour, so it assumes a perfect weather forecast. In live use the weather inputs must come from a forecast; replacing them with last hour's weather raised the backtest error by about 3%.
- The hyperparameters were tuned on data up to Nov 23 and reused in the backtest of earlier weeks, which may make the backtest slightly optimistic.
- Lag features use the previous hour's demand, so the models forecast one hour ahead.
- The data covers one year in one city, so each season and holiday appears only once.

## Next Steps
1. Connect the weather inputs to a live weather-forecast service.
2. Explore multi-step (e.g., 24-hour-ahead) forecasting.
3. Host the API and the Streamlit app online so they can be used without running anything locally.

## Data Source
[Seoul Bike Sharing Demand — UCI Machine Learning Repository](https://archive.ics.uci.edu/dataset/560/seoul+bike+sharing+demand)
