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
│   ├── feature_engineering.py         # time-series feature builder (lags, rolling means, calendar)
│   └── app_features.py                # turns hourly history into API input rows (used by the app)
├── notebooks/
│   ├── 01_eda.ipynb                   # cleaning and exploratory data analysis
│   ├── 02_time_series_modeling.ipynb  # time-series forecasting + SHAP; saves model.pkl and features.pkl
│   ├── 03_create_sample_data.ipynb    # creates the two sample CSVs for the app's batch demo
│   ├── model.pkl                      # saved tuned XGBoost model
│   └── features.pkl                   # the model's 23 input columns, in training order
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
The environment includes the modeling libraries (`scikit-learn`, `xgboost`, `shap`) and the deployment libraries (`fastapi`, `uvicorn`, `pydantic`, `streamlit`, `requests`). If you created the environment earlier, update it with `conda env update -f bike_dataset_packages_cap3764-seoul-bike.yml --prune`.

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

**Validation:** chronological split. The last 7 days (Nov 24–30, 2018; 168 hours) are the test set and the remaining 8,424 hours are for training. XGBoost hyperparameters were tuned with `TimeSeriesSplit` (3 folds) + `GridSearchCV`. Best: `learning_rate=0.03`, `max_depth=6`, `n_estimators=400`.

**Results on the test week:**

| Model | MAE | RMSE | R² |
|---|---|---|---|
| Seasonal naive (same hour last week) | 126.3 | 205.5 | 0.686 |
| Linear Regression | 130.9 | 198.4 | 0.707 |
| Random Forest | 53.5 | 76.1 | 0.957 |
| **XGBoost (tuned)** | **49.0** | **67.0** | **0.967** |

Tuned XGBoost cuts the naive baseline's MAE by about 61%, while Linear Regression barely beats the baseline.

Temperature and dew point were **not** combined with PCA: doing so without leakage during cross-validation would require a scikit-learn `Pipeline` (so the PCA is re-fit inside each fold), and tree models handle the correlated pair well.

**SHAP interpretation (XGBoost):**
- `lag_1` (previous hour's demand) is by far the most important feature, followed by `lag_2`, `solar_radiation`, `hour`, `lag_168`, and `lag_24`.
- `hour` captures the commuting rush (7–8 AM and 5–6 PM boost the forecast; 9–10 AM pulls it down after the morning peak).
- Temperatures below ~15 °C lower demand and warmer temperatures raise it, with the benefit shrinking above 30 °C. Rainfall, high humidity, and strong wind (above ~4 m/s) reduce demand.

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
- **Single prediction:** choose a date and hour, then enter the weather and recent demand (rentals 1 h, 2 h, 24 h and 168 h before, plus the 24 h and 168 h averages). The app calculates `dayofweek`, `month` and `season` from the date and calls `/predict`.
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
- The test set is a single week in late autumn. Other seasons may behave differently.
- The CV RMSE used for tuning (≈ 270) is about 4× the test RMSE (≈ 67): the first time-series fold trains on winter only and must forecast much higher spring demand, which tree models cannot extrapolate to, and the test week has unusually low demand. The test score is likely optimistic for busier seasons.
- Lag features use the previous hour's demand, so the models forecast one hour ahead.

## Next Steps
1. Evaluate with rolling-origin backtesting across all seasons.
2. Explore multi-step (e.g., 24-hour-ahead) forecasting.
3. Host the API and the Streamlit app online so they can be used without running anything locally.

## Data Source
[Seoul Bike Sharing Demand — UCI Machine Learning Repository](https://archive.ics.uci.edu/dataset/560/seoul+bike+sharing+demand)
