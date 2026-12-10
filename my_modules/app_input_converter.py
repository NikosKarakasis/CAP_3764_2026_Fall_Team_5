from pathlib import Path
from typing import Literal

import joblib
import pandas as pd
from pydantic import BaseModel, Field

# Resolve paths relative to this file so it works from any working directory.
# This file is in repo_root/my_modules/, the artifacts are in repo_root/notebooks/.
ARTIFACTS_DIR = Path(__file__).resolve().parent.parent / "notebooks"
FEATURES = joblib.load(ARTIFACTS_DIR / "features.pkl")


# Input schema for a single observation (defines JSON fields needed to make predictions,
# which FastAPI uses to validate incoming requests)
class InputData(BaseModel):
    hour: int = Field(ge=0, le=23)
    dayofweek: int = Field(ge=0, le=6)    # 0 = Monday
    month: int = Field(ge=1, le=12)
    lag_1: float
    lag_2: float
    lag_24: float
    lag_168: float
    roll_mean_24: float
    roll_mean_168: float
    temperature_c: float
    humidity: float
    wind_speed: float
    visibility: float
    dew_point_temperature_c: float
    solar_radiation: float
    rainfall: float
    snowfall: float
    season: Literal["Winter", "Spring", "Summer", "Autumn"]
    holiday: Literal["Holiday", "No Holiday"]
    functioning_day: Literal["Yes", "No"]


# The translation step: InputData -> the exact columns the model trained on
def to_model_row(data: InputData) -> pd.DataFrame:
    row = data.model_dump()   # turns the Pydantic object into a normal dict

    # pull out the text values (removes them from the dict)
    season = row.pop("season")
    holiday = row.pop("holiday")
    functioning_day = row.pop("functioning_day")

    # add the 0/1 columns, same as get_dummies did in the notebook
    for s in ["Autumn", "Spring", "Summer", "Winter"]:
        row[f"season_{s}"] = int(season == s)
    row["holiday_No Holiday"] = int(holiday == "No Holiday")
    row["functioning_day_Yes"] = int(functioning_day == "Yes")

    # 1-row DataFrame, columns forced into the training order
    return pd.DataFrame([row])[FEATURES]
