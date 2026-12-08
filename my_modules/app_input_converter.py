# import pandas as pd.
# import joblib

# FEATURES = joblib.load("features.pkl")

# # The translation step: InputData -> the exact columns the model trained on
# def to_model_row(data: InputData) -> pd.DataFrame:
#     row = data.model_dump()   # turns the Pydantic object into a normal dict

#     # pull out the text values (removes them from the dict)
#     season = row.pop("season")
#     holiday = row.pop("holiday")
#     functioning_day = row.pop("functioning_day")

#     # add the 0/1 columns, same as get_dummies did in the notebook
#     for s in ["Autumn", "Spring", "Summer", "Winter"]:
#         row[f"season_{s}"] = int(season == s)
#     row["holiday_No Holiday"] = int(holiday == "No Holiday")
#     row["functioning_day_Yes"] = int(functioning_day == "Yes")

#     # 1-row DataFrame, columns forced into the training order
#     return pd.DataFrame([row])[FEATURES]