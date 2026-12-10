import pandas as pd

def load_seoul_bike_data(file_path):

    """
    Load the SeoulBikeData.csv dataset from a CSV file.

    The file is read with the cp949 encoding (standard Windows Korean),
    the "Date" column is converted to datetime (day first), and every
    column is renamed to snake_case. This also replaces the Korean
    degree symbol in the temperature column names.

    Parameters
    ----------
    file_path : str or pathlib.Path
        Path to the CSV file.

    Returns
    -------
    pandas.DataFrame
        The dataset with a datetime "date" column and snake_case
        column names (e.g. "rented_bike_count", "temperature_c").
    """

    df = pd.read_csv(file_path, encoding="cp949")

    df["Date"] = pd.to_datetime(df["Date"], dayfirst=True)

    df = df.rename(columns={
        "Date": "date",
        "Rented Bike Count": "rented_bike_count",
        "Hour": "hour",
        "Temperature(캜)": "temperature_c",
        "Humidity(%)": "humidity",
        "Wind speed (m/s)": "wind_speed",
        "Visibility (10m)": "visibility",
        "Dew point temperature(캜)": "dew_point_temperature_c",
        "Solar Radiation (MJ/m2)": "solar_radiation",
        "Rainfall(mm)": "rainfall",
        "Snowfall (cm)": "snowfall",
        "Seasons": "season",
        "Holiday": "holiday",
        "Functioning Day": "functioning_day"
    })

    return df