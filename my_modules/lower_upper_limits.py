import pandas as pd

def quartile_limits(df):

    """
    Compute Tukey's fences (outlier limits) for numeric data.

    Uses the first and third quartiles (Q1, Q3) and the
    interquartile range IQR = Q3 - Q1:
    lower = Q1 - 1.5 * IQR, upper = Q3 + 1.5 * IQR.
    The data itself is not changed; use the limits to find,
    remove or clip outliers.

    Parameters
    ----------
    df : pandas.Series or pandas.DataFrame
        Numeric column(s), e.g. df["wind_speed"].

    Returns
    -------
    tuple
        (lower_limit, upper_limit): floats for a Series,
        or Series with one value per column for a DataFrame.
    """

    Q1 = df.quantile(0.25)
    Q3 = df.quantile(0.75)
    IQR = Q3 - Q1
    lower_limit = Q1 - 1.5 * IQR
    upper_limit = Q3 + 1.5 * IQR
    return lower_limit, upper_limit