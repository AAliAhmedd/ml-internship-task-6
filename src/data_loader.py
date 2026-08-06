from sklearn.datasets import fetch_california_housing
import pandas as pd


def load_data():
    """
    Load the California Housing dataset and return it as a DataFrame.
    """

    housing = fetch_california_housing(as_frame=True)

    df = housing.frame

    return df