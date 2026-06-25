import pandas as pd
from sklearn.datasets import fetch_california_housing

FEATURE_NAMES = [
    "MedInc",
    "HouseAge",
    "AveRooms",
    "AveBedrms",
    "Population",
    "AveOccup",
    "Latitude",
    "Longitude",
]
TARGET_NAME = "MedHouseVal"


def load_california_housing() -> pd.DataFrame:
    """Charge le dataset California Housing dans un DataFrame pandas."""
    data = fetch_california_housing(as_frame=True)
    return data.frame


def split_features_target(df: pd.DataFrame) -> tuple[pd.DataFrame, pd.Series]:
    """Sépare les variables explicatives X et la cible y."""
    X = df[FEATURE_NAMES].copy()
    y = df[TARGET_NAME].copy()
    return X, y
