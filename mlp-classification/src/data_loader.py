import pandas as pd
from sklearn.datasets import load_breast_cancer

TARGET_NAME = "target"


def load_breast_cancer_data() -> tuple[pd.DataFrame, pd.Series]:
    """Charge le dataset Breast Cancer Wisconsin (classification binaire)."""
    data = load_breast_cancer(as_frame=True)
    df = data.frame
    X = df.drop(columns=[TARGET_NAME])
    y = df[TARGET_NAME]
    return X, y
