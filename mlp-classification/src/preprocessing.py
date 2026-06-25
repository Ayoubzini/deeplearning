import pickle
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from torch.utils.data import DataLoader, TensorDataset

from src.utils import (
    DEFAULT_BATCH_SIZE,
    DEFAULT_TEST_SIZE,
    DEFAULT_VAL_SIZE,
    PROJECT_ROOT,
    RANDOM_STATE,
)


def split_data(
    X: pd.DataFrame,
    y: pd.Series,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Split train / validation / test (stratifie)."""
    X_train, X_temp, y_train, y_temp = train_test_split(
        X, y, test_size=DEFAULT_TEST_SIZE + DEFAULT_VAL_SIZE,
        random_state=RANDOM_STATE, stratify=y,
    )
    val_ratio = DEFAULT_VAL_SIZE / (DEFAULT_TEST_SIZE + DEFAULT_VAL_SIZE)
    X_val, X_test, y_val, y_test = train_test_split(
        X_temp, y_temp, test_size=1 - val_ratio,
        random_state=RANDOM_STATE, stratify=y_temp,
    )
    return (
        X_train.values, y_train.values,
        X_val.values, y_val.values,
        X_test.values, y_test.values,
    )


def fit_scaler(X_train: np.ndarray) -> StandardScaler:
    scaler = StandardScaler()
    scaler.fit(X_train)
    path = PROJECT_ROOT / "outputs" / "models" / "scaler.pkl"
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "wb") as f:
        pickle.dump(scaler, f)
    return scaler


def create_dataloaders(
    X_train: np.ndarray,
    y_train: np.ndarray,
    X_val: np.ndarray,
    y_val: np.ndarray,
    X_test: np.ndarray,
    y_test: np.ndarray,
    batch_size: int = DEFAULT_BATCH_SIZE,
) -> tuple[DataLoader, DataLoader, DataLoader, StandardScaler]:
    scaler = fit_scaler(X_train)
    X_train_s = scaler.transform(X_train)
    X_val_s = scaler.transform(X_val)
    X_test_s = scaler.transform(X_test)

    def _loader(X: np.ndarray, y: np.ndarray, shuffle: bool) -> DataLoader:
        X_t = torch.tensor(X, dtype=torch.float32)
        y_t = torch.tensor(y, dtype=torch.long)
        return DataLoader(TensorDataset(X_t, y_t), batch_size=batch_size, shuffle=shuffle)

    return (
        _loader(X_train_s, y_train, True),
        _loader(X_val_s, y_val, False),
        _loader(X_test_s, y_test, False),
        scaler,
    )
