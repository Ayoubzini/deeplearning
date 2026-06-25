import pickle
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from torch.utils.data import DataLoader, TensorDataset

from src.utils import DEFAULT_BATCH_SIZE, DEFAULT_TEST_SIZE, PROJECT_ROOT, RANDOM_STATE


def train_test_split_data(
    X: pd.DataFrame,
    y: pd.Series,
    test_size: float = DEFAULT_TEST_SIZE,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.Series, pd.Series]:
    """Sépare les données en ensembles d'entraînement et de test."""
    return train_test_split(
        X, y, test_size=test_size, random_state=RANDOM_STATE
    )


def fit_and_save_scaler(
    X_train: pd.DataFrame,
    path: Path | None = None,
) -> StandardScaler:
    """Ajuste un StandardScaler sur le train et le sauvegarde."""
    scaler = StandardScaler()
    scaler.fit(X_train)
    save_path = path or PROJECT_ROOT / "outputs" / "models" / "scaler.pkl"
    save_path.parent.mkdir(parents=True, exist_ok=True)
    with open(save_path, "wb") as f:
        pickle.dump(scaler, f)
    return scaler


def transform_features(
    scaler: StandardScaler,
    X_train: pd.DataFrame,
    X_test: pd.DataFrame,
) -> tuple[np.ndarray, np.ndarray]:
    """Standardise X_train et X_test avec le scaler déjà ajusté."""
    return scaler.transform(X_train), scaler.transform(X_test)


def create_dataloaders(
    X_train_scaled: np.ndarray,
    y_train: pd.Series,
    X_test_scaled: np.ndarray,
    y_test: pd.Series,
    batch_size: int = DEFAULT_BATCH_SIZE,
) -> tuple[DataLoader, DataLoader]:
    """Convertit les données en tenseurs float32 et crée les DataLoaders."""
    X_train_t = torch.tensor(X_train_scaled, dtype=torch.float32)
    y_train_t = torch.tensor(y_train.values, dtype=torch.float32).unsqueeze(1)
    X_test_t = torch.tensor(X_test_scaled, dtype=torch.float32)
    y_test_t = torch.tensor(y_test.values, dtype=torch.float32).unsqueeze(1)

    train_dataset = TensorDataset(X_train_t, y_train_t)
    test_dataset = TensorDataset(X_test_t, y_test_t)

    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)
    test_loader = DataLoader(test_dataset, batch_size=batch_size, shuffle=False)
    return train_loader, test_loader
