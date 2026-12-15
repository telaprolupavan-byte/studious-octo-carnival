
from pathlib import Path
import json

import numpy as np
import pandas as pd

from sklearn.datasets import load_breast_cancer
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler


RANDOM_SEED = 42


def load_dataset():
    """Load the Wisconsin Breast Cancer dataset."""
    dataset = load_breast_cancer(as_frame=True)

    X = dataset.data
    y = dataset.target

    return dataset, X, y


def explore_dataset(dataset, X, y):
    """Inspect dataset structure and quality."""

    df = X.copy()
    df["target"] = y

    print("\n--- DATASET OVERVIEW ---")
    print("Shape:", df.shape)
    print("Number of samples:", len(df))
    print("Number of features:", X.shape[1])

    print("\n--- FEATURE TYPES ---")
    print(X.dtypes.value_counts())

    print("\n--- MISSING VALUES ---")
    print(X.isnull().sum().sum())

    print("\n--- DUPLICATE ROWS ---")
    print(df.duplicated().sum())

    print("\n--- CLASS DISTRIBUTION ---")
    print(y.value_counts().sort_index())

    print("\n--- CLASS NAMES ---")
    print(dataset.target_names)

    print("\n--- FEATURE STATISTICS ---")
    print(X.describe().T.head(10))

    print("\n--- FIRST FIVE SAMPLES ---")
    print(df.head())


def prepare_data():
    """Split and scale data without leakage."""

    dataset, X, y = load_dataset()

    # Convert to NumPy arrays.
    X = X.to_numpy(dtype=np.float32)
    y = y.to_numpy(dtype=np.int64)

    # First split: 70% training, 30% temporary.
    X_train, X_temp, y_train, y_temp = train_test_split(
        X,
        y,
        test_size=0.30,
        random_state=RANDOM_SEED,
        stratify=y,
    )

    # Second split: divide temporary data equally.
    X_val, X_test, y_val, y_test = train_test_split(
        X_temp,
        y_temp,
        test_size=0.50,
        random_state=RANDOM_SEED,
        stratify=y_temp,
    )

    # Fit only on training data.
    scaler = StandardScaler()
    X_train = scaler.fit_transform(X_train)

    # Reuse training statistics for validation and test.
    X_val = scaler.transform(X_val)
    X_test = scaler.transform(X_test)

    # Keep data in float32 for PyTorch.
    X_train = X_train.astype(np.float32)
    X_val = X_val.astype(np.float32)
    X_test = X_test.astype(np.float32)

    return {
        "X_train": X_train,
        "X_val": X_val,
        "X_test": X_test,
        "y_train": y_train,
        "y_val": y_val,
        "y_test": y_test,
        "scaler": scaler,
        "feature_names": dataset.feature_names.tolist(),
        "target_names": dataset.target_names.tolist(),
    }


def save_dataset_summary(data):
    """Save reproducibility metadata."""

    summary = {
        "random_seed": RANDOM_SEED,
        "train_shape": list(data["X_train"].shape),
        "validation_shape": list(data["X_val"].shape),
        "test_shape": list(data["X_test"].shape),
        "feature_count": len(data["feature_names"]),
        "feature_names": data["feature_names"],
        "target_names": data["target_names"],
        "class_mapping": {
            "0": "malignant",
            "1": "benign",
        },
    }

    output_dir = Path("reports")
    output_dir.mkdir(exist_ok=True)

    with open(output_dir / "dataset_summary.json", "w") as file:
        json.dump(summary, file, indent=4)


if __name__ == "__main__":
    dataset, X, y = load_dataset()

    explore_dataset(dataset, X, y)

    prepared = prepare_data()

    save_dataset_summary(prepared)

    print("\n--- PREPARED DATASET ---")

    for name in ["X_train", "X_val", "X_test"]:
        print(f"{name}: {prepared[name].shape}")

    print("\nDataset preparation completed.")
