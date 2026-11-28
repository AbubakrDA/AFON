"""
Dataset Loader and Downloader for Pima Indians Diabetes Dataset.
Supports OpenML (ID: 37), direct public URL fallback, and local cache.
"""

import os
import sys
import logging
from pathlib import Path
import pandas as pd
import requests

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger(__name__)

EXPECTED_FEATURES = [
    "Pregnancies",
    "Glucose",
    "BloodPressure",
    "SkinThickness",
    "Insulin",
    "BMI",
    "DiabetesPedigreeFunction",
    "Age",
]
EXPECTED_TARGET = "Outcome"
EXPECTED_ROWS = 768
EXPECTED_COLS = 9

# Zero values in these columns represent missing physiological measurements in Pima.
# Pregnancies=0 is a valid physiological count (nulliparous) and is NOT treated as missing.
ZERO_AS_MISSING = [
    "Glucose",
    "BloodPressure",
    "SkinThickness",
    "Insulin",
    "BMI",
]

FALLBACK_URLS = [
    "https://raw.githubusercontent.com/npradaschnor/Pima-Indians-Diabetes-Dataset/master/diabetes.csv",
    "https://raw.githubusercontent.com/jbrownlee/Datasets/master/pima-indians-diabetes.csv",
]


def verify_dataset(df: pd.DataFrame) -> pd.DataFrame:
    """
    Verifies that the dataset matches expected dimensions, column names, and types.
    Normalizes column names if necessary (e.g., lowercase or alternate target names).
    """
    logger.info(f"Verifying dataset shape: {df.shape}")
    
    # Handle unnamed/headerless columns if from jbrownlee repo
    if list(df.columns) == list(range(9)):
        logger.info("Dataset loaded without headers. Assigning standard column names.")
        df.columns = EXPECTED_FEATURES + [EXPECTED_TARGET]

    # Normalize column names: strip spaces
    df.columns = [c.strip() for c in df.columns]

    # Map possible alternative target names
    rename_map = {}
    for col in df.columns:
        if col.lower() in ["outcome", "class", "target", "diabetes"]:
            rename_map[col] = EXPECTED_TARGET
        elif col.lower() in ["pregnancies", "pregnant", "preg"]:
            rename_map[col] = "Pregnancies"
        elif col.lower() in ["glucose", "plas", "gluc"]:
            rename_map[col] = "Glucose"
        elif col.lower() in ["bloodpressure", "pres", "bp"]:
            rename_map[col] = "BloodPressure"
        elif col.lower() in ["skinthickness", "skin", "triceps"]:
            rename_map[col] = "SkinThickness"
        elif col.lower() in ["insulin", "insu"]:
            rename_map[col] = "Insulin"
        elif col.lower() in ["bmi", "mass"]:
            rename_map[col] = "BMI"
        elif col.lower() in ["diabetespedigreefunction", "pedi", "dpf"]:
            rename_map[col] = "DiabetesPedigreeFunction"
        elif col.lower() in ["age"]:
            rename_map[col] = "Age"
            
    df = df.rename(columns=rename_map)

    # Validate columns
    missing_cols = set(EXPECTED_FEATURES + [EXPECTED_TARGET]) - set(df.columns)
    if missing_cols:
        raise ValueError(f"Dataset is missing expected columns: {missing_cols}. Found: {list(df.columns)}")

    # Ensure correct column ordering
    df = df[EXPECTED_FEATURES + [EXPECTED_TARGET]]

    # Ensure target values are binary 0 and 1
    # Handle string targets like 'tested_positive'/'tested_negative' or '1'/'0'
    if df[EXPECTED_TARGET].dtype == object or str(df[EXPECTED_TARGET].dtype) == "category":
        unique_vals = set(df[EXPECTED_TARGET].unique())
        if unique_vals.issubset({"tested_positive", "tested_negative"}):
            df[EXPECTED_TARGET] = df[EXPECTED_TARGET].map({"tested_negative": 0, "tested_positive": 1})
        elif unique_vals.issubset({"1", "0", 1, 0}):
            df[EXPECTED_TARGET] = df[EXPECTED_TARGET].astype(int)
        elif unique_vals.issubset({"positive", "negative"}):
            df[EXPECTED_TARGET] = df[EXPECTED_TARGET].map({"negative": 0, "positive": 1})
        else:
            raise ValueError(f"Unexpected target values in {EXPECTED_TARGET}: {unique_vals}")

    df[EXPECTED_TARGET] = df[EXPECTED_TARGET].astype(int)

    # Cast features to float64
    for col in EXPECTED_FEATURES:
        df[col] = pd.to_numeric(df[col], errors="coerce")

    if len(df) != EXPECTED_ROWS:
        logger.warning(f"Row count is {len(df)}, expected {EXPECTED_ROWS}.")
    else:
        logger.info(f"Row count verified: {len(df)} samples.")

    target_counts = df[EXPECTED_TARGET].value_counts().to_dict()
    logger.info(f"Target distribution verified: {target_counts}")
    return df


def download_dataset(save_path: str = "data/raw/pima_indians_diabetes.csv", force: bool = False) -> pd.DataFrame:
    """
    Downloads the Pima Indians Diabetes Dataset from OpenML or verified URLs.
    Saves to the specified raw data path.
    """
    save_path = Path(save_path)
    if save_path.exists() and not force:
        logger.info(f"Dataset already exists at {save_path}. Loading from disk.")
        df = pd.read_csv(save_path)
        verified_df = verify_dataset(df)
        if list(df.columns) != list(verified_df.columns):
            verified_df.to_csv(save_path, index=False)
        return verified_df

    save_path.parent.mkdir(parents=True, exist_ok=True)
    df = None

    # Method 1: Try OpenML via sklearn
    try:
        logger.info("Attempting download via sklearn.datasets.fetch_openml (ID: 37)...")
        from sklearn.datasets import fetch_openml
        bunch = fetch_openml(data_id=37, as_frame=True, parser="auto")
        df = bunch.frame
        logger.info("Successfully fetched from OpenML.")
    except Exception as e:
        logger.warning(f"OpenML download failed: {e}. Trying fallback URLs...")

    # Method 2: Try public fallback URLs
    if df is None:
        for url in FALLBACK_URLS:
            try:
                logger.info(f"Attempting download from {url}...")
                resp = requests.get(url, timeout=15)
                if resp.status_code == 200:
                    from io import StringIO
                    content = resp.text
                    # Check if headers present
                    if "Pregnancies" in content or "Glucose" in content:
                        df = pd.read_csv(StringIO(content))
                    else:
                        df = pd.read_csv(StringIO(content), header=None)
                    logger.info("Successfully downloaded from public URL.")
                    break
            except Exception as e:
                logger.warning(f"Failed to fetch from {url}: {e}")

    if df is None:
        raise RuntimeError(
            "All download attempts failed. Check internet connection or place "
            f"the raw dataset at {save_path}."
        )

    # Verify and clean structure
    df = verify_dataset(df)

    # Save to disk
    df.to_csv(save_path, index=False)
    logger.info(f"Raw dataset saved successfully to {save_path}")
    return df


def load_raw_dataset(path: str = "data/raw/pima_indians_diabetes.csv") -> pd.DataFrame:
    """Loads and verifies the raw dataset."""
    return download_dataset(save_path=path, force=False)


if __name__ == "__main__":
    df = download_dataset()
    print("Dataset loaded successfully:")
    print(df.head())
    print("Shape:", df.shape)
    print("Class distribution:\n", df["Outcome"].value_counts())

