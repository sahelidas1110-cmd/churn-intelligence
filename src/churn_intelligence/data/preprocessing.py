from pathlib import Path

import pandas as pd
from sklearn.model_selection import train_test_split


def load_and_clean_data(data_path: str | Path) -> pd.DataFrame:
    """
    Load the Telco Customer Churn dataset and perform initial cleaning.

    Args:
        data_path: Path to the raw CSV dataset.

    Returns:
        A cleaned DataFrame with TotalCharges converted to numeric.
    """
    df = pd.read_csv(data_path)

    df_clean = df.copy()

    df_clean["TotalCharges"] = pd.to_numeric(
        df_clean["TotalCharges"].str.strip(),
        errors="coerce",
    )

    df_clean["TotalCharges"] = df_clean["TotalCharges"].fillna(0)

    return df_clean


def prepare_features_target(
    df: pd.DataFrame,
    target_column: str = "Churn",
    id_column: str = "customerID",
) -> tuple[pd.DataFrame, pd.Series]:
    """
    Separate predictor features and target variable.

    Args:
        df: Cleaned customer dataset.
        target_column: Name of the target column.
        id_column: Name of the customer identifier column.

    Returns:
        A tuple containing X (features) and y (target).
    """
    X = df.drop(columns=[target_column, id_column]).copy()

    y = df[target_column].map({"No": 0, "Yes": 1})

    X["SeniorCitizen"] = X["SeniorCitizen"].astype(str)

    return X, y


def split_data(
    X: pd.DataFrame,
    y: pd.Series,
    test_size: float = 0.20,
    random_state: int = 42,
):
    """
    Split features and target into stratified training and testing sets.
    """
    return train_test_split(
        X,
        y,
        test_size=test_size,
        random_state=random_state,
        stratify=y,
    )
