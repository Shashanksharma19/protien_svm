import pandas as pd
import numpy as np
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.model_selection import train_test_split

def load_dataset(filepath):
    """Load protein dataset from CSV file"""
    df = pd.read_csv(filepath)
    print(f"Dataset loaded: {df.shape[0]} rows, {df.shape[1]} columns")
    return df

def handle_missing_values(df):
    """
    Handle missing values:
    - Numeric columns: fill with mean
    - Categorical columns: fill with mode
    - Drop rows where >50% values are missing
    """
    # Drop rows with too many missing values
    threshold = len(df.columns) * 0.5
    df = df.dropna(thresh=threshold)

    for col in df.columns:
        if df[col].isnull().sum() > 0:
            if df[col].dtype in ['float64', 'int64']:
                df[col].fillna(df[col].mean(), inplace=True)
            else:
                df[col].fillna(df[col].mode()[0], inplace=True)

    print(f"Missing values handled. Shape: {df.shape}")
    return df

def remove_redundancy(df, subset_cols=None):
    """Remove duplicate/redundant rows"""
    before = len(df)
    df = df.drop_duplicates(subset=subset_cols)
    after = len(df)
    print(f"Removed {before - after} redundant rows")
    return df

def encode_labels(df, target_col):
    """Encode categorical target labels to integers"""
    le = LabelEncoder()
    df[target_col] = le.fit_transform(df[target_col].astype(str))
    print(f"Labels encoded: {list(le.classes_)}")
    return df, le

def select_features(df, target_col):
    """
    Feature selection:
    - Drop non-numeric and target columns
    - Return feature matrix X and target y
    """
    feature_cols = [c for c in df.columns
                    if c != target_col and df[c].dtype in ['float64', 'int64']]
    X = df[feature_cols].values
    y = df[target_col].values
    print(f"Features selected: {feature_cols}")
    return X, y, feature_cols

def scale_features(X_train, X_test):
    """Standardize features using StandardScaler"""
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)
    return X_train_scaled, X_test_scaled, scaler

def preprocess_pipeline(filepath, target_col):
    """
    Full preprocessing pipeline:
    Load → Handle missing → Remove redundancy → Encode → Split → Scale
    """
    df = load_dataset(filepath)
    df = handle_missing_values(df)
    df = remove_redundancy(df)
    df, label_encoder = encode_labels(df, target_col)
    X, y, feature_cols = select_features(df, target_col)

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )
    X_train, X_test, scaler = scale_features(X_train, X_test)

    print(f"Train: {X_train.shape} | Test: {X_test.shape}")
    return X_train, X_test, y_train, y_test, scaler, label_encoder, feature_cols
