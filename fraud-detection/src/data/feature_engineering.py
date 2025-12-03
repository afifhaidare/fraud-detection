"""Feature engineering utilities adapted from your Colab notebook.
Modify the functions to match the exact features you implemented in your thesis.
"""
import pandas as pd
import numpy as np

def add_balance_diff(df: pd.DataFrame, before_col='balance_before', after_col='balance_after') -> pd.DataFrame:
    if before_col in df.columns and after_col in df.columns:
        df['balance_diff'] = df[after_col] - df[before_col]
    else:
        df['balance_diff'] = 0
    return df

def add_time_features(df: pd.DataFrame, time_col='transaction_time'):
    if time_col in df.columns:
        df['hour'] = pd.to_datetime(df[time_col]).dt.hour
        df['dayofweek'] = pd.to_datetime(df[time_col]).dt.dayofweek
    return df

def add_zero_balance_indicator(df: pd.DataFrame, balance_col='balance_after'):
    if balance_col in df.columns:
        df['zero_balance'] = (df[balance_col] == 0).astype(int)
    return df

def feature_pipeline(df: pd.DataFrame) -> pd.DataFrame:
    df = add_balance_diff(df)
    df = add_time_features(df)
    df = add_zero_balance_indicator(df)
    # Add more transformations used in your notebook here
    return df
