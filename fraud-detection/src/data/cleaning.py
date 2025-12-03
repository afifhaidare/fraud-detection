"""Data cleaning utilities adapted from your Colab notebook.
Auto-generated from Thesis_Codeblocks.ipynb.
"""
import pandas as pd
import numpy as np

def load_raw(path: str) -> pd.DataFrame:
    return pd.read_csv(path)

def basic_cleaning(df: pd.DataFrame) -> pd.DataFrame:
    """Apply basic cleaning steps. Customize further based on your notebook."""
    # Example steps (modify using your notebook's logic)
    # Drop fully empty columns
    df = df.loc[:, df.notna().any(axis=0)]
    # Strip column names
    df.columns = df.columns.str.strip()
    # Example: fill numeric NaNs with 0, object NaNs with 'unknown'
    num_cols = df.select_dtypes(include=['number']).columns
    obj_cols = df.select_dtypes(include=['object', 'category']).columns
    df[num_cols] = df[num_cols].fillna(0)
    df[obj_cols] = df[obj_cols].fillna('unknown')
    return df

def save_processed(df: pd.DataFrame, path: str):
    df.to_parquet(path, index=False)
