# File: DataEDA.py
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import redis
import pyarrow as pa
from airflow.utils.task_group import TaskGroup
from airflow.operators.python import PythonOperator
from io import BytesIO

def load_preprocessed_data(split='train'):
    """Load a split (train/val/test) from Redis and convert back to pandas."""
    redis_conn = redis.Redis(host="localhost", port=6379)  # adjust host if needed
    data_bytes = redis_conn.get(f"DataPreprocessed_{split}")
    if not data_bytes:
        raise ValueError(f"No data found in Redis for split {split}")
    buf = pa.BufferReader(data_bytes)
    table = pa.ipc.RecordBatchStreamReader(buf).read_all()
    df = table.to_pandas()
    print(f"Loaded {split} split from Redis. Shape: {df.shape}")
    return df

def perform_eda():
    """Perform EDA on the train split and save plots to .png files."""
    df = load_preprocessed_data(split='train')  # EDA typically on train

    target_col = 'Cover_Type'  # Adjust if target column is different
    print("\nData Info:")
    print(df.info())

    print("\nMissing Values:")
    print(df.isnull().sum())

    print("\nSummary Statistics:")
    print(df.describe())

    # Create directory for plots
    import os
    if not os.path.exists('/home/covertype/Covertype/airflow/dags/eda_plots'):
        os.makedirs('/home/covertype/Covertype/airflow/dags/eda_plots')

    # Class distribution
    plt.figure(figsize=(8,6))
    sns.countplot(x=target_col, data=df, palette='viridis')
    plt.title('Class Distribution (Forest Cover Types)')
    plt.xlabel('Forest Cover Type')
    plt.ylabel('Count')
    plt.savefig('/home/covertype/Covertype/airflow/dags/eda_plots/class_distribution.png', dpi=300)
    plt.close()

    # Numeric features distributions
    numeric_features = df.select_dtypes(include=['int64','float64']).columns.tolist()
    numeric_features = [col for col in numeric_features if col != target_col]

    for col in numeric_features:
        plt.figure(figsize=(8,6))
        sns.histplot(df[col], bins=50, kde=True, color='steelblue')
        plt.title(f'{col} Distribution')
        plt.xlabel(col)
        plt.ylabel('Frequency')
        plt.savefig(f'/home/covertype/Covertype/airflow/dags/eda_plots/{col}_distribution.png', dpi=300)
        plt.close()

    # Correlation heatmap
    plt.figure(figsize=(15,12))
    corr = df[numeric_features + [target_col]].corr()
    sns.heatmap(corr, cmap='coolwarm', annot=False)
    plt.title('Feature Correlation Heatmap')
    plt.savefig('/home/covertype/Covertype/airflow/dags/eda_plots/correlation_heatmap.png', dpi=300)
    plt.close()

    print("EDA complete. Plots saved to /home/covertype/Covertype/airflow/dags/eda_plots")

    return "EDA done"

class DataEDAGroup:
    def __init__(self, parent_dag):
        self.parent_dag = parent_dag

    def build(self):
        with TaskGroup("data_eda", tooltip="EDA pipeline") as tg:
            eda = PythonOperator(
                task_id="perform_eda",
                python_callable=perform_eda
            )
        return tg
