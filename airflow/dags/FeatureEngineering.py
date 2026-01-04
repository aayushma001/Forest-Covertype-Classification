# File: DataFeatureEngineering.py
import pandas as pd
import redis
import pyarrow as pa
from airflow.utils.task_group import TaskGroup
from airflow.operators.python import PythonOperator
import numpy as np


# ---------------------------
# Load Preprocessed Data
# ---------------------------
def load_preprocessed_data(split='train'):
    redis_conn = redis.Redis(host="localhost", port=6379)  # adjust if in Docker
    data_bytes = redis_conn.get(f"DataPreprocessed_{split}")
    if not data_bytes:
        raise ValueError(f"No data found in Redis for split {split}")
    buf = pa.BufferReader(data_bytes)
    table = pa.ipc.RecordBatchStreamReader(buf).read_all()
    df = table.to_pandas()
    print(f"Loaded {split} split from Redis. Shape: {df.shape}")
    return df


def feature_engineering(split='train'):
    """Perform feature engineering on a split."""
    df = load_preprocessed_data(split=split)

    # Collapse one-hot encoded columns
    wilderness_cols = [c for c in df.columns if c.startswith('Wilderness_Area')]
    soil_cols = [c for c in df.columns if c.startswith('Soil_Type')]

    if wilderness_cols:
        df['Wilderness_Area'] = df[wilderness_cols].idxmax(axis=1)
    if soil_cols:
        df['Soil_Type'] = df[soil_cols].idxmax(axis=1)

    # New engineered features
    if all(x in df.columns for x in ['Horizontal_Distance_To_Hydrology',
                                     'Vertical_Distance_To_Hydrology']):
        df['Distance_To_Hydrology'] = np.sqrt(
            df['Horizontal_Distance_To_Hydrology']**2 +
            df['Vertical_Distance_To_Hydrology']**2
        )

    if 'Hillshade_9am' in df.columns and 'Hillshade_3pm' in df.columns:
        df['Hillshade_Diff'] = df['Hillshade_9am'] - df['Hillshade_3pm']

    print(f"Feature engineering complete for {split}. Shape: {df.shape}")
    return df


def store_engineered_features(split='train'):
    df = feature_engineering(split=split)

    # Convert to PyArrow table
    table = pa.Table.from_pandas(df)
    sink = pa.BufferOutputStream()
    with pa.ipc.RecordBatchStreamWriter(sink, table.schema) as writer:
        writer.write_table(table)

    # Store in Redis with a different key prefix
    redis_conn = redis.Redis(host="localhost", port=6380)
    redis_conn.set(f"DataEngineered_{split}", sink.getvalue().to_pybytes())
    print(f"✅ Stored engineered features in Redis: DataEngineered_{split}")
    return "done"


# ---------------------------
# Confirm Keys
# ---------------------------
def confirm_engineered_keys():
    redis_conn = redis.Redis(host="localhost", port=6380)
    keys = [k.decode("utf-8") for k in redis_conn.keys("DataEngineered_*")]
    print("Confirmed engineered keys:", keys)
    return None


# ---------------------------
# Airflow TaskGroup
# ---------------------------
class DataFeatureEngineeringGroup:
    def __init__(self, parent_dag):
        self.parent_dag = parent_dag

    def build(self):
        with TaskGroup("data_feature_engineering", tooltip="Feature engineering pipeline") as tg:
            fe_train = PythonOperator(
                task_id="feature_engineering_train",
                python_callable=store_engineered_features,
                op_kwargs={"split": "train"}
            )
            fe_val = PythonOperator(
                task_id="feature_engineering_val",
                python_callable=store_engineered_features,
                op_kwargs={"split": "val"}
            )
            fe_test = PythonOperator(
                task_id="feature_engineering_test",
                python_callable=store_engineered_features,
                op_kwargs={"split": "test"}
            )
            confirm_keys = PythonOperator(
                task_id="confirm_engineered_keys",
                python_callable=confirm_engineered_keys
            )

            # Run train → val/test → confirm
            fe_train >> [fe_val, fe_test] >> confirm_keys

        return tg
