# File: DataFeatureSelection.py

import pandas as pd
import numpy as np
import redis
import pyarrow as pa
from sklearn.feature_selection import VarianceThreshold
from airflow.utils.task_group import TaskGroup
from airflow.operators.python import PythonOperator


# ---------------------------
# Load Engineered Data
# ---------------------------
def load_engineered_data(split='train'):
    redis_conn = redis.Redis(host="localhost", port=6380)  
    data_bytes = redis_conn.get(f"DataEngineered_{split}")
    if not data_bytes:
        raise ValueError(f"No engineered data found in Redis for split '{split}'")
    buf = pa.BufferReader(data_bytes)
    table = pa.ipc.RecordBatchStreamReader(buf).read_all()
    df = table.to_pandas()
    print(f"Loaded engineered data for split '{split}' — Shape: {df.shape}")
    return df



def feature_selection(split='train'):
    df = load_engineered_data(split)

    print(f"Starting feature selection for '{split}'...")

    if "Cover_Type" in df.columns:
        y = df["Cover_Type"]
        X = df.drop(columns=["Cover_Type"])
    else:
        y = None
        X = df.copy()

    # Encode categorical string columns as numeric
    categorical_cols = ['Wilderness_Area', 'Soil_Type']
    for col in categorical_cols:
        if col in X.columns:
            X[col] = X[col].astype('category').cat.codes

    selector = VarianceThreshold(threshold=0.01)
    X_var = pd.DataFrame(selector.fit_transform(X), columns=X.columns[selector.get_support()])

    # Remove correlated features as before...
    corr_matrix = X_var.corr().abs()
    upper = corr_matrix.where(np.triu(np.ones(corr_matrix.shape), k=1).astype(bool))
    to_drop = [column for column in upper.columns if any(upper[column] > 0.95)]
    X_final = X_var.drop(columns=to_drop)

    if y is not None:
        df_selected = pd.concat([X_final, y.reset_index(drop=True)], axis=1)
    else:
        df_selected = X_final

    print(f"Feature selection complete for '{split}' — Final shape: {df_selected.shape}")
    return df_selected



def store_selected_features(split='train'):
    df_selected = feature_selection(split)

    table = pa.Table.from_pandas(df_selected)
    sink = pa.BufferOutputStream()
    with pa.ipc.RecordBatchStreamWriter(sink, table.schema) as writer:
        writer.write_table(table)

    redis_conn = redis.Redis(host="localhost", port=6381)  # FeatureSelection exposed port
    redis_conn.set(f"DataSelected_{split}", sink.getvalue().to_pybytes())

    print(f"Stored selected features in RedisFeatureSelection: DataSelected_{split}")
    return "done"



def confirm_selected_keys():
    redis_conn = redis.Redis(host="localhost", port=6381)  # FeatureSelection exposed port
    keys = [k.decode("utf-8") for k in redis_conn.keys("DataSelected_*")]
    print("🔑 Confirmed selected feature keys in RedisFeatureSelection:", keys)
    return None



class DataFeatureSelectionGroup:
    def __init__(self, parent_dag):
        self.parent_dag = parent_dag

    def build(self):
        with TaskGroup("data_feature_selection", tooltip="Feature selection pipeline") as tg:
            fs_train = PythonOperator(
                task_id="feature_selection_train",
                python_callable=store_selected_features,
                op_kwargs={"split": "train"}
            )
            fs_val = PythonOperator(
                task_id="feature_selection_val",
                python_callable=store_selected_features,
                op_kwargs={"split": "val"}
            )
            fs_test = PythonOperator(
                task_id="feature_selection_test",
                python_callable=store_selected_features,
                op_kwargs={"split": "test"}
            )
            confirm_keys = PythonOperator(
                task_id="confirm_selected_keys",
                python_callable=confirm_selected_keys
            )

            fs_train >> [fs_val, fs_test] >> confirm_keys

        return tg
