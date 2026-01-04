import pandas as pd
import numpy as np
import redis
import pyarrow as pa
import joblib
import mlflow
from tensorflow.keras.models import load_model as load_keras_model
from evidently.report import Report
from evidently.metric_preset import DataDriftPreset, ClassificationPreset
from evidently import ColumnMapping

# ---------------- CONFIG ----------------
REDIS_HOST = "localhost"
REDIS_PORTS = {
    "DataSelected_train": 6381,         # Feature-selected data
    "DataPreprocessed_test": 6379       # Preprocessed data
}
TARGET_COL = "Cover_Type"

FEATURE_ORDER = [
    "Elevation", "Aspect", "Slope", "Horizontal_Distance_To_Hydrology",
    "Vertical_Distance_To_Hydrology", "Horizontal_Distance_To_Roadways",
    "Hillshade_9am", "Hillshade_Noon", "Hillshade_3pm",
    "Horizontal_Distance_To_Fire_Points", "Soil_Type12", "Soil_Type16",
    "Soil_Type18", "Soil_Type20", "Soil_Type23", "Soil_Type24",
    "Soil_Type29", "Soil_Type30", "Soil_Type", "Wilderness_Area4"
]

# ---------------- REDIS LOADER ----------------
def load_df_from_redis(key: str, port: int) -> pd.DataFrame:
    r = redis.Redis(host=REDIS_HOST, port=port, decode_responses=False)
    raw = r.get(key)
    if raw is None:
        raise ValueError(f"Key '{key}' not found in Redis on port {port}.")
    reader = pa.RecordBatchStreamReader(pa.py_buffer(raw))
    return reader.read_pandas()

# ---------------- MODEL LOADERS ----------------
def load_model_from_pickle(path: str):
    return load_keras_model(path)

def load_scaler(path: str):
    return joblib.load(path)

model = load_model_from_pickle("/home/covertype/Covertype/airflow/dags/Models/best_nn_model.h5")
scaler = load_scaler("/home/covertype/Covertype/airflow/dags/Models/scaler.pkl")

# ---------------- MONITORING FUNCTION ----------------
def generate_reports():
    # 1. Load datasets from correct Redis ports
    df_ref = load_df_from_redis("DataSelected_train", port=REDIS_PORTS["DataSelected_train"])
    df_cur = load_df_from_redis("DataPreprocessed_test", port=REDIS_PORTS["DataPreprocessed_test"])

    # 2. All possible features from training
    all_features = FEATURE_ORDER.copy()

    # 3. Fill any missing features with 0
    for df in [df_ref, df_cur]:
        for col in all_features:
            if col not in df.columns:
                df[col] = 0  # Fill missing columns with 0
        df = df[all_features + [TARGET_COL]]  # Align column order

    # 4. Feature columns
    feature_cols = all_features

    # 5. Align with scaler
    def align_with_scaler(df):
        X = df[feature_cols].values
        expected = scaler.n_features_in_
        if X.shape[1] < expected:
            pad = expected - X.shape[1]
            X = np.pad(X, ((0, 0), (0, pad)), mode="constant")
        elif X.shape[1] > expected:
            X = X[:, :expected]
        return X

    x_ref = scaler.transform(align_with_scaler(df_ref))
    x_cur = scaler.transform(align_with_scaler(df_cur))

    # 6. Predictions
    df_ref["prediction"] = model.predict(x_ref).argmax(axis=1)
    df_cur["prediction"] = model.predict(x_cur).argmax(axis=1)

    # 7. Map labels: 1-7 → 0-6
    label_mapping = {i: i - 1 for i in range(1, 8)}
    df_ref[TARGET_COL] = df_ref[TARGET_COL].map(label_mapping).astype(int)
    df_cur[TARGET_COL] = df_cur[TARGET_COL].map(label_mapping).astype(int)

    df_ref["prediction"] = df_ref["prediction"].astype(int)
    df_cur["prediction"] = df_cur["prediction"].astype(int)

    # 8. Column Mapping
    column_mapping = ColumnMapping(
        target=TARGET_COL,
        prediction="prediction",
        numerical_features=[f for f in feature_cols if "Soil_Type" not in f and "Wilderness" not in f],
        categorical_features=[f for f in feature_cols if "Soil_Type" in f or "Wilderness" in f],
    )

    # 9. Reports
    drift = Report(metrics=[DataDriftPreset()])
    drift.run(reference_data=df_ref, current_data=df_cur, column_mapping=column_mapping)
    drift.save_html("classification_drift_report.html")

    perf = Report(metrics=[ClassificationPreset()])
    perf.run(reference_data=df_ref, current_data=df_cur, column_mapping=column_mapping)
    perf.save_html("classification_performance_report.html")

    combined = Report(metrics=[DataDriftPreset(), ClassificationPreset()])
    combined.run(reference_data=df_ref, current_data=df_cur, column_mapping=column_mapping)
    combined.save_html("classification_dashboard.html")

    print("✅ All reports generated successfully.")

# ---------------- MAIN ----------------
if __name__ == "__main__":
    generate_reports()
