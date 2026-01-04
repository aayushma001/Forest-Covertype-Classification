import joblib
import numpy as np
import pandas as pd
from tensorflow.keras.models import load_model
from sklearn.metrics import accuracy_score
import redis, pyarrow as pa

MODEL_PATH = "/home/covertype/Covertype/airflow/dags/Models/best_nn_model.h5"
SCALER_PATH = "/home/covertype/Covertype/airflow/dags/Models/scaler.pkl"

# Load model + scaler
model = load_model(MODEL_PATH)
scaler = joblib.load(SCALER_PATH)

# Load validation split directly from Redis
r = redis.Redis(host="localhost", port=6381, decode_responses=False)
raw = r.get("DataSelected_val")
reader = pa.RecordBatchStreamReader(pa.py_buffer(raw))
val_df = reader.read_pandas()

X_val = scaler.transform(val_df.drop(columns=["Cover_Type"]))
y_val = val_df["Cover_Type"].values

# Adjust labels (if trained on 0..6)
y_val_adj = y_val - 1

preds = model.predict(X_val).argmax(axis=1)
acc = accuracy_score(y_val_adj, preds)

print(f"Validation Accuracy (NN, Redis data) = {acc:.3f}")