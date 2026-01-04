from fastapi import FastAPI
from pydantic import BaseModel
from fastapi.responses import HTMLResponse
import numpy as np
import tensorflow as tf
import os
import sys
import mlflow
import mlflow.sklearn
sys.path.append(os.path.abspath(".."))
from MlFlow.mlflow_handler import log_api_prediction_to_mlflow



MODEL_PATH = "/home/covertype/Covertype/airflow/dags/Models/best_nn_model.h5"
try:
    model = tf.keras.models.load_model(MODEL_PATH)
except Exception as e:
    raise RuntimeError(f"Failed to load model from {MODEL_PATH}: {e}")

# Cover type mapping (USFS dataset labels: 1–7)
COVER_TYPE_NAMES = {
    0: "Spruce/Fir",
    1: "Lodgepole Pine",
    2: "Ponderosa Pine",
    3: "Cottonwood/Willow",
    4: "Aspen",
    5: "Douglas-fir",
    6: "Krummholz"
}
FEATURE_ORDER = [
    "Elevation", "Aspect", "Slope", "Horizontal_Distance_To_Hydrology",
    "Vertical_Distance_To_Hydrology", "Horizontal_Distance_To_Roadways",
    "Hillshade_9am", "Hillshade_Noon", "Hillshade_3pm",
    "Horizontal_Distance_To_Fire_Points", "Soil_Type12", "Soil_Type16",
    "Soil_Type18", "Soil_Type20", "Soil_Type23", "Soil_Type24",
    "Soil_Type29", "Soil_Type30", "Soil_Type", "Wilderness_Area4"
]
# Initialize MLflow tracking URI and experiment once at startup
mlflow.set_tracking_uri("http://localhost:5000")  # or your MLflow URI
mlflow.set_experiment("Covertype_Classification_Experiment")

# ================= Input Schema =================
class CovertypeRequest(BaseModel):
    Elevation: float  # Elevation in meters
    Aspect: float  # Azimuth (degrees 0-360)
    Slope: float  # Slope in degrees
    Horizontal_Distance_To_Hydrology: float  # Distance to water (m)
    Vertical_Distance_To_Hydrology: float  # Vertical distance to water (m)
    Horizontal_Distance_To_Roadways: float  # Distance to road (m)
    Hillshade_9am: float  # Sunlight at 9am (0-255)
    Hillshade_Noon: float  # Sunlight at noon (0-255)
    Hillshade_3pm: float  # Sunlight at 3pm (0-255)
    Horizontal_Distance_To_Fire_Points: float  # Distance to fire ignition (m)
    Wilderness_Area4 : float  # 1 if Wilderness_Area4, else 0
    Soil_Type12: float  # 1 if Soil_Type12, else 0
    Soil_Type16: float  # 1 if Soil_Type16, else 0
    Soil_Type18: float  # 1 if Soil_Type18, else 0
    Soil_Type20: float  # 1 if Soil_Type20, else 0
    Soil_Type23: float  # 1 if Soil_Type23, else 0
    Soil_Type24: float  # 1 if Soil_Type24, else 0
    Soil_Type29: float  # 1 if Soil_Type29, else 0
    Soil_Type30: float  # 1 if Soil_Type30, else 0
    Soil_Type: float = 0  # Optional numerical ID


# ================= FastAPI App =================
app = FastAPI(title="Covertype Classifier API")

@app.get("/", response_class=HTMLResponse)
def serve_root():
    with open("templates/main_page.html", "r", encoding="utf-8") as f:
        return f.read()
@app.post("/predict")
def predict_cover_type(data: CovertypeRequest):
    try:
        features = np.array([data.dict()[f] for f in FEATURE_ORDER]).reshape(1, -1)
        prediction = model.predict(features)
        predicted_class_idx = int(np.argmax(prediction, axis=1)[0])
        predicted_class_name = COVER_TYPE_NAMES.get(predicted_class_idx, "Unknown")
        confidence_percentage = 100 * np.max(prediction)
        response = {
            "predicted_class_index": predicted_class_idx,
            "predicted_class_name": predicted_class_name,
            "prediction_percentage": f"{confidence_percentage:.2f}%",
            "class_probabilities": prediction.tolist(),
            "result": "ok"
        }

        # ---- Add MLflow logging here ----
        log_api_prediction_to_mlflow(
            input_dict=data.dict(),
            prediction={
                "predicted_class": predicted_class_idx,
                "predicted_class_name": predicted_class_name,
                "confidence": confidence_percentage,
                "probabilities": prediction.tolist()
            }
        )

        return response
    except Exception as e:
        return {"error": str(e)}