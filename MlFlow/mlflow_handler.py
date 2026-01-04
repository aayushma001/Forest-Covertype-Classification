import os
import io
import pandas as pd
import numpy as np
import mlflow
import mlflow.pyfunc
import mlflow.keras
from mlflow.models.signature import infer_signature

# MLflow config (can override with env vars)
MLFLOW_TRACKING_URI = os.getenv("MLFLOW_TRACKING_URI", "http://localhost:5000")
EXPERIMENT_NAME = os.getenv("MLFLOW_EXPERIMENT_NAME", "Covertype_Classification_Experiment")
REGISTERED_MODEL_NAME = os.getenv("REGISTERED_MODEL_NAME", "CovertypeKerasModel")

# Use the same feature order you use in FastAPI & training
FEATURE_ORDER = [
    "Elevation", "Aspect", "Slope", "Horizontal_Distance_To_Hydrology",
    "Vertical_Distance_To_Hydrology", "Horizontal_Distance_To_Roadways",
    "Hillshade_9am", "Hillshade_Noon", "Hillshade_3pm",
    "Horizontal_Distance_To_Fire_Points", "Soil_Type12", "Soil_Type16",
    "Soil_Type18", "Soil_Type20", "Soil_Type23", "Soil_Type24",
    "Soil_Type29", "Soil_Type30", "Soil_Type", "Wilderness_Area4"
]

def init_mlflow():
    mlflow.set_tracking_uri(MLFLOW_TRACKING_URI)
    mlflow.set_experiment(EXPERIMENT_NAME)

def dataframe_for_features(X_numpy):
    """Create pandas DataFrame with correct feature names from numpy array."""
    return pd.DataFrame(X_numpy, columns=FEATURE_ORDER)

def log_and_register_keras_model(keras_model, X_example_df, artifact_path="model", register_name=REGISTERED_MODEL_NAME):
    """
    Log a keras model under the currently active mlflow.run and optionally register it.
    X_example_df: pandas.DataFrame with FEATURE_ORDER columns (used for signature & input_example).
    Returns model_uri.
    Precondition: mlflow.start_run() is already active (caller opens the run).
    """
    # try to infer signature
    try:
        example_pred = keras_model.predict(X_example_df.values[:1])
        signature = infer_signature(X_example_df, example_pred)
    except Exception:
        signature = None

    mlflow.keras.log_model(
        keras_model,
        artifact_path=artifact_path,
        signature=signature,
        input_example=X_example_df.head(3)
    )
    run_id = mlflow.active_run().info.run_id
    model_uri = f"runs:/{run_id}/{artifact_path}"

    if register_name:
        mlflow.register_model(model_uri=model_uri, name=register_name)

    return model_uri

def publish_saved_h5_model_to_mlflow(h5_path, X_example_df, register=True):
    """
    Load local H5 file, start a run, evaluate signature, log and optionally register.
    Returns run_id and model_uri.
    """
    init_mlflow()
    with mlflow.start_run() as run:
        # load keras
        import tensorflow as tf
        model = tf.keras.models.load_model(h5_path)
        signature = None
        try:
            pred = model.predict(X_example_df.values[:1])
            signature = infer_signature(X_example_df, pred)
        except Exception:
            signature = None

        mlflow.keras.log_model(model, artifact_path="model", signature=signature, input_example=X_example_df.head(3))
        run_id = run.info.run_id
        model_uri = f"runs:/{run_id}/model"
        if register:
            mlflow.register_model(model_uri=model_uri, name=REGISTERED_MODEL_NAME)
        return run_id, model_uri

def load_model_from_mlflow_uri(model_uri):
    """
    Loads a pyfunc model from MLflow. pyfunc expects DataFrame inputs with proper column names.
    Example model_uri: "runs:/<run_id>/model" or "models:/CovertypeKerasModel/Production"
    """
    init_mlflow()
    return mlflow.pyfunc.load_model(model_uri)

def log_api_prediction_to_mlflow(input_dict: dict, prediction: dict, run_name="API_Prediction"):
    """
    Log a single API prediction as a short MLflow run. This makes API traffic visible in MLflow UI.
    input_dict: raw features as dict (keys must be FEATURE_ORDER or superset)
    prediction: dictionary with predicted_class, confidence, optionally probabilities
    """
    init_mlflow()
    with mlflow.start_run(run_name=run_name) as run:
        # log input params
        # Log only the features present in FEATURE_ORDER in the same order
        inputs_to_log = {k: float(input_dict.get(k, np.nan)) for k in FEATURE_ORDER}
        mlflow.log_params(inputs_to_log)
        # log prediction as metrics/params
        mlflow.log_param("predicted_class", str(prediction.get("predicted_class")))
        if "confidence" in prediction:
            try:
                mlflow.log_metric("confidence", float(prediction.get("confidence")))
            except Exception:
                pass
        # optional: log raw probabilities as artifact json
        if "probabilities" in prediction:
            import json
            from scipy.special import softmax
            probs = np.array(prediction["probabilities"], dtype=float)
            if probs.ndim > 1:
                probs = probs[0]
            probs = softmax(probs)
            probs_rounded = np.round(probs, 2).tolist()
            mlflow.log_text(json.dumps(probs_rounded), "probabilities.json")
            
        return run.info.run_id

