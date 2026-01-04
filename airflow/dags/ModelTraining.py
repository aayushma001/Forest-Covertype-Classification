# File: ModelTraining.py
import os
import io
import time
import logging
import joblib
import numpy as np
import pandas as pd
import redis
import pyarrow as pa
import mlflow
import mlflow.sklearn
import tensorflow as tf

from airflow.utils.task_group import TaskGroup
from airflow.operators.python import PythonOperator

from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.metrics import accuracy_score, classification_report

# ============== CONFIG ==============
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# Redis host/port — matches your preprocessing/feature selection code (localhost)
REDIS_FEATURE_HOST = "localhost"
REDIS_FEATURE_PORT = 6381

# Model storage Redis (we use same Redis instance so downstream tasks can access)
REDIS_MODEL_HOST = "localhost"
REDIS_MODEL_PORT = 6083

MODEL_DIR = "/home/covertype/Covertype/airflow/dags/Models"
BEST_MODEL_PATH = os.path.join(MODEL_DIR, "best_model.pkl")   # sklearn (joblib)
BEST_NN_PATH = os.path.join(MODEL_DIR, "best_nn_model.h5")    # keras h5
os.makedirs(MODEL_DIR, exist_ok=True)

MLFLOW_TRACKING_URI = "http://localhost:5000"
EXPERIMENT_NAME = "Covertype_Classification_Experiment"




# ============== REDIS HELPERS ==============
def get_redis_connection(host="RedisFeatureSelection", port=6381, retries=3, delay=5):
    """Establish connection to Redis with retry logic."""
    for attempt in range(retries):
        try:
            conn = redis.Redis(host=host, port=port, socket_connect_timeout=5, socket_timeout=5)
            if conn.ping():
                return conn
        except redis.RedisError as e:
            logger.warning(f"Redis connection failed on {host}:{port} (attempt {attempt + 1}/{retries}): {e}")
            time.sleep(delay)
    raise ConnectionError(f"Failed to connect to Redis on {host}:{port} after {retries} attempts.")


def load_feature_selected_data(split='train'):
    """
    Load feature-selected data from Redis (PyArrow RecordBatchStream bytes).
    Expects keys: DataSelected_train, DataSelected_val, DataSelected_test
    """
    redis_conn = get_redis_connection(REDIS_FEATURE_HOST, REDIS_FEATURE_PORT)
    key = f"DataSelected_{split}"
    data_bytes = redis_conn.get(key)
    if not data_bytes:
        raise ValueError(f"No data found in Redis for split '{split}' (key: {key})")
    buf = pa.BufferReader(data_bytes)
    table = pa.ipc.RecordBatchStreamReader(buf).read_all()
    df = table.to_pandas()
    logger.info(f"Loaded '{split}' split from Redis. Shape: {df.shape}")
    return df


# ============== Heuristic baseline ==============
class Heuristic:
    """A simple heuristic model that always predicts the most common class."""
    def __init__(self, y_series: pd.Series):
        self.most_common = int(y_series.value_counts().index[0])

    def predict(self, X):
        return np.full((len(X),), self.most_common, dtype=int)

    def evaluate(self, X, y):
        preds = self.predict(X)
        return accuracy_score(y, preds)


# ============== Neural-network helpers ==============
def build_nn_model(input_dim, num_nodes, dropout_prob, learning_rate, num_classes):
    model = tf.keras.Sequential([
        tf.keras.layers.Dense(num_nodes, activation='relu', input_shape=(input_dim,)),
        tf.keras.layers.Dropout(dropout_prob),
        tf.keras.layers.Dense(num_nodes, activation='relu'),
        tf.keras.layers.Dropout(dropout_prob),
        tf.keras.layers.Dense(num_classes, activation='softmax')
    ])
    model.compile(optimizer=tf.keras.optimizers.Adam(learning_rate),
                  loss='sparse_categorical_crossentropy',
                  metrics=['accuracy'])
    return model


def train_nn_and_tune(X_train, y_train, X_val, y_val, epochs=20, batch_size=128, search_space=None):
    """Manual NN hyperparameter sweep — returns best model, history and config."""
    if search_space is None:
        search_space = {
            'num_nodes': [32, 64],
            'dropout_prob': [0.0, 0.2],
            'learning_rate': [0.005, 0.001]
        }

    best_model = None
    best_history = None
    best_config = None
    best_val_loss = float('inf')

    input_dim = X_train.shape[1]
    num_classes = len(np.unique(y_train))

    for num_nodes in search_space['num_nodes']:
        for dropout_prob in search_space['dropout_prob']:
            for lr in search_space['learning_rate']:
                logger.info(f"NN training: nodes={num_nodes}, dropout={dropout_prob}, lr={lr}, epochs={epochs}")
                model = build_nn_model(input_dim, num_nodes, dropout_prob, lr, num_classes)
                history = model.fit(
                    X_train, y_train,
                    validation_data=(X_val, y_val),
                    epochs=epochs,
                    batch_size=batch_size,
                    verbose=0
                )
                val_loss = history.history['val_loss'][-1]
                val_acc = history.history['val_accuracy'][-1]
                logger.info(f"NN config -> val_loss={val_loss:.4f}, val_acc={val_acc:.4f}")

                if val_loss < best_val_loss:
                    best_val_loss = val_loss
                    best_model = model
                    best_history = history
                    best_config = {
                        'num_nodes': num_nodes,
                        'dropout_prob': dropout_prob,
                        'learning_rate': lr,
                        'val_loss': val_loss,
                        'val_acc': val_acc
                    }

    return best_model, best_history, best_config


# ============== Training & selection ==============
def train_and_select_best_model(**context):
    logger.info("Starting train_and_select_best_model")
    mlflow.set_tracking_uri(MLFLOW_TRACKING_URI)
    mlflow.set_experiment(EXPERIMENT_NAME)

    with mlflow.start_run(run_name="Airflow_Run") as run:
        # Load data
        train_df = load_feature_selected_data("train")
        val_df = load_feature_selected_data("val")

        if "Cover_Type" not in train_df.columns:
            raise ValueError("Train data must contain 'Cover_Type' column")

        X_train_df = train_df.drop(columns=["Cover_Type"])
        y_train = train_df["Cover_Type"].astype(int).reset_index(drop=True)

        X_val_df = val_df.drop(columns=["Cover_Type"])
        y_val = val_df["Cover_Type"].astype(int).reset_index(drop=True)

        label_mapping = {label: idx for idx, label in enumerate(sorted(y_train.unique()))}
        y_train_mapped = y_train.map(label_mapping).values
        y_val_mapped = y_val.map(label_mapping).values

        X_val_df = X_val_df.reindex(columns=X_train_df.columns, fill_value=0)

        scaler = StandardScaler().fit(X_train_df.values)
        X_train = scaler.transform(X_train_df.values)
        X_val = scaler.transform(X_val_df.values)

        # Save the scaler
        scaler_path = os.path.join(MODEL_DIR, "scaler.pkl")
        joblib.dump(scaler, scaler_path)
        logger.info(f"Saved StandardScaler to {scaler_path}")

        # Heuristic baseline
        heuristic_model = Heuristic(y_train)
        heuristic_acc = heuristic_model.evaluate(X_val, y_val)
        logger.info(f"Heuristic baseline validation accuracy: {heuristic_acc:.4f}")

        # Train classical models separately
        log_model = LogisticRegression(max_iter=1000, solver="lbfgs", multi_class="multinomial")
        dt_model = DecisionTreeClassifier(random_state=42)

        logger.info("Training Logistic Regression...")
        log_model.fit(X_train, y_train)
        log_acc = accuracy_score(y_val, log_model.predict(X_val))
        logger.info(f"Logistic Regression validation accuracy: {log_acc:.4f}")

        logger.info("Training Decision Tree...")
        dt_model.fit(X_train, y_train)
        dt_acc = accuracy_score(y_val, dt_model.predict(X_val))
        logger.info(f"Decision Tree validation accuracy: {dt_acc:.4f}")

        # Save both models regardless of best
        log_model_path = os.path.join(MODEL_DIR, "log_model.pkl")
        dt_model_path = os.path.join(MODEL_DIR, "dt_model.pkl")
        joblib.dump(log_model, log_model_path)
        joblib.dump(dt_model, dt_model_path)
        logger.info(f"Saved Logistic Regression to {log_model_path}")
        logger.info(f"Saved Decision Tree to {dt_model_path}")

        # Determine best classical model
        if log_acc >= dt_acc:
            best_classical = log_model
            best_classical_name = "LogisticRegression"
            best_classical_acc = log_acc
        else:
            best_classical = dt_model
            best_classical_name = "DecisionTree"
            best_classical_acc = dt_acc

        # Train NN
        nn_model, nn_history, nn_config = train_nn_and_tune(
            X_train, y_train_mapped, X_val, y_val_mapped,
            epochs=20, batch_size=128, search_space=None
        )

        nn_val_acc = None
        if nn_model is not None:
            eval_res = nn_model.evaluate(X_val, y_val_mapped, verbose=0)
            nn_val_loss, nn_val_acc = float(eval_res[0]), float(eval_res[1])
            logger.info(f"Best NN -> val_loss: {nn_val_loss:.4f}, val_acc: {nn_val_acc:.4f}")

            # Save NN to disk
            nn_model.save(BEST_NN_PATH)
            logger.info(f"Saved best NN model to {BEST_NN_PATH}")

        # Decide final best model by validation accuracy
        final_best_model = best_classical
        final_best_name = best_classical_name
        final_best_acc = best_classical_acc

        if nn_val_acc is not None and nn_val_acc > final_best_acc:
            logger.info("Neural network outperformed classical models on val set.")
            final_best_model = None
            final_best_name = "NeuralNetwork"
            final_best_acc = nn_val_acc
        else:
            # Save best classical model to disk as best_model.pkl
            joblib.dump(final_best_model, BEST_MODEL_PATH)
            logger.info(f"Saved best classical model to {BEST_MODEL_PATH}")

        # Persist model artifact + metadata to Redis
        try:
            redis_conn = get_redis_connection(REDIS_MODEL_HOST, REDIS_MODEL_PORT)
            mlflow_run_id = mlflow.active_run().info.run_id if mlflow.active_run() else None
            if mlflow_run_id:
                redis_conn.set("Best_Model_RunID", mlflow_run_id)
            redis_conn.set("Best_Model_Name", final_best_name or "Unknown")
            redis_conn.set("Best_Model_ValAcc", float(final_best_acc))

            # store binary
            if final_best_model is not None:
                buf = io.BytesIO()
                joblib.dump(final_best_model, buf)
                redis_conn.set("Best_Model_Binary", buf.getvalue())
                logger.info("Best classical model stored in Redis under key: Best_Model_Binary")
            else:
                # store NN h5 bytes
                if os.path.exists(BEST_NN_PATH):
                    with open(BEST_NN_PATH, "rb") as f:
                        redis_conn.set("Best_Model_Binary", f.read())
                    logger.info("Best NN model stored in Redis under key: Best_Model_Binary (HDF5 bytes)")
        except Exception as e:
            logger.error(f"Failed to save best model to Redis: {e}")
            raise

        
        # MLflow logging (inside the run context)
        mlflow.log_param("best_model_name", final_best_name)
        mlflow.log_metric("best_model_val_acc", final_best_acc)

        if final_best_model is not None:
            mlflow.sklearn.log_model(final_best_model, "model")
        elif os.path.exists(BEST_NN_PATH):
            mlflow.log_artifact(BEST_NN_PATH, artifact_path="nn_model")
        mlflow.set_tag("airflow.dag_id", context['dag'].dag_id)
        mlflow.set_tag("airflow.run_id", context['run_id'])
        logger.info("Model training & selection finished.")

# ============== Confirm model ==============
def confirm_model():
    """Confirm model exists locally & in Redis."""
    if os.path.exists(BEST_MODEL_PATH):
        logger.info(f"Best classical model confirmed at: {BEST_MODEL_PATH}")
    elif os.path.exists(BEST_NN_PATH):
        logger.info(f"Best NN model confirmed at: {BEST_NN_PATH}")
    else:
        logger.error("No best model found locally!")
        raise FileNotFoundError("No best model file found locally.")

    try:
        redis_conn = get_redis_connection(REDIS_MODEL_HOST, REDIS_MODEL_PORT)
        if redis_conn.exists("Best_Model_Binary"):
            logger.info("Best model binary exists in Redis.")
        else:
            logger.error("Best model binary not found in Redis!")
            raise FileNotFoundError("Best model not found in Redis.")
    except Exception as e:
        logger.error(f"Error confirming model in Redis: {e}")
        raise


# ============== Airflow TaskGroup ==============
class ModelTrainingGroup:
    def __init__(self, parent_dag):
        self.parent_dag = parent_dag

    def build(self):
        with TaskGroup("model_training", tooltip="Model training pipeline") as tg:
            train_task = PythonOperator(
                task_id="train_and_select_best_model",
                python_callable=train_and_select_best_model
            )
            confirm_task = PythonOperator(
                task_id="confirm_best_model",
                python_callable=confirm_model
            )
            train_task >> confirm_task
        return tg

