import sys
import os
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..")))
from airflow import DAG
from airflow.utils.task_group import TaskGroup
from airflow.operators.python import PythonOperator
from datetime import datetime
from airflow.operators.trigger_dagrun import TriggerDagRunOperator
import pandas as pd
from sqlalchemy import create_engine
import redis
from DataPreprocessing import DataPreprocessingGroup
from Eda import DataEDAGroup
from FeatureEngineering import DataFeatureEngineeringGroup
from FeatureSelection import DataFeatureSelectionGroup
from ModelTraining import ModelTrainingGroup
from GreatExpectations.GreatExpec_Validation import run_covtype_ge_validation

def validate_csv():
    df = pd.read_csv("/home/covertype/Covertype/airflow/dags/Dataset/covtype.csv", header=0)
    if df.empty:
        raise ValueError("CSV is empty")
    print(f"CSV loaded successfully with {len(df)} rows.")
    engine = create_engine("mysql+pymysql://covertype:Cover%40123@localhost:3306/cover_db")
    try:
        result = engine.execute("SELECT COUNT(*) FROM covertype").fetchone()
        print(f"Row count in covertype table: {result[0]}")
    except Exception as e:
        print("Table 'covertype' not found yet or DB check failed. (This is normal before ingestion.)")
        print(f"Error: {e}")
def ingest_to_db():
    engine = create_engine("mysql+pymysql://covertype:Cover%40123@localhost:3306/cover_db")
    chunksize = 10000  # Adjust as needed
    for chunk in pd.read_csv("/home/covertype/Covertype/airflow/dags/Dataset/covtype.csv", header=0, chunksize=chunksize):
        chunk.to_sql("covertype", con=engine, if_exists="append", index=False)
def validate_Greatexpectations():
    result = run_covtype_ge_validation("/home/covertype/Covertype/airflow/dags/Dataset/covtype.csv")
    print(result)
class DataIngestionGroup:
    def __init__(self, parent_dag: DAG):
        self.parent_dag = parent_dag

    def build(self):
        with TaskGroup("data_ingestion", tooltip="CSV → DB pipeline") as tg:
            validate_csv_task = PythonOperator(
                task_id="validate_csv",
                python_callable=validate_csv
            )
            ingest_to_db_task = PythonOperator(
                task_id="ingest_to_db",
                python_callable=ingest_to_db
            )
            validate_greatexpectation_task = PythonOperator(
                task_id="validate_greatexpectations",
                python_callable=validate_Greatexpectations
            )
            validate_csv_task >> ingest_to_db_task >> validate_greatexpectation_task
        return tg

with DAG(
    dag_id="Covertype_Ingestion",
    start_date=datetime(2023, 1, 1),
    schedule_interval=None,
    catchup=False,
) as dag:
    ingestion = DataIngestionGroup(dag).build()
    preprocessing = DataPreprocessingGroup(dag).build()
    eda = DataEDAGroup(dag).build()
    feature_engineering = DataFeatureEngineeringGroup(dag).build()
    feature_selection = DataFeatureSelectionGroup(dag).build()
    Model_training = ModelTrainingGroup(dag).build()
    ingestion >> preprocessing >> eda >> feature_engineering >> feature_selection >> Model_training
