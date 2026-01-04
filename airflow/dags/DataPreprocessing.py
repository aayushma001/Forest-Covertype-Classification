import pandas as pd
from sqlalchemy import create_engine
from sklearn.model_selection import train_test_split
import pyarrow as pa
import redis
from airflow.utils.task_group import TaskGroup
from airflow.operators.python import PythonOperator
def load_data():
    print(" Connecting to MySQL...")
    engine = create_engine(
        "mysql+pymysql://covertype:Cover%40123@localhost:3306/cover_db",
        connect_args={"connect_timeout": 5}
    )
    print("MySQL engine created, querying now...")
    df = pd.read_sql("SELECT * FROM covertype LIMIT 1000", con=engine)
    print(" Data extracted:", df.shape)
    return df

def clean_data(df):
    df = df.drop_duplicates().dropna(subset=["Cover_Type"])
    df = df.fillna(df.mean(numeric_only=True))
    print("Data cleaned (duplicates removed, missing Cover_Type dropped, numeric imputed).")
    return df

def split_data(df):
    X = df.drop(columns=["Cover_Type"])
    y = df["Cover_Type"]
    X_trainval, X_test, y_trainval, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )
    X_train, X_val, y_train, y_val = train_test_split(
        X_trainval, y_trainval, test_size=0.125, random_state=42, stratify=y_trainval
    )
    splits = {
        "train": pd.concat([X_train, y_train], axis=1),
        "val": pd.concat([X_val, y_val], axis=1),
        "test": pd.concat([X_test, y_test], axis=1),
    }
    print("Data split into train/val/test sets.")
    return splits

def serialize_splits(splits):
    serialized_data = {}
    for split, dframe in splits.items():
        table = pa.Table.from_pandas(dframe)
        sink = pa.BufferOutputStream()
        with pa.ipc.RecordBatchStreamWriter(sink, table.schema) as writer:
            writer.write_table(table)
        buf = sink.getvalue()
        serialized_data[split] = buf.to_pybytes()
    print("Data serialized with PyArrow (RecordBatchStreamWriter).")
    return serialized_data


def store_in_redis(serialized_data):
    redis_conn = redis.Redis(host="RedisPreprocessed", port=6379,
    socket_connect_timeout=5, socket_timeout=5
)
    for split, data in serialized_data.items():
        redis_conn.set(f"DataPreprocessed_{split}", data)
    print("Preprocessed data stored in Redis successfully.")
def step1_preprocess():
    df = load_data()
    df = clean_data(df)
    splits = split_data(df)

    redis_conn = redis.Redis(host="localhost", port=6379)
    for split, df_split in splits.items():
        table = pa.Table.from_pandas(df_split)
        sink = pa.BufferOutputStream()
        with pa.ipc.RecordBatchStreamWriter(sink, table.schema) as writer:
            writer.write_table(table)
        redis_conn.set(f"DataPreprocessed_{split}", sink.getvalue().to_pybytes())

    print("All splits stored in Redis in PyArrow format")
    return "done"
def step2_serialize():
    redis_conn = redis.Redis(host="localhost", port=6379)
    
    for split in ["train", "val", "test"]:
        # Get the JSON stored in Redis
        raw_json = redis_conn.get(f"Split_{split}")
        if raw_json:
            json_str = raw_json.decode('utf-8')            
            df = pd.read_json(json_str)            
            table = pa.Table.from_pandas(df)
            sink = pa.BufferOutputStream()
            with pa.ipc.RecordBatchStreamWriter(sink, table.schema) as writer:
                writer.write_table(table)
            buf = sink.getvalue()
            
            # Store PyArrow bytes in Redis
            redis_conn.set(f"DataPreprocessed_{split}", buf.to_pybytes())
    
    print("Serialized splits stored in Redis")
    return "done"

def step3_store_redis():
    redis_conn = redis.Redis(host="localhost", port=6379)
    keys = [k.decode('utf-8') for k in redis_conn.keys("DataPreprocessed_*")]
    print("Confirmed stored keys:", keys)
    return None 


class DataPreprocessingGroup:
    def __init__(self, parent_dag):
        self.parent_dag = parent_dag

    def build(self):
        with TaskGroup("data_preprocessing", tooltip="Preprocessing pipeline") as tg:
            preprocess = PythonOperator(
                task_id="preprocess",
                python_callable=step1_preprocess
            )
            serialize = PythonOperator(
                task_id="serialize",
                python_callable=step2_serialize
            )
            store = PythonOperator(
                task_id="store_redis",
                python_callable=step3_store_redis
            )

            preprocess >> serialize >> store
        return tg

