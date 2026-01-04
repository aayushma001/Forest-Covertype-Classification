import os
import redis
import pyarrow as pa
import pandas as pd

# Directory where CSVs will be saved
SAVE_DIR = os.path.join(os.path.dirname(__file__), "/home/covertype/Covertype/Redis/RedisDataStorage")
os.makedirs(SAVE_DIR, exist_ok=True)

def check_and_save_redis_data(key="DataPreprocessed_train"):
    """
    Fetches serialized data from Redis, converts to Pandas DataFrame,
    prints info, and saves as a CSV in RedisData folder.
    """
    # Connect to Redis
    r = redis.Redis(host="127.0.0.1", port=6379)
    data_bytes = r.get(key)

    if data_bytes is None:
        print(f"[ERROR] No data found for key: {key}")
        return None

    # Deserialize Arrow table
    table = pa.ipc.deserialize_table(data_bytes)
    df = table.to_pandas()

    # Print info
    print(f"[INFO] Retrieved data for {key}, shape: {df.shape}")
    print(df.head())

    # Save as CSV
    filename = os.path.join(SAVE_DIR, f"{key}.csv")
    df.to_csv(filename, index=False)
    print(f"[INFO] Saved CSV to: {filename}")

    return df

if __name__ == "__main__":
    # Change keys as needed: "DataPreprocessed_train", "DataPreprocessed_val", etc.
    for split in ["DataPreprocessed_train", "DataPreprocessed_val", "DataPreprocessed_test"]:
        check_and_save_redis_data(split)