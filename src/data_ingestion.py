import pandas as pd
from sklearn.model_selection import train_test_split
import yaml
import os
import logging

# Ensure logs directory exists
os.makedirs("logs", exist_ok=True)

# Logging configuration
logger = logging.getLogger('data_ingestion')
logger.setLevel('DEBUG')

console_handler = logging.StreamHandler()
console_handler.setLevel('DEBUG')

log_file_path = os.path.join("logs", 'data_ingestion.log')
file_handler = logging.FileHandler(log_file_path)
file_handler.setLevel('DEBUG')

formatter = logging.Formatter('%(asctime)s - %(name)s - %(levelname)s - %(message)s')
console_handler.setFormatter(formatter)
file_handler.setFormatter(formatter)

logger.addHandler(console_handler)
logger.addHandler(file_handler)

def load_data():
    logger.info("Loading parameters...")
    with open("params.yaml", "r") as f:
        params = yaml.safe_load(f)

    raw_path = params["data"]["raw_file"]
    logger.info(f"Reading data from {raw_path}")
    df = pd.read_csv(raw_path)

    test_size = params["data"]["test_size"]
    random_state = params["base"]["random_state"]

    logger.info("Splitting data into train and test sets...")
    train, test = train_test_split(df, test_size=test_size, random_state=random_state)

    interim_dir = params["data"]["interim_dir"]
    os.makedirs(interim_dir, exist_ok=True)
    
    train_path = os.path.join(interim_dir, "train.csv")
    test_path = os.path.join(interim_dir, "test.csv")
    
    train.to_csv(train_path, index=False)
    test.to_csv(test_path, index=False)
    
    logger.info(f"Data split and saved to {interim_dir}")

if __name__ == "__main__":
    load_data()
