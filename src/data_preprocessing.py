import pandas as pd
from sklearn.preprocessing import StandardScaler
import yaml
import os
import joblib
import logging

# Ensure logs directory exists
os.makedirs("logs", exist_ok=True)

# Logging configuration
logger = logging.getLogger('data_preprocessing')
logger.setLevel('DEBUG')

console_handler = logging.StreamHandler()
console_handler.setLevel('DEBUG')

log_file_path = os.path.join("logs", 'data_preprocessing.log')
file_handler = logging.FileHandler(log_file_path)
file_handler.setLevel('DEBUG')

formatter = logging.Formatter('%(asctime)s - %(name)s - %(levelname)s - %(message)s')
console_handler.setFormatter(formatter)
file_handler.setFormatter(formatter)

logger.addHandler(console_handler)
logger.addHandler(file_handler)

def preprocess_data():
    logger.info("Loading parameters...")
    with open("params.yaml", "r") as f:
        params = yaml.safe_load(f)

    interim_dir = params["data"]["interim_dir"]
    logger.info(f"Reading data from {interim_dir}")
    train = pd.read_csv(os.path.join(interim_dir, "train.csv"))
    test = pd.read_csv(os.path.join(interim_dir, "test.csv"))

    # Select numerical features for scaling
    num_features = params["schema"]["numerical_features"]
    
    logger.info(f"Scaling numerical features: {num_features}...")
    scaler = StandardScaler()
    train[num_features] = scaler.fit_transform(train[num_features])
    test[num_features] = scaler.transform(test[num_features])

    processed_dir = params["data"]["processed_dir"]
    os.makedirs(processed_dir, exist_ok=True)
    
    train.to_csv(os.path.join(processed_dir, "train_processed.csv"), index=False)
    test.to_csv(os.path.join(processed_dir, "test_processed.csv"), index=False)
    
    # Save scaler just in case
    os.makedirs("models", exist_ok=True)
    joblib.dump(scaler, "models/scaler.pkl")

    logger.info(f"Data processed and saved to {processed_dir}")

if __name__ == "__main__":
    preprocess_data()
