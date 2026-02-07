import pandas as pd
import yaml
import os
import logging

# Ensure logs directory exists
os.makedirs("logs", exist_ok=True)

# Logging configuration
logger = logging.getLogger('feature_engineering')
logger.setLevel('DEBUG')

console_handler = logging.StreamHandler()
console_handler.setLevel('DEBUG')

log_file_path = os.path.join("logs", 'feature_engineering.log')
file_handler = logging.FileHandler(log_file_path)
file_handler.setLevel('DEBUG')

formatter = logging.Formatter('%(asctime)s - %(name)s - %(levelname)s - %(message)s')
console_handler.setFormatter(formatter)
file_handler.setFormatter(formatter)

logger.addHandler(console_handler)
logger.addHandler(file_handler)

def feature_engineering():
    logger.info("Loading parameters...")
    with open("params.yaml", "r") as f:
        params = yaml.safe_load(f)

    processed_dir = params["data"]["processed_dir"]
    logger.info(f"Reading data from {processed_dir}")
    train = pd.read_csv(os.path.join(processed_dir, "train_processed.csv"))
    test = pd.read_csv(os.path.join(processed_dir, "test_processed.csv"))

    # Add interaction feature: AnnualIncome * TimeSpentOnWebsite
    logger.info("Adding interaction features...")
    if "AnnualIncome" in train.columns and "TimeSpentOnWebsite" in train.columns:
        train["Income_Time_Interaction"] = train["AnnualIncome"] * train["TimeSpentOnWebsite"]
        test["Income_Time_Interaction"] = test["AnnualIncome"] * test["TimeSpentOnWebsite"]
    else:
        logger.warning("Columns for interaction feature not found. Skipping.")

    # Save
    train.to_csv(os.path.join(processed_dir, "train_featured.csv"), index=False)
    test.to_csv(os.path.join(processed_dir, "test_featured.csv"), index=False)

    logger.info(f"Feature engineering completed. Saved to {processed_dir}")

if __name__ == "__main__":
    feature_engineering()
