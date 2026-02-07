import pandas as pd
from sklearn.ensemble import RandomForestClassifier
import yaml
import os
import joblib
import mlflow
import logging

# Ensure logs directory exists
os.makedirs("logs", exist_ok=True)

# Logging configuration
logger = logging.getLogger('model_building')
logger.setLevel('DEBUG')

console_handler = logging.StreamHandler()
console_handler.setLevel('DEBUG')

log_file_path = os.path.join("logs", 'model_building.log')
file_handler = logging.FileHandler(log_file_path)
file_handler.setLevel('DEBUG')

formatter = logging.Formatter('%(asctime)s - %(name)s - %(levelname)s - %(message)s')
console_handler.setFormatter(formatter)
file_handler.setFormatter(formatter)

logger.addHandler(console_handler)
logger.addHandler(file_handler)

def train_model():
    logger.info("Loading parameters...")
    with open("params.yaml", "r") as f:
        params = yaml.safe_load(f)

    processed_dir = params["data"]["processed_dir"]
    logger.info(f"Reading data from {processed_dir}")
    train = pd.read_csv(os.path.join(processed_dir, "train_featured.csv"))

    target = params["schema"]["target"]
    X_train = train.drop(target, axis=1)
    y_train = train[target]

    # Model Params
    n_estimators = params["model"]["n_estimators"]
    max_depth = params["model"]["max_depth"]
    random_state = params["base"]["random_state"]

    # MLflow Config
    mlflow.set_tracking_uri("sqlite:///mlflow.db")
    mlflow.set_experiment("CustomerPurchasePrediction")
    
    logger.info("Starting model training...")
    with mlflow.start_run() as run:
        clf = RandomForestClassifier(
            n_estimators=n_estimators,
            max_depth=max_depth,
            random_state=random_state
        )
        clf.fit(X_train, y_train)

        # Log params
        mlflow.log_param("n_estimators", n_estimators)
        mlflow.log_param("max_depth", max_depth)

        # Save model
        models_dir = "models"
        os.makedirs(models_dir, exist_ok=True)
        model_path = os.path.join(models_dir, "model.pkl")
        joblib.dump(clf, model_path)
        
        mlflow.log_artifact(model_path)
        logger.info(f"Model trained and saved to {model_path}")
        
        # Print MLflow run link
        run_id = run.info.run_id
        experiment_id = run.info.experiment_id
        print(f"\nMLflow Run: http://localhost:5000/#/experiments/{experiment_id}/runs/{run_id}\n")
        logger.info(f"MLflow Run ID: {run_id}")

if __name__ == "__main__":
    train_model()
