import pandas as pd
from sklearn.metrics import accuracy_score, f1_score
import yaml
import os
import joblib
import mlflow
import json
import logging

# Ensure logs directory exists
os.makedirs("logs", exist_ok=True)

# Logging configuration
logger = logging.getLogger('model_evaluation')
logger.setLevel('DEBUG')

console_handler = logging.StreamHandler()
console_handler.setLevel('DEBUG')

log_file_path = os.path.join("logs", 'model_evaluation.log')
file_handler = logging.FileHandler(log_file_path)
file_handler.setLevel('DEBUG')

formatter = logging.Formatter('%(asctime)s - %(name)s - %(levelname)s - %(message)s')
console_handler.setFormatter(formatter)
file_handler.setFormatter(formatter)

logger.addHandler(console_handler)
logger.addHandler(file_handler)

def evaluate_model():
    logger.info("Loading parameters...")
    with open("params.yaml", "r") as f:
        params = yaml.safe_load(f)

    processed_dir = params["data"]["processed_dir"]
    logger.info(f"Reading data from {processed_dir}")
    test = pd.read_csv(os.path.join(processed_dir, "test_featured.csv"))

    target = params["schema"]["target"]
    X_test = test.drop(target, axis=1)
    y_test = test[target]

    models_dir = "models"
    model_path = os.path.join(models_dir, "model.pkl")
    logger.info(f"Loading model from {model_path}")
    clf = joblib.load(model_path)

    predictions = clf.predict(X_test)
    
    accuracy = accuracy_score(y_test, predictions)
    f1 = f1_score(y_test, predictions)

    logger.info(f"Accuracy: {accuracy}")
    logger.info(f"F1 Score: {f1}")

    mlflow.set_tracking_uri("sqlite:///mlflow.db")
    mlflow.set_experiment("CustomerPurchasePrediction")
    
    with mlflow.start_run() as run:
        mlflow.log_metric("accuracy", accuracy)
        mlflow.log_metric("f1_score", f1)
        
        # Save metrics to json for DVC
        reports_dir = "reports"
        os.makedirs(reports_dir, exist_ok=True)
        metrics_path = os.path.join(reports_dir, "metrics.json")
        
        metrics = {"accuracy": accuracy, "f1_score": f1}
        with open(metrics_path, "w") as f:
            json.dump(metrics, f)
            
        logger.info(f"Metrics saved to {metrics_path}")
        
        # Print MLflow run link
        run_id = run.info.run_id
        experiment_id = run.info.experiment_id
        print(f"\nMLflow Run: http://localhost:5000/#/experiments/{experiment_id}/runs/{run_id}\n")
        logger.info(f"MLflow Run ID: {run_id}")

if __name__ == "__main__":
    evaluate_model()
