in# Automated ML Pipeline for Customer Purchase Prediction

This project implements an end-to-end automated machine learning pipeline for predicting customer purchase behavior. It uses **DVC** for pipeline orchestration and **MLflow** for experiment tracking.

## Project Structure
- `src/`: Python scripts for each pipeline stage.
- `data/`: Directory for raw and processed data (tracked by DVC).
- `models/`: Trained models (tracked by DVC).
- `params.yaml`: Configuration file for parameters and hyperparameters.
- `dvc.yaml`: DVC pipeline definition.
- `metrics.json`: Evaluation metrics.

## Setup

1. **Clone the repository:**
   ```bash
   git clone <repo-url>
   cd retail_automl
   ```

2. **Create and activate a virtual environment:**
   ```bash
   # Windows
   python -m venv .venv
   .venv\Scripts\activate
   
   # Linux/Mac
   python3 -m venv .venv
   source .venv/bin/activate
   ```

3. **Install dependencies:**
   ```bash
   pip install -r requirements.txt
   ```

## Running the Pipeline

The pipeline is managed by DVC. To run the entire pipeline (generation, processing, training, evaluation):

```bash
dvc repro
```

This command will:
1. Generate synthetic data (`src/generate_data.py`).
2. Load and split data (`src/data_loader.py`).
3. Preprocess features (`src/data_preprocessing.py`).
4. Engineer features (`src/feature_engineering.py`).
5. Train the model (`src/model_training.py`).
6. Evaluate the model (`src/model_evaluation.py`).

## Experiment Tracking

MLflow is used to track experiments. To view the UI, make sure your virtual environment is active:

```bash
# Activate venv if not already active
.venv\Scripts\activate

# Run MLflow
mlflow ui --backend-store-uri sqlite:///mlflow.db
```
Open [http://localhost:5000](http://localhost:5000) in your browser.

## Configuration

You can modify parameters in `params.yaml` to change dataset size, split ratios, or model hyperparameters without changing the code.

```yaml
model:
  n_estimators: 100
  max_depth: 10
```

## Tools Used
- **DVC**: Data Version Control and Pipeline Orchestration.
- **MLflow**: Model lifecycle management.
- **Scikit-learn**: Machine Learning library.
- **Pandas**: Data manipulation.
