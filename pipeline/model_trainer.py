import pandas as pd
import pickle
import os
import json
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import classification_report, confusion_matrix, precision_recall_curve, auc
import sys

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from config.settings import Config
from utils.logger import EnterpriseLogger
from utils.preprocessing import DataCleaner

logger = EnterpriseLogger.get_logger("ModelTrainer")

class ModelTrainerPipeline:
    def __init__(self):
        self.model = RandomForestClassifier(
            n_estimators=Config.RF_ESTIMATORS, 
            random_state=Config.RANDOM_STATE,
            n_jobs=-1
        )
        self.metrics = {}

    def run_pipeline(self):
        logger.info("Initializing Model Training Pipeline...")
        df = self._load_data()
        balanced_df = DataCleaner.balance_dataset(df)
        
        X = balanced_df.drop("Class", axis=1)
        y = balanced_df["Class"]
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=Config.TEST_SIZE, random_state=Config.RANDOM_STATE
        )
        logger.info(f"Training set size: {X_train.shape[0]} | Test set size: {X_test.shape[0]}")
        
        logger.info("Training Random Forest Classifier. This may take a moment...")
        self.model.fit(X_train, y_train)
        
        self._evaluate(X_test, y_test)
        self._save_model()
        logger.info("Model Training Pipeline Completed Successfully.")

    def _load_data(self) -> pd.DataFrame:
        logger.info(f"Loading raw data from {Config.RAW_DATA_PATH}")
        try:
            return pd.read_csv(Config.RAW_DATA_PATH)
        except FileNotFoundError:
            logger.error("Dataset not found.")
            sys.exit(1)

    def _evaluate(self, X_test, y_test):
        logger.info("Evaluating Model Performance...")
        y_pred = self.model.predict(X_test)
        y_prob = self.model.predict_proba(X_test)[:, 1]
        
        report = classification_report(y_test, y_pred, output_dict=True)
        cm = confusion_matrix(y_test, y_pred)
        
        precision, recall, _ = precision_recall_curve(y_test, y_prob)
        pr_auc = auc(recall, precision)
        
        logger.info(f"PR-AUC Score: {pr_auc:.4f}")
        logger.info(f"Confusion Matrix:\n{cm}")
        
        feature_names = X_test.columns.tolist()
        importances = self.model.feature_importances_.tolist()
        
        self.metrics = {
            "classification_report": report,
            "confusion_matrix": cm.tolist(),
            "pr_auc": pr_auc,
            "feature_importance": dict(zip(feature_names, importances))
        }

    def _save_model(self):
        logger.info(f"Persisting model artifacts to {Config.SKLEARN_MODEL_PATH}")
        with open(Config.SKLEARN_MODEL_PATH, "wb") as f:
            pickle.dump(self.model, f)
            
        metrics_path = os.path.join(Config.MODEL_DIR, "metrics.json")
        with open(metrics_path, "w") as f:
            json.dump(self.metrics, f)
            
if __name__ == "__main__":
    pipeline = ModelTrainerPipeline()
    pipeline.run_pipeline()
