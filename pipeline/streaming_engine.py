import os
import time
import json
import pickle
import pandas as pd
from datetime import datetime
import sys

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from config.settings import Config
from utils.logger import EnterpriseLogger
from utils.preprocessing import DataCleaner

logger = EnterpriseLogger.get_logger("StreamingEngine")

class FraudStreamingEngine:
    def __init__(self):
        self.processed_files = set()
        self.model = self._load_model()
        self._ensure_clean_start()

    def _load_model(self):
        logger.info(f"Loading Model from {Config.SKLEARN_MODEL_PATH}")
        try:
            with open(Config.SKLEARN_MODEL_PATH, "rb") as f:
                return pickle.load(f)
        except Exception as e:
            logger.error(f"Failed to load model: {e}")
            sys.exit(1)

    def _ensure_clean_start(self):
        if os.path.exists(Config.STREAM_OUTPUT_DIR):
            for f in os.listdir(Config.STREAM_OUTPUT_DIR):
                try:
                    os.remove(os.path.join(Config.STREAM_OUTPUT_DIR, f))
                except Exception: pass
        else:
            os.makedirs(Config.STREAM_OUTPUT_DIR, exist_ok=True)
        logger.info("Streaming output directory initialized.")

    def run_stream(self):
        logger.info("Streaming pipeline active. Listening for events...")
        try:
            while True:
                self._process_microbatch()
                time.sleep(1) 
        except KeyboardInterrupt:
            logger.warning("Streaming pipeline terminated by user.")

    def _process_microbatch(self):
        files = [f for f in os.listdir(Config.STREAM_INPUT_DIR) 
                 if f.endswith('.json') and f not in self.processed_files]
        
        for file in files:
            file_path = os.path.join(Config.STREAM_INPUT_DIR, file)
            try:
                with open(file_path, "r") as f:
                    raw_data = json.load(f)
                    
                clean_data = DataCleaner.clean_transaction(raw_data)
                df_in = pd.DataFrame([clean_data])
                
                if "Class" in df_in.columns:
                    df_in = df_in.drop("Class", axis=1)
                    
                prediction = float(self.model.predict(df_in)[0])
                probability = float(self.model.predict_proba(df_in)[0][1])
                
                output_payload = {
                    "timestamp": datetime.now().isoformat(),
                    "transaction_id": file.replace(".json", ""),
                    "Amount": clean_data["Amount"],
                    "prediction": prediction,
                    "fraud_risk": probability,
                    "status": "BLOCKED" if prediction == 1.0 else "APPROVED",
                    "features": clean_data 
                }
                
                out_path = os.path.join(Config.STREAM_OUTPUT_DIR, f"sink_{file}")
                with open(out_path, "w") as f:
                    json.dump(output_payload, f)
                    
                self.processed_files.add(file)
                
                if prediction == 1.0:
                    logger.warning(f"Fraud detected! ID: {output_payload['transaction_id']} | Risk: {probability:.2f}")
                else:
                    logger.debug(f"Transaction Cleared. ID: {output_payload['transaction_id']}")
                    
            except Exception as e:
                logger.error(f"Failed to process {file}: {str(e)}")

if __name__ == "__main__":
    engine = FraudStreamingEngine()
    engine.run_stream()
