import pandas as pd
import time
import os
import random
import json
import sys

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from config.settings import Config
from utils.logger import EnterpriseLogger

logger = EnterpriseLogger.get_logger("DataSimulator")

class FraudDataGenerator:
    def __init__(self):
        self.df = self._load_source_data()
        self._ensure_clean_input_dir()

    def _load_source_data(self):
        logger.info(f"Loading seed data from {Config.RAW_DATA_PATH}")
        return pd.read_csv(Config.RAW_DATA_PATH)

    def _ensure_clean_input_dir(self):
        os.makedirs(Config.STREAM_INPUT_DIR, exist_ok=True)
        for f in os.listdir(Config.STREAM_INPUT_DIR):
            try:
                os.remove(os.path.join(Config.STREAM_INPUT_DIR, f))
            except: pass
        logger.info("Stream input directory initialized.")

    def start_simulation(self):
        logger.info(f"Simulation started. Generating events every {Config.STREAM_GENERATION_DELAY}s")
        
        sample_df = self.df.sample(frac=1).reset_index(drop=True)
        
        try:
            while True:
                for _, row in sample_df.iterrows():
                    self._generate_event(row.to_dict())
                    time.sleep(Config.STREAM_GENERATION_DELAY)
        except KeyboardInterrupt:
            logger.warning("Simulation stopped by user.")

    def _generate_event(self, data: dict):
        chance = random.random()
        if chance < 0.05:
            data['Amount'] = None 
        elif chance < 0.10:
            data['V1'] = "MALFORMED_DATA"
        elif chance < 0.15:
            data['Amount'] = random.uniform(1000, 5000) # Large but realistic
            
        filename = f"tx_{int(time.time()*1000)}_{random.randint(1000, 9999)}.json"
        filepath = os.path.join(Config.STREAM_INPUT_DIR, filename)
        
        with open(filepath, "w") as f:
            json.dump(data, f)
            
        logger.info(f"Produced event: {filename} | Amount: ${data.get('Amount')}")

if __name__ == "__main__":
    generator = FraudDataGenerator()
    generator.start_simulation()
