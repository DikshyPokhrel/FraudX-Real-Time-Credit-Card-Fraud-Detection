import pandas as pd
import numpy as np
from utils.logger import EnterpriseLogger

logger = EnterpriseLogger.get_logger("Preprocessor")

class DataCleaner:
    @staticmethod
    def clean_transaction(data: dict) -> dict:
        cleaned = data.copy()
        
        if cleaned.get("Amount") is None:
            logger.warning(f"Missing Amount in transaction. Defaulting to 0.0")
            cleaned["Amount"] = 0.0
            
        try:
            cleaned["Amount"] = float(cleaned["Amount"])
        except ValueError:
            logger.error(f"Invalid type for Amount: {cleaned['Amount']}. Defaulting to 0.0")
            cleaned["Amount"] = 0.0
            
        for i in range(1, 29):
            col = f"V{i}"
            try:
                cleaned[col] = float(cleaned.get(col, 0.0))
            except ValueError:
                logger.error(f"Corrupted Feature {col}. Defaulting to 0.0")
                cleaned[col] = 0.0
                
        if cleaned["Amount"] > 1000000:
            logger.warning(f"Extreme Outlier Detected: {cleaned['Amount']}. Capping at 999999.0")
            cleaned["Amount"] = 999999.0
            
        return cleaned

    @staticmethod
    def balance_dataset(df: pd.DataFrame, target_col: str = "Class") -> pd.DataFrame:
        logger.info(f"Balancing dataset with shape {df.shape}")
        fraud_df = df[df[target_col] == 1]
        normal_df = df[df[target_col] == 0].sample(n=len(fraud_df), random_state=42)
        
        balanced_df = pd.concat([fraud_df, normal_df]).sample(frac=1, random_state=42)
        logger.info(f"Balanced dataset shape: {balanced_df.shape}")
        
        return balanced_df
