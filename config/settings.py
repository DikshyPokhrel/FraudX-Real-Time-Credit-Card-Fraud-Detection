import os

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

class Config:
    DATA_DIR = os.path.join(BASE_DIR, "data")
    RAW_DATA_PATH = os.path.join(DATA_DIR, "creditcard.csv")
    STREAM_INPUT_DIR = os.path.join(DATA_DIR, "stream_input")
    STREAM_OUTPUT_DIR = os.path.join(DATA_DIR, "stream_output")
    CHECKPOINT_DIR = os.path.join(DATA_DIR, "checkpoint")
    
    MODEL_DIR = os.path.join(BASE_DIR, "model")
    SKLEARN_MODEL_PATH = os.path.join(MODEL_DIR, "model.pkl")
    SPARK_MODEL_PATH = os.path.join(MODEL_DIR, "spark_model")
    
    LOGS_DIR = os.path.join(BASE_DIR, "logs")
    PLOTS_DIR = os.path.join(BASE_DIR, "eda", "plots")
    
    TEST_SIZE = 0.2
    RANDOM_STATE = 42
    RF_ESTIMATORS = 100
    
    MICROBATCH_INTERVAL = "2 seconds"
    STREAM_GENERATION_DELAY = 1.0 
    
    @classmethod
    def ensure_directories(cls):
        directories = [cls.DATA_DIR, cls.STREAM_INPUT_DIR, cls.STREAM_OUTPUT_DIR, 
                       cls.CHECKPOINT_DIR, cls.MODEL_DIR, cls.LOGS_DIR, cls.PLOTS_DIR]
        for d in directories:
            os.makedirs(d, exist_ok=True)

Config.ensure_directories()
