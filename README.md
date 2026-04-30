# FraudX: Real-Time Credit Card Fraud Detection System

FraudX is a specialized system designed for the real-time detection of fraudulent credit card transactions. Utilizing machine learning algorithms and a streaming data architecture, the system provides immediate inference and visualization of transaction security.

## Key Features

- Real-Time Inference: Processing and scoring of transactions as they occur within the streaming pipeline.
- Machine Learning Integration: Implementation of a Random Forest classification model optimized for imbalanced fraud datasets.
- Interactive Dashboard: A comprehensive Streamlit interface for monitoring system health and fraud alerts.
- Modular Architecture: Decoupled components for data generation, stream processing, and frontend visualization.

## Project Structure

- app/: Contains the Streamlit dashboard and user interface logic.
- pipeline/: Houses the core inference engine and data processing pipelines.
- streaming/: Includes scripts for simulating real-time transaction data streams.
- eda/: Contains exploratory data analysis scripts and visualization generation.
- model/: Storage for trained model weights and evaluation metrics.
- config/: Configuration parameters for the system and environment.
- utils/: Shared utility functions and logging configurations.

## Setup and Installation

### 1. Repository Initialization
Clone the repository and navigate to the project directory:
```bash
git clone <repository-url>
cd "fraud detection"
```

### 2. Environment Configuration
Create and activate a virtual environment:
```bash
python -m venv .venv
# On Windows:
.venv\Scripts\activate
# On Unix or MacOS:
source .venv/bin/activate
```

### 3. Dependency Installation
Install the required Python packages:
```bash
pip install -r requirements.txt
```

### 4. Dataset Acquisition
The system utilizes the Credit Card Fraud Detection dataset. Due to size limitations, the `creditcard.csv` file is not included in the repository. 

Download the dataset from Kaggle:
[Credit Card Fraud Detection Dataset](https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud)

Ensure the downloaded file is placed in the `data/` directory before running the pipeline.

## Execution Guide

To run the full end-to-end pipeline, execute the following components in separate terminals:

### 1. Data Generation
Simulate the stream of incoming transactions:
```bash
python streaming/data_generator.py
```

### 2. Streaming Engine
Process the incoming data and perform fraud detection:
```bash
python pipeline/streaming_engine.py
```

### 3. Dashboard Interface
Launch the visualization dashboard:
```bash
streamlit run app/app.py
```

## Disclaimer
This project is developed for research and educational purposes under the FraudX initiative.
