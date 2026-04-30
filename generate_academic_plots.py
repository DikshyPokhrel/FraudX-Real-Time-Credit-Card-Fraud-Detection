import json
import os
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import numpy as np

# Set IEEE-like style
plt.rcParams.update({
    'font.size': 10,
    'axes.labelsize': 11,
    'axes.titlesize': 12,
    'xtick.labelsize': 9,
    'ytick.labelsize': 9,
    'legend.fontsize': 10,
    'figure.titlesize': 14,
    'savefig.dpi': 300,
    'figure.autolayout': True,
    'font.family': 'serif',
    'axes.grid': True,
    'grid.alpha': 0.3
})

# Path to data
metrics_path = "model/metrics.json"
stream_output_dir = "data/stream_output"
output_dir = "academic_plots"
os.makedirs(output_dir, exist_ok=True)

# Load Metrics
try:
    with open(metrics_path, "r") as f:
        metrics = json.load(f)
except FileNotFoundError:
    print(f"Error: {metrics_path} not found.")
    metrics = None

# 1. Performance Matrix (Confusion Matrix)
def plot_performance_matrix():
    if not metrics: return
    cm = np.array(metrics['confusion_matrix'])
    plt.figure(figsize=(5, 4))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', 
                xticklabels=['Normal', 'Fraud'], 
                yticklabels=['Normal', 'Fraud'],
                cbar=False)
    plt.title('Performance Matrix')
    plt.xlabel('Predicted Label')
    plt.ylabel('True Label')
    plt.savefig(f"{output_dir}/performance_matrix.png", bbox_inches='tight')
    plt.savefig(f"{output_dir}/performance_matrix.pdf", bbox_inches='tight')
    plt.close()

# 2. Top Fraud Predictors
def plot_fraud_predictors():
    if not metrics: return
    fi = metrics['feature_importance']
    fi_df = pd.DataFrame({
        'Feature': list(fi.keys()),
        'Importance': list(fi.values())
    }).sort_values(by='Importance', ascending=False).head(10)
    
    plt.figure(figsize=(6, 4))
    sns.barplot(x='Importance', y='Feature', data=fi_df, palette='viridis', hue='Feature', legend=False)
    plt.title('Top Fraud Predictors (Feature Importance)')
    plt.xlabel('Importance Score')
    plt.ylabel('PCA Feature')
    plt.savefig(f"{output_dir}/top_fraud_predictors.png", bbox_inches='tight')
    plt.savefig(f"{output_dir}/top_fraud_predictors.pdf", bbox_inches='tight')
    plt.close()

# 3. Decision Split (Bar chart instead of donut)
def plot_decision_split():
    if not os.path.exists(stream_output_dir): return
    records = []
    files = [f for f in os.listdir(stream_output_dir) if f.endswith(".json")]
    if not files: return
    
    for f in files[:500]:
        try:
            with open(os.path.join(stream_output_dir, f), "r") as json_f:
                records.append(json.load(json_f))
        except: continue
    
    if not records: return
    df = pd.DataFrame(records)
    counts = df['prediction'].value_counts().sort_index()
    labels = ['Approved', 'Blocked'] if len(counts) == 2 else [str(x) for x in counts.index]
    
    plt.figure(figsize=(5, 4))
    counts.plot(kind='bar', color=['#4C72B0', '#C44E52'])
    plt.title('Decision Split (Live Window)')
    plt.ylabel('Count')
    plt.xticks(range(len(counts)), labels, rotation=0)
    plt.savefig(f"{output_dir}/decision_split.png", bbox_inches='tight')
    plt.savefig(f"{output_dir}/decision_split.pdf", bbox_inches='tight')
    plt.close()

# 4. Transaction Volume
def plot_transaction_volume():
    if not os.path.exists(stream_output_dir): return
    records = []
    files = [f for f in os.listdir(stream_output_dir) if f.endswith(".json")]
    if not files: return

    for f in files:
        try:
            with open(os.path.join(stream_output_dir, f), "r") as json_f:
                records.append(json.load(json_f))
        except: continue
    
    if not records: return
    df = pd.DataFrame(records)
    df['timestamp'] = pd.to_datetime(df['timestamp'])
    df = df.sort_values('timestamp')
    
    # Resample to 30s
    df_resampled = df.set_index('timestamp').resample('30s')['Amount'].sum().reset_index()
    
    plt.figure(figsize=(8, 4))
    plt.plot(df_resampled['timestamp'], df_resampled['Amount'], color='#C44E52', linewidth=2)
    plt.title('Live Transaction Volume Over Time')
    plt.xlabel('Time')
    plt.ylabel('Total Volume ($)')
    plt.grid(True, linestyle='--', alpha=0.7)
    plt.gcf().autofmt_xdate()
    plt.savefig(f"{output_dir}/transaction_volume.png", bbox_inches='tight')
    plt.savefig(f"{output_dir}/transaction_volume.pdf", bbox_inches='tight')
    plt.close()

if __name__ == "__main__":
    plot_performance_matrix()
    plot_fraud_predictors()
    plot_decision_split()
    plot_transaction_volume()
    print(f"Academic plots generated in {os.path.abspath(output_dir)}/")
