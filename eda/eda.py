import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import os
import sys

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from config.settings import Config
from utils.logger import EnterpriseLogger

logger = EnterpriseLogger.get_logger("ExploratoryDataAnalysis")

class AdvancedEDA:
    """
    Comprehensive Exploratory Data Analysis module.
    Generates high-quality statistical plots for the Endsem presentation.
    """
    
    def __init__(self):
        self.df = self._load_data()
        
        # Premium Styling
        plt.style.use('dark_background')
        sns.set_palette("husl")
        
    def _load_data(self):
        logger.info(f"Loading data from {Config.RAW_DATA_PATH} for Analysis")
        return pd.read_csv(Config.RAW_DATA_PATH)

    def generate_all_reports(self):
        """Executes all EDA pipelines and saves plots."""
        logger.info("Starting Advanced EDA Report Generation...")
        self.plot_class_distribution()
        self.plot_transaction_amounts()
        self.plot_correlation_matrix()
        self.plot_feature_distributions()
        logger.info(f"All reports generated and saved to {Config.PLOTS_DIR}")

    def plot_class_distribution(self):
        logger.info("Generating Class Distribution Plot...")
        plt.figure(figsize=(8, 6))
        ax = sns.countplot(x='Class', data=self.df, palette=['#00ffcc', '#ff3366'])
        plt.title('Fraud vs Normal Transactions (Massive Imbalance)', fontsize=14, fontweight='bold', color='white')
        plt.xlabel('Class (0: Normal, 1: Fraud)')
        plt.ylabel('Count')
        
        # Annotate counts
        for p in ax.patches:
            ax.annotate(f'{p.get_height()}', (p.get_x() + p.get_width() / 2., p.get_height()),
                        ha='center', va='center', xytext=(0, 10), textcoords='offset points', color='white')
            
        plt.savefig(os.path.join(Config.PLOTS_DIR, "class_distribution.png"), dpi=300, bbox_inches='tight')
        plt.close()

    def plot_transaction_amounts(self):
        logger.info("Generating Transaction Amount KDE Plot...")
        plt.figure(figsize=(10, 6))
        sns.kdeplot(self.df[self.df['Class'] == 0]['Amount'], label='Normal', shade=True, color='#00ffcc')
        sns.kdeplot(self.df[self.df['Class'] == 1]['Amount'], label='Fraud', shade=True, color='#ff3366')
        plt.title('Density Plot of Transaction Amounts', fontsize=14, fontweight='bold', color='white')
        plt.xlim(0, 2000) # Zooming in on the bulk of data
        plt.xlabel('Transaction Amount ($)')
        plt.legend()
        plt.savefig(os.path.join(Config.PLOTS_DIR, "amount_distribution.png"), dpi=300, bbox_inches='tight')
        plt.close()

    def plot_correlation_matrix(self):
        logger.info("Generating Feature Correlation Heatmap...")
        plt.figure(figsize=(14, 12))
        corr = self.df.corr()
        # Create a mask for the upper triangle
        mask = np.triu(np.ones_like(corr, dtype=bool)) if 'np' in globals() else None 
        # Using simple heatmap for speed
        sns.heatmap(corr, cmap='coolwarm', center=0, annot=False, linewidths=.5)
        plt.title('Feature Correlation Matrix', fontsize=16, fontweight='bold', color='white')
        plt.savefig(os.path.join(Config.PLOTS_DIR, "correlation_matrix.png"), dpi=300, bbox_inches='tight')
        plt.close()
        
    def plot_feature_distributions(self):
        logger.info("Generating Top Feature Boxplots...")
        # V14, V12, V10 are typically highly correlated with fraud
        features = ['V14', 'V12', 'V10']
        
        plt.figure(figsize=(15, 5))
        for i, feature in enumerate(features, 1):
            plt.subplot(1, 3, i)
            sns.boxplot(x="Class", y=feature, data=self.df, palette=['#00ffcc', '#ff3366'])
            plt.title(f'{feature} Distribution')
            
        plt.tight_layout()
        plt.savefig(os.path.join(Config.PLOTS_DIR, "feature_boxplots.png"), dpi=300, bbox_inches='tight')
        plt.close()

if __name__ == "__main__":
    import numpy as np # required for mask
    eda = AdvancedEDA()
    eda.generate_all_reports()