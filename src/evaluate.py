import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, roc_auc_score
from .config import Config

def calculate_metrics(y_true, y_pred, y_prob=None):
    """
    Computes accuracy, precision, recall, f1, and roc_auc.
    """
    metrics = {
        "accuracy": accuracy_score(y_true, y_pred),
        "precision": precision_score(y_true, y_pred, zero_division=0),
        "recall": recall_score(y_true, y_pred, zero_division=0),
        "f1": f1_score(y_true, y_pred, zero_division=0)
    }
    if y_prob is not None:
        try:
            metrics["roc_auc"] = roc_auc_score(y_true, y_prob)
        except ValueError:
            metrics["roc_auc"] = 0.0 # Handle edge cases
    else:
        metrics["roc_auc"] = None
        
    return metrics

def plot_accuracy_comparison(results_df, output_path=Config.PLOTS_DIR / "accuracy_ratio_comparison.png"):
    """
    Plots accuracy vs train ratio for each model.
    results_df expected columns: ['model', 'train_ratio', 'accuracy', ...]
    """
    plt.figure(figsize=(10, 6))
    sns.lineplot(data=results_df, x='train_ratio', y='accuracy', hue='model', marker='o')
    plt.title("Model Accuracy vs Training Ratio")
    plt.xlabel("Training Ratio")
    plt.ylabel("Accuracy")
    plt.legend(title="Model")
    plt.grid(True)
    plt.savefig(output_path)
    plt.close()

def save_leaderboard(results, output_path=Config.REPORTS_DIR / "leaderboard.csv"):
    """Saves the results DataFrame to CSV."""
    df = pd.DataFrame(results)
    df.to_csv(output_path, index=False)
    return df
