import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import seaborn as sns
import os
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score,
    f1_score, confusion_matrix, roc_auc_score,
    mean_absolute_error, mean_squared_error, roc_curve, auc
)

REPORTS_DIR = "reports"
os.makedirs(REPORTS_DIR, exist_ok=True)


def evaluate_model(model, X_test, y_test, model_name="Model", label_names=None):
    """
    Full evaluation using all metrics from the PPT:
    Accuracy, Precision, Recall, AUC-ROC, MAE, MSE, Confusion Matrix
    """
    y_pred = model.predict(X_test)
    y_prob = model.predict_proba(X_test) if hasattr(model, 'predict_proba') else None

    accuracy  = accuracy_score(y_test, y_pred)
    precision = precision_score(y_test, y_pred, average='weighted', zero_division=0)
    recall    = recall_score(y_test, y_pred, average='weighted', zero_division=0)
    f1        = f1_score(y_test, y_pred, average='weighted', zero_division=0)
    mae       = mean_absolute_error(y_test, y_pred)
    mse       = mean_squared_error(y_test, y_pred)
    rmse      = np.sqrt(mse)

    auc_score = None
    if y_prob is not None:
        try:
            if len(np.unique(y_test)) == 2:
                auc_score = roc_auc_score(y_test, y_prob[:, 1])
            else:
                auc_score = roc_auc_score(y_test, y_prob, multi_class='ovr', average='weighted')
        except Exception:
            auc_score = None

    metrics = {
        "model_name": model_name,
        "accuracy": round(accuracy * 100, 2),
        "precision": round(precision * 100, 2),
        "recall": round(recall * 100, 2),
        "f1_score": round(f1 * 100, 2),
        "mae": round(mae, 4),
        "mse": round(mse, 4),
        "rmse": round(rmse, 4),
        "auc_roc": round(auc_score * 100, 2) if auc_score else "N/A"
    }

    print(f"\n{'='*45}")
    print(f"  {model_name} Evaluation Results")
    print(f"{'='*45}")
    for k, v in metrics.items():
        if k != "model_name":
            print(f"  {k.upper():<15}: {v}")

    # Generate plots
    plot_confusion_matrix(y_test, y_pred, model_name, label_names)
    if y_prob is not None:
        plot_roc_curve(y_test, y_prob, model_name)

    return metrics


def plot_confusion_matrix(y_test, y_pred, model_name, label_names=None):
    """Plot and save confusion matrix"""
    cm = confusion_matrix(y_test, y_pred)
    plt.figure(figsize=(8, 6))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues',
                xticklabels=label_names or "auto",
                yticklabels=label_names or "auto")
    plt.title(f'Confusion Matrix — {model_name}')
    plt.ylabel('Actual')
    plt.xlabel('Predicted')
    plt.tight_layout()
    path = os.path.join(REPORTS_DIR, f"confusion_matrix_{model_name.lower().replace(' ', '_')}.png")
    plt.savefig(path)
    plt.close()
    print(f"Confusion matrix saved: {path}")
    return path


def plot_roc_curve(y_test, y_prob, model_name):
    """Plot ROC curve — AUC graphical representation"""
    plt.figure(figsize=(8, 6))
    n_classes = y_prob.shape[1]

    if n_classes == 2:
        fpr, tpr, _ = roc_curve(y_test, y_prob[:, 1])
        roc_auc = auc(fpr, tpr)
        plt.plot(fpr, tpr, label=f'AUC = {roc_auc:.2f}')
    else:
        for i in range(n_classes):
            y_bin = (y_test == i).astype(int)
            fpr, tpr, _ = roc_curve(y_bin, y_prob[:, i])
            roc_auc = auc(fpr, tpr)
            plt.plot(fpr, tpr, label=f'Class {i} AUC = {roc_auc:.2f}')

    plt.plot([0, 1], [0, 1], 'k--')
    plt.xlabel('False Positive Rate')
    plt.ylabel('True Positive Rate')
    plt.title(f'ROC Curve — {model_name}')
    plt.legend(loc='lower right')
    plt.tight_layout()
    path = os.path.join(REPORTS_DIR, f"roc_curve_{model_name.lower().replace(' ', '_')}.png")
    plt.savefig(path)
    plt.close()
    print(f"ROC curve saved: {path}")
    return path


def compare_models(results_list):
    """Bar chart comparing all models"""
    names     = [r['model_name'] for r in results_list]
    accuracies = [r['accuracy'] for r in results_list]
    f1_scores  = [r['f1_score'] for r in results_list]

    x = np.arange(len(names))
    width = 0.35

    fig, ax = plt.subplots(figsize=(10, 6))
    ax.bar(x - width/2, accuracies, width, label='Accuracy (%)', color='steelblue')
    ax.bar(x + width/2, f1_scores,  width, label='F1 Score (%)', color='coral')
    ax.set_xlabel('Model')
    ax.set_ylabel('Score (%)')
    ax.set_title('Model Comparison — Protein Structural Class Prediction')
    ax.set_xticks(x)
    ax.set_xticklabels(names)
    ax.legend()
    ax.set_ylim(0, 110)
    for i, (a, f) in enumerate(zip(accuracies, f1_scores)):
        ax.text(i - width/2, a + 1, f'{a}%', ha='center', fontsize=9)
        ax.text(i + width/2, f + 1, f'{f}%', ha='center', fontsize=9)

    plt.tight_layout()
    path = os.path.join(REPORTS_DIR, "model_comparison.png")
    plt.savefig(path)
    plt.close()
    print(f"Model comparison chart saved: {path}")
    return path
