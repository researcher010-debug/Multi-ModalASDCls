import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.preprocessing import label_binarize
from sklearn.metrics import (
    confusion_matrix,
    roc_curve,
    auc,
    precision_recall_curve,
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    matthews_corrcoef,
)

# FONT

plt.rcParams["font.family"] = "Consolas"

# GLOBAL STYLE
plt.rcParams.update(
    {
        "figure.figsize": (6, 4),
        "figure.dpi": 100,
        "axes.titlesize": 14,
        "axes.labelsize": 12,
        "axes.titleweight": "bold",
        "axes.grid": True,
        "grid.alpha": 0.3,
        "grid.linestyle": "--",
        "legend.fontsize": 10,
        "legend.frameon": False,
        "lines.linewidth": 2,
        "xtick.labelsize": 10,
        "ytick.labelsize": 10,
    }
)


# =========================
# LINE PLOTS
# =========================
def plot_loss_accuracy(history, save_dir):
    os.makedirs(save_dir, exist_ok=True)

    # Loss
    plt.figure()
    plt.plot(history["train_loss"], label="Train Loss", linestyle="-")
    plt.plot(history["test_loss"], label="Test Loss", linestyle="--")
    plt.xlabel("Epoch")
    plt.ylabel("Loss")
    plt.title("Training & Validation Loss")
    plt.legend()
    plt.tight_layout()
    plt.savefig(os.path.join(save_dir, "loss.png"))
    plt.close()

    # Accuracy
    plt.figure()
    plt.plot(history["train_acc"], label="Train Accuracy", linestyle="-")
    plt.plot(history["test_acc"], label="Test Accuracy", linestyle="--")
    plt.xlabel("Epoch")
    plt.ylabel("Accuracy")
    plt.title("Training & Validation Accuracy")
    plt.legend()
    plt.tight_layout()
    plt.savefig(os.path.join(save_dir, "accuracy.png"))
    plt.close()


# =========================
# CONFUSION MATRIX
# =========================
def plot_confusion_matrix(y_true, y_pred, classes, save_path):
    cm = confusion_matrix(y_true, y_pred)

    plt.figure()
    plt.imshow(cm, cmap="Purples")
    plt.title("Confusion Matrix")
    plt.colorbar()

    tick_marks = np.arange(len(classes))
    plt.xticks(tick_marks, classes, rotation=45, ha="right")
    plt.yticks(tick_marks, classes)

    # Annotate with dynamic color
    thresh = cm.max() / 2
    for i in range(len(classes)):
        for j in range(len(classes)):
            plt.text(
                j,
                i,
                cm[i, j],
                ha="center",
                va="center",
                color="white" if cm[i, j] > thresh else "black",
                fontsize=9,
            )

    plt.ylabel("True Label")
    plt.xlabel("Predicted Label")
    plt.tight_layout()
    plt.savefig(save_path)
    plt.close()


# =========================
# ROC CURVE (MULTI-CLASS)
# =========================
def plot_roc_curve(y_true, y_prob, num_classes, classes, save_path, prefix=""):
    y_true_bin = label_binarize(y_true, classes=list(range(num_classes)))

    plt.figure(figsize=(5, 4))

    for i in range(num_classes):
        fpr, tpr, _ = roc_curve(y_true_bin[:, i], y_prob[:, i])
        roc_auc = auc(fpr, tpr)
        plt.plot(fpr, tpr, label=f"{classes[i]} (AUC={roc_auc:.3f})")

    plt.plot([0, 1], [0, 1], linestyle="--", linewidth=1)
    plt.xlabel("False Positive Rate")
    plt.ylabel("True Positive Rate")
    plt.title(f"ROC Curve {prefix}")
    plt.legend(loc="lower right")

    plt.tight_layout()
    plt.savefig(save_path)
    plt.close()


# =========================
# PR CURVE (MULTI-CLASS)
# =========================
def plot_pr_curve(y_true, y_prob, num_classes, classes, save_path, prefix=""):
    y_true_bin = label_binarize(y_true, classes=list(range(num_classes)))

    plt.figure(figsize=(5, 4))

    for i in range(num_classes):
        precision, recall, _ = precision_recall_curve(y_true_bin[:, i], y_prob[:, i])
        plt.plot(recall, precision, label=classes[i])

    plt.xlabel("Recall")
    plt.ylabel("Precision")
    plt.title(f"Precision-Recall Curve {prefix}")
    plt.legend(loc="lower left")

    plt.tight_layout()
    plt.savefig(save_path)
    plt.close()


def save_performance_metrics(train_y, train_pred, test_y, test_pred, save_dir):

    os.makedirs(save_dir, exist_ok=True)

    # Compute Metrics
    def evaluate(y, pred):
        return [
            accuracy_score(y, pred),
            precision_score(y, pred, average="macro"),
            recall_score(y, pred, average="macro"),
            f1_score(y, pred, average="weighted"),
            matthews_corrcoef(y, pred),
        ]

    train_metrics = evaluate(train_y, train_pred)
    test_metrics = evaluate(test_y, test_pred)

    metric_names = ["Accuracy", "Precision", "Recall", "F1-Score", "MCC"]

    # -------------------------
    # Save CSV
    # -------------------------
    df = pd.DataFrame(
        {
            "Metric": metric_names,
            "Train": np.round(train_metrics, 4) * 100,
            "Test": np.round(test_metrics, 4) * 100,
        }
    )

    csv_path = os.path.join(save_dir, "metrics.csv")
    df.to_csv(csv_path, index=False)

    # Plot
    x = np.arange(len(metric_names))
    width = 0.35

    plt.figure()

    ax = plt.gca()
    ax.set_axisbelow(True)
    ax.grid(True, linestyle="--", alpha=0.3)

    # Bars
    plt.bar(x - width / 2, df["Train"], width, label="Train")
    plt.bar(x + width / 2, df["Test"], width, label="Test")

    # Labels
    plt.xticks(x, metric_names, rotation=20)
    plt.ylabel("Score (%)")
    plt.xlabel("Metrics")
    plt.title("Performance Evaluation")

    # Annotate values
    for i in range(len(x)):
        plt.text(
            x[i] - width / 2,
            df["Train"][i] + 1,
            f"{df['Train'][i]:.2f}",
            ha="center",
            fontsize=8,
        )

        plt.text(
            x[i] + width / 2,
            df["Test"][i] + 1,
            f"{df['Test'][i]:.2f}",
            ha="center",
            fontsize=8,
        )

    plt.ylim(0, 105)

    # FIXED LEGEND (KEY PART)
    plt.legend(
        loc="lower left",
        frameon=True,
        facecolor="white",
        edgecolor="black",
        framealpha=0.9,
    )

    plt.tight_layout()
    plt.savefig(os.path.join(save_dir, "metrics.png"))
    plt.close()

    return df
