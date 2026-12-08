# ===============================================================
# Module 3: Shared Metrics  (src/metrics.py)
# ---------------------------------------------------------------
# This file is SHARED: Lab 4 will use the same functions for the
# custom model, so all models are judged the same way.
#
# For every saved baseline it:
#   1. reloads the .keras file from saved_models/baselines/
#   2. predicts the held-out TEST set
#   3. computes Accuracy, Precision, Recall, F1 (macro + weighted),
#      ROC-AUC, PR-AUC, confusion matrix, parameters, latency
#   4. saves experiments/lab3_baselines_table.csv and plots
#
# Run it from the project folder:
#   python -m src.metrics
# ===============================================================

# Import necessary libraries
import os
import json
import time

import numpy as np
import pandas as pd
import tensorflow as tf
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.metrics import (accuracy_score, precision_score, recall_score, f1_score,
                             roc_auc_score, average_precision_score, confusion_matrix,
                             roc_curve)

from src.data_pipeline import load_config, load_split, make_dataset
from src.baselines.models import get_preprocess


# Compute all classification metrics
#   y_true : real labels (0 = real, 1 = fake)
#   y_prob : predicted probability of fake
def compute_metrics(y_true, y_prob, threshold=0.5):
    y_pred = (y_prob >= threshold).astype(int)   # probability -> class
    return {
        "accuracy":           accuracy_score(y_true, y_pred),
        "precision_macro":    precision_score(y_true, y_pred, average="macro", zero_division=0),
        "precision_weighted": precision_score(y_true, y_pred, average="weighted", zero_division=0),
        "recall_macro":       recall_score(y_true, y_pred, average="macro", zero_division=0),
        "recall_weighted":    recall_score(y_true, y_pred, average="weighted", zero_division=0),
        "f1_macro":           f1_score(y_true, y_pred, average="macro", zero_division=0),
        "f1_weighted":        f1_score(y_true, y_pred, average="weighted", zero_division=0),
        "recall_real":        recall_score(y_true, y_pred, pos_label=0, zero_division=0),
        "recall_fake":        recall_score(y_true, y_pred, pos_label=1, zero_division=0),
        "roc_auc":            roc_auc_score(y_true, y_prob),
        "pr_auc":             average_precision_score(y_true, y_prob),
    }


# Measure the time to predict ONE image (milliseconds per sample)
def measure_latency(model, image_size=224, runs=50):
    one_image = np.random.rand(1, image_size, image_size, 3).astype("float32")

    # Warm-up runs (the first calls are always slow)
    for _ in range(5):
        model(one_image, training=False)

    # Timed runs
    start = time.perf_counter()
    for _ in range(runs):
        model(one_image, training=False)
    return (time.perf_counter() - start) / runs * 1000


# Draw and save a confusion matrix
def plot_confusion_matrix(cm, name, out_dir):
    plt.figure(figsize=(4, 4))
    plt.imshow(cm, cmap="Blues")
    plt.title(name + " - Confusion Matrix")
    plt.xticks([0, 1], ["real", "fake"])
    plt.yticks([0, 1], ["real", "fake"])
    plt.xlabel("Predicted")
    plt.ylabel("True")
    # Write the numbers inside the boxes
    for i in range(2):
        for j in range(2):
            color = "white" if cm[i, j] > cm.max() / 2 else "black"
            plt.text(j, i, str(cm[i, j]), ha="center", va="center", color=color)
    plt.tight_layout()
    plt.savefig(os.path.join(out_dir, name + "_confusion_matrix.png"), dpi=120)
    plt.close()


# Evaluate one saved model on the test set
def evaluate_model(model_path, name, preprocess, test_df, config):
    # Reload the saved model (this is what we show in the live demo)
    model = tf.keras.models.load_model(model_path)
    print(f"\nLoaded {model_path}")

    # Predict the whole test set
    test_ds = make_dataset(test_df, config, preprocess, training=False)
    y_prob = model.predict(test_ds, verbose=0).ravel()
    y_true = test_df["label"].values.astype(int)

    # Metrics
    results = {"model": name}
    results.update(compute_metrics(y_true, y_prob))
    results["parameters_millions"] = round(model.count_params() / 1e6, 2)
    results["latency_ms_per_sample"] = measure_latency(model, config["image_size"])

    # Confusion matrix
    cm = confusion_matrix(y_true, (y_prob >= 0.5).astype(int))
    results["TN_real_ok"], results["FP_real_as_fake"] = int(cm[0, 0]), int(cm[0, 1])
    results["FN_fake_as_real"], results["TP_fake_ok"] = int(cm[1, 0]), int(cm[1, 1])
    plot_confusion_matrix(cm, name, config["experiments_dir"])

    return results, y_true, y_prob


# Main program: evaluate all 4 baselines
if __name__ == "__main__":
    config = load_config()
    out_dir = config["experiments_dir"]
    os.makedirs(out_dir, exist_ok=True)

    # Load the locked test split
    test_df = load_split(config, "test")
    print("Test images:", len(test_df))

    # Read the list of saved models from the manifest
    with open(config["manifest_path"]) as f:
        manifest = json.load(f)

    rows = []
    plt.figure(figsize=(5, 5))   # one figure for all ROC curves
    for name in config["baselines"]:
        if name not in manifest:
            print("Skipping", name, "(not trained yet)")
            continue
        results, y_true, y_prob = evaluate_model(manifest[name]["path"], name,
                                                 get_preprocess(name), test_df, config)
        rows.append(results)

        # Add this model's ROC curve to the shared plot
        fpr, tpr, _ = roc_curve(y_true, y_prob)
        plt.plot(fpr, tpr, label=f"{name} (AUC={results['roc_auc']:.3f})")

    # Save the ROC plot
    plt.plot([0, 1], [0, 1], "k--")
    plt.xlabel("False Positive Rate")
    plt.ylabel("True Positive Rate")
    plt.title("ROC curves - Test set")
    plt.legend()
    plt.tight_layout()
    plt.savefig(os.path.join(out_dir, "lab3_roc_curves.png"), dpi=120)
    plt.close()

    # Save the comparison table
    table = pd.DataFrame(rows).round(4)
    table.to_csv(os.path.join(out_dir, "lab3_baselines_table.csv"), index=False)
    print("\n", table.to_string(index=False))
    print("\nSaved", os.path.join(out_dir, "lab3_baselines_table.csv"))
