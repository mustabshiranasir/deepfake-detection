# ===============================================================
# Extra: Custom CNN vs. Proposed model  (src/compare_custom.py)
# ---------------------------------------------------------------
# Shows WHY we built our proposed model on a pretrained
# EfficientNet-B0 instead of a CNN trained from scratch.
# Both models are judged by the SAME src/metrics.py functions on the
# SAME locked Lab 3 test set.
#
# Saves:
#   experiments/lab4_custom_vs_proposed.csv / .md   the table
#   experiments/lab4_custom_vs_proposed.png         bar charts + curves
#
# Run it from the project folder (after train_proposed and train_custom):
#   python -m src.compare_custom
# ===============================================================

# Import necessary libraries
import os
import json

import numpy as np
import pandas as pd
import tensorflow as tf
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.ticker

from src.data_pipeline import load_config, load_split
from src.baselines.models import get_preprocess
from src.metrics import evaluate_model
from src.compare_models import robust_accuracy
import src.proposed_model   # registers the custom CBAM layer, needed to load the model


# The preprocessing a model needs ("none" = the model scales pixels itself)
def preprocess_for(info, name):
    pre_name = info.get("preprocess", name)
    if pre_name == "none":
        return lambda x: x
    return get_preprocess(pre_name)


# Main program
if __name__ == "__main__":
    config = load_config()
    out_dir = config["experiments_dir"]
    test_df = load_split(config, "test")

    with open(config["manifest_path"]) as f:
        manifest = json.load(f)
    for name in ["custom", "proposed"]:
        if name not in manifest:
            raise SystemExit(f"'{name}' is not in the manifest. Train it first.")

    nice = {"custom": "Custom CNN (from scratch)", "proposed": "Proposed: EffNet-CBAM-MS"}
    rows = []
    for name in ["custom", "proposed"]:
        info = manifest[name]
        preprocess = preprocess_for(info, name)
        results, _, _ = evaluate_model(info["path"], name, preprocess, test_df, config)
        results["robust_accuracy"] = robust_accuracy(info["path"], preprocess, test_df, config)
        results["model_name"] = nice[name]
        results["pretrained"] = "no (random start)" if name == "custom" else "yes (ImageNet)"
        results["train_time_minutes"] = info.get("train_time_minutes")
        results["best_val_epoch"] = info.get("best_val_epoch")
        results["size_mb"] = info.get("size_mb")
        rows.append(results)
        tf.keras.backend.clear_session()
    df = pd.DataFrame(rows)

    # ---------- The table ----------
    table = pd.DataFrame({
        "Model":              df["model_name"],
        "Pretrained":         df["pretrained"],
        "Params (M)":         df["parameters_millions"].round(2),
        "Accuracy (%)":       (df["accuracy"] * 100).round(2),
        "Precision (macro)":  df["precision_macro"].round(4),
        "Recall (macro)":     df["recall_macro"].round(4),
        "Macro-F1":           df["f1_macro"].round(4),
        "ROC-AUC":            df["roc_auc"].round(4),
        "PR-AUC":             df["pr_auc"].round(4),
        "Fake recall":        df["recall_fake"].round(4),
        "Errors (FN/FP)":     [f"{a}/{b}" for a, b in zip(df["FN_fake_as_real"], df["FP_real_as_fake"])],
        "JPEG-test Acc (%)":  (df["robust_accuracy"] * 100).round(2),
        "Latency (ms)":       df["latency_ms_per_sample"].round(1),
        "Train time (min)":   df["train_time_minutes"],
        "Best epoch":         df["best_val_epoch"],
    })
    table.to_csv(os.path.join(out_dir, "lab4_custom_vs_proposed.csv"), index=False)
    with open(os.path.join(out_dir, "lab4_custom_vs_proposed.md"), "w") as f:
        f.write("| " + " | ".join(table.columns) + " |\n")
        f.write("|" + "---|" * len(table.columns) + "\n")
        for row in table.values:
            f.write("| " + " | ".join(str(v) for v in row) + " |\n")
    print("\n", table.to_string(index=False))

    # ---------- The figure ----------
    fig, axes = plt.subplots(1, 3, figsize=(18, 5))
    colors = ["#999999", "#e69138"]          # grey = custom, orange = proposed

    # 1. Quality metrics side by side
    metrics = [("accuracy", "Accuracy"), ("f1_macro", "Macro-F1"), ("roc_auc", "ROC-AUC"),
               ("recall_fake", "Fake recall"), ("robust_accuracy", "JPEG-test Acc")]
    x = np.arange(len(metrics))
    for i, (_, row) in enumerate(df.iterrows()):
        values = [row[m] for m, _ in metrics]
        bars = axes[0].bar(x + (i - 0.5) * 0.38, values, 0.38, label=row["model_name"], color=colors[i])
        for b in bars:
            axes[0].text(b.get_x() + b.get_width() / 2, b.get_height() + 0.005,
                         f"{b.get_height():.3f}", ha="center", fontsize=7, rotation=90)
    axes[0].set_xticks(x)
    axes[0].set_xticklabels([label for _, label in metrics], fontsize=8)
    low = min(df[[m for m, _ in metrics]].values.min() - 0.05, 0.9)
    axes[0].set_ylim(max(0, low), 1.12)
    axes[0].set_title("Test-set quality (higher is better)")
    axes[0].legend(fontsize=8, loc="lower left")

    # 2. Number of mistakes on the test set
    errors = df["FN_fake_as_real"] + df["FP_real_as_fake"]
    robust_errors = ((1 - df["robust_accuracy"]) * len(test_df)).round().astype(int)
    x = np.arange(len(df))
    axes[1].bar(x - 0.2, errors, 0.4, label="clean test set", color="#6fa8dc")
    axes[1].bar(x + 0.2, robust_errors, 0.4, label="JPEG / resized test set", color="#cc0000")
    for i, (a, b) in enumerate(zip(errors, robust_errors)):
        axes[1].text(i - 0.2, a, str(int(a)), ha="center", va="bottom", fontsize=9)
        axes[1].text(i + 0.2, b, str(int(b)), ha="center", va="bottom", fontsize=9)
    axes[1].set_xticks(x)
    axes[1].set_xticklabels(df["model_name"], fontsize=8)
    axes[1].set_ylabel(f"Wrong predictions (out of {len(test_df):,})")
    axes[1].set_title("Test errors (lower is better)")
    axes[1].legend(fontsize=8)

    # 3. Validation accuracy per epoch (how fast each model learns)
    for (name, label), color in zip([("custom_cnn", nice["custom"]), ("proposed", nice["proposed"])], colors):
        path = os.path.join(out_dir, f"{name}_history.csv")
        if os.path.exists(path):
            history = pd.read_csv(path)
            axes[2].plot(history["epoch"] + 1, history["val_accuracy"], "o-", label=label, color=color)
    axes[2].xaxis.set_major_locator(matplotlib.ticker.MaxNLocator(integer=True))
    axes[2].set_xlabel("Epoch")
    axes[2].set_ylabel("Validation accuracy")
    axes[2].set_title("Learning speed (same budget: max 10 epochs)")
    axes[2].grid(alpha=0.3)
    axes[2].legend(fontsize=8)

    plt.suptitle("Why a pretrained backbone? Custom CNN (from scratch) vs. our proposed model",
                 weight="bold")
    plt.tight_layout()
    plt.savefig(os.path.join(out_dir, "lab4_custom_vs_proposed.png"), dpi=150)
    plt.close()

    # ---------- Short summary to read in the viva ----------
    c, p = df.iloc[0], df.iloc[1]
    print(f"\nAccuracy: custom {c['accuracy']*100:.2f}%  vs  proposed {p['accuracy']*100:.2f}%")
    print(f"Mistakes: custom {int(errors[0])}  vs  proposed {int(errors[1])}  (out of {len(test_df)})")
    print(f"JPEG-test accuracy: custom {c['robust_accuracy']*100:.2f}%  vs  "
          f"proposed {p['robust_accuracy']*100:.2f}%")
    print(f"Parameters: custom {c['parameters_millions']} M  vs  proposed {p['parameters_millions']} M")
    print("\nSaved", os.path.join(out_dir, "lab4_custom_vs_proposed.png"))
