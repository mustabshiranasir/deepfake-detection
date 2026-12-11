# ===============================================================
# Report tables and graphs  (src/report_results.py)
# ---------------------------------------------------------------
# Reads experiments/lab3_baselines_table.csv (made by src/metrics.py)
# and makes clean, report-ready files:
#   experiments/lab3_results_table.md        table to paste in the report
#   experiments/lab3_results_table.png       same table as a picture
#   experiments/lab3_metrics_bar.png         Accuracy / Macro-F1 / ROC-AUC / Fake recall
#   experiments/lab3_accuracy_vs_latency.png speed vs accuracy (bubble = model size)
#   experiments/lab3_confusion_matrices.png  4 confusion matrices side by side
#
# Run it from the project folder:
#   python -m src.report_results
# ===============================================================

# Import necessary libraries
import os
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from src.data_pipeline import load_config


config = load_config()
out_dir = config["experiments_dir"]

# Read the results made by src/metrics.py
df = pd.read_csv(os.path.join(out_dir, "lab3_baselines_table.csv"))

# Nice model names for the report
NICE = {"mobilenetv2": "MobileNetV2", "efficientnetb0": "EfficientNet-B0",
        "resnet50": "ResNet-50", "densenet121": "DenseNet-121"}
df["Model"] = [NICE.get(m, m) for m in df["model"]]


# ---------- 1. The main results table ----------
table = pd.DataFrame({
    "Model":          df["Model"],
    "Accuracy (%)":   (df["accuracy"] * 100).round(2),
    "Prec. (macro)": df["precision_macro"].round(4),
    "Rec. (macro)":  df["recall_macro"].round(4),
    "Macro-F1":       df["f1_macro"].round(4),
    "Recall fake":    df["recall_fake"].round(4),
    "Recall real":    df["recall_real"].round(4),
    "ROC-AUC":        df["roc_auc"].round(4),
    "PR-AUC":         df["pr_auc"].round(4),
    "Params (M)":     df["parameters_millions"].round(2),
    "Latency (ms)":   df["latency_ms_per_sample"].round(1),
})

# Save as a Markdown table (paste into the report / README)
with open(os.path.join(out_dir, "lab3_results_table.md"), "w") as f:
    f.write("| " + " | ".join(table.columns) + " |\n")          # header row
    f.write("|" + "---|" * len(table.columns) + "\n")            # separator row
    for row in table.values:                                      # one line per model
        f.write("| " + " | ".join(str(v) for v in row) + " |\n")
print(table.to_string(index=False))

# Save the same table as a picture
fig, ax = plt.subplots(figsize=(14, 0.6 + 0.45 * len(table)))
ax.axis("off")
t = ax.table(cellText=table.values, colLabels=table.columns, loc="center", cellLoc="center")
t.auto_set_font_size(False)
t.set_fontsize(9)
t.scale(1, 1.5)
for j in range(len(table.columns)):          # bold grey header row
    t[0, j].set_facecolor("#dddddd")
    t[0, j].set_text_props(weight="bold")
plt.title("Lab 3: Baseline results on the test set (3,000 images)", weight="bold")
plt.savefig(os.path.join(out_dir, "lab3_results_table.png"), dpi=150, bbox_inches="tight")
plt.close()


# ---------- 2. Bar chart of the main metrics ----------
metrics = [("accuracy", "Accuracy"), ("f1_macro", "Macro-F1"),
           ("roc_auc", "ROC-AUC"), ("recall_fake", "Fake recall")]
x = np.arange(len(df))                 # one group of bars per model
width = 0.2
plt.figure(figsize=(10, 5))
for i, (col, label) in enumerate(metrics):
    bars = plt.bar(x + (i - 1.5) * width, df[col], width, label=label)
    for b in bars:                      # write the value on top of each bar
        plt.text(b.get_x() + b.get_width() / 2, b.get_height() + 0.005,
                 f"{b.get_height():.3f}", ha="center", fontsize=7, rotation=90)
plt.xticks(x, df["Model"])
plt.ylim(min(0.4, df[[c for c, _ in metrics]].values.min() - 0.05), 1.08)
plt.ylabel("Score")
plt.title("Test-set metrics of the 4 baselines")
plt.legend(loc="lower right")
plt.tight_layout()
plt.savefig(os.path.join(out_dir, "lab3_metrics_bar.png"), dpi=150)
plt.close()


# ---------- 3. Accuracy vs latency (bubble size = parameters) ----------
plt.figure(figsize=(7, 5))
plt.scatter(df["latency_ms_per_sample"], df["accuracy"] * 100,
            s=df["parameters_millions"] * 40 + 50, alpha=0.6)
for _, row in df.iterrows():
    plt.annotate(f"{row['Model']}\n{row['parameters_millions']:.1f}M params",
                 (row["latency_ms_per_sample"], row["accuracy"] * 100),
                 textcoords="offset points", xytext=(8, 5), fontsize=8)
plt.xlabel("Inference latency (ms per image)")
plt.ylabel("Test accuracy (%)")
plt.title("Accuracy vs speed (bubble size = model size)")
plt.grid(alpha=0.3)
plt.tight_layout()
plt.savefig(os.path.join(out_dir, "lab3_accuracy_vs_latency.png"), dpi=150)
plt.close()


# ---------- 4. All 4 confusion matrices in one figure ----------
fig, axes = plt.subplots(1, len(df), figsize=(4 * len(df), 4))
for ax, (_, row) in zip(np.atleast_1d(axes), df.iterrows()):
    cm = np.array([[row["TN_real_ok"], row["FP_real_as_fake"]],
                   [row["FN_fake_as_real"], row["TP_fake_ok"]]])
    ax.imshow(cm, cmap="Blues")
    for i in range(2):
        for j in range(2):
            color = "white" if cm[i, j] > cm.max() / 2 else "black"
            ax.text(j, i, int(cm[i, j]), ha="center", va="center", color=color, fontsize=13)
    ax.set_xticks([0, 1])
    ax.set_xticklabels(["real", "fake"])
    ax.set_yticks([0, 1])
    ax.set_yticklabels(["real", "fake"])
    ax.set_xlabel("Predicted")
    ax.set_ylabel("True")
    ax.set_title(row["Model"])
plt.tight_layout()
plt.savefig(os.path.join(out_dir, "lab3_confusion_matrices.png"), dpi=150)
plt.close()

print("\nSaved report table and graphs to", out_dir)
