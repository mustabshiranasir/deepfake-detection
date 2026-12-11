# ===============================================================
# Module 5: Ablation Study  (src/ablation_study.py)
# ---------------------------------------------------------------
# We remove ONE part of our proposed model at a time and train it
# again. Everything else stays the same: same split, same seed,
# same optimizer (Adam 1e-4), same epochs and early stopping.
#
#   A  Full proposed model
#   B  without CBAM attention            (primary structural part)
#   C  without multi-scale skip fusion   (secondary structural part)
#   D  without robust training           (normal loss + flip only)
#
# For every variant this file:
#   1. trains it (A is copied from saved_models/proposed/ if it
#      already exists, because it is the same model and settings)
#   2. saves the weights to saved_models/ablations/
#   3. tests it on the Lab 3 test set (clean) and on the fixed
#      "social media" version of the test set (JPEG 50 + resize)
#   4. writes experiments/lab4_ablation_table.csv and the delta plot
#      experiments/lab4_ablation_delta.png
#
# A variant whose .keras file already exists is NOT trained again,
# so if Kaggle stops in the middle, just run the file again.
#
# Run all variants:            python -m src.ablation_study
# Run only some variants:      python -m src.ablation_study B C
# ===============================================================

# Import necessary libraries
import os
import sys
import json
import shutil

import numpy as np
import pandas as pd
import tensorflow as tf
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from src.data_pipeline import load_config, load_split, make_dataset
from src.baselines.models import get_preprocess
from src.metrics import compute_metrics, measure_latency
from src.train_proposed import train_variant
import src.proposed_model   # registers the custom CBAM layer, needed to load the models


# The 4 controlled variants: key -> (description, use_cbam, use_multiscale, robust_training)
VARIANTS = {
    "A": ("Full proposed model",                       True,  True,  True),
    "B": ("w/o CBAM attention",                        False, True,  True),
    "C": ("w/o multi-scale skip fusion",               True,  False, True),
    "D": ("w/o robust training (no label smoothing, flip only)", True, True, False),
}


# File name of one variant, for example saved_models/ablations/ablation_B.keras
def variant_path(config, key):
    return os.path.join(config["ablations_dir"], f"ablation_{key}.keras")


# Read / write the small manifest of the ablation models
def read_json(path):
    if os.path.exists(path):
        with open(path) as f:
            return json.load(f)
    return {}


# Predict the test set and return all metrics
def evaluate_variant(model, test_df, config, preprocess):
    y_true = test_df["label"].values.astype(int)

    # 1. Normal (clean) test set
    clean_ds = make_dataset(test_df, config, preprocess, training=False)
    y_prob = model.predict(clean_ds, verbose=0).ravel()
    results = compute_metrics(y_true, y_prob)
    y_pred = (y_prob >= 0.5).astype(int)
    results["FN_fake_as_real"] = int(((y_true == 1) & (y_pred == 0)).sum())
    results["FP_real_as_fake"] = int(((y_true == 0) & (y_pred == 1)).sum())
    results["errors"] = results["FN_fake_as_real"] + results["FP_real_as_fake"]

    # 2. Same test images, compressed like on social media (robustness, Gap G1)
    perturbed_ds = make_dataset(test_df, config, preprocess, training=False, perturbed=True)
    y_prob_p = model.predict(perturbed_ds, verbose=0).ravel()
    robust = compute_metrics(y_true, y_prob_p)
    results["robust_accuracy"] = robust["accuracy"]
    results["robust_f1_macro"] = robust["f1_macro"]
    results["robust_roc_auc"] = robust["roc_auc"]

    results["parameters_millions"] = round(model.count_params() / 1e6, 3)
    results["latency_ms_per_sample"] = measure_latency(model, config["image_size"])
    return results


# Draw the delta (change) of every variant compared to the full model A
def plot_deltas(table, out_path):
    others = table[table["variant"] != "A"]
    metrics = [("delta_accuracy_pp", "Accuracy"), ("delta_f1_macro_pp", "Macro-F1"),
               ("delta_roc_auc_pp", "ROC-AUC"), ("delta_robust_accuracy_pp", "Accuracy (JPEG test)")]

    fig, axes = plt.subplots(1, 2, figsize=(14, 5))

    # Left: delta in percentage points (negative = worse than the full model)
    x = np.arange(len(others))
    width = 0.2
    for i, (col, label) in enumerate(metrics):
        bars = axes[0].bar(x + (i - 1.5) * width, others[col], width, label=label)
        for b in bars:
            axes[0].text(b.get_x() + b.get_width() / 2, b.get_height(),
                         f"{b.get_height():+.2f}", ha="center",
                         va="bottom" if b.get_height() >= 0 else "top", fontsize=7)
    axes[0].axhline(0, color="black", linewidth=0.8)
    axes[0].set_xticks(x)
    axes[0].set_xticklabels([f"{v}: {d}" for v, d in zip(others["variant"], others["short"])],
                            fontsize=8)
    axes[0].set_ylabel("Change vs. full model A (percentage points)")
    axes[0].set_title("Metric delta (Δ) when one component is removed")
    axes[0].legend(fontsize=8)

    # Right: number of wrong test images per variant (lower is better)
    x = np.arange(len(table))
    axes[1].bar(x - 0.2, table["errors"], 0.4, label="clean test set")
    axes[1].bar(x + 0.2, table["robust_errors"], 0.4, label="JPEG / resized test set")
    for i, (a, b) in enumerate(zip(table["errors"], table["robust_errors"])):
        axes[1].text(i - 0.2, a, str(int(a)), ha="center", va="bottom", fontsize=8)
        axes[1].text(i + 0.2, b, str(int(b)), ha="center", va="bottom", fontsize=8)
    axes[1].set_xticks(x)
    axes[1].set_xticklabels([f"{v}: {d}" for v, d in zip(table["variant"], table["short"])],
                            fontsize=8)
    axes[1].set_ylabel(f"Wrong predictions (out of {int(table['test_images'].iloc[0])})")
    axes[1].set_title("Test errors per ablation variant (lower is better)")
    axes[1].legend(fontsize=8)

    plt.tight_layout()
    plt.savefig(out_path, dpi=150)
    plt.close()


# Main program
if __name__ == "__main__":
    config = load_config()

    # Mixed precision on GPU (same as all other training)
    if config["mixed_precision"] and tf.config.list_physical_devices("GPU"):
        tf.keras.mixed_precision.set_global_policy("mixed_float16")
    print("GPUs:", tf.config.list_physical_devices("GPU"))

    os.makedirs(config["ablations_dir"], exist_ok=True)
    os.makedirs(config["experiments_dir"], exist_ok=True)
    ablation_manifest_path = os.path.join(config["ablations_dir"], "ablations_manifest.json")
    ablation_manifest = read_json(ablation_manifest_path)

    # Which variants to run (all, or only the letters written after the command)
    keys = [k.upper() for k in sys.argv[1:]] if len(sys.argv) > 1 else list(VARIANTS)

    # ---------- Step 1: train the missing variants ----------
    for key in keys:
        description, use_cbam, use_multiscale, robust = VARIANTS[key]
        path = variant_path(config, key)

        if os.path.exists(path):
            print(f"\nVariant {key} already trained: {path}")
            continue

        # Variant A = the full proposed model. If train_proposed.py already
        # trained it (same seed, data and settings), we copy it instead of
        # training the same thing twice.
        proposed_path = os.path.join(config["proposed_dir"], "best_model.keras")
        manifest = read_json(config["manifest_path"])
        if key == "A" and os.path.exists(proposed_path) and "proposed" in manifest:
            shutil.copy(proposed_path, path)
            info = dict(manifest["proposed"])
            info["filename"], info["path"] = os.path.basename(path), path
            info["note"] = "copied from saved_models/proposed/best_model.keras (same training run)"
            print(f"\nVariant A: copied {proposed_path} -> {path}")
        else:
            info = train_variant(config, f"ablation_{key}", path, use_cbam=use_cbam,
                                 use_multiscale=use_multiscale, robust_training=robust)

        info["description"] = description
        ablation_manifest[key] = info
        with open(ablation_manifest_path, "w") as f:
            json.dump(ablation_manifest, f, indent=2)

    # ---------- Step 2: test every variant that exists ----------
    test_df = load_split(config, "test")
    preprocess = get_preprocess(config["proposed_backbone"])
    rows = []
    for key, (description, use_cbam, use_multiscale, robust) in VARIANTS.items():
        path = variant_path(config, key)
        if not os.path.exists(path):
            print("Not trained yet, skipped:", key)
            continue
        print(f"\nTesting variant {key}: {description}")
        model = tf.keras.models.load_model(path, compile=False)
        results = evaluate_variant(model, test_df, config, preprocess)
        row = {"variant": key, "description": description,
               "short": {"A": "full", "B": "no CBAM", "C": "no multi-scale",
                         "D": "no robust training"}[key],
               "cbam": use_cbam, "multiscale": use_multiscale, "robust_training": robust,
               "test_images": len(test_df)}
        row.update(results)
        row["robust_errors"] = int(round((1 - results["robust_accuracy"]) * len(test_df)))
        row["best_val_epoch"] = ablation_manifest.get(key, {}).get("best_val_epoch")
        rows.append(row)
        tf.keras.backend.clear_session()      # free memory before the next model

    table = pd.DataFrame(rows)

    # ---------- Step 3: delta compared with the full model A ----------
    if "A" in list(table["variant"]):
        full = table[table["variant"] == "A"].iloc[0]
        for col in ["accuracy", "f1_macro", "roc_auc", "robust_accuracy"]:
            # in percentage points (0.01 accuracy = 1 point)
            table[f"delta_{col}_pp"] = (table[col] - full[col]) * 100
        table["delta_errors"] = table["errors"] - full["errors"]

        plot_path = os.path.join(config["experiments_dir"], "lab4_ablation_delta.png")
        plot_deltas(table, plot_path)
        print("Saved", plot_path)
    else:
        print("Variant A is missing, so no delta can be computed yet.")

    # ---------- Step 4: save the ablation table ----------
    table_path = os.path.join(config["experiments_dir"], "lab4_ablation_table.csv")
    table.round(4).to_csv(table_path, index=False)
    show = ["variant", "description", "accuracy", "f1_macro", "roc_auc", "errors",
            "robust_accuracy", "parameters_millions", "latency_ms_per_sample"]
    show += [c for c in table.columns if c.startswith("delta_")]
    print("\n", table[show].round(4).to_string(index=False))
    print("\nSaved", table_path)
