# ===============================================================
# Module 6: Master Comparison + Failure Audit  (src/compare_models.py)
# ---------------------------------------------------------------
# Puts the 4 Lab 3 baselines and our proposed model side by side,
# judged by the SAME src/metrics.py functions on the SAME locked
# Lab 3 test set (3,000 images).
#
# This file:
#   1. tests the proposed model with src/metrics.py evaluate_model()
#   2. tests every baseline (and the custom CNN, if trained) whose .keras
#      file is on disk the same way
#      (if a baseline file is missing, its numbers are taken from the
#       Lab 3 table experiments/lab3_baselines_table.csv, which was
#       made by the same metrics.py on the same test set)
#   3. also tests every model on the fixed "social media" version of
#      the test set (resize + JPEG 50) to measure robustness (Gap G1)
#   4. saves:
#        experiments/lab4_master_comparison.csv / .md / .png
#        experiments/lab4_roc_pr_curves.png
#        experiments/lab4_confusion_matrices.png
#        experiments/lab4_failure_cases.csv / .png  (5 failure cases
#          of the proposed model with Grad-CAM, for the error audit)
#
# Run it from the project folder:
#   python -m src.compare_models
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
from PIL import Image
from sklearn.metrics import roc_curve, precision_recall_curve

from src.data_pipeline import load_config, load_split, make_dataset
from src.baselines.models import get_preprocess
from src.metrics import evaluate_model, compute_metrics
from src.inference import grad_cam_overlay
import src.proposed_model   # registers the custom CBAM layer, needed to load the model


# Names and 2024-2026 references for the table (same as the Lab 3 report)
MODELS = {
    "mobilenetv2":    ("Baseline 1", "MobileNetV2",     "Jheelan & Pudaruth, Computers 2025"),
    "efficientnetb0": ("Baseline 2", "EfficientNet-B0", "Reza et al., PLOS ONE 2026"),
    "resnet50":       ("Baseline 3", "ResNet-50",       "Alrahhal et al., Sci. Reports 2026"),
    "densenet121":    ("Baseline 4", "DenseNet-121",    "Jheelan & Pudaruth, Computers 2025"),
    "custom":         ("Custom (scratch)", "Custom CNN",
                       "Our own 5-block CNN, random start (no pretraining)"),
    "proposed":       ("Proposed (Ours)", "EffNet-CBAM-MS",
                       "EfficientNet-B0 + CBAM + multi-scale fusion + robust training"),
}


# Accuracy on the "social media" (JPEG 50 + resize) test set
def robust_accuracy(model_path, preprocess, test_df, config):
    model = tf.keras.models.load_model(model_path, compile=False)
    ds = make_dataset(test_df, config, preprocess, training=False, perturbed=True)
    y_prob = model.predict(ds, verbose=0).ravel()
    return compute_metrics(test_df["label"].values.astype(int), y_prob)["accuracy"]


# Simple image facts that help to explain a mistake
def image_facts(path):
    image = np.asarray(Image.open(path).convert("L"), dtype="float32")
    brightness = image.mean()
    # Sharpness: variance of a simple Laplacian (small value = blurry)
    lap = (-4 * image[1:-1, 1:-1] + image[:-2, 1:-1] + image[2:, 1:-1]
           + image[1:-1, :-2] + image[1:-1, 2:])
    return brightness, lap.var()


# A first guess of the root cause (CHECK it by looking at the picture!)
def root_cause_hint(true_label, prob_fake, brightness, sharpness, median_sharpness):
    hints = []
    if true_label == 1:
        hints.append("fake missed: very realistic StyleGAN face, few visible artifacts")
    else:
        hints.append("real flagged as fake: unusual real photo")
    if brightness < 70:
        hints.append("dark image")
    elif brightness > 185:
        hints.append("very bright / washed-out image")
    if sharpness < 0.5 * median_sharpness:
        hints.append("blurry / smooth skin (looks like GAN smoothing)")
    elif sharpness > 2 * median_sharpness:
        hints.append("very sharp / noisy texture")
    if 0.35 < prob_fake < 0.65:
        hints.append("model was unsure (probability close to 0.5)")
    else:
        hints.append("model was confidently wrong")
    return "; ".join(hints)


# Main program
if __name__ == "__main__":
    config = load_config()
    out_dir = config["experiments_dir"]
    os.makedirs(out_dir, exist_ok=True)

    test_df = load_split(config, "test")
    y_true = test_df["label"].values.astype(int)
    print("Test images:", len(test_df))

    with open(config["manifest_path"]) as f:
        manifest = json.load(f)
    if "proposed" not in manifest:
        raise SystemExit("The proposed model is not in the manifest. Run python -m src.train_proposed first.")

    # Lab 3 table, used when a baseline .keras file is not on disk
    lab3_path = os.path.join(out_dir, "lab3_baselines_table.csv")
    lab3 = pd.read_csv(lab3_path).set_index("model") if os.path.exists(lab3_path) else None

    rows = []
    probabilities = {}        # model -> predicted probabilities (for curves)

    # ---------- Step 1: evaluate every model ----------
    # The custom CNN (src/train_custom.py) is added only if it was trained
    names = config["baselines"] + (["custom"] if "custom" in manifest else []) + ["proposed"]
    for name in names:
        category, nice_name, reference = MODELS[name]
        info = manifest.get(name, {})
        path = info.get("path", "")
        pre_name = info.get("preprocess", name)
        # "none" = the model scales the pixels itself (custom CNN)
        preprocess = (lambda x: x) if pre_name == "none" else get_preprocess(pre_name)

        if os.path.exists(path):
            # Same metrics.py function as Lab 3 (also saves a confusion matrix)
            results, _, y_prob = evaluate_model(path, name, preprocess, test_df, config)
            results["robust_accuracy"] = robust_accuracy(path, preprocess, test_df, config)
            results["source"] = "measured in this run"
            probabilities[name] = y_prob
            tf.keras.backend.clear_session()
        elif lab3 is not None and name in lab3.index:
            results = lab3.loc[name].to_dict()
            results["model"] = name
            results["robust_accuracy"] = np.nan
            results["source"] = "Lab 3 table (weights not on disk)"
            print(f"\n{name}: .keras file not found, using the Lab 3 numbers")
        else:
            print(f"\n{name}: no weights and no Lab 3 numbers, skipped")
            continue

        results["category"], results["model_name"], results["reference"] = category, nice_name, reference
        rows.append(results)

    df = pd.DataFrame(rows)

    # ---------- Step 2: the Master Comparison Table ----------
    master = pd.DataFrame({
        "Category":            df["category"],
        "Model":               df["model_name"],
        "Reference":           df["reference"],
        "Params (M)":          df["parameters_millions"].astype(float).round(2),
        "Accuracy (%)":        (df["accuracy"].astype(float) * 100).round(2),
        "Precision (macro)":   df["precision_macro"].astype(float).round(4),
        "Recall (macro)":      df["recall_macro"].astype(float).round(4),
        "Macro-F1":            df["f1_macro"].astype(float).round(4),
        "ROC-AUC":             df["roc_auc"].astype(float).round(4),
        "PR-AUC":              df["pr_auc"].astype(float).round(4),
        "Latency (ms)":        df["latency_ms_per_sample"].astype(float).round(1),
        "Fake recall":         df["recall_fake"].astype(float).round(4),
        "Errors (FN/FP)":      [f"{int(a)}/{int(b)}" for a, b in
                                zip(df["FN_fake_as_real"], df["FP_real_as_fake"])],
        "JPEG-test Acc (%)":   (df["robust_accuracy"].astype(float) * 100).round(2),
        "Source":              df["source"],
    })
    master.to_csv(os.path.join(out_dir, "lab4_master_comparison.csv"), index=False)
    df.round(4).to_csv(os.path.join(out_dir, "lab4_all_metrics.csv"), index=False)

    # Markdown version (paste into the report)
    with open(os.path.join(out_dir, "lab4_master_comparison.md"), "w") as f:
        f.write("| " + " | ".join(master.columns) + " |\n")
        f.write("|" + "---|" * len(master.columns) + "\n")
        for row in master.astype(object).fillna("—").values:
            f.write("| " + " | ".join(str(v) for v in row) + " |\n")
    print("\n", master.drop(columns=["Reference"]).to_string(index=False))

    # Picture of the table
    shown = master.drop(columns=["Reference", "Source"]).astype(object).fillna("—")
    fig, ax = plt.subplots(figsize=(17, 0.7 + 0.5 * len(shown)))
    ax.axis("off")
    t = ax.table(cellText=shown.values, colLabels=shown.columns, loc="center", cellLoc="center")
    t.auto_set_font_size(False)
    t.set_fontsize(8.5)
    t.scale(1, 1.6)
    for j in range(len(shown.columns)):
        t[0, j].set_facecolor("#dddddd")
        t[0, j].set_text_props(weight="bold")
        if "Proposed" in list(shown["Category"]):
            t[len(shown), j].set_facecolor("#fff2cc")      # highlight our model
    plt.title(f"Lab 4: Master comparison on the same test set ({len(test_df):,} images)",
              weight="bold")
    plt.savefig(os.path.join(out_dir, "lab4_master_comparison.png"), dpi=150, bbox_inches="tight")
    plt.close()

    # ---------- Step 3: ROC and PR curves ----------
    fig, axes = plt.subplots(1, 2, figsize=(12, 5))
    for name, y_prob in probabilities.items():
        label = MODELS[name][1]
        fpr, tpr, _ = roc_curve(y_true, y_prob)
        precision, recall, _ = precision_recall_curve(y_true, y_prob)
        style = dict(linewidth=2.5, color="black") if name == "proposed" else dict(linewidth=1.2)
        auc = df.set_index("model").loc[name, "roc_auc"]
        ap = df.set_index("model").loc[name, "pr_auc"]
        axes[0].plot(fpr, tpr, label=f"{label} (AUC={auc:.4f})", **style)
        axes[1].plot(recall, precision, label=f"{label} (AP={ap:.4f})", **style)
    axes[0].plot([0, 1], [0, 1], "k--", linewidth=0.8)
    axes[0].set_xlabel("False Positive Rate")
    axes[0].set_ylabel("True Positive Rate")
    axes[0].set_title("ROC curves (test set)")
    axes[0].legend(fontsize=8)
    # Zoomed inset: all curves are very close to the top-left corner
    inset = axes[0].inset_axes([0.45, 0.3, 0.5, 0.4])
    for name, y_prob in probabilities.items():
        fpr, tpr, _ = roc_curve(y_true, y_prob)
        inset.plot(fpr, tpr, linewidth=2.5 if name == "proposed" else 1.2,
                   color="black" if name == "proposed" else None)
    inset.set_xlim(0, 0.05)
    inset.set_ylim(0.9, 1.0)
    inset.set_title("zoom", fontsize=7)
    inset.tick_params(labelsize=6)
    axes[1].set_xlabel("Recall (fake)")
    axes[1].set_ylabel("Precision (fake)")
    axes[1].set_title("Precision-Recall curves (test set)")
    axes[1].legend(fontsize=8)
    plt.tight_layout()
    plt.savefig(os.path.join(out_dir, "lab4_roc_pr_curves.png"), dpi=150)
    plt.close()

    # ---------- Step 4: all confusion matrices in one figure ----------
    fig, axes = plt.subplots(1, len(df), figsize=(4 * len(df), 4))
    for ax, (_, row) in zip(np.atleast_1d(axes), df.iterrows()):
        cm = np.array([[row["TN_real_ok"], row["FP_real_as_fake"]],
                       [row["FN_fake_as_real"], row["TP_fake_ok"]]], dtype=int)
        ax.imshow(cm, cmap="Oranges" if row["model"] == "proposed" else "Blues")
        for i in range(2):
            for j in range(2):
                color = "white" if cm[i, j] > cm.max() / 2 else "black"
                ax.text(j, i, cm[i, j], ha="center", va="center", color=color, fontsize=13)
        ax.set_xticks([0, 1])
        ax.set_xticklabels(["real", "fake"])
        ax.set_yticks([0, 1])
        ax.set_yticklabels(["real", "fake"])
        ax.set_xlabel("Predicted")
        ax.set_ylabel("True")
        ax.set_title(row["model_name"])
    plt.tight_layout()
    plt.savefig(os.path.join(out_dir, "lab4_confusion_matrices.png"), dpi=150)
    plt.close()

    # ---------- Step 5: 5 failure cases of the proposed model ----------
    y_prob = probabilities["proposed"]
    y_pred = (y_prob >= 0.5).astype(int)
    confidence = np.where(y_pred == 1, y_prob, 1 - y_prob)
    audit = test_df.copy()
    audit["prob_fake"], audit["predicted"], audit["confidence"] = y_prob, y_pred, confidence

    # Wrong predictions first (most confident mistakes first). If the model
    # made fewer than 5 mistakes, we add the closest calls (near misses).
    wrong = audit[audit["predicted"] != audit["label"]].sort_values("confidence", ascending=False)
    wrong["case_type"] = "error"
    near = audit[audit["predicted"] == audit["label"]].sort_values("confidence")
    near["case_type"] = "near miss (correct but unsure)"
    cases = pd.concat([wrong, near]).head(5).reset_index(drop=True)
    print(f"\nProposed model: {len(wrong)} wrong test images; showing {len(cases)} cases")

    # Image facts + a first root-cause hint for every case
    sharp_all = [image_facts(p)[1] for p in test_df["path"].sample(min(200, len(test_df)), random_state=0)]
    median_sharp = float(np.median(sharp_all))
    facts = [image_facts(p) for p in cases["path"]]
    cases["brightness"] = [round(float(b), 1) for b, _ in facts]
    cases["sharpness"] = [round(float(s), 1) for _, s in facts]
    cases["root_cause_hint"] = [root_cause_hint(t, p, b, s, median_sharp)
                                for t, p, (b, s) in zip(cases["label"], cases["prob_fake"], facts)]
    cases["true"] = cases["label"].map({0: "real", 1: "fake"})
    cases["pred"] = cases["predicted"].map({0: "real", 1: "fake"})
    cols = ["path", "true", "pred", "prob_fake", "confidence", "case_type",
            "brightness", "sharpness", "root_cause_hint"]
    cases[cols].round(4).to_csv(os.path.join(out_dir, "lab4_failure_cases.csv"), index=False)

    # Picture: photo on top, Grad-CAM below, for each case
    model = tf.keras.models.load_model(manifest["proposed"]["path"], compile=False)
    preprocess = get_preprocess(manifest["proposed"].get("preprocess", "efficientnetb0"))
    size = config["image_size"]
    fig, axes = plt.subplots(2, len(cases), figsize=(3.4 * len(cases), 7.4), squeeze=False)
    for i, row in cases.iterrows():
        image = Image.open(row["path"]).convert("RGB").resize((size, size), Image.BILINEAR)
        x = preprocess(np.expand_dims(np.asarray(image, dtype="float32"), 0))
        cam = grad_cam_overlay(model, tf.convert_to_tensor(x), image, row["pred"])
        axes[0, i].imshow(image)
        axes[0, i].set_title(f"Case {i + 1}: true {row['true'].upper()}\n"
                             f"predicted {row['pred'].upper()} (P(fake)={row['prob_fake']:.2f})",
                             fontsize=9, color="red" if row["case_type"] == "error" else "darkorange")
        axes[1, i].imshow(cam)
        axes[1, i].set_title("Grad-CAM", fontsize=9)
        axes[0, i].axis("off")
        axes[1, i].axis("off")
    plt.suptitle("Proposed model: failure cases on the test set", weight="bold")
    plt.tight_layout()
    plt.savefig(os.path.join(out_dir, "lab4_failure_cases.png"), dpi=150)
    plt.close()

    print("\n", cases[["true", "pred", "prob_fake", "case_type", "root_cause_hint"]].to_string())
    print("\nSaved the master table, curves, confusion matrices and failure cases to", out_dir)
