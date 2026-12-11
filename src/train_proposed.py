# ===============================================================
# Module 4: Train the Proposed Model  (src/train_proposed.py)
# ---------------------------------------------------------------
# This file:
#   1. builds our proposed model (src/proposed_model.py)
#   2. trains it on the SAME Lab 3 train/validation split, with the
#      SAME budget as the baselines (Adam 1e-4, batch 32, max 10
#      epochs, early stopping patience 3, best checkpoint)
#   3. uses our training enhancement:
#        - label smoothing 0.1 (less over-confident, Gap G3)
#        - strong augmentation: brightness, contrast, colour and
#          JPEG compression (robust to outside photos, Gap G1)
#   4. saves the best model to saved_models/proposed/best_model.keras
#   5. adds "proposed" to saved_models/weights_manifest.json
#
# The function train_variant() is also used by ablation_study.py,
# so every ablation variant is trained in exactly the same way.
#
# Run it from the project folder:
#   python -m src.train_proposed
# ===============================================================

# Import necessary libraries
import os
import json
import time

import numpy as np
import tensorflow as tf
from tensorflow.keras.callbacks import EarlyStopping, ModelCheckpoint, CSVLogger
from tensorflow.keras.losses import BinaryCrossentropy
from tensorflow.keras.optimizers import Adam

from src.data_pipeline import load_config, load_split, make_dataset
from src.baselines.models import get_preprocess
from src.baselines.train_baselines import read_manifest, plot_learning_curves
from src.proposed_model import build_proposed_model


# Train one version of the proposed model.
#   use_cbam, use_multiscale : architecture switches
#   robust_training          : label smoothing + strong augmentation
#   name                     : used for the history / curve file names
#   out_path                 : where the best .keras file is saved
def train_variant(config, name, out_path, use_cbam=True, use_multiscale=True,
                  robust_training=True):
    print("\n" + "=" * 60)
    print(f"Training: {name}  (CBAM={use_cbam}, multi-scale={use_multiscale}, "
          f"robust training={robust_training})")
    print("=" * 60)

    # Same seed as the baselines, so the comparison is fair
    tf.keras.utils.set_random_seed(config["seed"])

    # Load the SAME split made in Lab 3
    train_df = load_split(config, "train")
    val_df = load_split(config, "val")

    # EfficientNet preprocessing (same as baseline 2)
    preprocess = get_preprocess(config["proposed_backbone"])
    train_ds = make_dataset(train_df, config, preprocess, training=True, strong_aug=robust_training)
    val_ds = make_dataset(val_df, config, preprocess, training=False)

    # Build the model
    model = build_proposed_model(config, use_cbam=use_cbam, use_multiscale=use_multiscale)

    # Loss: binary cross-entropy, with label smoothing for the robust training
    # (label smoothing: the targets become 0.05 / 0.95 instead of 0 / 1)
    smoothing = config["label_smoothing"] if robust_training else 0.0
    model.compile(optimizer=Adam(learning_rate=config["learning_rate"]),
                  loss=BinaryCrossentropy(label_smoothing=smoothing),
                  metrics=["accuracy", tf.keras.metrics.AUC(name="auc")])

    # File names
    exp_dir = config["experiments_dir"]
    ckpt_path = os.path.join(exp_dir, f"{name}_checkpoint.weights.h5")

    # Callbacks (same as the baselines)
    callbacks = [
        EarlyStopping(monitor="val_loss", patience=config["patience"], restore_best_weights=True),
        ModelCheckpoint(ckpt_path, monitor="val_loss", save_best_only=True, save_weights_only=True),
        CSVLogger(os.path.join(exp_dir, f"{name}_history.csv")),
    ]

    # Train the model
    start = time.time()
    history = model.fit(train_ds,
                        validation_data=val_ds,
                        epochs=config["epochs"],
                        callbacks=callbacks,
                        verbose=2)
    train_minutes = (time.time() - start) / 60

    # Load the best weights saved by the checkpoint
    model.load_weights(ckpt_path)

    # Save the best model WITHOUT the optimizer state (smaller file):
    # a fresh copy of the model (weights="imagenet" keeps EfficientNet's
    # input-scaling layer) gets the best weights and is saved.
    clean_model = build_proposed_model(config, use_cbam=use_cbam, use_multiscale=use_multiscale)
    clean_model.set_weights(model.get_weights())
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    clean_model.save(out_path)
    os.remove(ckpt_path)

    # Best epoch = lowest validation loss
    val_loss = history.history["val_loss"]
    best_epoch = int(np.argmin(val_loss)) + 1

    # Learning curves
    plot_learning_curves(history.history, name, exp_dir)

    info = {
        "filename": os.path.basename(out_path),
        "path": out_path,
        "framework": f"TensorFlow {tf.__version__} / Keras",
        "parameters": int(model.count_params()),
        "parameters_millions": round(model.count_params() / 1e6, 2),
        "size_mb": round(os.path.getsize(out_path) / (1024 * 1024), 2),
        "best_val_epoch": best_epoch,
        "epochs_run": len(val_loss),
        "best_val_loss": round(float(val_loss[best_epoch - 1]), 4),
        "best_val_accuracy": round(float(history.history["val_accuracy"][best_epoch - 1]), 4),
        "train_time_minutes": round(train_minutes, 1),
        "pretrained_on": "ImageNet",
        "use_cbam": use_cbam,
        "use_multiscale": use_multiscale,
        "robust_training": robust_training,
    }
    print(f"Saved {out_path}  ({info['size_mb']} MB, best epoch {best_epoch}, "
          f"val acc {info['best_val_accuracy']})")
    return info


# Main program
if __name__ == "__main__":
    config = load_config()

    # Mixed precision makes training faster on Kaggle GPUs (same as Lab 3)
    if config["mixed_precision"] and tf.config.list_physical_devices("GPU"):
        tf.keras.mixed_precision.set_global_policy("mixed_float16")
    print("GPUs:", tf.config.list_physical_devices("GPU"))

    os.makedirs(config["experiments_dir"], exist_ok=True)
    out_path = os.path.join(config["proposed_dir"], "best_model.keras")

    # Train the full proposed model
    info = train_variant(config, "proposed", out_path)

    # Extra information for the web app and the report
    info["display_name"] = "Proposed: EffNet-CBAM-MS"
    info["preprocess"] = config["proposed_backbone"]   # inference.py uses this
    info["release_tag"] = config["release_tag_lab4"]   # download_weights.py uses this
    info["enhancements"] = [
        "CBAM channel + spatial attention with residual path on the 7x7x1280 features",
        "Multi-scale skip fusion of 14x14 mid-level features (block5c_add)",
        f"Label smoothing {config['label_smoothing']} + strong augmentation "
        "(brightness, contrast, saturation, JPEG 50-100)",
    ]

    # Add the proposed model to the weights manifest (the baselines stay)
    manifest = read_manifest(config["manifest_path"])
    manifest["proposed"] = info
    with open(config["manifest_path"], "w") as f:
        json.dump(manifest, f, indent=2)
    print("Manifest updated:", config["manifest_path"])
