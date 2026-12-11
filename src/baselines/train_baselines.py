# ===============================================================
# Module 2: Train the 4 Baselines  (src/baselines/train_baselines.py)
# ---------------------------------------------------------------
# For every baseline model this file:
#   1. builds the model (pretrained on ImageNet)
#   2. trains it on the SAME train/validation split
#   3. uses early stopping + best checkpoint (same for all models)
#   4. saves the best model to saved_models/baselines/
#   5. saves learning curves to experiments/
#   6. writes file size, parameters, best epoch to weights_manifest.json
#
# Run all 4 models:      python -m src.baselines.train_baselines
# Run only one model:    python -m src.baselines.train_baselines resnet50
# ===============================================================

# Import necessary libraries
import os
import sys
import json
import time

import numpy as np
import pandas as pd
import tensorflow as tf
import matplotlib
matplotlib.use("Agg")                 # save plots to files (no screen needed)
import matplotlib.pyplot as plt
from tensorflow.keras.callbacks import EarlyStopping, ModelCheckpoint, CSVLogger
from tensorflow.keras.optimizers import Adam

from src.data_pipeline import load_config, load_split, make_dataset
from src.baselines.models import build_model, get_preprocess


# Read the manifest file (or start an empty one)
def read_manifest(path):
    if os.path.exists(path):
        with open(path) as f:
            return json.load(f)
    return {}


# Draw the loss and accuracy curves of one model
def plot_learning_curves(history, name, out_dir):
    epochs = range(1, len(history["loss"]) + 1)
    plt.figure(figsize=(10, 4))

    # Left plot: loss
    plt.subplot(1, 2, 1)
    plt.plot(epochs, history["loss"], label="train loss")
    plt.plot(epochs, history["val_loss"], label="val loss")
    plt.xlabel("Epoch")
    plt.ylabel("Loss")
    plt.title(name + " - Loss")
    plt.legend()

    # Right plot: accuracy
    plt.subplot(1, 2, 2)
    plt.plot(epochs, history["accuracy"], label="train acc")
    plt.plot(epochs, history["val_accuracy"], label="val acc")
    plt.xlabel("Epoch")
    plt.ylabel("Accuracy")
    plt.title(name + " - Accuracy")
    plt.legend()

    plt.tight_layout()
    plt.savefig(os.path.join(out_dir, name + "_learning_curves.png"), dpi=120)
    plt.close()


# Train one baseline model
def train_one(name, number, config, train_df, val_df):
    print("\n" + "=" * 60)
    print(f"Training baseline {number}: {name}")
    print("=" * 60)

    # Same seed for every model, so the comparison is fair
    tf.keras.utils.set_random_seed(config["seed"])

    # Load the data with this model's own preprocessing
    preprocess = get_preprocess(name)
    train_ds = make_dataset(train_df, config, preprocess, training=True)
    val_ds = make_dataset(val_df, config, preprocess, training=False)

    # Build the model
    model = build_model(name, config["image_size"])

    # Compile the model
    # Binary cross-entropy because we have 2 classes (real / fake)
    model.compile(optimizer=Adam(learning_rate=config["learning_rate"]),
                  loss="binary_crossentropy",
                  metrics=["accuracy", tf.keras.metrics.AUC(name="auc")])

    # File names
    exp_dir = config["experiments_dir"]
    ckpt_path = os.path.join(exp_dir, f"{name}_checkpoint.weights.h5")
    final_path = os.path.join(config["baselines_dir"], f"baseline_{number}_{name}_best.keras")

    # Callbacks (same for all 4 models)
    callbacks = [
        # Stop when validation loss stops improving, and go back to the best epoch
        EarlyStopping(monitor="val_loss", patience=config["patience"], restore_best_weights=True),
        # Save the best weights during training (best-checkpoint callback)
        ModelCheckpoint(ckpt_path, monitor="val_loss", save_best_only=True, save_weights_only=True),
        # Save loss/accuracy of every epoch to a CSV file
        CSVLogger(os.path.join(exp_dir, f"{name}_history.csv")),
    ]

    # Train the model
    start = time.time()
    history = model.fit(train_ds,
                        validation_data=val_ds,
                        epochs=config["epochs"],
                        callbacks=callbacks,
                        verbose=2)   # one line per epoch (clean Kaggle logs)
    train_minutes = (time.time() - start) / 60

    # Load the best weights saved by the checkpoint
    model.load_weights(ckpt_path)

    # Save the final best model WITHOUT the optimizer state (file is ~3x smaller).
    # We build a fresh, uncompiled copy of the model and give it the best weights.
    # (built with weights="imagenet" so EfficientNet keeps its input-scaling layer)
    clean_model = build_model(name, config["image_size"])
    clean_model.set_weights(model.get_weights())
    clean_model.save(final_path)
    os.remove(ckpt_path)   # the temporary checkpoint is not needed anymore

    # Find the best epoch (lowest validation loss)
    val_loss = history.history["val_loss"]
    best_epoch = int(np.argmin(val_loss)) + 1

    # Draw learning curves
    plot_learning_curves(history.history, name, exp_dir)

    # Information for the weights manifest
    info = {
        "filename": os.path.basename(final_path),
        "path": final_path,
        "framework": f"TensorFlow {tf.__version__} / Keras",
        "parameters": int(model.count_params()),
        "parameters_millions": round(model.count_params() / 1e6, 2),
        "size_mb": round(os.path.getsize(final_path) / (1024 * 1024), 2),
        "best_val_epoch": best_epoch,
        "epochs_run": len(val_loss),
        "best_val_loss": round(float(val_loss[best_epoch - 1]), 4),
        "best_val_accuracy": round(float(history.history["val_accuracy"][best_epoch - 1]), 4),
        "train_time_minutes": round(train_minutes, 1),
        "pretrained_on": "ImageNet",
    }
    print(f"Saved {final_path}  ({info['size_mb']} MB, best epoch {best_epoch})")
    return info


# Main program
if __name__ == "__main__":
    config = load_config()

    # Mixed precision makes training faster on Kaggle GPUs
    if config["mixed_precision"] and tf.config.list_physical_devices("GPU"):
        tf.keras.mixed_precision.set_global_policy("mixed_float16")

    # Make sure output folders exist
    os.makedirs(config["baselines_dir"], exist_ok=True)
    os.makedirs(config["experiments_dir"], exist_ok=True)

    # Print which device is used
    print("GPUs:", tf.config.list_physical_devices("GPU"))

    # Load the SAME split made by data_pipeline.py
    train_df = load_split(config, "train")
    val_df = load_split(config, "val")
    print("Train images:", len(train_df), " Validation images:", len(val_df))

    # Which models to train (all 4, or only the ones written after the command)
    names = config["baselines"]
    if len(sys.argv) > 1:
        names = sys.argv[1:]

    # Train each model and update the manifest after each one
    manifest = read_manifest(config["manifest_path"])
    for name in names:
        number = config["baselines"].index(name) + 1
        manifest[name] = train_one(name, number, config, train_df, val_df)
        with open(config["manifest_path"], "w") as f:
            json.dump(manifest, f, indent=2)

    print("\nAll done. Manifest saved to", config["manifest_path"])
