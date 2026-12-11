# ===============================================================
# Extra: Train the Custom CNN from scratch  (src/train_custom.py)
# ---------------------------------------------------------------
# This file:
#   1. builds our custom CNN (src/custom_cnn.py), random weights
#   2. trains it on the SAME Lab 3 train/validation split with the
#      SAME budget as all other models (batch 32, max 10 epochs,
#      early stopping patience 3, best checkpoint, flip augmentation)
#      Only the learning rate is higher (0.001 instead of 0.0001),
#      because a network that starts from random weights needs
#      bigger steps (0.0001 is for gently fine-tuning pretrained ones).
#   3. saves it to saved_models/custom/custom_cnn.keras
#   4. adds "custom" to saved_models/weights_manifest.json, so
#      compare_models.py and inference.py use it too
#
# Run it from the project folder:
#   python -m src.train_custom
# ===============================================================

# Import necessary libraries
import os
import json
import time

import numpy as np
import tensorflow as tf
from tensorflow.keras.callbacks import EarlyStopping, ModelCheckpoint, CSVLogger
from tensorflow.keras.optimizers import Adam

from src.data_pipeline import load_config, load_split, make_dataset
from src.baselines.train_baselines import read_manifest, plot_learning_curves
from src.custom_cnn import build_custom_cnn

# Settings for the custom CNN
CUSTOM_LEARNING_RATE = 0.001
CUSTOM_DIR = "saved_models/custom"


# No outside preprocessing: the model scales the pixels itself (Rescaling layer)
def no_preprocess(x):
    return x


# Main program
if __name__ == "__main__":
    config = load_config()

    # Mixed precision on GPU (same as all other models)
    if config["mixed_precision"] and tf.config.list_physical_devices("GPU"):
        tf.keras.mixed_precision.set_global_policy("mixed_float16")
    print("GPUs:", tf.config.list_physical_devices("GPU"))

    # Same seed as every other model
    tf.keras.utils.set_random_seed(config["seed"])
    os.makedirs(CUSTOM_DIR, exist_ok=True)
    os.makedirs(config["experiments_dir"], exist_ok=True)

    # Load the SAME split made in Lab 3
    train_df = load_split(config, "train")
    val_df = load_split(config, "val")
    train_ds = make_dataset(train_df, config, no_preprocess, training=True)
    val_ds = make_dataset(val_df, config, no_preprocess, training=False)

    # Build and compile the model
    model = build_custom_cnn(config["image_size"])
    model.summary()
    model.compile(optimizer=Adam(learning_rate=CUSTOM_LEARNING_RATE),
                  loss="binary_crossentropy",
                  metrics=["accuracy", tf.keras.metrics.AUC(name="auc")])

    # File names
    exp_dir = config["experiments_dir"]
    ckpt_path = os.path.join(exp_dir, "custom_cnn_checkpoint.weights.h5")
    final_path = os.path.join(CUSTOM_DIR, "custom_cnn.keras")

    # Callbacks (same as all other models)
    callbacks = [
        EarlyStopping(monitor="val_loss", patience=config["patience"], restore_best_weights=True),
        ModelCheckpoint(ckpt_path, monitor="val_loss", save_best_only=True, save_weights_only=True),
        CSVLogger(os.path.join(exp_dir, "custom_cnn_history.csv")),
    ]

    # Train the model
    start = time.time()
    history = model.fit(train_ds,
                        validation_data=val_ds,
                        epochs=config["epochs"],
                        callbacks=callbacks,
                        verbose=2)
    train_minutes = (time.time() - start) / 60

    # Load the best weights and save a clean copy (without optimizer state)
    model.load_weights(ckpt_path)
    clean_model = build_custom_cnn(config["image_size"])
    clean_model.set_weights(model.get_weights())
    clean_model.save(final_path)
    os.remove(ckpt_path)

    # Best epoch = lowest validation loss
    val_loss = history.history["val_loss"]
    best_epoch = int(np.argmin(val_loss)) + 1
    plot_learning_curves(history.history, "custom_cnn", exp_dir)

    # Add the custom CNN to the weights manifest
    info = {
        "filename": os.path.basename(final_path),
        "path": final_path,
        "display_name": "Custom CNN (from scratch)",
        "framework": f"TensorFlow {tf.__version__} / Keras",
        "parameters": int(model.count_params()),
        "parameters_millions": round(model.count_params() / 1e6, 2),
        "size_mb": round(os.path.getsize(final_path) / (1024 * 1024), 2),
        "best_val_epoch": best_epoch,
        "epochs_run": len(val_loss),
        "best_val_loss": round(float(val_loss[best_epoch - 1]), 4),
        "best_val_accuracy": round(float(history.history["val_accuracy"][best_epoch - 1]), 4),
        "train_time_minutes": round(train_minutes, 1),
        "learning_rate": CUSTOM_LEARNING_RATE,
        "pretrained_on": "none (random weights)",
        "preprocess": "none",                 # the model scales pixels itself
        "release_tag": config["release_tag_lab4"],
    }
    manifest = read_manifest(config["manifest_path"])
    manifest["custom"] = info
    with open(config["manifest_path"], "w") as f:
        json.dump(manifest, f, indent=2)

    print(f"\nSaved {final_path}  ({info['size_mb']} MB, best epoch {best_epoch}, "
          f"val acc {info['best_val_accuracy']})")
    print("Manifest updated:", config["manifest_path"])
