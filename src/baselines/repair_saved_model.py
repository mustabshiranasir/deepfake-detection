# ===============================================================
# Repair a saved baseline file  (src/baselines/repair_saved_model.py)
# ---------------------------------------------------------------
# Why this file exists:
#   For EfficientNet, Keras adds one extra input-scaling layer ONLY
#   when the model is built with weights="imagenet". The first version
#   of train_baselines.py saved a copy built with weights=None, so the
#   saved EfficientNet file was missing that layer and scaled the
#   test images wrongly (it predicted "real" too often).
#   The learned weights are fine. This script puts them into a correctly
#   built model and saves it again. No retraining is needed.
#
# Run it from the project folder:
#   python -m src.baselines.repair_saved_model efficientnetb0
# ===============================================================

# Import necessary libraries
import os
import sys
import json
import tensorflow as tf

from src.data_pipeline import load_config
from src.baselines.models import build_model


config = load_config()

# Read the manifest to find the saved file
with open(config["manifest_path"]) as f:
    manifest = json.load(f)

# Which models to repair (default: efficientnetb0)
names = sys.argv[1:] if len(sys.argv) > 1 else ["efficientnetb0"]

for name in names:
    path = manifest[name]["path"]

    # Load the saved (wrongly built) model, only to read its learned weights
    old_model = tf.keras.models.load_model(path)

    # Build the model correctly (weights="imagenet" adds the missing layer)
    new_model = build_model(name, config["image_size"], weights="imagenet")

    # Copy the learned weights into the correct model and save it
    new_model.set_weights(old_model.get_weights())
    new_model.save(path)

    # Update file size in the manifest
    manifest[name]["size_mb"] = round(os.path.getsize(path) / (1024 * 1024), 2)
    print("Repaired and saved", path)

with open(config["manifest_path"], "w") as f:
    json.dump(manifest, f, indent=2)
