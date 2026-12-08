# ===============================================================
# Repair a saved baseline file  (src/baselines/repair_saved_model.py)
# ---------------------------------------------------------------
# For EfficientNet, Keras adds one extra input-scaling layer ONLY when
# the model is built with weights="imagenet". The first save used
# weights=None, so that layer was missing and test images were scaled
# wrongly. The learned weights are fine: this copies them into a
# correctly built model and saves it again. No retraining needed.
#
# Run:  python -m src.baselines.repair_saved_model efficientnetb0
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
    old_model = tf.keras.models.load_model(path)                   # read the learned weights
    new_model = build_model(name, config["image_size"])            # correctly built model
    new_model.set_weights(old_model.get_weights())                 # copy weights across
    new_model.save(path)                                           # save over the old file
    manifest[name]["size_mb"] = round(os.path.getsize(path) / (1024 * 1024), 2)
    print("Repaired and saved", path)

with open(config["manifest_path"], "w") as f:
    json.dump(manifest, f, indent=2)