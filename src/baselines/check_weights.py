# ===============================================================
# Live demo: reload the 4 saved baselines  (src/baselines/check_weights.py)
# ---------------------------------------------------------------
# Use this in the 5-minute lab check. It:
#   1. reloads every .keras file listed in weights_manifest.json
#   2. prints its parameter count
#   3. predicts one test image and prints real / fake
#
# Run it from the project folder:
#   python -m src.baselines.check_weights
# ===============================================================

# Import necessary libraries
import json
import tensorflow as tf

from src.data_pipeline import load_config, load_split, load_image
from src.baselines.models import get_preprocess


config = load_config()

# Read the manifest (list of saved models)
with open(config["manifest_path"]) as f:
    manifest = json.load(f)

# Take the first image of the locked test set
test_df = load_split(config, "test")
path = test_df["path"].iloc[0]
true_label = "fake" if test_df["label"].iloc[0] == 1 else "real"
image, _ = load_image(path, 0, config["image_size"])
print("Test image:", path, " true label:", true_label)

# Reload each model and predict the image
for name, info in manifest.items():
    model = tf.keras.models.load_model(info["path"])
    x = get_preprocess(name)(tf.expand_dims(image, 0))     # add batch dimension
    prob_fake = float(model.predict(x, verbose=0)[0][0])
    prediction = "fake" if prob_fake >= 0.5 else "real"
    print(f"{name:<15} reloaded OK | params={model.count_params():,} | "
          f"prediction={prediction} (prob fake={prob_fake:.3f})")
