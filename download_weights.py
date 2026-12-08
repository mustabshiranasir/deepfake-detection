# ===============================================================
# Download the 4 trained baseline weights  (download_weights.py)
# ---------------------------------------------------------------
# The .keras files are too big for normal git (ResNet-50 is ~90 MB),
# so we attach them to the GitHub Release "v1.0-lab3".
# This script downloads them into saved_models/baselines/.
#
# Run it from the project folder:
#   python download_weights.py
# ===============================================================

# Import necessary libraries
import os
import json
import urllib.request
import yaml

# Read settings
with open("configs/config.yaml") as f:
    config = yaml.safe_load(f)

# Read the list of weight files from the manifest
with open(config["manifest_path"]) as f:
    manifest = json.load(f)

os.makedirs(config["baselines_dir"], exist_ok=True)

# Download every file from the release page
for name, info in manifest.items():
    url = (f"https://github.com/{config['github_repo']}/releases/download/"
           f"{config['release_tag']}/{info['filename']}")
    out_path = os.path.join(config["baselines_dir"], info["filename"])
    if os.path.exists(out_path):
        print("Already there:", out_path)
        continue
    print("Downloading", url)
    urllib.request.urlretrieve(url, out_path)
    print("Saved", out_path, f"({os.path.getsize(out_path) / 1e6:.1f} MB)")
