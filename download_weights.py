# ===============================================================
# Download the trained weights  (download_weights.py)
# ---------------------------------------------------------------
# The .keras files are too big for normal git, so they are attached
# to GitHub Releases:
#   - the 4 baselines        -> release "v1.0-lab3"
#   - the proposed model     -> release "v2.0-lab4"
#   - the ablation variants  -> release "v2.0-lab4" (optional)
# This script downloads every file listed in weights_manifest.json
# that is not on disk yet, into the folder written in the manifest.
#
# Run it from the project folder:
#   python download_weights.py              (models of the manifest)
#   python download_weights.py ablations    (also the 4 ablation files)
# ===============================================================

# Import necessary libraries
import os
import sys
import json
import urllib.request
import yaml

# Read settings
with open("configs/config.yaml") as f:
    config = yaml.safe_load(f)

# Read the list of weight files from the manifest
with open(config["manifest_path"]) as f:
    manifest = json.load(f)

# List of (release tag, file path) to download
files = []
for name, info in manifest.items():
    tag = info.get("release_tag", config["release_tag"])   # baselines: v1.0-lab3
    files.append((tag, info["path"]))

# Optional: the ablation models
if "ablations" in sys.argv[1:]:
    for key in ["A", "B", "C", "D"]:
        path = os.path.join(config["ablations_dir"], f"ablation_{key}.keras")
        files.append((config["release_tag_lab4"], path))

# Download every file from its release page
for tag, out_path in files:
    if os.path.exists(out_path):
        print("Already there:", out_path)
        continue
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    url = (f"https://github.com/{config['github_repo']}/releases/download/"
           f"{tag}/{os.path.basename(out_path)}")
    print("Downloading", url)
    try:
        urllib.request.urlretrieve(url, out_path)
        print("Saved", out_path, f"({os.path.getsize(out_path) / 1e6:.1f} MB)")
    except Exception as error:
        print("  Could not download it:", error)
