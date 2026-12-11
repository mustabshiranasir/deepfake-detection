# ===============================================================
# Test: does the face crop help on "Google-style" photos?
# (src/test_face_crop.py)
# ---------------------------------------------------------------
# Google photos are big, not square, and the face is small with a
# lot of background. We SIMULATE such photos from our locked test set:
#   - put the test face (at 35% of the photo height) at a random place
#     on a big 1600 x 1000 background
#   - save it as JPEG quality 75
# Then we predict every photo twice with the proposed model:
#   A) old way: resize the whole photo to 224 x 224 (stretched, tiny face)
#   B) new way: face crop first (src/face_crop.py), then resize
# and compare the accuracy. Results: experiments/face_crop_test.csv
#
# Run it from the project folder (dataset must be attached):
#   python -m src.test_face_crop          (300 test images)
#   python -m src.test_face_crop 1000     (more images)
# ===============================================================

# Import necessary libraries
import os
import sys
import io

import numpy as np
import pandas as pd
from PIL import Image, ImageFilter

from src.data_pipeline import load_config, load_split
from src.inference import ModelPredictor


# Make one "Google-style" photo from a test image
def make_google_style(path, rng):
    face = Image.open(path).convert("RGB")
    # Background: a blurred, stretched piece of random colours (like a room / street)
    noise = rng.integers(0, 255, (10, 16, 3)).astype("uint8")
    background = Image.fromarray(noise).resize((1600, 1000), Image.BICUBIC).filter(ImageFilter.GaussianBlur(30))
    # Face at 35% of the photo height, random position
    size = 350
    x = int(rng.integers(0, 1600 - size))
    y = int(rng.integers(0, 1000 - size))
    background.paste(face.resize((size, size)), (x, y))
    # Save and reload as JPEG quality 75 (like a web photo)
    buffer = io.BytesIO()
    background.save(buffer, format="JPEG", quality=75)
    buffer.seek(0)
    return Image.open(buffer).convert("RGB")


# Main program
if __name__ == "__main__":
    config = load_config()
    n = int(sys.argv[1]) if len(sys.argv) > 1 else 300
    rng = np.random.default_rng(config["seed"])

    # Same number of real and fake images from the locked test set
    test_df = load_split(config, "test")
    sample = pd.concat([test_df[test_df.label == 0].sample(n // 2, random_state=config["seed"]),
                        test_df[test_df.label == 1].sample(n // 2, random_state=config["seed"])])

    predictor = ModelPredictor()
    rows = []
    for i, (path, label) in enumerate(zip(sample["path"], sample["label"])):
        photo = make_google_style(path, rng)
        old = predictor.predict(photo, "proposed", explain=False, crop=False)
        new = predictor.predict(photo, "proposed", explain=False, crop=True)
        truth = "fake" if label == 1 else "real"
        rows.append({"path": path, "true": truth,
                     "old_pred": old["prediction"], "new_pred": new["prediction"],
                     "face_found": new["face_found"]})
        if (i + 1) % 50 == 0:
            print(f"{i + 1}/{n} done")

    df = pd.DataFrame(rows)
    out_path = os.path.join(config["experiments_dir"], "face_crop_test.csv")
    df.to_csv(out_path, index=False)

    # Accuracy, and how often each way says "real"
    for name, col in [("A) whole photo resized (old)", "old_pred"), ("B) face crop first (new)", "new_pred")]:
        acc = (df[col] == df["true"]).mean() * 100
        fake_recall = (df[df.true == "fake"][col] == "fake").mean() * 100
        said_real = (df[col] == "real").mean() * 100
        print(f"{name:<30} accuracy={acc:5.1f}%  fake recall={fake_recall:5.1f}%  said REAL for {said_real:5.1f}% of photos")
    print(f"Face found in {df['face_found'].mean() * 100:.1f}% of photos")
    print("Saved", out_path)
