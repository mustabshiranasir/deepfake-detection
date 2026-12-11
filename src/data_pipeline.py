# ===============================================================
# Module 1: Data Pipeline  (src/data_pipeline.py)
# ---------------------------------------------------------------
# What this file does:
#   1. Finds all real and fake face images in the dataset folder
#   2. Picks 10,000 real + 10,000 fake images (fixed seed)
#   3. Splits them 70 / 15 / 15 into Train / Validation / Test
#      using a STRATIFIED split (same real/fake ratio in each part)
#   4. Saves the split lists, class map and preprocessing settings
#      to saved_models/preprocessors/ so Lab 4 uses the SAME test set
#   5. Gives a function make_dataset() that other files use to load
#      images in batches
#
# Lab 4 additions (the Lab 3 split is NOT changed):
#   - strong_aug=True : extra training augmentation for the proposed
#     model (brightness, contrast, saturation, JPEG compression)
#   - perturbed=True  : a fixed "social media" version of the test set
#     (downscaled + JPEG quality 50) to test robustness (Gap G1)
#   - load_split() also works if Kaggle mounts the dataset in a
#     different folder than in Lab 3
#
# Run it from the project folder:
#   python -m src.data_pipeline
# ===============================================================

# Import necessary libraries
import os
import glob
import json
import random

import yaml
import numpy as np
import pandas as pd
import tensorflow as tf
from sklearn.model_selection import train_test_split


# Load the settings from configs/config.yaml
def load_config(path="configs/config.yaml"):
    with open(path) as f:
        return yaml.safe_load(f)


# Class map: fake = 1 (the class we want to detect), real = 0
CLASS_MAP = {"real": 0, "fake": 1}


# Find every image inside folders named "real" or "fake"
def find_images(data_dir):
    images = {"real": [], "fake": []}
    for class_name in images:
        for ext in ["jpg", "jpeg", "png"]:
            # "**" means: look inside every sub-folder too
            pattern = os.path.join(data_dir, "**", class_name, "*." + ext)
            images[class_name] += glob.glob(pattern, recursive=True)
        # Sort so the order is the same on every computer
        images[class_name] = sorted(images[class_name])
    return images


# Make the Train / Validation / Test split and save it
def build_splits(config):
    seed = config["seed"]
    out_dir = config["preprocessors_dir"]
    os.makedirs(out_dir, exist_ok=True)

    # Step 1: find the images
    images = find_images(config["data_dir"])
    print("Images found -> real:", len(images["real"]), " fake:", len(images["fake"]))
    if len(images["real"]) == 0 or len(images["fake"]) == 0:
        raise SystemExit("No images found. Check data_dir in configs/config.yaml")

    # Step 2: pick the same random subset every time (fixed seed)
    n = config["images_per_class"]
    random.seed(seed)
    real = random.sample(images["real"], min(n, len(images["real"])))
    fake = random.sample(images["fake"], min(n, len(images["fake"])))

    # Put paths and labels in one table
    paths = real + fake
    labels = [CLASS_MAP["real"]] * len(real) + [CLASS_MAP["fake"]] * len(fake)
    df = pd.DataFrame({"path": paths, "label": labels})

    # Step 3: stratified split
    # First cut off the test set (15%)
    train_val_df, test_df = train_test_split(
        df, test_size=config["test_ratio"], stratify=df["label"], random_state=seed)

    # Then split the rest into train (70%) and validation (15%)
    val_share = config["val_ratio"] / (config["train_ratio"] + config["val_ratio"])
    train_df, val_df = train_test_split(
        train_val_df, test_size=val_share, stratify=train_val_df["label"], random_state=seed)

    # Safety check: no image may appear in two splits (no leakage)
    assert len(set(train_df.path) & set(val_df.path)) == 0
    assert len(set(train_df.path) & set(test_df.path)) == 0
    assert len(set(val_df.path) & set(test_df.path)) == 0

    # Step 4: save the split lists (these are the locked split indices)
    # We save paths RELATIVE to data_dir, so they also work on another computer
    for name, part in [("train", train_df), ("val", val_df), ("test", test_df)]:
        part = part.copy()
        part["path"] = [os.path.relpath(p, config["data_dir"]) for p in part["path"]]
        part.to_csv(os.path.join(out_dir, name + "_split.csv"), index_label="index")

    # Save the class map
    with open(os.path.join(out_dir, "class_map.json"), "w") as f:
        json.dump(CLASS_MAP, f, indent=2)

    # Save the preprocessing settings
    # Note: we use ImageNet pretrained models, so the pixel scaling is the
    # fixed ImageNet one for each model (nothing is learned from test data)
    preprocess_info = {
        "image_size": [config["image_size"], config["image_size"]],
        "channels": config["channels"],
        "resize_method": "bilinear",
        "input_pixel_range": "0-255 float32, then each model's own keras preprocess_input",
        "train_augmentation": "random horizontal flip (train split only)",
        "seed": seed,
    }
    with open(os.path.join(out_dir, "preprocess_config.json"), "w") as f:
        json.dump(preprocess_info, f, indent=2)

    # Print a split summary (copy this into the report)
    print("\nSplit summary:")
    for name, part in [("Train", train_df), ("Validation", val_df), ("Test", test_df)]:
        n_real = int((part.label == 0).sum())
        n_fake = int((part.label == 1).sum())
        print(f"{name:<11} total={len(part):6d}  real={n_real:6d}  fake={n_fake:6d}")
    print("\nSaved split files to", out_dir)


# Read one split file back (used by training and metrics)
def load_split(config, name):
    csv_path = os.path.join(config["preprocessors_dir"], name + "_split.csv")
    df = pd.read_csv(csv_path)
    df["path"] = [os.path.join(config["data_dir"], p) for p in df["path"]]

    # Kaggle sometimes mounts the same dataset in another folder.
    # If the saved paths do not exist, find the "real_vs_fake" folder
    # again and fix the start of every path (same images, same split).
    if not os.path.exists(df["path"].iloc[0]):
        found = glob.glob(os.path.join(config["data_dir"], "**", "real_vs_fake"), recursive=True)
        if found:
            new_root = found[0]
            df["path"] = [os.path.join(new_root, p.split("real_vs_fake" + os.sep, 1)[-1])
                          for p in df["path"]]
            print("Dataset found in a new folder:", new_root)
        if not os.path.exists(df["path"].iloc[0]):
            raise SystemExit("Images of the split not found. Attach the '140k Real and Fake "
                             "Faces' dataset and check data_dir in configs/config.yaml")
    return df


# Load one image from disk and resize it
def load_image(path, label, image_size):
    image = tf.io.read_file(path)
    image = tf.image.decode_image(image, channels=3, expand_animations=False)
    image = tf.image.resize(image, [image_size, image_size])   # pixels stay 0-255
    return image, label


# Lab 4: stronger augmentation (only for training the proposed model)
# Real-world photos are often darker/brighter and JPEG compressed
# (WhatsApp, Facebook...). The Lab 3 models never saw that and called
# almost every outside photo "real" (Gap G1). So during training we
# randomly change brightness, contrast, colour and JPEG quality.
def strong_augment(image):
    image = tf.image.random_flip_left_right(image)
    image = tf.image.random_brightness(image, max_delta=25.0)       # pixels are 0-255
    image = tf.image.random_contrast(image, 0.8, 1.2)
    image = tf.image.random_saturation(image, 0.8, 1.2)
    image = tf.clip_by_value(image, 0.0, 255.0)
    # JPEG compression with a random quality between 50 and 100
    image = tf.image.random_jpeg_quality(image / 255.0, 50, 100) * 255.0
    return image


# Lab 4: a FIXED "social media" version of an image (no randomness),
# used only to TEST robustness: shrink to half size, enlarge back,
# then save as JPEG with quality 50.
def perturb_image(image):
    size = tf.shape(image)[0]
    image = tf.image.resize(image, [size // 2, size // 2])
    image = tf.image.resize(image, [size, size])
    image = tf.clip_by_value(image, 0.0, 255.0)
    image = tf.image.adjust_jpeg_quality(image / 255.0, 50) * 255.0
    return image


# Build a tf.data dataset that gives images in batches
#   preprocess_fn : the model's own preprocess_input function
#   training      : True only for the train split (shuffle + flip)
#   strong_aug    : Lab 4 - use strong_augment() instead of only flip
#   perturbed     : Lab 4 - test on the fixed "social media" version
def make_dataset(df, config, preprocess_fn, training=False, strong_aug=False, perturbed=False):
    size = config["image_size"]
    ds = tf.data.Dataset.from_tensor_slices((df["path"].values, df["label"].values.astype("float32")))

    # Shuffle only the training data
    if training:
        ds = ds.shuffle(len(df), seed=config["seed"])

    # Read and resize images (in parallel, for speed)
    ds = ds.map(lambda p, y: load_image(p, y, size), num_parallel_calls=tf.data.AUTOTUNE)

    # Augmentation, only on training data
    if training and strong_aug:
        ds = ds.map(lambda x, y: (strong_augment(x), y), num_parallel_calls=tf.data.AUTOTUNE)
    elif training:
        ds = ds.map(lambda x, y: (tf.image.random_flip_left_right(x), y),
                    num_parallel_calls=tf.data.AUTOTUNE)

    # Robustness test: the same images, compressed like on social media
    if perturbed:
        ds = ds.map(lambda x, y: (perturb_image(x), y), num_parallel_calls=tf.data.AUTOTUNE)

    # JPEG steps forget the image shape, so we tell TensorFlow again
    ds = ds.map(lambda x, y: (tf.ensure_shape(x, [size, size, 3]), y),
                num_parallel_calls=tf.data.AUTOTUNE)

    # Apply the model's own ImageNet preprocessing
    ds = ds.map(lambda x, y: (preprocess_fn(x), y), num_parallel_calls=tf.data.AUTOTUNE)

    # Make batches and load the next batch while the GPU is busy
    ds = ds.batch(config["batch_size"]).prefetch(tf.data.AUTOTUNE)
    return ds


# This part runs only when you call: python -m src.data_pipeline
if __name__ == "__main__":
    config = load_config()
    build_splits(config)
