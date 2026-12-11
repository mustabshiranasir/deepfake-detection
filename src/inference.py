# ===============================================================
# Module 6: Inference Engine  (src/inference.py)
# ---------------------------------------------------------------
# This file ONLY uses saved weights. There is NO training code and
# NO dataset loading here.
#
# ModelPredictor:
#   1. loads every saved model listed in weights_manifest.json ONCE
#      (the Lab 4 proposed model + the 4 Lab 3 baselines; a model
#      whose .keras file is not on disk is simply skipped)
#   2. predict(image, model_name) first finds the face and cuts a
#      square around it, like the training images (src/face_crop.py),
#      then gives back:
#        prediction  -> "real" or "fake"
#        confidence  -> how sure the model is (0.5 to 1.0)
#        latency_ms  -> time to preprocess + predict one image
#        explanation -> Grad-CAM picture (which parts of the face
#                       the model looked at)
#        face_found, crop_note, model_input -> what the face crop did
#
# It only reads: configs/config.yaml, saved_models/weights_manifest.json,
# saved_models/preprocessors/preprocess_config.json and the .keras files.
#
# The web app (Week 3) imports this file.
# Test it alone on one unseen image (uses the proposed model):
#   python src/inference.py path/to/face.jpg
# Use another model:
#   python src/inference.py path/to/face.jpg efficientnetb0
# Every model:
#   python src/inference.py path/to/face.jpg all
# Without the face crop (old behaviour, to compare):
#   python src/inference.py path/to/face.jpg proposed nocrop
# ===============================================================

# Import necessary libraries
import os
import sys
import json
import time

# Make "from src..." work even when this file is run directly
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

import yaml
import numpy as np
import tensorflow as tf
from PIL import Image, ImageOps
import matplotlib
matplotlib.use("Agg")
import matplotlib.cm as cm

from src.baselines.models import get_preprocess
import src.proposed_model   # only registers our CBAM layer so Keras can load the file (no training code)
from src.face_crop import crop_face


# Nice names to show in the web app
DISPLAY_NAMES = {
    "proposed":       "Proposed: EffNet-CBAM-MS (Lab 4)",
    "custom":         "Custom CNN (from scratch)",
    "mobilenetv2":    "Baseline 1: MobileNetV2",
    "efficientnetb0": "Baseline 2: EfficientNet-B0",
    "resnet50":       "Baseline 3: ResNet-50",
    "densenet121":    "Baseline 4: DenseNet-121",
}

# If the model is less sure than this, we show a warning
LOW_CONFIDENCE = 0.70

# Image files we accept
ALLOWED_TYPES = ["jpg", "jpeg", "png", "webp", "bmp"]


# ---------------------------------------------------------------
# Input validation
# ---------------------------------------------------------------
# Open any input (file path, uploaded file or PIL image) as an RGB image.
# If the file is not a real image, we raise ValueError with a clear
# message (the web app shows this message instead of crashing).
def open_image(raw_input):
    if raw_input is None:
        raise ValueError("No image was given. Please upload or take a photo.")

    try:
        if isinstance(raw_input, Image.Image):
            image = raw_input
        else:
            image = Image.open(raw_input)
            image.load()                      # really read the pixels (finds broken files)
    except Exception:
        raise ValueError("This file is not a valid image or it is corrupted. "
                         "Please use a JPG, PNG, WEBP or BMP photo.")

    image = ImageOps.exif_transpose(image)    # phone photos: fix rotation
    image = image.convert("RGB")              # grayscale / PNG with alpha -> RGB

    if image.width < 32 or image.height < 32:
        raise ValueError(f"The image is too small ({image.width}x{image.height} pixels). "
                         "Please use a photo of at least 32x32 pixels.")
    return image


# ---------------------------------------------------------------
# The predictor class
# ---------------------------------------------------------------
class ModelPredictor:

    # Load every saved model ONCE
    def __init__(self, config_path=os.path.join(ROOT, "configs", "config.yaml")):
        with open(config_path) as f:
            self.config = yaml.safe_load(f)
        self.image_size = self.config["image_size"]

        # Read the image size saved by the data pipeline (same as training)
        pre_path = os.path.join(ROOT, self.config["preprocessors_dir"], "preprocess_config.json")
        if os.path.exists(pre_path):
            with open(pre_path) as f:
                self.image_size = json.load(f)["image_size"][0]

        # Read the manifest (list of saved models)
        manifest_path = os.path.join(ROOT, self.config["manifest_path"])
        self.manifest = {}
        if os.path.exists(manifest_path):
            with open(manifest_path) as f:
                self.manifest = json.load(f)

        # Load each model file that exists on disk
        self.models = {}         # name -> keras model
        self.preprocess = {}     # name -> preprocess function
        self.missing = []        # models listed in the manifest but file not found
        for name, info in self.manifest.items():
            path = os.path.join(ROOT, info["path"])
            if not os.path.exists(path):
                self.missing.append(path)
                continue
            print("Loading", path)
            self.models[name] = tf.keras.models.load_model(path, compile=False)

            # Which preprocessing this model needs.
            # Baselines: their own name. Proposed model: "preprocess" in the
            # manifest (for example "efficientnetb0"), or "none" if the model
            # already scales pixels inside itself.
            pre_name = info.get("preprocess", name)
            if pre_name == "none":
                self.preprocess[name] = lambda x: x
            else:
                self.preprocess[name] = get_preprocess(pre_name)

            # Warm-up: the first prediction is always slow, do it now
            self.predict_probability(name, Image.new("RGB", (self.image_size, self.image_size)))

        # Put the proposed model first in the list, then the baselines
        self.model_names = [n for n in self.models if n == "proposed"]
        self.model_names += [n for n in self.models if n != "proposed"]

    # Nice name for the web app
    def display_name(self, name):
        return DISPLAY_NAMES.get(name, name)

    # Turn a PIL image into the input tensor (1, 224, 224, 3)
    def make_input(self, name, image):
        image = image.resize((self.image_size, self.image_size), Image.BILINEAR)
        x = np.asarray(image, dtype="float32")        # pixels 0-255, like in training
        x = np.expand_dims(x, 0)                      # add batch dimension
        return self.preprocess[name](x)

    # Probability that the image is fake (one number between 0 and 1)
    def predict_probability(self, name, image):
        x = self.make_input(name, image)
        prob = self.models[name](x, training=False)
        return float(prob[0][0])

    # Main function: predict one image with one model
    #   crop=True : find the face and cut a square around it first
    def predict(self, raw_input, model_name=None, explain=True, crop=True):
        if model_name is None:
            model_name = self.model_names[0]
        if model_name not in self.models:
            raise ValueError(f"Model '{model_name}' is not loaded.")

        image = open_image(raw_input)                 # validation

        # Time only preprocessing + prediction (not Grad-CAM)
        start = time.perf_counter()

        # Face crop: make the photo look like a training image
        # (square, face filling most of it). See src/face_crop.py
        if crop:
            image, crop_info = crop_face(image)
        else:
            crop_info = {"face_found": None, "note": "Face crop switched off: whole photo used."}

        prob_fake = self.predict_probability(model_name, image)
        latency_ms = (time.perf_counter() - start) * 1000

        prediction = "fake" if prob_fake >= 0.5 else "real"
        confidence = prob_fake if prediction == "fake" else 1 - prob_fake

        # Grad-CAM picture (if it fails, we still give the prediction)
        explanation = None
        if explain:
            try:
                explanation = self.grad_cam(model_name, image, prediction)
            except Exception as error:
                print("Grad-CAM failed:", error)

        return {
            "prediction": prediction,
            "confidence": round(confidence, 4),
            "prob_fake": round(prob_fake, 4),
            "latency_ms": round(latency_ms, 1),
            "low_confidence": confidence < LOW_CONFIDENCE,
            "explanation": explanation,
            "model": model_name,
            "face_found": crop_info["face_found"],   # True / False (None = crop off)
            "crop_note": crop_info["note"],          # short text for the web app
            "model_input": image,                    # the (cropped) picture the model saw
        }

    # -----------------------------------------------------------
    # Grad-CAM: which parts of the image made the model decide?
    # -----------------------------------------------------------
    def grad_cam(self, name, image, prediction):
        x = tf.convert_to_tensor(self.make_input(name, image))
        return grad_cam_overlay(self.models[name], x, image, prediction)


# ---------------------------------------------------------------
# Grad-CAM (also used by compare_models.py for the failure cases)
# ---------------------------------------------------------------
# Idea: take the last convolution feature maps, see how much each
# map changes the output (the gradient), and add the maps together
# using these gradients as weights. Bright areas = important areas.
#   model      : a loaded keras model
#   x          : the preprocessed input, shape (1, 224, 224, 3)
#   image      : the original PIL image (for the overlay)
#   prediction : "fake" or "real" (the class we explain)
def grad_cam_overlay(model, x, image, prediction):
    first = model.layers[0]
    layer_names = [l.name for l in model.layers]

    with tf.GradientTape() as tape:
        if "gradcam_features" in layer_names:
            # Our proposed model: the attended 7x7x1280 features (after CBAM)
            maps_tensor = model.get_layer("gradcam_features").output
            feature_model = tf.keras.Model(model.inputs, [maps_tensor, model.output])
            feature_maps, out = feature_model(x, training=False)
        elif isinstance(first, tf.keras.Model):
            # Our baselines: [pretrained CNN] -> Dropout -> Dense
            # The CNN ends with average pooling, so the feature maps are
            # the input of its last layer.
            if len(first.output.shape) == 4:
                maps_tensor = first.output
            else:
                maps_tensor = first.layers[-1].input
            feature_model = tf.keras.Model(first.inputs, [maps_tensor, first.output])
            feature_maps, out = feature_model(x, training=False)
            for layer in model.layers[1:]:        # the rest of our model (the head)
                out = layer(out, training=False)
        else:
            # Any other model: use the last layer that gives 4D feature maps
            last_conv = [l for l in model.layers if len(l.output.shape) == 4][-1]
            feature_model = tf.keras.Model(model.inputs, [last_conv.output, model.output])
            feature_maps, out = feature_model(x, training=False)

        prob_fake = tf.cast(out[:, 0], tf.float32)
        # Explain the class that was predicted
        target = prob_fake if prediction == "fake" else 1 - prob_fake

    grads = tape.gradient(target, feature_maps)
    feature_maps = tf.cast(feature_maps, tf.float32)[0]   # (h, w, channels)
    grads = tf.cast(grads, tf.float32)[0]

    weights = tf.reduce_mean(grads, axis=(0, 1))           # one weight per channel
    heatmap = tf.reduce_sum(feature_maps * weights, axis=-1)
    heatmap = tf.nn.relu(heatmap)                          # keep positive evidence only
    heatmap = heatmap / (tf.reduce_max(heatmap) + 1e-8)    # scale to 0-1
    heatmap = heatmap.numpy()

    # Colour the heatmap and put it on top of the photo
    heatmap = Image.fromarray(np.uint8(heatmap * 255)).resize(image.size, Image.BILINEAR)
    colored = cm.jet(np.asarray(heatmap) / 255.0)[:, :, :3]   # RGB 0-1
    photo = np.asarray(image, dtype="float32") / 255.0
    overlay = 0.6 * photo + 0.4 * colored
    return Image.fromarray(np.uint8(overlay * 255))


# This part runs only when you call: python src/inference.py image.jpg
if __name__ == "__main__":
    if len(sys.argv) < 2:
        raise SystemExit("Usage: python src/inference.py path/to/image.jpg [model name | all]")

    predictor = ModelPredictor()
    if not predictor.model_names:
        raise SystemExit("No saved models found. Put the .keras files in saved_models/ first.")

    # Which model(s): the proposed model by default
    choice = sys.argv[2] if len(sys.argv) > 2 else predictor.model_names[0]
    names = predictor.model_names if choice == "all" else [choice]
    use_crop = "nocrop" not in sys.argv[3:]

    out_dir = os.path.join(ROOT, predictor.config["experiments_dir"])
    os.makedirs(out_dir, exist_ok=True)
    print("\nImage:", sys.argv[1])
    for name in names:
        result = predictor.predict(sys.argv[1], name, crop=use_crop)

        # Save the Grad-CAM picture and the cropped input next to the other results
        cam_path = os.path.join(out_dir, f"inference_gradcam_{name}.png")
        if result["explanation"] is not None:
            result["explanation"].save(cam_path)
        result["model_input"].save(os.path.join(out_dir, "inference_model_input.png"))
        print("Face crop:", result["crop_note"])

        print(f"{predictor.display_name(name):<36} -> {result['prediction'].upper():<4} "
              f"confidence={result['confidence']:.3f}  latency={result['latency_ms']} ms"
              f"{'  (LOW CONFIDENCE)' if result['low_confidence'] else ''}")
        print(f"{'':<36}    Grad-CAM saved to {cam_path}")
