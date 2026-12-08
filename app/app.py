# ===============================================================
# Module 7: Web App  (app/app.py)
# ---------------------------------------------------------------
# A Streamlit web app for our deepfake face detector.
#   Tab 1 "Detect"     : upload a photo or take one with the camera,
#                        pick a model, get REAL / FAKE + confidence,
#                        latency, low-confidence warning, Grad-CAM
#   Tab 2 "Benchmarks" : results tables and plots from experiments/
#   Tab 3 "About"      : how the system works
#
# There is NO training code here. All predictions come from
# src/inference.py, which loads the saved weights ONCE.
#
# Run it from the project folder:
#   streamlit run app/app.py
# ===============================================================

# Import necessary libraries
import os
import sys
import glob
import json

# Go to the project folder, so "src" and "saved_models" can be found
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
os.chdir(ROOT)

import pandas as pd
import streamlit as st

from src.inference import ModelPredictor, open_image, ALLOWED_TYPES, LOW_CONFIDENCE


# Page settings
st.set_page_config(page_title="Deepfake Face Detector", page_icon="🕵️", layout="wide")


# Load all models ONCE. Streamlit keeps the result in memory,
# so the models are not loaded again on every click.
@st.cache_resource(show_spinner="Loading the saved models (only once)...")
def load_predictor():
    return ModelPredictor()


predictor = load_predictor()

st.title("🕵️ Deepfake Face Detector")
st.write("Upload a face photo or take one with your camera. "
         "The model tells you if the face is **real** or **AI-generated (fake)**.")

# Stop here if no model files were found
if not predictor.model_names:
    st.error("No saved models were found in saved_models/. "
             "Download the .keras files first (see app/README.md).")
    if predictor.missing:
        st.write("These files are listed in weights_manifest.json but are missing:")
        st.code("\n".join(predictor.missing))
    st.stop()


# ---------------------------------------------------------------
# Sidebar: choose the model
# ---------------------------------------------------------------
st.sidebar.header("Settings")
model_name = st.sidebar.selectbox("Model", predictor.model_names,
                                  format_func=predictor.display_name)
compare_all = st.sidebar.checkbox("Also run the same image through ALL models",
                                  value=False)
st.sidebar.caption(f"Low-confidence warning below {LOW_CONFIDENCE:.0%}.")
if "proposed" not in predictor.model_names:
    st.sidebar.info("The Lab 4 proposed model is not added yet. "
                    "Put it in saved_models/proposed/ and add it to "
                    "weights_manifest.json (see app/README.md).")


# Show one result (label, confidence bar, latency, warning)
def show_result(result):
    if result["prediction"] == "fake":
        st.error("### FAKE (AI-generated)")
    else:
        st.success("### REAL")

    st.write(f"**Confidence:** {result['confidence']:.1%}")
    st.progress(result["confidence"])
    st.write(f"Probability of fake: {result['prob_fake']:.3f}")

    st.metric("Latency (time to predict)", f"{result['latency_ms']} ms")
    st.caption("Model: " + predictor.display_name(result["model"]))

    if result["low_confidence"]:
        st.warning("⚠️ Low confidence: the model is not sure about this image. "
                   "Do not trust this answer too much.")


# ---------------------------------------------------------------
# Tabs
# ---------------------------------------------------------------
tab_detect, tab_bench, tab_about = st.tabs(["🔍 Detect", "📊 Benchmarks", "ℹ️ About"])

# ----- Tab 1: Detect -----
with tab_detect:
    source = st.radio("Image source", ["Upload a photo", "Take a photo with camera"],
                      horizontal=True)
    if source == "Upload a photo":
        uploaded = st.file_uploader("Choose an image", type=ALLOWED_TYPES)
    else:
        uploaded = st.camera_input("Take a photo")

    if uploaded is None:
        st.info("Waiting for an image. Tip: the models were trained on face "
                "photos, so a clear, front-facing face works best.")
    else:
        try:
            image = open_image(uploaded)                  # check the file first
            result = predictor.predict(image, model_name)
        except ValueError as error:
            # Wrong or broken file: show a clear message, no crash
            st.error(f"❌ {error}")
            st.stop()
        except Exception as error:
            st.error("Something went wrong while predicting this image. "
                     "Please try another photo.")
            st.caption(f"Details: {error}")
            st.stop()

        col_img, col_cam, col_res = st.columns([1, 1, 1])
        with col_img:
            st.subheader("Your image")
            st.image(image, width="stretch")
        with col_cam:
            st.subheader("Grad-CAM")
            if result["explanation"] is not None:
                st.image(result["explanation"], width="stretch")
                st.caption("Red/yellow = areas the model looked at most.")
            else:
                st.info("Grad-CAM is not available for this model.")
        with col_res:
            st.subheader("Result")
            show_result(result)

        # Run the same image through every model (baseline vs proposed)
        if compare_all:
            st.subheader("Same image, all models")
            rows = []
            for name in predictor.model_names:
                r = predictor.predict(image, name, explain=False)
                rows.append({
                    "Model": predictor.display_name(name),
                    "Prediction": r["prediction"].upper(),
                    "Confidence": f"{r['confidence']:.1%}",
                    "Prob. fake": r["prob_fake"],
                    "Latency (ms)": r["latency_ms"],
                    "Low confidence": "⚠️" if r["low_confidence"] else "",
                })
            st.dataframe(pd.DataFrame(rows), hide_index=True, width="stretch")


# ----- Tab 2: Benchmarks -----
with tab_bench:
    exp_dir = predictor.config["experiments_dir"]

    # Model sizes and training info from the manifest
    st.subheader("Saved models (weights_manifest.json)")
    if predictor.manifest:
        table = pd.DataFrame(predictor.manifest).T
        keep = [c for c in ["filename", "parameters_millions", "size_mb", "best_val_epoch",
                            "best_val_accuracy", "train_time_minutes"] if c in table.columns]
        st.dataframe(table[keep], width="stretch")
    else:
        st.info("weights_manifest.json not found.")

    # Results tables (Lab 3 baselines, Lab 4 comparison and ablation)
    tables = [
        ("Lab 3: baselines on the test set", "lab3_baselines_table.csv"),
        ("Lab 4: baselines vs proposed model", "lab4_master_comparison.csv"),
        ("Lab 4: ablation study", "lab4_ablation_table.csv"),
    ]
    for title, filename in tables:
        st.subheader(title)
        path = os.path.join(exp_dir, filename)
        if os.path.exists(path):
            st.dataframe(pd.read_csv(path), hide_index=True, width="stretch")
        else:
            st.info(f"Not available yet ({path}).")

    # All plots saved in experiments/ (ROC, confusion matrices, curves...)
    st.subheader("Plots")
    plots = sorted(glob.glob(os.path.join(exp_dir, "*.png")))
    if plots:
        cols = st.columns(2)
        for i, plot in enumerate(plots):
            name = os.path.basename(plot).replace(".png", "").replace("_", " ")
            cols[i % 2].image(plot, caption=name, width="stretch")
    else:
        st.info(f"No plots in {exp_dir}/ yet. Copy them from the Kaggle output.")


# ----- Tab 3: About -----
with tab_about:
    st.markdown(f"""
**Task:** decide if a face photo is real (0) or AI-generated / fake (1).

**Data:** 20,000 images from the *140k Real and Fake Faces* dataset
(split 70 / 15 / 15, seed 42).

**How a prediction works:**
1. The photo is checked (is it really an image? is it big enough?).
2. It is resized to {predictor.image_size} x {predictor.image_size} and scaled with the
   model's own ImageNet preprocessing (the same as in training).
3. The model gives one number: the probability that the face is fake.
   If it is 0.5 or more, the answer is FAKE.
4. Confidence = how far the answer is from 50/50. Below {LOW_CONFIDENCE:.0%} we show a warning.
5. Grad-CAM shows which parts of the face pushed the model to its answer.

**Models loaded now:** {", ".join(predictor.display_name(n) for n in predictor.model_names)}
""")
