# ===============================================================
# Module 7: Web App  (app/app.py)
# ---------------------------------------------------------------
# A Streamlit web app for our deepfake face detector.
#   Tab 1 "Detect"     : upload a photo, take one with the camera or
#                        pick a test-set sample, choose a model, get
#                        REAL / FAKE + confidence, latency,
#                        low-confidence warning and Grad-CAM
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

# Go to the project folder, so "src" and "saved_models" can be found
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
os.chdir(ROOT)

import pandas as pd
import streamlit as st

from src.inference import ModelPredictor, open_image, ALLOWED_TYPES, LOW_CONFIDENCE


# Page settings
st.set_page_config(page_title="Deepfake Face Detector", page_icon="◐", layout="wide")


# ---------------------------------------------------------------
# Look and feel (CSS). Only colours, fonts and spacing: no logic.
# ---------------------------------------------------------------
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Fraunces:opsz,wght@9..144,400;9..144,600&family=Inter:wght@400;500;600&display=swap');

:root {
    --paper:  #F7F5F0;
    --card:   #FFFFFF;
    --ink:    #17171C;
    --muted:  #6B6A70;
    --line:   #E4E1D9;
    --real:   #1E6B52;
    --real-bg:#E8F2EC;
    --fake:   #A8262F;
    --fake-bg:#F8E9E9;
    --warn:   #8A5A00;
    --warn-bg:#FBF1DC;
}

/* Page */
.stApp { background: var(--paper); color: var(--ink); }
html, body, [class*="css"], .stMarkdown, p, label, li { font-family: 'Inter', sans-serif; }
.block-container { padding-top: 2.2rem; max-width: 1180px; }
#MainMenu, footer, [data-testid="stToolbar"], [data-testid="stDecoration"] { visibility: hidden; }
header[data-testid="stHeader"] { background: transparent; }

/* Headings */
h1, h2, h3 { font-family: 'Fraunces', Georgia, serif !important; color: var(--ink) !important;
             font-weight: 600 !important; letter-spacing: -0.01em; }
h3 { font-size: 1.25rem !important; }

/* Top title block */
.hero-kicker { font-size: 0.78rem; letter-spacing: 0.14em; text-transform: uppercase;
               color: var(--muted); margin-bottom: 0.4rem; }
.hero-title  { font-family: 'Fraunces', Georgia, serif; font-size: 2.9rem; line-height: 1.05;
               font-weight: 600; color: var(--ink); margin: 0; }
.hero-sub    { color: var(--muted); font-size: 1.02rem; margin: 0.7rem 0 1.6rem 0; max-width: 640px; }

/* Sidebar */
[data-testid="stSidebar"] { background: #EFECE4; border-right: 1px solid var(--line); }
[data-testid="stSidebar"] * { color: var(--ink); }
.side-title { font-family: 'Fraunces', Georgia, serif; font-size: 1.3rem; font-weight: 600;
              margin-bottom: 0.2rem; }
.side-note  { font-size: 0.82rem; color: var(--muted); line-height: 1.45; }

/* Tabs */
.stTabs [data-baseweb="tab-list"] { gap: 1.8rem; border-bottom: 1px solid var(--line); }
.stTabs [data-baseweb="tab"] { padding: 0.6rem 0; font-weight: 500; color: var(--muted); }
.stTabs [aria-selected="true"] { color: var(--ink) !important; }
.stTabs [data-baseweb="tab-highlight"] { background: var(--ink); }

/* Panels (cards) */
.panel-label { font-size: 0.72rem; letter-spacing: 0.14em; text-transform: uppercase;
               color: var(--muted); margin: 0.2rem 0 0.6rem 0; font-weight: 600; }
[data-testid="stImage"] img { border-radius: 14px; border: 1px solid var(--line); }
[data-testid="stFileUploaderDropzone"] { background: var(--card); border: 1px dashed #CFCBC0;
                                         border-radius: 14px; }

/* Verdict card */
.verdict { border-radius: 16px; padding: 1.4rem 1.5rem; border: 1px solid; }
.verdict.real { background: var(--real-bg); border-color: #C7DFD2; }
.verdict.fake { background: var(--fake-bg); border-color: #EDCACC; }
.verdict .tag  { font-size: 0.72rem; letter-spacing: 0.14em; text-transform: uppercase;
                 font-weight: 600; color: var(--muted); }
.verdict .word { font-family: 'Fraunces', Georgia, serif; font-size: 2.6rem; font-weight: 600;
                 line-height: 1.1; margin-top: 0.2rem; }
.verdict.real .word { color: var(--real); }
.verdict.fake .word { color: var(--fake); }
.verdict .desc { color: var(--muted); font-size: 0.92rem; margin-top: 0.1rem; }

/* Confidence bar */
.conf-row  { display: flex; justify-content: space-between; margin: 1.3rem 0 0.4rem 0;
             font-size: 0.88rem; color: var(--muted); }
.conf-row b { color: var(--ink); font-weight: 600; }
.conf-track { height: 8px; background: #E9E6DE; border-radius: 99px; overflow: hidden; }
.conf-fill  { height: 100%; border-radius: 99px; }

/* Small number boxes */
.stats { display: grid; grid-template-columns: 1fr 1fr; gap: 0.7rem; margin-top: 1.2rem; }
.stat  { background: var(--card); border: 1px solid var(--line); border-radius: 12px;
         padding: 0.75rem 0.9rem; }
.stat .k { font-size: 0.72rem; letter-spacing: 0.1em; text-transform: uppercase; color: var(--muted); }
.stat .v { font-size: 1.15rem; font-weight: 600; color: var(--ink); margin-top: 0.15rem; }
.model-line { font-size: 0.85rem; color: var(--muted); margin-top: 0.9rem; }

/* Low-confidence warning */
.warn { background: var(--warn-bg); color: var(--warn); border: 1px solid #EED9AE;
        border-radius: 12px; padding: 0.75rem 0.95rem; font-size: 0.88rem; margin-top: 1rem; }

/* Empty state */
.empty { background: var(--card); border: 1px solid var(--line); border-radius: 16px;
         padding: 2.2rem; text-align: center; color: var(--muted); }
.empty b { color: var(--ink); font-family: 'Fraunces', Georgia, serif; font-size: 1.2rem;
           font-weight: 600; display: block; margin-bottom: 0.3rem; }

.caption { font-size: 0.8rem; color: var(--muted); margin-top: 0.4rem; }
hr { border-color: var(--line); }
</style>
""", unsafe_allow_html=True)


# Load all models ONCE. Streamlit keeps the result in memory,
# so the models are not loaded again on every click.
@st.cache_resource(show_spinner="Loading the saved models (only once)...")
def load_predictor():
    return ModelPredictor()


predictor = load_predictor()

# Title block
st.markdown("""
<div class="hero-kicker">AIC380 · Deepfake Face Detection</div>
<div class="hero-title">Is this face real?</div>
<div class="hero-sub">Upload a face photo, take one with your camera or pick a test image.
Our trained models decide if the face is real or AI-generated, and show where they looked.</div>
""", unsafe_allow_html=True)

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
st.sidebar.markdown('<div class="side-title">Settings</div>', unsafe_allow_html=True)
model_name = st.sidebar.selectbox("Model", predictor.model_names,
                                  format_func=predictor.display_name)
compare_all = st.sidebar.checkbox("Compare all models on the same image", value=False)
st.sidebar.markdown(f'<div class="side-note">A warning is shown when the model is less than '
                    f'{LOW_CONFIDENCE:.0%} sure.</div>', unsafe_allow_html=True)
if "proposed" not in predictor.model_names:
    st.sidebar.markdown('<div class="side-note" style="margin-top:0.8rem">The Lab 4 proposed '
                        'model is not added yet. Put it in saved_models/proposed/ and add it '
                        'to weights_manifest.json (see app/README.md).</div>',
                        unsafe_allow_html=True)


# Show one result: verdict card, confidence bar, numbers, warning
def show_result(result):
    is_fake = result["prediction"] == "fake"
    kind = "fake" if is_fake else "real"
    word = "Fake" if is_fake else "Real"
    desc = "This face looks AI-generated." if is_fake else "This face looks like a real photo."
    color = "var(--fake)" if is_fake else "var(--real)"
    percent = result["confidence"] * 100

    html = f"""
<div class="verdict {kind}">
<div class="tag">Verdict</div>
<div class="word">{word}</div>
<div class="desc">{desc}</div>
</div>
<div class="conf-row"><span>Confidence</span><b>{percent:.1f}%</b></div>
<div class="conf-track"><div class="conf-fill" style="width:{percent:.1f}%; background:{color}"></div></div>
<div class="stats">
<div class="stat"><div class="k">Latency</div><div class="v">{result['latency_ms']} ms</div></div>
<div class="stat"><div class="k">Prob. fake</div><div class="v">{result['prob_fake']:.3f}</div></div>
</div>
<div class="model-line">Model: {predictor.display_name(result['model'])}</div>
"""
    if result["low_confidence"]:
        html += ('<div class="warn"><b>Low confidence.</b> The model is not sure about this '
                 'image, so treat this answer with care.</div>')
    st.markdown(html, unsafe_allow_html=True)


# Small grey label above a column
def panel_label(text):
    st.markdown(f'<div class="panel-label">{text}</div>', unsafe_allow_html=True)


# ---------------------------------------------------------------
# Tabs
# ---------------------------------------------------------------
tab_detect, tab_bench, tab_about = st.tabs(["Detect", "Benchmarks", "About"])

# ----- Tab 1: Detect -----
with tab_detect:
    # Test-set images saved in app/samples/real and app/samples/fake (optional)
    sample_files = sorted(glob.glob(os.path.join("app", "samples", "*", "*.*")))

    sources = ["Upload a photo", "Take a photo with camera"]
    if sample_files:
        sources.append("Use a test-set sample")
    source = st.radio("Image source", sources, horizontal=True, label_visibility="collapsed")

    if source == "Upload a photo":
        uploaded = st.file_uploader("Choose an image", type=ALLOWED_TYPES,
                                    label_visibility="collapsed")
    elif source == "Take a photo with camera":
        uploaded = st.camera_input("Take a photo", label_visibility="collapsed")
    else:
        # The folder name (real / fake) is the true answer
        uploaded = st.selectbox("Sample image", sample_files,
                                format_func=lambda p: os.path.relpath(p, os.path.join("app", "samples")))
        st.markdown('<div class="caption">The folder name (real / fake) is the true answer '
                    'for this image.</div>', unsafe_allow_html=True)

    st.write("")

    if uploaded is None:
        st.markdown("""
<div class="empty"><b>Waiting for an image</b>
The models learned from the 140k Real and Fake Faces dataset: close-up face photos,
with fakes made by StyleGAN. Images from other AI tools may not be detected.</div>
""", unsafe_allow_html=True)
    else:
        try:
            image = open_image(uploaded)                  # check the file first
            result = predictor.predict(image, model_name)
        except ValueError as error:
            # Wrong or broken file: show a clear message, no crash
            st.error(str(error))
            st.stop()
        except Exception as error:
            st.error("Something went wrong while predicting this image. "
                     "Please try another photo.")
            st.caption(f"Details: {error}")
            st.stop()

        col_img, col_cam, col_res = st.columns([1, 1, 1], gap="large")
        with col_img:
            panel_label("Your image")
            st.image(image, width="stretch")
        with col_cam:
            panel_label("Grad-CAM")
            if result["explanation"] is not None:
                st.image(result["explanation"], width="stretch")
                st.markdown('<div class="caption">Warm colours show where the model looked most.</div>',
                            unsafe_allow_html=True)
            else:
                st.info("Grad-CAM is not available for this model.")
        with col_res:
            panel_label("Result")
            show_result(result)

        # Run the same image through every model (baseline vs proposed)
        if compare_all:
            st.write("")
            st.markdown("### Same image, all models")
            rows = []
            for name in predictor.model_names:
                r = predictor.predict(image, name, explain=False)
                rows.append({
                    "Model": predictor.display_name(name),
                    "Prediction": r["prediction"].upper(),
                    "Confidence": f"{r['confidence']:.1%}",
                    "Prob. fake": r["prob_fake"],
                    "Latency (ms)": r["latency_ms"],
                    "Low confidence": "Yes" if r["low_confidence"] else "",
                })
            st.dataframe(pd.DataFrame(rows), hide_index=True, width="stretch")


# ----- Tab 2: Benchmarks -----
with tab_bench:
    exp_dir = predictor.config["experiments_dir"]

    # Model sizes and training info from the manifest
    st.markdown("### Saved models")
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
        st.markdown(f"### {title}")
        path = os.path.join(exp_dir, filename)
        if os.path.exists(path):
            st.dataframe(pd.read_csv(path), hide_index=True, width="stretch")
        else:
            st.markdown(f'<div class="caption">Not available yet ({path}).</div>',
                        unsafe_allow_html=True)

    # All plots saved in experiments/ (ROC, confusion matrices, curves...)
    st.markdown("### Plots")
    plots = sorted(glob.glob(os.path.join(exp_dir, "*.png")))
    if plots:
        cols = st.columns(2, gap="large")
        for i, plot in enumerate(plots):
            name = os.path.basename(plot).replace(".png", "").replace("_", " ")
            cols[i % 2].image(plot, caption=name, width="stretch")
    else:
        st.markdown(f'<div class="caption">No plots in {exp_dir}/ yet. '
                    'Copy them from the Kaggle output.</div>', unsafe_allow_html=True)


# ----- Tab 3: About -----
with tab_about:
    st.markdown(f"""
### How it works

**Task.** Decide if a face photo is real (0) or AI-generated / fake (1).

**Data.** 20,000 images from the *140k Real and Fake Faces* dataset
(split 70 / 15 / 15, seed 42).

**How a prediction works.**
1. The photo is checked (is it really an image? is it big enough?).
2. It is resized to {predictor.image_size} × {predictor.image_size} and scaled with the
   model's own ImageNet preprocessing (the same as in training).
3. The model gives one number: the probability that the face is fake.
   If it is 0.5 or more, the answer is Fake.
4. Confidence = how far the answer is from 50/50. Below {LOW_CONFIDENCE:.0%} we show a warning.
5. Grad-CAM shows which parts of the face pushed the model to its answer.

**Models loaded now.** {", ".join(predictor.display_name(n) for n in predictor.model_names)}
""")
