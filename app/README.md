# Deepfake Face Detector — Web App (Week 3 terminal project)

This folder is the website. You upload a face photo (or take one with your camera) and it tells you **REAL** or **FAKE (AI-generated)**.

What the app shows for every photo:
- the answer (REAL / FAKE) and a **confidence bar**
- **latency** (how many milliseconds the prediction took)
- a **low-confidence warning** when the model is less than 70% sure
- a **Grad-CAM** picture (which parts of the face the model looked at)
- a **model switcher** (proposed model vs each baseline) and a "run ALL models" option to compare them on the same photo
- a **Benchmarks tab** with the results tables and plots from `experiments/`
- clear error messages for wrong or broken files (no crash)

## How it is connected to the rest of the project

```
app/app.py            the website (Streamlit). No training code here.
   │  imports
   ▼
src/inference.py      ModelPredictor: loads the saved models ONCE,
   │                  predict(image, model) -> prediction, confidence,
   │                  latency_ms, explanation (Grad-CAM)
   │  reads
   ▼
saved_models/weights_manifest.json   which models exist and where
saved_models/baselines/*.keras       the 4 trained baselines (Lab 3)
saved_models/proposed/best_model.keras   your Lab 4 model (later)
saved_models/preprocessors/          image size used in training
experiments/                         tables + plots for the Benchmarks tab
```

So the app always uses the **same preprocessing as training** (each model's own `preprocess_input` from `src/baselines/models.py`).

---

## Step 1. Get the trained weights from Kaggle

When your Kaggle training version is **Complete**:
1. Open the notebook → **Versions** → the finished version → **Output** tab.
2. Download `lab3_results.zip` and unzip it.
3. Copy these into your project folder (replace what is there):
   - `saved_models/baselines/` (the 4 `.keras` files)
   - `saved_models/weights_manifest.json`
   - `saved_models/preprocessors/`
   - `experiments/` (tables and plots, for the Benchmarks tab)

**Or**, once the GitHub release `v1.0-lab3` exists, just run from the project folder:
```
python download_weights.py
```
(You still need `weights_manifest.json` and `experiments/` from GitHub or the zip.)

## Step 2. Install (one time)

Use **Python 3.10, 3.11 or 3.12** (TensorFlow does not always support the newest Python).
Open a terminal **in the project folder** (`deepfake-detection`) and run:

```
python -m venv venv
venv\Scripts\activate          (Windows)
source venv/bin/activate       (Mac / Linux)
pip install -r requirements.txt
```

If `pip install -r requirements.txt` fails because a version is not found, install without versions instead:
```
pip install tensorflow streamlit pyyaml pillow pandas matplotlib scikit-learn
```

Note: Cell 6 of the Kaggle guide rewrites `requirements.txt`. If the `streamlit` line disappears, add it back at the end of the file.

## Step 3. Run the app

From the project folder:
```
streamlit run app/app.py
```
Your browser opens at http://localhost:8501. The first start takes 20–60 seconds (it loads all models once). After that every prediction is fast.

Quick test without the website (Lab 4 requires this command to work):
```
python src/inference.py path/to/some_face.jpg
```

## Step 4 (Lab 4). Add your proposed model

1. Save your best model to `saved_models/proposed/best_model.keras`.
2. Add an entry called `"proposed"` to `saved_models/weights_manifest.json`, for example:
```json
"proposed": {
  "filename": "best_model.keras",
  "path": "saved_models/proposed/best_model.keras",
  "preprocess": "efficientnetb0",
  "parameters_millions": 4.5
}
```
   `preprocess` = which baseline's pixel scaling your model uses (`mobilenetv2`, `efficientnetb0`, `resnet50`, `densenet121`), or `"none"` if your model scales the pixels itself (for example with a `Rescaling` layer).
3. Restart the app. "Proposed model (Lab 4)" now appears first in the model list.
4. Put `lab4_master_comparison.csv` and `lab4_ablation_table.csv` (and your plots) in `experiments/` and they appear in the Benchmarks tab.

## Things to try in the viva (stress test)

- A real photo of yourself with the camera, and an AI face from a site like thispersondoesnotexist.
- A `.txt` file renamed to `.jpg` → the app shows "not a valid image".
- A tiny image (e.g. 10×10) → the app says it is too small.
- A black-and-white or PNG photo → it is converted to RGB and works.
- Turn on "run ALL models" to compare the baselines and the proposed model live.

## Common problems

| Problem | Fix |
|---|---|
| "No saved models were found" | The `.keras` files are not in `saved_models/baselines/`, or `weights_manifest.json` is missing. Do Step 1. |
| `ModuleNotFoundError: src` | Run the command from the project folder, not from inside `app/`. |
| `streamlit` is not recognized | Activate the venv first (Step 2), or run `python -m streamlit run app/app.py`. |
| Camera does not open | Allow camera access in the browser (icon in the address bar). The camera only works on `localhost` or `https`. |
| Very slow first prediction | Normal: TensorFlow warms up. The next ones are fast. |
