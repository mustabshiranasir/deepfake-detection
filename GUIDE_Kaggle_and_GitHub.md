# Lab 3 step-by-step guide (Kaggle + GitHub)

Follow the parts in order. Total time: about 30 minutes of clicking, plus 1 to 2 hours of training that runs on its own on Kaggle.

Roles (so both of you have commits):
- **Mustabshira:** data pipeline + metrics (`configs/`, `src/data_pipeline.py`, `src/metrics.py`, `.gitignore`, `requirements.txt`, `README.md`), then the results folder.
- **Umme Aimen:** the 4 baselines (`src/baselines/`, `download_weights.py`), then the manifest, split files and the release with the weights.

---

## Part A. Make the GitHub repository (Mustabshira, 5 min)

1. Sign in at github.com. Click **+** (top right) → **New repository**.
2. Name: `deepfake-detection`. Choose **Public** (Kaggle can then copy it without a password). Tick nothing else. Click **Create repository**.
3. Open **Settings → Collaborators → Add people** and add Umme Aimen's GitHub username. Aimen accepts the invite from the email GitHub sends.
4. Open `configs/config.yaml` on your computer and change this line to your real username:
   `github_repo: YOUR-GITHUB-USERNAME/deepfake-detection`

## Part B. Upload the code, each person from your own account (10 min)

The easy way is the GitHub website. Each upload is one commit, saved under the account that is signed in.

**Mustabshira (signed in to your own account):**
1. In the repo, click **Add file → Upload files**.
2. Drag in: the `configs` folder, the `src` folder **but only these files from it:** `src/__init__.py`, `src/data_pipeline.py`, `src/metrics.py`. Also drag `README.md`, `requirements.txt`, `.gitignore`, and the empty-folder keepers `saved_models/` and `experiments/`.
   (Tip: dragging a folder keeps its path. If your computer hides `.gitignore`, skip it and add it later with **Add file → Create new file**, name `.gitignore`, paste its text.)
3. Commit message: `M1 + M3: config, data pipeline, shared metrics`. Click **Commit changes**.

**Umme Aimen (signed in to your own account):**
1. **Add file → Upload files**. Drag the `src/baselines` folder (keep it inside `src/`: open the `src` folder on GitHub first, then upload the `baselines` folder there) and `download_weights.py` at the top level.
2. Commit message: `M2: four baseline models, training script, reload check`. Click **Commit changes**.

Check: the repo now looks like the tree in `README.md` (except results, which come from Kaggle).

*(If you prefer the command line: `git clone`, copy your files in, `git add <your files>`, `git commit -m "..."`, `git push`. Each person does this on their own laptop with their own `git config user.name` and `user.email`.)*

## Part C. Set up Kaggle (one time, 5 min)

1. Make an account at kaggle.com (whichever of you will run the training).
2. **Phone verification** (needed for GPU and internet): click your profile picture → **Settings** → **Phone Verification** → enter your number and the code.
3. Open the dataset page: search Kaggle for **"140k Real and Fake Faces"** (by xhlulu).
4. Click **Code → New Notebook** on that dataset page. The dataset is attached automatically (you see it under **Input** on the right).
5. On the right panel, **Session options**:
   - **Accelerator:** `GPU T4 x2` (or `GPU P100`).
   - **Internet:** On.

## Part D. Run the code on Kaggle (Kaggle notebook)

Paste each block into its own cell. Replace `YOUR-GITHUB-USERNAME`.

**Cell 1: copy your code from GitHub**
```
!git clone https://github.com/YOUR-GITHUB-USERNAME/deepfake-detection.git
%cd deepfake-detection
```

**Cell 2: check the GPU and the dataset**
```
!nvidia-smi
!ls /kaggle/input
```
You should see a GPU name and the dataset folder.

**Cell 3: make the train/val/test split (about 1 min)**
```
!python -m src.data_pipeline
```
It prints `Images found -> real: 70000 fake: 70000` and the split summary (14,000 / 3,000 / 3,000). Copy that table into the report.

**Cell 4: train the 4 baselines (about 1 to 2 hours in total)**
```
!python -m src.baselines.train_baselines
```

**Cell 5: test-set metrics, plots and reload check**
```
!python -m src.metrics
!python -m src.baselines.check_weights
```

**Cell 6: pin the exact library versions and zip all results**
```
!pip freeze | grep -iE "^(tensorflow|keras|numpy|pandas|scikit-learn|matplotlib|pyyaml|pillow)==" > requirements.txt
!cat requirements.txt
!zip -r /kaggle/working/lab3_results.zip saved_models experiments requirements.txt
```

### Run it in the background (so you can close the laptop)
1. First click **Run All** once and watch Cells 1 to 3 work (stop after Cell 3 starts training if you want: **Cancel run**). This catches typos early.
2. Click **Save Version** (top right) → choose **Save & Run All (Commit)** → **Save**.
3. Kaggle now runs everything on its own, even with the browser closed (limit 12 hours per run; 30 GPU hours per week).
4. Check progress at the notebook's **Versions** list or your Kaggle profile → Code. The log shows one line per epoch.

### Get the results
1. When the version shows **Complete**, open it → **Output** tab.
2. Download `lab3_results.zip` and unzip it on your computer.

If a model crashes for any reason, you can train just that one again:
`!python -m src.baselines.train_baselines resnet50` (the others stay in the manifest).

## Part E. Put the results on GitHub (both)

**Umme Aimen:**
1. **Add file → Upload files**. Drag in `saved_models/weights_manifest.json`, the `saved_models/preprocessors` folder (split CSVs + JSON files), and the new `requirements.txt` from the zip.
2. Commit message: `Add weights manifest, locked split indices, pinned requirements`.

**Mustabshira:**
1. **Add file → Upload files**. Drag in the `experiments` folder (table CSV, learning curves, confusion matrices, ROC plot).
2. Commit message: `Add Lab 3 benchmark table and plots`.

**Do NOT upload the `.keras` files as normal files** (GitHub refuses files over 100 MB, and the website over 25 MB).

## Part F. Make the release v1.0-lab3 with the weights (Umme Aimen)

1. In the repo, click **Releases → Draft a new release**.
2. **Choose a tag** → type `v1.0-lab3` → **Create new tag**.
3. Title: `Lab 3 - Baselines`.
4. Drag the 4 files from `saved_models/baselines/` into the **Attach binaries** box:
   `baseline_1_mobilenetv2_best.keras`, `baseline_2_efficientnetb0_best.keras`, `baseline_3_resnet50_best.keras`, `baseline_4_densenet121_best.keras`.
5. Click **Publish release**. Submit this release link.

Now anyone (and Lab 4) can run `python download_weights.py` to get the weights.

## Part G. The 5-minute live demo in the lab

On Kaggle (same notebook, GPU not even needed):
```
!git clone https://github.com/YOUR-GITHUB-USERNAME/deepfake-detection.git
%cd deepfake-detection
!python download_weights.py
!python -m src.baselines.check_weights
```
It reloads all 4 saved models from `saved_models/baselines/` and prints `reloaded OK`, the parameter count and a real/fake prediction for a test image.

## Common problems

| Problem | Fix |
|---|---|
| `No images found` | In Cell 2 check the dataset is attached (Input panel). |
| `git clone` fails | Internet is Off (Session options) or the phone is not verified, or the repo is private. |
| GPU list is empty `GPUs: []` | Accelerator is set to None. Choose GPU T4 x2. |
| Out of memory | In `configs/config.yaml` set `batch_size: 16`. |
| Error mentioning `mixed_float16` | In `configs/config.yaml` set `mixed_precision: false`. |
