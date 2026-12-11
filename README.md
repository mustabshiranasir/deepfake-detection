# Deepfake Face Detection (AIC380 Semester Project)

AIC380 Artificial Neural Networks & Deep Learning, COMSATS University Islamabad, Attock Campus, Fall 2026
Instructor: Maryam Bibi | Group: Mustabshira, Umme Aimen

Task: classify a face photo as **real (0)** or **AI-generated fake (1)**.

| Phase | What | Release |
|---|---|---|
| Lab 3 | Data pipeline, 4 pretrained baselines, shared metrics | `v1.0-lab3` |
| Lab 4 | Proposed model EffNet-CBAM-MS, ablation study, master comparison, inference engine | `v2.0-lab4` |
| Week 3 | Web application (uses `src/inference.py`) | `v3.0-terminal` |

## Dataset and split

- **Dataset:** [140k Real and Fake Faces](https://www.kaggle.com/datasets/xhlulu/140k-real-and-fake-faces) (70k real FFHQ photos, 70k StyleGAN faces).
- **Subset:** 20,000 images (10,000 real + 10,000 fake), picked with seed 42.
- **Split:** stratified 70 / 15 / 15 → train 14,000, validation 3,000, test 3,000. The split files are saved in `saved_models/preprocessors/`, so every model uses exactly the same test set.
- **Input:** 224 × 224 × 3 RGB image. **Output:** one sigmoid value, the probability that the face is fake (≥ 0.5 → fake).

## Models

| Model | Type | Params (M) | File |
|---|---|---|---|
| MobileNetV2 | Baseline 1, ImageNet, fine-tuned | 2.26 | `saved_models/baselines/baseline_1_mobilenetv2_best.keras` |
| EfficientNet-B0 | Baseline 2, ImageNet, fine-tuned | 4.05 | `saved_models/baselines/baseline_2_efficientnetb0_best.keras` |
| ResNet-50 | Baseline 3, ImageNet, fine-tuned | 23.59 | `saved_models/baselines/baseline_3_resnet50_best.keras` |
| DenseNet-121 | Baseline 4, ImageNet, fine-tuned | 7.04 | `saved_models/baselines/baseline_4_densenet121_best.keras` |
| **EffNet-CBAM-MS** | **Proposed (ours)** | 4.27 | `saved_models/proposed/best_model.keras` |
| Custom CNN | 5-block CNN trained from scratch (for comparison) | 0.98 | `saved_models/custom/custom_cnn.keras` |

**Proposed model, EffNet-CBAM-MS:** an EfficientNet-B0 backbone with
1. **CBAM attention** (channel + spatial) with a residual path on the 7×7×1280 features,
2. **multi-scale skip fusion** of the 14×14×112 mid-level features (`block5c_add` → 1×1 Conv 128 → pooled, concatenated with the deep features),
3. **robust training**: label smoothing 0.1 + augmentation with brightness, contrast, saturation and JPEG quality 50–100.

All models share the same budget: Adam (1e-4; custom CNN 1e-3), batch 32, up to 10 epochs, early stopping (patience 3), best checkpoint, mixed precision on a Kaggle T4 GPU.

## Results (test set, 3,000 images)

JPEG-test = the same test images shrunk to half size, enlarged back and saved as JPEG quality 50 (robustness to "social media" compression).

| Model | Acc % | Macro-F1 | ROC-AUC | Fake recall | FN / FP | JPEG-test Acc % | Latency (ms) |
|---|---|---|---|---|---|---|---|
| MobileNetV2 | 98.07 | 0.9807 | 0.9978 | 0.9727 | 41 / 17 | 66.90 | 191.8 |
| EfficientNet-B0* | 99.60 | 0.9960 | 0.9999 | 0.9953 | 7 / 5 | – | 286.8 |
| ResNet-50 | 98.07 | 0.9807 | 0.9983 | 0.9907 | 14 / 44 | 77.10 | 266.7 |
| DenseNet-121 | 97.77 | 0.9777 | 0.9981 | 0.9693 | 46 / 21 | 86.13 | 533.3 |
| Custom CNN (scratch) | 72.50 | 0.7164 | 0.8240 | 0.5507 | 674 / 151 | 57.33 | 27.9 |
| **EffNet-CBAM-MS (ours)** | **98.17** | **0.9817** | 0.9975 | **0.9927** | **11** / 44 | **92.23** | 392.3 |

\*Repaired Lab 3 checkpoint (see `src/baselines/repair_saved_model.py`).

**Ablation study** (one component removed at a time, same split, seed and optimizer):

| Variant | Removed | Acc % | JPEG-test Acc % |
|---|---|---|---|
| A | nothing (full model) | 98.17 | 92.27 |
| B | CBAM attention | 98.77 | 90.67 |
| C | multi-scale fusion | 98.50 | 92.37 |
| D | robust training | 99.23 | 72.60 |

Robust training is what makes the model hold up on compressed images (−19.7 points without it). CBAM adds 1.6 points of robustness. Multi-scale fusion made no measurable difference on this dataset.

All tables and plots are in `experiments/` (`lab4_master_comparison.*`, `lab4_ablation_table.csv`, `lab4_ablation_delta.png`, `lab4_custom_vs_proposed.*`, `lab4_failure_cases.*`, `lab4_architecture_diagram.png`).

## Folder structure

```
configs/config.yaml                 all settings (seed, split, training, Lab 4 options)
src/data_pipeline.py                M1: stratified split, saved split files, tf.data loading, augmentation, JPEG test
src/baselines/models.py             M2: the 4 baseline models
src/baselines/train_baselines.py    M2: trains the baselines, writes the weights manifest
src/baselines/check_weights.py      reloads the saved baselines (live check)
src/baselines/repair_saved_model.py re-saves a baseline with EfficientNet's scaling layer (no retraining)
src/metrics.py                      M3: shared metrics (accuracy, P/R/F1, ROC-AUC, PR-AUC, CM, params, latency)
src/report_results.py               Lab 3 report table and graphs
src/proposed_model.py               M4: EffNet-CBAM-MS + architecture diagram
src/train_proposed.py               M4: trains the proposed model
src/ablation_study.py               M5: ablation variants A-D, table and delta plot
src/compare_models.py               M6: master comparison, ROC/PR, confusion matrices, 5 failure cases
src/custom_cnn.py                   custom CNN from scratch
src/train_custom.py                 trains the custom CNN
src/compare_custom.py               custom CNN vs proposed
src/inference.py                    ModelPredictor: prediction, confidence, latency, Grad-CAM (no training code)
saved_models/preprocessors/         locked split CSVs, class_map.json, preprocess_config.json
saved_models/weights_manifest.json  every saved model: file, params, size, best epoch, release
saved_models/baselines/  proposed/  custom/  ablations/   weight files
experiments/                        results tables, curves and figures
download_weights.py                 downloads the weight files from the GitHub releases
```

## How to run (from the project folder, Kaggle GPU recommended)

```bash
pip install -r requirements.txt
python download_weights.py              # get the saved weights from the releases
python -m src.data_pipeline             # (only to rebuild the split; it is already saved)
python -m src.baselines.train_baselines # Lab 3: train the 4 baselines
python -m src.metrics                   # Lab 3: baseline test metrics
python -m src.proposed_model            # Lab 4: print the model + diagram
python -m src.train_proposed            # Lab 4: train the proposed model
python -m src.train_custom              # extra: train the custom CNN
python -m src.compare_custom            # extra: custom CNN vs proposed
python -m src.ablation_study            # Lab 4: ablation variants A-D
python -m src.compare_models            # Lab 4: master comparison + failure cases
python src/inference.py path/to/face.jpg        # predict one image with the proposed model
python src/inference.py path/to/face.jpg all    # every saved model
```

## Weights (GitHub Releases)

The `.keras` files are too big for normal git, so they are attached to releases. `download_weights.py` puts each file in the folder the manifest lists.

| Release | Files |
|---|---|
| `v1.0-lab3` | `baseline_1_mobilenetv2_best.keras`, `baseline_2_efficientnetb0_best.keras`, `baseline_3_resnet50_best.keras`, `baseline_4_densenet121_best.keras` |
| `v2.0-lab4` | `best_model.keras`, `custom_cnn.keras`, `ablation_A.keras`, `ablation_B.keras`, `ablation_C.keras`, `ablation_D.keras` |

Run `python download_weights.py ablations` to also download the 4 ablation models.

## References

1. V. Jheelan and S. Pudaruth, Computers (MDPI), 14(2):60, 2025. doi:10.3390/computers14020060
2. Reza et al., PLOS ONE, 21(4), 2026. doi:10.1371/journal.pone.0340099
3. Alrahhal et al., Scientific Reports, 16:22623, 2026. doi:10.1038/s41598-026-53464-w
4. Alanazi, Asif and Jain, Human-Intelligent Systems Integration, 2026. doi:10.1007/s42454-026-00089-z
5. Lei et al., Applied Sciences (MDPI), 15(12):6588, 2025. doi:10.3390/app15126588
