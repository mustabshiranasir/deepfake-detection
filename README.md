# Deepfake Face Detection — Lab 3 (Baselines)

AIC380 Artificial Neural Networks & Deep Learning, COMSATS Attock, Fall 2026
Group: Mustabshira, Umme Aimen

Task: classify a face photo as **real (0)** or **fake (1)**.

- **Dataset:** 140k Real and Fake Faces (Kaggle). We use a fixed 20,000-image subset (10,000 real + 10,000 fake).
- **Split:** stratified 70 / 15 / 15 (train / validation / test), seed 42. The split lists are saved in `saved_models/preprocessors/`, so Lab 4 reuses the exact same test set.
- **Input tensor:** 224 × 224 × 3 RGB image. **Output:** one sigmoid value, the probability that the image is fake. **Loss:** binary cross-entropy.
- **Baselines (ImageNet pretrained, fully fine-tuned):** MobileNetV2, EfficientNet-B0, ResNet-50, DenseNet-121.
- **Same conditions for all models:** Adam (lr 1e-4), batch 32, up to 10 epochs, early stopping (patience 3), best checkpoint saved on validation loss.

## Folder structure

```
configs/config.yaml              seed, split ratios, hyperparameters, paths
src/data_pipeline.py             M1: find images, stratified split, saved split files
src/baselines/models.py          M2: the 4 baseline models
src/baselines/train_baselines.py M2: trains the 4 models, saves weights + manifest
src/baselines/check_weights.py   reloads saved weights (live demo)
src/metrics.py                   M3: shared test-set metrics (reused in Lab 4)
src/report_results.py            report table + comparison graphs from the metrics CSV
src/baselines/repair_saved_model.py  one-time fix for the first EfficientNet-B0 save
saved_models/preprocessors/      train/val/test split CSVs, class_map.json, preprocess_config.json
saved_models/baselines/          baseline_1..4 *_best.keras (download from the release)
saved_models/weights_manifest.json  file name, params, size (MB), framework, best val epoch
experiments/                     lab3_baselines_table.csv, learning curves, confusion matrices, ROC
download_weights.py              downloads the weights from the v1.0-lab3 release
```

## How to run (from the project folder)

```bash
python -m src.data_pipeline              # 1. make the split
python -m src.baselines.train_baselines  # 2. train all 4 baselines
python -m src.metrics                    # 3. test-set metrics table + plots
python -m src.baselines.check_weights    # 4. reload check
python -m src.report_results             # 5. report table + graphs
```

The model files are bigger than git allows (ResNet-50 is about 90 MB), so they are attached to the GitHub Release `v1.0-lab3`. Run `python download_weights.py` to get them.
