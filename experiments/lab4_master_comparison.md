| Category | Model | Reference | Params (M) | Accuracy (%) | Precision (macro) | Recall (macro) | Macro-F1 | ROC-AUC | PR-AUC | Latency (ms) | Fake recall | Errors (FN/FP) | JPEG-test Acc (%) | Source |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| Baseline 1 | MobileNetV2 | Jheelan & Pudaruth, Computers 2025 | 2.26 | 98.07 | 0.9808 | 0.9807 | 0.9807 | 0.9978 | 0.9979 | 191.8 | 0.9727 | 41/17 | 66.9 | measured in this run |
| Baseline 2 | EfficientNet-B0 | Reza et al., PLOS ONE 2026 | 4.05 | 63.1 | 0.7877 | 0.631 | 0.5728 | 0.9671 | 0.9688 | 366.2 | 0.262 | 1107/0 | 66.43 | measured in this run |
| Baseline 3 | ResNet-50 | Alrahhal et al., Sci. Reports 2026 | 23.59 | 98.07 | 0.9809 | 0.9807 | 0.9807 | 0.9983 | 0.9984 | 266.7 | 0.9907 | 14/44 | 77.1 | measured in this run |
| Baseline 4 | DenseNet-121 | Jheelan & Pudaruth, Computers 2025 | 7.04 | 97.77 | 0.9778 | 0.9777 | 0.9777 | 0.9981 | 0.9982 | 533.3 | 0.9693 | 46/21 | 86.13 | measured in this run |
| Custom (scratch) | Custom CNN | Our own 5-block CNN, random start (no pretraining) | 0.98 | 72.5 | 0.7561 | 0.725 | 0.7164 | 0.824 | 0.8313 | 27.9 | 0.5507 | 674/151 | 57.33 | measured in this run |
| Proposed (Ours) | EffNet-CBAM-MS | EfficientNet-B0 + CBAM + multi-scale fusion + robust training | 4.27 | 98.17 | 0.9819 | 0.9817 | 0.9817 | 0.9975 | 0.9973 | 392.3 | 0.9927 | 11/44 | 92.23 | measured in this run |
