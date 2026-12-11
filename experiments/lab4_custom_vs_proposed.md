| Model | Pretrained | Params (M) | Accuracy (%) | Precision (macro) | Recall (macro) | Macro-F1 | ROC-AUC | PR-AUC | Fake recall | Errors (FN/FP) | JPEG-test Acc (%) | Latency (ms) | Train time (min) | Best epoch |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| Custom CNN (from scratch) | no (random start) | 0.98 | 72.5 | 0.7561 | 0.725 | 0.7164 | 0.824 | 0.8313 | 0.5507 | 674/151 | 57.33 | 26.1 | 3.5 | 6 |
| Proposed: EffNet-CBAM-MS | yes (ImageNet) | 4.27 | 98.17 | 0.9819 | 0.9817 | 0.9817 | 0.9975 | 0.9973 | 0.9927 | 11/44 | 92.27 | 387.1 | 14.9 | 9 |
