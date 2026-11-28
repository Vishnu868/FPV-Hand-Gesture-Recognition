# Results

These are real-data results on the HaGRIDv2 subset: 8 classes, with 3,600 train / 600 val / 1,200 test images and a person-disjoint split. All of them are produced by `bash scripts/run_all.sh`.

| Path | Contents |
|---|---|
| `summary.json` | Every experiment's test metrics in one file |
| `main/` | **README pipeline**, with KNN, SVM, RF and MLP on tuned HSV thresholds |
| `readme_default_thresholds/` | The same four classifiers with the README's default HSV thresholds |
| `baselines/`, `baseline_rawpix/`, `baseline_grayhog/` | Majority / stratified chance, raw-pixel KNN, and grey-ROI HOG + SVM |
| `oracle_landmark_mask/` | README features on landmark-drawn masks (perfect-segmentation upper bound) |
| `main_noaug_clean/` | SVM trained without augmentation |
| `ablation/<features>/` | SVM on geometry / Hu / geometry+Hu / HOG / all |
| `extension_adaptive_skin/` | Extension A: per-frame adaptive skin model |
| `extension_fusion_grayhog_silhouette/` | Extension B: grey HOG + silhouette features |
| `robustness/` | Accuracy under 10 FPV corruptions, plus an example strip |
| `latency.json` | Per-stage CPU latency per 640 × 480 frame (one thread) |
| `skin_thresholds.json`, `skin_tuning.json` | Tuned HSV thresholds, and segmentation IoU against landmark masks |
| `synthetic/`, `calibration/` | **Synthetic** sanity checks (pipeline, and DLT / checkerboard calibration) |
| `models/` | Trained pipelines (`joblib`: scaler + PCA + classifier, classes, thresholds, method) |
| `train_log.txt` | Full log, including validation scores for every hyper-parameter setting |

Each experiment folder holds three kinds of file:
- `metrics.json`: accuracy with a 95% bootstrap CI, macro precision / recall / F1, balanced accuracy, per-class scores, confusion matrix (including `no_hand`), segmentation success rate, chosen hyper-parameters, and the validation search;
- `classification_report_<model>.txt`;
- `test_pred_<model>.npy`.

Run a saved model:

```bash
python src/predict.py --model results/models/svm.joblib --hagrid-test 16
```
