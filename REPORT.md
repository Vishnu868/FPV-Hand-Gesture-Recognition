# Robust FPV-Based Hand Gesture Recognition with a Classical Computer-Vision Pipeline

**Project Report · Team 12 · Amrita Vishwa Vidyapeetham, Coimbatore**

Dodla Nithya Sai · M. Vishnu Vardhan · P. Sreekar Reddy · S. Beena Reddy

---

## Abstract

We rebuild and evaluate a deterministic, explainable hand-gesture recogniser for first-person-view (FPV, wearable) cameras. The pipeline follows the original project design:

- pinhole camera calibration (Direct Linear Transformation + SVD);
- RGB → HSV conversion and threshold skin segmentation;
- morphological opening and closing;
- Canny edges, contours, convex hull and convexity defects (finger counting);
- Hu moments and a Histogram of Oriented Gradients (HOG) of the hand silhouette;
- four classifiers: K-Nearest Neighbours, an RBF Support Vector Machine, a Random Forest and a Multi-Layer Perceptron.

The original images were lost, so we evaluate on the **real, public HaGRIDv2 dataset**: 5,400 images of 8 static gestures, using its official person-disjoint train / validation / test split. Each image is cropped to a hand-centred region that emulates the FPV framing.

On 1,200 test images of people never seen in training, the README pipeline reaches **54.9% accuracy (macro-F1 55.9%) with the SVM**, the best of the four classifiers. Chance is 12.5%.

Controlled experiments locate the bottleneck precisely:
- The same features computed on a perfect hand mask (drawn from annotated landmarks) reach **98.2%**.
- Fixed-threshold HSV masks overlap the true hand with an IoU of only 0.30 (README thresholds) to 0.37 (thresholds tuned on training data).
- A grey-level HOG baseline that skips segmentation reaches **86.6%**.

Two clearly labelled classical extensions were tested:
- A per-frame **adaptive skin model** (histogram back-projection) lifts the SVM to **61.8%**.
- **Fusing** grey HOG with the silhouette features gives **86.0%**, a tie with grey HOG alone.

All models run far above real-time on one CPU thread (SVM: 4.4 ms per 640 × 480 frame, about 229 FPS).

The original project reported 84.5–93.1% on its own webcam data. Section 9.6 compares those numbers with ours and explains the gap.

## 1. Introduction

Smart glasses and head-mounted cameras need touch-free input. Hand gestures are natural, but recognising them from an egocentric camera is harder than from a fixed one:
- the camera moves with the head;
- the background changes continuously;
- lighting is uncontrolled;
- fingers occlude each other;
- motion blur and scale changes are frequent.

The original project proposed a lightweight alternative to deep networks: distil the pixels into a compact geometric signature that a fast statistical classifier can label within one frame time. This report documents a complete, reproducible rebuild of that system and an honest evaluation on real data.

## 2. Problem Statement

| Static camera (3rd person) | Egocentric camera (1st person) |
|---|---|
| Origin fixed, background static | Origin chaotic, background dynamic |
| Gesture motion is absolute | Hand kinematics must be decoupled from ego-motion |

> Given an FPV frame, classify the static hand posture into one of K gestures within a single frame time (< 16.7 ms for 60 FPS) on a CPU, using a deterministic and explainable pipeline.

## 3. Objectives

1. Implement every stage described in the original README: calibration (DLT + SVD), HSV segmentation, morphology, edges, contours, Hu moments, HOG, and the four classifiers.
2. Choose a real, public dataset that fits the problem, and evaluate without leakage on people unseen during training.
3. Compare the classifiers with accuracy, per-class precision / recall / F1 and confusion matrices, against proper baselines.
4. Measure robustness to egocentric corruptions and real-time cost.
5. Identify the weakest stage and test improvements, reported separately from the README pipeline.

## 4. Dataset

### 4.1 Choice and justification

The team did not remember which dataset was originally used, and their own webcam images were lost. We looked for a real, public, **colour** dataset of **static** hand gestures:

| Candidate | Why it was not used / used |
|---|---|
| EgoGesture (Zhang et al., 2018), egocentric, 83 classes | Requires a signed licence agreement; not downloadable automatically |
| SCUT-Ego-Gesture | Distributed on request only |
| EgoNRG (FG 2026), head-mounted | Monochrome cameras, so colour (HSV) skin segmentation is impossible; host also blocked automated access |
| EgoHands | Hand segmentation only, no gesture classes |
| **HaGRIDv2** (Kapitanov et al.), CC BY-SA 4.0 | **Used.** Real RGB photos, the README's own gesture names (palm, stop, fist, peace, ...), 65,977 people, strong lighting variation, an official person-disjoint split, hand boxes and 21 hand landmarks per hand |

HaGRID images are not head-mounted: the hand faces the camera at 0.5–4 m. We emulate the FPV framing by cropping a **hand-centred square ROI** around each annotated hand. The ROI side is 1.6 × the larger side of the hand box, resized to 160 × 160, so the hand covers roughly 40–60% of the view, as in a wearable camera. This is a documented approximation (see Limitations).

### 4.2 Subset

- **8 classes:** open palm, fist, peace, stop, thumbs up (`like`), OK, one, three.
- **Per class:** 450 train + 75 validation + 150 test images, taken from HaGRID's official `user_id`-based splits, for **5,400 images in total**.
- **Selection rules:** only images whose sole labelled gesture is the target class; at most 2 images per person per split; very tiny hands (box area < 0.3% of the frame) removed; random seed 0.
- **Download:** `scripts/download_hagrid.py` reads the 128 GB `hagridv2_512.zip` remotely with HTTP range requests and extracts only the chosen members. Downloads are resumable, retried with exponential backoff and written atomically. All 5,400 images arrived with 0 failures, about 0.6 GB in total.

![Figure 1. Four random test ROIs per class.](docs/figures/dataset_examples.png)

![Figure 2. Images per class and split. Splits share no person.](docs/figures/dataset_counts.png)

## 5. Methodology

![Figure 3. The pipeline on real test images: three typical successes and one typical failure.](docs/figures/pipeline_stages.png)

### 5.1 Camera model and calibration

The pinhole model with intrinsics K and extrinsics [R | t]:

`s·[u v 1]ᵀ = K [R | t] [X Y Z 1]ᵀ = P [X Y Z 1]ᵀ`, with `K = [[fx, γ, cx], [0, fy, cy], [0, 0, 1]]`.

**DLT:**
- Each correspondence gives two linear equations in the 12 entries of P: `[0ᵀ, −Xᵢᵀ, vᵢXᵢᵀ] p = 0` and `[Xᵢᵀ, 0ᵀ, −uᵢXᵢᵀ] p = 0`.
- With n ≥ 6 non-coplanar points, `A p = 0` (A is 2n × 12) is solved subject to ‖p‖ = 1. The solution is the right singular vector of the smallest singular value, i.e. the SVD null space.
- Points are Hartley-normalised first.
- P is split into K and R by an RQ decomposition of its left 3 × 3 block, and `t = K⁻¹p₄`.

For real cameras, `scripts/calibrate_camera.py --images` runs OpenCV's Zhang checkerboard calibration (6 × 9 inner corners, 25 mm squares), which also estimates lens distortion. It saves `camera.npz`, which `realtime.py` uses to undistort every frame.

### 5.2 HSV conversion and skin mask

With M = max(R, G, B), m = min(R, G, B) and Δ = M − m:
- `V = M`
- `S = Δ/M`
- `H = 60°·((G−B)/Δ mod 6)` if M = R, `60°·((B−R)/Δ + 2)` if M = G, `60°·((R−G)/Δ + 4)` if M = B

Hue and saturation are largely independent of illumination intensity. The deterministic mask (after a 5 × 5 Gaussian blur) is:

`Mask(x, y) = 1  iff  H ∈ [H_min, H_max] ∪ [H_wrap, 180],  S ∈ [S_min, S_max],  V ≥ V_min`

**Threshold tuning** (`scripts/tune_skin.py`):
- For 476 training ROIs we draw a reference hand mask from HaGRID's 21 landmarks: thick polylines along the fingers plus the palm hull.
- We grid-search 384 threshold settings, maximising the mean IoU `|A∩B| / |A∪B|` between the selected skin blob and the reference.
- README defaults: H ∈ [0, 25] ∪ [170, 180], S ∈ [40, 180], V ≥ 50.
- Tuned: H ∈ [0, 15] ∪ [165, 180], S ∈ [20, 180], V ≥ 80.
- The test split was never used for tuning.

### 5.3 Morphology and blob selection

With a 5 × 5 elliptical structuring element B, opening `(A ⊖ B) ⊕ B` removes speckle and closing `(A ⊕ B) ⊖ B` fills holes; each runs 2 iterations.

Among external contours covering ≥ 2% of the ROI, the hand is the blob that maximises `area / (1 + 4d/diag)`, where d is the distance from its centroid to the ROI centre. This favours the central hand over a larger face or wall at the border.

### 5.4 Edges, contours and finger count

- **Sobel:** `G = √(Gx² + Gy²)`, `θ = atan2(Gy, Gx)`. **Canny:** Gaussian smoothing, gradients, non-maximum suppression, then hysteresis (50 / 150). It is run on the normalised silhouette.
- **Area** by the Shoelace formula `A = ½|Σ(xᵢyᵢ₊₁ − xᵢ₊₁yᵢ)|`.
- **Finger count:** a convexity defect is a finger valley if its angle (law of cosines) is below 90° and its depth exceeds 12% of the hand size; k valleys mean k + 1 fingers.
- **Geometry vector (8 values):** log area, log perimeter, solidity, aspect ratio, extent, circularity `4πA/P²`, finger count, Canny edge density.

### 5.5 Hu moments and HOG

- **Hu moments:** the seven invariants computed from normalised central moments `η_pq = μ_pq / μ₀₀^(1+(p+q)/2)`, log-scaled as `−sign(h)·log₁₀|h|`.
- **HOG** of the 128 × 128 silhouette: 9 orientations, 16 × 16 cells, 2 × 2 blocks, L2-Hys normalisation, giving 1,764 values.
- **Final vector:** `F = [8 geometry, 7 Hu, 1,764 HOG]` = **1,779 dimensions**.

### 5.6 Classifiers

The front-end (scaler and PCA) is fitted on training data only, inside a scikit-learn `Pipeline`:
- StandardScaler `x′ = (x − μ)/σ`;
- PCA to 160 components (not used for the Random Forest).

Hyper-parameters were chosen on the validation split by macro-F1:

| Model | Details | Search space | Chosen |
|---|---|---|---|
| KNN | Euclidean distance | k ∈ {3, 5, 9, 15} × {uniform, distance} weights | k = 5, uniform |
| SVM | RBF kernel `exp(−γ‖x−z‖²)`, γ = "scale", one-vs-one, Platt probabilities | C ∈ {1, 3, 10, 30} | C = 30 |
| Random Forest | 300 trees, min 2 samples per leaf | max_features ∈ {√d, 0.05d} | √d |
| MLP | 160-256-128-8, ReLU, Adam, early stopping | α ∈ {1e-4, 1e-3, 1e-2} | 1e-4 |

### 5.7 Training and evaluation protocol

**Split.** HaGRID's official person-disjoint split: 3,600 / 600 / 1,200 images. The test split is used once per model.

**Augmentation** (training only, 2 extra copies per image):
- ROI jitter: shift σ = 6%, scale ±20%;
- horizontal flip;
- rotation ±20°;
- gamma 0.6–1.6 and brightness ±25;
- motion blur with kernel size k ∈ {1, 3, 5, 7};
- hue shift ±4.

This gives 10,800 training ROIs. The 422 in which no skin blob was found are dropped from training.

**Failures.** Test images with no skin blob are predicted as `no_hand` and **count as errors**.

**Metrics:**
- accuracy with a 95% bootstrap interval (1,000 resamples);
- macro precision, recall and F1;
- balanced accuracy;
- per-class reports and confusion matrices;
- latency.

**Robustness.** Ten egocentric corruptions are applied one at a time to the test ROIs, without retraining.

**Latency.** Single thread, 640 × 480 frames, per stage.

### 5.8 Baselines, oracle and extensions

| Experiment | Purpose |
|---|---|
| Majority class, stratified random | Chance level |
| Raw 24 × 24 grey pixels + KNN | Naive appearance baseline |
| HOG of the grey ROI + SVM | Strong classical baseline **without segmentation** |
| README features on the landmark mask + SVM ("oracle") | Upper bound if segmentation were perfect |
| Feature-family ablation; no augmentation; README default thresholds | What each part contributes |
| **Extension A:** adaptive skin model | Seed with tuned-threshold pixels in a central disk; build 30 × 32 Hue-Saturation histograms of seed and border; back-project `P(skin | h, s) ≈ H_skin / (H_skin + H_bg)`; Otsu threshold; same morphology |
| **Extension B:** fusion | Grey-ROI HOG + README silhouette features + a "no blob" flag |

### 5.9 Synthetic sanity checks (clearly labelled)

- **Pipeline check:** cartoon skin-coloured hands with 0, 1, 2, 3 or 5 fingers on non-skin clutter. This checks that the pipeline can learn when the signal is cleanly present.
- **Calibration check:** rendered checkerboards from known camera poses validate the calibration code.

These are not results about real gestures.

## 6. Implementation

| Component | File |
|---|---|
| Robust remote-zip downloader | `scripts/download_hagrid.py` |
| Threshold tuning | `scripts/tune_skin.py` |
| Calibration (DLT, RQ, checkerboard) | `src/calibration.py`, `scripts/calibrate_camera.py` |
| Segmentation and morphology | `src/segmentation.py` |
| Edges, contours, Hu, HOG | `src/features.py` |
| ROI cropping, augmentation, corruptions, synthetic data | `src/data.py` |
| Feature cache (crash-safe process pool) | `src/featurize.py` |
| Experiments and metrics | `src/train.py` |
| Recogniser, image inference, live demo, data capture | `src/recognizer.py`, `src/predict.py`, `src/realtime.py`, `src/collect_data.py` |
| Robustness and latency | `scripts/evaluate_robustness.py`, `scripts/benchmark_latency.py` |
| Tests | `tests/test_pipeline.py` (20 tests, all passing) |

Environment: Python 3.13, OpenCV 5.1, scikit-image 0.26, scikit-learn 1.9, on a 4-core Intel Xeon at 2.3 GHz with no GPU. `bash scripts/run_all.sh` reproduces everything in about 20 minutes after the download.

## 7. Results

All numbers are on the same **1,200 test images of 8 classes from people unseen in training**. Chance is 12.5%.

### 7.1 README pipeline: the four classifiers

| Classifier | Accuracy (95% CI) | Precision | Recall | F1 (macro) | Classifier time |
|---|---|---|---|---|---|
| K-Nearest Neighbours (k = 5) | 49.4% (46.7–52.2) | 52.3% | 49.4% | 50.4% | 1.7 ms |
| **SVM (RBF, C = 30)** | **54.9% (52.1–57.7)** | **57.4%** | **54.9%** | **55.9%** | 1.6 ms |
| Random Forest | 51.1% (48.3–53.8) | 54.1% | 51.1% | 51.6% | 55 ms |
| MLP | 49.4% (46.3–52.3) | 52.3% | 49.4% | 50.7% | 0.5 ms |

- A skin blob was found in **95.5%** of test images.
- On those images, the SVM is correct 57.5% of the time.
- Per-class F1 (SVM): thumbs up 69.9%, fist 63.9%, open palm 60.5%, stop 58.3%, OK 55.3%, three 49.5%, peace 46.9%, one 42.9%.

![Figure 4. Confusion matrices of the README pipeline (SVM, MLP).](docs/figures/confusion_svm_mlp.png)

![Figure 5. Per-class F1 of the four classifiers.](docs/figures/per_class_f1.png)

### 7.2 Baselines, oracle and extensions

| Model | Accuracy | Precision | Recall | F1 (macro) |
|---|---|---|---|---|
| Majority class | 12.0% | 1.6% | 12.0% | 2.8% |
| Stratified random | 11.2% | 11.7% | 11.2% | 11.4% |
| Raw grey pixels + KNN | 37.2% | 38.2% | 37.2% | 37.5% |
| README features, **README default thresholds** (SVM) | 43.8% | 45.7% | 43.8% | 44.1% |
| README features, **tuned thresholds** (SVM) | 54.9% | 57.4% | 54.9% | 55.9% |
| Extension A: adaptive skin model (SVM) | 61.8% | 62.7% | 61.7% | 61.9% |
| Extension B: grey HOG + silhouette (SVM) | 86.0% | 85.9% | 86.0% | 85.9% |
| **Baseline: grey-ROI HOG + SVM (no segmentation)** | **86.6%** | 86.4% | 86.6% | 86.5% |
| Oracle: README features on landmark mask (SVM) | 98.2% | 99.1% | 98.2% | 98.6% |

Extension A with the other classifiers: KNN 57.8%, RF 57.8%, MLP 58.0%. Extension B with the MLP: 83.3%.

![Figure 6. All models on the test split.](docs/figures/model_comparison.png)

![Figure 7. Grey-HOG baseline and oracle confusion matrices.](docs/figures/confusion_baseline_oracle.png)

### 7.3 Skin segmentation quality

Mean IoU against the landmark reference masks on the test split:

| Mask | Test mIoU | Blob found |
|---|---|---|
| README default thresholds | 0.298 | 95.8% |
| Tuned thresholds | 0.368 | 95.5% |
| Adaptive back-projection (ext. A) | 0.452 | 99.1% |

![Figure 8. Segmentation quality per class.](docs/figures/skin_segmentation_iou.png)

### 7.4 Ablation (SVM)

| Features | Dimensions | Accuracy | F1 |
|---|---|---|---|
| Geometry only | 8 | 37.8% | 38.6% |
| Hu moments only | 7 | 28.4% | 28.0% |
| Geometry + Hu | 15 | 38.9% | 39.7% |
| HOG only | 1,764 | 54.7% | 55.7% |
| All (README vector) | 1,779 | 54.9% | 55.9% |
| All, without augmentation | 1,779 | 53.2% | 54.1% |

![Figure 9. Ablation.](docs/figures/ablation.png)

### 7.5 Robustness to egocentric corruptions (accuracy)

| Corruption | Blob found | SVM (README) | Adaptive SVM (A) | Grey-HOG SVM | Fusion SVM (B) |
|---|---|---|---|---|---|
| Clean | 95.5% | 54.9% | 61.8% | 86.6% | 86.0% |
| Motion blur k = 9 | 96.3% | 54.8% | 62.6% | 82.8% | 82.0% |
| Motion blur k = 15 | 96.3% | 52.3% | 60.7% | 69.8% | 72.2% |
| Dark (gamma 2.0) | 86.7% | 41.5% | 52.9% | 85.8% | 82.1% |
| Bright (gamma 0.5) | 94.3% | 48.2% | 60.1% | 86.6% | 85.9% |
| Half-frame shadow | 93.1% | 31.8% | 61.5% | 74.9% | 69.5% |
| Gaussian noise σ = 15 | 90.4% | 50.7% | 62.7% | 70.2% | 74.2% |
| Rotation 30° | 95.7% | 34.6% | 40.8% | 59.6% | 59.7% |
| Hand scale 0.6 | 94.2% | 19.5% | 23.8% | 30.9% | 32.2% |
| JPEG quality 20 | 96.8% | 44.9% | 54.4% | 85.9% | 85.1% |

![Figure 10. Robustness.](docs/figures/robustness.png)

### 7.6 Real-time cost (1 CPU thread, 640 × 480 frames, mean of 300 frames)

| Model | ms / frame (p95) | FPS | Model file |
|---|---|---|---|
| KNN | 6.6 (7.5) | 151 | 6.9 MB |
| **SVM** | **4.4 (4.8)** | **229** | 8.3 MB |
| Random Forest | 49.0 (59.6) | 20 | 30.4 MB |
| MLP | 3.5 (4.4) | 286 | 1.5 MB |
| Grey-HOG SVM | 4.1 (4.3) | 245 | 7.9 MB |
| Adaptive SVM (A) | 5.1 (6.4) | 197 | 7.6 MB |
| Fusion SVM (B) | 8.0 (8.5) | 125 | 8.6 MB |

![Figure 11. Latency per stage.](docs/figures/latency.png)

### 7.7 Synthetic sanity checks (not real-data results)

- **Pipeline:** on cartoon hands, a blob was found in 100% of images, and test accuracy was KNN 98.7%, SVM 98.0%, RF 99.3%, MLP 97.3%. The pipeline learns when segmentation is clean.
- **Calibration, DLT:** without noise, DLT recovers K, R and t exactly (focal error ≈ 2 × 10⁻¹⁴ %). With σ = 1 px noise the focal error is 3.7% and the reprojection RMSE is 1.3 px.
- **Calibration, OpenCV:** checkerboard calibration on 8 rendered views recovers the focal length within 0.31% (RMS 0.057 px).

![Figure 12. Synthetic calibration self-test.](docs/figures/calibration_selftest.png)

![Figure 13. Synthetic sanity-check hands.](docs/figures/synthetic_examples.png)

### 7.8 Demo

`python src/predict.py --model results/models/svm.joblib --hagrid-test 16` labels 16 random test ROIs. With the README SVM, 14 of 16 were correct in our run; with this seed, these 16 images happen to be easier than average.

![Figure 14. Demo predictions (README SVM).](docs/figures/demo_predictions_svm.png)

## 8. Results reported in the original project

The original README reported the following numbers on the team's own webcam images, which no longer exist. They could not be re-run.

| Classifier | Accuracy | Precision | Recall | F1-Score |
|---|---|---|---|---|
| K-Nearest Neighbours (k = 5) | 84.5% | 82.1% | 86.0% | 84.0% |
| Support Vector Machine (RBF) | 91.2% | 93.5% | 90.1% | 91.8% |
| Random Forest | 89.6% | 90.0% | 89.2% | 89.6% |
| Multi-Layer Perceptron | 93.1% | 92.0% | 94.3% | 93.1% |

The original project also reported a live dashboard running at 60 FPS.

## 9. Discussion

### 9.1 Segmentation is the bottleneck

The same 1,779-dimensional features reach 98.2% on landmark-drawn masks but 54.9% on HSV masks. With a correct silhouette, the README's feature design separates the 8 gestures almost perfectly. The weak link is the global colour rule.

On unconstrained photos, a fixed HSV box overlaps the hand with an IoU of only about 0.3–0.37. It merges the hand with faces, arms, wooden furniture and beige walls, and it loses hands in dim or coloured light (Figure 3, bottom row).

Tuning the box on training data adds 11 points (43.8% → 54.9%). Learning the colour model per frame (extension A) adds another 7 points (61.8%) and makes the pipeline far more robust to half-frame shadows (31.8% → 61.5%).

The oracle is optimistic: its masks come from annotated landmarks and are cleaner than any real segmenter would produce.

### 9.2 Gradients beat colour on this data

HOG of the histogram-equalised grey ROI (86.6%) never makes a hard foreground / background decision. It is also insensitive to global brightness: accuracy under darkening, brightening and JPEG compression is unchanged within about 1 point.

Fusing it with the silhouette features does not help (86.0%, a tie within the ±2 point confidence interval). When the silhouette is noisy, it adds nothing the gradients do not already capture.

### 9.3 Which gestures are hard?

Compact, distinctive shapes are recognised best: thumbs up, fist and open palm. Gestures that differ by single fingers are confused with each other most: one, peace and three. A noisy silhouette loses individual fingers first. The finger-count rule works on clean masks (2 fingers for about 97% of peace images) but degrades on HSV masks.

### 9.4 Classifier choice

The SVM is the best of the four classifiers on every metric, as in the original project, at 4.4 ms per frame. The MLP is fastest (3.5 ms) but less accurate. The Random Forest has the largest model and the only latency above the 60 FPS budget (49 ms). The SVM remains the right deployment choice for this feature vector, which agrees with the original conclusion.

### 9.5 Real-time

Every model except the Random Forest runs at more than 120 FPS on one CPU thread. The README's 60 FPS claim is comfortably reproduced.

### 9.6 Why our numbers differ from the original 84–93%

1. **Data difficulty.** Our test images come from 1,200 unseen people in thousands of rooms under uncontrolled light. The original data was a self-collected webcam set: few people, one setting, and thresholds tuned to that room.
2. **Split.** A random 80/20 split of frames collected in bursts puts near-duplicate frames of the same person in both train and test. Our split is person-disjoint.
3. **Classes.** We use 8 classes, including look-alikes (one / peace / three, palm / stop).
4. **What matches:** the SVM is the best classifier, the Random Forest beats KNN, and the 60 FPS real-time claim is reproduced.
5. **What does not match:** here the MLP does not beat the SVM.

## 10. Limitations

- HaGRID is front-facing, not head-mounted. FPV framing is emulated by cropping around the annotated hand box, so detecting the hand in a full frame is not evaluated. At run time the recogniser assumes a hand-centred ROI, or a frame in which the hand is the dominant skin region.
- Calibration is validated only on synthetic data: HaGRID comes from thousands of unknown cameras.
- Only static postures and 8 classes are covered, on a 5,400-image subset (about 0.5%) of HaGRIDv2, chosen to keep CPU time reasonable.
- The landmark-drawn reference masks are approximate, so the IoU values are only relative measures.

## 11. Conclusion

We rebuilt the complete FPV gesture pipeline (calibration, HSV segmentation, morphology, edges, contours, Hu moments, HOG, and KNN / SVM / RF / MLP) and evaluated it honestly on real public data. The SVM is the best classifier, at 54.9% on unseen people (4.4× chance) and well over real-time speed.

Controlled experiments show that the features and classifiers are adequate (98.2% with perfect masks) and that fixed colour segmentation is the limiting stage. A per-frame adaptive skin model recovers part of the gap (61.8%). Gradient features that skip segmentation recover most of it (86.6%).

## 12. Future Work

- **Dynamic gestures:** temporal trajectories (swipe, wave) from the hand centroid, with an LSTM over per-frame features and optical flow to cancel ego-motion.
- **Segmentation:** replace colour thresholds with a learnt hand segmenter or landmark model; the oracle result quantifies the payoff.
- **3-D pose:** stereo or depth input to recover full skeletal joints.
- **Egocentric evaluation:** test on a true egocentric dataset (e.g. EgoGesture, under its licence) and on a real head-mounted camera calibrated with `calibrate_camera.py`.
- **Tracking and smoothing:** temporal tracking for robustness to blur and occlusion. `realtime.py` already applies a 5-frame majority vote.

## References

1. A. Kapitanov et al. *HaGRID – HAnd Gesture Recognition Image Dataset.* WACV 2024; HaGRIDv2 release, github.com/hukenovs/hagrid (CC BY-SA 4.0).
2. Y. Zhang, C. Cao, J. Cheng, H. Lu. *EgoGesture: A New Dataset and Benchmark for Egocentric Hand Gesture Recognition.* IEEE Trans. Multimedia, 2018.
3. F. Regal et al. *EgoNRG: Egocentric Navigation Robot Gestures.* IEEE FG 2026.
4. R. Hartley, A. Zisserman. *Multiple View Geometry in Computer Vision*, 2nd ed., 2004.
5. Z. Zhang. *A flexible new technique for camera calibration.* IEEE TPAMI, 2000.
6. J. Canny. *A computational approach to edge detection.* IEEE TPAMI, 1986.
7. M.-K. Hu. *Visual pattern recognition by moment invariants.* IRE Trans. Inf. Theory, 1962.
8. N. Dalal, B. Triggs. *Histograms of oriented gradients for human detection.* CVPR 2005.
9. S. Suzuki, K. Abe. *Topological structural analysis of digitized binary images by border following.* CVGIP, 1985.
10. C. Cortes, V. Vapnik. *Support-vector networks.* Machine Learning, 1995. L. Breiman. *Random forests.* Machine Learning, 2001.
11. M. J. Swain, D. H. Ballard. *Color indexing.* IJCV, 1991.
12. P. Kakumanu, S. Makrogiannis, N. Bourbakis. *A survey of skin-color modeling and detection methods.* Pattern Recognition, 2007.
13. S. Bambach et al. *Lending a hand: detecting hands and recognizing activities in complex egocentric interactions.* ICCV 2015.
