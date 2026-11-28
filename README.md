# Robust FPV-Based Hand Gesture Recognition

**Hand gesture recognition for a first-person-view (wearable) camera. A deterministic classical computer-vision pipeline extracts the hand's shape, and lightweight statistical classifiers name the gesture.** The pipeline has seven stages: camera calibration, HSV skin segmentation, morphology, Canny edges, contours, Hu moments and HOG.

The whole pipeline is trained and evaluated on **real data**: 5,400 images of 8 static gestures from the public **HaGRIDv2** dataset, using its official split, so the test people never appear in training. Synthetic data is used only for clearly labelled sanity checks.

- Full report: **[REPORT.md](REPORT.md)**
- Start-to-end guide with simple and technical explanations, viva questions and a glossary: **[docs/Project_Guide.pdf](docs/Project_Guide.pdf)**

---

## The Egocentric Problem

| Static camera (3rd person) | Egocentric camera (1st person) |
|---|---|
| Origin is fixed and the background is static | Origin is **chaotic** and the background is **dynamic** |
| Gesture motion is absolute | Hand kinematics must be **decoupled from ego-motion** |

**FPV constraints:**
- unconstrained illumination;
- dynamic background clutter;
- self-occlusion of fingers;
- high-frequency head motion (blur and scale changes).

**Approach:** instead of a heavy end-to-end network, distil the raw pixels into a compact geometric signature that a fast classifier can label within a single frame's time budget.

## Pipeline

```mermaid
flowchart LR
    A[Camera calibration<br/>K·R·t via DLT + SVD] --> B[Preprocessing<br/>RGB → HSV]
    B --> C[Skin segmentation<br/>H/S/V thresholds]
    C --> D[Morphology<br/>opening + closing]
    D --> E[Canny edges<br/>+ contours]
    E --> F["Feature vector F (1,779-D)<br/>geometry · Hu · HOG"]
    F --> G[Classifier<br/>KNN · SVM · RF · MLP]
    G --> H[Gesture label<br/>palm · fist · peace · ...]
```

1. **Pinhole model and calibration:** `s·[u v 1]ᵀ = K [R | t] [X Y Z 1]ᵀ`.
   - DLT turns each 3-D/2-D correspondence into linear equations, and P comes from the SVD null space with Hartley normalisation. P is then split into K and R by RQ decomposition.
   - OpenCV checkerboard calibration produces the distortion model used by the live demo.
2. **HSV decoupling:** chromaticity (H, S) is separated from luminance (V = max(R, G, B)).
3. **Skin mask:** `Mask = 1 iff H ∈ [H_min, H_max] ∪ [H_wrap, 180], S ∈ [S_min, S_max], V ≥ V_min`.
   - The thresholds are **tuned on the training split** against masks drawn from the dataset's hand landmarks.
4. **Morphology:** opening `(A ⊖ B) ⊕ B` and closing `(A ⊕ B) ⊖ B` with a 5 × 5 ellipse. The hand is the large skin blob nearest the ROI centre.
5. **Edges:** Sobel `G = √(Gx² + Gy²)` and Canny (smoothing, non-maximum suppression, hysteresis).
6. **Contours:** convex hull, convexity defects (finger count, using the law of cosines plus a depth test), and Shoelace area `A = ½|Σ(xᵢyᵢ₊₁ − xᵢ₊₁yᵢ)|`.
7. **Hu moments and HOG:** 7 log-scaled invariants, plus HOG of the 128 × 128 silhouette (9 bins, 16 px cells, 2 × 2 blocks, L2-Hys).
8. **Feature vector:** `F = [log area, log perimeter, solidity, aspect, extent, circularity, finger count, edge density, Hu₁…Hu₇, HOG₁…HOG₁₇₆₄]`.
9. **Classifiers:** StandardScaler and PCA(160) are fitted on training data only, followed by KNN, SVM (RBF), Random Forest or MLP. Hyper-parameters are chosen on the validation split.

## Dataset: HaGRIDv2 (real data)

The original webcam images were lost, and the egocentric gesture datasets either need a signed licence (EgoGesture, SCUT-Ego-Gesture) or are monochrome (EgoNRG). We therefore use **[HaGRIDv2](https://github.com/hukenovs/hagrid)** (CC BY-SA 4.0):
- 1.09 M real RGB photos of 65,977 people;
- the README's gestures (palm, stop, fist, peace, ...);
- strong lighting variation;
- an official person-disjoint split;
- hand boxes and 21 landmarks per hand.

**Subset used:**
- 8 classes: `palm, fist, peace, stop, like (thumbs up), ok, one, three`;
- per class: 450 train / 75 val / 150 test images, for **5,400 images** in total;
- each image cropped to a **hand-centred square ROI** (1.6 × the hand box) that emulates the FPV framing, where the hand fills the view.

HaGRID is not head-mounted footage. This is stated as a limitation in the report.

**Download.** `scripts/download_hagrid.py` reads the 128 GB zip **remotely with HTTP range requests** and extracts only the needed files, about 0.6 GB. It is resumable, retries with backoff, writes atomically, and failures never hang the pool.

## Results (real HaGRIDv2 test split: 1,200 images, 8 classes, unseen people; chance 12.5%)

| Model | Accuracy | Precision | Recall | F1 (macro) | ms / frame* |
|---|---|---|---|---|---|
| K-Nearest Neighbours | 49.4% | 52.3% | 49.4% | 50.4% | 6.6 |
| **SVM (RBF)** | **54.9%** | **57.4%** | **54.9%** | **55.9%** | **4.4** |
| Random Forest | 51.1% | 54.1% | 51.1% | 51.6% | 49.0 |
| MLP | 49.4% | 52.3% | 49.4% | 50.7% | 3.5 |
| *Baseline:* majority class | 12.0% | 1.6% | 12.0% | 2.8% | – |
| *Baseline:* grey-ROI HOG + SVM, no segmentation | 86.6% | 86.4% | 86.6% | 86.5% | 4.1 |
| *Upper bound:* README features on a perfect (landmark) mask | 98.2% | 99.1% | 98.2% | 98.6% | – |
| *Extension A:* adaptive per-frame skin model + SVM | 61.8% | 62.7% | 61.7% | 61.9% | 5.1 |
| *Extension B:* grey HOG + silhouette features + SVM | 86.0% | 85.9% | 86.0% | 85.9% | 8.0 |

\* End-to-end time on one CPU thread for a 640 × 480 frame. Every model except the Random Forest runs at more than 120 FPS.

**Key findings:**
- **The SVM is the best of the four classifiers**, as in the original project, and is fast (about 229 FPS on one CPU thread).
- **Skin segmentation is the bottleneck.** The same features give 98.2% on perfect masks but 54.9% on HSV masks. Fixed thresholds overlap the true hand with an IoU of only about 0.37 on unconstrained photos.
- Tuning the thresholds adds 11 points over the README defaults (43.8% → 54.9%). Learning the colour model per frame adds 7 more (61.8%).
- Gradient features that skip segmentation (grey HOG) reach 86.6%, and are robust to lighting changes.

![Model comparison](docs/figures/model_comparison.png)

## Results reported in the original project

These numbers come from the original README and were measured on the team's own (now lost) webcam data, with an 80/20 split. They could not be re-run.

| Classifier | Accuracy | Precision | Recall | F1-Score |
|---|---|---|---|---|
| K-Nearest Neighbours (k = 5) | 84.5% | 82.1% | 86.0% | 84.0% |
| **Support Vector Machine (RBF)** | **91.2%** | **93.5%** | 90.1% | 91.8% |
| Random Forest | 89.6% | 90.0% | 89.2% | 89.6% |
| Multi-Layer Perceptron | 93.1% | 92.0% | 94.3% | 93.1% |

**Why the reproduced numbers are lower:**
- **People:** thousands of unseen people in uncontrolled rooms, instead of a few people in one setting.
- **Split:** a person-disjoint split, instead of a random split where consecutive frames of the same person can land in both train and test.
- **Classes:** 8 classes, including look-alikes.

**What is confirmed:** the SVM is the best deployment choice, and the 60 FPS real-time claim holds.

## Project Structure

```
├── scripts/
│   ├── download_hagrid.py        # remote-zip, resumable download of the HaGRIDv2 subset
│   ├── tune_skin.py              # HSV thresholds tuned on train vs landmark masks
│   ├── evaluate_robustness.py    # motion blur, lighting, shadow, noise, rotation, scale, JPEG
│   ├── benchmark_latency.py      # per-stage CPU latency
│   ├── calibrate_camera.py       # checkerboard calibration (+ synthetic DLT self-test)
│   ├── run_synthetic.py          # synthetic pipeline sanity check
│   ├── make_figures.py           # all figures in docs/figures
│   └── run_all.sh                # reproduces every result
├── src/
│   ├── calibration.py            # pinhole model, DLT + SVD, RQ decomposition, OpenCV calibration
│   ├── segmentation.py           # HSV skin mask, morphology, blob selection, adaptive extension
│   ├── features.py               # Sobel/Canny, Shoelace, convexity defects, finger count, Hu, HOG
│   ├── data.py                   # subset reader, FPV ROI crop, augmentation, corruptions, synthetic hands
│   ├── featurize.py              # cached feature extraction (crash-safe process pool)
│   ├── train.py                  # KNN / SVM / RF / MLP + baselines, ablations, oracle, extensions
│   ├── recognizer.py             # end-to-end recogniser with per-stage timing
│   ├── predict.py                # inference on images (+ annotated output)
│   ├── realtime.py               # live webcam / video dashboard with temporal smoothing
│   └── collect_data.py           # capture your own labelled FPV images
├── tests/test_pipeline.py        # 20 pytest tests
├── results/                      # metrics.json, classification reports, trained models (see results/README.md)
├── docs/Project_Guide.pdf        # the complete guide (built by docs/build_guide_pdf.py)
├── docs/figures/                 # figures used in the report and guide
├── REPORT.md
└── requirements.txt
```

## Getting Started

```bash
pip install -r requirements.txt
python -m pytest -q tests                                       # 20 tests, about 5 s, no download needed
```

**Use the trained models** (in `results/models/`):

```bash
python src/predict.py --model results/models/svm.joblib --images "my_photos/*.jpg" --out outputs/pred
python src/realtime.py --model results/models/svm.joblib        # webcam (needs opencv-python for the window)
```

The best-performing variants are `adaptive_svm.joblib` (colour pipeline) and `baseline_grayhog_svm.joblib` (gradients).

**Reproduce everything on real data** (CPU only, about 20 minutes after a 0.6 GB download):

```bash
bash scripts/run_all.sh
```

<details><summary>Step by step</summary>

```bash
python scripts/download_hagrid.py --out data/raw/hagrid        # 5,400 images, resumable
python scripts/tune_skin.py --raw data/raw/hagrid --out results
python src/train.py --raw data/raw/hagrid --out results
python scripts/evaluate_robustness.py --out results/robustness
python scripts/benchmark_latency.py --out results/latency.json
python scripts/run_synthetic.py                                  # synthetic sanity check
python scripts/calibrate_camera.py --selftest --out results/calibration
python scripts/make_figures.py && python docs/build_guide_pdf.py
```
</details>

**Your own camera:**

```bash
python scripts/calibrate_camera.py --images "calib/*.jpg" --out camera.npz
python src/realtime.py --calib camera.npz
python src/collect_data.py --gesture palm --count 300
```

## Future Work

- **Dynamic gestures:** move from static shapes to temporal trajectories (swiping, waving).
- **Learnt hand segmentation:** replace colour thresholds with a learnt segmenter; the oracle experiment shows the payoff.
- **3D pose estimation:** use stereo or depth to recover full skeletal joints.
- **Temporal tracking:** use LSTMs or optical flow for robustness to occlusion and motion blur.

## Tech Stack

Python · OpenCV · scikit-image · scikit-learn · NumPy · Matplotlib · ReportLab

## Team

Team 12 · Amrita Vishwa Vidyapeetham, Coimbatore

- Dodla Nithya Sai
- M. Vishnu Vardhan
- P. Sreekar Reddy
- S. Beena Reddy
