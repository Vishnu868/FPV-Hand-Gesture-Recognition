"""All report / guide figures from the saved results (run after train.py, evaluate_robustness.py, etc.).

    python scripts/make_figures.py
"""
import json
import os
import sys

import cv2
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from skimage.feature import hog  # noqa: E402

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, os.path.join(ROOT, "src"))
from data import CLASSES, PRETTY, crop_roi, landmark_mask, load_landmarks, read_subset  # noqa: E402
from features import canny_edges, convexity_defects  # noqa: E402
from segmentation import (clean_mask, dominant_contour, load_thresholds, raw_skin_mask,  # noqa: E402
                          to_hsv)

RES, FIG, RAW = os.path.join(ROOT, "results"), os.path.join(ROOT, "docs", "figures"), os.path.join(ROOT, "data/raw/hagrid")
os.makedirs(FIG, exist_ok=True)

# validated reference categorical palette (fixed order) + text inks
C = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2", "#ec4647"]
INK, MUTED, GRID = "#191919", "#666666", "#e6e6e6"
plt.rcParams.update({"font.size": 10, "axes.edgecolor": "#bbbbbb", "axes.labelcolor": INK, "xtick.color": MUTED,
                     "ytick.color": MUTED, "axes.spines.top": False, "axes.spines.right": False,
                     "axes.titleweight": "bold", "axes.titlesize": 11, "figure.dpi": 110, "savefig.dpi": 160,
                     "savefig.bbox": "tight", "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.6,
                     "axes.axisbelow": True})
MODELS = [("knn", "KNN"), ("svm", "SVM (RBF)"), ("rf", "Random Forest"), ("mlp", "MLP")]


def load(p):
    with open(os.path.join(RES, p)) as f:
        return json.load(f)


def save(fig, name):
    fig.savefig(os.path.join(FIG, name))
    plt.close(fig)
    print("wrote", name)


def bgr2rgb(im):
    return cv2.cvtColor(im, cv2.COLOR_BGR2RGB)


# ----------------------------------------------------------------------------- dataset
def fig_dataset(rows):
    rng = np.random.default_rng(3)
    fig, axes = plt.subplots(4, 8, figsize=(13, 7))
    for j, c in enumerate(CLASSES):
        rs = [r for r in rows if r["label"] == c and r["split"] == "test"]
        for i, k in enumerate(rng.permutation(len(rs))[:4]):
            ax = axes[i, j]
            ax.imshow(bgr2rgb(crop_roi(cv2.imread(rs[k]["path"]), rs[k]["bbox"])))
            ax.set_xticks([]), ax.set_yticks([]), ax.grid(False)
            for s in ax.spines.values():
                s.set_visible(False)
            if i == 0:
                ax.set_title(PRETTY[c], fontsize=10)
    fig.suptitle("HaGRIDv2 subset: hand-centred FPV-style ROIs (4 random test images per class)", fontsize=12,
                 fontweight="bold")
    fig.tight_layout()
    save(fig, "dataset_examples.png")

    fig, ax = plt.subplots(figsize=(8, 3.2))
    splits = ["train", "val", "test"]
    counts = np.array([[sum(1 for r in rows if r["label"] == c and r["split"] == s) for c in CLASSES] for s in splits])
    left = np.zeros(len(CLASSES))
    for k, s in enumerate(splits):
        ax.barh(range(len(CLASSES)), counts[k], left=left, color=C[k], edgecolor="white", linewidth=2, height=0.7,
                label=f"{s} ({counts[k].sum()})")
        left += counts[k]
    ax.set_yticks(range(len(CLASSES)), [PRETTY[c] for c in CLASSES])
    ax.invert_yaxis()
    ax.set_xlabel("images")
    ax.legend(loc="lower right", frameon=False, ncol=3)
    ax.set_title("Images per class and split (splits are subject-disjoint)")
    ax.grid(axis="y", visible=False)
    save(fig, "dataset_counts.png")


# ----------------------------------------------------------------------------- pipeline stages
def fig_pipeline(rows):
    th = load_thresholds(os.path.join(RES, "skin_thresholds.json"))
    test = [r for r in rows if r["split"] == "test"]
    lms = load_landmarks(RAW, test)

    def iou_of(r):
        img = cv2.imread(r["path"])
        roi = crop_roi(img, r["bbox"])
        pred = np.zeros(roi.shape[:2], np.uint8)
        c = dominant_contour(clean_mask(raw_skin_mask(roi, th)))
        if c is not None:
            cv2.drawContours(pred, [c], -1, 255, cv2.FILLED)
        gt = landmark_mask(img.shape, r["bbox"], lms[r["image_id"]])
        return np.logical_and(pred > 0, gt > 0).sum() / max(np.logical_or(pred > 0, gt > 0).sum(), 1)

    # three typical successes and one typical failure (chosen by IoU against the landmark mask)
    picks, kinds = [], []
    for c, good in [("palm", True), ("peace", True), ("three", True), ("fist", False)]:
        for r in test:
            if r["label"] == c and len(lms[r["image_id"]]) == 21:
                v = iou_of(r)
                if (good and v > 0.6) or (not good and v < 0.1):
                    picks.append(r)
                    kinds.append("success" if good else "FAILURE")
                    break
    titles = ["ROI (RGB)", "Hue channel", "Raw skin mask", "Opening + closing", "Contour, hull,\ndefects",
              "Canny edges", "HOG of silhouette", "Landmark mask\n(pseudo-GT)"]
    fig, axes = plt.subplots(len(picks), len(titles), figsize=(15, 8))
    for i, r in enumerate(picks):
        img = cv2.imread(r["path"])
        roi = crop_roi(img, r["bbox"])
        hsv = to_hsv(roi)
        raw = raw_skin_mask(roi, th)
        cl = clean_mask(raw)
        c = dominant_contour(cl)
        vis = roi.copy()
        if c is not None:
            cv2.drawContours(vis, [c], -1, (255, 0, 255), 2)
            cv2.drawContours(vis, [cv2.convexHull(c)], -1, (0, 255, 255), 1)
            d = convexity_defects(c)
            if d is not None:
                for s_, e_, f_, dd in d.reshape(-1, 4):
                    if dd / 256 > 0.12 * max(cv2.boundingRect(c)[2:]):
                        cv2.circle(vis, tuple(c[f_][0]), 4, (0, 0, 255), -1)
        filled = np.zeros_like(cl)
        if c is not None:
            cv2.drawContours(filled, [c], -1, 255, cv2.FILLED)
        _, hv = hog(cv2.resize(filled, (128, 128)), orientations=9, pixels_per_cell=(16, 16), cells_per_block=(2, 2),
                    visualize=True)
        panels = [bgr2rgb(roi), hsv[..., 0], raw, cl, bgr2rgb(vis), canny_edges(filled), hv,
                  landmark_mask(img.shape, r["bbox"], lms[r["image_id"]])]
        for j, p in enumerate(panels):
            ax = axes[i, j]
            ax.imshow(p, cmap="twilight" if j == 1 else "gray")
            ax.set_xticks([]), ax.set_yticks([]), ax.grid(False)
            if i == 0:
                ax.set_title(titles[j], fontsize=9)
        axes[i, 0].set_ylabel(f"{PRETTY[r['label']]}\n({kinds[i]})", fontsize=9.5)
    fig.tight_layout()
    save(fig, "pipeline_stages.png")


def fig_skin():
    t = load("skin_tuning.json")
    pc = t["test_miou_per_class"]
    x = np.arange(len(CLASSES))
    fig, ax = plt.subplots(figsize=(8.5, 3.4))
    variants = [("default", "README default thresholds"), ("tuned", "Tuned on train (IoU)"),
                ("adaptive", "Adaptive back-projection (extension)")]
    for k, (key, lab) in enumerate(variants):
        v = [pc[c][key] for c in CLASSES]
        ax.bar(x + (k - 1) * 0.27, v, 0.25, color=C[k], label=lab)
    ax.set_xticks(x, [PRETTY[c] for c in CLASSES], rotation=20)
    ax.set_ylabel("mean IoU vs landmark mask")
    ax.set_ylim(0, 1)
    ax.legend(frameon=False, ncol=3, loc="upper left", fontsize=8)
    ax.set_title(f"Skin segmentation quality, test split (mIoU {t['default']['test_miou']:.2f} / "
                 f"{t['tuned']['test_miou']:.2f} / {t['adaptive_extension']['test_miou']:.2f})")
    ax.grid(axis="x", visible=False)
    save(fig, "skin_segmentation_iou.png")


# ----------------------------------------------------------------------------- results
def fig_models(summary):
    main, base = summary["main"], summary["baselines"]
    rows = [("Majority class", base["majority"]), ("Stratified random", base["stratified"]),
            ("Raw pixels + KNN", base["pix_knn"]), ("Grey HOG + SVM\n(no segmentation)", base["grayhog_svm"])]
    rows += [(f"{lab}\n(README pipeline)", main[k]) for k, lab in MODELS]
    rows += [("Ext. A: adaptive skin\n+ SVM", summary["adaptive"]["svm"]),
             ("Ext. B: grey HOG + silhouette\n+ SVM", summary["fusion"]["svm"]),
             ("SVM on landmark mask\n(oracle segmentation)", summary["oracle"]["svm"])]
    fig, ax = plt.subplots(figsize=(9, 6.2))
    y = np.arange(len(rows))
    acc = [r[1]["accuracy"] for r in rows]
    f1 = [r[1]["macro_f1"] for r in rows]
    ax.barh(y - 0.19, acc, 0.36, color=C[0], label="Accuracy")
    ax.barh(y + 0.19, f1, 0.36, color=C[1], label="Macro-F1")
    for yi, a in zip(y, acc):
        ax.text(a + 0.01, yi - 0.19, f"{a:.1%}", va="center", fontsize=8, color=INK)
    ax.axvline(1 / len(CLASSES), color=MUTED, ls="--", lw=1)
    ax.text(1 / len(CLASSES) + 0.005, len(rows) - 0.4, "chance 12.5%", fontsize=8, color=MUTED)
    ax.set_yticks(y, [r[0] for r in rows], fontsize=8.5)
    ax.invert_yaxis()
    ax.set_xlim(0, 1)
    ax.set_xlabel("test split (1,200 images, 8 classes, unseen people)")
    ax.legend(frameon=False, loc="upper right")
    ax.set_title("Classifier comparison on real HaGRIDv2 data")
    ax.grid(axis="y", visible=False)
    save(fig, "model_comparison.png")


def plot_cm(ax, m, title):
    cm = np.array(m["confusion_matrix"], float)[: len(CLASSES)]
    labels = m["cm_labels"]
    norm = cm / cm.sum(1, keepdims=True)
    ax.imshow(norm, cmap="Blues", vmin=0, vmax=1)
    for i in range(norm.shape[0]):
        for j in range(norm.shape[1]):
            if cm[i, j]:
                ax.text(j, i, f"{norm[i, j]:.2f}".lstrip("0") if norm[i, j] < 1 else "1", ha="center", va="center",
                        fontsize=7, color="white" if norm[i, j] > 0.55 else INK)
    ax.set_xticks(range(len(labels)), [PRETTY.get(lab, "no hand") for lab in labels], rotation=45, ha="right",
                  fontsize=8)
    ax.set_yticks(range(len(CLASSES)), [PRETTY[c] for c in CLASSES], fontsize=8)
    ax.set_xlabel("predicted")
    ax.set_ylabel("true")
    ax.grid(False)
    ax.set_title(title, fontsize=10)


def fig_confusions(summary):
    fig, axes = plt.subplots(1, 2, figsize=(12, 5.2))
    plot_cm(axes[0], summary["main"]["svm"], f"SVM (RBF), README pipeline - acc {summary['main']['svm']['accuracy']:.1%}")
    plot_cm(axes[1], summary["main"]["mlp"], f"MLP, README pipeline - acc {summary['main']['mlp']['accuracy']:.1%}")
    fig.tight_layout()
    save(fig, "confusion_svm_mlp.png")
    fig, axes = plt.subplots(1, 2, figsize=(12, 5.2))
    plot_cm(axes[0], summary["baselines"]["grayhog_svm"],
            f"Grey-HOG SVM baseline - acc {summary['baselines']['grayhog_svm']['accuracy']:.1%}")
    plot_cm(axes[1], summary["oracle"]["svm"], f"SVM on landmark masks (oracle) - acc {summary['oracle']['svm']['accuracy']:.1%}")
    fig.tight_layout()
    save(fig, "confusion_baseline_oracle.png")


def fig_per_class(summary):
    fig, ax = plt.subplots(figsize=(9, 3.6))
    x = np.arange(len(CLASSES))
    for k, (key, lab) in enumerate(MODELS):
        v = [summary["main"][key]["per_class"][c]["f1"] for c in CLASSES]
        ax.bar(x + (k - 1.5) * 0.2, v, 0.19, color=C[k], label=lab)
    ax.set_xticks(x, [PRETTY[c] for c in CLASSES], rotation=15)
    ax.set_ylabel("F1 (test)")
    ax.set_ylim(0, 1)
    ax.legend(frameon=False, ncol=4, loc="upper right", fontsize=8.5)
    ax.set_title("Per-class F1 of the four classifiers (README pipeline)")
    ax.grid(axis="x", visible=False)
    save(fig, "per_class_f1.png")


def fig_ablation(summary):
    a = summary["ablation"]
    keys = ["geometry", "hu", "geometry+hu", "hog", "all"]
    names = ["Geometry (8)", "Hu moments (7)", "Geometry + Hu (15)", "HOG (1764)", "All (1779)"]
    extra = [("All, no augmentation\n(clean train only)", summary["oracle_ref"]["svm"]),
             ("README default\nHSV thresholds", summary["readme_default"]["svm"])]
    vals = [a[k]["accuracy"] for k in keys] + [e[1]["accuracy"] for e in extra]
    labs = names + [e[0] for e in extra]
    fig, ax = plt.subplots(figsize=(8.5, 3.8))
    colors = [C[0]] * 5 + [C[6], C[6]]
    ax.barh(range(len(vals)), vals, color=colors, height=0.65)
    for i, v in enumerate(vals):
        ax.text(v + 0.006, i, f"{v:.1%}", va="center", fontsize=8.5)
    ax.set_yticks(range(len(vals)), labs, fontsize=8.5)
    ax.invert_yaxis()
    ax.axvline(1 / len(CLASSES), color=MUTED, ls="--", lw=1)
    ax.set_xlim(0, max(vals) + 0.12)
    ax.set_xlabel("SVM test accuracy")
    ax.set_title("Ablation: feature families, augmentation and thresholds (SVM)")
    ax.grid(axis="y", visible=False)
    save(fig, "ablation.png")


def fig_robustness():
    r = load("robustness/metrics.json")
    perts = list(r.keys())
    names = [("svm", "SVM (README)"), ("adaptive_svm", "Adaptive skin SVM (ext. A)"),
             ("grayhog_svm", "Grey-HOG SVM (baseline)"), ("fusion_svm", "Fusion SVM (ext. B)")]
    fig, ax = plt.subplots(figsize=(11, 4.2))
    x = np.arange(len(perts))
    for k, (key, lab) in enumerate(names):
        ax.bar(x + (k - 1.5) * 0.2, [r[p][key]["accuracy"] for p in perts], 0.19, color=C[k], label=lab)
    ax.plot(x, [r[p]["segmentation_success_rate"] for p in perts], "o-", color=INK, ms=4, lw=1.2,
            label="skin blob found (rate)")
    ax.set_xticks(x, [p.replace("_", "\n", 1) for p in perts], fontsize=8)
    ax.set_ylim(0, 1.05)
    ax.axhline(1 / len(CLASSES), color=MUTED, ls="--", lw=1)
    ax.set_ylabel("test accuracy")
    ax.legend(frameon=False, ncol=5, fontsize=8, loc="upper center", bbox_to_anchor=(0.5, -0.18))
    ax.set_title("Robustness to egocentric corruptions (one at a time, test split)")
    ax.grid(axis="x", visible=False)
    save(fig, "robustness.png")


def fig_latency():
    lat = load("latency.json")
    names = [("knn", "KNN"), ("svm", "SVM"), ("rf", "RF"), ("mlp", "MLP"), ("baseline_grayhog_svm", "Grey-HOG SVM"),
             ("adaptive_svm", "Adaptive SVM (A)"), ("fusion_svm", "Fusion SVM (B)")]
    stages = ["preprocess", "segmentation", "features", "classifier"]
    fig, ax = plt.subplots(figsize=(8.5, 3.8))
    left = np.zeros(len(names))
    for k, s in enumerate(stages):
        v = np.array([lat[n][s]["mean_ms"] for n, _ in names])
        ax.barh(range(len(names)), v, left=left, color=C[k], label=s, edgecolor="white", linewidth=2, height=0.6)
        left += v
    for i, (n, _) in enumerate(names):
        ax.text(left[i] + 0.2, i, f"{lat[n]['total']['mean_ms']:.1f} ms  ({lat[n]['fps_mean']:.0f} FPS)", va="center",
                fontsize=8.5)
    ax.set_yticks(range(len(names)), [lab for _, lab in names])
    ax.invert_yaxis()
    ax.set_xlim(0, left.max() * 1.45)
    ax.set_xlabel("mean latency per 640x480 frame, 1 CPU thread (ms)")
    ax.legend(frameon=False, ncol=4, fontsize=8.5, loc="lower right")
    ax.set_title("Where the time goes")
    ax.grid(axis="y", visible=False)
    save(fig, "latency.png")


def fig_calibration():
    s = load("calibration/selftest.json")
    d = s["dlt"]["results"]
    noise = [float(k.split("_")[1][:-2]) for k in d]
    fig, axes = plt.subplots(1, 2, figsize=(11, 3.4), gridspec_kw={"width_ratios": [1.3, 1]})
    img = cv2.imread(os.path.join(RES, "calibration", "synthetic_checkerboards.png"))
    axes[0].imshow(bgr2rgb(img))
    axes[0].axis("off")
    axes[0].set_title("Synthetic checkerboards rendered from known camera poses")
    axes[1].plot(noise, [v["focal_rel_error_pct"] for v in d.values()], "o-", color=C[0], label="focal error (%)")
    axes[1].plot(noise, [v["rotation_error_deg"] for v in d.values()], "s-", color=C[1], label="rotation error (deg)")
    axes[1].plot(noise, [v["reprojection_rmse_px"] for v in d.values()], "^-", color=C[2], label="reprojection RMSE (px)")
    axes[1].set_xlabel("pixel noise sigma (px)")
    axes[1].legend(frameon=False, fontsize=8.5)
    axes[1].set_title("DLT + SVD: error vs. measurement noise")
    fig.tight_layout()
    save(fig, "calibration_selftest.png")


def fig_synthetic():
    img = cv2.imread(os.path.join(RES, "synthetic", "synthetic_examples.png"))
    s = load("synthetic/metrics.json")
    fig, ax = plt.subplots(figsize=(8, 6.4))
    ax.imshow(bgr2rgb(img))
    ax.axis("off")
    accs = ", ".join(f"{k.upper()} {v['accuracy']:.1%}" for k, v in s["models"].items())
    ax.set_title(f"SYNTHETIC sanity check (rows: 0,1,2,3,5 fingers) - {accs}", fontsize=10)
    save(fig, "synthetic_examples.png")


def main():
    rows = read_subset(RAW)
    summary = load("summary.json")
    fig_dataset(rows)
    fig_pipeline(rows)
    fig_skin()
    fig_models(summary)
    fig_confusions(summary)
    fig_per_class(summary)
    fig_ablation(summary)
    fig_robustness()
    fig_latency()
    fig_calibration()
    fig_synthetic()


if __name__ == "__main__":
    main()
