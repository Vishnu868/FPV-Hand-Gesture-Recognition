"""FPV robustness test: apply one egocentric corruption at a time to every *test* ROI and re-evaluate.

Corruptions: head-motion blur (k = 9, 15), under / over exposure (gamma 2.0 / 0.5), half-frame shadow,
sensor noise, camera roll (30 deg), smaller hand (scale 0.6) and heavy JPEG compression.
Models: the four saved classifiers (README features) and the grey-HOG baseline (no segmentation).

    python scripts/evaluate_robustness.py --out results/robustness
"""
import argparse
import json
import os
import sys
import warnings

warnings.filterwarnings("ignore", category=FutureWarning)

import cv2  # noqa: E402
import joblib  # noqa: E402
import numpy as np  # noqa: E402
from sklearn.metrics import f1_score  # noqa: E402

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
from data import CLASSES, PERTURBATIONS, crop_roi, read_subset  # noqa: E402
from features import extract, gray_hog_features  # noqa: E402
from segmentation import SkinThresholds  # noqa: E402
from train import NO_HAND, predict_all  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--raw", default="data/raw/hagrid")
    ap.add_argument("--models", default="results/models")
    ap.add_argument("--out", default="results/robustness")
    args = ap.parse_args()
    rows = [r for r in read_subset(args.raw) if r["split"] == "test"]
    y = np.array([r["label"] for r in rows])
    rois = [crop_roi(cv2.imread(r["path"]), r["bbox"]) for r in rows]
    models = {n: joblib.load(os.path.join(args.models, f"{n}.joblib")) for n in ("knn", "svm", "rf", "mlp")}
    base = joblib.load(os.path.join(args.models, "baseline_grayhog_svm.joblib"))
    th = SkinThresholds(**models["svm"]["thresholds"])
    adaptive = fusion = None
    if os.path.exists(os.path.join(args.models, "fusion_svm.joblib")):
        fusion = joblib.load(os.path.join(args.models, "fusion_svm.joblib"))
    if os.path.exists(os.path.join(args.models, "adaptive_svm.joblib")):
        adaptive = joblib.load(os.path.join(args.models, "adaptive_svm.joblib"))
    res = {}
    for pname, fn in PERTURBATIONS.items():
        imgs = [fn(im) for im in rois]
        feats = [extract(im, th) for im in imgs]
        dim = next(len(f) for f in feats if f is not None)
        X = np.stack([f if f is not None else np.full(dim, np.nan) for f in feats])
        G = np.stack([gray_hog_features(im) for im in imgs])
        A = None
        if adaptive is not None:
            fa = [extract(im, th, method="adaptive") for im in imgs]
            A = np.stack([f if f is not None else np.full(dim, np.nan) for f in fa])
        res[pname] = {"segmentation_success_rate": float(np.mean([f is not None for f in feats]))}
        extra = [("grayhog_svm", base, G)]
        if fusion is not None:
            fu = np.hstack([G, np.nan_to_num(X, nan=0.0), np.isnan(X).any(1, keepdims=True)])
            extra.append(("fusion_svm", fusion, fu))
        extra += ([("adaptive_svm", adaptive, A)] if adaptive is not None else [])
        for n, b, F in [(n, b, X) for n, b in models.items()] + extra:
            pred, _ = predict_all(b["pipeline"], F)
            res[pname][n] = {"accuracy": float(np.mean(pred == y)),
                             "macro_f1": float(f1_score(y, pred, labels=CLASSES, average="macro", zero_division=0)),
                             "no_hand_rate": float(np.mean(pred == NO_HAND))}
        print(f"{pname:18s} seg {res[pname]['segmentation_success_rate']:.3f} | " +
              " ".join(f"{n} {v['accuracy']:.3f}" for n, v in res[pname].items() if isinstance(v, dict)),
              flush=True)
    os.makedirs(args.out, exist_ok=True)
    with open(os.path.join(args.out, "metrics.json"), "w") as f:
        json.dump(res, f, indent=2)
    ex = rois[3]
    tiles = []
    for pname, fn in PERTURBATIONS.items():
        t = cv2.resize(fn(ex), (160, 160))
        cv2.putText(t, pname, (3, 152), cv2.FONT_HERSHEY_SIMPLEX, 0.38, (0, 255, 255), 1)
        tiles.append(t)
    cv2.imwrite(os.path.join(args.out, "perturbation_examples.png"), np.hstack(tiles))


if __name__ == "__main__":
    main()
