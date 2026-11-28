"""SYNTHETIC sanity check (not a result about real gestures).

Generates cartoon skin-coloured hands with 0/1/2/3/5 extended fingers on random cluttered backgrounds and
runs the *same* segmentation + feature + classifier pipeline. If the pipeline works, accuracy must be high
here, because the class signal (finger count / silhouette) is known to be present and cleanly segmentable.

    python scripts/run_synthetic.py --out results/synthetic
"""
import argparse
import warnings
import json
import os
import sys

warnings.filterwarnings("ignore", category=FutureWarning)

import cv2
import numpy as np
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score
from sklearn.model_selection import train_test_split

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
from data import SYNTH_CLASSES, synthetic_dataset  # noqa: E402
from features import extract  # noqa: E402
from train import make_pipeline  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=240, help="images per class")
    ap.add_argument("--out", default="results/synthetic")
    args = ap.parse_args()
    imgs, y = synthetic_dataset(args.n, seed=0)
    feats = [extract(im) for im in imgs]
    ok = np.array([f is not None for f in feats])
    X = np.stack([f for f in feats if f is not None])
    y = y[ok]
    Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=0.25, stratify=y, random_state=0)
    res = {"WARNING": "synthetic data - pipeline sanity check only", "n_images": len(imgs),
           "segmentation_success_rate": float(ok.mean()), "test_size": int(len(yte)), "models": {}}
    params = {"knn": {"n_neighbors": 5}, "svm": {"C": 10}, "rf": {"max_features": "sqrt"}, "mlp": {"alpha": 1e-3}}
    for name, p in params.items():
        pipe = make_pipeline(name, p, X.shape[1]).fit(Xtr, ytr)
        pr = pipe.predict(Xte)
        res["models"][name] = {"accuracy": float(accuracy_score(yte, pr)),
                               "macro_f1": float(f1_score(yte, pr, average="macro")),
                               "confusion_matrix": confusion_matrix(yte, pr, labels=SYNTH_CLASSES).tolist()}
        print(f"{name}: acc {res['models'][name]['accuracy']:.4f}  macro-F1 {res['models'][name]['macro_f1']:.4f}")
    res["finger_count_by_class"] = {c: np.bincount(X[y == c][:, 6].astype(int), minlength=6).tolist()
                                    for c in SYNTH_CLASSES}
    os.makedirs(args.out, exist_ok=True)
    with open(os.path.join(args.out, "metrics.json"), "w") as f:
        json.dump(res, f, indent=2)
    sheet = np.vstack([np.hstack([imgs[c * args.n + k] for k in range(6)]) for c in range(len(SYNTH_CLASSES))])
    cv2.imwrite(os.path.join(args.out, "synthetic_examples.png"), sheet)


if __name__ == "__main__":
    main()
