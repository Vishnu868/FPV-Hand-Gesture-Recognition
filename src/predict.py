"""Inference on images: prints / saves the predicted gesture for each image and writes annotated copies.

    python src/predict.py --model results/models/svm.joblib --images samples/*.jpg --out outputs/predictions
    python src/predict.py --model results/models/svm.joblib --hagrid-test 16      # demo on real test images

Input images are treated as FPV frames / hand ROIs (the hand is the dominant skin region).
"""
import argparse
import csv
import glob
import os
import sys

import cv2
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from data import crop_roi, read_subset  # noqa: E402
from recognizer import GestureRecognizer, draw  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="results/models/svm.joblib")
    ap.add_argument("--images", nargs="*", default=[])
    ap.add_argument("--hagrid-test", type=int, default=0, help="also run on N random HaGRID test ROIs")
    ap.add_argument("--raw", default="data/raw/hagrid")
    ap.add_argument("--calib", default=None)
    ap.add_argument("--out", default="outputs/predictions")
    ap.add_argument("--grid", default=None, help="optional path of a contact sheet PNG")
    args = ap.parse_args()

    rec = GestureRecognizer(args.model, args.calib)
    items = []
    for pat in args.images:
        for p in sorted(glob.glob(pat)):
            items.append((os.path.basename(p), cv2.imread(p), ""))
    if args.hagrid_test:
        rows = [r for r in read_subset(args.raw) if r["split"] == "test"]
        rng = np.random.default_rng(0)
        for i in rng.permutation(len(rows))[:args.hagrid_test]:
            r = rows[i]
            items.append((r["image_id"] + ".jpg", crop_roi(cv2.imread(r["path"]), r["bbox"], out=240), r["label"]))
    if not items:
        raise SystemExit("no images given (use --images or --hagrid-test)")

    os.makedirs(args.out, exist_ok=True)
    tiles, n_ok = [], 0
    with open(os.path.join(args.out, "predictions.csv"), "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["image", "true", "pred", "confidence", "latency_ms"])
        for name, img, true in items:
            res = rec.predict(img)
            n_ok += res["label"] == true
            w.writerow([name, true, res["label"], f"{res['confidence']:.3f}", f"{res['timings_ms']['total']:.2f}"])
            view = draw(img, res)
            if true:
                col = (0, 200, 0) if res["label"] == true else (0, 0, 255)
                cv2.putText(view, f"true: {true}", (8, view.shape[0] - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.6, col, 2)
            cv2.imwrite(os.path.join(args.out, name), view)
            tiles.append(cv2.resize(view, (240, 240)))
            print(f"{name:45s} true={true or '-':7s} pred={res['label']:9s} conf={res['confidence']:.2f} "
                  f"({res['timings_ms']['total']:.1f} ms)")
    if any(t for _, _, t in items):
        print(f"accuracy on labelled demo images: {n_ok}/{sum(1 for _, _, t in items if t)}")
    if args.grid:
        cols = 4
        while len(tiles) % cols:
            tiles.append(np.zeros_like(tiles[0]))
        sheet = np.vstack([np.hstack(tiles[i:i + cols]) for i in range(0, len(tiles), cols)])
        cv2.imwrite(args.grid, sheet)


if __name__ == "__main__":
    main()
