"""Data-driven choice of the HSV skin thresholds (training split only).

For each training ROI we have a pseudo ground-truth hand mask drawn from HaGRID's 21 hand landmarks.
We grid-search (H_max, S_min, S_max, V_min, hue wrap-around) and keep the setting with the highest mean IoU
between the final selected hand blob and the landmark mask. The README's default thresholds are reported
alongside. Test-split IoU is computed once, for the report, with the chosen thresholds.

    python scripts/tune_skin.py --raw data/raw/hagrid --out results
"""
import argparse
import itertools
import json
import os
import sys

import cv2
import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
from data import crop_roi, landmark_mask, load_landmarks, read_subset  # noqa: E402
from segmentation import (DEFAULT, SkinThresholds, clean_mask, dominant_contour, hand_mask, mask_iou,  # noqa: E402
                          to_hsv)


def prepare(rows, raw, n, seed=0):
    rng = np.random.default_rng(seed)
    rows = [rows[i] for i in rng.permutation(len(rows))[:n]]
    lms = load_landmarks(raw, rows)
    items = []
    for r in rows:
        if len(lms[r["image_id"]]) != 21:
            continue
        img = cv2.imread(r["path"])
        roi = crop_roi(img, r["bbox"])
        items.append((to_hsv(roi), landmark_mask(img.shape, r["bbox"], lms[r["image_id"]]), r["label"], roi))
    return items


def iou_for(items, th: SkinThresholds):
    ious, found = [], 0
    lo, hi = th.as_bounds()
    for hsv, gt, _, _ in items:
        m = cv2.inRange(hsv, lo, hi)
        if th.h_wrap <= 180:
            m |= cv2.inRange(hsv, np.array([th.h_wrap, th.s_min, th.v_min], np.uint8),
                             np.array([180, th.s_max, 255], np.uint8))
        m = clean_mask(m)
        c = dominant_contour(m)
        pred = np.zeros_like(m)
        if c is not None:
            found += 1
            cv2.drawContours(pred, [c], -1, 255, cv2.FILLED)
        ious.append(mask_iou(pred, gt))
    return float(np.mean(ious)), found / len(items), ious


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--raw", default="data/raw/hagrid")
    ap.add_argument("--out", default="results")
    ap.add_argument("--n", type=int, default=480, help="training ROIs used for the search")
    args = ap.parse_args()
    rows = read_subset(args.raw)
    train = prepare([r for r in rows if r["split"] == "train"], args.raw, args.n)
    test = prepare([r for r in rows if r["split"] == "test"], args.raw, 10 ** 9)
    print(f"{len(train)} training ROIs for the search, {len(test)} test ROIs for reporting")

    grid = itertools.product([15, 20, 25, 30], [20, 40, 60, 80], [150, 180, 220, 255], [40, 80, 120], [165, 181])
    results = []
    for h_max, s_min, s_max, v_min, wrap in grid:
        th = SkinThresholds(0, h_max, s_min, s_max, v_min, wrap)
        miou, found, _ = iou_for(train, th)
        results.append((miou, found, th))
    results.sort(key=lambda t: -t[0])
    best = results[0][2]
    d_tr, d_found, _ = iou_for(train, DEFAULT)
    b_te, b_found, b_ious = iou_for(test, best)
    d_te, d_found_te, d_ious = iou_for(test, DEFAULT)
    # extension: adaptive per-ROI back-projection seeded by the tuned thresholds
    a_ious = [mask_iou(hand_mask(roi, best, method="adaptive"), gt) for _, gt, _, roi in test]
    a_found = float(np.mean([hand_mask(roi, best, method="adaptive").any() for _, _, _, roi in test]))
    per_class = {}
    for (_, _, lab, _), bi, di, ai in zip(test, b_ious, d_ious, a_ious):
        per_class.setdefault(lab, [[], [], []])
        per_class[lab][0].append(bi)
        per_class[lab][1].append(di)
        per_class[lab][2].append(ai)

    os.makedirs(args.out, exist_ok=True)
    with open(os.path.join(args.out, "skin_thresholds.json"), "w") as f:
        json.dump({k: getattr(best, k) for k in SkinThresholds.__dataclass_fields__}, f, indent=2)
    report = {
        "search_space": "H_max{15,20,25,30} x S_min{20,40,60,80} x S_max{150,180,220,255} x V_min{40,80,120} x wrap{on,off}",
        "n_train_rois": len(train), "n_test_rois": len(test),
        "default": {"thresholds": DEFAULT.__dict__, "train_miou": d_tr, "test_miou": d_te,
                    "test_found_rate": d_found_te},
        "tuned": {"thresholds": best.__dict__, "train_miou": results[0][0], "test_miou": b_te,
                  "test_found_rate": b_found},
        "adaptive_extension": {"test_miou": float(np.mean(a_ious)), "test_found_rate": a_found},
        "test_miou_per_class": {k: {"tuned": float(np.mean(v[0])), "default": float(np.mean(v[1])),
                                    "adaptive": float(np.mean(v[2]))}
                                for k, v in per_class.items()},
        "top10": [{"train_miou": m, "found": fr, **t.__dict__} for m, fr, t in results[:10]],
    }
    with open(os.path.join(args.out, "skin_tuning.json"), "w") as f:
        json.dump(report, f, indent=2)
    print(json.dumps({k: report[k] for k in ("default", "tuned", "adaptive_extension")}, indent=2))


if __name__ == "__main__":
    main()
