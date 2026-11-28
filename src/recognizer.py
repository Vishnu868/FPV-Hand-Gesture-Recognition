"""End-to-end gesture recogniser used by predict.py, realtime.py and the latency benchmark.

frame (BGR) -> [optional undistort with K, dist] -> hand ROI -> HSV mask -> contour -> F -> classifier -> label
"""
import time

import cv2
import joblib
import numpy as np

from features import features_from_roi, gray_hog_features
from segmentation import SkinThresholds, hand_roi


class GestureRecognizer:
    def __init__(self, model_path: str, calib_path: str = None, min_conf: float = 0.0):
        bundle = joblib.load(model_path)
        self.pipe = bundle["pipeline"]
        self.classes = list(self.pipe.classes_)
        self.feature = bundle.get("feature", "main")
        th = bundle.get("thresholds")
        self.th = SkinThresholds(**th) if th else SkinThresholds()
        self.method = bundle.get("method", "fixed")
        self.min_conf = min_conf
        self.K = self.dist = None
        if calib_path:
            c = np.load(calib_path)
            self.K, self.dist = c["K"], c["dist"]

    def predict(self, bgr: np.ndarray, roi_size: int = 160):
        """Returns dict(label, confidence, probs, box, mask, timings_ms). `bgr` is the hand ROI / FPV frame."""
        t = {}
        t0 = time.perf_counter()
        if self.K is not None:
            bgr = cv2.undistort(bgr, self.K, self.dist)
        h, w = bgr.shape[:2]
        scale = roi_size / max(h, w)
        small = cv2.resize(bgr, (max(1, int(w * scale)), max(1, int(h * scale))), interpolation=cv2.INTER_AREA)
        t["preprocess"] = time.perf_counter() - t0

        t0 = time.perf_counter()
        if self.feature == "gray":                     # baseline: no segmentation stage at all
            feat, roi = None, None
        else:
            roi = hand_roi(small, th=self.th, method=self.method)
            feat = None
        t["segmentation"] = time.perf_counter() - t0
        t0 = time.perf_counter()
        if self.feature == "fusion":                   # extension: grey HOG + silhouette features + no-blob flag
            sil = features_from_roi(roi) if roi is not None else None
            n_sil = self.pipe.n_features_in_ - len(gray_hog_features(small)) - 1
            feat = np.concatenate([gray_hog_features(small), sil if sil is not None else np.zeros(n_sil),
                                   [0.0 if sil is not None else 1.0]])
        elif self.feature == "gray":
            feat = gray_hog_features(small)
        elif roi is not None:
            feat = features_from_roi(roi)
        t["features"] = time.perf_counter() - t0

        out = {"label": "no_hand", "confidence": 0.0, "probs": {}, "box": None, "mask": None}
        t0 = time.perf_counter()
        if feat is not None:
            if hasattr(self.pipe, "predict_proba"):
                p = self.pipe.predict_proba(feat[None])[0]
                i = int(np.argmax(p))
                out.update(label=self.classes[i], confidence=float(p[i]),
                           probs={c: float(v) for c, v in zip(self.classes, p)})
            else:
                out.update(label=str(self.pipe.predict(feat[None])[0]), confidence=1.0)
            if out["confidence"] < self.min_conf:
                out["label"] = "uncertain"
        t["classifier"] = time.perf_counter() - t0
        if roi is not None:
            x, y, bw, bh = roi[2]
            out["box"] = tuple(int(round(v / scale)) for v in (x, y, bw, bh))
            out["mask"] = roi[0]
        out["timings_ms"] = {k: 1000 * v for k, v in t.items()}
        out["timings_ms"]["total"] = sum(out["timings_ms"].values())
        return out


def draw(frame: np.ndarray, res: dict, fps: float = None) -> np.ndarray:
    view = frame.copy()
    if res.get("box"):
        x, y, w, h = res["box"]
        cv2.rectangle(view, (x, y), (x + w, y + h), (255, 0, 255), 2)
    label = res["label"].upper() + (f" {res['confidence']:.0%}" if res["confidence"] else "")
    cv2.rectangle(view, (0, 0), (view.shape[1], 34), (0, 0, 0), -1)
    cv2.putText(view, f"GESTURE: {label}", (8, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
    if fps is not None:
        cv2.putText(view, f"{fps:.0f} FPS", (view.shape[1] - 95, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.7,
                    (0, 255, 0), 2)
    return view
