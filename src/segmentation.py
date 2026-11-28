"""Deterministic skin segmentation in HSV space + morphological cleaning + dominant-contour selection.

Stages 2-4 and 6 of the pipeline:
    RGB -> HSV  ->  Mask(x, y) = 1  iff  H_min <= H <= H_max  and  S_min <= S <= S_max  (and V >= V_min)
            ->  opening (erode then dilate) removes speckle  ->  closing (dilate then erode) fills holes
            ->  external contours  ->  the hand = largest skin blob near the ROI centre
"""
from dataclasses import dataclass

import cv2
import numpy as np


@dataclass(frozen=True)
class SkinThresholds:
    """OpenCV HSV ranges: H in [0, 180], S and V in [0, 255].

    `h_wrap` adds the red end of the hue circle (H >= h_wrap), because skin hue straddles H = 0.
    """
    h_min: int = 0
    h_max: int = 25
    s_min: int = 40
    s_max: int = 180
    v_min: int = 50
    h_wrap: int = 170          # set to 181 to disable the wrap-around band

    def as_bounds(self):
        lo = np.array([self.h_min, self.s_min, self.v_min], np.uint8)
        hi = np.array([self.h_max, self.s_max, 255], np.uint8)
        return lo, hi


DEFAULT = SkinThresholds()          # README defaults; data-tuned values live in results/skin_thresholds.json
KERNEL = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))


def load_thresholds(path: str = None) -> SkinThresholds:
    """Thresholds from a JSON file written by scripts/tune_skin.py, or the defaults if it does not exist."""
    import json
    import os
    if path and os.path.exists(path):
        with open(path) as f:
            d = json.load(f)
        return SkinThresholds(**{k: int(v) for k, v in d.items() if k in SkinThresholds.__dataclass_fields__})
    return DEFAULT


def to_hsv(bgr: np.ndarray, blur: int = 5) -> np.ndarray:
    """Gaussian-smooth (suppresses sensor noise / JPEG blocks) then convert BGR -> HSV."""
    if blur:
        bgr = cv2.GaussianBlur(bgr, (blur, blur), 0)
    return cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV)


def raw_skin_mask(bgr: np.ndarray, th: SkinThresholds = DEFAULT) -> np.ndarray:
    """Pixel-wise logical threshold matrix (uint8 0/255) before any morphology."""
    hsv = to_hsv(bgr)
    lo, hi = th.as_bounds()
    mask = cv2.inRange(hsv, lo, hi)
    if th.h_wrap <= 180:
        lo2 = np.array([th.h_wrap, th.s_min, th.v_min], np.uint8)
        hi2 = np.array([180, th.s_max, 255], np.uint8)
        mask |= cv2.inRange(hsv, lo2, hi2)
    return mask


def clean_mask(mask: np.ndarray, kernel=KERNEL, iterations: int = 2) -> np.ndarray:
    """Opening  A o B = (A ⊖ B) ⊕ B  removes speckle; closing  A • B = (A ⊕ B) ⊖ B  fills holes."""
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel, iterations=iterations)
    return cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel, iterations=iterations)


def skin_mask(bgr: np.ndarray, th: SkinThresholds = DEFAULT) -> np.ndarray:
    return clean_mask(raw_skin_mask(bgr, th))


def dominant_contour(mask: np.ndarray, min_area_frac: float = 0.02, prefer_centre: bool = True):
    """Pick the hand blob: large and (for a hand-centred ROI) close to the image centre.

    score = area / (1 + d / diag), d = distance from blob centroid to image centre.
    Returns None if no blob covers at least `min_area_frac` of the image.
    """
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    if not contours:
        return None
    h, w = mask.shape[:2]
    min_area = min_area_frac * h * w
    best, best_score = None, -1.0
    diag = np.hypot(h, w)
    for c in contours:
        a = cv2.contourArea(c)
        if a < min_area:
            continue
        score = a
        if prefer_centre:
            m = cv2.moments(c)
            cx, cy = m["m10"] / (m["m00"] + 1e-8), m["m01"] / (m["m00"] + 1e-8)
            score = a / (1.0 + 4.0 * np.hypot(cx - w / 2, cy - h / 2) / diag)
        if score > best_score:
            best, best_score = c, score
    return best


def normalise_blob(shape, c, size: int = 128):
    """Filled silhouette of contour c, cropped to its bounding box, padded to a square, resized to size x size.

    Returns (crop, contour, bounding box). Padding (instead of stretching) keeps the aspect ratio, so the
    shape descriptors computed on the crop stay meaningful.
    """
    x, y, w, h = cv2.boundingRect(c)
    filled = np.zeros(shape[:2], np.uint8)
    cv2.drawContours(filled, [c], -1, 255, thickness=cv2.FILLED)
    crop = filled[y:y + h, x:x + w]
    side = max(w, h)
    sq = np.zeros((side, side), np.uint8)
    oy, ox = (side - h) // 2, (side - w) // 2
    sq[oy:oy + h, ox:ox + w] = crop
    crop = cv2.resize(sq, (size, size), interpolation=cv2.INTER_NEAREST)
    return crop, c, (x, y, w, h)


def hand_roi(bgr: np.ndarray, size: int = 128, th: SkinThresholds = DEFAULT, prefer_centre: bool = True):
    """(normalised filled mask crop size x size, contour, bounding box) of the hand blob, or None."""
    mask = skin_mask(bgr, th)
    c = dominant_contour(mask, prefer_centre=prefer_centre)
    if c is None:
        return None
    return normalise_blob(mask.shape, c, size)


def hand_mask(bgr: np.ndarray, th: SkinThresholds = DEFAULT) -> np.ndarray:
    """Filled mask of the selected hand blob in image coordinates (all zeros if none found)."""
    mask = skin_mask(bgr, th)
    out = np.zeros_like(mask)
    c = dominant_contour(mask)
    if c is not None:
        cv2.drawContours(out, [c], -1, 255, thickness=cv2.FILLED)
    return out


def mask_iou(a: np.ndarray, b: np.ndarray) -> float:
    a, b = a > 0, b > 0
    union = np.logical_or(a, b).sum()
    return float(np.logical_and(a, b).sum() / union) if union else 1.0
