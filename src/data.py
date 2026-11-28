"""Dataset loading (HaGRIDv2 subset), FPV-style hand ROI cropping, augmentation, and a synthetic generator.

The wearable-camera scenario: the hand is close to the lens and fills a large part of the view.
HaGRID photos are taken at 0.5-4 m, so we emulate the egocentric hand ROI by cropping a square window of
`context` x the annotated hand box around the hand (the hand then covers roughly 40-60 % of the ROI,
as in a head-mounted camera). Every later stage only ever sees this ROI.
"""
import csv
import json
import os

import cv2
import numpy as np

CLASSES = ["palm", "fist", "peace", "stop", "like", "ok", "one", "three"]
PRETTY = {"palm": "Open palm", "fist": "Fist", "peace": "Peace", "stop": "Stop", "like": "Thumbs up",
          "ok": "OK", "one": "One (index up)", "three": "Three"}


# ----------------------------------------------------------------------------- HaGRID subset
def read_subset(raw_dir: str):
    """Rows of subset.csv whose image is on disk: dict(image_id, label, split, user_id, bbox[list], path)."""
    rows = []
    with open(os.path.join(raw_dir, "subset.csv")) as f:
        for r in csv.DictReader(f):
            r["bbox"] = json.loads(r["bbox"])
            r["path"] = os.path.join(raw_dir, "images", r["label"], r["image_id"] + ".jpg")
            if os.path.exists(r["path"]):
                rows.append(r)
    return rows


def roi_box(shape, bbox, context: float = 1.6, jitter=None):
    """(x0, y0, side) in pixels of the square ROI of side context*max(w, h) centred on the normalised hand box."""
    H, W = shape[:2]
    x, y, w, h = bbox
    cx, cy, side = (x + w / 2) * W, (y + h / 2) * H, context * max(w * W, h * H)
    if jitter is not None:
        dx, dy, ds = jitter
        cx, cy, side = cx + dx * side, cy + dy * side, side * (1 + ds)
    side = max(side, 8.0)
    return cx - side / 2, cy - side / 2, side


def crop_roi(img: np.ndarray, bbox, context: float = 1.6, out: int = 160, jitter=None) -> np.ndarray:
    """Square hand-centred ROI resized to out x out (replicate padding at the image border).

    jitter = (dx, dy, ds) fractions for random re-centring / re-scaling (training-time augmentation).
    """
    H, W = img.shape[:2]
    fx0, fy0, side = roi_box(img.shape, bbox, context, jitter)
    x0, y0 = int(round(fx0)), int(round(fy0))
    x1, y1 = x0 + int(round(side)), y0 + int(round(side))
    pad = max(0, -x0, -y0, x1 - W, y1 - H)
    if pad:
        img = cv2.copyMakeBorder(img, pad, pad, pad, pad, cv2.BORDER_REPLICATE)
        x0, y0, x1, y1 = x0 + pad, y0 + pad, x1 + pad, y1 + pad
    roi = img[y0:y1, x0:x1]
    return cv2.resize(roi, (out, out), interpolation=cv2.INTER_AREA if roi.shape[0] > out else cv2.INTER_LINEAR)


def landmark_mask(shape, bbox, landmarks, context: float = 1.6, out: int = 160) -> np.ndarray:
    """Pseudo ground-truth hand mask in ROI coordinates from the 21 HaGRID (MediaPipe) hand landmarks.

    Fingers are drawn as thick polylines along the kinematic chains and the palm as the hull of the
    wrist + finger bases; thickness scales with the hand size. Used only to tune / evaluate the HSV
    thresholds - never as a classifier input.
    """
    H, W = shape[:2]
    x0, y0, side = roi_box(shape, bbox, context)
    pts = np.array([[(lx * W - x0) / side * out, (ly * H - y0) / side * out] for lx, ly in landmarks])
    m = np.zeros((out, out), np.uint8)
    if len(pts) != 21:
        return m
    hand_size = np.linalg.norm(pts[0] - pts[9]) + 1e-6           # wrist -> middle-finger base
    t = max(2, int(0.28 * hand_size))
    palm = pts[[0, 1, 2, 5, 9, 13, 17]].astype(np.int32)
    cv2.fillConvexPoly(m, cv2.convexHull(palm), 255)
    for chain in ([0, 1, 2, 3, 4], [5, 6, 7, 8], [9, 10, 11, 12], [13, 14, 15, 16], [17, 18, 19, 20]):
        cv2.polylines(m, [pts[chain].astype(np.int32)], False, 255, t)
        for j in chain:
            cv2.circle(m, tuple(pts[j].astype(int)), t // 2, 255, -1)
    return m


def load_landmarks(raw_dir: str, rows) -> dict:
    """image_id -> 21 (x, y) normalised landmarks of the labelled hand, from the HaGRID annotation JSONs."""
    out, cache = {}, {}
    for r in rows:
        key = (r["split"], r["label"])
        if key not in cache:
            with open(os.path.join(raw_dir, "annotations", r["split"], r["label"] + ".json")) as f:
                cache[key] = json.load(f)
        a = cache[key][r["image_id"]]
        i = a["labels"].index(r["label"])
        lms = a.get("hand_landmarks") or []
        out[r["image_id"]] = lms[i] if i < len(lms) and lms[i] else []
    return out


# ----------------------------------------------------------------------------- augmentation
def motion_blur(img: np.ndarray, k: int, angle: float) -> np.ndarray:
    """Linear motion-blur kernel of length k at `angle` degrees: models head-motion blur in FPV video."""
    if k <= 1:
        return img
    kern = np.zeros((k, k), np.float32)
    kern[k // 2, :] = 1.0
    rot = cv2.getRotationMatrix2D((k / 2 - 0.5, k / 2 - 0.5), angle, 1.0)
    kern = cv2.warpAffine(kern, rot, (k, k))
    return cv2.filter2D(img, -1, kern / max(kern.sum(), 1e-6))


def adjust_gamma(img: np.ndarray, gamma: float) -> np.ndarray:
    lut = np.clip(((np.arange(256) / 255.0) ** gamma) * 255.0, 0, 255).astype(np.uint8)
    return cv2.LUT(img, lut)


def rotate(img: np.ndarray, deg: float) -> np.ndarray:
    h, w = img.shape[:2]
    m = cv2.getRotationMatrix2D((w / 2, h / 2), deg, 1.0)
    return cv2.warpAffine(img, m, (w, h), borderMode=cv2.BORDER_REPLICATE)


def augment(img: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """Random FPV-style augmentation of a hand ROI (applied to training images only).

    horizontal flip (left/right hand) - rotation +-20 deg (head roll) - gamma 0.6-1.6 and brightness +-25
    (unconstrained illumination) - motion blur k in {1,3,5,7} (head motion) - small hue shift +-4 (white balance).
    """
    out = img.copy()
    if rng.random() < 0.5:
        out = cv2.flip(out, 1)
    out = rotate(out, rng.uniform(-20, 20))
    out = adjust_gamma(out, float(np.exp(rng.uniform(np.log(0.6), np.log(1.6)))))
    out = cv2.convertScaleAbs(out, alpha=1.0, beta=rng.uniform(-25, 25))
    k = int(rng.choice([1, 1, 3, 5, 7]))
    out = motion_blur(out, k, rng.uniform(0, 180))
    hsv = cv2.cvtColor(out, cv2.COLOR_BGR2HSV).astype(np.int16)
    hsv[..., 0] = (hsv[..., 0] + int(rng.integers(-4, 5))) % 180
    return cv2.cvtColor(hsv.astype(np.uint8), cv2.COLOR_HSV2BGR)


# FPV perturbations used by the robustness evaluation (deterministic, one factor at a time)
PERTURBATIONS = {
    "clean": lambda im: im,
    "motion_blur_k9": lambda im: motion_blur(im, 9, 30),
    "motion_blur_k15": lambda im: motion_blur(im, 15, 30),
    "dark_gamma2.0": lambda im: adjust_gamma(im, 2.0),
    "bright_gamma0.5": lambda im: adjust_gamma(im, 0.5),
    "shadow_half": lambda im: _half_shadow(im),
    "gauss_noise_s15": lambda im: np.clip(im + np.random.default_rng(0).normal(0, 15, im.shape), 0, 255)
    .astype(np.uint8),
    "rotate_30": lambda im: rotate(im, 30),
    "scale_down_0.6": lambda im: _rescale(im, 0.6),
    "jpeg_q20": lambda im: cv2.imdecode(cv2.imencode(".jpg", im, [cv2.IMWRITE_JPEG_QUALITY, 20])[1], 1),
}


def _half_shadow(im):
    out = im.astype(np.float32)
    out[:, : im.shape[1] // 2] *= 0.45
    return out.astype(np.uint8)


def _rescale(im, s):
    """Hand appears smaller (arm extended / camera further): shrink and pad with replicated border."""
    h, w = im.shape[:2]
    small = cv2.resize(im, (int(w * s), int(h * s)), interpolation=cv2.INTER_AREA)
    py, px = (h - small.shape[0]) // 2, (w - small.shape[1]) // 2
    return cv2.copyMakeBorder(small, py, h - small.shape[0] - py, px, w - small.shape[1] - px, cv2.BORDER_REPLICATE)


# ----------------------------------------------------------------------------- synthetic sanity-check data
SYNTH_CLASSES = ["fist", "one", "peace", "three", "palm"]       # 0, 1, 2, 3, 5 extended fingers


def synthetic_hand(n_fingers: int, rng: np.random.Generator, size: int = 160) -> np.ndarray:
    """A cartoon skin-coloured hand (palm ellipse + n finger capsules) on a cluttered random background.

    Only used to sanity-check that the pipeline can learn when the signal is known to be present.
    """
    # cluttered background with non-skin hues (greens / blues / purples), random brightness
    bg_hsv = np.stack([rng.integers(40, 150, (8, 8)), rng.integers(60, 255, (8, 8)),
                       rng.integers(40, 255, (8, 8))], -1).astype(np.uint8)
    bg = cv2.cvtColor(bg_hsv, cv2.COLOR_HSV2BGR)
    img = cv2.resize(bg, (size, size), interpolation=cv2.INTER_CUBIC)
    img = cv2.GaussianBlur(img, (0, 0), 3)
    hsv_skin = np.uint8([[[rng.integers(5, 18), rng.integers(70, 150), rng.integers(140, 230)]]])
    skin = tuple(int(v) for v in cv2.cvtColor(hsv_skin, cv2.COLOR_HSV2BGR)[0, 0])
    c = np.array([size / 2 + rng.normal(0, 6), size * 0.62 + rng.normal(0, 6)])
    s = size * rng.uniform(0.17, 0.22)
    ang = rng.uniform(-20, 20)
    cv2.ellipse(img, tuple(int(v) for v in c), (int(s), int(s * 1.1)), ang, 0, 360, skin, -1)
    cv2.ellipse(img, (int(c[0]), int(c[1] + s)), (int(s * 0.55), int(s * 0.9)), ang, 0, 360, skin, -1)  # wrist
    spread = {0: [], 1: [0], 2: [-12, 12], 3: [-22, 0, 22], 5: [-45, -22, 0, 22, 45]}[n_fingers]
    for k, a in enumerate(spread):
        th = np.deg2rad(a + ang - 90 + (35 if n_fingers == 5 and k == 0 else 0))
        L = s * rng.uniform(1.3, 1.6) * (0.7 if n_fingers == 5 and k == 0 else 1.0)
        base = c + 0.8 * s * np.array([np.cos(th), np.sin(th)])
        tip = base + L * np.array([np.cos(th), np.sin(th)])
        cv2.line(img, tuple(int(v) for v in base), tuple(int(v) for v in tip), skin, int(s * 0.38))
        cv2.circle(img, tuple(int(v) for v in tip), int(s * 0.19), skin, -1)
    noise = rng.normal(0, 6, img.shape)
    return np.clip(img + noise, 0, 255).astype(np.uint8)


def synthetic_dataset(n_per_class: int = 200, seed: int = 0):
    rng = np.random.default_rng(seed)
    fingers = {"fist": 0, "one": 1, "peace": 2, "three": 3, "palm": 5}
    X, y = [], []
    for cls in SYNTH_CLASSES:
        for _ in range(n_per_class):
            X.append(synthetic_hand(fingers[cls], rng))
            y.append(cls)
    return X, np.array(y)
