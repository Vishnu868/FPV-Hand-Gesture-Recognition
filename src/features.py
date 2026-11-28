"""Stages 5-8: edges, topological contour descriptors, Hu moments, HOG  ->  feature vector F.

F = [log-area, log-perimeter, solidity, aspect, extent, circularity, finger_count, edge_density,  Hu1..Hu7,  HOG1..HOGn]
"""
import cv2
import numpy as np
from skimage.feature import hog

from segmentation import DEFAULT, dominant_contour, hand_roi, normalise_blob

N_GEOM, N_HU = 8, 7
HOG_PARAMS = dict(orientations=9, pixels_per_cell=(16, 16), cells_per_block=(2, 2), block_norm="L2-Hys")


# ----------------------------------------------------------------------------- edges (Sobel + Canny)
def sobel_gradients(gray: np.ndarray):
    """G = sqrt(Gx^2 + Gy^2), theta = atan2(Gy, Gx)."""
    g = gray.astype(np.float32)
    gx = cv2.Sobel(g, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(g, cv2.CV_32F, 0, 1, ksize=3)
    return np.sqrt(gx ** 2 + gy ** 2), np.arctan2(gy, gx)


def canny_edges(gray: np.ndarray, low: int = 50, high: int = 150) -> np.ndarray:
    """Gaussian smoothing -> gradients -> non-maximum suppression -> hysteresis (low, high)."""
    return cv2.Canny(cv2.GaussianBlur(gray, (5, 5), 1.0), low, high)


# ----------------------------------------------------------------------------- contour geometry
def shoelace_area(contour: np.ndarray) -> float:
    """A = 1/2 |sum_i (x_i y_{i+1} - x_{i+1} y_i)|."""
    pts = contour.reshape(-1, 2).astype(np.float64)
    x, y = pts[:, 0], pts[:, 1]
    return 0.5 * abs(np.dot(x, np.roll(y, -1)) - np.dot(np.roll(x, -1), y))


def convexity_defects(contour: np.ndarray):
    hull = cv2.convexHull(contour, returnPoints=False)
    if hull is None or len(hull) < 4:
        return None
    try:
        return cv2.convexityDefects(contour, np.sort(hull, axis=0))
    except cv2.error:
        return None


def finger_count(contour: np.ndarray, min_depth_frac: float = 0.12) -> int:
    """Count deep, narrow valleys between fingers using the convex-hull defects.

    A defect (start s, end e, far point f, depth d) is a finger gap if the angle at f is < 90 degrees
    (law of cosines) and d is at least `min_depth_frac` of the bounding-box size (scale invariant).
    k gaps -> k + 1 extended fingers; no gap -> 0 or 1 (ambiguous, reported as 0).
    """
    defects = convexity_defects(contour)
    if defects is None:
        return 0
    _, _, w, h = cv2.boundingRect(contour)
    min_depth = min_depth_frac * max(w, h)
    gaps = 0
    for s, e, f, d in defects.reshape(-1, 4):
        ps, pe, pf = contour[s][0].astype(float), contour[e][0].astype(float), contour[f][0].astype(float)
        a, b, c = np.linalg.norm(pe - ps), np.linalg.norm(pf - ps), np.linalg.norm(pe - pf)
        angle = np.arccos(np.clip((b ** 2 + c ** 2 - a ** 2) / (2 * b * c + 1e-8), -1, 1))
        if angle < np.pi / 2 and d / 256.0 > min_depth:          # OpenCV depth is fixed-point (x256)
            gaps += 1
    return min(gaps + 1, 5) if gaps else 0


def geometric_features(contour: np.ndarray, mask: np.ndarray) -> np.ndarray:
    area = shoelace_area(contour)
    perimeter = cv2.arcLength(contour, True)
    hull_area = cv2.contourArea(cv2.convexHull(contour)) + 1e-8
    x, y, w, h = cv2.boundingRect(contour)
    edges = canny_edges(mask)
    return np.array([
        np.log1p(area), np.log1p(perimeter),
        area / hull_area,                                    # solidity
        w / (h + 1e-8),                                      # aspect ratio
        area / (w * h + 1e-8),                               # extent
        4 * np.pi * area / (perimeter ** 2 + 1e-8),          # circularity
        finger_count(contour),
        edges.mean() / 255.0,                                # edge density of the normalised silhouette
    ], dtype=np.float64)


def hu_features(mask: np.ndarray) -> np.ndarray:
    """Seven Hu invariants (translation / scale / rotation invariant), log-scaled: -sign(h) log10|h|."""
    hu = cv2.HuMoments(cv2.moments(mask, binaryImage=True)).ravel()
    return -np.sign(hu) * np.log10(np.abs(hu) + 1e-30)


def hog_features(img: np.ndarray) -> np.ndarray:
    return hog(img, feature_vector=True, **HOG_PARAMS)


def feature_groups(n_total: int) -> dict:
    """Column slices of each feature family inside F (used for ablations)."""
    return {"geometry": slice(0, N_GEOM), "hu": slice(N_GEOM, N_GEOM + N_HU), "hog": slice(N_GEOM + N_HU, n_total)}


def extract(bgr: np.ndarray, th=DEFAULT, size: int = 128, return_roi: bool = False, method: str = "fixed"):
    """Full feature vector F (geometry, Hu1..7, HOG of the silhouette), or None if no hand is found."""
    roi = hand_roi(bgr, size=size, th=th, method=method)
    if roi is None:
        return (None, None) if return_roi else None
    f = features_from_roi(roi)
    return (f, roi) if return_roi else f


def features_from_roi(roi) -> np.ndarray:
    mask, contour, _ = roi
    return np.concatenate([geometric_features(contour, mask), hu_features(mask), hog_features(mask)])


def extract_from_mask(mask: np.ndarray, size: int = 128):
    """Same feature vector F computed from a given binary mask (e.g. the landmark 'oracle' mask)."""
    c = dominant_contour(mask, prefer_centre=True)
    if c is None:
        return None
    return features_from_roi(normalise_blob(mask.shape, c, size))


# ----------------------------------------------------------------------------- baseline descriptors
def gray_hog_features(bgr: np.ndarray, size: int = 128) -> np.ndarray:
    """Baseline without segmentation: HOG of the whole grey-level ROI (background included)."""
    g = cv2.resize(cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY), (size, size), interpolation=cv2.INTER_AREA)
    return hog(cv2.equalizeHist(g), feature_vector=True, **HOG_PARAMS)


def raw_pixel_features(bgr: np.ndarray, size: int = 24) -> np.ndarray:
    """Baseline: down-sampled grey pixels."""
    g = cv2.resize(cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY), (size, size), interpolation=cv2.INTER_AREA)
    return g.astype(np.float32).ravel() / 255.0
