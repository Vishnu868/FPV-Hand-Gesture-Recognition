"""Stage 1: pinhole camera model and calibration.

    s [u v 1]^T = K [R | t] [X Y Z 1]^T = P [X Y Z 1]^T,     K = [[fx, γ, cx], [0, fy, cy], [0, 0, 1]]

Direct Linear Transformation (DLT): every 3-D <-> 2-D correspondence gives two linear equations in the
12 entries of P. Stacking n >= 6 correspondences gives A p = 0 (A is 2n x 12); the least-squares solution
with ||p|| = 1 is the right singular vector of A for the smallest singular value (the SVD null space).
P is then split into K, R, t with an RQ decomposition of its left 3x3 block.

`calibrate_checkerboard` wraps OpenCV's Zhang calibration (adds lens distortion) for real cameras.
"""
import glob

import cv2
import numpy as np


# ----------------------------------------------------------------------------- DLT
def _normalise(pts: np.ndarray):
    """Hartley normalisation: zero mean, mean distance sqrt(d) from the origin. Returns (pts_h, T)."""
    d = pts.shape[1]
    mean = pts.mean(0)
    scale = np.sqrt(d) / (np.linalg.norm(pts - mean, axis=1).mean() + 1e-12)
    T = np.eye(d + 1)
    T[:d, :d] *= scale
    T[:d, d] = -scale * mean
    ph = np.hstack([pts, np.ones((len(pts), 1))]) @ T.T
    return ph, T


def dlt_projection_matrix(X: np.ndarray, x: np.ndarray, normalise: bool = True) -> np.ndarray:
    """Estimate the 3x4 projection matrix P from n >= 6 world points X (n,3) and pixels x (n,2)."""
    X, x = np.asarray(X, float), np.asarray(x, float)
    if len(X) < 6:
        raise ValueError("DLT needs at least 6 non-coplanar correspondences")
    if normalise:
        Xh, T3 = _normalise(X)
        xh, T2 = _normalise(x)
    else:
        Xh, xh = np.hstack([X, np.ones((len(X), 1))]), np.hstack([x, np.ones((len(x), 1))])
        T3, T2 = np.eye(4), np.eye(3)
    rows = []
    for Xi, (u, v, w) in zip(Xh, xh):
        rows.append(np.concatenate([np.zeros(4), -w * Xi, v * Xi]))
        rows.append(np.concatenate([w * Xi, np.zeros(4), -u * Xi]))
    A = np.array(rows)                                   # (2n, 12)
    _, _, Vt = np.linalg.svd(A)
    P = Vt[-1].reshape(3, 4)                             # null-space vector, ||p|| = 1
    P = np.linalg.inv(T2) @ P @ T3                       # undo normalisation
    return P / np.linalg.norm(P[2, :3])


def rq(M: np.ndarray):
    """RQ decomposition M = R Q (R upper-triangular, Q orthonormal) via QR of the flipped matrix."""
    flip = np.flipud(np.eye(3))
    Q, R = np.linalg.qr((flip @ M).T)
    R = flip @ R.T @ flip
    Q = flip @ Q.T
    return R, Q


def decompose_projection(P: np.ndarray):
    """P = K [R | t]  ->  (K with K[2,2] = 1 and positive focal lengths, R in SO(3), t)."""
    K, R = rq(P[:, :3])
    S = np.diag(np.sign(np.diag(K)))                     # make the diagonal of K positive
    K, R = K @ S, S @ R
    t = np.linalg.solve(K, P[:, 3])
    if np.linalg.det(R) < 0:                             # P is defined up to sign
        R, t = -R, -t
    return K / K[2, 2], R, t


def project(P: np.ndarray, X: np.ndarray) -> np.ndarray:
    Xh = np.hstack([X, np.ones((len(X), 1))])
    x = Xh @ P.T
    return x[:, :2] / x[:, 2:3]


def reprojection_rmse(P, X, x) -> float:
    return float(np.sqrt(np.mean(np.sum((project(P, X) - x) ** 2, axis=1))))


def look_at(eye, target, up=(0, 0, 1)):
    """Rotation R and translation t of a camera at `eye` looking at `target` (OpenCV convention, y down)."""
    eye, target, up = map(lambda v: np.asarray(v, float), (eye, target, up))
    z = target - eye
    z /= np.linalg.norm(z)
    xa = np.cross(z, up)
    xa /= np.linalg.norm(xa)
    ya = np.cross(z, xa)
    R = np.vstack([xa, ya, z])
    return R, -R @ eye


# ----------------------------------------------------------------------------- OpenCV checkerboard
def checkerboard_points(rows: int, cols: int, square: float) -> np.ndarray:
    objp = np.zeros((rows * cols, 3), np.float32)
    objp[:, :2] = np.mgrid[0:cols, 0:rows].T.reshape(-1, 2) * square
    return objp


def calibrate_images(images, rows=6, cols=9, square=25.0):
    """Zhang calibration from checkerboard images. Returns (rms, K, dist, n_used)."""
    objp = checkerboard_points(rows, cols, square)
    obj_pts, img_pts, size = [], [], None
    crit = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 30, 1e-3)
    for img in images:
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY) if img.ndim == 3 else img
        size = gray.shape[::-1]
        ok, corners = cv2.findChessboardCorners(gray, (cols, rows))
        if ok:
            obj_pts.append(objp)
            img_pts.append(cv2.cornerSubPix(gray, corners, (11, 11), (-1, -1), crit))
    if not obj_pts:
        raise ValueError("no checkerboard detected")
    rms, K, dist, _, _ = cv2.calibrateCamera(obj_pts, img_pts, size, None, None)
    return rms, K, dist, len(obj_pts)


def calibrate_checkerboard(pattern: str, rows=6, cols=9, square=25.0):
    return calibrate_images([cv2.imread(f) for f in sorted(glob.glob(pattern))], rows, cols, square)


def render_checkerboard(K, R, t, rows=6, cols=9, square=25.0, size=(640, 480)) -> np.ndarray:
    """Synthetic image of a (rows+1) x (cols+1)-square board seen by camera (K, R, t). For sanity checks."""
    img = np.full((size[1], size[0]), 255, np.uint8)
    P = K @ np.hstack([R, t.reshape(3, 1)])
    for i in range(-1, rows):
        for j in range(-1, cols):
            if (i + j) % 2:
                continue
            sq = np.array([[j, i, 0], [j + 1, i, 0], [j + 1, i + 1, 0], [j, i + 1, 0]], float) * square
            cv2.fillConvexPoly(img, np.round(project(P, sq) * 16).astype(np.int32), 0, cv2.LINE_AA, 4)
    # white border so the outer corners are detectable
    return cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)
