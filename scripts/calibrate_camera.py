"""Camera calibration: (a) real checkerboard photos -> camera.npz, or (b) a synthetic DLT/Zhang self-test.

    python scripts/calibrate_camera.py --images "calib/*.jpg" --out camera.npz     # your own camera
    python scripts/calibrate_camera.py --selftest --out results/calibration         # SYNTHETIC check

The self-test renders a 6x9 checkerboard seen from 8 known poses of a known camera, then
  1. recovers P with the Direct Linear Transformation (SVD null space) from noisy 3-D/2-D points and
     decomposes it into K, R, t (RQ decomposition);
  2. runs OpenCV's checkerboard (Zhang) calibration on the rendered images;
and reports the errors against the ground truth. It proves the maths/code, not a real lens.
"""
import argparse
import json
import os
import sys

import cv2
import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
from calibration import (calibrate_checkerboard, calibrate_images, decompose_projection,  # noqa: E402
                         dlt_projection_matrix, look_at, project, render_checkerboard, reprojection_rmse)

K_TRUE = np.array([[820.0, 0.0, 322.0], [0.0, 810.0, 236.0], [0.0, 0.0, 1.0]])
EYES = [[100, -350, 450], [350, -200, 500], [-100, -250, 400], [150, 0, 550], [300, 300, 500], [0, 250, 450],
        [-150, 50, 500], [250, -100, 380]]


def selftest(out):
    rng = np.random.default_rng(0)
    res = {"WARNING": "synthetic self-test of the calibration code"}
    # 1) DLT on a non-planar 3-D target (two orthogonal checkerboards = classic calibration rig)
    R, t = look_at([420, -380, 330], [120, 80, 60])
    P = K_TRUE @ np.hstack([R, t[:, None]])
    g = np.mgrid[0:7, 0:5].reshape(2, -1).T * 30.0
    X = np.vstack([np.c_[g[:, 0], g[:, 1], np.zeros(len(g))], np.c_[g[:, 0], np.zeros(len(g)), g[:, 1] + 30]])
    dlt = {}
    for sigma in (0.0, 0.5, 1.0, 2.0):
        x = project(P, X) + rng.normal(0, sigma, (len(X), 2))
        Pe = dlt_projection_matrix(X, x)
        Ke, Re, te = decompose_projection(Pe)
        dlt[f"noise_{sigma}px"] = {
            "fx": Ke[0, 0], "fy": Ke[1, 1], "cx": Ke[0, 2], "cy": Ke[1, 2], "skew": Ke[0, 1],
            "focal_rel_error_pct": float(100 * np.mean(np.abs(np.diag(Ke)[:2] - np.diag(K_TRUE)[:2]) /
                                                     np.diag(K_TRUE)[:2])),
            "rotation_error_deg": float(np.degrees(np.arccos(np.clip((np.trace(Re.T @ R) - 1) / 2, -1, 1)))),
            "translation_error_mm": float(np.linalg.norm(te - t)),
            "reprojection_rmse_px": reprojection_rmse(Pe, X, x)}
    res["dlt"] = {"n_points": len(X), "K_true": K_TRUE.tolist(), "results": dlt}
    # 2) OpenCV checkerboard calibration on rendered images
    imgs = []
    for e in EYES:
        Rb, tb = look_at(e, [100, 62, 0])
        imgs.append(render_checkerboard(K_TRUE, Rb, tb))
    rms, K, dist, n = calibrate_images(imgs)
    res["checkerboard"] = {"images": len(imgs), "detected": n, "rms_px": rms, "K_est": K.tolist(),
                           "dist": dist.ravel().tolist(),
                           "focal_rel_error_pct": float(100 * np.mean(np.abs(np.diag(K)[:2] - np.diag(K_TRUE)[:2]) /
                                                                      np.diag(K_TRUE)[:2]))}
    os.makedirs(out, exist_ok=True)
    with open(os.path.join(out, "selftest.json"), "w") as f:
        json.dump(res, f, indent=2, default=float)
    sheet = np.hstack([cv2.resize(im, (320, 240)) for im in imgs[:4]])
    cv2.imwrite(os.path.join(out, "synthetic_checkerboards.png"), sheet)
    print(json.dumps(res, indent=1, default=float)[:2500])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--images", default=None)
    ap.add_argument("--rows", type=int, default=6)
    ap.add_argument("--cols", type=int, default=9)
    ap.add_argument("--square", type=float, default=25.0, help="square size in mm")
    ap.add_argument("--out", default="camera.npz")
    ap.add_argument("--selftest", action="store_true")
    args = ap.parse_args()
    if args.selftest:
        selftest(args.out)
        return
    if not args.images:
        raise SystemExit("--images or --selftest required")
    rms, K, dist, n = calibrate_checkerboard(args.images, args.rows, args.cols, args.square)
    np.savez(args.out, K=K, dist=dist)
    print(f"Calibrated from {n} images | RMS reprojection error {rms:.3f}px\nK =\n{K}\nsaved to {args.out}")


if __name__ == "__main__":
    main()
