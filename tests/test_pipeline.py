"""pytest suite: geometry, segmentation, features, calibration, data utilities, downloader, classifiers."""
import io
import os
import sys
import zipfile

import cv2
import numpy as np
import pytest

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, os.path.join(ROOT, "src"))
sys.path.insert(0, os.path.join(ROOT, "scripts"))

from calibration import (calibrate_images, decompose_projection, dlt_projection_matrix, look_at,  # noqa: E402
                         project, render_checkerboard, reprojection_rmse)
from data import (CLASSES, PERTURBATIONS, augment, crop_roi, landmark_mask, motion_blur, roi_box,  # noqa: E402
                  synthetic_dataset, synthetic_hand)
from features import (HOG_PARAMS, N_GEOM, N_HU, extract, extract_from_mask, feature_groups,  # noqa: E402
                      finger_count, gray_hog_features, hu_features, shoelace_area, sobel_gradients)
from segmentation import SkinThresholds, dominant_contour, hand_roi, mask_iou, skin_mask  # noqa: E402

FEAT_DIM = N_GEOM + N_HU + 7 * 7 * 4 * HOG_PARAMS["orientations"]     # 128 px silhouette, 16 px cells, 2x2 blocks


# ----------------------------------------------------------------------------- geometry
def test_shoelace_matches_opencv():
    poly = np.array([[10, 10], [90, 15], [80, 70], [40, 95], [5, 60]], np.int32).reshape(-1, 1, 2)
    assert shoelace_area(poly) == pytest.approx(cv2.contourArea(poly))
    square = np.array([[0, 0], [10, 0], [10, 10], [0, 10]]).reshape(-1, 1, 2)
    assert shoelace_area(square) == pytest.approx(100.0)


def test_sobel_on_vertical_edge():
    img = np.zeros((20, 20), np.uint8)
    img[:, 10:] = 255
    mag, ang = sobel_gradients(img)
    assert mag[:, 9:11].mean() > 100 and mag[:, :5].max() == 0
    assert np.allclose(np.abs(ang[5, 9:11]), 0, atol=1e-3)            # gradient points along +x


def test_hu_moments_rotation_invariant():
    m = np.zeros((128, 128), np.uint8)
    cv2.ellipse(m, (64, 64), (40, 18), 0, 0, 360, 255, -1)
    r = cv2.warpAffine(m, cv2.getRotationMatrix2D((64, 64), 37, 1.0), (128, 128), flags=cv2.INTER_NEAREST)
    assert np.allclose(hu_features(m)[:2], hu_features(r)[:2], atol=0.01)


# ----------------------------------------------------------------------------- segmentation + features
def test_skin_mask_separates_skin_from_background():
    img = np.full((100, 100, 3), (200, 120, 40), np.uint8)              # blue-ish background (BGR)
    cv2.circle(img, (50, 50), 25, (120, 160, 220), -1)                 # skin tone
    m = skin_mask(img, SkinThresholds())
    assert m[50, 50] == 255 and m[5, 5] == 0


def test_dominant_contour_prefers_centre():
    m = np.zeros((100, 100), np.uint8)
    cv2.circle(m, (50, 50), 15, 255, -1)                               # central blob
    cv2.rectangle(m, (0, 0), (30, 30), 255, -1)                         # larger corner blob
    c = dominant_contour(m)
    x, y, w, h = cv2.boundingRect(c)
    assert abs(x + w / 2 - 50) < 3 and abs(y + h / 2 - 50) < 3


@pytest.mark.parametrize("n_fingers", [0, 2, 3])
def test_finger_count_on_synthetic_hands(n_fingers):
    rng = np.random.default_rng(1)
    counts = []
    for _ in range(10):
        roi = hand_roi(synthetic_hand(n_fingers, rng))
        assert roi is not None
        counts.append(finger_count(roi[1]))
    assert np.median(counts) == n_fingers


def test_feature_vector_shape_and_groups():
    f = extract(synthetic_hand(5, np.random.default_rng(0)))
    assert f.shape == (FEAT_DIM,) and np.isfinite(f).all()
    g = feature_groups(len(f))
    assert len(f[g["geometry"]]) == N_GEOM and len(f[g["hu"]]) == N_HU
    assert gray_hog_features(np.zeros((160, 160, 3), np.uint8)).shape == (FEAT_DIM - N_GEOM - N_HU,)


def test_no_hand_returns_none():
    assert extract(np.full((120, 120, 3), (255, 0, 0), np.uint8)) is None


def test_extract_from_mask_and_iou():
    m = np.zeros((160, 160), np.uint8)
    cv2.circle(m, (80, 80), 40, 255, -1)
    assert extract_from_mask(m).shape == (FEAT_DIM,)
    assert mask_iou(m, m) == 1.0 and mask_iou(m, np.zeros_like(m)) == 0.0


# ----------------------------------------------------------------------------- calibration
def test_dlt_recovers_camera_exactly_without_noise():
    K = np.array([[800, 0, 320], [0, 780, 240], [0, 0, 1.0]])
    R, t = look_at([150, -500, 400], [100, 60, 0])
    P = K @ np.hstack([R, t[:, None]])
    X = np.random.default_rng(0).uniform([0, 0, 0], [300, 200, 150], (30, 3))
    Pe = dlt_projection_matrix(X, project(P, X))
    Ke, Re, te = decompose_projection(Pe)
    assert np.allclose(Ke, K, atol=1e-6 * 800) and np.allclose(Re, R, atol=1e-8) and np.allclose(te, t, atol=1e-6)
    assert reprojection_rmse(Pe, X, project(P, X)) < 1e-8
    assert np.allclose(Re @ Re.T, np.eye(3), atol=1e-10) and np.linalg.det(Re) == pytest.approx(1.0)


def test_dlt_needs_six_points():
    with pytest.raises(ValueError):
        dlt_projection_matrix(np.zeros((5, 3)), np.zeros((5, 2)))


def test_checkerboard_calibration_on_rendered_board():
    K = np.array([[820.0, 0, 322], [0, 810, 236], [0, 0, 1]])
    imgs = [render_checkerboard(K, *look_at(e, [100, 62, 0]))
            for e in ([100, -350, 450], [350, -200, 500], [-100, -250, 400], [300, 300, 500], [0, 250, 450])]
    rms, Ke, _, n = calibrate_images(imgs)
    assert n == 5 and rms < 0.5
    assert abs(Ke[0, 0] - 820) / 820 < 0.03


# ----------------------------------------------------------------------------- data utilities
def test_crop_roi_square_and_padding():
    img = np.random.default_rng(0).integers(0, 255, (300, 400, 3)).astype(np.uint8)
    roi = crop_roi(img, [0.9, 0.9, 0.2, 0.2], out=96)                   # partly outside the frame
    assert roi.shape == (96, 96, 3)
    x0, y0, side = roi_box(img.shape, [0.25, 0.25, 0.5, 0.5], context=1.0)
    assert (x0, y0, side) == pytest.approx((100, 50, 200))         # centre (200, 150), side max(200, 150)


def test_landmark_mask_draws_hand():
    lms = [[0.5, 0.8]] + [[0.3 + 0.1 * (k // 4), 0.6 - 0.05 * (k % 4)] for k in range(20)]
    m = landmark_mask((400, 400, 3), [0.2, 0.3, 0.6, 0.6], lms)
    assert m.shape == (160, 160) and 0.05 < (m > 0).mean() < 0.9


def test_augment_and_perturbations_keep_shape():
    img = synthetic_hand(3, np.random.default_rng(0))
    rng = np.random.default_rng(0)
    assert augment(img, rng).shape == img.shape
    for name, fn in PERTURBATIONS.items():
        assert fn(img).shape == img.shape, name
    assert motion_blur(img, 1, 0) is img


def test_synthetic_dataset_balanced():
    X, y = synthetic_dataset(4)
    assert len(X) == 20 and set(np.unique(y)) <= set(CLASSES)


# ----------------------------------------------------------------------------- downloader (offline)
def test_fetch_member_reads_zip_entries_via_ranges(tmp_path, monkeypatch):
    import download_hagrid as dh
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w", zipfile.ZIP_DEFLATED) as z:
        z.writestr("a/x.txt", "hello " * 100)
        z.writestr("a/y.bin", os.urandom(300), compress_type=zipfile.ZIP_STORED)
    blob = buf.getvalue()
    monkeypatch.setattr(dh, "http_range", lambda url, s, e, **k: blob[s:e + 1])
    listing = {i.filename: (i.header_offset, i.compress_size, i.file_size, i.compress_type)
               for i in zipfile.ZipFile(io.BytesIO(blob)).infolist()}
    for name in listing:
        dest = tmp_path / name
        assert dh.fetch_member("u", listing[name], str(dest))[1] == "ok"
        assert dest.read_bytes() == zipfile.ZipFile(io.BytesIO(blob)).read(name)
        assert dh.fetch_member("u", listing[name], str(dest))[1] == "skip"      # resumable


# ----------------------------------------------------------------------------- classifiers end-to-end
def test_pipeline_learns_synthetic_gestures():
    from sklearn.model_selection import train_test_split
    from train import make_pipeline
    imgs, y = synthetic_dataset(60, seed=3)
    feats = [extract(im) for im in imgs]
    keep = [i for i, f in enumerate(feats) if f is not None]
    X, y = np.stack([feats[i] for i in keep]), y[keep]
    Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=0.3, stratify=y, random_state=0)
    acc = (make_pipeline("svm", {"C": 10}, X.shape[1]).fit(Xtr, ytr).predict(Xte) == yte).mean()
    assert acc > 0.8
