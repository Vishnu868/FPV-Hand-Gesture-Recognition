"""Turn the HaGRID subset into cached feature matrices (one .npz per skin-threshold setting).

For every image: hand ROI crop -> (training only) FPV augmentation -> feature vectors for
    main   : README pipeline  F = [geometry, Hu, HOG(silhouette)] from the HSV skin mask
    gray   : baseline, HOG of the grey ROI without any segmentation
    pix    : baseline, 24x24 grey pixels
    oracle : F computed from the landmark-drawn hand mask (upper bound: "perfect segmentation"), clean only

Training images get `n_aug` augmented copies besides the clean one. Feature extraction runs in a process
pool with per-chunk timeouts; if a worker dies the pool is abandoned and the remaining chunks run serially,
so a crash can never hang the job.
"""
import concurrent.futures as cf
import hashlib
import json
import os

import cv2
import numpy as np

from data import augment, crop_roi, landmark_mask, load_landmarks, read_subset
from features import extract, extract_from_mask, gray_hog_features, raw_pixel_features
from segmentation import SkinThresholds


def _process(task):
    cv2.setNumThreads(1)
    path, bbox, lms, th_dict, copy_idx, seed, method = task
    th = SkinThresholds(**th_dict)
    img = cv2.imread(path)
    if img is None:
        return None
    if copy_idx == 0:
        roi = crop_roi(img, bbox)
    else:
        rng = np.random.default_rng(seed)
        jitter = (rng.normal(0, 0.06), rng.normal(0, 0.06), rng.uniform(-0.2, 0.2))
        roi = augment(crop_roi(img, bbox, jitter=jitter), rng)
    f = extract(roi, th, method=method)
    oracle = None
    if copy_idx == 0 and len(lms) == 21:
        oracle = extract_from_mask(landmark_mask(img.shape, bbox, lms))
    return f, gray_hog_features(roi), raw_pixel_features(roi), oracle


def _chunks(seq, n):
    return [seq[i:i + n] for i in range(0, len(seq), n)]


def _run_chunk(tasks):
    return [_process(t) for t in tasks]


def build_features(raw_dir, th: SkinThresholds, n_aug=2, seed=0, workers=4, cache_dir="data/processed",
                   method="fixed"):
    th_dict = {k: int(getattr(th, k)) for k in SkinThresholds.__dataclass_fields__}
    key_obj = [th_dict, n_aug, seed] + ([method] if method != "fixed" else [])
    key = hashlib.md5(json.dumps(key_obj, sort_keys=True).encode()).hexdigest()[:10]
    cache = os.path.join(cache_dir, f"features_{key}.npz")
    if os.path.exists(cache):
        return dict(np.load(cache, allow_pickle=False)), cache

    rows = read_subset(raw_dir)
    lms = load_landmarks(raw_dir, rows)
    tasks, meta = [], []
    for i, r in enumerate(rows):
        copies = 1 + (n_aug if r["split"] == "train" else 0)
        for k in range(copies):
            tasks.append((r["path"], r["bbox"], lms[r["image_id"]], th_dict, k, seed * 1_000_003 + i * 97 + k,
                          method))
            meta.append((r["image_id"], r["label"], r["split"], r["user_id"], k))

    chunks = _chunks(tasks, 64)
    results = [None] * len(chunks)
    print(f"Extracting features for {len(tasks)} ROIs ({len(rows)} images, {n_aug} aug copies/train image) ...",
          flush=True)
    try:
        with cf.ProcessPoolExecutor(max_workers=workers) as ex:
            futs = {ex.submit(_run_chunk, c): j for j, c in enumerate(chunks)}
            for n, fut in enumerate(cf.as_completed(futs, timeout=3600)):
                results[futs[fut]] = fut.result(timeout=600)
                if n % 20 == 0:
                    print(f"  chunk {n + 1}/{len(chunks)}", flush=True)
    except (cf.process.BrokenProcessPool, cf.TimeoutError) as e:
        print(f"  pool failed ({e!r}); finishing the remaining chunks serially", flush=True)
    for j, c in enumerate(chunks):
        if results[j] is None:
            results[j] = _run_chunk(c)
    out = [r for chunk in results for r in chunk]

    dim_main = next(len(o[0]) for o in out if o and o[0] is not None)
    n = len(out)
    main = np.full((n, dim_main), np.nan, np.float32)
    oracle = np.full((n, dim_main), np.nan, np.float32)
    gray = np.stack([o[1] for o in out]).astype(np.float32)
    pix = np.stack([o[2] for o in out]).astype(np.float32)
    for i, o in enumerate(out):
        if o[0] is not None:
            main[i] = o[0]
        if o[3] is not None:
            oracle[i] = o[3]
    arrays = dict(
        main=main, oracle=oracle, gray=gray, pix=pix,
        image_id=np.array([m[0] for m in meta]), label=np.array([m[1] for m in meta]),
        split=np.array([m[2] for m in meta]), user_id=np.array([m[3] for m in meta]),
        aug=np.array([m[4] for m in meta]), thresholds=np.array(json.dumps(th_dict)), method=np.array(method),
    )
    os.makedirs(cache_dir, exist_ok=True)
    tmp = cache + ".part.npz"
    np.savez_compressed(tmp, **arrays)
    os.replace(tmp, cache)
    return arrays, cache
