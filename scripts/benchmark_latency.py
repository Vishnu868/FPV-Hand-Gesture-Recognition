"""CPU latency / throughput of the end-to-end recogniser (single thread, one frame at a time).

Measures every stage (resize, HSV segmentation + morphology + contour, features, classifier) on
640x480 frames made by up-scaling real HaGRID test ROIs, i.e. the size of a typical wearable-camera stream.

    python scripts/benchmark_latency.py --out results/latency.json
"""
import argparse
import json
import os
import sys
import warnings

warnings.filterwarnings("ignore", category=FutureWarning)

import cv2  # noqa: E402
import numpy as np  # noqa: E402

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
from data import crop_roi, read_subset  # noqa: E402
from recognizer import GestureRecognizer  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--raw", default="data/raw/hagrid")
    ap.add_argument("--models", default="results/models")
    ap.add_argument("--n", type=int, default=300)
    ap.add_argument("--out", default="results/latency.json")
    args = ap.parse_args()
    cv2.setNumThreads(1)
    rows = [r for r in read_subset(args.raw) if r["split"] == "test"][: args.n]
    frames = [cv2.resize(crop_roi(cv2.imread(r["path"]), r["bbox"], out=480), (640, 480)) for r in rows]
    res = {"frames": len(frames), "frame_size": "640x480", "threads": 1, "cpu_count": os.cpu_count()}
    names = ["knn", "svm", "rf", "mlp", "baseline_grayhog_svm", "adaptive_svm", "fusion_svm"]
    for name in [n for n in names if os.path.exists(os.path.join(args.models, f"{n}.joblib"))]:
        rec = GestureRecognizer(os.path.join(args.models, f"{name}.joblib"))
        for f in frames[:10]:
            rec.predict(f)                                 # warm-up
        stages = {}
        for f in frames:
            for k, v in rec.predict(f)["timings_ms"].items():
                stages.setdefault(k, []).append(v)
        res[name] = {k: {"mean_ms": float(np.mean(v)), "p95_ms": float(np.percentile(v, 95))}
                     for k, v in stages.items()}
        res[name]["fps_mean"] = 1000.0 / res[name]["total"]["mean_ms"]
        res[name]["model_file_mb"] = os.path.getsize(os.path.join(args.models, f"{name}.joblib")) / 1e6
        print(f"{name:22s} total {res[name]['total']['mean_ms']:.2f} ms (p95 {res[name]['total']['p95_ms']:.2f}) "
              f"-> {res[name]['fps_mean']:.0f} FPS | " +
              ", ".join(f"{k} {v['mean_ms']:.2f}" for k, v in res[name].items() if isinstance(v, dict)
                        and k != "total"))
    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    with open(args.out, "w") as f:
        json.dump(res, f, indent=2)


if __name__ == "__main__":
    main()
