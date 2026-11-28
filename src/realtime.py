"""Live FPV gesture recognition dashboard (webcam or video file).  Q = quit.

    python src/realtime.py --model results/models/svm.joblib                 # webcam 0
    python src/realtime.py --source clip.mp4 --save outputs/annotated.mp4 --headless

Temporal smoothing: the displayed label is the majority vote of the last `--smooth` frame predictions,
which suppresses single-frame flicker caused by head-motion blur.
"""
import argparse
import collections
import os
import sys
import time

import cv2

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from recognizer import GestureRecognizer, draw  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="results/models/svm.joblib")
    ap.add_argument("--source", default="0", help="camera index or video path")
    ap.add_argument("--calib", default=None, help="camera.npz from scripts/calibrate_camera.py")
    ap.add_argument("--min-conf", type=float, default=0.5)
    ap.add_argument("--smooth", type=int, default=5)
    ap.add_argument("--save", default=None)
    ap.add_argument("--headless", action="store_true")
    args = ap.parse_args()

    rec = GestureRecognizer(args.model, args.calib, args.min_conf)
    cap = cv2.VideoCapture(int(args.source) if args.source.isdigit() else args.source)
    writer, hist, prev = None, collections.deque(maxlen=args.smooth), time.time()
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        res = rec.predict(frame)
        hist.append(res["label"])
        res["label"] = collections.Counter(hist).most_common(1)[0][0]
        now = time.time()
        fps, prev = 1.0 / max(now - prev, 1e-6), now
        view = draw(frame, res, fps)
        if args.save:
            if writer is None:
                writer = cv2.VideoWriter(args.save, cv2.VideoWriter_fourcc(*"mp4v"), 25, view.shape[1::-1])
            writer.write(view)
        if not args.headless:
            cv2.imshow("FPV Gesture Recognition", view)
            if cv2.waitKey(1) & 0xFF == ord("q"):
                break
    cap.release()
    if writer:
        writer.release()
    if not args.headless:
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
