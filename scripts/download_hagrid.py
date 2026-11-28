"""Download a class-balanced, subject-disjoint subset of HaGRIDv2 (512 px) without fetching the 128 GB zip.

HaGRIDv2 is distributed as one huge zip (hagridv2_512.zip, ~128 GB) plus an annotation zip (~0.7 GB).
Both servers support HTTP range requests, so we read each zip's central directory remotely and then fetch
only the members we need (one range request per file). Everything is:

* resumable   - files already on disk are skipped, writes go to *.part and are renamed atomically;
* robust      - every request has a timeout and exponential-backoff retries;
* pool-safe   - a thread pool with per-task timeouts, a failed task never blocks the others.

Example
    python scripts/download_hagrid.py --out data/raw/hagrid --classes palm fist peace stop like ok one three \
        --train 450 --val 75 --test 150

Result
    data/raw/hagrid/annotations/{train,val,test}/<class>.json   (official HaGRID annotation files)
    data/raw/hagrid/images/<class>/<image_id>.jpg               (min side 512 px)
    data/raw/hagrid/subset.csv                                  (image_id, class, split, user_id, bbox, ...)
"""
import argparse
import concurrent.futures as cf
import csv
import io
import json
import os
import random
import struct
import sys
import time
import urllib.error
import urllib.request
import zipfile
import zlib

BASE = "https://rndml-team-cv.obs.ru-moscow-1.hc.sbercloud.ru/datasets/hagrid_v2/"
IMAGES_ZIP = BASE + "hagridv2_512.zip"
ANNOT_ZIP = BASE + "annotations_with_landmarks/annotations.zip"
DEFAULT_CLASSES = ["palm", "fist", "peace", "stop", "like", "ok", "one", "three"]


# ----------------------------------------------------------------------------- HTTP helpers
def http_range(url, start, end, retries=6, timeout=90):
    """Bytes [start, end] (inclusive) of url, retrying on network errors with exponential backoff."""
    last = None
    for attempt in range(retries):
        try:
            req = urllib.request.Request(url, headers={"Range": f"bytes={start}-{end}"})
            with urllib.request.urlopen(req, timeout=timeout) as r:
                data = r.read()
            if len(data) != end - start + 1:
                raise IOError(f"short read {len(data)} != {end - start + 1}")
            return data
        except (urllib.error.URLError, IOError, ConnectionError, TimeoutError) as e:  # noqa: PERF203
            last = e
            time.sleep(min(2 ** attempt, 30) + random.random())
    raise IOError(f"range {start}-{end} of {url} failed after {retries} tries: {last}")


def http_size(url, retries=6):
    for attempt in range(retries):
        try:
            with urllib.request.urlopen(urllib.request.Request(url, method="HEAD"), timeout=60) as r:
                return int(r.headers["Content-Length"])
        except (urllib.error.URLError, ConnectionError, TimeoutError):
            time.sleep(2 ** attempt)
    raise IOError(f"HEAD {url} failed")


class HTTPRangeFile(io.RawIOBase):
    """Minimal seekable read-only file over HTTP range requests (enough for zipfile to parse a directory)."""

    def __init__(self, url):
        super().__init__()
        self.url, self.pos, self.size = url, 0, http_size(url)

    def seekable(self):
        return True

    def readable(self):
        return True

    def tell(self):
        return self.pos

    def seek(self, off, whence=0):
        self.pos = off if whence == 0 else (self.pos + off if whence == 1 else self.size + off)
        return self.pos

    def readinto(self, b):
        if self.pos >= self.size or len(b) == 0:
            return 0
        end = min(self.pos + len(b), self.size) - 1
        data = http_range(self.url, self.pos, end)
        b[:len(data)] = data
        self.pos += len(data)
        return len(data)


def remote_listing(url, cache_path):
    """{name: (header_offset, compress_size, file_size, compress_type)} for a remote zip, cached as JSON."""
    if os.path.exists(cache_path):
        with open(cache_path) as f:
            return json.load(f)
    print(f"Reading central directory of {url} ...", flush=True)
    z = zipfile.ZipFile(io.BufferedReader(HTTPRangeFile(url), buffer_size=1 << 22))
    listing = {i.filename: (i.header_offset, i.compress_size, i.file_size, i.compress_type) for i in z.infolist()
               if not i.is_dir()}
    tmp = cache_path + ".part"
    with open(tmp, "w") as f:
        json.dump(listing, f)
    os.replace(tmp, cache_path)
    return listing


def fetch_member(url, entry, dest):
    """Download and decompress one zip member using a single range request. Skips existing files."""
    if os.path.exists(dest):
        return dest, "skip"
    offset, csize, fsize, ctype = entry
    head = http_range(url, offset, offset + 29)
    sig, *_ = struct.unpack("<I", head[:4])
    if sig != 0x04034B50:
        raise IOError("bad local header signature")
    n_name, n_extra = struct.unpack("<HH", head[26:30])
    start = offset + 30 + n_name + n_extra
    raw = http_range(url, start, start + csize - 1) if csize else b""
    if ctype == zipfile.ZIP_DEFLATED:
        data = zlib.decompressobj(-15).decompress(raw)
    elif ctype == zipfile.ZIP_STORED:
        data = raw
    else:
        raise IOError(f"unsupported compression {ctype}")
    if len(data) != fsize:
        raise IOError(f"size mismatch {len(data)} != {fsize}")
    os.makedirs(os.path.dirname(dest), exist_ok=True)
    tmp = dest + ".part"
    with open(tmp, "wb") as f:
        f.write(data)
    os.replace(tmp, dest)
    return dest, "ok"


def run_pool(jobs, workers, desc):
    """jobs: list of (url, entry, dest). Bounded thread pool; failures are reported, never hang the pool."""
    done = failed = 0
    t0 = time.time()
    with cf.ThreadPoolExecutor(max_workers=workers) as ex:
        futs = {ex.submit(fetch_member, *j): j for j in jobs}
        for fut in cf.as_completed(futs):
            try:
                fut.result(timeout=600)
                done += 1
            except Exception as e:  # noqa: BLE001 - keep going, report at the end
                failed += 1
                print(f"  ! {futs[fut][2]}: {e}", file=sys.stderr)
            if (done + failed) % 200 == 0 or done + failed == len(jobs):
                rate = (done + failed) / max(time.time() - t0, 1e-6)
                print(f"  {desc}: {done + failed}/{len(jobs)} ({failed} failed, {rate:.1f} files/s)", flush=True)
    return failed


# ----------------------------------------------------------------------------- selection
def select_subset(ann_dir, classes, n_per_split, image_names, seed):
    """Pick images whose *only* labelled gesture is the target class (one clear hand), stratified per split.

    HaGRID's official split is by user_id, so train / val / test never share a person (subject-independent).
    """
    rng = random.Random(seed)
    rows = []
    for split, n in n_per_split.items():
        for cls in classes:
            with open(os.path.join(ann_dir, split, f"{cls}.json")) as f:
                ann = json.load(f)
            cands = []
            for img_id, a in ann.items():
                labels = a["labels"]
                if labels.count(cls) != 1:
                    continue
                if f"HaGRIDv2_dataset_512/{cls}/{img_id}.jpg" not in image_names:
                    continue
                i = labels.index(cls)
                x, y, w, h = a["bboxes"][i]                       # normalised [x, y, w, h]
                if w * h < 0.003:                                 # drop extremely tiny / far-away hands
                    continue
                cands.append((img_id, a, i))
            cands.sort()
            rng.shuffle(cands)
            # at most 2 images per user inside a split -> more subject diversity
            per_user, chosen = {}, []
            for img_id, a, i in cands:
                u = a.get("user_id", img_id)
                if per_user.get(u, 0) >= 2:
                    continue
                per_user[u] = per_user.get(u, 0) + 1
                chosen.append((img_id, a, i))
                if len(chosen) == n:
                    break
            for img_id, a, i in chosen:
                lm = a.get("hand_landmarks", [[]] * len(a["labels"]))
                rows.append({
                    "image_id": img_id, "label": cls, "split": split, "user_id": a.get("user_id", ""),
                    "bbox": json.dumps([round(v, 5) for v in a["bboxes"][i]]),
                    "leading_hand": a.get("leading_hand", ""),
                    "n_landmarks": len(lm[i]) if i < len(lm) and lm[i] else 0,
                })
            print(f"  {split:5s} {cls:8s}: {len(chosen)} images (from {len(cands)} single-gesture candidates)")
    return rows


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", default="data/raw/hagrid")
    ap.add_argument("--classes", nargs="+", default=DEFAULT_CLASSES)
    ap.add_argument("--train", type=int, default=450, help="images per class from the official train split")
    ap.add_argument("--val", type=int, default=75)
    ap.add_argument("--test", type=int, default=150)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)

    # 1) annotations for the chosen classes (range-read from the 0.7 GB annotation zip)
    ann_list = remote_listing(ANNOT_ZIP, os.path.join(args.out, "annotations_listing.json"))
    jobs = []
    for split in ("train", "val", "test"):
        for cls in args.classes:
            name = f"annotations/{split}/{cls}.json"
            jobs.append((ANNOT_ZIP, ann_list[name], os.path.join(args.out, name)))
    if run_pool(jobs, min(args.workers, 6), "annotations"):
        raise SystemExit("annotation download incomplete - re-run to resume")

    # 2) choose the subset
    img_list = remote_listing(IMAGES_ZIP, os.path.join(args.out, "images_listing.json"))
    rows = select_subset(os.path.join(args.out, "annotations"), args.classes,
                         {"train": args.train, "val": args.val, "test": args.test}, set(img_list), args.seed)
    with open(os.path.join(args.out, "subset.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)

    # 3) images
    jobs = [(IMAGES_ZIP, img_list[f"HaGRIDv2_dataset_512/{r['label']}/{r['image_id']}.jpg"],
             os.path.join(args.out, "images", r["label"], f"{r['image_id']}.jpg")) for r in rows]
    failed = run_pool(jobs, args.workers, "images")
    print(f"Done: {len(rows) - failed}/{len(rows)} images in {args.out}/images" +
          (" - re-run to resume the failed ones" if failed else ""))


if __name__ == "__main__":
    main()
