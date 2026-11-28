"""Train and evaluate every model of the project on the real HaGRIDv2 subset.

    python src/train.py --raw data/raw/hagrid --out results

Experiments (all on the same official, subject-disjoint train / val / test split):
  main            KNN, SVM (RBF), Random Forest, MLP on the README feature vector, tuned HSV thresholds
  readme_default  the same four classifiers with the README's default HSV thresholds
  baselines       majority class, stratified random, raw-pixel KNN, grey-HOG SVM (no segmentation)
  oracle          SVM on features from the landmark-drawn hand mask (perfect-segmentation upper bound)
  ablation        SVM on feature subsets (geometry / Hu / HOG / combinations) and without augmentation

Hyper-parameters are chosen on the validation split (macro-F1); the test split is used once per model.
Segmentation failures (no skin blob found) are *errors* in the headline "end-to-end" numbers.
"""
import argparse
import warnings
import json
import os
import sys
import time

warnings.filterwarnings("ignore", category=FutureWarning)

import joblib
import numpy as np
from sklearn.decomposition import PCA
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (accuracy_score, classification_report, confusion_matrix,
                             f1_score, precision_recall_fscore_support)
from sklearn.neighbors import KNeighborsClassifier
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from data import CLASSES  # noqa: E402
from features import N_GEOM, N_HU  # noqa: E402
from featurize import build_features  # noqa: E402
from segmentation import DEFAULT, load_thresholds  # noqa: E402

NO_HAND = "no_hand"
SEED = 42
PCA_DIM = 160


# ----------------------------------------------------------------------------- model zoo
def make_pipeline(name, params, n_features):
    scaler = ("scale", StandardScaler())
    pca = [("pca", PCA(n_components=min(PCA_DIM, n_features), random_state=SEED))] if n_features > PCA_DIM else []
    if name == "knn":
        clf = KNeighborsClassifier(**params)
    elif name == "svm":
        clf = SVC(kernel="rbf", gamma="scale", probability=True, random_state=SEED, **params)
    elif name == "rf":
        return Pipeline([("rf", RandomForestClassifier(n_estimators=300, min_samples_leaf=2, n_jobs=-1,
                                                       random_state=SEED, **params))])
    elif name == "mlp":
        clf = MLPClassifier(hidden_layer_sizes=(256, 128), max_iter=400, early_stopping=True, random_state=SEED,
                            **params)
    elif name == "majority":
        return Pipeline([("clf", DummyClassifier(strategy="most_frequent"))])
    elif name == "stratified":
        return Pipeline([("clf", DummyClassifier(strategy="stratified", random_state=SEED))])
    else:
        raise ValueError(name)
    return Pipeline([scaler, *pca, ("clf", clf)])


GRIDS = {
    "knn": [{"n_neighbors": k, "weights": w} for k in (3, 5, 9, 15) for w in ("uniform", "distance")],
    "svm": [{"C": c} for c in (1, 3, 10, 30)],
    "rf": [{"max_features": m} for m in ("sqrt", 0.05)],
    "mlp": [{"alpha": a} for a in (1e-4, 1e-3, 1e-2)],
    "majority": [{}], "stratified": [{}],
}
PRETTY = {"knn": "K-Nearest Neighbours", "svm": "SVM (RBF)", "rf": "Random Forest", "mlp": "MLP",
          "majority": "Majority class", "stratified": "Stratified random"}


# ----------------------------------------------------------------------------- metrics
def bootstrap_ci(y_true, y_pred, n=1000, seed=0):
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(y_true), (n, len(y_true)))
    accs = (y_true[idx] == y_pred[idx]).mean(1)
    return float(np.percentile(accs, 2.5)), float(np.percentile(accs, 97.5))


def evaluate(y_true, y_pred, valid_mask=None):
    labels = CLASSES
    p, r, f, s = precision_recall_fscore_support(y_true, y_pred, labels=labels, zero_division=0)
    out = {
        "n": int(len(y_true)),
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "accuracy_95ci": bootstrap_ci(y_true, y_pred),
        # mean per-class recall over the classes present; NO_HAND predictions count as misses
        "balanced_accuracy": float(np.mean([np.mean(y_pred[y_true == c] == c) for c in labels if (y_true == c).any()])),
        "macro_precision": float(np.mean(p)), "macro_recall": float(np.mean(r)), "macro_f1": float(np.mean(f)),
        "per_class": {c: {"precision": float(p[i]), "recall": float(r[i]), "f1": float(f[i]), "support": int(s[i])}
                      for i, c in enumerate(labels)},
        "confusion_matrix": confusion_matrix(y_true, y_pred, labels=labels + [NO_HAND]).tolist(),
        "cm_labels": labels + [NO_HAND],
    }
    if valid_mask is not None:
        out["segmentation_success_rate"] = float(valid_mask.mean())
        if valid_mask.any():
            out["accuracy_on_segmented"] = float(accuracy_score(y_true[valid_mask], y_pred[valid_mask]))
            out["macro_f1_on_segmented"] = float(f1_score(y_true[valid_mask], y_pred[valid_mask], labels=labels,
                                                          average="macro", zero_division=0))
    return out


def predict_all(pipe, X):
    """Predict every row; rows whose features are NaN (no hand segmented) get NO_HAND."""
    valid = ~np.isnan(X).any(1)
    pred = np.full(len(X), NO_HAND, dtype=object)
    if valid.any():
        pred[valid] = pipe.predict(X[valid])
    return pred.astype(str), valid


def fit_select(name, Xtr, ytr, Xva, yva, log):
    """Grid-search on the validation split, return (best pipeline fitted on train, best params, val table)."""
    best, best_f1, table = None, -1, []
    for params in GRIDS[name]:
        t0 = time.time()
        pipe = make_pipeline(name, params, Xtr.shape[1]).fit(Xtr, ytr)
        pv, _ = predict_all(pipe, Xva)
        f1 = f1_score(yva, pv, labels=CLASSES, average="macro", zero_division=0)
        table.append({"params": params, "val_macro_f1": float(f1), "val_accuracy": float(np.mean(pv == yva)),
                      "fit_seconds": round(time.time() - t0, 2)})
        log(f"    {name:10s} {json.dumps(params):40s} val macro-F1 {f1:.4f} ({time.time() - t0:.1f}s)")
        if f1 > best_f1:
            best, best_f1, best_params = pipe, f1, params
    return best, best_params, table


def latency_ms(pipe, X, n=200):
    X = X[~np.isnan(X).any(1)][:n]
    t0 = time.perf_counter()
    for x in X:
        pipe.predict(x[None])
    return 1000 * (time.perf_counter() - t0) / max(len(X), 1)


# ----------------------------------------------------------------------------- experiment runner
def run_experiment(tag, arr, feat, models, out_dir, log, cols=None, train_aug=True, save_prefix=None,
                   thresholds=None, method="fixed"):
    split, y = arr["split"], arr["label"]
    X = arr[feat] if cols is None else arr[feat][:, cols]
    tr = (split == "train") & (True if train_aug else arr["aug"] == 0)
    va, te = split == "val", split == "test"
    Xtr, ytr = X[tr], y[tr]
    ok = ~np.isnan(Xtr).any(1)
    Xtr, ytr = Xtr[ok], ytr[ok]
    log(f"[{tag}] features={feat}{'' if cols is None else '[subset]'} dim={X.shape[1]} train={len(Xtr)} "
        f"(dropped {int((~ok).sum())} unsegmented) val={int(va.sum())} test={int(te.sum())}")
    res = {}
    for name in models:
        pipe, params, table = fit_select(name, Xtr, ytr, X[va], y[va], log)
        pred, valid = predict_all(pipe, X[te])
        m = evaluate(y[te], pred, valid)
        m.update({"model": PRETTY[name], "best_params": params, "validation_search": table,
                  "train_samples": int(len(Xtr)), "feature_dim": int(X.shape[1]),
                  "latency_ms_per_sample": latency_ms(pipe, X[te]) if name not in ("majority", "stratified") else 0})
        res[name] = m
        log(f"  -> {name:10s} TEST acc {m['accuracy']:.4f} macro-F1 {m['macro_f1']:.4f} "
            f"(segmented {m.get('segmentation_success_rate', 1):.3f})")
        d = os.path.join(out_dir, tag)
        os.makedirs(d, exist_ok=True)
        with open(os.path.join(d, f"classification_report_{name}.txt"), "w") as f:
            f.write(f"{PRETTY[name]} - {tag} - test split (n={len(pred)}; '{NO_HAND}' = segmentation failure)\n\n")
            f.write(classification_report(y[te], pred, labels=CLASSES, zero_division=0, digits=4))
        np.save(os.path.join(d, f"test_pred_{name}.npy"), pred)
        if save_prefix is not None:
            md = os.path.join(out_dir, "models")
            os.makedirs(md, exist_ok=True)
            joblib.dump({"pipeline": pipe, "classes": CLASSES, "thresholds": thresholds, "feature": feat,
                         "params": params, "method": method}, os.path.join(md, f"{save_prefix}{name}.joblib"), compress=3)
    with open(os.path.join(out_dir, tag, "metrics.json"), "w") as f:
        json.dump(res, f, indent=2)
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--raw", default="data/raw/hagrid")
    ap.add_argument("--out", default="results")
    ap.add_argument("--thresholds", default="results/skin_thresholds.json")
    ap.add_argument("--n-aug", type=int, default=2)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--only", nargs="*", default=None, help="subset of experiments to run")
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)
    logf = open(os.path.join(args.out, "train_log.txt"), "a")

    def log(msg):
        print(msg, flush=True)
        logf.write(msg + "\n")
        logf.flush()

    want = lambda e: args.only is None or e in args.only  # noqa: E731
    th = load_thresholds(args.thresholds)
    log(f"=== run {time.strftime('%Y-%m-%d %H:%M:%S')} | tuned thresholds {th}")
    arr, cache = build_features(args.raw, th, n_aug=args.n_aug, workers=args.workers)
    log(f"features cached in {cache}")
    th_d = th.__dict__
    summary = {}

    if want("main"):
        summary["main"] = run_experiment("main", arr, "main", ["knn", "svm", "rf", "mlp"], args.out, log,
                                         save_prefix="", thresholds=th_d)
    if want("baselines"):
        b = run_experiment("baselines", arr, "main", ["majority", "stratified"], args.out, log)
        b.update({f"pix_{k}": v for k, v in
                  run_experiment("baseline_rawpix", arr, "pix", ["knn"], args.out, log).items()})
        b.update({f"grayhog_{k}": v for k, v in
                  run_experiment("baseline_grayhog", arr, "gray", ["svm"], args.out, log,
                                 save_prefix="baseline_grayhog_", thresholds=th_d).items()})
        summary["baselines"] = b
    if want("oracle"):
        summary["oracle"] = run_experiment("oracle_landmark_mask", arr, "oracle", ["svm"], args.out, log,
                                           train_aug=False)
        summary["oracle_ref"] = run_experiment("main_noaug_clean", arr, "main", ["svm"], args.out, log,
                                               train_aug=False)
    if want("ablation"):
        n = arr["main"].shape[1]
        groups = {"geometry": list(range(N_GEOM)), "hu": list(range(N_GEOM, N_GEOM + N_HU)),
                  "hog": list(range(N_GEOM + N_HU, n))}
        abl = {}
        for gname, cols in [("geometry", groups["geometry"]), ("hu", groups["hu"]),
                            ("geometry+hu", groups["geometry"] + groups["hu"]), ("hog", groups["hog"]),
                            ("all", None)]:
            abl[gname] = run_experiment(f"ablation/{gname}", arr, "main", ["svm"], args.out, log, cols=cols)["svm"]
        summary["ablation"] = abl
    if want("readme_default"):
        arr_d, _ = build_features(args.raw, DEFAULT, n_aug=args.n_aug, workers=args.workers)
        summary["readme_default"] = run_experiment("readme_default_thresholds", arr_d, "main",
                                                   ["knn", "svm", "rf", "mlp"], args.out, log)

    if want("adaptive"):
        arr_a, _ = build_features(args.raw, th, n_aug=args.n_aug, workers=args.workers, method="adaptive")
        summary["adaptive"] = run_experiment("extension_adaptive_skin", arr_a, "main", ["knn", "svm", "rf", "mlp"],
                                             args.out, log, save_prefix="adaptive_", thresholds=th_d,
                                             method="adaptive")

    if want("fusion"):
        # EXTENSION: grey-level HOG of the ROI + README silhouette features (zeros + flag when no hand blob)
        arr_f = dict(arr)
        main = np.nan_to_num(arr["main"], nan=0.0)
        flag = np.isnan(arr["main"]).any(1, keepdims=True).astype(np.float32)
        arr_f["fusion"] = np.hstack([arr["gray"], main, flag]).astype(np.float32)
        summary["fusion"] = run_experiment("extension_fusion_grayhog_silhouette", arr_f, "fusion", ["svm", "mlp"],
                                           args.out, log, save_prefix="fusion_", thresholds=th_d)

    old = {}
    sp = os.path.join(args.out, "summary.json")
    if os.path.exists(sp):
        with open(sp) as f:
            old = json.load(f)
    old.update(summary)
    with open(sp, "w") as f:
        json.dump(old, f, indent=2)
    log("done")


if __name__ == "__main__":
    main()
