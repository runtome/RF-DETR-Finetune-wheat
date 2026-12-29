"""
Wheat-head counting + Kaggle submission.

1. Runs the trained RF-DETR model on the held-out valid split once (low threshold),
   then picks the confidence threshold that minimises count MAE vs. ground truth.
2. Predicts on the competition test images and writes submission.csv (ID,number).

Usage:
    python count_submission.py                                   # latest checkpoint, auto threshold
    python count_submission.py --model outputs/trial_01/save_model/checkpoint_best_total.pth
    python count_submission.py --threshold 0.4                   # skip tuning
"""

import argparse
import csv
import json
import os
from pathlib import Path

import numpy as np
from PIL import Image
from tqdm import tqdm

from utils.config import (
    DEFAULT_MODEL, SOURCE_DATASET, KAGGLE_TEST_DIR, OUTPUTS_DIR, ON_KAGGLE,
)
from utils.trial_utils import find_latest_checkpoint

MIN_THR = 0.05


def load_model(ckpt: str, model_name: str):
    from utils.model_config import get_model_class
    return get_model_class(model_name)(pretrain_weights=ckpt)


def predict_scores(model, paths):
    """Return {image_name: np.array(confidences)} using a low threshold."""
    out = {}
    for p in tqdm(paths, desc="  predict", unit="img"):
        img = np.array(Image.open(p).convert("RGB"))
        det = model.predict(img, threshold=MIN_THR)
        conf = det.confidence if det.confidence is not None else np.zeros(len(det))
        out[p.name] = np.asarray(conf, dtype=np.float32)
    return out


def gt_count(label_path: Path) -> int:
    if not label_path.exists():
        return 0
    return sum(1 for l in label_path.read_text().splitlines() if l.strip())


def tune_threshold(scores, gts):
    names = sorted(scores)
    gt = np.array([gts[n] for n in names])
    best = None
    rows = []
    for thr in np.round(np.arange(MIN_THR, 0.951, 0.01), 2):
        pred = np.array([(scores[n] > thr).sum() for n in names])
        err = pred - gt
        mae, rmse = np.abs(err).mean(), np.sqrt((err ** 2).mean())
        rows.append((float(thr), float(mae), float(rmse), float(err.mean())))
        if best is None or mae < best[1]:
            best = rows[-1]
    return best, rows


def main(argv=None):
    ap = argparse.ArgumentParser(description="Wheat-head count submission")
    ap.add_argument("--model", default=None, help="Checkpoint .pth (default: latest in outputs/)")
    ap.add_argument("--model-name", default=DEFAULT_MODEL)
    ap.add_argument("--source", default=SOURCE_DATASET)
    ap.add_argument("--test-dir", default=KAGGLE_TEST_DIR)
    ap.add_argument("--threshold", type=float, default=None, help="Fixed threshold (skip tuning)")
    ap.add_argument("--out", default=None, help="Output CSV (default: outputs/<trial>/submission.csv)")
    a = ap.parse_args(argv)

    ckpt = a.model or find_latest_checkpoint(OUTPUTS_DIR)
    if not ckpt:
        raise SystemExit("No checkpoint found; train first or pass --model")
    best_total = Path(ckpt).parent / "checkpoint_best_total.pth"
    if not a.model and best_total.exists():
        ckpt = str(best_total)
    out_dir = Path(ckpt).parent.parent if "save_model" in ckpt else Path(OUTPUTS_DIR)
    out_csv = Path(a.out) if a.out else out_dir / "submission.csv"
    print(f"Checkpoint: {ckpt}\nOutput    : {out_csv}")
    model = load_model(ckpt, a.model_name)

    thr = a.threshold
    if thr is None:
        val_img = Path(a.source) / "valid" / "images"
        val_lbl = Path(a.source) / "valid" / "labels"
        paths = sorted(val_img.glob("*.png"))
        print(f"\nTuning threshold on {len(paths)} valid images ...")
        scores = predict_scores(model, paths)
        gts = {p.name: gt_count(val_lbl / f"{p.stem}.txt") for p in paths}
        best, rows = tune_threshold(scores, gts)
        thr = best[0]
        print(f"  best threshold={thr:.2f}  MAE={best[1]:.3f}  RMSE={best[2]:.3f}  bias={best[3]:+.3f}")
        for r in rows[::5]:
            print(f"    thr={r[0]:.2f}  MAE={r[1]:.3f}  RMSE={r[2]:.3f}  bias={r[3]:+.3f}")
        with open(out_dir / "threshold_tuning.json", "w") as f:
            json.dump({"best": dict(zip(["threshold", "mae", "rmse", "bias"], best)),
                       "grid": rows}, f, indent=1)

    test_paths = sorted(Path(a.test_dir).glob("*.png"))
    print(f"\nPredicting {len(test_paths)} test images at threshold {thr:.2f} ...")
    scores = predict_scores(model, test_paths)
    counts = {n: int((s > thr).sum()) for n, s in scores.items()}

    # Keep the sample_submission row order when available
    sample = Path(a.source) / "sample_submission.csv"
    ids = [r["ID"] for r in csv.DictReader(open(sample))] if sample.exists() else sorted(counts)
    missing = [i for i in ids if i not in counts]
    if missing:
        print(f"[WARN] {len(missing)} IDs in sample_submission not found in test dir; writing 0")
    with open(out_csv, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["ID", "number"])
        for i in ids:
            w.writerow([i, counts.get(i, 0)])
    vals = np.array([counts.get(i, 0) for i in ids])
    print(f"Wrote {out_csv}  ({len(ids)} rows, mean count {vals.mean():.1f}, max {vals.max()})")
    if ON_KAGGLE:   # Kaggle "Submit" picks up /kaggle/working/submission.csv
        import shutil
        shutil.copy2(out_csv, "/kaggle/working/submission.csv")
        print("Copied to /kaggle/working/submission.csv")
    return str(out_csv)


if __name__ == "__main__":
    main()
