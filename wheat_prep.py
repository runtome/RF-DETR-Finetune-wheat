"""
Download the Kaggle "wheat-head-for-superai-3" competition data and convert it
to the YOLO layout this repo (and rfdetr) expects.

Source layout (Kaggle):
    Wheat-Head/train/<id>.png + <id>.xml   (Pascal VOC boxes, class "wheat")
    Wheat-Head/test/<id>.png               (unlabelled, for submission)
    Wheat-Head/sample_submission.csv       (ID,number)

Output layout (SOURCE_DATASET, default /content/wheat_yolo):
    data.yaml                    names: [wheat]
    train/images, train/labels   YOLO .txt (class cx cy w h, normalised)
    valid/images, valid/labels   held-out split for validation / threshold tuning
    kaggle_test/images           competition test images (no labels)
    sample_submission.csv

No "test" split is written on purpose: rfdetr falls back to "valid" when
test/images is absent, but errors if test/images exists without labels.

Usage:
    python wheat_prep.py                       # download with kagglehub, convert
    python wheat_prep.py --raw /path/Wheat-Head --val-frac 0.1
"""

import argparse
import os
import random
import shutil
import xml.etree.ElementTree as ET
from pathlib import Path

import yaml
from tqdm import tqdm

from utils.config import SOURCE_DATASET, KAGGLE_COMPETITION

CLASS_NAMES = ["wheat"]


def find_attached_input() -> Path | None:
    """On Kaggle, find the competition data attached via 'Add Input' under /kaggle/input."""
    base = Path("/kaggle/input")
    if not base.is_dir():
        return None
    for xml in base.rglob("train/*.xml"):
        return xml.parent.parent
    return None


def download_raw() -> Path:
    attached = find_attached_input()
    if attached:
        return attached
    import kagglehub
    root = Path(kagglehub.competition_download(KAGGLE_COMPETITION))
    # kagglehub returns the extracted root; the data lives under Wheat-Head/
    for cand in (root / "Wheat-Head", root):
        if (cand / "train").is_dir():
            return cand
    raise FileNotFoundError(f"Could not find train/ under {root}")


def voc_to_yolo(xml_path: Path):
    """Return (lines, width, height) for one VOC annotation file."""
    tree = ET.parse(xml_path).getroot()
    w = float(tree.findtext("size/width"))
    h = float(tree.findtext("size/height"))
    lines = []
    for obj in tree.iter("object"):
        bb = obj.find("bndbox")
        x1, y1 = float(bb.findtext("xmin")), float(bb.findtext("ymin"))
        x2, y2 = float(bb.findtext("xmax")), float(bb.findtext("ymax"))
        x1, x2 = max(0.0, min(x1, x2)), min(w, max(x1, x2))
        y1, y2 = max(0.0, min(y1, y2)), min(h, max(y1, y2))
        if x2 - x1 < 1 or y2 - y1 < 1:
            continue
        cx, cy = (x1 + x2) / 2 / w, (y1 + y2) / 2 / h
        bw, bh = (x2 - x1) / w, (y2 - y1) / h
        lines.append(f"0 {cx:.6f} {cy:.6f} {bw:.6f} {bh:.6f}")
    return lines, w, h


def _link_or_copy(src: Path, dst: Path):
    try:
        os.symlink(src, dst)
    except OSError:
        shutil.copy2(src, dst)


def prepare_wheat(raw: Path | None = None, out: str = SOURCE_DATASET,
                  val_frac: float = 0.1, seed: int = 42) -> str:
    out = Path(out)
    if (out / "data.yaml").exists():
        print(f"[wheat_prep] Already prepared at {out}, skipping.")
        return str(out)

    raw = Path(raw) if raw else download_raw()
    print(f"[wheat_prep] Raw data: {raw}")

    xmls = sorted((raw / "train").glob("*.xml"))
    random.Random(seed).shuffle(xmls)
    n_val = int(len(xmls) * val_frac)
    splits = {"valid": xmls[:n_val], "train": xmls[n_val:]}

    total_boxes, empty = 0, 0
    for split, files in splits.items():
        img_dir, lbl_dir = out / split / "images", out / split / "labels"
        img_dir.mkdir(parents=True, exist_ok=True)
        lbl_dir.mkdir(parents=True, exist_ok=True)
        for xml_path in tqdm(files, desc=f"  {split}", unit="img"):
            img = xml_path.with_suffix(".png")
            if not img.exists():
                print(f"[WARN] missing image for {xml_path.name}")
                continue
            lines, _, _ = voc_to_yolo(xml_path)
            total_boxes += len(lines)
            empty += not lines
            # Copy (not symlink) so dataset_prep / rfdetr root checks stay inside the dataset dir
            shutil.copy2(img, img_dir / img.name)
            (lbl_dir / f"{img.stem}.txt").write_text("\n".join(lines) + ("\n" if lines else ""))
        print(f"  {split}: {len(files)} images")

    test_dir = out / "kaggle_test" / "images"
    test_dir.mkdir(parents=True, exist_ok=True)
    test_imgs = sorted((raw / "test").glob("*.png"))
    for img in tqdm(test_imgs, desc="  kaggle_test", unit="img"):
        _link_or_copy(img, test_dir / img.name)

    sub = raw / "sample_submission.csv"
    if sub.exists():
        shutil.copy2(sub, out / "sample_submission.csv")

    with open(out / "data.yaml", "w") as f:
        yaml.safe_dump({"nc": len(CLASS_NAMES), "names": CLASS_NAMES,
                        "train": "train/images", "val": "valid/images"}, f, sort_keys=False)

    print(f"[wheat_prep] {len(xmls)} labelled images, {total_boxes} boxes "
          f"({total_boxes / max(len(xmls), 1):.1f}/img, {empty} empty), "
          f"{len(test_imgs)} test images → {out}")
    return str(out)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description="Prepare wheat-head competition data (VOC → YOLO)")
    p.add_argument("--raw", default=None, help="Existing Wheat-Head dir (skip download)")
    p.add_argument("--out", default=SOURCE_DATASET)
    p.add_argument("--val-frac", type=float, default=0.1)
    p.add_argument("--seed", type=int, default=42)
    a = p.parse_args()
    prepare_wheat(a.raw, a.out, a.val_frac, a.seed)
