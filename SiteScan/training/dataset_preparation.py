"""Dataset preparation pipeline for xBD (xView2) and folder-based datasets.

Official xBD Dataset Documentation: https://xview2.org/

Label Mapping (xBD -> SiteScan):
    - "no-damage"     -> "No Damage"    (folder: no_damage,    index: 0)
    - "minor-damage"  -> "Minor Damage" (folder: minor_damage, index: 1)
    - "major-damage"  -> "Major Damage" (folder: major_damage, index: 2)
    - "destroyed"     -> "Destroyed"    (folder: destroyed,    index: 3)
    - "un-classified" -> EXCLUDED from supervised training

Usage (xBD raw directory containing images/ and labels/):
    python -m training.dataset_preparation \
        --mode xbd \
        --input-dir /path/to/xbd/train \
        --output-dir data/prepared_dataset \
        --padding-ratio 0.25 \
        --min-crop-px 48

Usage (already-sorted class folders into train/val/test split):
    python -m training.dataset_preparation \
        --mode folders \
        --input-dir /path/to/raw_class_folders \
        --output-dir data/prepared_dataset
"""

from __future__ import annotations

import argparse
import json
import random
import re
import shutil
import sys
from collections import Counter
from pathlib import Path
from typing import Dict, List, Optional, Tuple

from PIL import Image
from sklearn.model_selection import train_test_split

# Allow running directly as script
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from config import CLASS_FOLDER_SLUGS, DAMAGE_CLASSES, XBD_LABEL_MAP  # noqa: E402

_COORD_PAIR_RE = re.compile(r"(-?\d+(?:\.\d+)?)\s+(-?\d+(?:\.\d+)?)")


def parse_wkt_polygon_bbox(wkt: str) -> Optional[Tuple[int, int, int, int]]:
    """Parse a WKT POLYGON string into an axis-aligned bounding box (x1, y1, x2, y2)."""
    matches = _COORD_PAIR_RE.findall(wkt or "")
    if len(matches) < 3:
        return None
    xs = [float(x) for x, _ in matches]
    ys = [float(y) for _, y in matches]
    return int(round(min(xs))), int(round(min(ys))), int(round(max(xs))), int(round(max(ys)))


def prepare_xbd_dataset(
    xbd_dir: Path,
    output_dir: Path,
    padding_ratio: float = 0.25,
    min_crop_px: int = 40,
    max_per_class: Optional[int] = None,
    val_ratio: float = 0.15,
    test_ratio: float = 0.15,
    seed: int = 42,
) -> Dict[str, object]:
    """Crop building footprints from xBD post-disaster imagery and split cleanly.

    Supports either a single xBD split folder (with `images/` and `labels/`) or
    nested splits (`train/`, `tier1/`, `tier3/`, `hold/`, `test/`).
    """
    xbd_dir = Path(xbd_dir)
    if not xbd_dir.exists():
        raise FileNotFoundError(
            f"xBD dataset directory not found: {xbd_dir}\n"
            "Download xBD from https://xview2.org/ and point --input-dir to it."
        )

    # Locate all labels/ directories containing post_disaster JSONs
    candidate_label_dirs: List[Path] = []
    if (xbd_dir / "labels").is_dir() and (xbd_dir / "images").is_dir():
        candidate_label_dirs.append(xbd_dir / "labels")
    else:
        for sub in sorted(xbd_dir.rglob("labels")):
            if sub.is_dir() and (sub.parent / "images").is_dir():
                candidate_label_dirs.append(sub)

    if not candidate_label_dirs:
        raise FileNotFoundError(
            f"No matching 'images/' + 'labels/' directories found under {xbd_dir}. "
            "Expected official xBD folder structure."
        )

    rng = random.Random(seed)
    class_counts_raw: Counter[str] = Counter()
    skipped_unclassified = 0
    skipped_small = 0
    skipped_missing_img = 0
    cropped_records: List[Tuple[Path, str]] = []  # (temp_path, slug)

    temp_dir = output_dir / "_cropped_staging"
    temp_dir.mkdir(parents=True, exist_ok=True)
    for slug in CLASS_FOLDER_SLUGS.values():
        (temp_dir / slug).mkdir(parents=True, exist_ok=True)

    per_class_saved: Counter[str] = Counter()

    for labels_dir in candidate_label_dirs:
        images_dir = labels_dir.parent / "images"
        json_files = sorted(labels_dir.glob("*post_disaster*.json"))
        for json_path in json_files:
            try:
                annotation = json.loads(json_path.read_text(encoding="utf-8"))
            except (OSError, json.JSONDecodeError):
                continue

            # Resolve matching post-disaster image (.png or .jpg)
            stem = json_path.stem
            img_path = None
            for ext in (".png", ".jpg", ".jpeg", ".tif", ".tiff"):
                cand = images_dir / f"{stem}{ext}"
                if cand.exists():
                    img_path = cand
                    break
            if img_path is None:
                skipped_missing_img += 1
                continue

            xy_features = annotation.get("features", {}).get("xy", [])
            if not xy_features:
                continue

            with Image.open(img_path) as full_img:
                full_rgb = full_img.convert("RGB")
                img_w, img_h = full_rgb.size

                for feat in xy_features:
                    props = feat.get("properties", {})
                    raw_subtype = str(props.get("subtype", "")).strip().lower()
                    if raw_subtype not in XBD_LABEL_MAP:
                        skipped_unclassified += 1
                        continue

                    mapped_class = XBD_LABEL_MAP[raw_subtype]
                    slug = CLASS_FOLDER_SLUGS[mapped_class]
                    class_counts_raw[mapped_class] += 1

                    if max_per_class and per_class_saved[slug] >= max_per_class:
                        continue

                    bbox = parse_wkt_polygon_bbox(feat.get("wkt", ""))
                    if bbox is None:
                        continue
                    x1, y1, x2, y2 = bbox
                    bw, bh = x2 - x1, y2 - y1
                    if bw < min_crop_px or bh < min_crop_px:
                        skipped_small += 1
                        continue

                    pad_x = int(bw * padding_ratio)
                    pad_y = int(bh * padding_ratio)
                    cx1 = max(0, x1 - pad_x)
                    cy1 = max(0, y1 - pad_y)
                    cx2 = min(img_w, x2 + pad_x)
                    cy2 = min(img_h, y2 + pad_y)
                    if cx2 <= cx1 or cy2 <= cy1:
                        skipped_small += 1
                        continue

                    uid = str(props.get("uid", f"{per_class_saved[slug]}"))[:24]
                    out_crop_path = temp_dir / slug / f"{stem}_{uid}.png"
                    full_rgb.crop((cx1, cy1, cx2, cy2)).save(out_crop_path, format="PNG")
                    per_class_saved[slug] += 1
                    cropped_records.append((out_crop_path, slug))

    if not cropped_records:
        shutil.rmtree(temp_dir, ignore_errors=True)
        raise RuntimeError(
            "No valid building crops were extracted from the provided xBD directory."
        )

    rng.shuffle(cropped_records)
    summary = _write_stratified_splits(
        records=cropped_records,
        output_dir=output_dir,
        val_ratio=val_ratio,
        test_ratio=test_ratio,
        seed=seed,
        move_files=True,
    )
    shutil.rmtree(temp_dir, ignore_errors=True)

    summary.update(
        {
            "source_mode": "xbd",
            "source_dir": str(xbd_dir),
            "label_mapping": XBD_LABEL_MAP,
            "excluded_labels": ["un-classified"],
            "raw_label_counts": dict(class_counts_raw),
            "skipped_unclassified": skipped_unclassified,
            "skipped_small_crops": skipped_small,
            "skipped_missing_images": skipped_missing_img,
        }
    )
    (output_dir / "dataset_summary.json").write_text(
        json.dumps(summary, indent=2), encoding="utf-8"
    )
    return summary


def prepare_folder_dataset(
    input_dir: Path,
    output_dir: Path,
    val_ratio: float = 0.15,
    test_ratio: float = 0.15,
    seed: int = 42,
) -> Dict[str, object]:
    """Create stratified train/val/test splits from class-named folders."""
    input_dir = Path(input_dir)
    if not input_dir.exists():
        raise FileNotFoundError(f"Input dataset directory not found: {input_dir}")

    allowed_exts = {".jpg", ".jpeg", ".png"}
    records: List[Tuple[Path, str]] = []
    for cls_name in DAMAGE_CLASSES:
        slug = CLASS_FOLDER_SLUGS[cls_name]
        # Match either slug ('no_damage') or display name ('No Damage') or xBD name ('no-damage')
        candidates = [
            input_dir / slug,
            input_dir / cls_name,
            input_dir / slug.replace("_", "-"),
        ]
        found_dir = next((c for c in candidates if c.is_dir()), None)
        if found_dir is None:
            continue
        for p in sorted(found_dir.iterdir()):
            if p.is_file() and p.suffix.lower() in allowed_exts:
                records.append((p, slug))

    if not records:
        raise RuntimeError(
            f"No labeled images found in {input_dir}. Expected subfolders: "
            f"{list(CLASS_FOLDER_SLUGS.values())}"
        )

    summary = _write_stratified_splits(
        records=records,
        output_dir=output_dir,
        val_ratio=val_ratio,
        test_ratio=test_ratio,
        seed=seed,
        move_files=False,
    )
    summary.update(
        {
            "source_mode": "folders",
            "source_dir": str(input_dir),
            "label_mapping": CLASS_FOLDER_SLUGS,
        }
    )
    (output_dir / "dataset_summary.json").write_text(
        json.dumps(summary, indent=2), encoding="utf-8"
    )
    return summary


def _write_stratified_splits(
    records: List[Tuple[Path, str]],
    output_dir: Path,
    val_ratio: float,
    test_ratio: float,
    seed: int,
    move_files: bool,
) -> Dict[str, object]:
    """Perform stratified train/val/test splitting and materialize directories."""
    if not (0.0 < val_ratio < 0.5) or not (0.0 < test_ratio < 0.5):
        raise ValueError("val_ratio and test_ratio must each be between 0 and 0.5.")

    paths = [r[0] for r in records]
    labels = [r[1] for r in records]
    counts = Counter(labels)
    can_stratify = all(c >= 3 for c in counts.values()) and len(counts) >= 2

    holdout_ratio = val_ratio + test_ratio
    train_p, temp_p, train_y, temp_y = train_test_split(
        paths,
        labels,
        test_size=holdout_ratio,
        random_state=seed,
        stratify=labels if can_stratify else None,
    )
    relative_test = test_ratio / holdout_ratio
    temp_counts = Counter(temp_y)
    can_stratify_temp = all(c >= 2 for c in temp_counts.values()) and len(temp_counts) >= 2
    val_p, test_p, val_y, test_y = train_test_split(
        temp_p,
        temp_y,
        test_size=relative_test,
        random_state=seed,
        stratify=temp_y if can_stratify_temp else None,
    )

    split_map = {
        "train": list(zip(train_p, train_y)),
        "val": list(zip(val_p, val_y)),
        "test": list(zip(test_p, test_y)),
    }

    split_counts: Dict[str, Dict[str, int]] = {}
    for split_name, items in split_map.items():
        c_counter: Counter[str] = Counter()
        for slug in CLASS_FOLDER_SLUGS.values():
            (output_dir / split_name / slug).mkdir(parents=True, exist_ok=True)
        for src_path, slug in items:
            dest = output_dir / split_name / slug / src_path.name
            if move_files:
                shutil.move(str(src_path), str(dest))
            else:
                shutil.copy2(str(src_path), str(dest))
            c_counter[slug] += 1
        split_counts[split_name] = dict(c_counter)

    return {
        "total_images": len(records),
        "split_counts": split_counts,
        "val_ratio": val_ratio,
        "test_ratio": test_ratio,
        "seed": seed,
        "stratified": can_stratify,
    }


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Prepare xBD or folder-structured building damage datasets for SiteScan."
    )
    parser.add_argument(
        "--mode",
        choices=["xbd", "folders"],
        required=True,
        help="Input format: 'xbd' (raw xView2 JSON + imagery) or 'folders' (class subdirs).",
    )
    parser.add_argument("--input-dir", type=Path, required=True, help="Source dataset directory.")
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("data/prepared_dataset"),
        help="Destination directory for train/val/test splits.",
    )
    parser.add_argument("--padding-ratio", type=float, default=0.25, help="Context padding for xBD crops.")
    parser.add_argument("--min-crop-px", type=int, default=40, help="Skip polygons smaller than this px size.")
    parser.add_argument("--max-per-class", type=int, default=None, help="Optional cap per class for balancing.")
    parser.add_argument("--val-ratio", type=float, default=0.15)
    parser.add_argument("--test-ratio", type=float, default=0.15)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    if args.mode == "xbd":
        summary = prepare_xbd_dataset(
            xbd_dir=args.input_dir,
            output_dir=args.output_dir,
            padding_ratio=args.padding_ratio,
            min_crop_px=args.min_crop_px,
            max_per_class=args.max_per_class,
            val_ratio=args.val_ratio,
            test_ratio=args.test_ratio,
            seed=args.seed,
        )
    else:
        summary = prepare_folder_dataset(
            input_dir=args.input_dir,
            output_dir=args.output_dir,
            val_ratio=args.val_ratio,
            test_ratio=args.test_ratio,
            seed=args.seed,
        )

    print(json.dumps(summary, indent=2))
    print(f"\nPrepared dataset saved to: {args.output_dir}")


if __name__ == "__main__":
    main()
