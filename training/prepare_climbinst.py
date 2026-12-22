"""Convert the ClimbInst dataset (Labelme polygons) to YOLO segmentation format.

ClimbInst: https://huggingface.co/datasets/ClimbVision/ClimbInst  (CC BY-NC-SA 4.0)
    <src>/{train,validation,test}/images/*.jpg
    <src>/{train,validation,test}/annotations/*.json   (Labelme, label "climbing holds")

Output (what ultralytics expects):
    <out>/images/{train,val,test}/*.jpg
    <out>/labels/{train,val,test}/*.txt    one line per hold: "0 x1 y1 x2 y2 ..." normalised 0-1
    <out>/data.yaml

    python training/prepare_climbinst.py --src data/ClimbInst --out data/climbinst-yolo
"""
from __future__ import annotations

import argparse
import json
import os
import shutil
from collections import Counter
from pathlib import Path

SPLITS = {"train": "train", "validation": "val", "test": "test"}
IMAGE_EXTS = (".jpg", ".jpeg", ".png", ".webp", ".JPG", ".JPEG", ".PNG")


def polygon_line(points, w: int, h: int) -> str | None:
    """One YOLO-seg label line, or None if the polygon is unusable."""
    pts = [(min(max(x / w, 0.0), 1.0), min(max(y / h, 0.0), 1.0)) for x, y in points]
    # drop consecutive duplicates (Labelme sometimes doubles the closing point)
    clean = [p for i, p in enumerate(pts) if i == 0 or p != pts[i - 1]]
    if len(clean) > 1 and clean[0] == clean[-1]:
        clean.pop()
    if len(clean) < 3:
        return None
    xs, ys = [p[0] for p in clean], [p[1] for p in clean]
    if max(xs) - min(xs) < 1e-4 or max(ys) - min(ys) < 1e-4:
        return None
    return "0 " + " ".join(f"{x:.6f} {y:.6f}" for x, y in clean)


def convert_annotation(ann: dict) -> tuple[list[str], Counter]:
    w, h = int(ann["imageWidth"]), int(ann["imageHeight"])
    lines, stats = [], Counter()
    for shape in ann.get("shapes", []):
        kind = shape.get("shape_type", "polygon")
        stats[f"label:{shape.get('label')}"] += 1
        pts = shape.get("points") or []
        if kind == "rectangle" and len(pts) == 2:
            (x1, y1), (x2, y2) = pts
            pts = [(x1, y1), (x2, y1), (x2, y2), (x1, y2)]
        elif kind != "polygon":
            stats[f"skipped:{kind}"] += 1
            continue
        line = polygon_line(pts, w, h)
        if line is None:
            stats["skipped:degenerate"] += 1
            continue
        lines.append(line)
    return lines, stats


def find_image(img_dir: Path, stem: str, hint: str | None) -> Path | None:
    if hint and (img_dir / Path(hint).name).exists():
        return img_dir / Path(hint).name
    for ext in IMAGE_EXTS:
        p = img_dir / f"{stem}{ext}"
        if p.exists():
            return p
    return None


def link_or_copy(src: Path, dst: Path, copy: bool) -> None:
    if dst.exists() or dst.is_symlink():
        dst.unlink()
    if copy:
        shutil.copy2(src, dst)
    else:
        os.symlink(src.resolve(), dst)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--src", required=True, type=Path, help="ClimbInst root (has train/ validation/ test/)")
    ap.add_argument("--out", required=True, type=Path)
    ap.add_argument("--copy", action="store_true", help="copy images instead of symlinking")
    a = ap.parse_args()

    total = Counter()
    for src_split, dst_split in SPLITS.items():
        ann_dir, img_dir = a.src / src_split / "annotations", a.src / src_split / "images"
        if not ann_dir.is_dir():
            print(f"  {src_split}: missing, skipped")
            continue
        out_img, out_lbl = a.out / "images" / dst_split, a.out / "labels" / dst_split
        out_img.mkdir(parents=True, exist_ok=True)
        out_lbl.mkdir(parents=True, exist_ok=True)
        n_img = n_obj = 0
        for ann_path in sorted(ann_dir.glob("*.json")):
            ann = json.loads(ann_path.read_text())
            img = find_image(img_dir, ann_path.stem, ann.get("imagePath"))
            if img is None:
                total["missing image"] += 1
                continue
            lines, stats = convert_annotation(ann)
            total.update(stats)
            link_or_copy(img, out_img / img.name, a.copy)
            (out_lbl / f"{img.stem}.txt").write_text("\n".join(lines) + ("\n" if lines else ""))
            n_img += 1
            n_obj += len(lines)
        print(f"  {dst_split:5s}: {n_img} images, {n_obj} holds")

    (a.out / "data.yaml").write_text(
        f"path: {a.out.resolve()}\ntrain: images/train\nval: images/val\ntest: images/test\n"
        "names:\n  0: hold\n"
    )
    print("  notes:", dict(total))
    print(f"  wrote {a.out / 'data.yaml'}")


if __name__ == "__main__":
    main()
