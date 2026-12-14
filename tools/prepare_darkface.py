"""Convert box-only face datasets (e.g., DARK FACE or COCO-Face) to 15-col YOLO-Face format.

Supports:
1. DARK FACE UG2+ txt annotations:
   Line 1: <num_faces>
   Next N lines: <x1> <y1> <x2> <y2>
2. Standard 5-column YOLO txt labels:
   <cls> <cx> <cy> <w> <h> (normalized [0, 1])

Outputs 15-column YOLO-Face labels with `-1` for all 10 landmark columns:
   0 cx cy w h -1 -1 -1 -1 -1 -1 -1 -1 -1 -1

Optionally splits a single folder (like 6,000 DARK FACE images) into contiguous sorted
train/val splits (default 5,000 / 1,000) to avoid adjacent-frame leakage.

Usage:
    python tools/prepare_darkface.py ^
        --images-dir raw/dark_face/image ^
        --labels-dir raw/dark_face/label ^
        --out-dir datasets/dark_face ^
        --val-count 1000
"""

import argparse
import shutil
from pathlib import Path
from typing import List, Tuple

IMG_SUFFIXES = {'.bmp', '.jpg', '.jpeg', '.png', '.tif', '.tiff', '.webp'}


def _get_image_size(img_path: Path) -> Tuple[int, int]:
    """Return (width, height) using Pillow or OpenCV."""
    try:
        from PIL import Image
        with Image.open(img_path) as im:
            return im.size
    except ImportError:
        import cv2
        img = cv2.imread(str(img_path))
        if img is None:
            raise ValueError(f'Cannot read image: {img_path}')
        h, w = img.shape[:2]
        return w, h


def _clamp01(v: float) -> float:
    return max(0.0, min(1.0, v))


def convert_label_lines(raw_lines: List[str], img_w: int, img_h: int) -> List[str]:
    """Parse either DARK FACE (count + x1 y1 x2 y2) or 5-col YOLO boxes into 15-col lines."""
    lines = [ln.strip() for ln in raw_lines if ln.strip()]
    if not lines:
        return []

    out_lines: List[str] = []
    seen = set()

    # Case A: DARK FACE format (first line is single integer count)
    first_tokens = lines[0].split()
    if len(first_tokens) == 1 and first_tokens[0].isdigit():
        box_lines = lines[1:]
        for ln in box_lines:
            parts = [float(x) for x in ln.split()[:4]]
            if len(parts) < 4:
                continue
            x1, y1, x2, y2 = parts
            x1, x2 = min(x1, x2), max(x1, x2)
            y1, y2 = min(y1, y2), max(y1, y2)
            bw = x2 - x1
            bh = y2 - y1
            if bw <= 1.0 or bh <= 1.0:
                continue
            cx = _clamp01(((x1 + x2) * 0.5) / img_w)
            cy = _clamp01(((y1 + y2) * 0.5) / img_h)
            nw = _clamp01(bw / img_w)
            nh = _clamp01(bh / img_h)
            if nw <= 0.0 or nh <= 0.0:
                continue
            row = f'0 {cx:.6f} {cy:.6f} {nw:.6f} {nh:.6f} -1 -1 -1 -1 -1 -1 -1 -1 -1 -1'
            if row not in seen:
                seen.add(row)
                out_lines.append(row)
        return out_lines

    # Case B: Already normalized 5-col YOLO or 15-col YOLO-Face
    for ln in lines:
        parts = ln.split()
        if len(parts) == 5:
            _, cx, cy, nw, nh = parts
            row = (
                f'0 {_clamp01(float(cx)):.6f} {_clamp01(float(cy)):.6f} '
                f'{_clamp01(float(nw)):.6f} {_clamp01(float(nh)):.6f} '
                '-1 -1 -1 -1 -1 -1 -1 -1 -1 -1'
            )
        elif len(parts) == 15:
            vals = [float(x) for x in parts]
            vals[0] = 0
            row = '0 ' + ' '.join(f'{v:.6f}' if v >= 0 else '-1' for v in vals[1:])
        else:
            raise ValueError(f'Unsupported label line with {len(parts)} columns: {ln}')
        if row not in seen:
            seen.add(row)
            out_lines.append(row)
    return out_lines


def prepare_dataset(
    images_dir: Path,
    labels_dir: Path,
    out_dir: Path,
    val_count: int = 1000,
    min_box_px: float = 0.0,
) -> Tuple[int, int]:
    """Convert and split images/labels into contiguous train/val YOLO-Face directories."""
    img_files = sorted([p for p in images_dir.iterdir() if p.is_file() and p.suffix.lower() in IMG_SUFFIXES])
    if not img_files:
        raise FileNotFoundError(f'No images found in {images_dir}')

    if val_count < 0 or val_count >= len(img_files):
        raise ValueError(f'val_count={val_count} invalid for {len(img_files)} images')

    # Contiguous tail split by sorted filename to reduce consecutive-frame leakage
    split_idx = len(img_files) - val_count
    splits = {
        'train': img_files[:split_idx],
        'val': img_files[split_idx:],
    }

    counts = {'train': 0, 'val': 0}
    for split_name, files in splits.items():
        if not files:
            continue
        out_img_dir = out_dir / split_name / 'images'
        out_lbl_dir = out_dir / split_name / 'labels'
        out_img_dir.mkdir(parents=True, exist_ok=True)
        out_lbl_dir.mkdir(parents=True, exist_ok=True)

        for img_path in files:
            lbl_path = labels_dir / f'{img_path.stem}.txt'
            raw_lines = lbl_path.read_text(encoding='utf-8').splitlines() if lbl_path.is_file() else []
            w, h = _get_image_size(img_path)
            yolo_lines = convert_label_lines(raw_lines, w, h)

            if min_box_px > 0:
                filtered = []
                for ln in yolo_lines:
                    toks = ln.split()
                    if float(toks[3]) * w >= min_box_px and float(toks[4]) * h >= min_box_px:
                        filtered.append(ln)
                yolo_lines = filtered

            shutil.copy2(img_path, out_img_dir / img_path.name)
            (out_lbl_dir / f'{img_path.stem}.txt').write_text('\n'.join(yolo_lines) + ('\n' if yolo_lines else ''), encoding='utf-8')
            counts[split_name] += 1

    return counts['train'], counts['val']


def main():
    parser = argparse.ArgumentParser(description='Prepare DARK FACE / box-only datasets for yolov5-face.')
    parser.add_argument('--images-dir', type=str, required=True, help='Input images folder')
    parser.add_argument('--labels-dir', type=str, required=True, help='Input labels folder (.txt)')
    parser.add_argument('--out-dir', type=str, required=True, help='Output root dir (creates train/ and val/)')
    parser.add_argument('--val-count', type=int, default=1000, help='Contiguous val image count (0 for no split)')
    parser.add_argument('--min-box-px', type=float, default=0.0, help='Filter boxes smaller than this pixel size')
    args = parser.parse_args()

    n_train, n_val = prepare_dataset(
        Path(args.images_dir),
        Path(args.labels_dir),
        Path(args.out_dir),
        val_count=args.val_count,
        min_box_px=args.min_box_px,
    )
    print(f'Prepared {args.out_dir}: train={n_train}, val={n_val} (15-column YOLO-Face labels)')


if __name__ == '__main__':
    main()
