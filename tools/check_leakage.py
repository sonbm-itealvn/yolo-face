"""Check for data leakage across training and evaluation image splits.

Checks three levels of overlap:
1. Filename stem / image ID overlap (e.g., COCO image IDs).
2. Exact file content overlap via MD5 hash.
3. Near-duplicate / consecutive-frame overlap via 64-bit dHash (requires Pillow or OpenCV).

Usage:
    python tools/check_leakage.py ^
        --train datasets/widerface/train datasets/coco_face/train datasets/dark_face/train ^
        --eval datasets/coco_face/val_5pct datasets/dark_face/val
"""

import argparse
import hashlib
import json
import sys
from pathlib import Path
from typing import Dict, List, Optional, Tuple

IMG_SUFFIXES = {'.bmp', '.jpg', '.jpeg', '.png', '.tif', '.tiff', '.dng', '.webp'}


def _load_dhash_backend():
    """Return a function(path) -> Optional[int] 64-bit dHash, or None if no image backend exists.

    Applies contrast stretching before hashing so dark low-light images (e.g., DARK FACE)
    do not collapse to all-zero hashes and trigger massive false-positive collisions.
    """
    try:
        from PIL import Image, ImageOps

        def _dhash_pil(path: Path) -> Optional[int]:
            with Image.open(path) as img:
                gray = ImageOps.autocontrast(img.convert('L')).resize((9, 8), Image.Resampling.BILINEAR)
                if hasattr(gray, 'get_flattened_data'):
                    pixels = list(gray.get_flattened_data())
                else:
                    pixels = list(gray.getdata())
            bits = 0
            for row in range(8):
                offset = row * 9
                for col in range(8):
                    bits = (bits << 1) | int(pixels[offset + col] > pixels[offset + col + 1])
            # Ignore flat/degenerate hashes with too few transitions (e.g., solid black frames)
            if bits.bit_count() < 4 or bits.bit_count() > 60:
                return None
            return bits

        return _dhash_pil
    except ImportError:
        pass

    try:
        import cv2

        def _dhash_cv2(path: Path) -> Optional[int]:
            gray = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
            if gray is None:
                raise ValueError(f'Failed to read image: {path}')
            gray = cv2.normalize(gray, None, 0, 255, cv2.NORM_MINMAX)
            resized = cv2.resize(gray, (9, 8), interpolation=cv2.INTER_LINEAR)
            bits = 0
            for row in range(8):
                for col in range(8):
                    bits = (bits << 1) | int(resized[row, col] > resized[row, col + 1])
            if bits.bit_count() < 4 or bits.bit_count() > 60:
                return None
            return bits

        return _dhash_cv2
    except ImportError:
        return None


def collect_images(roots: List[str]) -> List[Path]:
    """Collect all image files recursively or from .txt index lists."""
    images: List[Path] = []
    for raw in roots:
        p = Path(raw)
        if not p.exists():
            raise FileNotFoundError(f'Dataset path does not exist: {p}')
        if p.is_file():
            lines = [ln.strip() for ln in p.read_text(encoding='utf-8').splitlines() if ln.strip()]
            for ln in lines:
                img_p = (p.parent / ln[2:]) if ln.startswith('./') else Path(ln)
                if img_p.suffix.lower() in IMG_SUFFIXES:
                    images.append(img_p)
        else:
            for item in sorted(p.rglob('*')):
                if item.is_file() and item.suffix.lower() in IMG_SUFFIXES:
                    images.append(item)
    return images


def compute_md5(path: Path, chunk_size: int = 1 << 20) -> str:
    """Compute MD5 digest of a file."""
    digest = hashlib.md5()
    with path.open('rb') as f:
        while True:
            chunk = f.read(chunk_size)
            if not chunk:
                break
            digest.update(chunk)
    return digest.hexdigest()


def index_split(paths: List[Path], dhash_fn) -> Tuple[Dict[str, List[str]], Dict[str, List[str]], List[Tuple[str, int]]]:
    """Build stem, MD5, and optional dHash indexes for a list of image paths."""
    stems: Dict[str, List[str]] = {}
    md5s: Dict[str, List[str]] = {}
    dhashes: List[Tuple[str, int]] = []

    for p in paths:
        s_path = str(p)
        stems.setdefault(p.stem, []).append(s_path)
        md5s.setdefault(compute_md5(p), []).append(s_path)
        if dhash_fn is not None:
            try:
                h_val = dhash_fn(p)
                if h_val is not None:
                    dhashes.append((s_path, h_val))
            except Exception as exc:
                print(f'WARNING: skipping dHash for {p}: {exc}', file=sys.stderr)
    return stems, md5s, dhashes


def hamming_distance(a: int, b: int) -> int:
    """Compute Hamming distance between two 64-bit integer hashes."""
    return (a ^ b).bit_count()


def find_near_duplicates(
    train_dhashes: List[Tuple[str, int]],
    eval_dhashes: List[Tuple[str, int]],
    threshold: int,
) -> List[Dict[str, object]]:
    """Find pairs across train and eval within Hamming distance <= threshold."""
    matches: List[Dict[str, object]] = []
    for e_path, e_hash in eval_dhashes:
        for t_path, t_hash in train_dhashes:
            dist = hamming_distance(t_hash, e_hash)
            if dist <= threshold:
                matches.append({'train': t_path, 'eval': e_path, 'hamming_dist': dist})
    return matches


def check_leakage(
    train_roots: List[str],
    eval_roots: List[str],
    dhash_thresh: int = 6,
    skip_dhash: bool = False,
) -> Dict[str, object]:
    """Run 3-layer leakage check between training and evaluation image sets."""
    train_imgs = collect_images(train_roots)
    eval_imgs = collect_images(eval_roots)

    dhash_fn = None if skip_dhash else _load_dhash_backend()
    if not skip_dhash and dhash_fn is None:
        print('INFO: Pillow/OpenCV not available; skipping perceptual dHash check (Layer 3).')

    t_stems, t_md5, t_dhash = index_split(train_imgs, dhash_fn)
    e_stems, e_md5, e_dhash = index_split(eval_imgs, dhash_fn)

    stem_leaks = [
        {'stem': stem, 'train': t_stems[stem], 'eval': e_stems[stem]}
        for stem in sorted(set(t_stems) & set(e_stems))
    ]
    md5_leaks = [
        {'md5': digest, 'train': t_md5[digest], 'eval': e_md5[digest]}
        for digest in sorted(set(t_md5) & set(e_md5))
    ]
    dhash_leaks = (
        find_near_duplicates(t_dhash, e_dhash, dhash_thresh)
        if dhash_fn is not None
        else None
    )

    has_leak = bool(stem_leaks or md5_leaks or (dhash_leaks and len(dhash_leaks) > 0))
    return {
        'train_count': len(train_imgs),
        'eval_count': len(eval_imgs),
        'stem_leak_count': len(stem_leaks),
        'md5_leak_count': len(md5_leaks),
        'dhash_leak_count': len(dhash_leaks) if dhash_leaks is not None else 'skipped',
        'stem_leaks': stem_leaks,
        'md5_leaks': md5_leaks,
        'dhash_leaks': dhash_leaks,
        'passed': not has_leak,
    }


def main():
    parser = argparse.ArgumentParser(description='Verify zero train/eval dataset leakage.')
    parser.add_argument('--train', nargs='+', required=True, help='Training image dirs or index files')
    parser.add_argument('--eval', nargs='+', required=True, help='Evaluation image dirs or index files')
    parser.add_argument('--dhash-thresh', type=int, default=6, help='Max Hamming distance for near-duplicates')
    parser.add_argument('--skip-dhash', action='store_true', help='Skip perceptual dHash check')
    parser.add_argument('--json-out', type=str, default='', help='Optional path to save JSON report')
    args = parser.parse_args()

    report = check_leakage(args.train, args.eval, dhash_thresh=args.dhash_thresh, skip_dhash=args.skip_dhash)

    print('=== Data Leakage Check Summary ===')
    print(f"Train images scanned : {report['train_count']}")
    print(f"Eval images scanned  : {report['eval_count']}")
    print(f"Layer 1 (Stem/ID)    : {report['stem_leak_count']} overlaps")
    print(f"Layer 2 (MD5 exact)  : {report['md5_leak_count']} overlaps")
    print(f"Layer 3 (dHash <= {args.dhash_thresh}) : {report['dhash_leak_count']} overlaps")
    print(f"Status               : {'PASS (no leakage)' if report['passed'] else 'FAIL (leakage detected)'}")

    if args.json_out:
        out_path = Path(args.json_out)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps(report, indent=2), encoding='utf-8')
        print(f'Report written to {out_path}')

    sys.exit(0 if report['passed'] else 1)


if __name__ == '__main__':
    main()
