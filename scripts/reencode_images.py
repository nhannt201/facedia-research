#!/usr/bin/env python3
"""Re-encode all images in a dataset to normalize JPEG/PNG formats while keeping backups.

Usage:
  scripts/reencode_images.py --dataset dataset [--backup-dir dataset/backup_reencode] [--quarantine-dir dataset/quarantine_reencode] [--workers 8] [--dry-run]

Behavior:
- Copies originals to backup dir (preserve relative paths).
- Opens images with Pillow and re-saves them (JPEG quality 95, PNG optimize).
- On failure, moves original to quarantine dir and logs failures.
- Writes a report to dataset/reencode_report.txt
"""

from __future__ import annotations

import argparse
import shutil
import sys
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Tuple

try:
    from PIL import Image, UnidentifiedImageError
except Exception:
    print("Pillow not found. Activate venv or pip install Pillow")
    raise


def process_image(p: Path, data_dir: Path, backup_dir: Path, quarantine_dir: Path) -> Tuple[Path, bool, str]:
    rel = p.relative_to(data_dir)
    bk = backup_dir / rel
    bk.parent.mkdir(parents=True, exist_ok=True)
    try:
        # backup original
        if not bk.exists():
            shutil.copy2(p, bk)
    except Exception as e:
        return p, False, f"backup failed: {e}"

    try:
        with Image.open(p) as im:
            fmt = im.format or 'JPEG'
            # convert to RGB to avoid problems with paletted/transparency images
            im = im.convert('RGB')
            # save with reasonable defaults
            if fmt.upper() in ('JPEG', 'JPG'):
                im.save(p, format='JPEG', quality=95, optimize=True)
            elif fmt.upper() == 'PNG':
                im.save(p, format='PNG', optimize=True)
            else:
                # fallback: save as JPEG
                im.save(p, format='JPEG', quality=95, optimize=True)
        return p, True, ''
    except Exception as e:
        # move to quarantine
        try:
            target = quarantine_dir / rel
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.move(str(p), str(target))
            return p, False, f'reencoded failed, moved to quarantine: {e}'
        except Exception as e2:
            return p, False, f'reencode failed and quarantine failed: {e}; {e2}'


def find_image_files(root: Path):
    exts = ('*.jpg', '*.jpeg', '*.png', '*.JPG', '*.JPEG', '*.PNG')
    for ext in exts:
        for p in root.rglob(ext):
            yield p


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--dataset', default='dataset')
    p.add_argument('--backup-dir', default=None)
    p.add_argument('--quarantine-dir', default=None)
    p.add_argument('--workers', type=int, default=8)
    p.add_argument('--dry-run', action='store_true')
    args = p.parse_args()

    data_dir = Path(args.dataset)
    images_root = data_dir / 'images'
    if not images_root.exists():
        print(f"Images directory not found: {images_root}")
        sys.exit(1)

    backup_dir = Path(args.backup_dir) if args.backup_dir else data_dir / 'backup_reencode'
    quarantine_dir = Path(args.quarantine_dir) if args.quarantine_dir else data_dir / 'quarantine_reencode'
    backup_dir.mkdir(parents=True, exist_ok=True)
    quarantine_dir.mkdir(parents=True, exist_ok=True)

    files = list(find_image_files(images_root))
    total = len(files)
    print(f"Found {total} images to re-encode under: {images_root}")

    results = []
    if args.dry_run:
        print('Dry run; no changes will be made.')
        for f in files[:50]:
            print(f"Would re-encode: {f}")
    else:
        with ThreadPoolExecutor(max_workers=args.workers) as ex:
            futures = {ex.submit(process_image, f, data_dir, backup_dir, quarantine_dir): f for f in files}
            for fut in as_completed(futures):
                f = futures[fut]
                try:
                    pth, ok, msg = fut.result()
                except Exception as e:
                    results.append((f, False, f'exception: {e}'))
                else:
                    results.append((pth, ok, msg))

    # write report
    report = data_dir / 'reencode_report.txt'
    with open(report, 'w') as rf:
        rf.write(f"Scanned files: {total}\n")
        fixed = sum(1 for _,ok,_ in results if ok)
        failed = [r for r in results if not r[1]]
        rf.write(f"Re-encoded: {fixed}\n")
        rf.write(f"Failed (quarantined): {len(failed)}\n")
        rf.write('\nFailures:\n')
        for p,ok,msg in failed:
            rf.write(f"{p} -> {msg}\n")

    print('---')
    print(f"Scanned files: {total}")
    print(f"Re-encoded: {fixed}")
    print(f"Failed (quarantined): {len(failed)}")
    print(f"Backups stored at: {backup_dir}")
    print(f"Quarantine dir: {quarantine_dir}")
    print(f"Report written to: {report}")


if __name__ == '__main__':
    main()
