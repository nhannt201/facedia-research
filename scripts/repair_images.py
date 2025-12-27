#!/usr/bin/env python3
"""Repair or quarantine corrupted JPEG images in a YOLO dataset.

Usage:
  scripts/repair_images.py --dataset dataset [--fix] [--jpegtran] [--quarantine-dir dataset/quarantine] [--backup-dir dataset/backup] [--dry-run]

Behavior:
- Scans dataset/images (train and val) for unreadable JPEGs using Pillow.
- If --fix is given: attempts to re-encode with Pillow; if that fails and jpegtran is available, tries jpegtran.
- If still failing, moves file to quarantine dir and writes lists of quarantined files.
- If --jpegtran is given, the script prefers using jpegtran as an extra attempt if Pillow fails.
- Produces a summary at the end and writes logs to: dataset/repair_report.txt, quarantined.txt, fixed.txt, bad.txt
"""

from __future__ import annotations

import argparse
import os
import shutil
import subprocess
import sys
from pathlib import Path
from typing import Tuple

try:
    from PIL import Image, UnidentifiedImageError
except Exception:
    print("Pillow not found. Please activate the venv or install Pillow (pip install Pillow)")
    raise


def check_image(path: Path) -> Tuple[bool, str]:
    try:
        with Image.open(path) as im:
            im.verify()
        return True, ''
    except Exception as e:
        return False, str(e)


def repair_with_pillow(path: Path) -> Tuple[bool, str]:
    tmp = path.with_suffix(path.suffix + '.fixed')
    try:
        with Image.open(path) as im:
            im = im.convert('RGB')
            im.save(tmp, format='JPEG', quality=95, optimize=True)
        tmp.replace(path)
        return True, ''
    except Exception as e:
        if tmp.exists():
            try:
                tmp.unlink()
            except Exception:
                pass
        return False, str(e)


def repair_with_jpegtran(path: Path) -> Tuple[bool, str]:
    tmp = path.with_suffix(path.suffix + '.fixed')
    cmd = ['jpegtran', '-copy', 'none', '-optimize', '-perfect', '-outfile', str(tmp), str(path)]
    try:
        proc = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, check=False)
        if proc.returncode == 0 and tmp.exists():
            tmp.replace(path)
            return True, ''
        else:
            # attempt to capture stderr
            es = proc.stderr.decode().strip() if proc.stderr else 'jpegtran failed'
            if tmp.exists():
                try:
                    tmp.unlink()
                except Exception:
                    pass
            return False, es
    except FileNotFoundError:
        return False, 'jpegtran not found'


def find_image_files(root: Path):
    for ext in ('*.jpg', '*.jpeg', '*.JPG', '*.JPEG'):
        for p in root.rglob(ext):
            yield p


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--dataset', default='dataset', help='Path to dataset directory (contains images/ and labels/)')
    p.add_argument('--fix', action='store_true', help='Attempt to fix corrupted images')
    p.add_argument('--jpegtran', action='store_true', help='Try jpegtran as a fallback repair method')
    p.add_argument('--quarantine-dir', default=None, help='Directory to move unfixable images (default: dataset/quarantine)')
    p.add_argument('--backup-dir', default=None, help='Directory to copy backups before fixing (default: dataset/backup_images)')
    p.add_argument('--dry-run', action='store_true', help='Show actions but do not modify files')
    p.add_argument('--max-scan', type=int, default=0, help='Limit number of images scanned (0 = no limit)')
    args = p.parse_args()

    data_dir = Path(args.dataset)
    images_root = data_dir / 'images'
    if not images_root.exists():
        print(f"Dataset images directory not found: {images_root}")
        sys.exit(1)

    quarantine = Path(args.quarantine_dir) if args.quarantine_dir else data_dir / 'quarantine'
    backup = Path(args.backup_dir) if args.backup_dir else data_dir / 'backup_images'
    quarantine.mkdir(parents=True, exist_ok=True)
    backup.mkdir(parents=True, exist_ok=True)

    bad = []
    fixed = []
    fixed_by_jpegtran = []
    quarantined = []

    count = 0
    max_scan = int(args.max_scan or 0)

    print(f"Scanning images under: {images_root}")
    for img_path in find_image_files(images_root):
        count += 1
        if max_scan and count > max_scan:
            break
        ok, err = check_image(img_path)
        if ok:
            continue
        print(f"Bad image: {img_path} -> {err}")
        bad.append((img_path, err))
        if args.dry_run:
            continue

        # backup original
        try:
            bk = backup / img_path.relative_to(data_dir)
            bk.parent.mkdir(parents=True, exist_ok=True)
            if not bk.exists():
                shutil.copy2(img_path, bk)
        except Exception as e:
            print(f"Warning: could not backup {img_path}: {e}")

        if args.fix:
            # try pillow
            ok, err = repair_with_pillow(img_path)
            if ok:
                print(f"Fixed with Pillow: {img_path}")
                fixed.append(img_path)
                continue
            # try jpegtran
            if args.jpegtran:
                ok2, err2 = repair_with_jpegtran(img_path)
                if ok2:
                    print(f"Fixed with jpegtran: {img_path}")
                    fixed_by_jpegtran.append(img_path)
                    continue
                else:
                    print(f"jpegtran failed for {img_path}: {err2}")

        # still bad -> quarantine
        try:
            target = quarantine / img_path.relative_to(data_dir)
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.move(str(img_path), str(target))
            quarantined.append(target)
            print(f"Moved to quarantine: {target}")
        except Exception as e:
            print(f"Failed to move to quarantine: {e}")

    # write reports
    report = data_dir / 'repair_report.txt'
    with open(report, 'w') as rf:
        rf.write(f"Scanned files: {count}\n")
        rf.write(f"Bad files: {len(bad)}\n")
        rf.write(f"Fixed (Pillow): {len(fixed)}\n")
        rf.write(f"Fixed (jpegtran): {len(fixed_by_jpegtran)}\n")
        rf.write(f"Quarantined: {len(quarantined)}\n")
        rf.write('\nBad files (path -> error):\n')
        for p,e in bad:
            rf.write(f"{p} -> {e}\n")
        rf.write('\nFixed files:\n')
        for p in fixed:
            rf.write(f"{p}\n")
        rf.write('\nFixed by jpegtran:\n')
        for p in fixed_by_jpegtran:
            rf.write(f"{p}\n")
        rf.write('\nQuarantined files:\n')
        for p in quarantined:
            rf.write(f"{p}\n")

    # write separate lists
    if bad:
        with open(data_dir / 'bad_files.txt', 'w') as f:
            for p,e in bad:
                f.write(str(p) + '\n')
    if fixed:
        with open(data_dir / 'fixed_files.txt', 'w') as f:
            for p in fixed:
                f.write(str(p) + '\n')
    if fixed_by_jpegtran:
        with open(data_dir / 'fixed_by_jpegtran.txt', 'w') as f:
            for p in fixed_by_jpegtran:
                f.write(str(p) + '\n')
    if quarantined:
        with open(data_dir / 'quarantined.txt', 'w') as f:
            for p in quarantined:
                f.write(str(p) + '\n')

    print('---')
    print(f"Scanned files: {count}")
    print(f"Bad files: {len(bad)}")
    print(f"Fixed (Pillow): {len(fixed)}")
    print(f"Fixed (jpegtran): {len(fixed_by_jpegtran)}")
    print(f"Quarantined: {len(quarantined)}")
    print(f"Reports written to: {report}")


if __name__ == '__main__':
    main()
