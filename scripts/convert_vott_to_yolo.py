#!/usr/bin/env python3
"""Convert a VoTT exported JSON file to a YOLOv8 dataset structure.

Usage:
  python convert_vott_to_yolo.py --vott path/to/vott.json --images-dir path/to/images --out-dir dataset --val-split 0.2

This script supports rectangular and polygon regions (it converts polygons to their bounding box).
"""

import argparse
import json
import os
from pathlib import Path
from collections import defaultdict
from PIL import Image, UnidentifiedImageError
import random
import re


def convert(vott_json_path, images_dir, out_dir, val_split=0.2, seed=42, recursive=False, dry_run=False, dry_run_n=20, path_maps=None, update_json=False, update_json_out=None, skip_bad_images=True):
    images_dir = Path(images_dir)
    out_dir = Path(out_dir)
    recursive = bool(recursive)
    dry_run = bool(dry_run)
    dry_run_n = int(dry_run_n)
    update_json = bool(update_json)
    skip_bad = bool(skip_bad_images)
    # path_maps: list of (old_prefix, new_prefix) tuples used to remap paths found in JSON to local paths
    path_maps = path_maps or []
    path_map_tuples = []
    for pm in path_maps:
        if isinstance(pm, str) and '=' in pm:
            old, new = pm.split('=', 1)
            old = old.strip()
            new = os.path.expanduser(new.strip())
            path_map_tuples.append((old, new))

    # load JSON once
    with open(vott_json_path, 'r') as f:
        data = json.load(f)

    assets = data.get('assets', {})

    # track if we modified any paths
    modified_paths = 0
    skipped_images = 0
    out_images_train = out_dir / "images" / "train"
    out_images_val = out_dir / "images" / "val"
    out_labels_train = out_dir / "labels" / "train"
    out_labels_val = out_dir / "labels" / "val"
    for p in (out_images_train, out_images_val, out_labels_train, out_labels_val):
        p.mkdir(parents=True, exist_ok=True)

    all_classes = []
    # gather classes
    for aid, a in assets.items():
        for r in a.get('regions', []):
            tags = r.get('tags', []) or r.get('tag', [])
            for t in tags:
                if t not in all_classes:
                    all_classes.append(t)

    class2id = {c: i for i, c in enumerate(all_classes)}

    # Prepare records
    records = []
    for aid, a in assets.items():
        asset = a.get('asset', {})
        path_str = asset.get('path', '') or asset.get('name', '')
        # Prefer explicit asset.name when present
        name = asset.get('name') or aid

        # Build candidate paths to try (in order):
        # 1) images_dir / name
        # 2) images_dir / basename(path_str)
        # 3) direct path_str after cleaning (file:///, backslashes -> /)
        # 4) map Windows drive 'E:/...' -> '/mnt/e/...'
        candidates = []
        candidates.append(images_dir / name)

        if path_str:
            pstr = str(path_str)
                # strip file URI prefixes (handle file:/, file://, file:///)
            if pstr.startswith('file:'):
                pstr = pstr[len('file:'):]
            # normalize leading slashes (keep absolute path if present)
            # normalize backslashes
            pstr = pstr.replace('\\', '/')
            # if path started with single slash after file:, ensure it remains absolute
            # try basename in images_dir
            try:
                basename = Path(pstr).name
                if basename:
                    candidates.append(images_dir / basename)
            except Exception:
                pass
            # try the path as given
            candidates.append(Path(pstr))
            # Windows drive mapping (e.g. E:/path -> /mnt/e/path)
            m = re.match(r'^([A-Za-z]):/(.*)$', pstr)
            if m:
                drive = m.group(1).lower()
                rest = m.group(2)
                candidates.append(Path(f"/mnt/{drive}/{rest}"))

            # Try explicit path maps provided by user (substring replacement)
            for old, new in path_map_tuples:
                if old in pstr:
                    newp = pstr.replace(old, new)
                    candidates.append(Path(newp))

            # Heuristic: if the images_dir name appears inside the original path, map it
            try:
                dataset_key = images_dir.name
                if dataset_key and dataset_key in pstr:
                    idx = pstr.index(dataset_key)
                    rest = pstr[idx + len(dataset_key):].lstrip('/')
                    candidates.append(images_dir / rest)
            except Exception:
                pass

            # also try searching in parent directory of images_dir (some exports use a different root)
            try:
                parent_dir = images_dir.parent
                candidates.append(parent_dir / name)
            except Exception:
                pass

        # pick the first candidate that exists
        img_path = None
        for c in candidates:
            if Path(c).exists():
                img_path = Path(c)
                # print a short debug line when using this candidate
                # (useful when dry-running to confirm mapping)
                # print only in dry-run verbose mode
                break

        # if still not found and recursive search requested, try to find by filename
        if img_path is None and recursive and images_dir.exists():
            try:
                # try exact name first
                matches = list(images_dir.rglob(name))
                if not matches:
                    # try basename from path_str
                    basename = Path(path_str).name if path_str else name
                    matches = list(images_dir.rglob(basename))
                if matches:
                    img_path = matches[0]
            except Exception:
                pass

        # If user provided path maps and the original path_str contains those, apply a substring replacement
        mapped_path_str = path_str
        for old, new in path_map_tuples:
            if old and old in mapped_path_str:
                mapped_path_str = mapped_path_str.replace(old, new)

        # If mapped_path_str changed and update_json requested, update the JSON in memory
        if update_json and mapped_path_str != path_str:
            # preserve 'file:' prefix if originally present
            prefix = ''
            if isinstance(asset.get('path'), str) and str(asset.get('path')).startswith('file:'):
                prefix = 'file:'
            data['assets'][aid]['asset']['path'] = prefix + mapped_path_str
            modified_paths += 1

        if dry_run:
            print('---')
            print(f"Asset id: {aid}")
            print(f"  asset.name: {name}")
            print(f"  asset.path: {path_str}")
            if mapped_path_str != path_str:
                print(f"  mapped.path: {mapped_path_str}")
            print("  Candidates tried:")
            for c in candidates:
                print(f"    {c} -> {'EXISTS' if Path(c).exists() else 'MISSING'}")
            if img_path is not None:
                print(f"  -> Selected: {img_path}")
            else:
                print("  -> No image found for this asset")

            # if we've printed enough dry-run items, stop
            dry_run_n -= 1
            if dry_run_n <= 0:
                print('\nDry-run limit reached; exiting.')
                return

        if img_path is None:
            print(f"Warning: image not found for asset {aid}. Tried:\n  " + "\n  ".join(str(c) for c in candidates))
            continue

        try:
            with Image.open(img_path) as im:
                width, height = im.size
        except (UnidentifiedImageError, OSError) as e:
            skipped_images += 1
            print(f"Warning: cannot open image file {img_path} for asset {aid}: {e}; skipping")
            if not skip_bad:
                raise
            else:
                continue

        objs = []
        for r in a.get('regions', []):
            tags = r.get('tags', []) or r.get('tag', [])
            if not tags:
                # skip untagged
                continue
            # get bounding box
            if 'boundingBox' in r:
                bb = r['boundingBox']
                left = bb['left']
                top = bb['top']
                w = bb['width']
                h = bb['height']
            elif 'points' in r:
                pts = r['points']
                xs = [p['x'] for p in pts]
                ys = [p['y'] for p in pts]
                left = min(xs)
                top = min(ys)
                w = max(xs) - left
                h = max(ys) - top
            else:
                # unknown region format
                continue
            # VoTT may use relative coords (0..1) or absolute pixels. Detect:
            if left <= 1 and top <= 1 and w <= 1 and h <= 1:
                # relative
                x_center = left + w / 2
                y_center = top + h / 2
                w_rel = w
                h_rel = h
            else:
                x_center = (left + w / 2) / width
                y_center = (top + h / 2) / height
                w_rel = w / width
                h_rel = h / height

            for t in tags:
                objs.append((class2id[t], x_center, y_center, w_rel, h_rel))

        records.append((img_path, objs))

    # split into train/val
    random.seed(seed)
    random.shuffle(records)
    n_val = int(len(records) * val_split)
    val = records[:n_val]
    train = records[n_val:]

    def save_split(split_records, images_out, labels_out):
        for img_path, objs in split_records:
            dest = images_out / img_path.name
            # copy image
            with open(img_path, 'rb') as rf, open(dest, 'wb') as wf:
                wf.write(rf.read())
            # write label file
            label_file = labels_out / (img_path.stem + '.txt')
            with open(label_file, 'w') as lf:
                for o in objs:
                    cls, xc, yc, wr, hr = o
                    lf.write(f"{cls} {xc:.6f} {yc:.6f} {wr:.6f} {hr:.6f}\n")

    save_split(train, out_images_train, out_labels_train)
    save_split(val, out_images_val, out_labels_val)

    # write data.yaml
    data_yaml = out_dir / 'data.yaml'
    names_list = all_classes
    # Write dataset paths relative to data.yaml (so Ultralytics resolves correctly)
    with open(data_yaml, 'w') as f:
        f.write(f"train: images/train\n")
        f.write(f"val: images/val\n")
        f.write(f"nc: {len(names_list)}\n")
        f.write("names:\n")
        for i, name in enumerate(names_list):
            f.write(f"  {i}: '{name}'\n")

    print(f"Wrote dataset to: {out_dir}")
    print(f"Classes: {names_list}")
    print(f"Train size: {len(train)}; Val size: {len(val)}")
    if skipped_images:
        print(f"Skipped {skipped_images} unreadable image(s) during conversion.")

    # If requested, write updated JSON with path replacements (backup original)
    if update_json:
        vott_path = Path(vott_json_path)
        if update_json_out:
            out_path = Path(os.path.expanduser(update_json_out))
        else:
            out_path = vott_path
        # backup original if overwriting
        if out_path == vott_path:
            bak = vott_path.with_suffix(vott_path.suffix + '.bak')
            print(f"Backing up original JSON to: {bak}")
            vott_path.replace(bak)
        print(f"Writing updated JSON to: {out_path}")
        with open(out_path, 'w') as wf:
            json.dump(data, wf, indent=2)
        print(f"Modified {modified_paths} asset paths in JSON.")


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--vott', required=True, help='Path to exported VoTT JSON file')
    p.add_argument('--images-dir', required=True, help='Directory containing the images (matching names in JSON)')
    p.add_argument('--out-dir', required=True, help='Output dataset directory')
    p.add_argument('--val-split', type=float, default=0.2)
    p.add_argument('--seed', type=int, default=42)
    p.add_argument('--recursive', action='store_true', help='Recursively search images-dir for filenames if direct matches fail')
    p.add_argument('--dry-run', action='store_true', help='Print asset path resolution checks and do not write dataset')
    p.add_argument('--dry-run-n', type=int, default=20, help='Number of assets to print in dry-run')
    p.add_argument('--path-map', action='append', default=[], help='Map path prefix OLD=NEW; can be used multiple times')
    p.add_argument('--update-json', action='store_true', help='Write updated JSON with path mappings applied (creates .bak when overwriting original)')
    p.add_argument('--update-json-out', default=None, help='Write modified JSON to this path instead of overwriting the original')
    args = p.parse_args()
    convert(args.vott, args.images_dir, args.out_dir, args.val_split, args.seed, recursive=args.recursive, dry_run=args.dry_run, dry_run_n=args.dry_run_n, path_maps=args.path_map, update_json=args.update_json, update_json_out=args.update_json_out)
