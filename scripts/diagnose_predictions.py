#!/usr/bin/env python3
"""Compare YOLO prediction labels against ground-truth labels and produce overlays + report.
Usage: python3 scripts/diagnose_predictions.py --gt dataset/labels/val --pred runs/detect/diag_200/labels --images dataset/images/val --out runs/detect/diag_200/diagnostics --iou 0.5
"""
import argparse
import os
from pathlib import Path
from PIL import Image, ImageDraw, ImageFont
import math


def yolo_to_box(yolo, img_w, img_h):
    # yolo: class x_center y_center w h (normalized)
    # or: class x_center y_center w h conf (predictions may include confidence)
    toks = yolo.split()
    if len(toks) == 5:
        cls, xc, yc, w, h = map(float, toks)
    elif len(toks) >= 6:
        # ignore trailing confidence if present
        cls, xc, yc, w, h = map(float, toks[:5])
    else:
        raise ValueError(f"Unexpected label format: {yolo}")
    x1 = (xc - w / 2.0) * img_w
    y1 = (yc - h / 2.0) * img_h
    x2 = (xc + w / 2.0) * img_w
    y2 = (yc + h / 2.0) * img_h
    return int(x1), int(y1), int(x2), int(y2), int(cls)


def iou(boxA, boxB):
    xA = max(boxA[0], boxB[0])
    yA = max(boxA[1], boxB[1])
    xB = min(boxA[2], boxB[2])
    yB = min(boxA[3], boxB[3])
    interW = max(0, xB - xA)
    interH = max(0, yB - yA)
    interArea = interW * interH
    boxAArea = max(0, boxA[2] - boxA[0]) * max(0, boxA[3] - boxA[1])
    boxBArea = max(0, boxB[2] - boxB[0]) * max(0, boxB[3] - boxB[1])
    union = boxAArea + boxBArea - interArea
    if union == 0:
        return 0.0
    return interArea / union


def read_labels(txt_path):
    if not txt_path.exists():
        return []
    return [l.strip() for l in txt_path.read_text().strip().splitlines() if l.strip()]


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--gt', required=True)
    p.add_argument('--pred', required=True)
    p.add_argument('--images', required=True)
    p.add_argument('--out', required=True)
    p.add_argument('--iou', type=float, default=0.5)
    args = p.parse_args()

    gt_dir = Path(args.gt)
    pred_dir = Path(args.pred)
    img_dir = Path(args.images)
    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    overlays = out_dir / 'overlays'
    overlays.mkdir(exist_ok=True)

    report_lines = []
    totals = {'TP':0,'FP':0,'FN':0}

    font = None
    try:
        font = ImageFont.load_default()
    except Exception:
        font = None

    for img_file in sorted((img_dir).glob('*')):
        stem = img_file.stem
        gt_txt = gt_dir / f'{stem}.txt'
        pred_txt = pred_dir / f'{stem}.txt'
        gt_lines = read_labels(gt_txt)
        pred_lines = read_labels(pred_txt)

        with Image.open(img_file) as im:
            w,h = im.size
            gt_boxes = []
            for l in gt_lines:
                try:
                    x1,y1,x2,y2,cls = yolo_to_box(l, w, h)
                    gt_boxes.append({'box':(x1,y1,x2,y2),'cls':cls,'raw':l,'matched':False})
                except Exception:
                    continue
            pred_boxes = []
            for l in pred_lines:
                try:
                    x1,y1,x2,y2,cls = yolo_to_box(l, w, h)
                    pred_boxes.append({'box':(x1,y1,x2,y2),'cls':cls,'raw':l,'matched':False})
                except Exception:
                    continue

            # match preds to GT
            matches = []
            for i,gt in enumerate(gt_boxes):
                best_iou = 0.0
                best_j = -1
                for j,pred in enumerate(pred_boxes):
                    if pred['matched']:
                        continue
                    cur_iou = iou(gt['box'], pred['box'])
                    if cur_iou > best_iou:
                        best_iou = cur_iou
                        best_j = j
                if best_j >=0 and best_iou >= args.iou and gt['cls'] == pred_boxes[best_j]['cls']:
                    gt_boxes[i]['matched'] = True
                    pred_boxes[best_j]['matched'] = True
                    matches.append((i,best_j,best_iou))

            TP = sum(1 for p in pred_boxes if p['matched'])
            FP = sum(1 for p in pred_boxes if not p['matched'])
            FN = sum(1 for g in gt_boxes if not g['matched'])
            totals['TP'] += TP
            totals['FP'] += FP
            totals['FN'] += FN

            report_lines.append(f"{stem}: TP={TP} FP={FP} FN={FN} #gt={len(gt_boxes)} #pred={len(pred_boxes)}")

            # overlay image: GT green, pred red
            draw = ImageDraw.Draw(im)
            for g in gt_boxes:
                box = g['box']
                color = (0,255,0) if g['matched'] else (255,165,0)
                draw.rectangle(box, outline=color, width=2)
                if font:
                    draw.text((box[0]+3, box[1]+3), f"GT" , fill=color, font=font)
            for p in pred_boxes:
                box = p['box']
                color = (255,0,0) if not p['matched'] else (0,191,255)
                draw.rectangle(box, outline=color, width=2)
                if font:
                    draw.text((box[0]+3, box[1]+3), f"P" , fill=color, font=font)

            out_path = overlays / f"{stem}_overlay.jpg"
            im.save(out_path, quality=90)

    # summary
    with open(out_dir / 'diagnostics_summary.txt', 'w') as f:
        f.write('Per-image summary:\n')
        f.write('\n'.join(report_lines))
        f.write('\n\nTotals:\n')
        f.write(str(totals) + '\n')
        # simple precision/recall
        prec = totals['TP'] / (totals['TP'] + totals['FP']) if (totals['TP'] + totals['FP'])>0 else 0.0
        rec = totals['TP'] / (totals['TP'] + totals['FN']) if (totals['TP'] + totals['FN'])>0 else 0.0
        f.write(f"Precision={prec:.3f} Recall={rec:.3f}\n")

    print('Diagnostics complete. Summary saved to', out_dir / 'diagnostics_summary.txt')

if __name__ == '__main__':
    main()
