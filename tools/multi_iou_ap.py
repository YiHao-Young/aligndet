#!/usr/bin/env python
"""Report COCO-style AP at every IoU threshold from 0.50 to 0.95.

The script re-uses a single detection file, so no re-inference is needed when
several IoU thresholds are of interest.

Example:
    python tools/multi_iou_ap.py results.bbox.json \
        --ann-file data/coco/annotations/instances_val2017.json
"""
import argparse
import json

import numpy as np
from pycocotools.coco import COCO
from pycocotools.cocoeval import COCOeval


def parse_args():
    parser = argparse.ArgumentParser(
        description='Multi-threshold COCO AP from one detection file')
    parser.add_argument('result', help='detection results in COCO json format')
    parser.add_argument(
        '--ann-file',
        default='data/coco/annotations/instances_val2017.json',
        help='ground-truth annotation file')
    parser.add_argument(
        '--iou-start', type=float, default=0.5, help='first IoU threshold')
    parser.add_argument(
        '--iou-end', type=float, default=0.95, help='last IoU threshold')
    parser.add_argument(
        '--iou-step', type=float, default=0.05, help='IoU threshold step')
    return parser.parse_args()


def main():
    args = parse_args()
    with open(args.result) as f:
        results = json.load(f)

    coco_gt = COCO(args.ann_file)
    coco_dt = coco_gt.loadRes(results)
    coco_eval = COCOeval(coco_gt, coco_dt, 'bbox')
    thresholds = np.round(
        np.arange(args.iou_start, args.iou_end + 1e-6, args.iou_step), 2)
    coco_eval.params.iouThrs = thresholds
    coco_eval.evaluate()
    coco_eval.accumulate()

    # precision has shape (T, R, K, A, M); -1 marks undefined entries.
    # Keep the standard COCO convention: all areas, maxDets = 100.
    precision = coco_eval.eval['precision']
    aps = []
    for i, thr in enumerate(thresholds):
        p = precision[i, :, :, 0, -1]
        ap = float(np.mean(p[p > -1])) if np.any(p > -1) else float('nan')
        aps.append(ap)
        print(f'IoU {thr:.2f}: AP {ap * 100:.2f}')

    print(f'mean over IoU {thresholds[0]:.2f}-{thresholds[-1]:.2f}: '
          f'{np.nanmean(aps) * 100:.2f}')


if __name__ == '__main__':
    main()
