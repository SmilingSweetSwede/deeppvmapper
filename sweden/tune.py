# -*- coding: utf-8 -*-

"""
Choose cls_threshold and seg_threshold on validation orthophotos: runs the
models once per image and scores every pair of thresholds against reference
panels, with the same filters as zero_shot.py.

    python sweden/tune.py --truth pv.geojson --buildings buildings.geojson \
        --model-dir models/ --image validation_tile.tif

Prints recall, the share of detections on a reference panel ("precision",
a lower bound when the reference is incomplete) and their F1.
"""

import argparse

import numpy as np
import torch
from shapely.geometry import box

import evaluate
import zero_shot as zs

CLS = (0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9)
SEG = (0.2, 0.3, 0.4, 0.46, 0.5, 0.6, 0.7)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--image', action='append', required=True)
    parser.add_argument('--truth', required=True)
    parser.add_argument('--buildings')
    parser.add_argument('--min-area', type=float, default=8.0)
    parser.add_argument('--model-dir')
    args = parser.parse_args()

    device     = 'cuda' if torch.cuda.is_available() else 'cpu'
    classifier = zs.load_model('model_bdappv_cls', device, args.model_dir)
    segmenter  = zs.load_model('model_bdappv_seg', device, args.model_dir)

    counts = {(c, s): np.zeros(4, int) for c in CLS for s in SEG}   # found, truth, correct, detections
    for path in args.image:
        arr, transform, crs = zs.load_image(path)
        extent    = box(*zs.image_bounds(arr, transform))
        truth     = [t.buffer(1.0) for t in zs.read_geojson(args.truth, crs) if extent.contains(t.centroid)]
        buildings = [b for b in zs.read_geojson(args.buildings, crs) if b.intersects(extent)] if args.buildings else None
        scored    = zs.classify(classifier, arr, zs.patch_offsets(arr.shape[2], arr.shape[1]), device, 256, min(CLS))
        for c in CLS:
            offsets = [xy for xy, p in scored if p >= c]
            scores  = zs.segment_scores(segmenter, arr, offsets, device, 64)
            for s in SEG:
                polygons = zs.to_polygons((scores >= s).astype(np.uint8), offsets, transform)
                polygons = [p for p in polygons if p.area >= args.min_area]
                if buildings is not None:
                    polygons = [p for p, keep in zip(polygons, zs.on_buildings(polygons, buildings)) if keep]
                counts[c, s] += (evaluate.matched(truth, polygons), len(truth),
                                 evaluate.matched(polygons, truth), len(polygons))

    print('cls   seg   recall  precision  F1     detections')
    best = None
    for (c, s), (found, n_truth, correct, n_det) in counts.items():
        recall, precision = found / max(n_truth, 1), correct / max(n_det, 1)
        f1 = 2 * recall * precision / max(recall + precision, 1e-9)
        print('{:.2f}  {:.2f}  {:6.1%}  {:8.1%}  {:.3f}  {}'.format(c, s, recall, precision, f1, n_det))
        if best is None or f1 > best[0]:
            best = (f1, c, s)
    print('best F1: cls_threshold {} seg_threshold {}'.format(best[1], best[2]))


if __name__ == '__main__':
    main()
