# -*- coding: utf-8 -*-

"""
Fine-tune the production classifier (InceptionV3) and segmenter
(DeepLabV3-ResNet101) on orthophotos labelled with reference panel polygons
(e.g. OpenStreetMap), starting from the French weights.

    python sweden/finetune.py --truth malmo_pv.geojson --out models/ \
        --image tile1.tif --image tile2.tif

Labels, per 299 px patch at 20 cm (a regular grid plus a grid shifted by half
a patch):
    positive   at least --min-pixels reference panel pixels
    negative   no reference panel pixel
    negative   also any patch a reviewer marked "not a panel" (--not-pv), kept
               as a hard negative whatever its score
    ignored    patches a reviewer could not decide on (--unsure), anything else, and "negative" patches the starting classifier
               scores at --ignore-score or more: the reference is incomplete,
               and those are mostly real panels nobody mapped.

Classifier: positives, hard negatives (starting score >= 0.1) and as many random
negatives as positives, re-drawn every epoch.
Segmenter: positives with their reference mask, and the hard negatives the
classifier would let through (starting score >= 0.4) with an empty mask.

First test (Malmö, 6 tiles, OpenStreetMap panels): the fine-tuned classifier
raised recall clearly; the fine-tuned segmenter drew small fragments (the
reference outlines each row of modules) and did worse than the French one
with the pipeline's min-max threshold. Keep the French segmenter until that
is solved.

Writes model_bdappv_cls.pth and model_bdappv_seg.pth to --out, in the format
the pipeline reads with local_model: True / model_dir.
"""

import argparse
import os
import random
import time

import numpy as np
import rasterio.features
import torch
from shapely.geometry import box
from shapely.ops import unary_union
from torch.nn import functional as F

import zero_shot as zs

PATCH = zs.PATCH


def read_all(paths, crs):
    return [g for path in paths or [] for g in zs.read_geojson(path, crs)]


def read_points(paths, crs, radius):
    """Points of WGS84 GeoJSON files, in crs, as discs of radius metres."""
    import json
    from pyproj import Transformer
    from shapely.geometry import shape
    from shapely.ops import transform as shp_transform
    to_crs = Transformer.from_crs('EPSG:4326', crs, always_xy=True).transform
    discs = []
    for path in paths or []:
        with open(path) as f:
            discs += [shp_transform(to_crs, shape(x['geometry'])).buffer(radius) for x in json.load(f)['features']]
    return discs


def load_tiles(paths, truth_paths, merge_m, not_pv_paths=None, unsure_paths=None, point_paths=None):
    """
    [(image (3,H,W) uint8, reference mask (H,W) uint8, review mask (H,W) uint8)]
    for every tile. Review mask: 1 where a reviewer said "not a panel", 2 where
    the reviewer could not tell, 3 within 1.5 m of a point marking a missed
    panel (no outline: a positive for the classifier only).

    Reference polygons closer than 2 * merge_m are merged into one array
    (OpenStreetMap outlines each row of modules; the models are trained on
    whole installations).
    """
    tiles, truth = [], None
    for path in paths:
        arr, transform, crs = zs.load_image(path)
        if truth is None:
            truth = read_all(truth_paths, crs)
            reviewed = ([(g, 1) for g in read_all(not_pv_paths, crs)] + [(g, 2) for g in read_all(unsure_paths, crs)] +
                        [(g, 3) for g in read_points(point_paths, crs, 1.5)])
        extent = box(*zs.image_bounds(arr, transform))
        near   = [t.buffer(merge_m) for t in truth if t.intersects(extent)]
        merged = unary_union(near).buffer(-merge_m) if near else None
        shapes = [(merged, 1)] if near else []
        mask = rasterio.features.rasterize(shapes, out_shape=arr.shape[1:], transform=transform,
                                           dtype='uint8') if shapes else np.zeros(arr.shape[1:], np.uint8)
        print('  {} reference panels'.format(len(near)))
        marks  = [(g, v) for g, v in reviewed if g.intersects(extent)]
        review = rasterio.features.rasterize(marks, out_shape=arr.shape[1:], transform=transform,
                                             dtype='uint8') if marks else None
        tiles.append((arr, mask, review))
    return tiles


def label_patches(tiles, classifier, device, min_pixels, ignore_score, old, old_min_score):
    """
    Lists of (tile index, x, y, score of the starting classifier): positives, negatives.

    Tiles whose index is in `old` were flown before the reference was mapped:
    a positive there is kept only when the starting classifier scores it at
    old_min_score or more, the panel may not have been installed yet.
    """
    positives, negatives, points = [], [], []
    for t, (arr, mask, review) in enumerate(tiles):
        height, width = mask.shape
        offsets  = zs.patch_offsets(width, height)
        offsets += [(x + PATCH // 2, y + PATCH // 2) for x, y in offsets
                    if x + PATCH // 2 + PATCH <= width and y + PATCH // 2 + PATCH <= height]
        scored = zs.classify(classifier, arr, offsets, device, 256, 0.0)
        for (x, y), score in scored:
            pixels = int(mask[y:y + PATCH, x:x + PATCH].sum())
            marks  = review[y:y + PATCH, x:x + PATCH] if review is not None else None
            if marks is not None and pixels == 0 and (marks == 1).any():
                negatives.append((t, x, y, 1.0))     # confirmed false positive: always a hard negative
            elif marks is not None and pixels < min_pixels and (marks == 3).any():
                points.append((t, x, y, score))      # missed panel marked with a point: classifier only
            elif marks is not None and pixels < min_pixels and (marks == 2).any():
                continue
            elif pixels >= min_pixels:
                if t not in old or score >= old_min_score:
                    positives.append((t, x, y, score))
            elif pixels == 0 and score < ignore_score:
                negatives.append((t, x, y, score))
    return positives, negatives, points


def make_batch(tiles, samples, device, with_masks):
    """Normalised images (and masks), with one random flip / quarter turn for the batch."""
    images = np.stack([tiles[t][0][:, y:y + PATCH, x:x + PATCH] for t, x, y, _ in samples])
    mean = torch.tensor(zs.MEAN, device=device).view(1, 3, 1, 1) * 255.
    std  = torch.tensor(zs.STD, device=device).view(1, 3, 1, 1) * 255.
    images = (torch.from_numpy(images).to(device).float() - mean) / std
    turns, flip = random.randrange(4), random.random() < 0.5
    images = torch.rot90(images, turns, (2, 3))
    images = images.flip(3) if flip else images
    if not with_masks:
        return images, None
    masks = np.stack([tiles[t][1][y:y + PATCH, x:x + PATCH] for t, x, y, _ in samples])
    masks = torch.rot90(torch.from_numpy(masks).to(device).float().unsqueeze(1), turns, (2, 3))
    return images, masks.flip(3) if flip else masks


def train(model, device, epochs, lr, batch_size, epoch_samples, step_loss, tiles, with_masks, label):
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.01)
    scaler    = torch.amp.GradScaler(enabled=device == 'cuda')
    model.train()
    for epoch in range(epochs):
        samples = epoch_samples()
        random.shuffle(samples)
        total, steps, t0 = 0.0, 0, time.perf_counter()
        for start in range(0, len(samples) - batch_size + 1, batch_size):   # full batches only (BatchNorm)
            chunk = samples[start:start + batch_size]
            images, masks = make_batch(tiles, chunk, device, with_masks)
            with torch.autocast('cuda', dtype=torch.float16, enabled=device == 'cuda'):
                loss = step_loss(model, images, masks, chunk)
            optimizer.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
            total, steps = total + loss.item(), steps + 1
        print('{} epoch {}/{}: {} samples, loss {:.4f}, {:.0f} s'.format(
            label, epoch + 1, epochs, len(samples), total / max(steps, 1), time.perf_counter() - t0), flush=True)
    return model.eval()


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--image', action='append', required=True, help='training orthophoto (repeatable)')
    parser.add_argument('--truth', action='append', required=True,
                        help='WGS84 GeoJSON of reference panels (repeatable)')
    parser.add_argument('--not-pv', action='append', help='WGS84 GeoJSON of reviewed false positives (repeatable)')
    parser.add_argument('--unsure', action='append', help='WGS84 GeoJSON of areas to leave out (repeatable)')
    parser.add_argument('--pv-points', action='append',
                        help='WGS84 GeoJSON points on missed panels, no outline: classifier positives (repeatable)')
    parser.add_argument('--out', required=True, help='folder for the fine-tuned weights')
    parser.add_argument('--old-image', action='append', default=[],
                        help='training orthophoto older than the reference (repeatable)')
    parser.add_argument('--old-min-score', type=float, default=0.2)
    parser.add_argument('--start-dir', help='weights to start from (default: French weights from the Hub)')
    parser.add_argument('--merge', type=float, default=0.75, help='merge reference polygons closer than 2x this (m)')
    parser.add_argument('--epochs', type=int, default=5)
    parser.add_argument('--min-pixels', type=int, default=50, help='reference pixels for a positive patch (50 = 2 m2)')
    parser.add_argument('--ignore-score', type=float, default=0.65)
    parser.add_argument('--cls-lr', type=float, default=2e-5)
    parser.add_argument('--seg-lr', type=float, default=1e-5)
    parser.add_argument('--point-weight', type=int, default=1,
                        help='repeat the patches on --pv-points this many times per classifier epoch')
    parser.add_argument('--seed', type=int, default=42)
    args = parser.parse_args()

    random.seed(args.seed)
    torch.manual_seed(args.seed)
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    os.makedirs(args.out, exist_ok=True)

    tiles = load_tiles(args.image + args.old_image, args.truth, args.merge, args.not_pv, args.unsure, args.pv_points)
    old   = set(range(len(args.image), len(tiles)))
    classifier = zs.load_model('model_bdappv_cls', device, args.start_dir)
    positives, negatives, points = label_patches(tiles, classifier, device, args.min_pixels, args.ignore_score,
                                         old, args.old_min_score)
    hard = [n for n in negatives if n[3] >= 0.1]
    easy = [n for n in negatives if n[3] < 0.1]
    print('patches: {} positive, {} hard negative, {} easy negative, {} on marked points'.format(
        len(positives), len(hard), len(easy), len(points)))

    # ---- classifier
    def cls_samples():
        return positives + points * args.point_weight + hard + random.sample(easy, min(len(easy), len(positives)))

    def cls_loss(model, images, _, chunk):
        target = torch.tensor([int(s in positive_set) for s in chunk], device=device)
        logits, aux = model(images)                      # train mode: InceptionOutputs
        return F.cross_entropy(logits.float(), target) + 0.4 * F.cross_entropy(aux.float(), target)

    positive_set = set(positives) | set(points)
    classifier = train(classifier, device, args.epochs, args.cls_lr, 32, cls_samples, cls_loss,
                       tiles, False, 'classifier')
    torch.save(classifier.cpu(), os.path.join(args.out, 'model_bdappv_cls.pth'))
    del classifier

    # ---- segmenter
    passed = [n for n in hard if n[3] >= 0.4]

    def seg_samples():
        return positives + passed

    def seg_loss(model, images, masks, _):
        return F.binary_cross_entropy_with_logits(model(images)['out'].float(), masks)

    segmenter = train(zs.load_model('model_bdappv_seg', device, args.start_dir), device, args.epochs, args.seg_lr, 8,
                      seg_samples, seg_loss, tiles, True, 'segmenter')
    torch.save(segmenter.cpu(), os.path.join(args.out, 'model_bdappv_seg.pth'))
    print('weights written to {}'.format(args.out))


if __name__ == '__main__':
    main()
