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
    ignored    anything else, and "negative" patches the French classifier
               scores at --ignore-score or more: the reference is incomplete,
               and those are mostly real panels nobody mapped.

Classifier: positives, hard negatives (French score >= 0.1) and as many random
negatives as positives, re-drawn every epoch.
Segmenter: positives with their reference mask, and the hard negatives the
classifier would let through (French score >= 0.4) with an empty mask.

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
from torch.nn import functional as F

import zero_shot as zs

PATCH = zs.PATCH


def load_tiles(paths, truth_path):
    """[(image (3,H,W) uint8, reference mask (H,W) uint8)] for every tile."""
    tiles, truth = [], None
    for path in paths:
        arr, transform, crs = zs.load_image(path)
        if truth is None:
            truth = zs.read_geojson(truth_path, crs)
        extent = box(*zs.image_bounds(arr, transform))
        shapes = [(t, 1) for t in truth if t.intersects(extent)]
        mask = rasterio.features.rasterize(shapes, out_shape=arr.shape[1:], transform=transform,
                                           dtype='uint8') if shapes else np.zeros(arr.shape[1:], np.uint8)
        print('  {} reference panels'.format(len(shapes)))
        tiles.append((arr, mask))
    return tiles


def label_patches(tiles, classifier, device, min_pixels, ignore_score):
    """Lists of (tile index, x, y, French score): positives, negatives."""
    positives, negatives = [], []
    for t, (arr, mask) in enumerate(tiles):
        height, width = mask.shape
        offsets  = zs.patch_offsets(width, height)
        offsets += [(x + PATCH // 2, y + PATCH // 2) for x, y in offsets
                    if x + PATCH // 2 + PATCH <= width and y + PATCH // 2 + PATCH <= height]
        scored = zs.classify(classifier, arr, offsets, device, 256, 0.0)
        for (x, y), score in scored:
            pixels = int(mask[y:y + PATCH, x:x + PATCH].sum())
            if pixels >= min_pixels:
                positives.append((t, x, y, score))
            elif pixels == 0 and score < ignore_score:
                negatives.append((t, x, y, score))
    return positives, negatives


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
    parser.add_argument('--truth', required=True, help='WGS84 GeoJSON of reference panels')
    parser.add_argument('--out', required=True, help='folder for the fine-tuned weights')
    parser.add_argument('--epochs', type=int, default=5)
    parser.add_argument('--min-pixels', type=int, default=50, help='reference pixels for a positive patch (50 = 2 m2)')
    parser.add_argument('--ignore-score', type=float, default=0.65)
    parser.add_argument('--cls-lr', type=float, default=2e-5)
    parser.add_argument('--seg-lr', type=float, default=1e-5)
    parser.add_argument('--seed', type=int, default=42)
    args = parser.parse_args()

    random.seed(args.seed)
    torch.manual_seed(args.seed)
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    os.makedirs(args.out, exist_ok=True)

    tiles = load_tiles(args.image, args.truth)
    classifier = zs.load_model('model_bdappv_cls', device)
    positives, negatives = label_patches(tiles, classifier, device, args.min_pixels, args.ignore_score)
    hard = [n for n in negatives if n[3] >= 0.1]
    easy = [n for n in negatives if n[3] < 0.1]
    print('patches: {} positive, {} hard negative, {} easy negative'.format(len(positives), len(hard), len(easy)))

    # ---- classifier
    def cls_samples():
        return positives + hard + random.sample(easy, min(len(easy), len(positives)))

    def cls_loss(model, images, _, chunk):
        target = torch.tensor([int(s in positive_set) for s in chunk], device=device)
        logits, aux = model(images)                      # train mode: InceptionOutputs
        return F.cross_entropy(logits.float(), target) + 0.4 * F.cross_entropy(aux.float(), target)

    positive_set = set(positives)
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

    segmenter = train(zs.load_model('model_bdappv_seg', device), device, args.epochs, args.seg_lr, 8,
                      seg_samples, seg_loss, tiles, True, 'segmenter')
    torch.save(segmenter.cpu(), os.path.join(args.out, 'model_bdappv_seg.pth'))
    print('weights written to {}'.format(args.out))


if __name__ == '__main__':
    main()
