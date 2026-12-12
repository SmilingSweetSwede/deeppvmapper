# -*- coding: utf-8 -*-

"""
Zero-shot test of the French DeepPVMapper models on any georeferenced
orthophoto (GeoTIFF), without the IGN-specific parts of the pipeline.

Same models, patch grid, normalisation and thresholds as steps 1 and 2 of the
pipeline (detection.py, segmentation.py). The image is resampled to the
20 cm ground resolution the models were trained on. No roof characterisation.

    python sweden/zero_shot.py --image tile.tif --out out/ \
        --buildings buildings.geojson --min-area 8

--buildings keeps a detection only when at least half of its area lies on a
building grown by 1 m (building_buffer_m / building_min_overlap of config.yml).
--min-area drops the small ones (the pipeline's kwp_min of 1 kWp is ~8 m2).
--simplify straightens the outlines (the raw ones follow the 20 cm pixels).
--model-dir reads model_bdappv_{cls,seg}.pth from a folder (fine-tuned
weights) instead of the Hugging Face Hub.

Outputs, named after the image:
    arrays_{name}.geojson    detected panels (WGS84), with area_m2
    patches_{name}.geojson   positive 299 px patches, with the classifier score
    preview_{name}.jpg       contact sheet of the best-scoring positive patches
"""

import argparse
import json
import os
import sys
import time

import cv2
import numpy as np
import rasterio
import rasterio.features
import torch
from affine import Affine
from pyproj import Transformer
from rasterio.enums import Resampling
from shapely.geometry import box, mapping, shape
from shapely.ops import transform as shp_transform
from shapely.ops import unary_union
from shapely.strtree import STRtree
from torch.nn import functional as F

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'scripts', 'src'))
from models import weights_path  # noqa: E402

PATCH       = 299      # config.yml patch_size
TARGET_RES  = 0.20     # BD ORTHO ground resolution (m)
MEAN        = (0.485, 0.456, 0.406)
STD         = (0.229, 0.224, 0.225)


def load_image(path):
    """RGB (3, H, W) uint8 at 20 cm, its affine transform and CRS."""
    with rasterio.open(path) as src:
        scale  = src.res[0] / TARGET_RES
        height = int(round(src.height * scale))
        width  = int(round(src.width * scale))
        arr    = src.read([1, 2, 3], out_shape=(3, height, width), resampling=Resampling.bilinear)
        transform = src.transform * Affine.scale(src.width / width, src.height / height)
        print('{}: {} x {} px at {:.2f} m -> {} x {} px at {:.2f} m'.format(
            os.path.basename(path), src.width, src.height, src.res[0], width, height, TARGET_RES))
        return arr, transform, src.crs


def image_bounds(arr, transform):
    """(minx, miny, maxx, maxy) of the image in its CRS."""
    x0, y0 = transform * (0, 0)
    x1, y1 = transform * (arr.shape[2], arr.shape[1])
    return min(x0, x1), min(y0, y1), max(x0, x1), max(y0, y1)


def patch_offsets(width, height):
    """Top-left corner of every patch: 299 px grid, last row / column clamped (as detection.py)."""
    xs = [min(x, width - PATCH) for x in range(0, width, PATCH)]
    ys = [min(y, height - PATCH) for y in range(0, height, PATCH)]
    return [(x, y) for y in ys for x in xs]


def load_model(name, device, model_dir=None):
    configuration = {'local_model': True, 'model_dir': model_dir} if model_dir else {}
    model = torch.load(weights_path(configuration, name), map_location='cpu', weights_only=False)
    return model.to(device).eval()


def read_geojson(path, crs):
    """Valid polygons of a WGS84 GeoJSON file, in the image CRS."""
    from_wgs84 = Transformer.from_crs('EPSG:4326', crs, always_xy=True).transform
    with open(path) as f:
        features = json.load(f)['features']
    geometries = [shp_transform(from_wgs84, shape(f['geometry'])).buffer(0) for f in features]
    return [g for g in geometries if not g.is_empty]


def on_buildings(polygons, buildings, buffer_m=1.0, min_overlap=0.5):
    """True where at least min_overlap of the polygon lies on buildings grown by buffer_m."""
    tree = STRtree(buildings)
    flags = []
    for polygon in polygons:
        near = [buildings[i].buffer(buffer_m) for i in tree.query(polygon.buffer(buffer_m))]
        covered = polygon.intersection(unary_union(near)).area if near else 0.0
        flags.append(covered >= min_overlap * polygon.area)
    return flags


def batches(arr, offsets, size, device):
    mean = torch.tensor(MEAN, device=device).view(1, 3, 1, 1) * 255.
    std  = torch.tensor(STD, device=device).view(1, 3, 1, 1) * 255.
    for start in range(0, len(offsets), size):
        chunk = offsets[start:start + size]
        stack = np.stack([arr[:, y:y + PATCH, x:x + PATCH] for x, y in chunk])
        yield chunk, (torch.from_numpy(stack).to(device).float() - mean) / std


def classify(model, arr, offsets, device, batch_size, threshold):
    positives = []
    with torch.inference_mode(), torch.autocast('cuda', dtype=torch.float16, enabled=device == 'cuda'):
        for chunk, inputs in batches(arr, offsets, batch_size, device):
            probs = F.softmax(model(inputs).float(), dim=1)[:, 1].cpu().tolist()
            positives += [(xy, p) for xy, p in zip(chunk, probs) if p >= threshold]
    return positives


def segment_scores(model, arr, offsets, device, batch_size):
    """Segmenter output per patch, min-max scaled per batch to [0, 1] (as segmentation.py)."""
    scores = []
    with torch.inference_mode(), torch.autocast('cuda', dtype=torch.float16, enabled=device == 'cuda'):
        for _, inputs in batches(arr, offsets, batch_size, device):
            out = model(inputs)['out'].float()
            out = (out - out.min()) / (out.max() - out.min() + 1e-9)
            scores.append(out.squeeze(1).cpu().numpy().astype(np.float16))
    return np.concatenate(scores) if scores else np.zeros((0, PATCH, PATCH), np.float16)


def segment(model, arr, offsets, device, batch_size, threshold):
    return (segment_scores(model, arr, offsets, device, batch_size) >= threshold).astype(np.uint8)


def to_polygons(masks, offsets, transform):
    """Mask pixels -> polygons in the image CRS, merged across patch borders."""
    parts = []
    for mask, (x, y) in zip(masks, offsets):
        if mask.any():
            window = transform * Affine.translation(x, y)
            parts += [shape(g) for g, _ in rasterio.features.shapes(mask, mask=mask.astype(bool), transform=window)]
    if not parts:
        return []
    merged = unary_union(parts)
    return list(merged.geoms) if hasattr(merged, 'geoms') else [merged]


def straighten(polygons, tolerance):
    """Douglas-Peucker outlines: straight edges that stay within tolerance (m) of the pixel outline."""
    if not tolerance:
        return polygons
    simplified = [p.simplify(tolerance).buffer(0) for p in polygons]
    return [p for p in simplified if not p.is_empty]


def write_geojson(path, geometries, properties, crs):
    to_wgs84 = Transformer.from_crs(crs, 'EPSG:4326', always_xy=True).transform
    features = [{'type': 'Feature', 'properties': p, 'geometry': mapping(shp_transform(to_wgs84, g))}
                for g, p in zip(geometries, properties)]
    with open(path, 'w') as f:
        json.dump({'type': 'FeatureCollection', 'features': features}, f)


def write_preview(path, arr, positives, masks, count=48, columns=8):
    """Best-scoring positive patches, detected panels outlined in red."""
    order = sorted(range(len(positives)), key=lambda i: -positives[i][1])[:count]
    tiles = []
    for i in order:
        (x, y), prob = positives[i]
        img = np.ascontiguousarray(arr[:, y:y + PATCH, x:x + PATCH].transpose(1, 2, 0)[:, :, ::-1])
        contours, _ = cv2.findContours(masks[i], cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        cv2.drawContours(img, contours, -1, (0, 0, 255), 1)
        cv2.putText(img, '{:.2f}'.format(prob), (4, 14), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 255, 255), 1)
        tiles.append(img)
    if not tiles:
        return
    tiles += [np.zeros_like(tiles[0])] * (-len(tiles) % columns)
    rows = [np.hstack(tiles[r:r + columns]) for r in range(0, len(tiles), columns)]
    cv2.imwrite(path, np.vstack(rows), [cv2.IMWRITE_JPEG_QUALITY, 90])


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--image', required=True, help='georeferenced RGB(+NIR) orthophoto')
    parser.add_argument('--out', required=True, help='output folder')
    parser.add_argument('--cls-threshold', type=float, default=0.4)
    parser.add_argument('--seg-threshold', type=float, default=0.46)
    parser.add_argument('--cls-batch-size', type=int, default=256)
    parser.add_argument('--seg-batch-size', type=int, default=64)
    parser.add_argument('--model-dir', help='folder with model_bdappv_{cls,seg}.pth (default: Hugging Face Hub)')
    parser.add_argument('--buildings', help='WGS84 GeoJSON of building footprints: drop detections off buildings')
    parser.add_argument('--min-area', type=float, default=0.0, help='drop detections under this area (m2)')
    parser.add_argument('--simplify', type=float, default=0.5,
                        help='straighten outlines, largest deviation in m (0: keep the pixel outlines)')
    args = parser.parse_args()

    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    name   = os.path.splitext(os.path.basename(args.image))[0]
    os.makedirs(args.out, exist_ok=True)

    t0 = time.perf_counter()
    arr, transform, crs = load_image(args.image)
    offsets = patch_offsets(arr.shape[2], arr.shape[1])
    print('device={}, {} patches, image loaded in {:.0f} s'.format(device, len(offsets), time.perf_counter() - t0))

    t0 = time.perf_counter()
    positives = classify(load_model('model_bdappv_cls', device, args.model_dir), arr, offsets, device,
                         args.cls_batch_size, args.cls_threshold)
    print('classification: {} positive patches of {} in {:.0f} s'.format(
        len(positives), len(offsets), time.perf_counter() - t0))

    t0 = time.perf_counter()
    pos_offsets = [xy for xy, _ in positives]
    masks    = segment(load_model('model_bdappv_seg', device, args.model_dir), arr, pos_offsets, device,
                       args.seg_batch_size, args.seg_threshold)
    polygons = to_polygons(masks, pos_offsets, transform)
    print('segmentation: {} polygons, {:.0f} m2 in total, in {:.0f} s'.format(
        len(polygons), sum(p.area for p in polygons), time.perf_counter() - t0))

    polygons = straighten(polygons, args.simplify)
    polygons = [p for p in polygons if p.area >= args.min_area]
    if args.buildings:
        buildings = [b for b in read_geojson(args.buildings, crs) if b.intersects(box(*image_bounds(arr, transform)))]
        polygons  = [p for p, keep in zip(polygons, on_buildings(polygons, buildings)) if keep]
    print('kept after filters: {} polygons, {:.0f} m2'.format(len(polygons), sum(p.area for p in polygons)))

    write_geojson(os.path.join(args.out, 'arrays_{}.geojson'.format(name)), polygons,
                  [{'area_m2': round(p.area, 1)} for p in polygons], crs)
    patch_boxes = [box(*(transform * (x, y + PATCH)), *(transform * (x + PATCH, y))) for x, y in pos_offsets]
    write_geojson(os.path.join(args.out, 'patches_{}.geojson'.format(name)), patch_boxes,
                  [{'score': round(p, 3), 'has_mask': bool(m.any())} for (_, p), m in zip(positives, masks)], crs)
    write_preview(os.path.join(args.out, 'preview_{}.jpg'.format(name)), arr, positives, masks)


if __name__ == '__main__':
    main()
