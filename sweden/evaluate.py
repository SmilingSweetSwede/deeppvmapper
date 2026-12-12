# -*- coding: utf-8 -*-

"""
Compare detections with reference panels (e.g. OpenStreetMap) inside the
extent of the processed images.

    python sweden/evaluate.py --truth malmo_pv.geojson \
        --image tile.tif --detections out/arrays_tile.geojson

--image / --detections can be repeated (one pair per tile). A detection and a
reference panel match when they intersect, the reference grown by 1 m.

Recall is the share of reference panels that were found; the area scores
are the same in square metres, and do not depend on how detections are split
or merged. "Unmatched" counts
detections with no reference panel: false positives AND real panels missing
from the reference, so 1 - precision overstates the error when the reference
is incomplete.
"""

import argparse
import json

import rasterio
from pyproj import Transformer
from shapely.geometry import box, shape
from shapely.ops import transform as shp_transform
from shapely.ops import unary_union
from shapely.strtree import STRtree


def read(path, crs):
    from_wgs84 = Transformer.from_crs('EPSG:4326', crs, always_xy=True).transform
    with open(path) as f:
        features = json.load(f)['features']
    geometries = [shp_transform(from_wgs84, shape(f['geometry'])).buffer(0) for f in features]
    return [g for g in geometries if not g.is_empty]


def matched(items, others):
    """Number of items that intersect at least one of the others."""
    if not others:
        return 0
    tree = STRtree(others)
    return sum(any(item.intersects(others[i]) for i in tree.query(item)) for item in items)


def area_scores(truth, grown, detections):
    """
    (recall, precision) in square metres: share of the reference area that is
    detected, share of the detected area that lies on a grown reference panel.
    Unlike the counts, not affected by one detection covering several panels.
    """
    detected, reference, tolerant = unary_union(detections), unary_union(truth), unary_union(grown)
    recall    = reference.intersection(detected).area / max(reference.area, 1e-9)
    precision = detected.intersection(tolerant).area / max(detected.area, 1e-9)
    return recall, precision


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--truth', action='append', required=True,
                        help='WGS84 GeoJSON of reference panels (repeatable)')
    parser.add_argument('--not-pv', action='append',
                        help='WGS84 GeoJSON of reviewed false positives: counts the detections on them')
    parser.add_argument('--image', action='append', required=True)
    parser.add_argument('--detections', action='append', required=True)
    parser.add_argument('--min-area', type=float, default=0.0, help='ignore reference panels under this area (m2)')
    parser.add_argument('--buffer', type=float, default=1.0, help='tolerance around reference panels (m)')
    args = parser.parse_args()

    with rasterio.open(args.image[0]) as src:
        crs = src.crs
    extents = []
    for path in args.image:
        with rasterio.open(path) as src:
            extents.append(box(*src.bounds))
    extent = unary_union(extents)

    truth = [t for path in args.truth for t in read(path, crs)
             if t.area >= args.min_area and extent.contains(t.centroid)]
    grown = [t.buffer(args.buffer) for t in truth]
    detections = [d for path in args.detections for d in read(path, crs)]

    found   = matched(grown, detections)
    correct = matched(detections, grown)
    print('reference panels : {}'.format(len(truth)))
    print('detections       : {}'.format(len(detections)))
    print('recall           : {:.1%}  ({} of {} reference panels found)'.format(
        found / max(len(truth), 1), found, len(truth)))
    print('precision        : {:.1%}  ({} of {} detections on a reference panel)'.format(
        correct / max(len(detections), 1), correct, len(detections)))
    area_recall, area_precision = area_scores(truth, grown, detections)
    print('area recall      : {:.1%}  (reference m2 that is detected)'.format(area_recall))
    print('area precision   : {:.1%}  (detected m2 on a reference panel)'.format(area_precision))
    if args.not_pv:
        false = [f for path in args.not_pv for f in read(path, crs) if extent.contains(f.centroid)]
        print('known false      : {} of {} reviewed false positives detected again'.format(
            matched(false, detections), len(false)))
    print('unmatched        : {}  (false positives + panels missing from the reference)'.format(
        len(detections) - correct))


if __name__ == '__main__':
    main()
