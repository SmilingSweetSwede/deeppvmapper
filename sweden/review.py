# -*- coding: utf-8 -*-

"""
Review detections one at a time ("panel / not a panel") in a browser.

1. Build a deck: one picture per detection that matches no reference panel.

    python sweden/review.py prepare --deck test --root ~/pv-data/review \
        --truth pv.geojson --image tile.tif --detections out/arrays_tile.geojson

   --image / --detections can be repeated. Detections are shuffled, so a
   partly reviewed deck is still a random sample.

2. Serve the decks (standard library only) and open http://host:port/

    python3 sweden/review.py serve --root ~/pv-data/review --bind 127.0.0.1 --port 8766

Answers are written to {root}/{deck}/labels.json as {id: 'pv' | 'not_pv' | 'unsure' | 'redraw'}.
'redraw' is a panel whose outline is wrong, left to be redrawn later ("Rita om" in the page).
Outlines redrawn by the reviewer go to drawings.json as {id: [ring, ...]}, a
ring being [[u, v], ...] in picture fractions (0-1, origin top left). With the
item's `bounds` (minx, miny, maxx, maxy in `crs`): x = minx + u * (maxx - minx),
y = maxy - v * (maxy - miny).

3. Export the answers as WGS84 GeoJSON for evaluate.py and finetune.py:

    python sweden/review.py export --deck test --root ~/pv-data/review --out ~/pv-data/review/test

   writes {out}_pv.geojson (the redrawn outline when there is one, else the
   detection), {out}_not_pv.geojson, {out}_unsure.geojson and {out}_redraw.geojson
   (panels still to redraw, with the detection's outline). --tile keeps
   only the items of some tiles (prefix match, repeatable).
"""

import argparse
import json
import os
import re

HERE = os.path.dirname(os.path.abspath(__file__))
LABELS = ('pv', 'not_pv', 'unsure', 'redraw')


# ---------------------------------------------------------------- prepare

def prepare(args):
    import random

    import cv2
    import numpy as np
    import rasterio
    from pyproj import Transformer
    from rasterio.windows import from_bounds
    from shapely.geometry import mapping
    from shapely.ops import transform as shp_transform
    from shapely.strtree import STRtree

    import zero_shot as zs

    deck = os.path.join(os.path.expanduser(args.root), args.deck)
    os.makedirs(os.path.join(deck, 'img'), exist_ok=True)
    items = []
    for image, detections in zip(args.image, args.detections):
        tile = os.path.splitext(os.path.basename(image))[0]
        with rasterio.open(image) as src:
            to_wgs84 = Transformer.from_crs(src.crs, 'EPSG:4326', always_xy=True).transform
            truth = [t.buffer(1.0) for t in zs.read_geojson(args.truth, src.crs)] if args.truth else []
            tree  = STRtree(truth) if truth else None
            for n, polygon in enumerate(zs.read_geojson(detections, src.crs)):
                polygon = (zs.straighten([polygon], args.simplify) or [polygon])[0]
                if tree is not None and any(polygon.intersects(truth[i]) for i in tree.query(polygon)):
                    continue
                minx, miny, maxx, maxy = polygon.bounds
                side = max(maxx - minx, maxy - miny) + 2 * args.margin
                side = max(side, args.min_side)
                cx, cy = (minx + maxx) / 2, (miny + maxy) / 2
                bounds = (cx - side / 2, cy - side / 2, cx + side / 2, cy + side / 2)
                pixels = src.read([1, 2, 3], window=from_bounds(*bounds, transform=src.transform),
                                  boundless=True, fill_value=0)
                plain = cv2.resize(np.ascontiguousarray(pixels.transpose(1, 2, 0)[:, :, ::-1]),
                                   (args.size, args.size), interpolation=cv2.INTER_CUBIC)
                scale = args.size / side
                parts = polygon.geoms if hasattr(polygon, 'geoms') else [polygon]
                rings = [np.array([((x - bounds[0]) * scale, (bounds[3] - y) * scale)
                                   for x, y in part.exterior.coords], np.int32) for part in parts]
                outlined = plain.copy()
                cv2.polylines(outlined, rings, True, (0, 0, 255), 2, cv2.LINE_AA)
                item = '{}_{}'.format(tile, n)
                cv2.imwrite(os.path.join(deck, 'img', item + '_a.jpg'), outlined, [cv2.IMWRITE_JPEG_QUALITY, 88])
                cv2.imwrite(os.path.join(deck, 'img', item + '_b.jpg'), plain, [cv2.IMWRITE_JPEG_QUALITY, 88])
                items.append({'id': item, 'tile': tile, 'area_m2': round(polygon.area, 1),
                              'side_m': round(side, 1), 'crs': str(src.crs),
                              'bounds': [round(v, 2) for v in bounds],
                              'geometry': mapping(shp_transform(to_wgs84, polygon))})
        print('{}: {} items so far'.format(tile, len(items)), flush=True)

    random.Random(args.seed).shuffle(items)
    with open(os.path.join(deck, 'items.json'), 'w') as f:
        json.dump(items, f)
    print('{}: {} items'.format(deck, len(items)))


# ----------------------------------------------------------------- export

def export(args):
    from pyproj import Transformer
    from shapely.geometry import Polygon, mapping, shape
    from shapely.ops import transform as shp_transform

    deck = os.path.join(os.path.expanduser(args.root), args.deck)

    def read(name):
        try:
            with open(os.path.join(deck, name)) as f:
                return json.load(f)
        except FileNotFoundError:
            return {}

    labels, drawings = read('labels.json'), read('drawings.json')
    features = {label: [] for label in LABELS}
    with open(os.path.join(deck, 'items.json')) as f:
        items = json.load(f)
    for item in items:
        label = labels.get(item['id'])
        if not label or (args.tile and not any(item['tile'].startswith(t) for t in args.tile)):
            continue
        geometries = [shape(item['geometry'])]
        if item['id'] in drawings:
            minx, miny, maxx, maxy = item['bounds']
            to_wgs84 = Transformer.from_crs(item['crs'], 'EPSG:4326', always_xy=True).transform
            rings = [[(minx + u * (maxx - minx), maxy - v * (maxy - miny)) for u, v in ring]
                     for ring in drawings[item['id']]]
            geometries = [shp_transform(to_wgs84, Polygon(ring).buffer(0)) for ring in rings]
        features[label] += [{'type': 'Feature', 'geometry': mapping(g),
                             'properties': {'id': item['id'], 'redrawn': item['id'] in drawings}}
                            for g in geometries if not g.is_empty]
    out = os.path.expanduser(args.out)
    for label, rows in features.items():
        with open('{}_{}.geojson'.format(out, label), 'w') as f:
            json.dump({'type': 'FeatureCollection', 'features': rows}, f)
        print('{}_{}.geojson: {} polygons'.format(out, label, len(rows)))


# ------------------------------------------------------------------ serve

def serve(args):
    from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer

    root = os.path.expanduser(args.root)

    def deck_dir(name):
        if not re.fullmatch(r'[A-Za-z0-9_-]+', name or ''):
            return None
        path = os.path.join(root, name)
        return path if os.path.isfile(os.path.join(path, 'items.json')) else None

    def read(path, name):
        try:
            with open(os.path.join(path, name)) as f:
                return json.load(f)
        except FileNotFoundError:
            return {}

    def read_labels(path):
        return read(path, 'labels.json')

    def write(path, name, value):
        partial = os.path.join(path, name + '.part')
        with open(partial, 'w') as f:
            json.dump(value, f)
        os.replace(partial, os.path.join(path, name))

    def valid_rings(rings):
        """[[[u, v], ...], ...] with u, v numbers in [0, 1], at least 3 points per ring."""
        try:
            return (isinstance(rings, list) and 0 < len(rings) <= 50 and
                    all(isinstance(ring, list) and 3 <= len(ring) <= 500 and
                        all(len(point) == 2 and all(0 <= float(v) <= 1 for v in point) for point in ring)
                        for ring in rings))
        except (TypeError, ValueError):
            return False

    class Handler(SimpleHTTPRequestHandler):
        def __init__(self, *a, **kw):
            super().__init__(*a, directory=root, **kw)

        def log_message(self, *a):
            pass

        def send_json(self, value, status=200):
            body = json.dumps(value).encode()
            self.send_response(status)
            self.send_header('Content-Type', 'application/json')
            self.send_header('Content-Length', str(len(body)))
            self.send_header('Cache-Control', 'no-store')
            self.end_headers()
            self.wfile.write(body)

        def do_GET(self):
            path, _, query = self.path.partition('?')
            if path == '/':
                with open(os.path.join(HERE, 'review.html'), 'rb') as f:
                    body = f.read()
                self.send_response(200)
                self.send_header('Content-Type', 'text/html; charset=utf-8')
                self.send_header('Content-Length', str(len(body)))
                self.end_headers()
                self.wfile.write(body)
            elif path == '/api/decks':
                decks = []
                for name in sorted(os.listdir(root)):
                    folder = deck_dir(name)
                    if folder:
                        with open(os.path.join(folder, 'items.json')) as f:
                            decks.append({'name': name, 'items': len(json.load(f)),
                                          'done': len(read_labels(folder))})
                self.send_json(decks)
            elif path == '/api/labels':
                folder = deck_dir(query.partition('deck=')[2])
                if not folder:
                    return self.send_json({}, 404)
                self.send_json({'labels': read_labels(folder), 'drawings': read(folder, 'drawings.json')})
            else:
                super().do_GET()

        def do_POST(self):
            if self.path != '/api/label':
                return self.send_json({'error': 'not found'}, 404)
            try:
                data = json.loads(self.rfile.read(int(self.headers.get('Content-Length', 0))))
                folder, item, label = deck_dir(data['deck']), str(data['id']), data['label']
            except (ValueError, KeyError, TypeError):
                return self.send_json({'error': 'bad request'}, 400)
            rings = data.get('polygons')
            if not folder or label not in LABELS + (None,) or (rings is not None and not valid_rings(rings)):
                return self.send_json({'error': 'bad request'}, 400)
            labels, drawings = read_labels(folder), read(folder, 'drawings.json')
            drawings.pop(item, None)
            if label is None:
                labels.pop(item, None)          # undo
            else:
                labels[item] = label
                if rings:
                    drawings[item] = rings
            write(folder, 'drawings.json', drawings)
            write(folder, 'labels.json', labels)
            self.send_json({'done': len(labels)})

    print('http://{}:{}/'.format(args.bind, args.port), flush=True)
    ThreadingHTTPServer((args.bind, args.port), Handler).serve_forever()


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    commands = parser.add_subparsers(dest='command', required=True)

    p = commands.add_parser('prepare')
    p.add_argument('--deck', required=True, help='deck name (letters, digits, - and _)')
    p.add_argument('--root', required=True, help='folder holding the decks')
    p.add_argument('--image', action='append', required=True)
    p.add_argument('--detections', action='append', required=True)
    p.add_argument('--truth', help='WGS84 GeoJSON of reference panels: detections on them are skipped')
    p.add_argument('--margin', type=float, default=12.0, help='context around the detection (m)')
    p.add_argument('--min-side', type=float, default=45.0, help='smallest picture side (m)')
    p.add_argument('--size', type=int, default=640, help='picture size (px)')
    p.add_argument('--simplify', type=float, default=0.5, help='straighten the outlines (m), 0 to keep them')
    p.add_argument('--seed', type=int, default=1)
    p.set_defaults(run=prepare)

    p = commands.add_parser('export')
    p.add_argument('--deck', required=True)
    p.add_argument('--root', required=True)
    p.add_argument('--out', required=True, help='output path prefix')
    p.add_argument('--tile', action='append', help='only items of tiles starting with this (repeatable)')
    p.set_defaults(run=export)

    p = commands.add_parser('serve')
    p.add_argument('--root', required=True)
    p.add_argument('--bind', default='127.0.0.1')
    p.add_argument('--port', type=int, default=8766)
    p.set_defaults(run=serve)

    args = parser.parse_args()
    args.run(args)


if __name__ == '__main__':
    main()
