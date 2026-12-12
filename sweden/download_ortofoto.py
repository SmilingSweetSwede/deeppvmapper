# -*- coding: utf-8 -*-

"""
Download Lantmäteriet orthophoto tiles (Ortofoto Nedladdning, STAC API).

The catalogue is public, the image files need a Geotorget system account.
Credentials are read from a file holding one line, `user:password`
(default ~/.lm-credentials), never from the command line.

Example (WGS84 bbox: west south east north):
    python3 sweden/download_ortofoto.py --bbox 17.93 59.315 17.99 59.345 \
        --year 2025 --out ~/pv-data/ortofoto --max-tiles 1

Without --year, the most recent orthophoto of every tile is taken.

Standard library only. Imagery licence: CC-BY-4.0, (c) Lantmäteriet.
"""

import argparse
import base64
import json
import os
import shutil
import sys
import urllib.parse
import urllib.request

STAC = 'https://api.lantmateriet.se/stac-bild/v1'
UA   = 'deeppvmapper-sweden'


def search(bbox, year, max_resolution):
    """
    Items intersecting bbox, finest resolution first: those of a flight year,
    or without a year the most recent one of every tile.
    """
    span = (year, year) if year else (2006, 2100)
    query = urllib.parse.urlencode({
        'limit': 500,
        'bbox': ','.join(str(v) for v in bbox),
        'datetime': '{}-01-01T00:00:00Z/{}-12-31T23:59:59Z'.format(*span),
    })
    request = urllib.request.Request('{}/search?{}'.format(STAC, query), headers={'User-Agent': UA})
    with urllib.request.urlopen(request, timeout=60) as response:
        items = json.load(response)['features']
    items = [i for i in items if i['properties'].get('upplosning', 9) <= max_resolution]
    if not year:
        newest = {}
        for item in sorted(items, key=lambda i: i['properties']['datetime']):
            newest[tuple(item['properties'].get('proj:bbox') or item['bbox'])] = item
        items = list(newest.values())
    return sorted(items, key=lambda i: (i['properties']['upplosning'], i['id']))


def download(url, path, credentials):
    if os.path.isfile(path):
        print('  already there: {}'.format(path))
        return
    token = base64.b64encode(credentials.encode()).decode()
    request = urllib.request.Request(url, headers={'User-Agent': UA, 'Authorization': 'Basic ' + token})
    partial = path + '.part'
    with urllib.request.urlopen(request, timeout=120) as response, open(partial, 'wb') as f:
        shutil.copyfileobj(response, f, 1 << 20)
    os.replace(partial, path)
    print('  {} ({:.0f} MB)'.format(path, os.path.getsize(path) / 1e6))


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--bbox', nargs=4, type=float, required=True, metavar=('W', 'S', 'E', 'N'))
    parser.add_argument('--year', type=int, help='flight year (default: the most recent of every tile)')
    parser.add_argument('--out', required=True, help='output folder')
    parser.add_argument('--max-resolution', type=float, default=0.25, help='metres per pixel (default 0.25)')
    parser.add_argument('--max-tiles', type=int, default=None)
    parser.add_argument('--tile', action='append', help='only this item id (repeatable)')
    parser.add_argument('--credentials', default='~/.lm-credentials')
    parser.add_argument('--list', action='store_true', help='list the tiles, download nothing')
    args = parser.parse_args()

    items = search(args.bbox, args.year, args.max_resolution)
    if args.tile:
        items = [i for i in items if i['id'] in args.tile]
    if args.max_tiles:
        items = items[:args.max_tiles]
    if not items:
        sys.exit('No tile for this bbox / year / resolution.')

    for item in items:
        p = item['properties']
        print('{}  {}  {} m  {}'.format(item['id'], p['datetime'][:10], p['upplosning'], item['collection']))
    if args.list:
        return

    with open(os.path.expanduser(args.credentials)) as f:
        credentials = f.read().strip()
    out = os.path.expanduser(args.out)
    os.makedirs(out, exist_ok=True)
    for item in items:
        download(item['assets']['data']['href'], os.path.join(out, item['id'] + '.tif'), credentials)


if __name__ == '__main__':
    main()
