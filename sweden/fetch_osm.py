# -*- coding: utf-8 -*-

"""
Download OpenStreetMap solar panels and buildings for a bounding box
(Overpass API) as GeoJSON polygons in WGS84.

    python3 sweden/fetch_osm.py --bbox 12.93 55.535 13.11 55.625 --out ~/pv-data/osm/malmo

Writes {out}_pv.geojson (generator:source=solar) and {out}_buildings.geojson.
Standard library only. Data (c) OpenStreetMap contributors, ODbL.
"""

import argparse
import json
import os
import time
import urllib.parse
import urllib.request

SERVERS = ('https://overpass-api.de/api/interpreter',
           'https://overpass.private.coffee/api/interpreter',
           'https://overpass.kumi.systems/api/interpreter')


def overpass(query, attempts=6):
    data = urllib.parse.urlencode({'data': query}).encode()
    for attempt in range(attempts):
        url = SERVERS[attempt % len(SERVERS)]
        try:
            request = urllib.request.Request(url, data=data, headers={'User-Agent': 'deeppvmapper-sweden'})
            with urllib.request.urlopen(request, timeout=600) as response:
                return json.load(response)['elements']
        except Exception as e:   # busy server, timeout, HTML error page
            print('  {}: {}, retrying'.format(url, e))
            time.sleep(10 * (attempt + 1))
    raise RuntimeError('Overpass query failed on every server')


def ring(geometry):
    return [[p['lon'], p['lat']] for p in geometry]


def polygons(element):
    """Closed ways and the outer rings of multipolygon relations."""
    if element['type'] == 'way':
        rings = [ring(element.get('geometry', []))]
    else:
        rings = [ring(m['geometry']) for m in element.get('members', [])
                 if m.get('role') == 'outer' and 'geometry' in m]
    return [r for r in rings if len(r) >= 4 and r[0] == r[-1]]


def write(path, elements, keys):
    features = []
    for e in elements:
        tags = e.get('tags', {})
        properties = {'osm_id': '{}/{}'.format(e['type'], e['id'])}
        properties.update({k: tags[k] for k in keys if k in tags})
        features += [{'type': 'Feature', 'properties': properties,
                      'geometry': {'type': 'Polygon', 'coordinates': [r]}} for r in polygons(e)]
    with open(path, 'w') as f:
        json.dump({'type': 'FeatureCollection', 'features': features}, f)
    print('{}: {} polygons'.format(path, len(features)))


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--bbox', nargs=4, type=float, required=True, metavar=('W', 'S', 'E', 'N'))
    parser.add_argument('--out', required=True, help='output path prefix')
    parser.add_argument('--pv-only', action='store_true', help='skip the buildings')
    args = parser.parse_args()

    w, s, e, n = args.bbox
    area = '({},{},{},{})'.format(s, w, n, e)
    out = os.path.expanduser(args.out)
    os.makedirs(os.path.dirname(out) or '.', exist_ok=True)

    pv = overpass('[out:json][timeout:300];(way["generator:source"="solar"]{0};'
                  'relation["generator:source"="solar"]{0};);out geom;'.format(area))
    write(out + '_pv.geojson', pv, ('location', 'generator:output:electricity', 'start_date'))
    if args.pv_only:
        return
    buildings = overpass('[out:json][timeout:600];(way["building"]{0};'
                         'relation["building"]{0};);out geom;'.format(area))
    write(out + '_buildings.geojson', buildings, ('building',))


if __name__ == '__main__':
    main()
