#!/opt/anaconda3/bin/python3
"""Step 4: the grid stack as VALUE tiles for the viewer.

    prep/tiles.py [site] [layer ...]

One PMTiles archive per layer in data/<site>/tiles/, and tiles.json, the list
the viewer reads. A tile holds numbers, not colours: the viewer colours them
(so a ramp or its range is a slider, not a rebuild) and reads them back under
the cursor.

Encoding, 256 px PNG: n = R*65536 + G*256 + B, value = offset + n*scale,
alpha 0 = no value. A class layer stores its code as n. A `log` layer stores
log10 of the value (tiles.json says so) so that averaging into the zoomed-out
levels is a geometric mean.

Tiles are for display. Every zoom is resampled from the native values
themselves (mean below the native resolution, most common class for class
layers, nearest for directions), never from the encoded bytes of another
zoom: a mean taken over the three bytes is wrong at every carry.
"""
import io
import json
import math
import sys
from multiprocessing import Pool

import numpy as np
from PIL import Image
from pmtiles.tile import Compression, TileType, zxy_to_tileid
from pmtiles.writer import Writer
from rasterio.transform import from_origin
from rasterio.warp import Resampling, reproject, transform_bounds

from common import load_site, read_grid

MINZ, MAXZ, TS = 10, 15, 256
HALF = 20037508.342789244
SKIP = {'bed', 'study'}


def encode_params(layer, a):
    if layer['kind'] == 'class':
        return 0.0, 1.0
    # A step of about 1/2000 of the range the viewer opens with, rounded down to a power of ten:
    # finer steps only store noise, and noise does not compress (slope at 0.00001 degrees was 218 MB).
    lo, hi = layer.get('display') or (layer['percentiles']['p1'], layer['percentiles']['p99'])
    if layer['kind'] == 'log':
        lo, hi = math.log10(lo), math.log10(hi)
    scale = 10.0 ** math.floor(math.log10((hi - lo) / 2000))
    return math.floor(float(np.nanmin(a)) / scale) * scale, scale


def build(site, layer, out):
    name, kind = layer['name'], layer['kind']
    a = read_grid(site, name)
    if kind == 'class':
        src, nodata = a.astype('float32'), 0.0
    else:
        if kind == 'log':
            a = np.log10(np.maximum(a, 1e-6))
        src, nodata = np.where(np.isfinite(a), a, -9999.0).astype('float32'), -9999.0
    offset, scale = encode_params(layer, a)
    b = site['aoi']
    wx0, wy0, wx1, wy1 = transform_bounds(site['crs'], 'EPSG:3857', b['xmin'], b['ymin'], b['xmax'], b['ymax'],
                                          densify_pts=21)
    tiles = []
    for z in range(MINZ, MAXZ + 1):
        n = 2 ** z
        res = 2 * HALF / (n * TS)
        tx0, tx1 = int((wx0 + HALF) / (res * TS)), int((wx1 + HALF) / (res * TS))
        ty0, ty1 = int((HALF - wy1) / (res * TS)), int((HALF - wy0) / (res * TS))
        W, H = (tx1 - tx0 + 1) * TS, (ty1 - ty0 + 1) * TS
        dst = np.full((H, W), nodata, 'float32')
        if kind == 'class':
            how = Resampling.nearest if z == MAXZ else Resampling.mode
        elif kind == 'circular':
            how = Resampling.nearest
        else:
            how = Resampling.bilinear if z == MAXZ else Resampling.average
        reproject(src, dst, src_transform=site['transform'], src_crs=site['crs'], src_nodata=nodata,
                  dst_transform=from_origin(tx0 * res * TS - HALF, HALF - ty0 * res * TS, res, res),
                  dst_crs='EPSG:3857', dst_nodata=nodata, resampling=how)
        ok = dst != nodata
        code = np.where(ok, np.clip(np.rint((dst - offset) / scale), 0, 2 ** 24 - 1), 0).astype('uint32')
        rgba = np.dstack([(code >> 16) & 255, (code >> 8) & 255, code & 255, np.where(ok, 255, 0)]).astype('uint8')
        for ty in range(ty0, ty1 + 1):
            for tx in range(tx0, tx1 + 1):
                t = rgba[(ty - ty0) * TS:(ty - ty0 + 1) * TS, (tx - tx0) * TS:(tx - tx0 + 1) * TS]
                if not t[..., 3].any():
                    continue
                buf = io.BytesIO()
                Image.fromarray(t, 'RGBA').save(buf, 'PNG', compress_level=6)
                tiles.append((zxy_to_tileid(z, tx, ty), buf.getvalue()))
    tiles.sort()
    lon0, lat0, lon1, lat1 = transform_bounds(site['crs'], 'EPSG:4326', b['xmin'], b['ymin'], b['xmax'], b['ymax'],
                                              densify_pts=21)
    e7 = lambda v: int(round(v * 1e7))
    with open(out / f'{name}.pmtiles', 'wb') as f:
        w = Writer(f)
        for tid, data in tiles:
            w.write_tile(tid, data)
        w.finalize(dict(tile_type=TileType.PNG, tile_compression=Compression.NONE,
                        min_lon_e7=e7(lon0), min_lat_e7=e7(lat0), max_lon_e7=e7(lon1), max_lat_e7=e7(lat1),
                        center_zoom=12, center_lon_e7=e7((lon0 + lon1) / 2), center_lat_e7=e7((lat0 + lat1) / 2)),
                   {'name': f"{site['id']} {name}", 'description': layer['label'], 'offset': offset, 'scale': scale})
    size = (out / f'{name}.pmtiles').stat().st_size
    print(f'  {name}: {len(tiles)} tiles, {size / 1e6:.0f} MB')
    entry = {k: layer[k] for k in ('name', 'label', 'units', 'kind', 'method', 'display', 'classes', 'percentiles', 'ramp')
             if k in layer}
    entry.update(offset=offset, scale=scale, log10=kind == 'log', minzoom=MINZ, maxzoom=MAXZ,
                 pmtiles=f'{name}.pmtiles')
    return entry


def main(*args):
    args = list(args)
    site = load_site(args.pop(0) if args else 'homer')
    out = site['dir'] / 'tiles'
    out.mkdir(exist_ok=True)
    stack = json.loads((site['grid'] / 'stack.json').read_text())
    reg = out / 'tiles.json'
    done = {e['name']: e for e in json.loads(reg.read_text())['layers']} if reg.exists() else {}
    todo = [L for L in stack['layers'] if L['name'] not in SKIP and (not args or L['name'] in args)]
    # three at a time: on a large window each worker holds several GB at the deepest zoom
    with Pool(min(3, len(todo))) as pool:
        for entry in pool.starmap(build, [(site, L, out) for L in todo]):
            done[entry['name']] = entry
    order = [L['name'] for L in stack['layers']]
    b = site['aoi']
    bounds = transform_bounds(site['crs'], 'EPSG:4326', b['xmin'], b['ymin'], b['xmax'], b['ymax'], densify_pts=21)
    reg.write_text(json.dumps({'site': site['id'], 'title': site['title'], 'dem': site['dem'],
                               'tide_levels_navd88_m': site['tide_levels_navd88_m'],
                               'bounds': [round(v, 6) for v in bounds],
                               'inventory': {k: site['inventory'][k] for k in ('citation', 'url', 'licence')},
                               'layer_groups': site.get('layer_groups', []),
                               'layers': sorted(done.values(), key=lambda e: order.index(e['name']))}, indent=1))


if __name__ == '__main__':
    main(*sys.argv[1:])
