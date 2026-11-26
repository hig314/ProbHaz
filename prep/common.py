"""Shared by the prep scripts: the site description, machine-local paths, and
one way to read and write a raster on the site's lattice.

Every raster under data/<site>/grid/ shares one lattice (site.json: crs, aoi,
cell_m), so arrays from different files can be stacked by index. `write_grid`
also records the layer in grid/stack.json, which is the registry the viewer
and the later Monte Carlo code read.
"""
import json
import sys
from pathlib import Path

import numpy as np
import rasterio
from rasterio.transform import from_origin

ROOT = Path(__file__).resolve().parents[1]
NODATA = -9999.0


def load_site(site='homer'):
    s = json.loads((ROOT / 'sites' / site / 'site.json').read_text())
    a, c = s['aoi'], s['cell_m']
    s['shape'] = (round((a['ymax'] - a['ymin']) / c), round((a['xmax'] - a['xmin']) / c))
    s['transform'] = from_origin(a['xmin'], a['ymax'], c, c)
    s['dir'] = ROOT / 'data' / site
    s['grid'] = s['dir'] / 'grid'
    s['grid'].mkdir(parents=True, exist_ok=True)
    return s


def local_path(key):
    f = ROOT / 'local.json'
    if not f.exists():
        sys.exit('local.json is missing: copy local.example.json and fill it in')
    p = json.loads(f.read_text()).get(key)
    if not p or not Path(p).exists():
        sys.exit(f'local.json: "{key}" is not set or the file is not there ({p})')
    return p


def read_grid(site, name):
    """A float32 array with NaN for no data (or the stored integers for a
    class raster)."""
    with rasterio.open(site['grid'] / f'{name}.tif') as r:
        a = r.read(1)
        if a.dtype.kind == 'f':
            a[a == r.nodata] = np.nan
        return a


def write_grid(site, name, a, *, label, units, method, kind='continuous',
               classes=None, display=None, ramp=None):
    """Write one layer of the stack and register it. `display` is the
    [lo, hi] the viewer's ramp starts with; `classes` maps a class raster's
    codes to names; `ramp` names a viewer colour ramp other than the kind's own."""
    assert a.shape == site['shape'], (name, a.shape, site['shape'])
    isf = a.dtype.kind == 'f'
    prof = dict(driver='GTiff', height=a.shape[0], width=a.shape[1], count=1,
                dtype='float32' if isf else a.dtype.name, crs=site['crs'],
                transform=site['transform'], nodata=NODATA if isf else 0,
                tiled=True, blockxsize=512, blockysize=512, compress='deflate',
                predictor=3 if isf else 2, zlevel=6, BIGTIFF='IF_SAFER')
    out = np.where(np.isfinite(a), a, NODATA).astype('float32') if isf else a
    with rasterio.open(site['grid'] / f'{name}.tif', 'w', **prof) as w:
        w.write(out, 1)
    entry = dict(name=name, label=label, units=units, kind=kind, method=method)
    if isf:
        v = a[np.isfinite(a)]
        q = np.percentile(v[::max(1, v.size // 2_000_000)], [0, 1, 5, 25, 50, 75, 95, 99, 100])
        entry['percentiles'] = dict(zip(['p0', 'p1', 'p5', 'p25', 'p50', 'p75', 'p95', 'p99', 'p100'],
                                        [round(float(x), 5) for x in q]))
        entry['valid_fraction'] = round(v.size / a.size, 4)
    if classes:
        entry['classes'] = classes
    if display:
        entry['display'] = display
    if ramp:
        entry['ramp'] = ramp
    reg = site['grid'] / 'stack.json'
    stack = json.loads(reg.read_text()) if reg.exists() else {'site': site['id'], 'layers': []}
    stack['layers'] = [e for e in stack['layers'] if e['name'] != name] + [entry]
    stack.update(crs=site['crs'], cell_m=site['cell_m'], aoi=site['aoi'],
                 shape=list(site['shape']), dem=site['dem']['id'])
    reg.write_text(json.dumps(stack, indent=1))
    print(f'  wrote {name}: {label} [{units}]', entry.get('percentiles', ''))
