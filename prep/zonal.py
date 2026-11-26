#!/opt/anaconda3/bin/python3
"""Step 3: what the terrain is like inside the mapped landslides, and what it
is like everywhere they could have been mapped.

    prep/zonal.py [site]

Writes data/<site>/zonal/:
  distributions.json  for every continuous layer of the stack, one set of bins
                      and the cell counts in them for: the reference terrain
                      (land inside the study area), all scars, the scars of
                      each age interval, and the deposits. A frequency ratio
                      is (scar share of a bin) / (terrain share of that bin).
  scars.json, .csv    one row per scar: area, heights, and p10 / p50 / p90 /
                      mean of every layer over its cells (aspect: circular
                      mean and resultant length), plus the same medians over
                      its HEAD, the highest fifth of its cells, where a
                      shallow failure starts.
  deposits.json, .csv the same per deposit.

A cell belongs to a polygon when its centre is inside; a polygon too small to
hold a centre takes every cell it touches. Each polygon is rasterised alone,
so overlapping scars each keep all their cells.
"""
import csv
import json
import sys

import fiona
import numpy as np
from rasterio.features import rasterize
from rasterio.windows import Window, from_bounds, transform as win_transform
from shapely.geometry import shape

from common import load_site, read_grid

NBINS = 60
HEAD_FRACTION = 0.2


def edges_for(layer):
    lo, hi = layer.get('display') or (layer['percentiles']['p1'], layer['percentiles']['p99'])
    if layer['kind'] == 'log':
        return np.geomspace(lo, hi, NBINS + 1)
    if layer['kind'] == 'circular':
        return np.linspace(0, 360, 37)
    return np.linspace(lo, hi, NBINS + 1)


def hist(values, edges):
    """Counts per bin; values beyond the ends go in the end bins, so every
    finite cell is counted somewhere."""
    v = values[np.isfinite(values)]
    return np.histogram(np.clip(v, edges[0], np.nextafter(edges[-1], edges[0])), edges)[0]


def circ(deg):
    r = np.radians(deg[np.isfinite(deg)])
    if not r.size:
        return None, None
    s, c = np.sin(r).mean(), np.cos(r).mean()
    return round(float(np.degrees(np.arctan2(s, c)) % 360), 1), round(float(np.hypot(s, c)), 3)


def summarise(vals, layer, prefix):
    """One layer's numbers for one set of cells."""
    out = {}
    if layer['kind'] == 'circular':
        out[f'{prefix}_dir'], out[f'{prefix}_R'] = circ(vals)
        return out
    v = vals[np.isfinite(vals)]
    if not v.size:
        return {f'{prefix}_{k}': None for k in ('p10', 'p50', 'p90', 'mean')}
    q = np.percentile(v, [10, 50, 90])
    sig = lambda x: float(f'{x:.4g}')
    out.update({f'{prefix}_p10': sig(q[0]), f'{prefix}_p50': sig(q[1]), f'{prefix}_p90': sig(q[2]),
                f'{prefix}_mean': sig(v.mean())})
    return out


def per_feature(site, lname, grids, layers, surface):
    rows = []
    H, W = site['shape']
    with fiona.open(site['dir'] / 'inventory' / 'inventory.gpkg', layer=lname) as src:
        for f in src:
            g = shape(f['geometry'])
            w = from_bounds(*g.bounds, transform=site['transform']).round_offsets().round_lengths()
            c0, r0 = max(0, int(w.col_off) - 1), max(0, int(w.row_off) - 1)
            c1, r1 = min(W, int(w.col_off + w.width) + 2), min(H, int(w.row_off + w.height) + 2)
            win = Window(c0, r0, c1 - c0, r1 - r0)
            t = win_transform(win, site['transform'])
            m = rasterize([f['geometry']], out_shape=(r1 - r0, c1 - c0), transform=t, dtype='uint8').astype(bool)
            touched = False
            if not m.any():
                m = rasterize([f['geometry']], out_shape=(r1 - r0, c1 - c0), transform=t, dtype='uint8',
                              all_touched=True).astype(bool)
                touched = True
            sl = (slice(r0, r1), slice(c0, c1))
            z = surface[sl][m]
            row = dict(f['properties'])
            cx, cy = g.representative_point().coords[0]
            row.update(x=round(cx, 1), y=round(cy, 1), cells=int(m.sum()), all_touched=touched,
                       z_min=round(float(np.nanmin(z)), 1), z_max=round(float(np.nanmax(z)), 1))
            row['height_m'] = round(row['z_max'] - row['z_min'], 1)
            head = z >= np.nanquantile(z, 1 - HEAD_FRACTION)
            for L in layers:
                vals = grids[L['name']][sl][m]
                row.update(summarise(vals, L, L['name']))
                hs = summarise(vals[head], L, 'head_' + L['name'])
                row.update({k: v for k, v in hs.items() if k.endswith(('_p50', '_dir'))})
            rows.append(row)
    return rows


def union_mask(site, lname, where=None):
    with fiona.open(site['dir'] / 'inventory' / 'inventory.gpkg', layer=lname) as src:
        geoms = [f['geometry'] for f in src if where is None or where(f['properties'])]
    if not geoms:
        return np.zeros(site['shape'], bool)
    return rasterize(geoms, out_shape=site['shape'], transform=site['transform'], dtype='uint8').astype(bool)


def main(name='homer'):
    site = load_site(name)
    stack = json.loads((site['grid'] / 'stack.json').read_text())
    layers = [L for L in stack['layers'] if L['kind'] != 'class' and L['name'] != 'bed']
    out = site['dir'] / 'zonal'
    out.mkdir(exist_ok=True)
    # Everything here is about the study area, which may be a small part of the site window: work on the
    # block of the grid that holds it, so a large window does not mean every layer whole in memory.
    study = read_grid(site, 'study') == 1
    rws, cls = np.nonzero(study.any(1))[0], np.nonzero(study.any(0))[0]
    r0, r1, c0, c1 = rws[0], rws[-1] + 1, cls[0], cls[-1] + 1
    for lname in ('scars', 'deposits'):                # a mapped polygon may lie outside the study area: keep it in the block
        with fiona.open(site['dir'] / 'inventory' / 'inventory.gpkg', layer=lname) as src:
            w = from_bounds(*src.bounds, transform=site['transform'])
        r0, r1 = min(r0, int(w.row_off)), max(r1, int(w.row_off + w.height) + 1)
        c0, c1 = min(c0, int(w.col_off)), max(c1, int(w.col_off + w.width) + 1)
    r0, c0 = max(0, r0 - 8), max(0, c0 - 8)
    r1, c1 = min(site['shape'][0], r1 + 8), min(site['shape'][1], c1 + 8)
    blk = (slice(r0, r1), slice(c0, c1))
    full = site
    site = dict(site, shape=study[blk].shape, transform=win_transform(Window(c0, r0, c1 - c0, r1 - r0), site['transform']))

    def read_block(_site, lname):                      # the same block of any layer
        import rasterio
        with rasterio.open(full['grid'] / f'{lname}.tif') as r:
            g = r.read(1, window=Window(c0, r0, site['shape'][1], site['shape'][0]))
            if g.dtype.kind == 'f':
                g[g == r.nodata] = np.nan
            return g
    grids = {L['name']: read_block(site, L['name']) for L in layers}
    surface = grids['surface']
    ref = study[blk] & (read_block(site, 'cover') == 1)
    del study
    cell2 = site['cell_m'] ** 2

    with fiona.open(site['dir'] / 'inventory' / 'inventory.gpkg', layer='scars') as src:
        ages = sorted({f['properties']['age'] for f in src}, key=lambda a: (a != 'pre1952', a))
    groups = {'terrain': ref, 'scars': union_mask(site, 'scars') & ref,
              'deposits': union_mask(site, 'deposits') & ref}
    for a in ages:
        groups[f'scars:{a}'] = union_mask(site, 'scars', lambda p, a=a: p['age'] == a) & ref
    dist = {'site': site['id'], 'dem': site['dem']['id'],
            'reference': 'land inside the study area (grid layers cover == 1 and study == 1)',
            'groups': {k: {'cells': int(m.sum()), 'km2': round(float(m.sum()) * cell2 / 1e6, 4)}
                       for k, m in groups.items()},
            'layers': {}}
    for L in layers:
        e = edges_for(L)
        dist['layers'][L['name']] = {
            'label': L['label'], 'units': L['units'], 'kind': L['kind'],
            'edges': [float(f'{x:.6g}') for x in e],
            'counts': {k: hist(grids[L['name']][m], e).tolist() for k, m in groups.items()}}
    (out / 'distributions.json').write_text(json.dumps(dist, separators=(',', ':')))
    for k, v in dist['groups'].items():
        print(f'  {k}: {v["km2"]} km2')

    for lname in ('scars', 'deposits'):
        rows = per_feature(site, lname, grids, layers, surface)
        (out / f'{lname}.json').write_text(json.dumps(rows, separators=(',', ':')))
        keys = list(rows[0])
        with open(out / f'{lname}.csv', 'w', newline='') as fh:
            w = csv.DictWriter(fh, keys)
            w.writeheader()
            w.writerows(rows)
        print(f'  {lname}: {len(rows)} rows, {len(keys)} columns, '
              f'{sum(r["all_touched"] for r in rows)} too small to hold a cell centre')


if __name__ == '__main__':
    main(*sys.argv[1:])
