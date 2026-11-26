#!/opt/anaconda3/bin/python3
"""The DGGS shallow-landslide factor of safety (RI 2024-3), reproduced, and
kept as a continuous number instead of three classes.

    model/dggs_fos.py [site]            write the layers, compare with DGGS's raster
    model/dggs_fos.py [site] --table    slope at each class threshold, per soil group

Their method (Salisbury 2024, after Burns and others 2012): an infinite-slope
factor of safety for a 5 ft soil column, saturated to the surface, with one
cohesion and one friction angle for every soil, and a unit weight that varies
by NRCS soil map unit (prep/soil.py builds that layer):

    FOS = c/(g t sin a) + tan(phi)/tan(a) - m gw tan(phi)/(g tan a)

So only TWO things vary over the map: slope and the soil's unit weight.
Every number is in sites/<site>/models/dggs_fos.json; nothing is fixed here.

`fos()` is a plain function of arrays (CLAUDE.md, design rule 4): it knows
nothing of files, so the Monte Carlo and the landscape-evolution loop can
call it on values they draw or surfaces they change.

Layers written to the grid stack:
  slope_dggs5m   the slope their method reads: surface averaged to 5 m, 3 x 3 slope
  soil_group     their table 1 group for each cell (when the soil map is there)
  fos_dggs       the factor of safety, continuous
  fos_dggs_class 1 moderate (1.25 to 1.5), 2 high (< 1.25): their two classes, from fos_dggs
"""
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'prep'))
from common import ROOT, load_site, read_grid, write_grid  # noqa: E402


def unit_weights(P, v):
    """The unit weight the equation uses for each soil group: the table's dry
    weight plus `gamma_offset`, except the groups the parameter file overrides."""
    over = P['soil']['unit_weight_overrides']['values']
    return {g['group']: float(over.get(str(g['group']), g['dry_unit_weight_lb_ft3'] + v['gamma_offset']))
            for g in P['soil']['groups']}


def fos(slope_deg, gamma, *, c, phi, gamma_w, t, m):
    """The report's equation. Arrays or numbers; consistent units."""
    a = np.radians(np.maximum(slope_deg, 0.05))        # flat ground: a very large FOS, not a division by zero
    tp = np.tan(np.radians(phi))
    return c / (gamma * t * np.sin(a)) + tp / np.tan(a) * (1 - m * gamma_w / gamma)


def load_params(site):
    P = json.loads((ROOT / 'sites' / site['id'] / 'models' / 'dggs_fos.json').read_text())
    v = {k: p['value'] for k, p in P['parameters'].items()}
    return P, v


def threshold_slopes(P, v):
    """For each soil group, the slope at which FOS crosses 1.5, 1.25 and 1.0."""
    a = np.arange(0.5, 89.5, 0.01)
    rows, gam = [], unit_weights(P, v)
    for g in P['soil']['groups']:
        gs = gam[g['group']]
        f = fos(a, gs, c=v['c'], phi=v['phi'], gamma_w=v['gamma_w'], t=v['t'], m=v['m'])
        cross = [float(a[np.argmax(f < x)]) if (f < x).any() else None for x in (1.5, 1.25, 1.0)]
        rows.append((g['group'], g['dry_unit_weight_lb_ft3'], round(gs, 1), *cross, g['series']))
    return rows


def slope_5m(site):
    """Their slope: the surface averaged onto a 5 m grid, the 3 x 3 (Horn)
    slope there, then each site cell takes the 5 m cell it falls in."""
    from rasterio.transform import from_origin
    from rasterio.warp import Resampling, reproject
    a = site['aoi']
    surf = read_grid(site, 'surface')
    W, H = round((a['xmax'] - a['xmin']) / 5), round((a['ymax'] - a['ymin']) / 5)
    t5 = from_origin(a['xmin'], a['ymax'], 5, 5)
    z = np.full((H, W), np.nan, 'float32')
    reproject(np.where(np.isfinite(surf), surf, -9999).astype('float32'), z, src_transform=site['transform'],
              src_crs=site['crs'], src_nodata=-9999, dst_transform=t5, dst_crs=site['crs'], dst_nodata=np.nan,
              resampling=Resampling.average)
    p = np.pad(z.astype('float64'), 1, mode='edge')
    dzdx = ((p[:-2, 2:] + 2 * p[1:-1, 2:] + p[2:, 2:]) - (p[:-2, :-2] + 2 * p[1:-1, :-2] + p[2:, :-2])) / 40
    dzdy = ((p[2:, :-2] + 2 * p[2:, 1:-1] + p[2:, 2:]) - (p[:-2, :-2] + 2 * p[:-2, 1:-1] + p[:-2, 2:])) / 40
    s5 = np.degrees(np.arctan(np.hypot(dzdx, dzdy))).astype('float32')
    out = np.full(site['shape'], np.nan, 'float32')
    reproject(np.where(np.isfinite(s5), s5, -9999), out, src_transform=t5, src_crs=site['crs'], src_nodata=-9999,
              dst_transform=site['transform'], dst_crs=site['crs'], dst_nodata=np.nan, resampling=Resampling.nearest)
    out[~np.isfinite(surf)] = np.nan
    return out


def classes(f):
    c = np.zeros(f.shape, 'uint8')
    c[(f >= 1.25) & (f <= 1.5)] = 1
    c[f < 1.25] = 2
    return c


def compare(mine, theirs, where, label):
    """How the cells of each of DGGS's classes are classed here."""
    names = ['low', 'moderate', 'high']
    n = np.zeros((3, 3), 'int64')
    for i in range(3):
        for j in range(3):
            n[i, j] = ((theirs == i) & (mine == j) & where).sum()
    print(f'  {label}: agreement {np.trace(n) / n.sum():.4f}; of their cells, the share classed the same here: '
          + ', '.join(f'{names[i]} {n[i, i] / max(1, n[i].sum()):.3f}' for i in range(3)))
    return n


def main(name='homer', *flags):
    site = load_site(name)
    P, v = load_params(site)
    kw = dict(c=v['c'], phi=v['phi'], gamma_w=v['gamma_w'], t=v['t'], m=v['m'])
    if '--table' in flags:
        print('group  dry  used  FOS=1.5  1.25   1.0   (slope, degrees)')
        for r in threshold_slopes(P, v):
            print(f'{r[0]:5d} {r[1]:4d} {r[2]:6.1f} ' + ' '.join(f'{x:6.1f}' if x else '     -' for x in r[3:6]) + f'   {r[6]}')
        return

    s5 = slope_5m(site)
    write_grid(site, 'slope_dggs5m', s5, label='Slope, 5 m grid (DGGS method)', units='degrees', display=[0, 60],
               ramp='slope', method=P['slope']['what'])

    gam = unit_weights(P, v)
    default = P['soil']['default_group']
    if (site['grid'] / 'soil_group.tif').exists():
        grp = read_grid(site, 'soil_group')
        gcell = np.full(site['shape'], gam[default], 'float32')
        for g, w in gam.items():
            gcell[grp == g] = w
        land = read_grid(site, 'cover') == 1
        soil_note = (f"Unit weight by NRCS soil map unit (the report's table 1 groups; layer soil_group). "
                     f"Cells with no group ({(land & (grp == 0)).sum() * site['cell_m'] ** 2 / 1e6:.1f} km2 of the land in the "
                     f"window) use group {default}.")
    else:
        gcell = np.full(site['shape'], gam[default], 'float32')
        soil_note = f"NO SOIL MAP: every cell uses group {default} ({gam[default]} lb/ft3)."
    print('  ' + soil_note)
    f = fos(s5, gcell, **kw).astype('float32')
    f[~np.isfinite(s5)] = np.nan
    vals = ', '.join(f"{k} = {p['value']} {p['units']}" for k, p in P['parameters'].items())
    write_grid(site, 'fos_dggs', np.minimum(f, 99), label='Factor of safety (DGGS method)', units='FOS',
               display=[0.75, 2.0], kind='continuous', ramp='safety',
               method=f"{P['equation']}. {vals}. {soil_note} Slope: slope_dggs5m. Source: {P['source']}")
    mine = classes(f)
    write_grid(site, 'fos_dggs_class', mine, label='Susceptibility classes (DGGS method, reproduced)', units='class',
               kind='class', classes={'1': 'moderate (FOS 1.25-1.5)', '2': 'high (FOS < 1.25)'},
               method='fos_dggs cut at the report\'s thresholds.')

    theirs = read_grid(site, 'dggs_fos')
    where = (read_grid(site, 'study') == 1) & (read_grid(site, 'cover') == 1)
    compare(mine, theirs, where, 'against the DGGS raster, slope on the 5 m grid')
    for alt in ('slope_6m', 'slope_14m', 'slope_30m'):
        fa = fos(read_grid(site, alt), gcell, **kw)
        compare(classes(fa), theirs, where, f'  same with {alt}')


if __name__ == '__main__':
    main(*(sys.argv[1:] or ['homer']))
