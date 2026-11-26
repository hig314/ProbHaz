#!/opt/anaconda3/bin/python3
"""Step 2: geomorphic statistics of the surface, every one on the site lattice.

    prep/terrain_stats.py [site] [form|flow|all]

All are read from `surface` (ground, with inland water at its surface) on the
native 2 m UTM grid. They are computed over the whole window, sea bed
included; `cover` says which cells are land.

FORM (numpy; a least-squares surface fitted to every cell's square window)
  slope_<L>m   steepest gradient of the PLANE fitted to the L x L m window,
               degrees. L = 6 m is the 3 x 3 neighbourhood, the usual "slope";
               larger L is the slope of the hillside a failure sits on rather
               than of its own scarp.
  aspect_<L>m  direction that plane faces (downslope), degrees clockwise from
               north.
  curv_prof_<L>m, curv_tan_<L>m
               curvature of the QUADRIC fitted to the window (Evans 1980),
               1/m. Profile: along the slope line (positive = convex, the
               slope steepens downhill). Tangential: across the slope
               (positive = nose, flow spreads; negative = hollow, flow
               gathers). Zevenbergen & Thorne's sign is the opposite.
  rough_<L>m   standard deviation of height about the fitted plane, m.
  relief_<W>m  highest minus lowest cell in the W x W m window, m.

FLOW (WhiteboxTools; the sea is outside the model, lakes are level surfaces)
  sca          specific contributing area by D-infinity (Tarboton 1997), m:
               upslope area per unit contour width.
  twi          ln(sca / tan slope_6m).
  hab          height above base level, m: the drop along the D8 flow path to
               the first stream cell or the shore. Streams are cells draining
               more than stats.stream_area_m2.
  dist_base    length of that path, m.
Depressions are breached (least cost, up to 100 m) and what is left is filled,
so that road fills with a culvert do not pond the model.
"""
import sys
import time

import numpy as np
from scipy import ndimage

from common import NODATA, load_site, read_grid, write_grid


def sums(z, k):
    """S[a, b] = sum over the (2k+1)^2 window of u^a v^b z, u across columns,
    v down rows, in cells; for the powers a quadric fit needs."""
    u = np.arange(-k, k + 1, dtype='float64')
    c = lambda a, w, axis: ndimage.correlate1d(a, w, axis=axis, mode='nearest')
    x0, x1, x2 = (c(z, u ** p, 1) for p in (0, 1, 2))
    return {(0, 0): c(x0, u ** 0, 0), (1, 0): c(x1, u ** 0, 0), (0, 1): c(x0, u, 0),
            (2, 0): c(x2, u ** 0, 0), (0, 2): c(x0, u ** 2, 0), (1, 1): c(x1, u, 0)}


def fit(z, k, cell):
    """First and second derivatives of the least-squares quadric over the
    window, in map axes (x east, y north), per metre."""
    n = 2 * k + 1
    u = np.arange(-k, k + 1, dtype='float64')
    m2, m4 = (u ** 2).sum(), (u ** 4).sum()
    S = sums(z, k)
    gu, gv = S[1, 0] / (n * m2), S[0, 1] / (n * m2)
    # normal equations for a u^2 + b v^2 + f (the other terms separate out)
    M = np.array([[n * m2, n * m2, n * n], [n * m4, m2 * m2, n * m2], [m2 * m2, n * m4, n * m2]])
    Mi = np.linalg.inv(M)
    a = Mi[0, 0] * S[0, 0] + Mi[0, 1] * S[2, 0] + Mi[0, 2] * S[0, 2]
    b = Mi[1, 0] * S[0, 0] + Mi[1, 1] * S[2, 0] + Mi[1, 2] * S[0, 2]
    cuv = S[1, 1] / (m2 * m2)
    # rows run south: y = -v
    return dict(zx=gu / cell, zy=-gv / cell, zxx=2 * a / cell ** 2, zyy=2 * b / cell ** 2,
                zxy=-cuv / cell ** 2, mean=S[0, 0] / (n * n), gu=gu, gv=gv, var_u=m2 / n)


def form(site):
    cell = site['cell_m']
    st = site['stats']
    surf = read_grid(site, 'surface')
    void = np.isnan(surf)
    if void.any():      # isolated empty cells: nearest value for the fits, emptied again on writing
        idx = ndimage.distance_transform_edt(void, return_distances=False, return_indices=True)
        surf = surf[tuple(idx)]
    z = surf.astype('float64')
    out = lambda a: np.where(void, np.nan, a).astype('float32')

    for L in st['scales_m']:
        t0 = time.time()
        k = max(1, round(L / cell) // 2)
        Lm = round((2 * k + 1) * cell)
        f = fit(z, k, cell)
        zx, zy = f['zx'], f['zy']
        p = zx * zx + zy * zy
        win = f'the {2 * k + 1} x {2 * k + 1} cell ({Lm} m) window'
        write_grid(site, f'slope_{Lm}m', out(np.degrees(np.arctan(np.sqrt(p)))), ramp='slope',
                   label=f'Slope, {Lm} m', units='degrees', display=[0, 60],
                   method=f'Steepest gradient of the least-squares plane through {win}.')
        if Lm == st['curvature_scale_m']:
            write_grid(site, f'aspect_{Lm}m', out(np.degrees(np.arctan2(-zx, -zy)) % 360),
                       label=f'Aspect, {Lm} m', units='degrees from north', kind='circular', display=[0, 360],
                       method=f'Downslope direction of the least-squares plane through {win}.')
            q = 1 + p
            e = 1e-12
            prof = -(f['zxx'] * zx * zx + 2 * f['zxy'] * zx * zy + f['zyy'] * zy * zy) / ((p + e) * q ** 1.5)
            tan = -(f['zxx'] * zy * zy - 2 * f['zxy'] * zx * zy + f['zyy'] * zx * zx) / ((p + e) * np.sqrt(q))
            ev = f'Least-squares quadric through {win} (Evans 1980). '
            write_grid(site, f'curv_prof_{Lm}m', out(prof), label=f'Profile curvature, {Lm} m', units='1/m',
                       kind='diverging', display=[-0.05, 0.05],
                       method=ev + 'Curvature of the slope line; positive = convex (steepening downhill).')
            write_grid(site, f'curv_tan_{Lm}m', out(tan), label=f'Tangential curvature, {Lm} m', units='1/m',
                       kind='diverging', display=[-0.05, 0.05],
                       method=ev + 'Curvature across the slope; positive = nose, negative = hollow.')
            del prof, tan
            n = 2 * k + 1
            zz = z - z.mean()           # keeps the squares small; a window's variance does not care
            var = ndimage.uniform_filter(zz * zz, n, mode='nearest') - ndimage.uniform_filter(zz, n, mode='nearest') ** 2
            resid = var - (f['gu'] ** 2 + f['gv'] ** 2) * f['var_u']
            write_grid(site, f'rough_{Lm}m', out(np.sqrt(np.maximum(resid, 0))), label=f'Roughness, {Lm} m',
                       units='m', display=[0, 1],
                       method=f'Standard deviation of height about the least-squares plane through {win}.')
            del zz, var, resid
        print(f'    ({time.time() - t0:.0f} s)')
        del f, zx, zy, p

    W = st['relief_window_m']
    n = round(W / cell) | 1
    rel = ndimage.maximum_filter(surf, n, mode='nearest') - ndimage.minimum_filter(surf, n, mode='nearest')
    write_grid(site, f'relief_{W}m', out(rel), label=f'Local relief, {W} m', units='m', display=[0, 60],
               method=f'Highest minus lowest cell in the {n} x {n} cell window.')


def flow(site):
    import rasterio
    import whitebox
    cell = site['cell_m']
    st = site['stats']
    work = site['dir'] / 'work'
    work.mkdir(exist_ok=True)
    surf = read_grid(site, 'surface')
    cover = read_grid(site, 'cover')
    sea = (cover == 3) | (cover == 4) | (cover == 0)
    prof = dict(driver='GTiff', height=surf.shape[0], width=surf.shape[1], count=1, dtype='float32',
                crs=site['crs'], transform=site['transform'], nodata=NODATA)

    def put(name, a):
        with rasterio.open(work / name, 'w', **prof) as w:
            w.write(np.where(np.isfinite(a), a, NODATA).astype('float32'), 1)
        return str(work / name)

    def get(name):
        with rasterio.open(work / name) as r:
            a = r.read(1).astype('float32')
            a[a == r.nodata] = np.nan
            return a

    put('hydro.tif', np.where(sea, np.nan, surf))
    wbt = whitebox.WhiteboxTools()
    wbt.set_verbose_mode(False)
    wbt.set_working_dir(str(work))

    def run(label, fn, *a, **k):
        t0 = time.time()
        rc = fn(*a, **k)
        print(f'  {label}: {time.time() - t0:.0f} s')
        if rc not in (0, None):
            sys.exit(f'whitebox {label} failed ({rc})')

    run('breach', wbt.breach_depressions_least_cost, 'hydro.tif', 'breached.tif',
        dist=round(100 / cell), fill=True)
    run('dinf', wbt.d_inf_flow_accumulation, 'breached.tif', 'sca.tif', out_type='Specific Contributing Area')
    run('d8 pointer', wbt.d8_pointer, 'breached.tif', 'd8.tif')
    run('d8 area', wbt.d8_flow_accumulation, 'd8.tif', 'd8area.tif', out_type='catchment area', pntr=True)

    sca = get('sca.tif')
    write_grid(site, 'sca', sca, label='Specific contributing area', units='m', kind='log', display=[2, 2000],
               method='D-infinity flow accumulation (Tarboton 1997) on the surface with depressions breached '
                      '(least cost, up to 100 m) then filled; upslope area per unit contour width. '
                      'The sea is outside the model; lakes are level surfaces.')
    tanb = np.tan(np.radians(read_grid(site, 'slope_6m')))
    write_grid(site, 'twi', np.log(sca / np.maximum(tanb, 1e-3)), label='Topographic wetness index',
               units='ln(m)', display=[2, 14],
               method='ln(sca / tan slope_6m), the slope floored at 0.001.')
    del sca, tanb

    # base level: streams, plus the land cells that touch the sea
    area = get('d8area.tif')
    stream = area >= st['stream_area_m2']
    shore = ndimage.binary_dilation(sea, structure=np.ones((3, 3))) & ~sea
    base = np.where(sea, np.nan, (stream | shore).astype('float32'))
    put('base.tif', base)
    run('height above base', wbt.elevation_above_stream, 'breached.tif', 'base.tif', 'hab.tif')
    run('distance to base', wbt.downslope_distance_to_stream, 'breached.tif', 'base.tif', 'dist.tif')
    how = (f'along the D8 flow path to the first stream cell (draining more than {st["stream_area_m2"]} m2) '
           'or the shore, on the breached surface.')
    write_grid(site, 'hab', get('hab.tif'), label='Height above base level', units='m', display=[0, 80],
               method='Drop ' + how)
    write_grid(site, 'dist_base', get('dist.tif'), label='Distance to base level', units='m', display=[0, 400],
               method='Length ' + how)


if __name__ == '__main__':
    args = sys.argv[1:]
    what = args.pop() if args and args[-1] in ('form', 'flow', 'all') else 'all'
    site = load_site(*args)
    if what in ('form', 'all'):
        form(site)
    if what in ('flow', 'all'):
        flow(site)
