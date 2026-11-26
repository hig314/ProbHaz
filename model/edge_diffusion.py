#!/opt/anaconda3/bin/python3
"""Sharp convex edges (ridge crests, canyon rims, bluff tops) read as a record
of diffusion: how far a slope break has been rounded.

    model/edge_diffusion.py --check     the method against synthetic edges of known rounding
    model/edge_diffusion.py [site]      map the statistic and its readings

WHAT IS MEASURED (no assumption about age in any of it)

Across a convex edge the slope dz/dx falls from Sa (the gentler, upper side)
to Sb (the steeper side). Along a profile drawn across the edge:

  dihedral the angle between the two sides in the plane perpendicular to the
           edge (so a plunging ridge is not over-counted); edges under
           `min_dihedral` are dropped. `dangle` is the same change in the
           vertical plane, atan(Sa) - atan(Sb): equal on a level edge.
           Everything read as diffusion below stays in the vertical plane,
           where the diffusion equation is written.
  dS       Sa - Sb, the same change as a gradient.
  width    how wide the band is over which the slope changes, as the
           standard deviation of a Gaussian step: half the distance between
           the points where 16 % and 84 % of the change has happened.
  asym     the upper half of that band over its lower half (50-16 over
           84-50, x increasing toward the steeper side). 1 = symmetric.
  peak     the largest curvature -d2z/dx2 in the band, 1/m.
  misfit   r.m.s. difference between the slopes and the smooth step with
           that centre and width, as a share of dS. Edges past `max_misfit`
           are dropped: the profile is compound or rough, not one break.

The grid blurs: a perfectly sharp corner on a 2 m grid measures a width near
`width_floor` (found by --check, not assumed). It is removed in quadrature
and an edge at the floor is reported AS the floor, i.e. "no older than".

HOW IT IS READ (each a named assumption in the parameter file)

  kt_width   linear diffusion of a corner made sharp at one moment (a
             failure took the rim): slope is an error function, the
             curvature band a Gaussian of variance 2*kappa*t.
             kappa*t = width^2 / 2, m2.
  kt_peak    the same model read from peak curvature instead:
             kappa*t = dS^2 / (4 pi peak^2). Agreement between the two is a
             test of the model, not a second measurement of the same thing.
  kt_nl      kt_width divided by (1 + b*s^2), s the mean gradient across the
             edge: transport that speeds up with slope (Andrews and Bucknam
             1987, b = 5) rounds faster, so the same width is younger.
  retreat_len  an edge that retreats steadily instead of being reset: the
             upper side decays exponentially over kappa/v (v = retreat rate)
             and the lower side stays sharp, so asym is near 2.2, not 1.
             retreat_len = (x84 - x16) / 1.658, m.

Age is kappa*t / kappa and retreat rate is kappa / retreat_len. kappa is NOT
calibrated here; the parameter file carries a nominal value only so the
legends can say what a number would mean.

`measure()` is a plain function of profile arrays (CLAUDE.md, design rule
4), so an evolution model can call it on a surface it is changing.
"""
import json
import sys
from pathlib import Path

import numpy as np
from scipy import ndimage
from scipy.special import erf

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'prep'))
from common import ROOT, load_site, read_grid, write_grid  # noqa: E402

EXP_1684 = float(np.log(0.84 / 0.16))      # x84 - x16 of an exponential, in decay lengths (1.658)


def crossing(F, x, q):
    """Where a non-decreasing F (rows = profiles) first reaches q, by linear
    interpolation between samples."""
    i = np.clip((F < q).sum(1), 1, F.shape[1] - 1)
    r = np.arange(F.shape[0])
    f0, f1 = F[r, i - 1], F[r, i]
    return x[i - 1] + (q - f0) / np.maximum(f1 - f0, 1e-9) * (x[i] - x[i - 1])


def measure(z, dx, *, side_n, band_frac, centre_m, plunge=None):
    """z: (n, m) heights along n profiles of m samples spaced dx, each drawn
    across an edge and centred on it, in the vertical plane.

    The rounded band is found first: outward from the sharpest curvature near
    the centre (within `centre_m`), as far as the curvature stays above
    `band_frac` of that peak. Each side's slope is then the mean of the
    `side_n` slopes just beyond the band, so a short slope with a gully at its
    foot is read on the slope and not across the gully.

    `plunge` = the slope of the surface along the edge at each crest. With it
    `dihedral` is the angle between the two sides in the plane perpendicular
    to the edge; `dangle` is the same change in the vertical plane.
    Returns a dict of arrays; x increases toward the steeper side."""
    z = np.asarray(z, 'float64')
    n = len(z)
    s = np.diff(z, axis=1) / dx                          # slope at the midpoints
    M = s.shape[1]
    xm = (np.arange(M) - (M - 1) / 2) * dx
    curv = -np.diff(s, axis=1) / dx                      # convex positive; curv[j] sits between slopes j and j+1
    K = M - 1
    xc = (xm[1:] + xm[:-1]) / 2
    cs = ndimage.uniform_filter1d(curv, 3, axis=1, mode='nearest')
    near = np.abs(xc) <= centre_m
    ipk = np.where(near, cs, -np.inf).argmax(1)
    r = np.arange(n)
    idx = np.arange(K)[None, :]
    out = cs <= band_frac * cs[r, ipk][:, None]
    right, left = out & (idx > ipk[:, None]), out & (idx < ipk[:, None])
    jr = np.where(right.any(1), right.argmax(1), K)              # first curvature past the band, steep side
    jl = np.where(left.any(1), K - 1 - left[:, ::-1].argmax(1), -1)
    closed = (jl >= 0) & (jr <= K - 1)                           # the band ends inside the profile on both sides
    c0 = np.concatenate([np.zeros((n, 1)), np.cumsum(s, 1)], 1)
    mean = lambda i0, i1: (c0[r, i1 + 1] - c0[r, i0]) / (i1 - i0 + 1)
    a1 = np.clip(jl + 1, 0, M - 1)
    a0 = np.clip(a1 - side_n + 1, 0, M - 1)
    b0 = np.clip(jr, 0, M - 1)
    b1 = np.clip(b0 + side_n - 1, 0, M - 1)
    sa, sb = mean(a0, a1), mean(b0, b1)
    dS = sa - sb
    si = np.arange(M)[None, :]
    with np.errstate(divide='ignore', invalid='ignore'):
        F = (sa[:, None] - s) / dS[:, None]
        F = np.where(si <= a1[:, None], 0.0, np.where(si >= b0[:, None], 1.0, F))
        F = np.maximum.accumulate(np.clip(F, 0, 1), 1)
        x16, x50, x84 = (crossing(F, xm, q) for q in (0.16, 0.5, 0.84))
        peak = np.where(near, curv, -np.inf).max(1)
        sig = np.maximum((x84 - x16) / 2, 0.3)[:, None]
        model = sa[:, None] - dS[:, None] * 0.5 * (1 + erf((xm[None, :] - x50[:, None]) / (sig * np.sqrt(2))))
        used = (si >= a0[:, None]) & (si <= b1[:, None])
        resid = np.sqrt((np.where(used, s - model, 0) ** 2).sum(1) / used.sum(1))
        asym = (x50 - x16) / np.maximum(x84 - x50, 1e-6)
    flip = np.abs(sa) > np.abs(sb)                       # report with the steeper side at +x
    sa, sb = np.where(flip, -sb, sa), np.where(flip, -sa, sb)
    asym, x50 = np.where(flip, 1 / np.maximum(asym, 1e-6), asym), np.where(flip, -x50, x50)
    p = np.zeros(n) if plunge is None else np.asarray(plunge, 'float64')
    cosd = (sa * sb + p * p + 1) / np.sqrt((sa * sa + p * p + 1) * (sb * sb + p * p + 1))
    return dict(dangle=np.degrees(np.arctan(sa) - np.arctan(sb)),
                dihedral=np.where(dS > 0, np.degrees(np.arccos(np.clip(cosd, -1, 1))), 0.0),
                dS=dS, sa=sa, sb=sb, x0=x50, width=(x84 - x16) / 2, asym=asym, peak=peak, resid=resid,
                misfit=resid / np.where(dS > 0, dS, np.nan), closed=closed,
                band_m=(jr - jl - 1) * dx, plunge=p)


def readings(m, *, width_floor, peak_psf, nl_b):
    """The measured width and peak turned into kappa*t and a retreat length,
    with the grid's blur taken off the width in quadrature."""
    w2 = np.maximum(m['width'] ** 2 - width_floor ** 2, 0)
    at_floor = m['width'] <= width_floor * 1.15
    w = np.sqrt(np.maximum(w2, width_floor ** 2))                # at the floor: "no wider than"
    kt_w = w ** 2 / 2
    with np.errstate(divide='ignore', invalid='ignore'):
        sig_peak = m['dS'] / (np.sqrt(2 * np.pi) * np.maximum(m['peak'], 1e-9))
        kt_p = np.maximum(sig_peak ** 2 - peak_psf ** 2, width_floor ** 2) / 2
    smid = (np.abs(m['sa']) + np.abs(m['sb'])) / 2
    return dict(width=w, at_floor=at_floor, kt_width=kt_w, kt_peak=kt_p, kt_nl=kt_w / (1 + nl_b * smid ** 2),
                retreat_len=2 * w / EXP_1684)


# ---- synthetic edges: the check ---------------------------------------------

def corner(x, sa, sb, sigma, kind='reset'):
    """Height across an edge at x = 0, slope sa on the left and sb on the
    right. 'reset': a corner diffused to a Gaussian step of s.d. sigma.
    'retreat': exponential on the left over length sigma, sharp on the right."""
    d = sa - sb
    if kind == 'gully':                                  # the steep side is 12 m long, then a gully and its far wall
        return corner(np.where(x > 12, 24 - x, x), sa, sb, sigma)
    if kind == 'retreat':
        return np.where(x < 0, sa * x - d * sigma * np.exp(np.minimum(x, 0) / sigma), sb * x - d * sigma)
    if sigma <= 0:
        return np.where(x < 0, sa * x, sb * x)
    u = x / sigma
    Phi, phi = 0.5 * (1 + erf(u / np.sqrt(2))), np.exp(-u * u / 2) / np.sqrt(2 * np.pi)
    return sa * x - d * (x * Phi + sigma * phi)


def synthetic_grid(theta, sa, sb, sigma, kind, cell=2.0, n=160, noise=0.0, seed=0):
    """A DEM of one straight edge at angle theta, each cell the mean of the
    surface over the cell (4 x 4 points), as a lidar grid is."""
    sub = (np.arange(4) + 0.5) / 4 - 0.5
    c = (np.arange(n) - n / 2 + 0.5) * cell
    X, Y = np.meshgrid(c, c)
    z = np.zeros((n, n))
    for a in sub:
        for b in sub:
            z += corner((X + a * cell) * np.cos(theta) + (Y + b * cell) * np.sin(theta), sa, sb, sigma, kind)
            if kind == 'plunge':                         # the whole ridge descends along its own axis at 20 degrees
                z += np.tan(np.radians(20)) * (-(X + a * cell) * np.sin(theta) + (Y + b * cell) * np.cos(theta))
    z /= 16
    return z + np.random.default_rng(seed).normal(0, noise, z.shape) if noise else z


def sample_profiles(zf, rows, cols, ec, er, P, *, cell):
    """Heights along profiles through (rows, cols), each in the direction
    (ec, er) given in grid steps (column, row; a unit vector), averaged over
    `stack` parallel lines spaced along the edge. zf is the cubic-spline-
    filtered grid. Returns (n, samples)."""
    t = (np.arange(P['samples']) - (P['samples'] - 1) / 2) * P['step_m'] / cell
    offs = (np.arange(P['stack']) - (P['stack'] - 1) / 2) * P['stack_step_m'] / cell
    out = np.zeros((len(rows), P['samples']))
    for o in offs:                                       # along the edge = (-er, ec)
        r = rows[:, None] + er[:, None] * t + ec[:, None] * o
        c = cols[:, None] + ec[:, None] * t - er[:, None] * o
        out += ndimage.map_coordinates(zf, [r, c], order=3, prefilter=False, mode='nearest')
    return out / len(offs)


def check(P):
    """Edges of known rounding on a 2 m grid, measured the way the map is."""
    cell = 2.0
    print('synthetic edges, 0 to 30 degrees (flat bench to slope) unless said: ridge and plunge are +15 to -15, gentle is -3 to -9; 2 m cells')
    print(' made as   sigma  angle noise | dangle dihedr  width  asym   peak  misfit | width-floor  kt_width  kt_peak   true kt')
    rows_out, floor = [], []
    cases = [('reset', s, th, nz) for nz in (0.0, 0.05) for s in (0.0, 0.5, 1, 2, 4, 8) for th in (0, 22.5, 45)]
    cases += [('retreat', s, th, 0.0) for s in (2, 4, 8) for th in (0, 22.5)]
    cases += [('ridge', s, 30, 0.0) for s in (0.0, 2, 4)]
    cases += [('gully', s, 22.5, 0.0) for s in (0.0, 2)] + [('gentle', s, 22.5, nz) for s in (2, 6) for nz in (0.0, 0.05)]
    cases += [('plunge', 2, 22.5, 0.0)]
    for kind, sig, th, nz in cases:
        tand = lambda deg: np.tan(np.radians(deg))
        sa, sb = {'ridge': (tand(15), -tand(15)), 'plunge': (tand(15), -tand(15)), 'gentle': (-tand(3), -tand(9))}.get(kind, (0.0, -tand(30)))
        z = synthetic_grid(np.radians(th), sa, sb, sig, kind, cell, noise=nz)
        zf = ndimage.spline_filter(z, order=3, mode='nearest')
        k = np.arange(-6, 7)
        # points along the edge line, which runs along (-sin, cos) in (column, row) through the grid centre
        th_r = np.radians(th)
        cx, cy = 79.5 - k * np.sin(th_r) * 3, 79.5 + k * np.cos(th_r) * 3
        ex, ey = np.full(len(k), np.cos(th_r)), np.full(len(k), np.sin(th_r))
        prof = sample_profiles(zf, cy, cx, ex, ey, P, cell=cell)
        pl = np.full(len(k), np.tan(np.radians(20)) if kind == 'plunge' else 0.0)
        m = measure(prof, P['step_m'], side_n=P['side_n'], band_frac=P['band_frac'], centre_m=P['centre_m'], plunge=pl)
        if kind == 'reset' and sig == 0 and nz == 0:
            floor.append(np.median(m['width']))
        rows_out.append((kind, sig, th, nz, m))
    wf = float(np.mean(floor))
    pk = [np.median(m['dS'] / (np.sqrt(2 * np.pi) * m['peak'])) for kind, sig, th, nz, m in rows_out
          if kind == 'reset' and sig == 0 and nz == 0]
    pf = float(np.mean(pk))
    for kind, sig, th, nz, m in rows_out:
        r = readings(m, width_floor=wf, peak_psf=pf, nl_b=0)
        true = '' if kind == 'retreat' else f'{sig ** 2 / 2:8.2f}'
        md = lambda a: float(np.median(a))
        print(f' {kind:8s} {sig:5.1f} {th:6.1f} {nz:5.2f} | {md(m["dangle"]):6.1f} {md(m["dihedral"]):6.1f} {md(m["width"]):6.2f} {md(m["asym"]):5.2f} '
              f'{md(m["peak"]):6.3f} {md(m["misfit"]):6.2f} | {md(r["width"]):11.2f} {md(r["kt_width"]):9.2f} {md(r["kt_peak"]):8.2f} {true}')
    print(f'\n  a perfectly sharp corner measures width {wf:.2f} m (range {min(floor):.2f} to {max(floor):.2f} over orientation)'
          f' and peak-equivalent width {pf:.2f} m: these are the floors to put in the parameter file.')
    return wf, pf


def load_params(site_id='homer'):
    P = json.loads((ROOT / 'sites' / site_id / 'models' / 'edge_diffusion.json').read_text())
    return P, {k: p['value'] for k, p in P['parameters'].items()}


# ---- the map ----------------------------------------------------------------

def hessian(z, cell):
    """Second derivatives of the least-squares quadric through each 3 x 3
    window (Evans), in grid directions: columns c, rows r."""
    k = np.array([[1, -2, 1]] * 3, 'float32') / (3 * cell * cell)
    kcr = np.array([[1, 0, -1], [0, 0, 0], [-1, 0, 1]], 'float32') / (4 * cell * cell)
    return ndimage.correlate(z, k, mode='nearest'), ndimage.correlate(z, k.T, mode='nearest'), \
        ndimage.correlate(z, kcr, mode='nearest')


def most_convex(zcc, zrr, zcr):
    """The most convex principal curvature (positive = convex) and the
    direction it bends in, as a unit vector (column, row)."""
    half, mean = (zcc - zrr) / 2, (zcc + zrr) / 2
    lam = mean - np.hypot(half, zcr)
    ang = 0.5 * np.arctan2(2 * zcr, zcc - zrr) + np.pi / 2
    return -lam, np.cos(ang), np.sin(ang)


def main(name='homer'):
    site = load_site(name)
    P, v = load_params(site['id'])
    cell = site['cell_m']
    z = read_grid(site, 'surface')
    cover = read_grid(site, 'cover')
    empty = ~np.isfinite(z)
    z[empty] = np.nanmean(z)

    zcc, zrr, zcr = hessian(z, cell)
    convex, _, _ = most_convex(zcc, zrr, zcr)
    convex[empty] = np.nan
    if '--explore' not in sys.argv:
      write_grid(site, 'convex_6m', convex, label='Convexity, sharpest direction, 6 m', units='1/m', display=[0, 0.2],
               method='The most convex principal curvature of the surface: second derivatives of the least-squares '
                      'quadric through the 3 x 3 cell (6 m) window, the eigenvalue that bends downward most. '
                      'Positive = convex (a crest or rim); the few negative cells have no convex direction at all (a hollow) '
                      'and draw as zero. It is d2z/dx2 with x horizontal, the quantity diffusion acts on, not the geometric '
                      'curvature of the surface. A flat-to-30-degree '
                      'corner as sharp as the 2 m grid can hold reads about 0.2.')
    del convex
    # direction and crest-finding on lightly smoothed derivatives, so a crest is one line and not grid noise
    cs, ec, er = most_convex(*(ndimage.gaussian_filter(a, 1.0) for a in (zcc, zrr, zcr)))
    del zcc, zrr, zcr
    near = lambda m, d: ndimage.binary_dilation(m, iterations=int(round(d / cell)))
    ok = ~near((cover == 0) | (cover >= 3) | empty, v['samples'] // 2 * v['step_m']) & ~near(cover == 2, 10)
    rr, cc = np.nonzero((cs >= v['min_convexity']) & ok)
    e_c, e_r = ec[rr, cc], er[rr, cc]
    c0 = cs[rr, cc]
    side = lambda sgn: ndimage.map_coordinates(cs, [rr + sgn * e_r, cc + sgn * e_c], order=1, mode='nearest')
    crest = (c0 >= side(1)) & (c0 >= side(-1))
    rr, cc, e_c, e_r = rr[crest], cc[crest], e_c[crest], e_r[crest]
    print(f'  {crest.size} convex cells, {crest.sum()} on a crest line')
    del cs, ec, er

    zf = ndimage.spline_filter(z.astype('float64'), order=3, mode='nearest')
    prof = lambda sl, par: sample_profiles(zf, rr[sl].astype('float64'), cc[sl].astype('float64'), e_c[sl], e_r[sl], par, cell=cell)
    # a single unstacked profile first: most crest cells are nowhere near the angle threshold
    quick = np.concatenate([measure(prof(slice(i, i + 400_000), dict(v, stack=1)), v['step_m'], side_n=v['side_n'], band_frac=v['band_frac'], centre_m=v['centre_m'])['dangle']
                            for i in range(0, len(rr), 400_000)])
    cand = quick >= 0.6 * v['min_dihedral']
    rr, cc, e_c, e_r = rr[cand], cc[cand], e_c[cand], e_r[cand]
    print(f'  {cand.sum()} pass a first look at the angle')
    out = {}
    for i in range(0, len(rr), 400_000):
        sl = slice(i, i + 400_000)
        # the slope of the surface along the edge, over 8 m, for the angle in the plane perpendicular to it
        along = [ndimage.map_coordinates(zf, [rr[sl] + sg * e_c[sl] * 4 / cell, cc[sl] - sg * e_r[sl] * 4 / cell], order=3,
                                         prefilter=False, mode='nearest') for sg in (-1, 1)]
        m = measure(prof(sl, v), v['step_m'], side_n=v['side_n'], band_frac=v['band_frac'], centre_m=v['centre_m'], plunge=(along[1] - along[0]) / 8)
        for k, a in m.items():
            out.setdefault(k, []).append(a)
    m = {k: np.concatenate(a) for k, a in out.items()}
    del zf
    big = m['dihedral'] >= v['min_dihedral']
    np.savez_compressed(site['dir'] / 'edges_all.npz', row=rr[big], col=cc[big], **{k: a[big] for k, a in m.items()})
    if '--explore' in sys.argv:
        return
    keep = big & m['closed'] & (m['resid'] <= np.maximum(v['max_misfit'] * m['dS'], v['misfit_floor'])) & (np.abs(m['x0']) <= v['max_offset_m'])
    print(f"  angle between the sides >= {v['min_dihedral']}: {big.sum()}; also a good fit and centred: {keep.sum()} "
          f"({keep.sum() * cell / 1000:.0f} km of edge, about)")
    m = {k: a[keep] for k, a in m.items()}
    rr, cc = rr[keep], cc[keep]
    r = readings(m, width_floor=v['width_floor'], peak_psf=v['peak_psf'], nl_b=v['nl_b'])
    edges = site['dir'] / 'edges'
    edges.mkdir(exist_ok=True)
    x, y = site['transform'] * (cc + 0.5, rr + 0.5)
    np.savez_compressed(edges / 'edges.npz', row=rr, col=cc, x=x, y=y, **{k: a for k, a in m.items()},
                        **{'r_' + k: a for k, a in r.items()})
    q = lambda a: np.round(np.percentile(a, [10, 50, 90]), 2)
    print(f"  width m {q(r['width'])}, at the grid floor {r['at_floor'].mean():.2f}; asym {q(m['asym'])}; "
          f"kt_width m2 {q(r['kt_width'])}; kt_peak {q(r['kt_peak'])}; kt_nl {q(r['kt_nl'])}; retreat_len {q(r['retreat_len'])}")

    # each kept crest cell and the cells touching it, so a line is three cells wide on the map
    mask = np.zeros(site['shape'], bool)
    mask[rr, cc] = True
    dist, (ir, ic) = ndimage.distance_transform_edt(~mask, return_indices=True)
    show = dist <= 1.5
    idx = np.full(site['shape'], -1, 'int64')
    idx[rr, cc] = np.arange(len(rr))
    idx = idx[ir[show], ic[show]]
    del dist, ir, ic

    def layer(lname, a, **kw):
        g = np.full(site['shape'], np.nan, 'float32')
        g[show] = a[idx]
        write_grid(site, lname, g, **kw)

    yrs = 1 / v['kappa_nominal']
    where = (f"Convex edges only: crest lines where the two sides meet at an angle of at least {v['min_dihedral']} degrees, "
             f"measured in the plane perpendicular to the edge (model/edge_diffusion.py). ")
    nocal = (f"NOT CALIBRATED: at a nominal diffusivity of {v['kappa_nominal']} m2/yr, 1 m2 would be {yrs:.0f} years. "
             f"The 2 m grid cannot tell anything under {v['width_floor'] ** 2 / 2:.1f} m2 from a perfectly sharp edge. ")
    layer('edge_dangle', m['dihedral'], label='Edge: angle between the two sides', units='degrees', display=[v['min_dihedral'], 70],
          method=where + f"Each side's slope is the mean over {v['side_n'] * v['step_m']:.0f} m just beyond the rounded band. On a level "
                         'edge this equals the change in slope angle; on an edge that plunges it is smaller.')
    layer('edge_width', r['width'], label='Edge: rounding width', ramp='age', units='m', display=[1, 9],
          method=where + f"Half the distance between the points where 16 % and 84 % of the change in slope has happened, with the "
                         f"grid's own blur ({v['width_floor']} m) removed. This is the measurement; the layers after it are readings of it.")
    layer('edge_asym', m['asym'], label='Edge: asymmetry of the rounding', units='ratio', display=[0.4, 2.4],
          method=where + 'Upper half-width over lower half-width. Near 1: symmetric, as a corner made sharp once and then diffused. '
                         'Near 2: rounded on the upper side and sharp below, as an edge that retreats steadily. Unreliable where the width is at the floor.')
    layer('edge_kt_width', r['kt_width'], label='Edge: diffusion age kappa*t, from width', ramp='age', units='m2', kind='log', display=[0.5, 40],
          method=where + 'Reading 1: a corner made sharp at one moment, then linear diffusion. kappa*t = width^2 / 2. ' + nocal)
    layer('edge_kt_peak', r['kt_peak'], label='Edge: diffusion age kappa*t, from peak curvature', ramp='age', units='m2', kind='log', display=[0.5, 40],
          method=where + 'Reading 2: the same model from the sharpest curvature: kappa*t = dS^2 / (4 pi peak^2). More sensitive to roughness '
                         'than the width reading, and biased young by it. ' + nocal)
    layer('edge_kt_nl', r['kt_nl'], label='Edge: diffusion age kappa*t, slope-dependent transport', ramp='age', units='m2', kind='log', display=[0.5, 40],
          method=where + f"Reading 3: reading 1 divided by (1 + {v['nl_b']} s^2), s the mean gradient of the two sides: transport that "
                         'speeds up with slope (Andrews and Bucknam 1987) rounds an edge sooner. ' + nocal)
    layer('edge_retreat_len', r['retreat_len'], label='Edge: steady-retreat length kappa/v', ramp='age', units='m', display=[1, 12],
          method=where + 'Reading 4: an edge retreating at a steady rate v, never reset. Length = (x84 - x16) / 1.658 = kappa / v. '
                         f"NOT CALIBRATED: at {v['kappa_nominal']} m2/yr, 5 m would be a retreat of {v['kappa_nominal'] / 5 * 1000:.0f} mm/yr. "
                         'Only meaningful where the asymmetry layer is well above 1.')


if __name__ == '__main__':
    args = sys.argv[1:]
    if '--check' in args:
        check(load_params()[1])
    else:
        main(*([x for x in args if not x.startswith('--')] or ['homer']))
