#!/opt/anaconda3/bin/python3
"""Sharp convex edges (ridge crests, canyon rims, bluff tops) read as a record
of diffusion: how far a slope break has been rounded.

    model/edge_diffusion.py --check     the method against synthetic edges of known rounding
    model/edge_diffusion.py [site]      map the statistic and its readings

WHAT IS MEASURED (no assumption about age in any of it)

Across a convex edge the slope dz/dx falls from Sa (the gentler, upper side)
to Sb (the steeper side). Along a profile drawn across the edge:

  dangle   the change in slope angle, atan(Sa) - atan(Sb), degrees. Only
           edges past a threshold (parameter `min_dangle`, 30 degrees) are
           kept: flat to a 30 degree slope, or +15 to -15 across a ridge.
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


def measure(z, dx, *, outer):
    """z: (n, m) heights along n profiles of m samples spaced dx, each drawn
    across an edge and centred on it. `outer` = [near, far] in metres: the
    part of each side, measured from the centre, taken as the slope beyond
    the edge. Returns a dict of arrays; x increases toward the steeper side."""
    z = np.asarray(z, 'float64')
    s = np.diff(z, axis=1) / dx                          # slope at the midpoints
    xm = (np.arange(s.shape[1]) - (s.shape[1] - 1) / 2) * dx
    left, right = (xm <= -outer[0]) & (xm >= -outer[1]), (xm >= outer[0]) & (xm <= outer[1])
    flip = np.abs(np.median(s[:, left], 1)) > np.abs(np.median(s[:, right], 1))
    s[flip] = -s[flip, ::-1]                             # the steeper side to +x; convexity is unchanged
    sa, sb = np.median(s[:, left], 1), np.median(s[:, right], 1)
    dS = sa - sb
    inner = ~(left | right) & (np.abs(xm) < outer[0])
    with np.errstate(divide='ignore', invalid='ignore'):
        F = (sa[:, None] - s) / dS[:, None]              # 0 on the upper side, 1 on the steep side
        F = np.maximum.accumulate(np.clip(np.where(np.abs(xm) >= outer[0], xm > 0, F), 0, 1), 1)
        x16, x50, x84 = (crossing(F, xm, q) for q in (0.16, 0.5, 0.84))
        curv = -np.diff(s, axis=1) / dx
        xc = (xm[1:] + xm[:-1]) / 2
        peak = np.where(np.abs(xc) < outer[0], curv, -np.inf).max(1)
        clean = dS / np.abs(np.diff(s, axis=1)).sum(1)
        asym = (x50 - x16) / np.maximum(x84 - x50, 1e-6)
        # how far the slopes are from the Gaussian step with this centre and width, as a share of the step
        sig = np.maximum((x84 - x16) / 2, 0.3)[:, None]
        model = sa[:, None] - dS[:, None] * 0.5 * (1 + erf((xm[None, :] - x50[:, None]) / (sig * np.sqrt(2))))
        misfit = np.sqrt(((s - model) ** 2).mean(1)) / dS
    return dict(dangle=np.degrees(np.arctan(sa) - np.arctan(sb)), dS=dS, sa=sa, sb=sb, x0=x50,
                width=(x84 - x16) / 2, asym=asym, peak=peak, clean=clean, misfit=misfit, flip=flip,
                inner_n=int(inner.sum()))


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
    print('synthetic edges, 0 to 30 degrees (flat bench to slope) unless said; 2 m cells')
    print(' made as   sigma  angle noise | dangle  width  asym   peak   clean | width-floor  kt_width  kt_peak   true kt')
    rows_out, floor = [], []
    cases = [('reset', s, th, nz) for nz in (0.0, 0.05) for s in (0.0, 0.5, 1, 2, 4, 8) for th in (0, 22.5, 45)]
    cases += [('retreat', s, th, 0.0) for s in (2, 4, 8) for th in (0, 22.5)]
    cases += [('ridge', s, 30, 0.0) for s in (0.0, 2, 4)]
    for kind, sig, th, nz in cases:
        sa, sb = (np.tan(np.radians(15)), -np.tan(np.radians(15))) if kind == 'ridge' else (0.0, -np.tan(np.radians(30)))
        z = synthetic_grid(np.radians(th), sa, sb, sig, 'retreat' if kind == 'retreat' else 'reset', cell, noise=nz)
        zf = ndimage.spline_filter(z, order=3, mode='nearest')
        k = np.arange(-6, 7)
        # points along the edge line, which runs along (-sin, cos) in (column, row) through the grid centre
        th_r = np.radians(th)
        cx, cy = 79.5 - k * np.sin(th_r) * 3, 79.5 + k * np.cos(th_r) * 3
        ex, ey = np.full(len(k), np.cos(th_r)), np.full(len(k), np.sin(th_r))
        prof = sample_profiles(zf, cy, cx, ex, ey, P, cell=cell)
        m = measure(prof, P['step_m'], outer=P['outer_m'])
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
        print(f' {kind:8s} {sig:5.1f} {th:6.1f} {nz:5.2f} | {md(m["dangle"]):6.1f} {md(m["width"]):6.2f} {md(m["asym"]):5.2f} '
              f'{md(m["peak"]):6.3f} {md(m["clean"]):6.2f} | {md(r["width"]):11.2f} {md(r["kt_width"]):9.2f} {md(r["kt_peak"]):8.2f} {true}')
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
    quick = np.concatenate([measure(prof(slice(i, i + 400_000), dict(v, stack=1)), v['step_m'], outer=v['outer_m'])['dangle']
                            for i in range(0, len(rr), 400_000)])
    cand = quick >= 0.7 * v['min_dangle']
    rr, cc, e_c, e_r = rr[cand], cc[cand], e_c[cand], e_r[cand]
    print(f'  {cand.sum()} pass a first look at the angle')
    out = {}
    for i in range(0, len(rr), 400_000):
        sl = slice(i, i + 400_000)
        m = measure(prof(sl, v), v['step_m'], outer=v['outer_m'])
        m.pop('inner_n')
        for k, a in m.items():
            out.setdefault(k, []).append(a)
    m = {k: np.concatenate(a) for k, a in out.items()}
    del zf
    big = m['dangle'] >= v['min_dangle']
    np.savez_compressed(site['dir'] / 'edges_all.npz', row=rr[big], col=cc[big], **{k: a[big] for k, a in m.items()})
    if '--explore' in sys.argv:
        return
    keep = big & (m['misfit'] <= v['max_misfit']) & (np.abs(m['x0']) <= v['max_offset_m'])
    print(f"  change in angle >= {v['min_dangle']}: {(m['dangle'] >= v['min_dangle']).sum()}; also a good fit and centred: {keep.sum()} "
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
    where = (f"Convex edges only: crest lines where the slope angle changes by at least {v['min_dangle']} degrees across a "
             f"{(v['samples'] - 1) * v['step_m']:.0f} m profile (model/edge_diffusion.py). ")
    nocal = (f"NOT CALIBRATED: at a nominal diffusivity of {v['kappa_nominal']} m2/yr, 1 m2 would be {yrs:.0f} years. "
             f"The 2 m grid cannot tell anything under {v['width_floor'] ** 2 / 2:.1f} m2 from a perfectly sharp edge. ")
    layer('edge_dangle', m['dangle'], label='Edge: change in slope angle', units='degrees', display=[v['min_dangle'], 70],
          method=where + 'Slope angle 10 to 24 m to the gentler side minus the same on the steeper side, both in the vertical plane across the edge.')
    layer('edge_width', r['width'], label='Edge: rounding width', units='m', display=[1, 9],
          method=where + f"Half the distance between the points where 16 % and 84 % of the change in slope has happened, with the "
                         f"grid's own blur ({v['width_floor']} m) removed. This is the measurement; the layers after it are readings of it.")
    layer('edge_asym', m['asym'], label='Edge: asymmetry of the rounding', units='ratio', display=[0.4, 2.4],
          method=where + 'Upper half-width over lower half-width. Near 1: symmetric, as a corner made sharp once and then diffused. '
                         'Near 2: rounded on the upper side and sharp below, as an edge that retreats steadily. Unreliable where the width is at the floor.')
    layer('edge_kt_width', r['kt_width'], label='Edge: diffusion age kappa*t, from width', units='m2', kind='log', display=[0.5, 40],
          method=where + 'Reading 1: a corner made sharp at one moment, then linear diffusion. kappa*t = width^2 / 2. ' + nocal)
    layer('edge_kt_peak', r['kt_peak'], label='Edge: diffusion age kappa*t, from peak curvature', units='m2', kind='log', display=[0.5, 40],
          method=where + 'Reading 2: the same model from the sharpest curvature: kappa*t = dS^2 / (4 pi peak^2). More sensitive to roughness '
                         'than the width reading, and biased young by it. ' + nocal)
    layer('edge_kt_nl', r['kt_nl'], label='Edge: diffusion age kappa*t, slope-dependent transport', units='m2', kind='log', display=[0.5, 40],
          method=where + f"Reading 3: reading 1 divided by (1 + {v['nl_b']} s^2), s the mean gradient of the two sides: transport that "
                         'speeds up with slope (Andrews and Bucknam 1987) rounds an edge sooner. ' + nocal)
    layer('edge_retreat_len', r['retreat_len'], label='Edge: steady-retreat length kappa/v', units='m', display=[1, 12],
          method=where + 'Reading 4: an edge retreating at a steady rate v, never reset. Length = (x84 - x16) / 1.658 = kappa / v. '
                         f"NOT CALIBRATED: at {v['kappa_nominal']} m2/yr, 5 m would be a retreat of {v['kappa_nominal'] / 5 * 1000:.0f} mm/yr. "
                         'Only meaningful where the asymmetry layer is well above 1.')


if __name__ == '__main__':
    args = sys.argv[1:]
    if '--check' in args:
        check(load_params()[1])
    else:
        main(*([x for x in args if not x.startswith('--')] or ['homer']))
