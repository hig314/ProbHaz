#!/opt/anaconda3/bin/python3
"""Debris-flow runout from a mapped scar, with D-Claw. A proof of concept.

    model/debris_flow.py [site] [catchment]            every scenario in the parameter file
    model/debris_flow.py [site] [catchment] <scenario>  one of them

D-Claw (George and Iverson 2014; George, Barnhart and Iverson 2025,
doi:10.5066/P13GUXUT) solves depth-averaged flow of a grain-fluid mixture:
depth, momentum, solid fraction and basal pore pressure. It is built on
Clawpack's GeoClaw. The solver is not in this repository: `claw` in
local.json is a Clawpack 5.14.0 checkout with D-Claw cloned inside it, and
the executable is the one built in its dclaw/examples/radial_slide (make new).

What a run is here (every number in sites/<site>/models/debris_flow.json):
  ground    the site's `surface` layer, as it is today. The scar is already
            hollowed out of it and the old deposit is already in it.
  source    a slab of `depth_m` laid ON today's ground over one or more
            mapped scar polygons, at rest, saturated (pore pressure
            hydrostatic), at solid fraction m0. Nothing triggers it: it moves
            if it cannot stand.
  grid      a block of the site's own 2 m lattice, one level (no refinement),
            so every result cell is a site cell.

`simulate()` is a function of arrays (design rule 4): ground, source
thickness, cell size, parameters -> fields. It knows nothing of the site.

Written to data/<site>/debris_flow/<catchment>/<scenario>/: GeoTIFFs on the
site lattice block (h_max, speed_max, arrival_s, h_final, source_m),
summary.json, and the solver's own directory (run/). And one picture per
catchment, sweep.png, of every sweep run against DGGS's Laharz runouts and
mapped deposits.
"""
import json
import os
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'prep'))
from common import ROOT, load_site, local_path  # noqa: E402


def _claw():
    claw = local_path('claw')
    if claw not in sys.path:
        sys.path.insert(0, claw)
    os.environ['CLAW'] = claw
    exe = Path(claw) / 'dclaw' / 'examples' / 'radial_slide' / 'xdclaw'
    if not exe.exists():
        sys.exit(f'{exe} is not built: run "make new" in that directory')
    return str(exe)


def _tt3(path, a, x0, y0, cell):
    """An ESRI-ASCII-like grid (Clawpack topotype 3), rows from the north. x0, y0: the south-west corner.
    Two cells are added all round, repeating the edge: the file's points are cell centres, and the solver
    integrates between points, so without them the outer half of each edge cell has no ground."""
    a = np.pad(a, 2, mode='edge')
    x0, y0 = x0 - 2 * cell, y0 - 2 * cell
    h, w = a.shape
    with open(path, 'w') as f:
        f.write(f'{w} ncols\n{h} nrows\n{x0 + cell / 2} xlower\n{y0 + cell / 2} ylower\n{cell} cellsize\n-9999 nodata_value\n')
        np.savetxt(f, a, fmt='%.4f')


def simulate(ground, source, cell, P, rundir, *, x0=0.0, y0=0.0, threads=8):
    """Run D-Claw. `ground` and `source` (slab thickness, m) are arrays with
    row 0 at the north; P is the 'solver' and 'material' values. Returns
    fields on the same grid: h_max, speed_max, arrival_s, h_final, and the
    volume series {t, volume_m3}."""
    exe = _claw()
    from clawpack.clawutil import data as cdata
    from clawpack.clawutil.runclaw import runclaw
    from clawpack.geoclaw import fgmax_tools, fgout_tools
    rundir = Path(rundir)
    rundir.mkdir(parents=True, exist_ok=True)
    H, W = ground.shape
    x1, y1 = x0 + W * cell, y0 + H * cell
    _tt3(rundir / 'ground.tt3', ground, x0, y0, cell)
    _tt3(rundir / 'h0.tt3', source, x0, y0, cell)

    r = cdata.ClawRunData('dclaw', 2)
    c = r.clawdata
    c.num_dim = 2
    c.lower[:], c.upper[:], c.num_cells[:] = [x0, y0], [x1, y1], [W, H]
    c.num_eqn, c.num_aux, c.capa_index, c.t0 = 7, 10, 0, 0.0
    c.restart = False
    c.output_style, c.num_output_times, c.tfinal, c.output_t0 = 1, 1, float(P['t_final_s']), True
    c.output_format, c.output_q_components, c.output_aux_components = 'binary32', 'all', 'none'
    c.verbosity = 0
    c.dt_variable, c.dt_initial, c.dt_max = True, 0.01, 1e99
    c.cfl_desired, c.cfl_max, c.steps_max = 0.45, 0.5, 10_000_000
    c.order, c.dimensional_split, c.transverse_waves = 1, 'unsplit', 0
    c.num_waves, c.limiter, c.use_fwaves, c.source_split, c.num_ghost = 5, [4] * 5, True, 'godunov', 2
    for b in (c.bc_lower, c.bc_upper):
        b[0] = b[1] = 'extrap'
    c.checkpt_style = 0
    a = r.amrdata
    a.amr_levels_max = 1
    a.refinement_ratios_x = a.refinement_ratios_y = a.refinement_ratios_t = [1]
    a.aux_type = ['center', 'center', 'yleft'] + ['center'] * 7
    a.flag_richardson, a.flag2refine, a.regrid_interval, a.regrid_buffer_width = False, True, 3, 3
    a.clustering_cutoff, a.verbosity_regrid, a.max1d = 0.7, 0, 100
    r.regiondata.regions = []
    r.gaugedata.gauges = []
    g = r.geo_data
    g.gravity, g.coordinate_system, g.coriolis_forcing, g.sea_level = 9.81, 1, False, -9999.0
    g.dry_tolerance, g.friction_forcing, g.manning_coefficient, g.friction_depth = P.get('dry_tolerance_m', 1e-3), True, P['manning_n'], 1e6
    r.refinement_data.variable_dt_refinement_ratios = True
    r.topo_data.topofiles.append([3, str(rundir / 'ground.tt3')])
    r.qinitdclaw_data.qinitfiles.append([3, 1, str(rundir / 'h0.tt3')])
    # No file for the solid fraction: D-Claw then starts every wet cell at m0. (A file for q element 4 is read
    # as the FRACTION m, not as h*m; giving it h*m made the first sweep far drier than its labels said.)
    r.fgmax_data.num_fgmax_val = 5
    fg = fgmax_tools.FGmaxGrid()
    fg.point_style = 2
    fg.x1, fg.x2, fg.y1, fg.y2, fg.dx = x0 + cell / 2, x1 - cell / 2, y0 + cell / 2, y1 - cell / 2, cell
    fg.tstart_max, fg.tend_max, fg.dt_check, fg.min_level_check = 0.0, 1e10, 0.5, 1
    fg.arrival_tol, fg.interp_method = P['arrival_depth_m'], 0
    r.fgmax_data.fgmax_grids.append(fg)
    fo = fgout_tools.FGoutGrid()
    fo.fgno, fo.point_style, fo.output_format = 1, 2, 'binary32'
    fo.nx, fo.ny, fo.x1, fo.x2, fo.y1, fo.y2 = W, H, x0, x1, y0, y1
    fo.tstart, fo.tend, fo.nout = 0.0, float(P['t_final_s']), int(P['frames'])
    fo.q_out_vars = [1, 2, 3, 4, 5, 6]
    r.fgout_data.fgout_grids.append(fo)
    d = r.dclaw_data
    for k in ('rho_f', 'rho_s', 'm_crit', 'm0', 'mref', 'kref', 'phi', 'delta', 'mu', 'alpha_c', 'c1', 'sigma_0'):
        setattr(d, k, P[k])
    d.src2method, d.alphamethod, d.chi0, d.chie = 2, 1, P.get('chi0', 0.5), 0.5
    d.segregation, d.beta_seg, d.delta_kr_order = int(P.get('segregation', 0)), P.get('beta_seg', 0.0), P.get('delta_kr_order', 2.0)
    d.bed_normal, d.theta_input, d.entrainment, d.entrainment_rate, d.entrainment_method, d.me = 0, 0.0, 0, 0.0, 1, P['m0']
    r.pinitdclaw_data.init_ptype = 3
    r.pinitdclaw_data.init_pratio = P['pressure_ratio']
    r.flowgrades_data.flowgrades = []
    for k in ('dprint', 'eprint', 'edebug', 'gprint', 'nprint', 'pprint', 'rprint', 'sprint', 'tprint', 'uprint'):
        setattr(a, k, False)
    cwd = os.getcwd()
    os.chdir(rundir)
    try:
        r.write()
    finally:
        os.chdir(cwd)
    os.environ['OMP_NUM_THREADS'] = str(threads)
    t0 = time.time()
    with open(rundir / 'solver.log', 'w') as log:
        runclaw(xclawcmd=exe, outdir=str(rundir / '_output'), rundir=str(rundir), overwrite=True,
                xclawout=log, xclawerr=subprocess.STDOUT, verbose=False)
    wall = time.time() - t0

    out = str(rundir / '_output')
    fg = fgmax_tools.FGmaxGrid()
    fg.read_fgmax_grids_data(1, data_file=out + '/fgmax_grids.data')
    fg.read_output(outdir=out, verbose=False)
    north = lambda q: np.ma.filled(q.astype('float32'), np.nan).T[::-1]        # [x, y] from the south -> rows from the north
    res = dict(h_max=north(fg.h), speed_max=north(fg.s), arrival_s=north(fg.arrival_time), ground_seen=north(fg.B))
    fo = fgout_tools.FGoutGrid(1, out, 'binary32')
    fo.read_fgout_grids_data(1)
    series = []
    for k in range(1, int(P['frames']) + 1):
        f = fo.read_frame(k)
        h = np.asarray(f.q[0])
        series.append((float(f.t), float(h.sum() * cell * cell)))
        if k == 1:                                   # the solver must start at the solid fraction asked for
            m_start = np.asarray(f.q[3])[h > 0.5 * source.max()] / h[h > 0.5 * source.max()]
            assert abs(np.median(m_start) - P['m0']) < 0.005, ('solid fraction at the start', float(np.median(m_start)), P['m0'])
    res['h_final'] = np.asarray(f.q[0], 'float32').T[::-1]
    res['hm_final'] = np.asarray(f.q[3], 'float32').T[::-1]
    res['m_final'] = (np.asarray(f.q[3]) / np.maximum(np.asarray(f.q[0]), 1e-6)).astype('float32').T[::-1]
    res['chi_final'] = (np.asarray(f.q[5]) / np.maximum(np.asarray(f.q[0]), 1e-6)).astype('float32').T[::-1]
    res['speed_final'] = (np.hypot(f.q[1], f.q[2]) / np.maximum(f.q[0], 1e-6)).astype('float32').T[::-1]
    res['series'] = series
    res['wall_s'] = wall
    return res


def read_block(site, name, win):
    import rasterio
    from rasterio.windows import Window
    with rasterio.open(site['grid'] / f'{name}.tif') as r:
        a = r.read(1, window=Window(*win))
        if a.dtype.kind == 'f':
            a = a.astype('float32')
            a[a == r.nodata] = np.nan
        return a


def write_tif(path, a, transform, crs):
    import rasterio
    with rasterio.open(path, 'w', driver='GTiff', height=a.shape[0], width=a.shape[1], count=1, dtype='float32',
                       crs=crs, transform=transform, nodata=-9999, compress='deflate') as w:
        w.write(np.where(np.isfinite(a), a, -9999).astype('float32'), 1)


def scenarios(C, catchment):
    """The named scenarios, plus every source x material pair of the sweep."""
    out = {k: S for k, S in C.get('scenarios', {}).items() if S.get('catchment', C['default_catchment']) == catchment}
    sw = C['catchments'][catchment].get('sweep', C.get('sweep'))     # a catchment may carry its own sweep
    if sw:
        for sk, src in sw['sources'].items():
            for mk, mat in sw['materials'].items():
                out[f'{sk}__{mk}'] = dict(scars=src['scars'], set=dict(src.get('set', {}), **mat.get('set', {})),
                                          what=f"{src['what']}; {mat['what']}")
    return out


def run_one(args):
    name, catchment, sname = args
    import fiona
    from rasterio.features import rasterize
    from rasterio.transform import from_origin
    from shapely.geometry import box, mapping, shape
    site = load_site(name)
    C = json.loads((ROOT / 'sites' / name / 'models' / 'debris_flow.json').read_text())
    K = C['catchments'][catchment]
    S = scenarios(C, catchment)[sname]
    v = {k: p['value'] for k, p in C['parameters'].items()}
    cell = site['cell_m']
    a, b = site['aoi'], K['window']
    for k in b.values():
        assert k % cell == 0, 'the window must sit on the site lattice'
    win = (round((b['xmin'] - a['xmin']) / cell), round((a['ymax'] - b['ymax']) / cell),
           round((b['xmax'] - b['xmin']) / cell), round((b['ymax'] - b['ymin']) / cell))
    tr = from_origin(b['xmin'], b['ymax'], cell, cell)
    ground = read_block(site, 'surface', win)
    assert np.isfinite(ground).all(), 'the window has empty cells'
    shp = ground.shape
    gp = site['dir'] / 'inventory' / 'inventory.gpkg'
    scars = {f['properties']['id']: (f['properties'], shape(f['geometry'])) for f in fiona.open(gp, layer='scars')}
    burn = lambda geoms: rasterize([mapping(g) for g in geoms], out_shape=shp, transform=tr, dtype='uint8').astype(bool)
    laharz = {f['properties']['value']: shape(f['geometry']) for f in fiona.open(gp, layer='runouts')
              if f['properties']['catchment'] == catchment}
    deposits = [shape(f['geometry']) for f in fiona.open(gp, layer='deposits')]
    deposits = [d for d in deposits if d.intersects(box(b['xmin'], b['ymin'], b['xmax'], b['ymax']))]
    p = dict(v, **S.get('set', {}))
    lith = (p['m0'] * p['rho_s'] + (1 - p['m0']) * p['rho_f']) / p['rho_f']
    assert p['pressure_ratio'] <= lith, f'pressure_ratio above lithostatic ({lith:.2f}) for m0 = {p["m0"]}'
    src_mask = burn([scars[i][1] for i in S['scars']])
    if p.get('source_min_slope_deg'):                  # only the steep part of a mapped track is taken as source
        src_mask &= read_block(site, 'slope_30m', win) >= p['source_min_slope_deg']
    source = np.where(src_mask, p['source_depth_m'], 0).astype('float32')
    vol0 = float(source.sum() * cell * cell)
    out = site['dir'] / 'debris_flow' / catchment / sname
    out.mkdir(parents=True, exist_ok=True)
    import contextlib
    import io
    with contextlib.redirect_stdout(io.StringIO()):
        r = simulate(ground, source, cell, p, out / 'run', x0=b['xmin'], y0=b['ymin'], threads=K.get('threads', 3))
    dg = np.abs(r['ground_seen'] - ground)       # the solver averages the ground over each cell: a slight smoothing
    assert np.median(dg) < 0.1 and dg.max() < 3, ('the solver did not see the ground as given', np.median(dg), dg.max())
    wet = r['h_max'] >= p['arrival_depth_m']
    moved = wet & ~src_mask
    still = r['speed_final'][r['h_final'] > 0.01]
    slope = read_block(site, 'slope_30m', win)
    dep = (r['h_final'] > 0.05) & ~src_mask
    gentle = (slope < K['fan_slope_deg']) & (read_block(site, 'cover', win) == 1)     # land only
    sea = read_block(site, 'cover', win) == 3
    c2 = cell * cell
    ys, xs = np.nonzero(src_mask)
    wy, wx = np.nonzero(wet)
    summ = dict(scenario=sname, what=S.get('what'), catchment=catchment, scars=S['scars'],
                ages=sorted({scars[i][0]['age'] for i in S['scars']}),
                parameters=p, pressure_over_lithostatic=round(p['pressure_ratio'] / lith, 3),
                source_area_m2=float(src_mask.sum() * c2), source_volume_m3=vol0,
                volume_series=r['series'], wall_s=round(r['wall_s'], 1),
                volume_end_over_start=round(r['series'][-1][1] / vol0, 4),
                left_on_source_fraction=round(float(r['h_final'][src_mask].sum() * c2 / vol0), 3),
                inundated_m2=float(wet.sum() * c2), inundated_outside_source_m2=float(moved.sum() * c2),
                h_max_m=round(float(np.nanmax(r['h_max'])), 2), speed_max_m_s=round(float(np.nanmax(r['speed_max'])), 1),
                still_moving_at_end_m_s=round(float(np.percentile(still, 95)), 3) if still.size else 0.0,
                reached_window_edge=bool(wet[0].any() or wet[-1].any() or wet[:, 0].any() or wet[:, -1].any()),
                lowest_reach_m=round(float(ground[wet].min()), 1), source_top_m=round(float(ground[src_mask].max()), 1),
                reach_m=round(float(np.hypot(wy - ys.mean(), wx - xs.mean()).max() * cell), 0),
                on_gentle_ground=dict(slope_below_deg=K['fan_slope_deg'], reached_m2=float((moved & gentle).sum() * c2),
                                      deposit_m3=round(float(r['h_final'][dep & gentle].sum() * c2), 1),
                                      deposit_share=round(float(r['h_final'][dep & gentle].sum() / max(1e-9, r['h_final'].sum())), 3),
                                      deposit_mean_thickness_m=round(float(r['h_final'][dep & gentle].mean()), 2) if (dep & gentle).any() else None),
                reached_sea=bool((wet & sea).any()), volume_in_sea_m3=round(float(r['h_final'][sea].sum() * c2), 1),
                deposit_thickness_m=dict(zip(('p50', 'p90', 'max'), (round(float(x), 2) for x in np.percentile(r['h_final'][dep & gentle], [50, 90, 100])))) if (dep & gentle).any() else None,
                deposit_solid_fraction_p50=round(float(np.median(r['m_final'][dep])), 3) if dep.any() else None,
                deposit_slope_deg_p50=round(float(np.median(slope[dep])), 1) if dep.any() else None,
                ground_smoothing_m=dict(p50=round(float(np.median(dg)), 3), p99=round(float(np.percentile(dg, 99)), 3), max=round(float(dg.max()), 2)),
                overlap={})
    if K.get('fan_apex'):                              # how the deposit is spread down the fan, in rings round its apex
        yy, xx = np.mgrid[0:shp[0], 0:shp[1]]
        dist = np.hypot(b['xmin'] + (xx + 0.5) * cell - K['fan_apex'][0], b['ymax'] - (yy + 0.5) * cell - K['fan_apex'][1])
        onfan = gentle & ~src_mask & (ground < K['fan_apex'][2])
        rings = []
        for d0 in range(0, int(K.get('fan_length_m', 1500)), 100):
            ring = onfan & (dist >= d0) & (dist < d0 + 100)
            covered = ring & (r['h_final'] > 0.02)
            rings.append(dict(from_m=d0, volume_m3=round(float(r['h_final'][ring].sum() * c2), 1), covered_m2=float(covered.sum() * c2),
                              thickness_m=round(float(r['h_final'][covered].mean()), 3) if covered.any() else None))
        summ['down_fan'] = rings
    by_id = {f['properties']['id']: shape(f['geometry']) for f in fiona.open(gp, layer='deposits')}
    for i in K.get('target_deposits', []):
        m = burn([by_id[i]])
        thick = r['h_final'] > 0.02
        summ['overlap'][i] = dict(their_m2=float(m.sum() * c2), their_share_covered=round(float((m & thick).sum() / m.sum()), 3),
                                  our_deposit_share_inside=round(float(r['h_final'][m].sum() / max(1e-9, r['h_final'][~src_mask].sum())), 3),
                                  mean_thickness_inside_m=round(float(r['h_final'][m].mean()), 3))
    for val, poly in laharz.items():
        m = burn([poly])
        summ['overlap'][f'laharz_{val}'] = dict(their_m2=float(m.sum() * c2),
                                                their_share_reached=round(float((m & wet).sum() / max(1, m.sum())), 3),
                                                our_share_inside=round(float((m & moved).sum() / max(1, moved.sum())), 3))
    if deposits:
        m = burn(deposits)
        summ['overlap']['mapped_deposits'] = dict(their_m2=float(m.sum() * c2),
                                                  their_share_reached=round(float((m & wet).sum() / max(1, m.sum())), 3))
    (out / 'summary.json').write_text(json.dumps(summ, indent=1))
    for k in ('h_max', 'speed_max', 'arrival_s', 'h_final', 'm_final', 'chi_final'):
        write_tif(out / f'{k}.tif', np.where(r['h_max'] >= 1e-3, r[k], np.nan), tr, site['crs'])
    write_tif(out / 'source_m.tif', source, tr, site['crs'])
    g = summ['on_gentle_ground']
    print(f"{sname}: {vol0:.0f} m3, p/lith {summ['pressure_over_lithostatic']}; {summ['wall_s']} s; vol end/start "
          f"{summ['volume_end_over_start']}; left on source {summ['left_on_source_fraction']}; reach {summ['reach_m']:.0f} m, "
          f"down to {summ['lowest_reach_m']} m; gentle ground reached {g['reached_m2']:.0f} m2, deposit share "
          f"{g['deposit_share']}, {g['deposit_mean_thickness_m']} m thick; Laharz-25 reached "
          f"{summ['overlap'].get('laharz_25', {}).get('their_share_reached')}; mapped deposit "
          f"{summ['overlap'].get('mapped_deposits', {}).get('their_share_reached')}; speed max {summ['speed_max_m_s']}; "
          f"still moving {summ['still_moving_at_end_m_s']}; edge {summ['reached_window_edge']}; sea {summ['reached_sea']}", flush=True)
    return sname


def main(name='homer', catchment=None, only=None):
    from multiprocessing import Pool
    C = json.loads((ROOT / 'sites' / name / 'models' / 'debris_flow.json').read_text())
    catchment = catchment or C['default_catchment']
    todo = [s for s in scenarios(C, catchment) if not only or s == only or s.startswith(only + '__') or s.endswith('__' + only)]
    v = {k: p['value'] for k, p in C['parameters'].items()}
    def done_already(sn):                              # a run whose recorded parameters are today's is not run again
        f = load_site(name)['dir'] / 'debris_flow' / catchment / sn / 'summary.json'
        return f.exists() and json.loads(f.read_text())['parameters'] == dict(v, **scenarios(C, catchment)[sn].get('set', {}))
    todo = [s for s in todo if not done_already(s)]
    _claw()
    with Pool(C['catchments'][catchment].get('parallel', 3)) as pool:
        done = list(pool.imap(run_one, [(name, catchment, s) for s in todo]))
    if not only:
        picture(name, catchment, C)


def picture(name, catchment, C):
    """Every sweep run, sources down and materials across, against DGGS's Laharz runouts and mapped deposits."""
    import fiona
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    import rasterio
    from matplotlib.colors import LightSource, LogNorm
    from shapely.geometry import box, shape
    site = load_site(name)
    b = C['catchments'][catchment]['window']
    cell = site['cell_m']
    a = site['aoi']
    win = (round((b['xmin'] - a['xmin']) / cell), round((a['ymax'] - b['ymax']) / cell),
           round((b['xmax'] - b['xmin']) / cell), round((b['ymax'] - b['ymin']) / cell))
    ground = read_block(site, 'surface', win)
    gp = site['dir'] / 'inventory' / 'inventory.gpkg'
    laharz = {f['properties']['value']: shape(f['geometry']) for f in fiona.open(gp, layer='runouts')
              if f['properties']['catchment'] == catchment}
    deposits = [(f['properties']['id'], shape(f['geometry'])) for f in fiona.open(gp, layer='deposits')]
    deposits = [(i, d) for i, d in deposits if d.intersects(box(b['xmin'], b['ymin'], b['xmax'], b['ymax']))]
    ext = (b['xmin'], b['xmax'], b['ymin'], b['ymax'])
    hs = LightSource(315, 45).hillshade(ground.astype('float64'), dx=cell, dy=cell, vert_exag=1)
    sw = C['catchments'][catchment].get('sweep', C.get('sweep'))
    targets = C['catchments'][catchment].get('target_deposits', [])
    rows, cols = list(sw['sources']), list(sw['materials'])
    asp = (b['ymax'] - b['ymin']) / (b['xmax'] - b['xmin'])
    fig, axs = plt.subplots(len(rows), len(cols), figsize=(3.6 * len(cols), 3.6 * asp * len(rows) + 0.8), squeeze=False)
    root = site['dir'] / 'debris_flow' / catchment
    for i, sk in enumerate(rows):
        for j, mk in enumerate(cols):
            ax = axs[i, j]
            d = root / f'{sk}__{mk}'
            ax.set_xticks([])
            ax.set_yticks([])
            if not (d / 'summary.json').exists():
                continue
            s = json.loads((d / 'summary.json').read_text())
            with rasterio.open(d / 'h_max.tif') as r:
                h = r.read(1)
            with rasterio.open(d / 'source_m.tif') as r:
                src = r.read(1) > 0
            ax.imshow(hs, extent=ext, cmap='gray', vmin=0, vmax=1)
            im = ax.imshow(np.where(h >= 0.01, h, np.nan), extent=ext, cmap='magma_r', norm=LogNorm(0.01, 3), alpha=0.85)
            ax.contour(np.linspace(ext[0], ext[1], src.shape[1]), np.linspace(ext[3], ext[2], src.shape[0]), src.astype(float),
                       [0.5], colors='k', linewidths=0.7)
            if '25' in laharz:
                for g in getattr(laharz['25'], 'geoms', [laharz['25']]):
                    ax.plot(*g.exterior.xy, color='#1f6fb4', lw=0.9)
            for i_d, dp in deposits:
                for g in getattr(dp, 'geoms', [dp]):
                    ax.plot(*g.exterior.xy, color='#1a8a3a', lw=2.0 if i_d in targets else 0.8)
            ax.set_xlim(ext[0], ext[1])
            ax.set_ylim(ext[2], ext[3])
            g = s['on_gentle_ground']
            ax.set_title(f"{sk} / {mk}\n{s['source_volume_m3']:.0f} m3; reach {s['reach_m']:.0f} m; "
                         f"{g['deposit_share'] * 100:.0f}% ends on the fan" + ('; LEFT WINDOW' if s['reached_window_edge'] else ''),
                         fontsize=7)
    fig.suptitle(f'Catchment {catchment}: D-Claw greatest flow depth (0.01 to 3 m, log). Black: source. Blue: DGGS Laharz runout, '
                 f'25 % volume. Green: mapped deposit. Sources down, materials across. Uncalibrated.', fontsize=9)
    fig.tight_layout(rect=(0, 0, 1, 0.985))
    fig.savefig(root / 'sweep.png', dpi=100)
    print(f"  {root / 'sweep.png'}")


def to_stack(name, catchment, scenario, prefix):
    """One run as layers of the site's grid stack, for the viewer:
      <prefix>_change  the change in the surface: deposit thickness at the end
                       minus what was laid on the source at the start. Negative
                       where ground was lost, positive where it was gained;
                       cells that changed by less than 1 cm are left empty.
      <prefix>_depth   the greatest flow depth at any time
      <prefix>_speed   the greatest flow speed at any time
    The last two only where the flow was ever at least 1 cm deep.

        model/debris_flow.py homer --layer <catchment> <scenario> <prefix>
    """
    import rasterio
    from common import write_grid
    site = load_site(name)
    C = json.loads((ROOT / 'sites' / name / 'models' / 'debris_flow.json').read_text())
    b, a, cell = C['catchments'][catchment]['window'], site['aoi'], site['cell_m']
    d = site['dir'] / 'debris_flow' / catchment / scenario
    S = json.loads((d / 'summary.json').read_text())
    rd = lambda k: np.maximum(rasterio.open(d / f'{k}.tif').read(1), 0)
    c0, r0 = round((b['xmin'] - a['xmin']) / cell), round((a['ymax'] - b['ymax']) / cell)

    def whole(block):
        full = np.full(site['shape'], np.nan, 'float32')
        full[r0:r0 + block.shape[0], c0:c0 + block.shape[1]] = block
        return full
    run = (f"One D-Claw run ({C['solver']}), UNCALIBRATED, an example and not a forecast or a reconstruction. "
           f"Source: {S['what']} ({S['source_volume_m3']:.0f} m3 over {S['source_area_m2']:.0f} m2, on today's ground). ")
    end = f" Scenario {scenario} in sites/{name}/models/debris_flow.json."
    change = rd('h_final') - rd('source_m')
    change[np.abs(change) < 0.01] = np.nan
    gain, loss = float(np.nansum(change[change > 0]) * cell * cell), float(-np.nansum(change[change < 0]) * cell * cell)
    write_grid(site, f'{prefix}_change', whole(change), label=f'Debris flow example, {catchment}: ground lost and gained', units='m',
               kind='diverging', ramp='change', display=[-1.5, 0.5],
               method=run + f"Shown: deposit thickness after {S['parameters']['t_final_s']} s minus the thickness laid on the source; "
                            f"purple is ground lost ({loss:.0f} m3), green ground gained ({gain:.0f} m3); changes under 1 cm are not shown." + end)
    print(f'  lost {loss:.0f} m3, gained {gain:.0f} m3')
    hmax = rd('h_max')
    reached = hmax >= 0.01
    write_grid(site, f'{prefix}_depth', whole(np.where(reached, hmax, np.nan)), label=f'Debris flow example, {catchment}: greatest flow depth',
               units='m', kind='log', display=[0.02, 3],
               method=run + f"Shown: the greatest depth of flow at any time in the {S['parameters']['t_final_s']} s of the run, where it was "
                            "ever at least 1 cm. On the source this includes the slab as it was laid." + end)
    write_grid(site, f'{prefix}_speed', whole(np.where(reached, rd('speed_max'), np.nan)), label=f'Debris flow example, {catchment}: greatest flow speed',
               units='m/s', display=[0, 12],
               method=run + f"Shown: the greatest speed of flow at any time in the {S['parameters']['t_final_s']} s of the run, where the flow "
                            "was ever at least 1 cm deep. Depth-averaged; the highest values are thin flow on the steep scars and are "
                            "the least reliable." + end)


if __name__ == '__main__':
    if '--layer' in sys.argv:
        to_stack(sys.argv[1], *sys.argv[3:6])
    else:
        main(*sys.argv[1:])
