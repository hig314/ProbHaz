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
catchment, compare.png, of every scenario against DGGS's Laharz runouts and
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
    _tt3(rundir / 'hm0.tt3', source * P['m0'], x0, y0, cell)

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
    g.dry_tolerance, g.friction_forcing, g.manning_coefficient, g.friction_depth = 1e-3, True, P['manning_n'], 1e6
    r.refinement_data.variable_dt_refinement_ratios = True
    r.topo_data.topofiles.append([3, str(rundir / 'ground.tt3')])
    r.qinitdclaw_data.qinitfiles.append([3, 1, str(rundir / 'h0.tt3')])
    r.qinitdclaw_data.qinitfiles.append([3, 4, str(rundir / 'hm0.tt3')])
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
    fo.q_out_vars = [1, 2, 3, 4]
    r.fgout_data.fgout_grids.append(fo)
    d = r.dclaw_data
    for k in ('rho_f', 'rho_s', 'm_crit', 'm0', 'mref', 'kref', 'phi', 'delta', 'mu', 'alpha_c', 'c1', 'sigma_0'):
        setattr(d, k, P[k])
    d.src2method, d.alphamethod, d.segregation, d.beta_seg, d.chi0, d.chie = 2, 1, 0, 0.0, 0.5, 0.5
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
    res['h_final'] = np.asarray(f.q[0], 'float32').T[::-1]
    res['hm_final'] = np.asarray(f.q[3], 'float32').T[::-1]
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


def main(name='homer', catchment=None, only=None):
    import fiona
    from rasterio.features import rasterize
    from rasterio.transform import from_origin
    from shapely.geometry import mapping, shape
    site = load_site(name)
    C = json.loads((ROOT / 'sites' / name / 'models' / 'debris_flow.json').read_text())
    catchment = catchment or C['default_catchment']
    K = C['catchments'][catchment]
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
    from shapely.geometry import box
    deposits = [d for d in deposits if d.intersects(box(b['xmin'], b['ymin'], b['xmax'], b['ymax']))]
    out_root = site['dir'] / 'debris_flow' / catchment
    done = {}
    for sname, S in C['scenarios'].items():
        if S.get('catchment', catchment) != catchment or (only and sname != only):
            continue
        p = dict(v, **S.get('set', {}))
        src_mask = burn([scars[i][1] for i in S['scars']])
        source = np.where(src_mask, p['source_depth_m'], 0).astype('float32')
        vol0 = float(source.sum() * cell * cell)
        out = out_root / sname
        out.mkdir(parents=True, exist_ok=True)
        print(f'{sname}: scars {S["scars"]}, {src_mask.sum() * cell * cell:.0f} m2 x {p["source_depth_m"]} m = {vol0:.0f} m3', flush=True)
        r = simulate(ground, source, cell, p, out / 'run', x0=b['xmin'], y0=b['ymin'])
        dg = np.abs(r['ground_seen'] - ground)       # the solver averages the ground over each cell: a slight smoothing
        assert np.median(dg) < 0.1 and dg.max() < 3, ('the solver did not see the ground as given', np.median(dg), dg.max())
        wet = r['h_max'] >= p['arrival_depth_m']
        moved = wet & ~src_mask
        still = r['speed_final'][r['h_final'] > 0.01]
        slope = read_block(site, 'slope_6m', win)
        summ = dict(scenario=sname, catchment=catchment, scars=S['scars'], ages=[scars[i][0]['age'] for i in S['scars']],
                    parameters=p, source_area_m2=float(src_mask.sum() * cell * cell), source_volume_m3=vol0,
                    volume_series=r['series'], wall_s=round(r['wall_s'], 1),
                    volume_end_over_start=round(r['series'][-1][1] / vol0, 4),
                    left_on_source_fraction=round(float(r['h_final'][src_mask].sum() * cell * cell / vol0), 3),
                    inundated_m2=float(wet.sum() * cell * cell), inundated_outside_source_m2=float(moved.sum() * cell * cell),
                    h_max_m=round(float(np.nanmax(r['h_max'])), 2), speed_max_m_s=round(float(np.nanmax(r['speed_max'])), 1),
                    still_moving_at_end_m_s=round(float(np.percentile(still, 95)), 3) if still.size else 0.0,
                    reached_window_edge=bool(wet[0].any() or wet[-1].any() or wet[:, 0].any() or wet[:, -1].any()),
                    lowest_reach_m=round(float(ground[wet].min()), 1), source_top_m=round(float(ground[src_mask].max()), 1),
                    deposit_slope_deg_p50=round(float(np.median(slope[(r['h_final'] > 0.05) & ~src_mask])), 1)
                    if ((r['h_final'] > 0.05) & ~src_mask).any() else None,
                    ground_smoothing_m=dict(p50=round(float(np.median(dg)), 3), p99=round(float(np.percentile(dg, 99)), 3), max=round(float(dg.max()), 2)),
                    overlap={})
        for val, poly in laharz.items():
            m = burn([poly])
            summ['overlap'][f'laharz_{val}'] = dict(their_m2=float(m.sum() * cell * cell),
                                                    their_share_reached=round(float((m & wet).sum() / max(1, m.sum())), 3),
                                                    our_share_inside=round(float((m & moved).sum() / max(1, moved.sum())), 3))
        if deposits:
            m = burn(deposits)
            summ['overlap']['mapped_deposits'] = dict(their_m2=float(m.sum() * cell * cell),
                                                      their_share_reached=round(float((m & wet).sum() / max(1, m.sum())), 3))
        (out / 'summary.json').write_text(json.dumps(summ, indent=1))
        for k in ('h_max', 'speed_max', 'arrival_s', 'h_final'):
            write_tif(out / f'{k}.tif', np.where(r['h_max'] >= 1e-3, r[k], np.nan), tr, site['crs'])
        write_tif(out / 'source_m.tif', source, tr, site['crs'])
        print(f"  {summ['wall_s']} s; volume end/start {summ['volume_end_over_start']}; left on the source "
              f"{summ['left_on_source_fraction']}; reached {summ['inundated_outside_source_m2']:.0f} m2 beyond the source, "
              f"down to {summ['lowest_reach_m']} m (source top {summ['source_top_m']} m); h max {summ['h_max_m']} m, "
              f"speed max {summ['speed_max_m_s']} m/s; still moving {summ['still_moving_at_end_m_s']} m/s; "
              f"edge {summ['reached_window_edge']}; overlap {summ['overlap']}", flush=True)
        done[sname] = (r, src_mask, summ)
    if done and not only:
        picture(out_root / 'compare.png', ground, cell, b, done, laharz, deposits, catchment)


def picture(path, ground, cell, b, done, laharz, deposits, catchment):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib.colors import LightSource, LogNorm
    ext = (b['xmin'], b['xmax'], b['ymin'], b['ymax'])
    hs = LightSource(315, 45).hillshade(ground.astype('float64'), dx=cell, dy=cell, vert_exag=1)
    n = len(done)
    cols = min(n, 3)
    rows = -(-n // cols)
    asp = (b['ymax'] - b['ymin']) / (b['xmax'] - b['xmin'])
    fig, axs = plt.subplots(rows, cols, figsize=(6.2 * cols, 6.2 * asp * rows + 0.6), squeeze=False)
    for ax in axs.ravel():
        ax.axis('off')
    for ax, (sname, (r, src, s)) in zip(axs.ravel(), done.items()):
        ax.axis('on')
        ax.imshow(hs, extent=ext, cmap='gray', vmin=0, vmax=1)
        im = ax.imshow(np.where(r['h_max'] >= 0.01, r['h_max'], np.nan), extent=ext, cmap='magma_r',
                       norm=LogNorm(0.01, 3), alpha=0.85)
        ax.contour(np.linspace(ext[0], ext[1], src.shape[1]), np.linspace(ext[3], ext[2], src.shape[0]), src.astype(float),
                   [0.5], colors='k', linewidths=1.2)
        for val, ls in (('5', ':'), ('10', '--'), ('25', '-')):
            if val in laharz:
                for g in getattr(laharz[val], 'geoms', [laharz[val]]):
                    ax.plot(*g.exterior.xy, color='#1f6fb4', ls=ls, lw=1.3)
        for d in deposits:
            for g in getattr(d, 'geoms', [d]):
                ax.plot(*g.exterior.xy, color='#1a8a3a', lw=1.5)
        ax.set_title(f"{sname}\n{s['source_volume_m3']:.0f} m3; {s['inundated_outside_source_m2']:.0f} m2 beyond the source", fontsize=9)
        ax.tick_params(labelsize=6)
        fig.colorbar(im, ax=ax, shrink=0.6, label='greatest depth, m')
    fig.suptitle(f'Catchment {catchment}: D-Claw greatest flow depth. Black: source scar(s). Blue: DGGS Laharz runout at 5 / 10 / 25 % '
                 f'(dotted / dashed / solid). Green: mapped deposit. Uncalibrated.', fontsize=9)
    fig.tight_layout()
    fig.savefig(path, dpi=110)
    print(f'  {path}')


if __name__ == '__main__':
    main(*sys.argv[1:])
