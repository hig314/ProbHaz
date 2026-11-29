# ProbHaz: project guide

Probabilistic hazard mapping from geographic factors and Monte Carlo methods.
First site and first hazard: **shallow landslides around Homer, Alaska**.
The repository is public; `data/` and `local.json` are not in it.

## Where things stand (2026-11-28)

Built and checked in the browser: the whole prep pipeline and a first viewer
(3D terrain, statistic drape with a recolourable range, cursor probe, the
inventory with an age filter, a statistics card per scar, a terrain-against-
scars histogram whose brush highlights a range on the map).

Not built: draw-a-polygon sampling, the profile line, DGGS's deposits and
runouts in the histogram, any probabilistic model. On GitHub (hig314/ProbHaz).

DGGS model reproduced 2026-11-25 with the NRCS soil map (`prep/soil.py`,
SSURGO AK652 from Soil Data Access): 97.8 % of study-area land cells classed
as in their raster. Their dry-to-saturated rule is not published; the unit
weight used is FITTED to their raster (dry + 5 lb/ft3; group 1 = 124; groups
2-4 = 80, weakly constrained) and declared as such in the parameter file.
What still differs is slope (their 2019 lidar against the topobathy), not soil.

Edge diffusion, proof of concept 2026-11-26 (`model/edge_diffusion.py`,
`sites/homer/models/edge_diffusion.json`; Hig's idea: sharp convex edges as
the record of diffusion, nothing else on the slope interpreted). Maps the
rounding width of convex edges whose slope angle changes by >= 30 degrees,
then four readings of it. NOT calibrated, by instruction. First findings, to
be kept in mind before building on it: on the 2 m grid a sharp corner
measures 1.09 m wide, so kappa*t under 0.6 m2 is invisible; the width and
peak-curvature readings of the same model disagree by a median factor of 5;
edges beside scars under 75 years old are not reliably at the floor. So the
one-corner, one-age model does not describe most edges at this resolution.
Second pass, same day: edges are kept on the angle between their sides in
the plane perpendicular to the edge (`min_dihedral`, 5 degrees), while the
diffusion readings stay in the vertical plane (agreed with Hig). Each side's
slope is now read just beyond the rounded band, not at a fixed distance,
which is what lets short slopes above a gully be measured. CAUTION: this
measures the innermost kink, so widths came out much narrower than with
fixed windows (median 1.5 m against 2 to 6 m). Which of the two is the
"rounding" is an open question of method, not a detail. Gentle breaks with
5 cm of noise read too narrow in the synthetic check.
Paused 2026-11-28 after a review and a first dated chronosequence (is
diffusion a strong process here at all?): `notes/diffusion_2026-11-28.md`.
Main points: noise caps the measurable width on gentle edges; old permafrost-
era gully rims read as sharp as a ~100 yr edge (sigma ~2 m); ~18 ka features
read ~5 m, provisionally.

Site window, 2026-11-26: the north-west side of Kachemak Bay, Anchor Point
to the Fox / Sheep valley (806 km2 of land), cut by `aoi_polygon` in
`site.json` (a line drawn by eye down the bay; cells outside are empty in
every layer). The inventory study area is still the 2019 lidar footprint
(87.9 km2 of land), so frequency ratios are unchanged. Outside the DGGS soil
table (281 km2 of land) the factor of safety uses the default soil group.
North of about y = 6620 km the surface is 2008 lidar. Value tiles: 5.9 GB.
The droplet has about 3.7 GB free (96 % full, 2026-11-28); a block-storage
volume was discussed and not bought.

Debris-flow runout, proof of concept 2026-11-27/28 (`model/debris_flow.py`,
`sites/homer/models/debris_flow.json`; D-Claw 1.0.0 inside Clawpack 5.14.0,
outside this repository, at `claw` in `local.json`; executable built with
`make new` in its `dclaw/examples/radial_slide`). A slab laid on today's
ground over mapped scar polygons, one 2 m level, no entrainment. NOT
calibrated. Three catchments: `v` (small, a concave 10-to-3 degree cone),
`ChinaPoot` (East End Road; two 1964 tracks and the mapped 1964 deposit
dep-36), `Woodard` (the viewer example). Outputs in
`data/homer/debris_flow/<catchment>/<source>__<material>/`, one `sweep.png`
per catchment. `--layer <catchment> <scenario> <prefix>` writes a run into
the grid stack as `<prefix>_change` (ground lost and gained, purple-green
ramp `change`), `_depth` and `_speed`; then `prep/tiles.py`. Live in the
viewer: `df_woodard_*` (all 21 canyon scars at once, poorly drained).
Findings so far, to be kept in mind:
- Even a plain saturated soil slab (solids 0.62) leaves the canyon and
  deposits on the fan. Runout is set by volume and by how long pore pressure
  lasts (permeability `kref`: a hundredfold cut about doubles reach), hardly
  by water content, which drains in a minute or two at the default `kref`.
- Well-drained flows deposit at the fan head, 0.2 to 0.3 m thick wherever
  unconfined; poorly drained ones follow the incised channel, spill from it,
  and leave a thin veneer the length of the fan. The mapped 1964 deposit is
  matched by the well-drained runs (53 to 65 % covered) and missed by the
  poorly drained (14 %, though those ran before the dry-tolerance fix).
- Hig: the real fans have a uniform gradient (Bear Creek 2.3-2.9 degrees,
  Woodard 3.2-4.3, East End 4.4-5.9, each over 0.7 to 1.1 km), so deposit
  thickness should be even along the fan. No single run sheets a whole fan.
- Size segregation (D-Claw's coarse front) makes levees and a snout: it
  confines the flow, it does not spread it. Set aside by Hig.
Pitfalls already paid for:
- A qinit file for q element 4 is read as the solid FRACTION m, not h*m.
  The first sweep (27 Nov, morning) was void for this; none is written now
  and the run asserts the starting fraction.
- `dry_tolerance` at GeoClaw's 1 mm deletes the film a thin liquefied front
  sheds (a run kept 14 to 86 % of its volume). It is 0.1 mm now (99 %).
  Runs in `v` and `ChinaPoot` predate that: their poorly drained reach and
  cover are understated. They have not been rerun.
- Clawpack master does not build D-Claw; v5.14.0 does. The topography file
  is padded two cells so edge cells have ground.
- Solids in well-drained runs came out 12 % HIGH in one check; unexplained.
- Peak speeds of 28 to 40 m/s are thin flow off steep scars; not examined.
- A run takes 10 to 45 minutes (3 at once, 3 threads each).
Not done: entrainment, channel water or stored canyon fill as source, a
blocked channel (Hig's clogging idea), the two ChinaPoot fans separated in
the down-fan numbers, a run long enough to come to rest in Woodard.

Open questions for Hig:
- The **study area** (the denominator of every frequency ratio) is ASSUMED to
  be the 2019 lidar footprint; the report has no polygon.
- DGGS's FOS raster has codes 1 and 2 and no legend; named moderate / high
  from the report text and from which sits on steeper ground.
- The public DEM pyramid on R2 refuses other origins (CORS), so a GitHub
  Pages copy cannot read it until that origin is allowed or the page moves
  onto landslidescience.org. `serve.py` serves a local copy meanwhile.
- Value tiles total 1.1 GB for 15 layers. Fine locally; coarser steps or
  fewer layers before hosting.

## Hosting (built 2026-11-25)

The viewer is served at landslidescience.org `/probability/homer/` by that
repository's `probability` app (its docs/PROBABILITY.md). THIS repository is
the one source of the viewer: `publish/to_site.py homer` copies the JS, CSS,
the page body (between the `ph:body` markers in `viewer/index.html`) and the
data into the site checkout (`site_repo` in `local.json`); the data then goes
up with that repository's `manage.py probability_push homer --write`, and
code ships with its ordinary deploy. The page tells the viewer about itself
through `PH_CONFIG` (`title`, `sub`, `home`, `notice`).

## Hosting decisions (agreed 2026-11-25)

- Home: landslidescience.org **`/probability/`**, a category for site-specific
  projects at any scale; this one at `/probability/homer/` (lowercase, as the
  rest of that site). The word is deliberate: the aim is real probabilities,
  not "susceptibility".
- **One page template to start, written to be inherited.** A project may need
  its own tools or layout, so the shared page is a base template with blocks
  and a project overrides only what differs. In the viewer the same holds:
  shared modules, plus an optional per-site script.
- **An unpublished analysis sits behind sign-in**, in that site's existing
  accounts at the lowest role (`data_users`, which every new account gets).
  Consequence: its data must NOT go on the public R2 bucket, where anyone
  could read it past the gate. It is served by Django from the droplet, the
  way gated lidar is, and moves to R2 when the analysis is published.
- Layers: more are coming, so the work is on finding one's way between them
  (`layer_groups` in `site.json` groups the menu), not on cutting them down.
- The viewer's URL parameters become permanent once a link is shared
  (that site's rule: additive only). Settle the names before going public.

## Design rules (Hig's, 2026-11-25)

1. **Numbers from the native grid, pictures from tiles.** Every statistic is
   computed in Python on the site's 2 m UTM lattice. Web-Mercator tiles are for
   display only: a slope read off a resampled tile depends on the zoom.
2. **One aligned grid stack is the backbone.** `data/<site>/grid/*.tif` share
   one lattice and are registered in `grid/stack.json` (label, units, method,
   percentiles). The viewer shows that stack and the models read it.
3. **Probabilistic assumptions are explicit and tweakable.** When the hazard
   model is built, every assumed distribution (strength, soil depth, wetness,
   trigger recurrence, ...) is a named entry in one declared parameter file,
   with units, the distribution and where it came from. Nothing probabilistic
   is a constant inside the code. A run records its parameter file, seed and
   input stack versions, so a sensitivity study is: change an entry, rerun,
   compare two recorded runs.
4. **The hazard model must be able to drive landscape evolution.** The intended
   test of a model is whether topography like today's, canyon geometry in
   particular, emerges from the recurrence it infers. So the model is written
   as a function of a grid stack that returns failure rates and volumes per
   cell, with no dependence on the files or the viewer, so that an evolution
   loop can call it on a surface it is changing. The terrain statistics here
   are also the measures that comparison will use, which is why they are
   plain geometry with stated definitions.
5. **Standalone now, on landslidescience.org later.** The viewer is static
   files using the same parts as that site's `/lidar/` page (MapLibre,
   PMTiles, `maplibre-gl-demshade`), kept in self-contained modules with no
   build step so a later move is a copy, not a rewrite.
6. **A new site is a new `sites/<id>/site.json`**, not a code change. Machine
   paths go in `local.json` (gitignored), keyed from the site file.

## Layout

- `sites/homer/site.json`: AOI, CRS, DEM and inventory provenance, tide levels,
  statistic scales.
- `prep/`: offline Python, run in this order with `/opt/anaconda3/bin/python3`:
  (`soil.py`, run once before `model/dggs_fos.py`: the NRCS soil map -> `soil_group`.)
  1. `crop_dem.py`: the AOI window of the topobathy (read by index, never
     resampled) -> `bed`, `surface` (inland water at its surface), `cover`.
  2. `inventory.py`: the DGGS geodatabase -> `inventory/inventory.gpkg` (site
     CRS) and GeoJSON (EPSG:4326), with the modifications recorded.
  3. `terrain_stats.py [form|flow]`: slope at three scales, aspect, profile
     and tangential curvature, roughness, relief; D-infinity contributing
     area, wetness index, height above and distance to base level.
     Definitions and sign conventions are in its docstring.
  4. `context.py`: `study` (where the inventory could have recorded a
     landslide) and `dggs_fos` (DGGS's own susceptibility classes).
  5. `zonal.py`: per-scar and per-deposit statistics tables, and binned
     cell counts for terrain against scars by age (`zonal/`).
  6. `tiles.py`: the stack as value tiles (numbers, not colours) + `tiles.json`.
  Do not run two steps at once: each rewrites `grid/stack.json`.
- `model/`: hazard models, each a plain function of arrays plus a runner.
  `debris_flow.py` runs D-Claw from mapped scars (see above; needs `claw`
  in `local.json`).
  `dggs_fos.py` reproduces the DGGS factor of safety as a continuous layer
  (`fos_dggs`); its numbers are in `sites/homer/models/dggs_fos.json`. After
  a model run, rerun `prep/tiles.py homer <layers>` and `prep/zonal.py`.
- `data/<site>/`: built products. `work/` holds WhiteboxTools intermediates.
- `viewer/`: static page, no build step. `index.html` holds `PH_CONFIG`, the
  one place that says where data lives. `js/value_tiles.js` (the `valtile://`
  protocol: colours value tiles in the page, reads values back),
  `js/hist.js`, `js/app.js`; `vendor/` is a copy of `maplibre-gl-demshade`.
- `serve.py`: dev server with HTTP Range. `./serve.py` then
  http://localhost:8765/viewer/ . Check JS with `node --check`.

## Data

- **Surface**: KBay Topobathy v01 (`kbay_topobathy_v1`), the landslidescience.org
  composite, 2 m, NAD83(2011) / UTM 5N, NAVD88. A v2 is being built in
  `landslidescience-topobathy`; the DEM is named in `site.json` so a new
  version is a rerun of `prep/`.
- **Inventory**: Salisbury (2024), DGGS RI 2024-3, doi:10.14509/31155. Scars
  from air photos are dated only to the interval between photo sets. DGGS's
  licence: name the source and describe modifications (`inventory.json` does).
  Any published copy must carry both.

## Working here

- Python is `/opt/anaconda3/bin/python3` (rasterio, fiona, shapely, scipy,
  whitebox; no geopandas, pyproj or numba). GDAL tools come with QGIS.
- Check a numerical routine against an analytic case before running it on the
  DEM, and report the check.
- Hig is the domain expert (geomorphology). A result Hig calls
  physically wrong is wrong: find the mechanism rather than tuning.
- Related code to borrow from, not edit: `../landslidescience` (the `/lidar/`
  viewer, `dem_read.js`, `tools/terrain/`), `../maplibre-gl-demshade`,
  `../geomorph_sandbox` (process models).
