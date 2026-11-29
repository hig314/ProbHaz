# Is diffusion a strong process here? Notes, 2026-11-28 (paused)

Exploratory. Nothing here is in the grid stack or the viewer. Scripts are in
`notes/diffusion_2026-11-28/`, figures and intermediates in
`data/homer/notes/diffusion_2026-11-28/` (not in the repository).

## The question (Hig)

Old gullies being captured by younger canyons look smooth: the young canyon
is full of sharp ridges and hollows, the old gully is not. But their crests
are about as sharp as the young ones. Hig's hypothesis: the old gullies formed
**while permafrost was present**. The sealed ground meant surface water and
debris flows evacuated them, perhaps with faster breakdown of the Tertiary
bedrock. Their smoothness is inherited from that regime, not made by
diffusion. Aim: a convincing **negative** result, that diffusion is not a strong
process in this terrain.

The argument: diffusion damps wavelength lambda by exp(-4 pi^2 kappa t / lambda^2),
so it cannot erase 20 to 40 m ridge-and-hollow texture (kappa*t ~ 10 m2) without
rounding every edge to sigma = sqrt(2 kappa t) ~ 4.5 m first. Sharp crests on a
smooth surface = smoothness not by diffusion.

## Review of `model/edge_diffusion.py` (the edge_* layers)

- Clean synthetic edges are recovered well; the grid floor is sigma 1.09 m
  (kappa*t < 0.6 m2 invisible).
- **Noise sets the "innermost kink" width on gentle edges.** The band is grown
  from the sharpest curvature, which on a broad gentle edge is a noise spike.
  A 6 degree break of sigma 6 m with 5 cm noise reads 2.75 m. Rough ceiling:
  sigma_max ~ dS / (2.5 x curvature noise), ~3 m for a 6 degree break. Gentle
  edges (33 % of the map) read young because they cannot read old. This
  likely explains most of the 1.5 m against 2 to 6 m gap.
- `kt_peak` is at the floor for most edges: noise in a one-sample maximum.
  The "factor of 5" disagreement is mostly that, not a model failure.
- `asym` centres on 1 with wide spread; the retreat reading is not yet usable.
- Suggested: measure the DEM's real noise; a censoring ceiling per dS; replace
  threshold crossings by a least-squares erf-step fit (with sigma's standard
  error); fit at two window sizes and map the ratio as a "single corner?" test.
- `convex_6m` is only the per-cell screen, not an age.

## Measurement 1: the canyon pair (59.743, -151.207; 2008 lidar)

The edge layer misses the old gully rims (too broad and gentle for the crest
detector). Instead: DEM rotated 42 degrees so five old gullies run along rows,
cross-sections every 2 m, aligned on the thalweg; each rim fitted with a
diffused corner (`rimfit.py`).

- Check (`rimcheck.py`): sigma 1 to 5 m recovered to 0.2 m at 5 cm noise; a
  sharp rim reads ~0.6 m (the cell's blur).
- Old gullies: V-shaped, 20 to 28 m deep, **planar sidewalls 33 to 42
  degrees**, flat upper surface, sharp V thalweg.
- Rim sigma, 1,037 good fits: **median 2.0 m** (IQR 1.2 to 2.9, p90 3.75). The
  rejected fits have a similar median (1.9 m), so the filter is not selecting sharp ones.
- kappa*t ~ 1.8 m2 (IQR 0.5 to 4). **If inactive 10 kyr, kappa <~ 2e-4 m2/yr**,
  an upper bound (any inherited rounding or lidar blur lowers it). Humid
  forested soil-mantled slopes are mostly 1e-3 to 1e-2; 3e-3 over 10 kyr
  would give sigma ~8 m.
- Material reading: walls standing at 33 to 42 degrees for millennia means
  cohesive or compact material (till or weakly lithified Kenai Group), with
  a thin mobile layer. Low kappa with high fluvial erodibility is the
  badland combination (high K / kappa: fine, sharp dissection), consistent
  with the young canyon's texture.

## Measurement 2: a dated chronosequence (Hig's points)

Hig chose places with relatively sharp features likely shaped by diffusion
more than anything else. Ages are Hig's estimates.

| Feature | lat, lon | age | lidar |
|---|---|---|---|
| knife-edge between canyon branches (active S, young N) | 59.75836, -151.16956 | ~100 yr | 2008 |
| permafrost-era gully | 59.76349, -151.17487 | ~10 ka? (speculative) | 2008 |
| ice-marginal gully (far from the dropline) | 59.76681, -151.16514 | ~18 ka | 2008 |
| similar | 59.79051, -151.11939 | ~18 ka | 2008 |
| similar | 59.79480, -151.10928 | ~18 ka | 2008 |
| moraine | 59.74328, -151.40087 | ~18 ka or more | 2008 |
| moraine | 59.66400, -151.58032 | ~18 ka or more | 2019 |
| moraine | 59.66828, -151.67401 | ~18 ka or more | 2019 |

Hig: frost action is plausibly significant here; tree throw may have been
limited if the forest was absent for much of the Holocene (uncertain).

Automatic fitter (`crestfit.py`: crest cells within 120 m, 3-line stacked
profile, corner fit; checked by `crestcheck.py`, within 0.1 m for sigma 1 to
6 m, a sharp crest reads 0.6 to 0.8 m). Run by `sites.py`. **Provisional, few
fits:**

| Feature | sigma median | fits |
|---|---|---|
| knife-edge ~100 yr | 1.9 m | 13, one stretch |
| permafrost gully | 1.6 m (2.0 m at the canyon pair) | 88 |
| ice-marginal 1 / 2 / 3 | 2.7 / 5.1 / 5.3 m | 7 / 9 / 20 |
| moraine 1 | 5.4 m | 15 |
| moraines 2, 3 | none usable | 0 / 1 |

Most crest cells at the old sites fail: a broad, curved crest is not one
corner with straight sides (misfit 0.3 to 0.4 m, large standard error on sigma).
Fits without the quality filter also centre on 4.2 to 4.6 m there.

Reading, if it holds:
- A ~100 yr edge already reads ~2 m (not the 0.7 m floor): the fresh baseline
  in this lidar.
- **The permafrost gullies cannot be told apart from the 100 yr edge**:
  kappa*t since they formed <~ 1.6 m2, whatever their age. This is the clean
  negative result.
- The ~18 ka features read ~5 m: kappa*t ~ 10 m2, kappa ~ 6e-4 averaged over 18 ka.
- One constant kappa cannot give both. Three explanations, each testable:
  1. rounding mostly in late-glacial periglacial time (frost), small Holocene
     kappa; the gullies formed late in that period or held sharp while frozen;
  2. the old features were never sharp (moraines are built rounded; channel
     rims rounded by the flow). Test: diffusion rounds every convex break on
     a surface alike, so a broad crest beside sharp secondary breaks on the
     same moraine is form, not diffusion;
  3. the gullies are much younger than 10 ka (a few kyr at most at 6e-4).

## When this is picked up again

1. Trace each feature (two to four points along a crest or rim, from Hig, or
   traced and corrected) and use stacked sections perpendicular to the trace
   (the method of measurement 1). The automatic crest finder is not good
   enough on irregular features.
2. A clean stretch of the knife-edge for the fresh baseline (now 13 fits).
3. Moraines: fit a whole diffused ridge (triangle or trapezoid), not one corner,
   once sigma nears the crest half-width.
4. Explanation 2's test: sigma of secondary breaks against the main crest.
5. The Woodard pair (59.66157, -151.52568, 2019 lidar), not yet measured.
6. Spectral test (old/young power ratio should be a Gaussian low-pass in k^2
   if diffusion did the smoothing) and forward diffusion of a young patch
   to the measured kappa*t.
7. The edge_* layer fixes listed in the review above.
