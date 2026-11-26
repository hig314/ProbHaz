#!/opt/anaconda3/bin/python3
"""The NRCS soil map for the site, and each cell's DGGS soil group.

    prep/soil.py [site]            fetch (once), then build
    prep/soil.py [site] --refetch  ask the service again

Source: USDA NRCS Soil Survey Geographic database (SSURGO), read from the Soil
Data Access service (sdmdataaccess.sc.egov.usda.gov) as the map-unit polygons
that touch the site window. Here that is survey area AK652, Western Kenai
Peninsula Area, the survey the DGGS report used. Public domain.

The request carries the window's bounding box and nothing else. The raw
answers are kept in data/<site>/soil_src/ so a rebuild does not ask again.

Writes:
  soil_src/*.json        the service's answers, as received
  soil/soil.gpkg         the polygons in the site CRS: musym, mukey, muname, group
  soil/soil.json         map units found, their area, and which have no group
  grid/soil_group.tif    the DGGS table 1 group of each cell (0 = no group)

A map unit symbol the report's table does not list gets group 0; the model
then uses its default group there and says so.
"""
import json
import sys
import time
import urllib.request

import fiona
import numpy as np
import shapely
from fiona.transform import transform
from rasterio.features import rasterize
from rasterio.warp import transform_bounds
from shapely import wkt as shp_wkt
from shapely.geometry import mapping

from common import ROOT, load_site, read_grid, write_grid

SDA = 'https://sdmdataaccess.sc.egov.usda.gov/Tabular/post.rest'
DLON, DLAT = 0.1, 0.05     # the window is asked for in pieces this big: the service caps the size of one answer


def ask(query):
    req = urllib.request.Request(SDA, data=json.dumps({'query': query, 'format': 'JSON+COLUMNNAME'}).encode(),
                                 headers={'Content-Type': 'application/json', 'User-Agent': 'python-urllib'})
    for attempt in range(3):
        try:
            return json.loads(urllib.request.urlopen(req, timeout=300).read())
        except Exception as e:           # a slow or failed answer: wait, then once more
            if attempt == 2:
                raise
            print(f'    retry after: {e}')
            time.sleep(10)


def fetch(site, src, refetch):
    """Ask for the window in pieces on a fixed lattice of longitude and
    latitude (DLON x DLAT), each kept under the name of its own corner: a
    larger window later asks only for the pieces it does not have. Files from
    an earlier tiling (mupolygon_<i>_<j>.json) are still read."""
    import math
    b = site['aoi']
    x0, y0, x1, y1 = transform_bounds(site['crs'], 'EPSG:4326', b['xmin'], b['ymin'], b['xmax'], b['ymax'], densify_pts=21)
    for i in range(math.floor(x0 / DLON), math.ceil(x1 / DLON)):
        for j in range(math.floor(y0 / DLAT), math.ceil(y1 / DLAT)):
            a, c, d, e = round(i * DLON, 4), round((i + 1) * DLON, 4), round(j * DLAT, 4), round((j + 1) * DLAT, 4)
            f = src / f'mupolygon_lon{a}_lat{d}.json'
            if f.exists() and not refetch:
                continue
            box = f'POLYGON(({a} {d},{c} {d},{c} {e},{a} {e},{a} {d}))'
            t0 = time.time()
            r = ask("SELECT P.mupolygonkey, P.mukey, P.musym, P.areasymbol, P.mupolygongeo.STAsText() AS wkt "
                    f"FROM mupolygon AS P WHERE P.mupolygongeo.STIntersects(geometry::STGeomFromText('{box}', 4326)) = 1")
            f.write_text(json.dumps(r))
            print(f'    piece {a},{d}: {max(0, len(r.get("Table", [])) - 1)} polygons, {time.time() - t0:.0f} s', flush=True)
            time.sleep(1)
    rows = {}
    for f in sorted(src.glob('mupolygon_*.json')):
        for row in json.loads(f.read_text()).get('Table', [])[1:]:
            rows[row[0]] = row
    names = src / 'mapunit.json'
    muname = {r[0]: r[2] for r in json.loads(names.read_text()).get('Table', [])[1:]} if names.exists() else {}
    if refetch or {r[1] for r in rows.values()} - set(muname):
        keys = ','.join(sorted({r[1] for r in rows.values()}))
        names.write_text(json.dumps(ask(f'SELECT mukey, musym, muname FROM mapunit WHERE mukey IN ({keys})')))
        muname = {r[0]: r[2] for r in json.loads(names.read_text()).get('Table', [])[1:]}
    return rows, muname


def main(name='homer', *flags):
    site = load_site(name)
    src = site['dir'] / 'soil_src'
    out = site['dir'] / 'soil'
    src.mkdir(exist_ok=True)
    out.mkdir(exist_ok=True)
    rows, muname = fetch(site, src, '--refetch' in flags)
    P = json.loads((ROOT / 'sites' / site['id'] / 'models' / 'dggs_fos.json').read_text())
    group = {mu: g['group'] for g in P['soil']['groups'] for mu in g['map_units']}

    def to_site(xy):
        x, y = transform('EPSG:4326', site['crs'], xy[:, 0].tolist(), xy[:, 1].tolist())
        return np.column_stack([x, y])

    feats, units = [], {}
    for key, mukey, musym, area, wkt in rows.values():
        g = shapely.transform(shp_wkt.loads(wkt), to_site)
        feats.append((dict(mupolygonkey=str(key), mukey=str(mukey), musym=str(musym), areasymbol=area,
                           muname=muname.get(mukey), group=group.get(str(musym), 0)), g))
    shapes = [(mapping(g), p['group']) for p, g in feats if p['group']]
    grp = rasterize(shapes, out_shape=site['shape'], transform=site['transform'], dtype='uint8') if shapes \
        else np.zeros(site['shape'], 'uint8')
    mapped = rasterize([mapping(g) for _, g in feats], out_shape=site['shape'], transform=site['transform'], dtype='uint8')

    gpkg = out / 'soil.gpkg'
    gpkg.unlink(missing_ok=True)
    schema = {'geometry': 'MultiPolygon', 'properties': dict(mupolygonkey='str', mukey='str', musym='str',
                                                             areasymbol='str', muname='str', group='int')}
    with fiona.open(gpkg, 'w', driver='GPKG', layer='soil', crs=site['crs'], schema=schema) as dst:
        for p, g in feats:
            gm = mapping(g)
            if gm['type'] == 'Polygon':
                gm = {'type': 'MultiPolygon', 'coordinates': [gm['coordinates']]}
            dst.write({'type': 'Feature', 'properties': p, 'geometry': gm})
            u = units.setdefault(p['musym'], dict(musym=p['musym'], muname=p['muname'], group=p['group'], polygons=0, km2=0.0))
            u['polygons'] += 1
            u['km2'] = round(u['km2'] + g.area / 1e6, 3)

    land = (read_grid(site, 'cover') == 1) & (read_grid(site, 'study') == 1)
    cell2 = site['cell_m'] ** 2 / 1e6
    report = {'source': 'USDA NRCS SSURGO via Soil Data Access, map-unit polygons touching the site window',
              'survey_areas': sorted({p['areasymbol'] for p, _ in feats}), 'polygons': len(feats),
              'study_land_km2': round(float(land.sum()) * cell2, 2),
              'study_land_with_soil_map_km2': round(float((land & (mapped == 1)).sum()) * cell2, 2),
              'study_land_with_dggs_group_km2': round(float((land & (grp > 0)).sum()) * cell2, 2),
              'units': sorted(units.values(), key=lambda u: -u['km2'])}
    (out / 'soil.json').write_text(json.dumps(report, indent=1))
    print(f"  {len(feats)} polygons, {len(units)} map units, survey {report['survey_areas']}")
    print(f"  study-area land: {report['study_land_km2']} km2; with a soil polygon {report['study_land_with_soil_map_km2']}; "
          f"with a DGGS group {report['study_land_with_dggs_group_km2']}")
    nog = [u for u in report['units'] if not u['group']]
    if nog:
        print('  map units with no group in the report\'s table 1: ' + '; '.join(f"{u['musym']} {u['muname']} ({u['km2']} km2)" for u in nog))
    g_by = {g['group']: g for g in P['soil']['groups']}
    write_grid(site, 'soil_group', grp, label='Soil group (DGGS table 1)', units='class', kind='class',
               classes={str(k): f"{k}: {v['dry_unit_weight_lb_ft3']} lb/ft3 dry, {v['series'] or v['soil_type']}"
                        for k, v in g_by.items()},
               method='USDA NRCS SSURGO map-unit polygons (Soil Data Access), each given the dry-unit-weight group of '
                      'its map unit symbol in table 1 of ' + P['source'] + ' 0 = no soil polygon, or a symbol the table does not list.')


if __name__ == '__main__':
    main(*(sys.argv[1:] or ['homer']))
