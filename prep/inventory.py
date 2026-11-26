#!/opt/anaconda3/bin/python3
"""Step 1b: the DGGS RI 2024-3 geodatabase as plain layers.

    prep/inventory.py [site]

Writes data/<site>/inventory/:
  inventory.gpkg     four layers in the site CRS, for the zonal statistics
  <layer>.geojson    the same in EPSG:4326, for the viewer
  inventory.json     counts, provenance and the modifications made

Layers: scars (slope failures mapped from air photos, dated to the interval
between two photo sets), scarps (lines from the 2019 lidar), deposits
(polygons from the 2019 lidar), runouts (LaharZ debris-flow zones; the
geodatabase holds one feature class per catchment, joined here into one layer
with the class name kept as `catchment`).

Modifications, all recorded in inventory.json because DGGS's licence asks for
them: Z and M dropped from the scars; an `id` added (layer prefix + the
feature's position in the publisher's feature class); the scars' `Age` text
also parsed into `t0`/`t1` years; runout classes joined. No geometry is moved
or simplified.
"""
import json
import re
import sys

import fiona
import numpy as np
import shapely
from fiona.transform import transform
from shapely.geometry import mapping, shape
from shapely import force_2d

from common import load_site, local_path

MAIN = {'scars_photo': ('scars', 'scar'), 'scarps_lidar': ('scarps', 'scarp'),
        'deposits_lidar': ('deposits', 'dep')}


def age_years(text):
    """'1952-1975' -> (1952, 1975); 'pre1952' -> (None, 1952); '1964' ->
    (1964, 1964); anything else (unknown, blank) -> (None, None)."""
    t = (text or '').strip()
    m = re.fullmatch(r'(\d{4})-(\d{4})', t)
    if m:
        return int(m[1]), int(m[2])
    m = re.fullmatch(r'pre(\d{4})', t)
    if m:
        return None, int(m[1])
    if re.fullmatch(r'\d{4}', t):
        return int(t), int(t)
    return None, None


def lonlat(site, g):
    """The geometry in EPSG:4326 as a plain GeoJSON geometry, to 7 decimals
    (about a centimetre). Done on the coordinate arrays: fiona's
    transform_geom hands back an object whose `type` came out empty here,
    which MapLibre rejects as invalid GeoJSON."""
    def f(xy):
        lon, lat = transform(site['crs'], 'EPSG:4326', xy[:, 0].tolist(), xy[:, 1].tolist())
        return np.round(np.column_stack([lon, lat]), 7)
    return mapping(shapely.transform(g, f))


def main(name='homer'):
    site = load_site(name)
    gdb = local_path(site['inventory']['local_keys']['gdb'])
    out = site['dir'] / 'inventory'
    out.mkdir(exist_ok=True)
    layers = {k: [] for k in ('scars', 'scarps', 'deposits', 'runouts')}

    for lname in fiona.listlayers(gdb):
        with fiona.open(gdb, layer=lname) as src:
            assert src.crs.to_epsg() == int(site['crs'].split(':')[1]), (lname, src.crs)
            for i, f in enumerate(src):
                p = {k: v for k, v in dict(f['properties']).items()}
                g = force_2d(shape(f['geometry']))
                if lname in MAIN:
                    key, prefix = MAIN[lname]
                    props = {'id': f'{prefix}-{i + 1}', 'age': (p.get('Age') or '').strip() or None}
                    if key == 'scars':
                        props['t0'], props['t1'] = age_years(p.get('Age'))
                    if key == 'scarps':
                        props['name'] = (p.get('Name') or '').strip() or None
                        props['scarp_type'] = p.get('scarp_type')
                        props['length_m'] = round(g.length, 1)
                    else:
                        props['area_m2'] = round(g.area, 1)
                else:
                    key = 'runouts'
                    props = {'id': f'run-{lname}-{i + 1}', 'catchment': lname,
                             'value': p.get('Value'), 'area_m2': round(g.area, 1)}
                layers[key].append((props, g))

    gpkg = out / 'inventory.gpkg'
    gpkg.unlink(missing_ok=True)
    summary = {}
    for key, feats in layers.items():
        gtype = 'MultiLineString' if key == 'scarps' else 'MultiPolygon'
        ptypes = {}
        for props, _ in feats:
            for k, v in props.items():
                if v is not None:
                    ptypes[k] = {str: 'str', int: 'int', float: 'float'}[type(v)]
        schema = {'geometry': gtype, 'properties': {k: ptypes.get(k, 'str') for k in feats[0][0]}}
        with fiona.open(gpkg, 'w', driver='GPKG', layer=key, crs=site['crs'], schema=schema) as dst:
            for props, g in feats:
                gm = mapping(g)
                if not gm['type'].startswith('Multi'):
                    gm = {'type': 'Multi' + gm['type'], 'coordinates': [gm['coordinates']]}
                dst.write({'type': 'Feature', 'properties': props, 'geometry': gm})
        fc = {'type': 'FeatureCollection', 'features': [
            {'type': 'Feature', 'id': n, 'properties': props,
             'geometry': lonlat(site, g)}
            for n, (props, g) in enumerate(feats, 1)]}
        (out / f'{key}.geojson').write_text(json.dumps(fc, separators=(',', ':')))
        summary[key] = {'features': len(feats)}
        if key != 'scarps':
            summary[key]['area_m2'] = round(sum(g.area for _, g in feats))
        print(f'  {key}: {len(feats)} features')

    ages = {}
    for props, g in layers['scars']:
        a = ages.setdefault(props['age'], {'n': 0, 'area_m2': 0.0})
        a['n'] += 1
        a['area_m2'] = round(a['area_m2'] + g.area, 1)
    summary['scars']['by_age'] = ages
    summary['runouts']['catchments'] = len({p['catchment'] for p, _ in layers['runouts']})
    for k, v in sorted(ages.items(), key=lambda kv: (kv[0] or '')):
        print(f'    {k}: {v["n"]} scars, {v["area_m2"] / 1e4:.1f} ha')
    inv = site['inventory']
    (out / 'inventory.json').write_text(json.dumps({
        'source': inv['citation'], 'url': inv['url'], 'licence': inv['licence'],
        'modifications': 'Z and M values dropped from the scars; an id added to every feature; the '
                         "scars' Age text also parsed into t0/t1 years; the per-catchment runout "
                         'feature classes joined into one layer with the class name as `catchment`; '
                         'GeoJSON copies reprojected to EPSG:4326. No geometry moved or simplified.',
        'layers': summary}, indent=1))


if __name__ == '__main__':
    main(*sys.argv[1:])
