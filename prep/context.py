#!/opt/anaconda3/bin/python3
"""Step 1c: two layers that put the inventory in context.

    prep/context.py [site]

  study     1 where the inventory could have recorded a landslide. Counting
            landslide cells against all terrain needs the ground that was
            LOOKED AT as the denominator, not the whole window. ASSUMED here
            to be the footprint of the 2019 DGGS lidar the scarps and
            deposits were mapped on (the report gives no study-area polygon).
  dggs_fos  DGGS's shallow-landslide factor-of-safety classes at saturated
            conditions (sheet 2 of the report), brought from their 0.5 m grid
            to the site lattice by the most common class in each cell.
"""
import json
import sys

import numpy as np
import rasterio
from fiona.transform import transform_geom
from rasterio.features import rasterize
from rasterio.warp import Resampling, reproject

from common import load_site, local_path, read_grid, write_grid


def main(name='homer'):
    site = load_site(name)
    inv = site['inventory']

    cat = json.loads(open(local_path(inv['study_area']['local_key'])).read())
    geoms = [transform_geom('EPSG:4326', site['crs'], f['geometry']) for f in cat['features']
             if f['properties'].get('id') == inv['study_area']['catalog_id']]
    assert geoms, 'study-area footprint not found in the catalogue'
    study = rasterize(geoms, out_shape=site['shape'], transform=site['transform'], dtype='uint8')
    cover = read_grid(site, 'cover')
    print(f"  study area: {study.sum() * site['cell_m'] ** 2 / 1e6:.1f} km2, "
          f"{((study == 1) & (cover == 1)).sum() * site['cell_m'] ** 2 / 1e6:.1f} km2 of it land")
    write_grid(site, 'study', study, label='Inventory study area', units='class', kind='class',
               classes={'1': 'inside'}, method=inv['study_area']['note'])

    with rasterio.open(local_path(inv['local_keys']['fos'])) as src:
        fos = np.zeros(site['shape'], 'uint8')
        reproject(rasterio.band(src, 1), fos, dst_transform=site['transform'], dst_crs=site['crs'],
                  resampling=Resampling.mode)
    slope = read_grid(site, 'slope_6m')
    for c in (1, 2):
        m = fos == c
        print(f'  FOS class {c}: {m.sum() * site["cell_m"] ** 2 / 1e6:.2f} km2, slope_6m quartiles',
              np.nanpercentile(slope[m], [25, 50, 75]).round(1))
    write_grid(site, 'dggs_fos', fos, label='DGGS shallow susceptibility (factor of safety)', units='class',
               kind='class', classes=inv['fos_classes'],
               method=f"{inv['citation']} Sheet 2 raster, most common class of the 0.5 m cells in each "
                      f"{site['cell_m']:g} m cell. Unmodified otherwise.")


if __name__ == '__main__':
    main(*sys.argv[1:])
