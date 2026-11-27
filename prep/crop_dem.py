#!/opt/anaconda3/bin/python3
"""Step 1: cut the site's window out of the topobathy and sort its cells into
land, inland water, intertidal and sea.

    prep/crop_dem.py [site]

Writes to data/<site>/grid/:
  bed      the topobathy as published: ground, sea bed and lake beds
  surface  the same with inland water at its surface (lakes level, rivers at
           their fitted surface). This is the surface slope statistics and
           flow routing read: a lake bed's slope is not a hillslope.
  cover    1 land, 2 inland water, 3 intertidal, 4 subtidal

If the site has an `aoi_polygon`, cells outside it are left empty (cover 0),
and so are empty in every layer built from these.

The window is read by index, never resampled: the AOI is snapped to the
source's own 2 m lattice and this fails if it is not.

Sea is the water connected to the bay: cells below MHHW that join, through
other such cells, to the largest below-MHHW body in the window. Low ground
behind a berm with no connection stays land.
"""
import sys

import numpy as np
import rasterio
from rasterio.windows import Window
from scipy import ndimage

from common import load_site, local_path, write_grid


def window(src, site):
    a, c = site['aoi'], site['cell_m']
    t = src.transform
    assert abs(t.a - c) < 1e-9 and abs(t.e + c) < 1e-9, 'source is not on the site cell size'
    col, row = (a['xmin'] - t.c) / c, (t.f - a['ymax']) / c
    assert col == int(col) and row == int(row), 'AOI is not on the source lattice'
    h, w = site['shape']
    assert 0 <= col and 0 <= row and col + w <= src.width and row + h <= src.height, 'AOI leaves the source'
    return Window(int(col), int(row), w, h)


def read(key, site, nan=True):
    with rasterio.open(local_path(key)) as src:
        assert src.crs.to_epsg() == int(site['crs'].split(':')[1]), (key, src.crs)
        a = src.read(1, window=window(src, site))
        if nan:
            a = a.astype('float32')
            a[a == src.nodata] = np.nan
        return a


def main(name='homer'):
    site = load_site(name)
    keys = site['dem']['local_keys']
    bed = read(keys['bed'], site)
    water = read(keys['water'], site)
    if site.get('aoi_polygon'):         # the window is a rectangle; the site may be only part of it
        from rasterio.features import rasterize
        inside = rasterize([{'type': 'Polygon', 'coordinates': [site['aoi_polygon'] + site['aoi_polygon'][:1]]}],
                           out_shape=site['shape'], transform=site['transform'], dtype='uint8') == 1
        bed[~inside] = np.nan
        water[~inside] = np.nan
        del inside
    tides = site['tide_levels_navd88_m']
    print(f'{name}: {bed.shape[1]} x {bed.shape[0]} cells, bed {np.nanmin(bed):.1f} to {np.nanmax(bed):.1f} m, '
          f'{np.isnan(bed).sum()} empty cells')

    inland = np.isfinite(water) & (water > bed)
    surface = np.where(inland, water, bed)

    low = (bed < tides['MHHW']) & ~inland
    lab, n = ndimage.label(low, structure=np.ones((3, 3)))
    sizes = np.bincount(lab.ravel())
    sizes[0] = 0
    sea = lab == sizes.argmax()
    cover = np.ones(bed.shape, 'uint8')
    cover[inland] = 2
    cover[sea & (bed >= tides['MLLW'])] = 3
    cover[sea & (bed < tides['MLLW'])] = 4
    cover[np.isnan(bed)] = 0
    km2 = lambda m: round(float(m.sum()) * site['cell_m'] ** 2 / 1e6, 2)
    print('  km2: land', km2(cover == 1), 'inland water', km2(cover == 2),
          'intertidal', km2(cover == 3), 'subtidal', km2(cover == 4),
          '| below MHHW but not joined to the sea', km2(low & ~sea))

    src = f"{site['dem']['id']} ({site['dem']['title']})"
    write_grid(site, 'bed', bed, label='Elevation (ground and beds)', units='m NAVD88',
               method=f'{src}, window read by index, not resampled.')
    write_grid(site, 'surface', surface, label='Elevation (ground and water surface)', units='m NAVD88',
               method=f'{src} with its inland water surface product laid over the lake and river beds. '
                      'The sea is left at its bed.')
    write_grid(site, 'cover', cover, label='Cover', units='class', kind='class',
               classes={'1': 'land', '2': 'inland water', '3': 'intertidal', '4': 'subtidal'},
               method=f"Inland water from the topobathy's water product. Sea = bed below MHHW "
                      f"({tides['MHHW']} m) joined to the bay; intertidal above MLLW ({tides['MLLW']} m).")


if __name__ == '__main__':
    main(*sys.argv[1:])
