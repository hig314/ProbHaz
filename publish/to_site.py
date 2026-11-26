#!/opt/anaconda3/bin/python3
"""Copy the viewer and one site's built data into a landslidescience.org checkout.

    publish/to_site.py [site]

The viewer has ONE source, this repository. landslidescience.org serves a copy
from its `probability` app, and this script is what makes the copy:

  viewer/js/*.js, viewer/css/viewer.css  ->  <repo>/probability/static/probability/
  the page body of viewer/index.html     ->  <repo>/probability/templates/probability/_viewer_body.html
     (between the ph:body markers; the site's template supplies the head,
      PH_CONFIG and the script tags, and uses its own copy of maplibre-gl-demshade)
  data/<site>/{tiles,inventory,zonal}    ->  <repo>/data/probability/<site>/
     (what the page reads: value tiles, GeoJSON, tables. Not the grid stack.)

The checkout is `site_repo` in local.json. Nothing here touches the live site:
the code copy ships with that repository's deploy, and the data goes up with
its `manage.py probability_push <site>`.
"""
import json
import re
import shutil
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATA = {'tiles': ('*.pmtiles', 'tiles.json'), 'inventory': ('*.geojson', 'inventory.json'), 'zonal': ('*.json',)}


def main(site='homer'):
    repo = json.loads((ROOT / 'local.json').read_text()).get('site_repo')
    if not repo or not (Path(repo) / 'manage.py').exists():
        sys.exit('local.json: "site_repo" is not a landslidescience checkout')
    app = Path(repo) / 'probability'
    for sub, pat in (('js', '*.js'), ('css', '*.css')):
        dst = app / 'static' / 'probability' / sub
        dst.mkdir(parents=True, exist_ok=True)
        for f in sorted((ROOT / 'viewer' / sub).glob(pat)):
            shutil.copy2(f, dst / f.name)
            print(f'  {f.relative_to(ROOT)} -> {dst.relative_to(repo)}/')
    html = (ROOT / 'viewer' / 'index.html').read_text()
    m = re.search(r'<!-- ph:body[^>]*-->\n(.*?)<!-- /ph:body -->', html, re.S)
    assert m, 'viewer/index.html has lost its ph:body markers'
    body = m.group(1)
    assert '{%' not in body and '{{' not in body and '{#' not in body, 'the page body would be read as template code'
    t = app / 'templates' / 'probability' / '_viewer_body.html'
    t.parent.mkdir(parents=True, exist_ok=True)
    t.write_text('{% comment %}Copied from ProbHaz viewer/index.html by publish/to_site.py. Edit it there.{% endcomment %}\n' + body)
    print(f'  page body -> {t.relative_to(repo)}')
    n = size = 0
    for sub, pats in DATA.items():
        dst = Path(repo) / 'data' / 'probability' / site / sub
        dst.mkdir(parents=True, exist_ok=True)
        for pat in pats:
            for f in sorted((ROOT / 'data' / site / sub).glob(pat)):
                d = dst / f.name
                if not d.exists() or d.stat().st_size != f.stat().st_size or d.stat().st_mtime < f.stat().st_mtime:
                    shutil.copy2(f, d)
                    n += 1
                size += f.stat().st_size
    print(f'  data/{site}: {size / 1e6:.0f} MB in place, {n} files copied this run')


if __name__ == '__main__':
    main(*sys.argv[1:])
