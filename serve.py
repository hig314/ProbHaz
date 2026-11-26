#!/opt/anaconda3/bin/python3
"""Development server for the viewer.

    ./serve.py [port]        then open http://localhost:8765/viewer/

Python's own http.server ignores Range, and PMTiles is read by byte range, so
this answers single ranges itself. It serves the repository root, plus one
path outside it:

    /dem/<id>.pmtiles   the terrain-RGB pyramid of the site's DEM, from the
                        `dem_pmtiles` path in local.json. The public copy on
                        lidar.landslidescience.org only allows that site's
                        origin (CORS), so a page on localhost cannot read it.
"""
import json
import os
import re
import sys
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

ROOT = Path(__file__).resolve().parent
LOCAL = json.loads((ROOT / 'local.json').read_text()) if (ROOT / 'local.json').exists() else {}


class Handler(SimpleHTTPRequestHandler):
    extensions_map = {**SimpleHTTPRequestHandler.extensions_map, '.pmtiles': 'application/octet-stream',
                      '.geojson': 'application/geo+json', '.js': 'text/javascript'}

    def translate_path(self, path):
        m = re.fullmatch(r'/dem/([a-z0-9_]+)\.pmtiles', path.split('?')[0])
        if m and LOCAL.get('dem_pmtiles', '').endswith(f'/{m[1]}.pmtiles'):
            return LOCAL['dem_pmtiles']
        return super().translate_path(path)

    def end_headers(self):
        self.send_header('Accept-Ranges', 'bytes')
        self.send_header('Cache-Control', 'no-cache')
        super().end_headers()

    def do_GET(self):
        if self.path in ('/', ''):
            self.send_response(302)
            self.send_header('Location', '/viewer/')
            self.end_headers()
            return
        rng = re.fullmatch(r'bytes=(\d*)-(\d*)', self.headers.get('Range', '').strip())
        path = self.translate_path(self.path)
        if not rng or not os.path.isfile(path):
            return super().do_GET()
        size = os.path.getsize(path)
        a, b = rng.groups()
        if a == '':                                   # suffix range: the last b bytes
            start, end = max(0, size - int(b)), size - 1
        else:
            start, end = int(a), min(int(b) if b else size - 1, size - 1)
        if start > end or start >= size:
            self.send_response(416)
            self.send_header('Content-Range', f'bytes */{size}')
            self.end_headers()
            return
        self.send_response(206)
        self.send_header('Content-Type', self.guess_type(path))
        self.send_header('Content-Range', f'bytes {start}-{end}/{size}')
        self.send_header('Content-Length', str(end - start + 1))
        self.end_headers()
        with open(path, 'rb') as f:
            f.seek(start)
            left = end - start + 1
            while left:
                chunk = f.read(min(left, 1 << 16))
                if not chunk:
                    break
                try:
                    self.wfile.write(chunk)
                except (BrokenPipeError, ConnectionResetError):
                    return
                left -= len(chunk)

    def log_message(self, fmt, *args):
        if not str(args[1] if len(args) > 1 else '').startswith(('2', '3')):
            super().log_message(fmt, *args)


if __name__ == '__main__':
    port = int(sys.argv[1]) if len(sys.argv) > 1 else 8765
    os.chdir(ROOT)
    print(f'http://localhost:{port}/viewer/')
    ThreadingHTTPServer(('127.0.0.1', port), Handler).serve_forever()
