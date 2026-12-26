"""Downloads the textured house model of the City of Freiburg (LoD2, dl-de/by-2-0) for the 2 x 2 km district.

Usage: python3 -I city_model_fetch.py <geo folder>     -> <geo>/city/*.glb and tiles.json with the transform of each piece
Credit: "Datengrundlage: Stadt Freiburg, www.freiburg.de"
"""
import json, os, subprocess, gzip, sys
from concurrent.futures import ThreadPoolExecutor
from urllib.parse import urljoin
import numpy as np
from pyproj import Transformer

OUT = sys.argv[1] + '/city'; os.makedirs(OUT, exist_ok=True)
BASE = 'https://3d.freiburg.de/datasource-data/fb8c16e3-1216-446a-8418-ad0f6e2a0e83/'
tr = Transformer.from_crs(25832, 4326, always_xy=True)
c = np.array([tr.transform(412000 + a, 5319000 + b) for a in (-1010, 1010) for b in (-1010, 1010)])
W, S, E, N = np.radians([c[:, 0].min(), c[:, 1].min(), c[:, 0].max(), c[:, 1].max()])

def get(u):
    f = OUT + '/' + u.replace(BASE, '').replace('/', '_')
    if not os.path.exists(f) or not os.path.getsize(f):
        subprocess.run(['curl', '-sf', '--compressed', '--retry', '4', '-m', '60', u, '-o', f + '.part'], check=True); os.replace(f + '.part', f)
    b = open(f, 'rb').read(); return gzip.decompress(b) if b[:2] == b'\x1f\x8b' else b

leaves = []
def walk(t, base, M):
    if 'transform' in t: M = M @ np.array(t['transform']).reshape(4, 4).T
    r = t.get('boundingVolume', {}).get('region')
    if r and (r[2] < W or r[0] > E or r[3] < S or r[1] > N): return
    u = (t.get('content') or {}).get('uri'); kids = t.get('children', [])
    if u and u.endswith('.json'): d = urljoin(base, u); jobs.append((d, M)); return
    if u and not kids: leaves.append((urljoin(base, u), M.tolist(), r))
    for k in kids: walk(k, base, M)
jobs = [(BASE + 'tileset.json', np.eye(4))]
with ThreadPoolExecutor(6) as ex:
    while jobs:
        now, jobs = jobs, []
        for (u, M), b in zip(now, ex.map(lambda j: get(j[0]), now)): walk(json.loads(b)['root'], u, M)
    print('pieces', len(leaves), flush=True)
    size = sum(len(b) for b in ex.map(lambda l: get(l[0]), leaves))
json.dump([dict(f=u.replace(BASE, '').replace('/', '_'), m=M, r=r) for u, M, r in leaves], open(OUT + '/tiles.json', 'w'))
print('MB', round(size / 1e6, 1))
