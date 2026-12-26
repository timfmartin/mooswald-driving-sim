"""Prepares what houses.py needs beside the city model:
    python3 measure.py <geo> <city.pkl> <work folder>
fit.pkl      how well the city's and the state's house shapes match the laser-scanned heights, per building
surf.npy     heights of ground, trees and roofs every metre, to know which parts of a facade picture are hidden
patches.npy  roof pictures, used as things in front of walls when training facade_net.py"""
import sys, pickle, glob, re, collections, functools
from concurrent.futures import ProcessPoolExecutor
import numpy as np, cv2, mapbox_earcut
from PIL import Image
import city_model as C, facades as F
Image.MAX_IMAGE_PIXELS = None

def state(f):
    """Roof polygons of the state's model by the last characters of the building's id."""
    t = open(f, encoding='utf8').read(); o = {}
    for b in re.findall(r'<core:cityObjectMember>.*?</core:cityObjectMember>', t, re.S):
        i = re.search(r'<bldg:Building gml:id="([^"]+)"', b)
        if i: o[i[1][-11:]] = [np.array(r.split(), float).reshape(-1, 3) for c in re.findall(r'<bldg:RoofSurface\b(.*?)</bldg:RoofSurface>', b, re.S) for r in re.findall(r'<gml:posList[^>]*>([^<]*)<', c)]
    return o

def raster(tris):
    """Highest point of the triangles in each square metre."""
    out = {}
    for t in tris:
        a = t[:, [0, 2]]; lo, hi = np.floor(a.min(0) - .5).astype(int), np.ceil(a.max(0) - .5).astype(int); d = (a[1, 0] - a[0, 0]) * (a[2, 1] - a[0, 1]) - (a[2, 0] - a[0, 0]) * (a[1, 1] - a[0, 1])
        if abs(d) < 1e-4: continue
        X, Z = np.meshgrid(np.arange(lo[0], hi[0] + 1) + .5, np.arange(lo[1], hi[1] + 1) + .5); u = ((X - a[0, 0]) * (a[2, 1] - a[0, 1]) - (a[2, 0] - a[0, 0]) * (Z - a[0, 1])) / d; v = ((a[1, 0] - a[0, 0]) * (Z - a[0, 1]) - (X - a[0, 0]) * (a[1, 1] - a[0, 1])) / d; m = (u >= -1e-6) & (v >= -1e-6) & (u + v <= 1 + 1e-6)
        for x, z, h in zip(X[m], Z[m], (t[0, 1] + u * (t[1, 1] - t[0, 1]) + v * (t[2, 1] - t[0, 1]))[m]):
            k = int(x - .5), int(z - .5); out[k] = max(h, out.get(k, -1e9))
    return out

def main(geo, city, work):
    dom = lambda e, n: np.array(Image.open(glob.glob(f'{geo}/dom/x/*/dom1_32_{e}_{n}_1_bw_*.tif')[0])); S = np.vstack([np.hstack([dom(411, n), dom(412, n)]) for n in (5319, 5318)]).astype(np.float32); B = pickle.load(open(city, 'rb'))
    with ProcessPoolExecutor(2) as ex: L = {k: v for d in ex.map(state, sorted(glob.glob(f'{geo}/lod2/LoD2_32_411_5318*/*/*.gml'))) for k, v in d.items()}
    parts = collections.defaultdict(list); [parts[b['id'][-11:]].append(b['tri']) for b in B]
    def error(o):
        e = [S[z + 1000, x + 1000] - h for (x, z), h in o.items() if -1000 <= x < 1000 and -1000 <= z < 1000]; return (np.median(np.abs(e)), float(np.mean(np.minimum(np.abs(e), 5))), len(e)) if len(e) > 3 else (np.nan, np.nan, 0)
    def fan(r): p = np.stack([r[:, 0] - 412000, r[:, 2], 5319000 - r[:, 1]], 1)[:-1]; return p[mapbox_earcut.triangulate_float64(p[:, [0, 2]], np.array([len(p)], np.uint32)).reshape(-1, 3)]
    fit = {k: (error(raster(np.concatenate(parts[k]))) if k in parts else None, error(raster([t for r in L[k] if len(r) > 3 for t in fan(r)])) if L.get(k) else None) for k in set(parts) | set(L)}; pickle.dump(fit, open(f'{work}/fit.pkl', 'wb'))
    top = np.full((2600, 2600), -1e9, np.float32); top[300:2300, 300:2300] = S
    for (x, z), h in raster(np.concatenate([b['tri'] for b in B])).items():
        if -1300 <= x < 1300 and -1300 <= z < 1300: top[z + 1300, x + 1300] = max(top[z + 1300, x + 1300], h)
    np.save(f'{work}/surf.npy', top); tex = functools.lru_cache(300)(C.texture); P = []
    for i in np.random.RandomState(2).permutation(len(B)):
        for n, ix in C.faces(B[i]['tri'], B[i]['uv']):
            if n[1] > .3 and len(P) < 400:
                U = np.cross(F.UP, n) if n[1] < .98 else np.array([1, 0, 0.]); U /= np.linalg.norm(U); im, mk, _ = C.flat_image(B[i]['tri'][ix], B[i]['uv'][ix], tex(B[i]['f']), U, np.cross(n, U))
                if mk.mean() > 200 and min(im.shape[:2]) > 70: k = max(1, 256 / min(im.shape[:2])); P.append(cv2.resize(im, None, fx=k, fy=k)[:256, :256])
        if len(P) >= 400: break
    np.save(f'{work}/patches.npy', np.array(P)); print('buildings', len(fit), 'patches', len(P))

if __name__ == '__main__': main(*sys.argv[1:4])
