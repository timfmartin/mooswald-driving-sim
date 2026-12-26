"""Reads the downloaded pieces of Freiburg's textured house model into one record per building (used by build_world.py)."""
import json, struct, io
from concurrent.futures import ProcessPoolExecutor
import numpy as np
from PIL import Image
from pyproj import Transformer

DT = {5126: '<f4', 5123: '<u2', 5125: '<u4', 5121: 'u1', 5120: 'i1', 5122: '<i2'}; NUM = {'SCALAR': 1, 'VEC2': 2, 'VEC3': 3, 'VEC4': 4}
KEYS = ('id', 'Lagebezeichnung', 'Hausnummer', 'Nutzung', 'function', 'Klasse', '__PARENT_FEATURE')
YUP = np.array([[1, 0, 0, 0], [0, 0, -1, 0], [0, 1, 0, 0], [0, 0, 0, 1.]])

def read(f):
    b = open(f, 'rb').read(); n = struct.unpack('<I', b[12:16])[0]; return json.loads(b[20:20 + n]), b[28 + n:]

def piece(job):
    f, M = job; j, B = read(f); bv = lambda i: B[j['bufferViews'][i].get('byteOffset', 0):][:j['bufferViews'][i]['byteLength']]
    def acc(i):
        a = j['accessors'][i]; v = j['bufferViews'][a['bufferView']]; dt = np.dtype(DT[a['componentType']]); k = NUM[a['type']]; o = v.get('byteOffset', 0) + a.get('byteOffset', 0); st = v.get('byteStride') or k * dt.itemsize
        if st == k * dt.itemsize: return np.frombuffer(B, dt, a['count'] * k, o).reshape(-1, k)
        raw = np.frombuffer(B, 'u1', (a['count'] - 1) * st + k * dt.itemsize, o); idx = np.arange(a['count'])[:, None] * st + np.arange(k * dt.itemsize); return raw[idx].copy().view(dt).reshape(-1, k)
    T = j['extensions']['EXT_structural_metadata']['propertyTables'][0]; n = T['count']; col = {k: ['NODATA'] * n for k in KEYS}
    for k in KEYS:
        p = T['properties'].get(k)
        if not p: continue
        ot = {'UINT8': 'u1', 'UINT16': '<u2', 'UINT32': '<u4', 'UINT64': '<u8'}[p.get('stringOffsetType', 'UINT32')]; o = np.frombuffer(bv(p['stringOffsets']), ot); v = bv(p['values']); col[k] = [v[int(o[i]):int(o[i + 1])].decode() for i in range(n)]
    P, UV, F = [], [], []
    for m in j['meshes']:
        for p in m['primitives']:
            i = acc(p['indices']).ravel() if 'indices' in p else np.arange(j['accessors'][p['attributes']['POSITION']]['count'])
            P.append(acc(p['attributes']['POSITION'])[i].astype(float)); UV.append(acc(p['attributes']['TEXCOORD_0'])[i].astype(float)); F.append(acc(p['attributes']['_FEATURE_ID_0'])[i].ravel().astype(int))
    P, UV, F = np.concatenate(P), np.concatenate(UV), np.concatenate(F); W = (np.array(M) @ YUP @ np.c_[P, np.ones(len(P))].T)[:3]
    la = Transformer.from_crs(4978, 4979, always_xy=True).transform(*W); e, no = Transformer.from_crs(4979, 25832, always_xy=True).transform(*la)[:2]
    X = np.stack([np.array(e) - 412000, np.array(la[2]), 5319000 - np.array(no)], 1); out = []
    for k in range(n):
        s = F == k
        if s.any(): out.append(dict({a: c[k] for a, c in col.items()}, f=f, tri=X[s].reshape(-1, 3, 3), uv=UV[s].reshape(-1, 3, 2)))
    return out

def texture(f):
    j, B = read(f); v = j['bufferViews'][j['images'][0]['bufferView']]; return np.array(Image.open(io.BytesIO(B[v.get('byteOffset', 0):][:v['byteLength']])).convert('RGB'))

def load(folder, workers=4):
    L = json.load(open(folder + '/tiles.json'))
    with ProcessPoolExecutor(workers) as ex: return [b for p in ex.map(piece, [(folder + '/' + t['f'], t['m']) for t in L], chunksize=8) for b in p]

# ---------- faces: coplanar triangles joined into polygons, with a flat picture of each ----------
def faces(tri, uv):
    """Joins neighbouring coplanar triangles. Returns [(normal, triangle indices)]."""
    n = np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0]); a = np.linalg.norm(n, axis=1); ok = np.flatnonzero(a > 2e-3); n = n / np.maximum(a, 1e-9)[:, None]; root = np.arange(len(tri))
    def top(i):
        while root[i] != i: root[i] = root[root[i]]; i = root[i]
        return i
    edge = {}; key = np.round(tri * 200).astype(int)
    for i in ok:
        k = [tuple(q) for q in key[i]]
        for a_, b_ in ((0, 1), (1, 2), (2, 0)):
            e = (k[a_], k[b_]) if k[a_] < k[b_] else (k[b_], k[a_])
            for o in edge.get(e, ()):
                if n[i] @ n[o] > .9995 and abs((tri[i, 0] - tri[o, 0]) @ n[o]) < .02: root[top(i)] = top(o)
            edge.setdefault(e, []).append(i)
    g = {}
    for i in ok: g.setdefault(top(i), []).append(i)
    return [(np.average(n[v], axis=0, weights=a[v]) / np.linalg.norm(np.average(n[v], axis=0, weights=a[v])), np.array(v)) for v in g.values()]

def rings(tri):
    """Outline of a joined face: edges used once, chained into closed loops (corner points in 5 mm steps), longest first."""
    key = np.round(tri * 200).astype(int); pt, cnt = {}, {}
    for t, k in zip(tri, key):
        q = [tuple(v) for v in k]
        for v, p in zip(q, t): pt[v] = p
        for a, b in ((0, 1), (1, 2), (2, 0)):
            if q[a] == q[b]: continue
            if cnt.get((q[b], q[a]), 0): cnt[(q[b], q[a])] -= 1
            else: cnt[(q[a], q[b])] = cnt.get((q[a], q[b]), 0) + 1
    nxt = {}
    for (a, b), c in cnt.items():
        for _ in range(c): nxt.setdefault(a, []).append(b)
    out = []
    while nxt:
        s = next(iter(nxt)); loop = [s]; cur = s
        while cur in nxt:
            b = nxt[cur].pop()
            if not nxt[cur]: del nxt[cur]
            if b == s: break
            loop.append(b); cur = b
        L = np.array([pt[v] for v in loop])
        if len(L) > 2:  # drop points on straight lines
            keep = True
            while keep and len(L) > 3:
                d1, d2 = L - np.roll(L, 1, 0), np.roll(L, -1, 0) - L; h = np.linalg.norm(np.cross(d1, d2), axis=1) / (np.linalg.norm(np.roll(L, -1, 0) - np.roll(L, 1, 0), axis=1) + 1e-9); i = int(h.argmin()); keep = h[i] < .012
                if keep: L = np.delete(L, i, 0)
            if len(L) > 2: out.append(L)
    return sorted(out, key=lambda r: -np.linalg.norm(np.cross(r - r[0], np.roll(r, -1, 0) - r[0]).sum(0)))

def flat_image(tri, uv, tex, U, V, res=.05):
    """Picture of a face seen straight on. U, V: unit vectors to the right and up. Returns image, mask, and the lower left corner."""
    import cv2
    a = np.stack([tri @ U, tri @ V], -1); lo, hi = a.reshape(-1, 2).min(0), a.reshape(-1, 2).max(0); w, h = np.maximum(1, np.ceil((hi - lo) / res).astype(int)); im = np.zeros((h, w, 3), np.uint8); mk = np.zeros((h, w), np.uint8); H, W = tex.shape[:2]
    for p, t in zip(a, uv):
        d = np.stack([(p[:, 0] - lo[0]) / res, (hi[1] - p[:, 1]) / res], 1); s = t * [W, H]; x0, y0 = np.maximum(0, np.floor(d.min(0)).astype(int) - 1); x1, y1 = np.minimum([w, h], np.ceil(d.max(0)).astype(int) + 1)
        if x1 <= x0 or y1 <= y0: continue
        A = cv2.getAffineTransform((s - .5).astype(np.float32), (d - [x0, y0] - .5).astype(np.float32))
        if not np.isfinite(A).all(): continue
        q = cv2.warpAffine(tex, A, (int(x1 - x0), int(y1 - y0)), flags=cv2.INTER_CUBIC, borderMode=cv2.BORDER_REPLICATE); m = np.zeros((y1 - y0, x1 - x0), np.uint8); cv2.fillConvexPoly(m, np.round((d - [x0, y0]) * 16).astype(np.int32), 255, shift=4)
        im[y0:y1, x0:x1][m > 0] = q[m > 0]; mk[y0:y1, x0:x1] |= m
    return im, mk, lo

if __name__ == '__main__':
    import pickle, sys
    B = load(sys.argv[1] + '/city'); pickle.dump(B, open(sys.argv[2], 'wb')); print(len(B), 'buildings')
