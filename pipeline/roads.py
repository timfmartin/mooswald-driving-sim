"""Streets read from the aerial photo.

Every big road is "unrolled" into a straight strip of photo. There the painted lines run straight, so lane lines, arrows and the edges of
the asphalt can be measured to about 10-20 cm. Side streets come from the map (OpenStreetMap via Overture) with widths from streets.py.
Result: the outline of the road surface with rounded kerbs and islands, pavements, markings, bridge decks, and smooth road heights.
"""
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from multiprocessing import get_context
import base64, json, sys
import cv2, numpy as np, shapely, shapely.affinity
import mapbox_earcut as earcut
import pyarrow.parquet as pq
from pyproj import Transformer
from scipy import ndimage as ndi
from scipy.sparse import diags
from scipy.sparse.linalg import spsolve
from scipy.spatial import cKDTree
from shapely.ops import substring
import streets
from roads_hand import DECK, DIG, FILL, HAND, HATCH, SKIP, table

E0, N0 = 412000, 5319000
W0 = dict(motorway=11, trunk=8, primary=8, secondary=7.5, tertiary=7, residential=6, unclassified=5.5, living_street=5)
BIG = {'motorway', 'trunk', 'primary', 'secondary', 'tertiary'}
DS, DO, HW, PX = .25, .1, 11., 10  # step along and across the unrolled photo, its half width (m); pixels per metre for shapes
BOX = shapely.box(-1000, -1000, 1000, 1000)
parts = lambda g: [q for q in getattr(g, 'geoms', [g]) if q.geom_type == 'Polygon' and q.area > 1e-6]
PHOTO = None  # blue, green, red, 5 px per metre
RGB = None    # the same as red, green, blue
ND = None     # height above ground, 1 m
ROADS = []    # the big roads, for the helper processes

# ---------------------------------------------------------------- the network
_tr = Transformer.from_crs(4326, 25832, always_xy=True)
def geom(b): return shapely.transform(shapely.from_wkb(b), lambda c: np.stack((lambda e, n: (e - E0, N0 - n))(*_tr.transform(c[:, 0], c[:, 1])), 1))

def pieces(path):
    """Roads cut at every junction and where a bridge begins."""
    P = []; rng = lambda rs, test: [tuple(r.get('between') or (0, 1)) for r in rs or [] if test(r)]; has = lambda m, R: any(a - 1e-9 <= m <= b + 1e-9 for a, b in R)
    for r in pq.read_table(path).to_pylist():
        if r['subtype'] != 'road' or r['class'] not in W0: continue
        g = geom(r['geometry']); up = rng(r['level_rules'], lambda q: q['value'] > 0); down = rng(r['level_rules'], lambda q: q['value'] < 0); link = rng(r['road_flags'], lambda q: 'is_link' in q['values'])
        one = any(q['access_type'] == 'denied' and (q.get('when') or {}).get('heading') == 'backward' and not q['when'].get('mode') and not q['when'].get('using') for q in r['access_restrictions'] or [])
        cuts = sorted({0., 1.} | {c['at'] for c in r['connectors']} | {v for ab in up + down + link for v in ab})
        for a, b in zip(cuts, cuts[1:]):
            if (b - a) * g.length < .3: continue
            m = (a + b) / 2
            if has(m, down): continue
            P.append(dict(n=(r['names'] or {}).get('primary') or '', c=r['class'], one=one, link=has(m, link), up=has(m, up), g=np.array(substring(g, a, b, normalized=True).coords)[:, :2]))
    return P

def ways(path):
    """The same roads as (line, usual width, name, class), as long as they are in the map; those below ground left out."""
    out = []
    for r in pq.read_table(path).to_pylist():
        if r['subtype'] != 'road' or r['class'] not in W0 or min([q['value'] for q in r['level_rules'] or []], default=0) < 0: continue
        out += [(l, W0[r['class']], (r['names'] or {}).get('primary') or '', r['class']) for l in shapely.get_parts(geom(r['geometry']).intersection(BOX)) if l.geom_type == 'LineString' and l.length > .01]
    return out

def chains(P):
    """Pieces joined to long roads: each goes on into the straightest partner, best with the same name."""
    node = defaultdict(list); key = lambda p: tuple(np.round(p * 5).astype(int))
    for i, p in enumerate(P): node[key(p['g'][0])].append((i, 0)); node[key(p['g'][-1])].append((i, 1))
    def out(i, e):
        q = shapely.LineString(P[i]['g']); L = q.length; a = q.interpolate(0 if e == 0 else L); b = q.interpolate(min(6, L) if e == 0 else max(0, L - 6)); d = np.array([b.x - a.x, b.y - a.y]); return d / np.hypot(*d)
    join = {}
    for v in node.values():
        c = []
        for x in range(len(v)):
            for y in range(x + 1, len(v)):
                a, b = v[x], v[y]; A, B = P[a[0]], P[b[0]]
                if a[0] == b[0] or A['one'] != B['one'] or (A['one'] and a[1] == b[1]): continue
                t = out(*a) @ out(*b)
                if t < -.7: c.append((t - (A['n'] == B['n']) * .6 - (A['c'] == B['c']) * .3 - (A['link'] == B['link']) * .3, a, b))
        for _, a, b in sorted(c):
            if a not in join and b not in join: join[a] = b; join[b] = a
    seen = set(); C = []
    for i in range(len(P)):
        if i in seen: continue
        s, vis = (i, 0), {i}
        while s in join and join[s][0] not in vis: j, e = join[s]; vis.add(j); s = (j, 1 - e)
        (cur, e), ch = s, []
        while cur not in seen:
            seen.add(cur); ch.append((cur, e == 0)); o = (cur, 1 - e)
            if o not in join: break
            cur, e = join[o]
        C.append(ch)
    return C

def line(P, ch):
    pts = []
    for i, f in ch: g = P[i]['g'] if f else P[i]['g'][::-1]; pts.append(g if not pts else g[1:])
    return np.concatenate(pts)

def smooth(g, step=.5, sig=5.):
    """Evenly spaced points on a gently smoothed centre line; the ends stay."""
    d = np.r_[0, np.cumsum(np.hypot(*np.diff(g, axis=0).T))]; k = np.r_[True, np.diff(d) > 1e-6]; g, d = g[k], d[k]; n = max(2, int(round(d[-1] / step)) + 1); s = np.linspace(0, d[-1], n); q = np.stack([np.interp(s, d, g[:, i]) for i in (0, 1)], 1)
    ext = int(4 * sig / step) + 1
    if n <= 4 * ext: sig = min(sig, d[-1] / 12)
    pad = min(n - 1, ext); w = np.concatenate([2 * q[0] - q[pad:0:-1], q, 2 * q[-1] - q[-2:-pad - 2:-1]]); return s, ndi.gaussian_filter1d(w, sig / step, axis=0)[pad:pad + n]

def frame(w):  # direction, and the direction to the right
    t = np.gradient(w, axis=0); t /= np.hypot(*t.T)[:, None]; return t, np.stack([-t[:, 1], t[:, 0]], 1)
def unroll(im, w, off, s=5., inter=cv2.INTER_CUBIC):
    nr = frame(w)[1]; X = w[:, 0][None] + off[:, None] * nr[:, 0][None]; Z = w[:, 1][None] + off[:, None] * nr[:, 1][None]; return cv2.remap(im, ((X + 1000) * s - .5).astype(np.float32), ((Z + 1000) * s - .5).astype(np.float32), inter, borderMode=cv2.BORDER_CONSTANT)

# ---------------------------------------------------------------- lines along the road
def ridge(w, up, under):
    """Contrast of thin bright lines, and what the photo cannot see (trees, vehicles, the road below a bridge)."""
    off = np.arange(-HW, HW + .01, DO); m = unroll(PHOTO, w, off).astype(np.float32); L = m.mean(2); small = cv2.resize(np.clip(L, 0, 255).astype(np.uint8), (L.shape[1], L.shape[0] // 2), interpolation=cv2.INTER_AREA); base = cv2.resize(cv2.medianBlur(small, 17), (L.shape[1], L.shape[0])).astype(np.float32)
    c = ndi.uniform_filter1d(L, 3, axis=0); sh = lambda k: np.roll(c, k, 0); side = np.maximum(np.minimum(sh(4), sh(5)), np.minimum(sh(-4), sh(-5))); r = ndi.uniform_filter1d((c - side) / np.maximum(base, 25), 4, axis=1)
    b, g, rr = [cv2.blur(m[..., i], (9, 9)) for i in (0, 1, 2)]; veg = (2 * g - b - rr) / (b + g + rr + 1) > .045; nd = unroll(ND, w, off, 1., cv2.INTER_LINEAR); hid = veg | (nd > 1.2) | (L < 1); hid[:, up] = (veg | (L < 1))[:, up]; hid[:, under] = True; return off, m, base, r, hid, nd

def segments(r, hid, t=.1):
    on = (r > t) & (r >= ndi.maximum_filter1d(r, 7, axis=0) - .02); on = ndi.binary_closing(on, np.ones((1, 5))); lab, _ = ndi.label(on, np.ones((3, 3))); out = []
    for i, (a, b) in enumerate(ndi.find_objects(lab)):
        if (b.stop - b.start) * DS < .9: continue
        j, k = np.nonzero(lab[a, b] == i + 1); j += a.start; k += b.start; w = np.maximum(r[j, k], 0)
        for q in range(k.min(), k.max() + 1, 24):  # long lines in pieces of 6 m, so that they can bend
            z = (k >= q) & (k < q + 24)
            if z.sum() < 3: continue
            kk, jj, ww = k[z], j[z], w[z] + 1e-4; A, B = np.average(kk, weights=ww), np.average(jj, weights=ww); v = np.average((kk - A) ** 2, weights=ww); sl = np.average((kk - A) * (jj - B), weights=ww) / max(v, 1e-6) if v > 4 else 0
            if abs(sl) <= .6 and np.sqrt(np.average((jj - B - sl * (kk - A)) ** 2, weights=ww)) <= 1.6: out.append([kk.min() * DS, (kk.max() + 1) * DS, (A + .5) * DS, B * DO - HW, sl * DO / DS, ww.mean()])
    return np.array(out).reshape(-1, 6)

def link(seg, hid):
    """Pieces in line become one line, also across gaps hidden by trees."""
    seg = seg[np.argsort(seg[:, 0])]; n = len(seg); nxt, prv = -np.ones(n, int), -np.ones(n, int); c = []; K = hid.shape[1]; vis = np.c_[np.zeros(len(hid)), np.cumsum(~hid, 1) * DS]
    for i in range(n):
        s0, s1, a, o, sl, _ = seg[i]; J = np.arange(i + 1, np.searchsorted(seg[:, 0], s1 + 75)); g = seg[J, 0] - s1; d = seg[J, 2] - a
        for j in J[(g > -.6) & (abs(seg[J, 3] - o) / np.maximum(d, 3) < .12)]:
            g = seg[j, 0] - s1; d = seg[j, 2] - a; do = seg[j, 3] - o; dev = max(abs(do - sl * d), abs(do - seg[j, 4] * d)) if d < 12 else abs(do); tol = .22 + .012 * max(g, 0)
            if dev > tol * (2.2 if d < 12 else 1.6): continue
            jj = min(max(int(((o + seg[j, 3]) / 2 + HW) / DO), 0), len(hid) - 1); gap = max(0, vis[jj, min(int(seg[j, 0] / DS), K)] - vis[jj, min(int(s1 / DS), K)])
            if gap <= 10.5: c.append((g * .06 + dev / tol + gap * .05, i, j))
    for _, i, j in sorted(c):
        if nxt[i] < 0 and prv[j] < 0: nxt[i] = j; prv[j] = i
    T = []
    for i in range(n):
        if prv[i] >= 0: continue
        t = [i]
        while nxt[t[-1]] >= 0: t.append(nxt[t[-1]])
        T.append(seg[t])
    return T
length = lambda t: (t[:, 1] - t[:, 0]).sum()
keepline = lambda t: length(t) >= 6 or len(t) >= 3 and length(t) >= 3.5

# ---------------------------------------------------------------- edges of the asphalt
def strength(m, r, base, hid, span=12):
    """How much colour and brightness change across each offset; painted lines count for nothing."""
    q = np.stack([cv2.medianBlur(np.clip(m[..., i], 0, 255).astype(np.uint8), 5) for i in range(3)], 2).astype(np.float32); w = (~ndi.binary_dilation(r > .09, np.ones((5, 3)))).astype(np.float32); q *= w[..., None]
    side = lambda k: np.stack([np.roll(cv2.blur(q[..., i], (1, 5)), k, 0) for i in range(3)], 2) / np.maximum(np.roll(cv2.blur(w, (1, 5)), k, 0), .15)[..., None]
    a, b = side(3), side(-3); La, Lb = a.mean(2), b.mean(2); dc = b / np.maximum(Lb, 8)[..., None] - a / np.maximum(La, 8)[..., None]; ok = (~hid).astype(np.float32); f = lambda x: cv2.blur((x * ok).astype(np.float32), (span, 1)) / np.maximum(cv2.blur(ok, (span, 1)), .2)
    return np.where(hid, 0, np.abs(f((Lb - La) / np.maximum(base, 30))) + 2.2 * np.sqrt(sum(f(dc[..., i]) ** 2 for i in range(3))))

def path(E, prior, sig):
    n, K = E.shape; off = np.arange(n) * DO - HW; C = -np.minimum(E, .5) + ((off[:, None] - prior[None]) / sig) ** 2 * .05; D = C[:, 0].copy(); B = np.zeros((n, K), np.int16)
    for k in range(1, K): c = np.stack([D, np.r_[np.inf, D[:-1]] + .036, np.r_[D[1:], np.inf] + .036]); i = c.argmin(0); D = c.min(0) + C[:, k]; B[:, k] = np.where(i == 1, -1, np.where(i == 2, 1, 0))
    p = np.zeros(K, int); p[-1] = D.argmin()
    for k in range(K - 1, 0, -1): p[k - 1] = p[k] + B[p[k], k]
    return off[p]

def even(y, wt, lam):
    """Smooth curve through y: follows it where it is certain, runs on straight where it is not."""
    n = len(y)
    if n < 5: return y
    D = diags([1., -2., 1.], [0, 1, 2], shape=(n - 2, n)); L = diags(np.broadcast_to(lam, n)[1:-1]); return spsolve((diags(wt) + D.T @ L @ D).tocsc(), wt * y)

def wander(q):
    """How far the centre line of the map strays sideways from the painted lines, which run along the real road."""
    K = len(q['s']); S, W = np.zeros(K), np.full(K, 1e-3)
    for t in q['T']:
        if length(t) < 12: continue
        for (g0, g1, A, B, sl, _), nx in zip(t, [*t[1:], None]):
            if g1 - g0 > 2.5: a, b = int(g0 / DS), int(g1 / DS) + 1; S[a:b] += sl; W[a:b] += 1
            if nx is not None and 2 < nx[2] - A < 25: a, b = int(A / DS), int(nx[2] / DS) + 1; S[a:b] += 1.5 * (nx[3] - B) / (nx[2] - A); W[a:b] += 1.5
    f = lambda v: ndi.gaussian_filter1d(v, 3 / DS); return np.cumsum(f(S) / f(W)) * DS

def refine(q, wd):
    """Left and right edge: near the values read by eye or the usual width, moved to the exact edge where it can be seen."""
    s, K, h = q['s'], len(q['s']), HAND.get(q['i']); known = h is not None; pl, pr = (np.interp(s, *table(h['L'])), np.interp(s, *table(h['R']))) if known else (-wd / 2, wd / 2)
    if q['i'] in DIG: return pl, pr
    c = wander(q); tall = ndi.binary_dilation(q['nd'] > 2.2, np.ones((9, 5))); tall[:, q['up']] = False; E = strength(q['m'], q['r'], q['base'], q['hid'] | tall); n = len(q['off']); M = np.zeros((n, K), np.float32)
    for t in q['T']:  # a long solid line: the asphalt ends just outside of it
        if length(t) < 14 or length(t) / (t[-1, 1] - t[0, 0]) < .5: continue
        for g0, g1, A, B, sl, _ in t: k = np.arange(int(g0 / DS), min(K, int(g1 / DS) + 1)); M[((B + sl * (k * DS - A) + HW) / DO).round().astype(int).clip(0, n - 1), k] = 1
    out = []; o = q['off'][:, None]
    for p, sg in ((pl, -1), (pr, 1)):
        F = np.where(np.abs(o - p[None]) < (.9 if known else 1.4), E + .35 * np.roll(cv2.dilate(M, np.ones((3, 3))), 3 * sg, 0), 0); cuts = np.r_[0, np.nonzero(np.abs(np.diff(p, prepend=p[0])) > .5)[0], K]; e = np.zeros(K)
        for a, b in zip(cuts, cuts[1:]):
            if b - a < 8: e[a:b] = p[a:b]; continue
            r = path(F[:, a:b], p[a:b], .55 if known else .8); seen = np.clip(F[((r + HW) / DO).round().astype(int).clip(0, n - 1), np.arange(a, b)] - .08, 0, .4) * 4; y = np.where(seen > .01, r, p[a:b]) - c[a:b]; wt = seen + .012
            flare = ndi.maximum_filter1d((np.abs(np.gradient(ndi.gaussian_filter1d(p[a:b], 2 / DS, mode='nearest'), DS)) > .07).astype(float), int(8 / DS)); lam = 10 ** (5.6 - 2.4 * ndi.gaussian_filter1d(flare, 3 / DS, mode='nearest')); f = even(y, wt, lam)
            for _ in range(5): f = even(y, wt / (1 + ((y - f) / .22) ** 2), lam)  # edges of shadows and parked cars lose their say
            e[a:b] = f + c[a:b]
        out.append(e)
    return out

def bigroads(P, deck):
    """All big roads, longest first: that order is the numbering used in roads_hand.py."""
    R = [(c, line(P, c)) for c in chains(P) if P[c[0][0]]['c'] in BIG]; R = sorted([(shapely.LineString(g).intersection(BOX).length, c, g) for c, g in R], key=lambda r: -r[0]); Q = []
    for i, (l, c, g) in enumerate([r for r in R if r[0] > 0]):
        s, w = smooth(g, DS); up = np.zeros(len(s), bool); wd = np.full(len(s), 7.); rural = np.zeros(len(s), bool); d = 0
        for k, _ in c:
            p = P[k]; L = shapely.LineString(p['g']).length; z = (s >= d - .1) & (s <= d + L + .1); up |= z & p['up']; rural[z] = p['c'] == 'trunk' and p['n'] != 'Berliner Allee'; wd[z] = W0[p['c']] if not p['one'] or p['c'] == 'trunk' else min(W0[p['c']], 5 if p['link'] else 6.5); d += L
        off, m, base, r, hid, nd = ridge(w, up, shapely.contains_xy(deck, w[:, 0], w[:, 1]) & ~up); p = P[c[0][0]]
        q = dict(i=i, c=c, below=ndi.binary_dilation(shapely.contains_xy(deck, w[:, 0], w[:, 1]) & ~up, iterations=16), n=p['n'], cl=p['c'], one=p['one'], s=s, w=w, up=up, off=off, m=m, base=base, r=r, hid=hid, nd=nd, T=[t for t in link(segments(r, hid), hid) if keepline(t)])
        q['rural'] = rural; q['urban'] = rural.mean() < .5; q['le'], q['re'] = refine(q, wd); Q.append(q)
    return Q

# ---------------------------------------------------------------- arrows
rot = lambda p, a, x=0, z=0: np.stack([(p := np.asarray(p, float))[:, 0] * np.cos(a) - p[:, 1] * np.sin(a) + x, p[:, 0] * np.sin(a) + p[:, 1] * np.cos(a) + z], 1)
def arrows():
    """Outlines of the usual arrows, 5 m long, pointing to +x."""
    w = .085; st = [(0, -w), (3.05, -w), (3.05, -.27), (5, 0), (3.05, .27), (3.05, w), (0, w)]; T = {'s': [st]}
    for n, s in (('r', 1), ('l', -1)):
        T[n] = [[(0, -w * s), (3.62, -w * s), (4.02, .24 * s), (5, .24 * s), (3.85, .66 * s), (2.9, .24 * s), (3.72, .24 * s), (3.5, w * s), (0, w * s)]]
        T['s' + n] = [st, [(1.25, w * s), (1.55, w * s), (2.05, .34 * s), (2.85, .34 * s), (1.9, .74 * s), (1.1, .34 * s), (1.75, .34 * s)]]
    return T
ARROW = arrows()
shape = lambda a: [rot(np.asarray(q) - [2.5, 0], a[2], a[3], a[4]) for q in ARROW[a[1]]]

def findarrows(q):
    n = max(8, int(q['s'][-1] * PX)); K = np.arange(len(q['s'])); u = np.linspace(0, len(K) - 1, n); w = np.stack([np.interp(u, K, q['w'][:, k]) for k in (0, 1)], 1); off = np.arange(-HW - 1, HW + 1, 1 / PX); im = unroll(PHOTO, w, off).astype(np.float32); L = im.mean(2)
    op = cv2.morphologyEx(L, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (13, 13))); th = (L - op) / np.maximum(cv2.blur(op, (25, 25)), 25); soft = cv2.GaussianBlur(np.clip((th - .03) / .25, 0, 1), (0, 0), .8); soft[(im[..., 2] - im[..., 0]) / (L + 1) > .25] = 0
    H, pw = 9, 58; best = np.full(soft.shape, -1.); plain = best.copy(); who = np.full(soft.shape, '   '); bars = {'-': [[(0, -.1), (5, -.1), (5, .1), (0, .1)]], '=': [[(1., -.1), (4, -.1), (4, .1), (1, .1)]]}
    for d in range(1 if q['one'] else 2):
        for name, poly in {**ARROW, **bars}.items():
            t = np.zeros((2 * H + 1, pw), np.uint8)
            for p in poly: cv2.fillPoly(t, [np.round(((np.asarray(p) + [.4, (H + .5) / PX]) * PX - .5) * 8).astype(np.int32)], 255, cv2.LINE_AA, 3)
            t = cv2.GaussianBlur(t, (0, 0), 1.1).astype(np.float32); t = t[::-1, ::-1].copy() if d else t; c = cv2.matchTemplate(soft, t, cv2.TM_CCOEFF_NORMED); f = np.full(soft.shape, -1.); f[H:H + c.shape[0], pw // 2:pw // 2 + c.shape[1]] = c
            if name in '-=': plain = np.maximum(plain, f)
            else: z = f > best; best[z] = f[z]; who[z] = name.ljust(2) + '><'[d]
    more = best - cv2.dilate(plain, np.ones((3, 5))); st = np.char.startswith(who, 's ')  # limits from a gallery of all candidates: real arrows score far above dashes and hatching
    ok = np.where(st, (best > .93) & (more > -.03), (best > .85) & (more > .07)) & (best >= cv2.dilate(best, np.ones((21, 45))) - 1e-6) & (np.interp(u, K, q['below'])[None] < .5) & (off[:, None] > np.interp(u, K, q['le'])[None] + .6) & (off[:, None] < np.interp(u, K, q['re'])[None] - .6); t_, nr = frame(w)
    return [(float(best[j, k]), who[j, k][:2].strip(), float(np.arctan2(t_[k, 1], t_[k, 0]) + (np.pi if who[j, k][2] == '<' else 0)), *map(float, w[k] + nr[k] * off[j])) for j, k in np.argwhere(ok)]

def arrowsof(i): return findarrows(ROADS[i])

# ---------------------------------------------------------------- lane lines
def runs(t):
    r = []
    for g0, g1, *_ in t:
        if r and g0 - r[-1][1] < .7: r[-1][1] = g1
        else: r.append([g0, g1])
    return np.array(r)

def onroad(q, t):
    """0 for a line on the road, 1 for one on the pavement (cycle track), None for hedges, walls and leaves."""
    k = (t[:, 2] / DS).astype(int).clip(0, len(q['s']) - 1); L = t[:, 1] - t[:, 0]; o = t[:, 3]; on = L.sum(); le, re, hid = q['le'][k], q['re'][k], q['hid']; row = ((o + HW) / DO).round().astype(int).clip(6, len(q['off']) - 7); dark = np.average([hid[max(j - 6, 0):j + 7, i].mean() for j, i in zip(row, k)], weights=L)
    kk = np.arange(int(t[0, 0] / DS), min(int(t[-1, 1] / DS) + 1, hid.shape[1])); vis = (~hid[((np.interp(kk * DS, t[:, 2], o) + HW) / DO).round().astype(int).clip(0, len(q['off']) - 1), kk]).sum() * DS
    if dark > .35 or on < .2 * vis: return None
    if np.average((o > le - .15) & (o < re + .15), weights=L) > .75: return 0 if on >= 8 or len(runs(t)) >= 4 else None
    return 1 if q['urban'] and .3 < np.average(np.where(o < 0, le - o, o - re), weights=L) < 5.5 and dark < .12 and on >= 14 and on / vis > .55 else None

def pattern(t):
    """Painted stretches of a line. Regular dashes are put back where trees or cars hide them."""
    R = runs(t); L = R[:, 1] - R[:, 0]; on = L.sum() / (R[-1, 1] - R[0, 0])
    if len(R) < 4 or on > .8 or np.median(L) > 14:
        m = [R[0].tolist()]
        for a, b in R[1:]:
            if a - m[-1][1] < (26 if on > .62 else 3): m[-1][1] = b
            else: m.append([a, b])
        return m
    d = np.median(L[L < 8]) if (L < 8).any() else np.median(L); c = R.mean(1); st = np.diff(c); g = np.median(st[st < np.median(st) * 1.6]); ps = np.arange(g * .9, g * 1.1, .01); z = np.exp(2j * np.pi * c[None] / ps[:, None]).sum(1); i = np.abs(z).argmax(); p = ps[i]; ph = np.angle(z[i]) / (2 * np.pi) * p
    if abs(z[i]) / len(c) < .8 or d / p > .85: return R.tolist()
    D = []
    for k in range(int(np.ceil((R[0, 0] + d / 2 - p * .3 - ph) / p)), int(np.floor((R[-1, 1] - d / 2 + p * .3 - ph) / p)) + 1): m = ph + k * p; j = np.abs(c - m).argmin(); m = c[j] if abs(c[j] - m) < .6 else m; D.append([m - d / 2, m + d / 2])
    for (a, b), l in zip(R, L):
        if l > d * 1.7: D = [x for x in D if x[1] < a or x[0] > b] + [[a, b]]  # a solid stretch within a dashed line
    return sorted(D)

def lanelines(Q):
    out = []
    for q in Q:
        if q['i'] in DIG: continue
        nr = frame(q['w'])[1]; n = len(q['off'])
        for t in q['T']:
            kind = onroad(q, t)
            if kind is None: continue
            k = np.arange(int(t[0, 0] / DS), min(int(np.ceil(t[-1, 1] / DS)) + 1, len(q['s']))); wt = np.zeros(len(k)); y = np.interp(k * DS, t[:, 2], t[:, 3])
            for g0, g1, A, B, sl, _ in t: z = (k * DS >= g0) & (k * DS <= g1); y[z] = B + sl * (k[z] * DS - A); wt[z] = 1
            y = even(y, wt + .002, 400. if len(k) < 160 else 3000.); z = wt > 0; j = ((y + HW) / DO).round().astype(int).clip(6, n - 7)[z]; L = q['m'].mean(2); prof = np.stack([L[j + e, k[z]] for e in range(-6, 7)]); lo = np.minimum(prof[:2].mean(0), prof[-2:].mean(0)); ink = np.median((np.clip(prof - lo, 0, None).sum(0) * DO) / np.maximum(215 * lo / 150 - lo, 30))  # painted width in metres
            out.append(dict(q=q['i'], kind=kind, ink=float(ink), up=q['up'][k], k=k, y=y, on=pattern(t), pts=q['w'][k] + nr[k] * y[:, None]))
    out.sort(key=lambda l: -sum(b - a for a, b in l['on'])); keep = []; seen = np.zeros((0, 2))  # the same line seen from two roads: the longer one stays
    for l in out:
        segs = []
        for a, b in l['on']:
            z = (l['k'] * DS >= a - .13) & (l['k'] * DS <= b + .13); p = l['pts'][z]
            if z.sum() >= 3 and not (len(seen) and np.mean(cKDTree(seen).query(p)[0] < .45) > .4): segs.append((p, bool(l['up'][z].mean() > .5)))
        if segs: keep.append(dict(kind=l['kind'], ink=l['ink'], q=l['q'], on=[len(p) * DS for p, _ in segs], segs=segs)); seen = np.concatenate([seen, *[p for p, _ in segs]])
    return keep

# ---------------------------------------------------------------- all other paint: stop lines, hatching, red cycle crossings
def whole(g):
    """Pieces without holes."""
    out = []
    for p in parts(g):
        if not p.interiors: out.append(p); continue
        x0, z0, x1, z1 = p.bounds; c = shapely.Polygon(p.interiors[0]).centroid; a, b = ((x0, z0, c.x, z1), (c.x, z0, x1, z1)) if x1 - x0 > z1 - z0 else ((x0, z0, x1, c.y), (x0, c.y, x1, z1)); out += whole(p.intersection(shapely.box(*a))) + whole(p.intersection(shapely.box(*b)))
    return [p for p in out if p.area > .02]

def tile(a):
    x0, z0, n, area, explained, arr, deck = a; mg = 6; X, Z = x0 - mg, z0 - mg; N = (n + 2 * mg) * 5; px, pz = int((X + 1000) * 5), int((Z + 1000) * 5); src = np.zeros((N, N, 3), np.uint8); s = PHOTO[max(pz, 0):pz + N, max(px, 0):px + N]; src[max(-pz, 0):max(-pz, 0) + s.shape[0], max(-px, 0):max(-px, 0) + s.shape[1]] = s; N *= 2
    im = cv2.resize(src, (N, N), interpolation=cv2.INTER_CUBIC).astype(np.float32); L = im.mean(2); op = cv2.GaussianBlur(cv2.morphologyEx(L, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (11, 11))), (0, 0), 2); th = (L - op) / np.maximum(cv2.blur(op, (25, 25)), 25); b, g, r = im[..., 0], im[..., 1], im[..., 2]; sat = (r - b) / (L + 1); veg = cv2.blur((2 * g - b - r) / (b + g + r + 1), (15, 15)) > .04
    f = lambda p: np.round((np.asarray(p)[:, :2] - [X, Z]) * PX * 8).astype(np.int32); road, high, ex = (np.zeros((N, N), np.uint8) for _ in range(3)); inside = lambda c: x0 <= c[0] < x0 + n and z0 <= c[1] < z0 + n
    for q in parts(area):
        cv2.fillPoly(road, [f(q.exterior.coords)], 1, 8, 3)
        for h in q.interiors:
            if shapely.Polygon(h).area > 25: cv2.fillPoly(road, [f(h.coords)], 0, 8, 3)
    for q in parts(deck): cv2.fillPoly(high, [f(q.exterior.coords)], 1, 8, 3)
    for p in explained: cv2.polylines(ex, [f(p)], False, 1, 6, 8, 3)
    for p in arr: cv2.fillPoly(ex, [f(p)], 1, 8, 3); cv2.polylines(ex, [f(p)], True, 1, 7, 8, 3)
    i, j = np.meshgrid((np.arange(N) / PX + X + 1000).astype(int).clip(0, 1999), (np.arange(N) / PX + Z + 1000).astype(int).clip(0, 1999)); low = (ND[j, i] < 1.) | (high > 0)
    red = ((cv2.blur((r - (g + b) / 2) / (L + 1), (5, 5)) > .2) & (cv2.dilate(road, np.ones((121, 121), np.uint8)) > 0) & low).astype(np.uint8); disc = lambda n: cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (n, n)); red = cv2.morphologyEx(cv2.morphologyEx(cv2.morphologyEx(red, cv2.MORPH_OPEN, disc(3)), cv2.MORPH_CLOSE, disc(9)), cv2.MORPH_OPEN, disc(9))
    q, tree = cv2.findContours(red, cv2.RETR_CCOMP, cv2.CHAIN_APPROX_SIMPLE); reds = []; own = shapely.box(x0 - .02, z0 - .02, x0 + n + .02, z0 + n + .02)
    for k, c in enumerate(q):  # crossings around a junction form a ring: keep its middle open. Cut at the border of the tile, joined again in marks()
        if tree[0][k][3] < 0 and len(c) > 3 and cv2.contourArea(c) / PX ** 2 > 1: reds += [np.array(p.exterior.coords)[:-1] for p in whole(shapely.Polygon((c[:, 0] + .5) / PX + [X, Z], [(h[:, 0] + .5) / PX + [X, Z] for m, h in enumerate(q) if tree[0][m][3] == k and cv2.contourArea(h) / PX ** 2 > 6]).buffer(0).intersection(own))]
    M = ((th > .11) & (road > 0) & (sat < .2) & (sat > -.12) & ~veg & (ex == 0) & (cv2.dilate(red, np.ones((9, 9), np.uint8)) == 0)).astype(np.uint8); cnt, lab, st, cen = cv2.connectedComponentsWithStats(M, connectivity=8); bars, thin = [], []
    for i in range(1, cnt):
        x, y, w, h, ar = st[i]; ar /= PX * PX; c = np.array([X, Z]) + cen[i] / PX
        if ar < .15 or not inside(c): continue
        z = lab[y:y + h, x:x + w] == i; j, k = np.nonzero(z)
        if th[y:y + h, x:x + w][z].mean() < .15 or not low[y + h // 2, x + w // 2]: continue
        (_, _), (l1, l2), ang = cv2.minAreaRect(((np.stack([k + x, j + y], 1) + .5) * 10 - cen[i] * 10).astype(np.float32)); l1, l2, ang = l1 / 100 + .1, l2 / 100 + .1, np.radians(ang)
        if l1 < l2: l1, l2, ang = l2, l1, ang + np.pi / 2
        u = np.array([np.cos(ang), np.sin(ang)]); v = np.array([-u[1], u[0]]); con = th[y:y + h, x:x + w][z].mean()
        if l2 < .42 and l1 >= 1.3: thin.append(np.array([c - u * (l1 / 2 - .05), c + u * (l1 / 2 - .05)]))
        elif ar / (l1 * l2) > .62 and .38 <= l2 <= 1.1 and l1 >= 1.5 and con > .2: a_, b_ = u * (l1 - .1) / 2, v * min(.5, max(.3, l2 - .1)) / 2; bars.append(np.array([c - a_ - b_, c + a_ - b_, c + a_ + b_, c - a_ + b_]))
        elif ar > 1.2 and con > .24 and l2 > .6 and l1 > 1.8:
            q, tree = cv2.findContours(cv2.copyMakeBorder(z.astype(np.uint8), 1, 1, 1, 1, cv2.BORDER_CONSTANT), cv2.RETR_CCOMP, cv2.CHAIN_APPROX_SIMPLE); ring = lambda c: (cv2.approxPolyDP(c, .9, True)[:, 0] - .5 + [x, y]) / PX + [X, Z]
            for n, t in enumerate(tree[0]):
                if t[3] >= 0 or len(ring(q[n])) < 3: continue
                g = shapely.Polygon(ring(q[n])).buffer(0)
                for m in range(len(q)):
                    if tree[0][m][3] == n and cv2.contourArea(q[m]) > .06 * PX * PX and len(ring(q[m])) > 2: g = g.difference(shapely.Polygon(ring(q[m])).buffer(0))  # asphalt between the stripes
                bars += [np.array(p.exterior.coords)[:-1] for p in whole(g)]
    return bars, thin, reds

def hatching():
    """The white stripes inside the areas outlined by hand."""
    out = []
    for h in HATCH:
        g = shapely.Polygon(h).buffer(.25); x0, z0, x1, z1 = (int(v) for v in np.floor(np.array(g.bounds)) + [-3, -3, 4, 4]); im = cv2.resize(PHOTO[(z0 + 1000) * 5:(z1 + 1000) * 5, (x0 + 1000) * 5:(x1 + 1000) * 5], None, fx=2, fy=2, interpolation=cv2.INTER_CUBIC).astype(np.float32); L = cv2.GaussianBlur(im.mean(2), (0, 0), 1.2)
        z = np.zeros(L.shape, np.uint8); cv2.fillPoly(z, [np.round((np.array(g.exterior.coords) - [x0, z0]) * PX).astype(np.int32)], 1); k = (z > 0) & (cv2.blur((2 * im[..., 1] - im[..., 0] - im[..., 2]) / (im.sum(2) + 1), (9, 9)) < .025); lo, hi = np.percentile(L[k], (12, 95)); M = (k & (L > (lo + hi) / 2)).astype(np.uint8); q, tree = cv2.findContours(M, cv2.RETR_CCOMP, cv2.CHAIN_APPROX_SIMPLE); ring = lambda c: (cv2.approxPolyDP(c, 1.3, True)[:, 0] + .5) / PX + [x0, z0]
        for n, t in enumerate(tree[0]):
            if t[3] >= 0 or len(ring(q[n])) < 3 or cv2.contourArea(q[n]) < .35 * PX * PX: continue
            a = shapely.Polygon(ring(q[n])).buffer(0)
            for m in range(len(q)):
                if tree[0][m][3] == n and cv2.contourArea(q[m]) > .06 * PX * PX and len(ring(q[m])) > 2: a = a.difference(shapely.Polygon(ring(q[m])).buffer(0))
            out += [np.array(p.exterior.coords)[:-1] for p in whole(a)]
    return out

def otherpaint(area, lines, arr, deck):
    segs = [p for l in lines for p, _ in l['segs']]; mid = np.array([p.mean(0) for p in segs]); half = np.array([np.abs(p - p.mean(0)).max() for p in segs]); shapes = [p for a in arr for p in shape(a)]; am = np.array([p[0] for p in shapes]).reshape(-1, 2); jobs = []; n = 80
    for x in range(-1000, 1000, n):
        for z in range(-1000, 1000, n):
            b = shapely.box(x - 6, z - 6, x + n + 6, z + n + 6)
            if area.intersects(b): c = np.array([x + n / 2, z + n / 2]); jobs.append((x, z, n, area.intersection(b), [segs[i] for i in np.nonzero(np.abs(mid - c).max(1) < half + n / 2 + 6)[0]], [shapes[i] for i in np.nonzero(np.abs(am - c).max(1) < n)[0]], deck.intersection(b)))
    with ProcessPoolExecutor(4, mp_context=get_context('fork')) as ex: res = list(ex.map(tile, jobs, chunksize=2))
    bars, thin, reds = [sum((r[k] for r in res), []) for k in range(3)]; H = shapely.unary_union([shapely.Polygon(h).buffer(.6) for h in HATCH]); out = lambda p: not H.contains(shapely.Point(p.mean(0)))
    return [p for p in bars if out(p)] + hatching(), [p for p in thin if out(p)], reds

# ---------------------------------------------------------------- the road surface
def strip(w, a, b, step=4):
    """Area between two offsets along a line."""
    nr = frame(w)[1]; l, r = w + nr * a[:, None], w + nr * b[:, None]; e = list(range(0, len(w) - 1, step)) + [len(w) - 1]; q = [shapely.Polygon([l[u], l[v], r[v], r[u]]).buffer(.01) for u, v in zip(e, e[1:]) if abs(b[u] - a[u]) + abs(b[v] - a[v]) > .02]; return shapely.unary_union(q).simplify(.02)

def pavement(q):
    """Width of the paved strip beside the road, left and right."""
    K = len(q['s'])
    if not q['urban']: return np.zeros(K), np.zeros(K)
    m = np.stack([cv2.blur(q['m'][..., i], (5, 5)) for i in range(3)], 2); L = m.mean(2); hid = (q['nd'] > 2.2) | (L < 45); paved = ((2 * m[..., 1] - m[..., 0] - m[..., 2]) / (m.sum(2) + 1) < .03) & (q['nd'] < 1.1); o = np.arange(.3, 6.6, .1); w = int(12 / DS); k = np.arange(K); out = []
    for e, sg in ((q['le'], -1), (q['re'], 1)):
        j = ((e[None] + sg * o[:, None] + HW) / DO).round().astype(int).clip(0, len(q['off']) - 1); h = hid[j, k[None]]; f = ndi.uniform_filter1d((paved[j, k[None]] & ~h).astype(float), w, axis=1); n = ndi.uniform_filter1d((~h).astype(float), w, axis=1); bad = (n > .15) & (f < .5 * n)
        v = np.where(bad.any(0), bad.argmax(0) * .1 + .3, 6.5); known = (n > .15).mean(0) > .6; v[v < .8] = 0; v = np.interp(k, k[known], v[known]) if known.any() else np.full(K, 2.); v = ndi.gaussian_filter1d(ndi.percentile_filter(v, 35, int(50 / DS)), int(5 / DS)); v = ndi.gaussian_filter1d(np.where((v < .7) | q['rural'], 0, np.minimum(v, 4.5)), int(1.5 / DS)); out.append(np.where(v < .25, 0, v))
    return out

def fillets(R, r, small=1500):
    """Kerbs run round corners in a curve; the pieces of road that adds."""
    holes = shapely.unary_union([shapely.Polygon(h) for g in parts(R) for h in g.interiors if shapely.Polygon(h).area < small]); shapely.prepare(holes); ok = []
    for p in parts(R.buffer(r, quad_segs=10).buffer(-r, quad_segs=10).difference(R)):
        if not .3 < p.area < .8 * r * r or holes.intersects(p.representative_point()): continue
        x0, z0, x1, z1 = p.bounds; c = shapely.clip_by_rect(R, x0 - 3, z0 - 3, x1 + 3, z1 + 3).buffer(0); near = parts(c.intersection(p.buffer(1.))); touch = p.boundary.intersection(c.buffer(.02)).length / p.length
        if len(near) == 1 and touch > .5: ok.append(p)
    return ok

def surface(small, Q, bars, deck):
    low, high, pave, open_ = [], [], [], []
    for q in Q:
        q['vl'], q['vr'] = pavement(q)
        for on in (~q['up'], q['up']):
            lab, n = ndi.label(on)
            for i in range(1, n + 1):
                k = np.nonzero(lab == i)[0]; k = np.arange(max(k[0] - 1, 0), min(k[-1] + 2, len(on)))
                if len(k) < 9: continue
                g = strip(q['w'][k], q['le'][k], q['re'][k])
                if q['up'][k[len(k) // 2]]: high.append(g.intersection(deck)); g = g.difference(deck)
                low.append(g); z = k[q['rural'][k]]; open_ += [strip(q['w'][z], q['le'][z], q['re'][z])] if len(z) > 9 else []
        if q['urban']: pave.append(strip(q['w'], q['le'] - q['vl'], q['re'] + q['vr']).difference(deck))
    segs = [(shapely.LineString(smooth(np.array(l.coords)[:, :2], 1., 2.)[1]) if l.length > 4 else l, w, n, c) for l, w, n, c in small if l.length > .5]
    lay = streets.layout(segs, RGB, ND); sides = shapely.unary_union([l.buffer(o[0] / 2) for (l, *_), o in zip(segs, lay)])
    low += [shapely.Polygon(h).buffer(.3).difference(deck) for h in HATCH]; big = shapely.unary_union(low).buffer(.35).buffer(-.35).simplify(.03); R = shapely.unary_union([big, sides]); f = [(p, 1.4) for p in fillets(R, 4.5)] + [(p, 0) for p in fillets(R, 7.5) if big.distance(p) < .3]; R = shapely.unary_union([R, *[p.buffer(.02) for p, _ in f]]).buffer(.6, quad_segs=6).buffer(-.6, quad_segs=6)
    paint = shapely.unary_union([shapely.Polygon(p).buffer(0) for p in bars]); isl, more = [], [p for p in parts(shapely.unary_union([shapely.Polygon(h) for g in parts(R) for h in g.interiors])) if any(p.contains(shapely.Point(c)) and p.area < 120 for c in FILL)]
    for h in parts(R.buffer(3.5).buffer(-3.5).difference(R)):  # gaps between roads: painted ones belong to the road, the others are islands
        if h.area < 1.5 or h.area > 900 or h.distance(big) > .5 or deck.contains(h.representative_point()): continue
        x0, z0, x1, z1 = h.bounds; X, Z = np.meshgrid(np.arange(x0, x1, .4), np.arange(z0, z1, .4)); k = shapely.contains_xy(h, X, Z)
        if k.sum() < 6 or h.intersection(paint).area > .12 * h.area: more.append(h); continue
        c = PHOTO[((Z[k] + 1000) * 5).astype(int).clip(0, 9999), ((X[k] + 1000) * 5).astype(int).clip(0, 9999)].astype(np.float32)
        if ((2 * c[:, 1] - c[:, 0] - c[:, 2]) / (c.sum(1) + 1) > .035).mean() < .35: isl.append(h.buffer(.05))
    R = shapely.unary_union([R, *[m.buffer(.05) for m in more]]).buffer(.5).buffer(-.5); walk = [p.buffer(d) for p, d in f if d and sides.distance(p) < .3]
    V = shapely.unary_union([*pave, *[l.buffer(o[0] / 2 + o[1]) for (l, *_), o in zip(segs, lay)], *walk, *isl]); high += [d for d in parts(deck) if d.distance(shapely.Point(DECK[0])) < 1]; high = shapely.unary_union(high); R = shapely.unary_union([R, *[shapely.intersection(d.boundary, R.buffer(.7)).buffer(3).intersection(high) for d in parts(deck)]]); return R, V, high, shapely.unary_union(open_), segs, lay  # the road goes on a little below the end of a bridge

# ---------------------------------------------------------------- heights and bridges
raster = lambda g, n=2000: _fill(np.zeros((n, n), np.uint8), g, n / 2000) > 0
def _fill(m, g, s):
    f = lambda c: np.round(((np.asarray(c)[:, :2] + 1000) * s - .5) * 16).astype(np.int32)
    for p in parts(g):
        h = np.zeros_like(m); cv2.fillPoly(h, [f(p.exterior.coords)], 1, 8, 4)
        for i in p.interiors: cv2.fillPoly(h, [f(i.coords)], 0, 8, 4)
        m |= h
    return m

def underpass(Q, G):
    """The junction at the Sundgaubrücke lies on a wide bridge, but the terrain model has it filled in. Digs the road below free again."""
    G = G.copy(); a, b = Q[1], Q[3]; hole = []; cell = np.stack(np.meshgrid(np.arange(2000) - 999.5, np.arange(2000) - 999.5), -1)
    for q, s0, s1, lo, hi in ((a, 546, 612, -5.4, 6.3), (b, 978, 1046, -5.4, 6.0)):
        k = np.arange(int(s0 / DS), int(s1 / DS)); g = strip(q['w'][k], np.full(len(k), lo), np.full(len(k), hi)); hole.append(g); at = lambda s: np.median([G[int(p[1] + 1000), int(p[0] + 1000)] for p in q['w'][int(s / DS) - 8:int(s / DS) + 9]]); h0, h1 = at(s0 - 3), at(s1 + 3)
        m = raster(g); t = cKDTree(q['w'][k]).query(cell[m])[1] / len(k); G[m] = h0 + (h1 - h0) * t
    return G, shapely.unary_union(hole).buffer(.6).buffer(-.6)

def bridges(path, hole):
    """Outlines of the road bridges. They reach a few metres onto solid ground, so that nothing gapes at the ends."""
    out = []
    for r in pq.read_table(path).to_pylist():
        if r['subtype'] != 'bridge': continue
        g = geom(r['geometry'])
        if g.geom_type != 'Polygon' or g.area < 1000 or not BOX.contains(g.centroid): continue
        if g.distance(hole) < 1: g = shapely.Polygon(DECK)  # drawn too roughly in the map
        out.append(g)
    return out

def bridge_ends(D, Q):
    out = []
    for d in D:
        if d.distance(shapely.Point(DECK[0])) < 1: out.append(d); continue
        add = [d]
        for q in Q:
            k = np.nonzero(q['up'] & shapely.contains_xy(d, *q['w'].T))[0]
            if len(k) < 60 or q['urban']: continue
            for a, b in ((k[0] - 20, k[0] + 8), (k[-1] - 8, k[-1] + 20)):
                e = np.arange(max(a, 0), min(b, len(q['s']))); add.append(strip(q['w'][e], q['le'][e] - .9, q['re'][e] + .9)); q['up'][e] = True
        out.append(shapely.unary_union(add).buffer(1.6, join_style='mitre').buffer(-1.6, join_style='mitre').simplify(.05))
    return out

def soft(a, m, r=4, s=1.7, tol=.35):
    """Smooths heights over road cells only, and never across a step such as a wall or the edge of a bridge."""
    a = a.astype(np.float32); S = np.zeros_like(a); W = np.zeros_like(a); m = m.astype(np.float32); A, M = np.pad(a, r, mode='edge'), np.pad(m, r); n, k = a.shape
    for i in range(-r, r + 1):
        for j in range(-r, r + 1):
            if i * i + j * j > r * r + 1: continue
            c = np.s_[r + i:r + i + n, r + j:r + j + k]; b = A[c]; w = M[c] * np.exp(-((b - a) / tol) ** 2 / 2 - (i * i + j * j) / (2 * s * s)); S += w * b; W += w
    return np.where(W > .02, S / np.maximum(W, 1e-6), a)

def mend(G, road, D, W):
    """Small tunnels for paths cut notches into the edge of the road above them in the terrain model. Fills those: road that lies clearly lower than most of the road around it."""
    m = raster(road.buffer(1.3)); keep = raster(shapely.unary_union([*[shapely.LineString(w).buffer(16) for w in W], *[d.buffer(12) for d in D]])); G = G.copy(); n = 0; total = np.maximum(ndi.uniform_filter(m.astype(np.float32), 9) * 81, 1)
    for _ in range(3):
        A = np.where(m, G, -1e3); C, S = np.zeros(G.shape, np.float32), np.zeros(G.shape, np.float32)
        for dz in range(-4, 5):
            for dx in range(-4, 5): b = np.roll(A, (dz, dx), (0, 1)); h = b > G + .5; C += h; S += np.where(h, b, 0)
        bad = m & ~keep & (C > .55 * total); G[bad] = (S / np.maximum(C, 1))[bad]; n += int(bad.sum())
    return G, n

def heights(G, S, road, D):
    """Two functions for any points: height of the ground, and height of a bridge above."""
    dk = shapely.unary_union(D); on = raster(dk); low = raster(road.buffer(.4)); even_ = soft(G, low); base = ndi.gaussian_filter(G, .5); near = raster_dist(road)
    # the bridge: what lies flat and high in the surface model, without the edge towards the road below; at its ends it runs on into the road
    top, over, far = even_.copy(), even_.copy(), np.full(G.shape, 99., np.float32)
    for d in D:
        x0, z0, x1, z1 = np.array(d.bounds) + 1000; c = np.s_[int(z0) - 30:int(z1) + 31, int(x0) - 30:int(x1) + 31]; g, o, r = G[c], on[c], low[c] & ~on[c]; t = ndi.median_filter(S[c], 5); hi = o & (t > ndi.percentile_filter(np.where(o, t, 0), 85, 15) - .5) & (t < ndi.median_filter(np.where(o, t, g), 21) + .8)
        k, idx = ndi.distance_transform_edt(~hi, return_indices=True); idx = tuple(idx); t = np.where(hi, t, np.where(o, t[idx], g)); m = hi | r & (k < 12) & (abs(g - t[idx]) < 1.2); u = soft(t, m, 6, 3.); u = np.where(o & ~hi, u[idx], u); z = k < 12; top[c][z] = u[z]; z = k < 6; over[c][z] = np.where(m, u, u[idx])[z]; far[c] = np.minimum(far[c], k)
    at = lambda a, X, Z: ndi.map_coordinates(a, [Z + 999.5, X + 999.5], order=1, mode='nearest'); inner = dk.buffer(-.2)
    bridge = lambda X, Z: at(over, X, Z)
    def ground(X, Z, x=None, z=None):  # x, z: where to read the height, when that is not the point itself (beside walls)
        x, z = (X, Z) if x is None else (x, z); u = at(top, x, z); w = np.clip(1.6 - near(X, Z), 0, 1); b = at(even_, x, z); t = np.clip((12 - at(far, x, z)) / 8, 0, 1) * (abs(u - b) < .5) * ~shapely.contains_xy(inner, X, Z); b = b * (1 - t) + u * t
        h = at(base if x is X else G, x, z); h = h * (1 - w) + b * w; return np.where(shapely.contains_xy(dk, X, Z) & (u - h < .8), u - .03, h)
    return ground, bridge

def walls(Q, G):
    """Retaining walls beside the underpass: where the ground jumps up right of the road."""
    out = []; at = lambda p: ndi.map_coordinates(G, [p[..., 1] + 999.5, p[..., 0] + 999.5], order=1, mode='nearest')
    for q in (Q[1], Q[3]):
        k = np.arange(0, len(q['s']), 2); w, nr = q['w'][k], frame(q['w'])[1][k]; o = np.arange(-.4, 5.6, .2); g = at(w[:, None] + nr[:, None] * (q['re'][k][:, None] + o[None])[..., None]); lo, hi = g[:, :3].min(1), g[:, 5:].max(1)
        jump = np.stack([g[:, i + 8] - g[:, i] for i in range(g.shape[1] - 8)], 1).max(1); ok = (hi - lo > .9) & (jump > .72 * (hi - lo)) & (np.hypot(*(w - np.array(DECK[0])).T) < 330); ok = ndi.binary_opening(ndi.binary_closing(ok, np.ones(25)), np.ones(25)); lab, n = ndi.label(ok); mid = (g > (lo + hi)[:, None] / 2).argmax(1) * .2 - .4
        for i in range(1, n + 1):
            z = np.nonzero(lab == i)[0]
            if len(z) < 50 or (hi - lo)[z].max() < 1.4: continue
            y = even(ndi.median_filter(q['re'][k][z] + mid[z], 9, mode='nearest'), np.ones(len(z)), 300.); y = np.maximum(y, q['re'][k][z] + .45); out.append(w[z] + nr[z] * y[:, None])
    return out

def terrain(ground, D, W, cell=2, tile=40, fine=.5):
    """Posts every 2 m everywhere, and every 0.5 m in the tiles with walls or bridges. Fine tiles meet their neighbours without a gap."""
    n = 2000 // cell + 1; X, Z = np.meshgrid(np.arange(n) * cell - 1000., np.arange(n) * cell - 1000.); H = ground(X, Z); line = shapely.unary_union([shapely.LineString(w) for w in W]); pts = np.concatenate([np.c_[w, frame(w)[1]] for w in W]); tree = cKDTree(pts[:, :2])
    def beside(X, Z):  # the ground stays level right up to a wall
        d, i = tree.query(np.stack([X, Z], -1), distance_upper_bound=1.6); z = d < 1.5; q = pts[np.where(z, i, 0)]; sd = (X - q[..., 0]) * q[..., 2] + (Z - q[..., 1]) * q[..., 3]; m = np.where(z, np.where(sd >= .5, 1.5, -1.5) - sd, 0); return X + q[..., 2] * m, Z + q[..., 3] * m
    want = shapely.unary_union([line.buffer(3), *[d.boundary.buffer(2) for d in D]]); shapely.prepare(want); T = [(i, j) for j in range(2000 // tile) for i in range(2000 // tile) if want.intersects(shapely.box(i * tile - 1000, j * tile - 1000, (i + 1) * tile - 1000, (j + 1) * tile - 1000))]; m = int(tile / fine) + 1; r = int(cell / fine); F = []; have = set(T)
    for i, j in T:
        x, z = np.meshgrid(np.arange(m) * fine + i * tile - 1000, np.arange(m) * fine + j * tile - 1000); h = ground(x, z, *beside(x, z)); a, b = i * tile // cell, j * tile // cell; c = tile // cell; H[b:b + c + 1, a:a + c + 1] = h[::r, ::r]; F.append(h)
    t = np.arange(m) / r
    for (i, j), h in zip(T, F):
        a, b = i * tile // cell, j * tile // cell; c = tile // cell; g = H[b:b + c + 1, a:a + c + 1]; h[::r, ::r] = np.where(np.isin(np.arange(c + 1), [0, c])[:, None] | np.isin(np.arange(c + 1), [0, c])[None], g, h[::r, ::r])
        for di, dj, e in ((-1, 0, np.s_[:, 0]), (1, 0, np.s_[:, -1]), (0, -1, np.s_[0, :]), (0, 1, np.s_[-1, :])):
            if (i + di, j + dj) not in have: h[e] = np.interp(t, np.arange(c + 1), g[e])
    return H, T, F

def decks(D, high, bridge, cell=2):
    """For each bridge: grid of heights, asphalt, bare concrete, outline."""
    out = []
    for d in D:
        x0, z0, x1, z1 = d.bounds; i0, j0, i1, j1 = int((x0 + 1000) // cell), int((z0 + 1000) // cell), int((x1 + 1000) // cell) + 2, int((z1 + 1000) // cell) + 2; X, Z = np.meshgrid(np.arange(i0, i1) * cell - 1000., np.arange(j0, j1) * cell - 1000.); h = bridge(X, Z); r = d.intersection(high); out.append(dict(i=i0, j=j0, h=h, road=cells(r, i0, j0, h.shape), rest=cells(d.difference(high), i0, j0, h.shape), line=np.array(max(parts(d), key=lambda p: p.area).exterior.coords)[:-1, :2]))
    return out

def raster_dist(g):
    d = cv2.distanceTransform((~raster(g, 4000)).astype(np.uint8), cv2.DIST_L2, 5) / 2; return lambda X, Z: ndi.map_coordinates(d, [(Z + 1000) * 2 - .5, (X + 1000) * 2 - .5], order=1, mode='nearest')

def cells(g, i0, j0, shp, cell=2):
    """Triangles of an area, cut along the posts, so that it bends exactly like the ground does."""
    V, T = [], []; shapely.prepare(g)
    for j in range(shp[0] - 1):
        for i in range(shp[1] - 1):
            x, z = (i0 + i) * cell - 1000, (j0 + j) * cell - 1000
            for t in (((x, z), (x, z + cell), (x + cell, z)), ((x + cell, z), (x, z + cell), (x + cell, z + cell))):
                for p in parts(shapely.Polygon(t).intersection(g)):
                    r = [np.array(c.coords)[:-1, :2] for c in [p.exterior, *p.interiors]]; v = np.concatenate(r); T.append(earcut.triangulate_float64(v, np.cumsum([len(q) for q in r]).astype(np.uint32)).astype(int) + sum(len(q) for q in V)); V.append(v)
    return np.concatenate(V) if V else np.zeros((0, 2)), np.concatenate(T) if T else np.zeros(0, int)

# ---------------------------------------------------------------- everything together
def dotted(p, on, off):
    """A line as short dashes."""
    l = shapely.LineString(p); return [np.array(substring(l, a, min(a + on, l.length)).coords) for a in np.arange(0, l.length - on * .5, on + off)]

def marks(Q, lines, arr, bars, thin, reds, road, pave, high, dk, W):
    """Clean shapes for the game: lines as [width, bridge, points], other shapes as outlines."""
    L, F, B = [], [], []; on = shapely.unary_union([road.difference(dk), high]).buffer(.3); onwalk = shapely.unary_union([on, pave]); shapely.prepare(on); cross = shapely.Polygon(DECK); rim = shapely.unary_union([cross.exterior.buffer(1.1), *[shapely.LineString(w).buffer(1.3) for w in W]]).difference(shapely.unary_union([road, high]).difference(cross.exterior.buffer(1.1)).buffer(-.9)); shapely.prepare(cross); shapely.prepare(rim)  # bright tops of walls look like paint
    up = lambda p: int(dk.contains(shapely.Point(np.asarray(p).mean(0))) or cross.intersects(shapely.MultiPoint(np.asarray(p)))); red = parts(shapely.unary_union([shapely.Polygon(p).buffer(.04, join_style='mitre') for p in reds]).simplify(.2).buffer(-.45, join_style='mitre').buffer(.45, join_style='mitre').simplify(.25)); red = [q for q in red if q.area > 3.5 and q.intersection(on).area > .35 * q.area and q.intersection(onwalk).area > .8 * q.area]; red = [b if q.area > .72 * (b := q.minimum_rotated_rectangle).area else q for q in red]; redU = shapely.unary_union(red); dirs = np.concatenate([np.c_[q['w'][::8], frame(q['w'])[0][::8]] for q in Q]); tree = cKDTree(dirs[:, :2])
    for l in lines:
        for p, u in l['segs']:
            if cross.intersects(shapely.MultiPoint(p)):
                if l['q'] in (1, 3): continue  # these run below the junction, where the photo shows nothing of them
                u = True
            if len(red) and np.mean(shapely.distance(shapely.points(p), redU.boundary) < .55) > .5: L += [(.25, u, s) for s in dotted(p, .5, .25)]; continue
            regular = np.median(l['on']) < 8 and len(l['on']) > 3; L.append((.25 if l['ink'] > .235 and (regular or l['ink'] > .3) else .12 if l['kind'] else .15, u, p))
    have = cKDTree(np.concatenate([p for _, _, p in L])); solid = cKDTree(np.concatenate([p for l in lines for p, _ in l['segs'] if len(p) * DS > 10])); shapely.prepare(road); shapely.prepare(high)
    for q in Q:  # edge lines of the fast roads, where the photo shows them only in part
        nr = frame(q['w'])[1]
        if q['i'] in DIG: L += [(.12, False, s) for s in dotted(q['w'][8:-8], 3, 6)]
        if not q['rural'].any(): continue
        for e, sg in ((q['le'], -1), (q['re'], 1)):
            d = solid.query(q['w'] + nr * e[:, None])[0]; k = np.arange(len(e)); z = np.nonzero(d < 1.7)[0]; gap = np.full(len(e), .4)  # as far from the edge as the visible part of the line
            if len(z): far = ndi.distance_transform_edt(d >= 1.7) * DS; t = np.clip(1.5 - far / 80, 0, 1); gap = ndi.gaussian_filter1d(np.interp(k, z, d[z]) * t + .4 * (1 - t), 4 / DS, mode='nearest')
            p = q['w'] + nr * (e - sg * gap)[:, None]; o = q['w'] + nr * (e + sg * .9)[:, None]; ok = (have.query(p)[0] > .9) & ~np.where(q['up'], shapely.contains_xy(high, *o.T), shapely.contains_xy(road, *o.T)) & (np.abs(np.gradient(e)) < .06) & BOXIN(p) & q['rural']; ok = ndi.binary_opening(ok, np.ones(24)); lab, n = ndi.label(ok)
            for i in range(1, n + 1): k = np.nonzero(lab == i)[0]; L.append((.15, bool(q['up'][k].mean() > .5), p[k]))
    for p in thin:
        if not shapely.LineString(p).within(on) or rim.contains(shapely.Point(p.mean(0))): continue
        d = (p[1] - p[0]) / np.hypot(*(p[1] - p[0])); t = dirs[tree.query(p.mean(0))[1], 2:]; across = abs(d @ t) < .5 and np.hypot(*(p[1] - p[0])) > 2.4; L += [(.12, up(p), s) for s in (dotted(p, .5, .25) if across else [p])]
    for a in arr: F += [(up(p), p) for p in shape(a)]
    no = shapely.unary_union([shapely.Point(c[:2]).buffer(c[2]) for c in SKIP]); bars = [p for p in bars if not rim.contains(shapely.Point(np.mean(p, 0)))]; bars = [np.array(q.exterior.coords)[:-1] for p in bars for q in (parts(shapely.Polygon(p).buffer(0).difference(no)) if shapely.Polygon(p).buffer(0).intersects(no) else [shapely.Polygon(p)]) if q.area > .15]; thin = [p for p in thin if all(np.hypot(*(p.mean(0) - c[:2])) > c[2] for c in SKIP)]; F += [(up(p), p) for p in bars if shapely.Polygon(p).buffer(0).within(on)]; B = [(up(np.array(r.exterior.coords)), np.array(r.exterior.coords)[:-1]) for r in (p for q in red for p in whole(q))]; return L, F, B
def rails(Q, road, high, ground, W):
    """Guard rails: along the median of the fast roads (one concrete barrier where it is narrow) and where the ground falls away beside them."""
    wall = cKDTree(np.concatenate(W)); out = []; T = [q for q in Q if q['cl'] == 'trunk' and q['one'] and not q['urban'] and len(q['s']) > 1200]; shapely.prepare(high); left = {q['i']: q['w'] + frame(q['w'])[1] * q['le'][:, None] for q in T}
    def add(kind, p, up, ok):
        ok = ok & BOXIN(p) & ~np.where(up, shapely.contains_xy(high, *p.T), shapely.contains_xy(road, *p.T)); ok = ndi.binary_opening(ok, np.ones(48)); lab, n = ndi.label(ok)
        for i in range(1, n + 1): k = np.nonzero(lab == i)[0]; k = k[np.unique(np.r_[np.arange(0, len(k), 8), len(k) - 1])]; out.append((kind, p[k], up[k]))
    for q in T:
        nr = frame(q['w'])[1]; L = left[q['i']]; o = [r for r in T if r is not q]; at = np.concatenate([left[r['i']] for r in o]); num = np.concatenate([np.full(len(left[r['i']]), r['i']) for r in o]); d, i = cKDTree(at).query(L); narrow = d < 3.4; near = ndi.binary_closing(narrow, np.ones(33)); add('wall', ndi.gaussian_filter1d((L + at[i]) / 2, 6, axis=0, mode='nearest'), q['up'], near & (num[i] > q['i'])); add('rail', L - nr * .7, q['up'], ~near & (d < 16) & (wall.query(L)[0] > 3))
        R = q['w'] + nr * q['re'][:, None]; drop = ground(*R.T) - ground(*(R + nr * 6).T); fall = ndi.binary_opening(ndi.binary_closing((drop > 1.3) & ~q['up'], np.ones(80)), np.ones(80)); add('rail', R + nr * .7, q['up'], fall & (wall.query(R)[0] > 3))
    return out

def furniture(geo, Q, road, high, pave, dk):
    """Street lamps and traffic lights at their real places, turned towards the road."""
    I = pq.read_table(f'{geo}/ov_infrastructure.parquet').to_pylist(); at = lambda c: [np.array(p.coords[0][:2]) for p in (geom(i['geometry']) for i in I if i['class'] == c) if BOX.contains(p)]; allroad = shapely.unary_union([road, high]).buffer(.3).buffer(-.3); edge = shapely.boundary(allroad); shapely.prepare(edge); shapely.prepare(allroad); L, S = [], []
    def aside(p, d=.55):  # out of the road
        q = shapely.Point(p); e = np.array(shapely.get_coordinates(edge.interpolate(edge.project(q)))[0]); v = e - p; n = np.hypot(*v)
        if allroad.contains(q): return e + v / max(n, 1e-6) * d, e
        return (e - v / max(n, 1e-6) * d if n < d else p), e
    for p in at('street_lamp'): q, e = aside(p); v = e - q; L.append((*q, float(np.arctan2(v[0], v[1]))))
    big = [q for q in Q if q['i'] not in DIG]; ends = np.concatenate([q['w'][[0, -1]] for q in big]); W = np.concatenate([q['w'] for q in Q]); num = np.concatenate([np.full(len(q['s']), q['i']) for q in Q]); step = np.concatenate([np.arange(len(q['s'])) for q in Q]); tree = cKDTree(W); T = [frame(q['w'])[0] for q in Q]
    for p in at('traffic_signals'):
        d, i = tree.query(p)
        if d > 5: continue
        q, k = Q[num[i]], step[i]; t = T[q['i']]; way = 1
        if not q['one']:  # towards the junction: where another big road is closest
            o = cKDTree(np.concatenate([r['w'] for r in Q if r is not q])); f = [o.query(q['w'][np.clip(k + g, 0, len(t) - 1)])[0] for g in (60, -60)]; way = 1 if f[0] < f[1] else -1
        u = t[k] * way; n = np.array([-u[1], u[0]]); right = q['re'][k] if way > 0 else -q['le'][k]; yaw = float(np.arctan2(-u[0], -u[1])); span = q['re'][k] - q['le'][k]  # the light looks at the oncoming traffic
        for side in (1, -1) if q['one'] and span > 5.5 else (1,):
            g = q['w'][k] + n * (right + .7 if side > 0 else -(-q['le'][k]) - .7)
            if allroad.contains(shapely.Point(g)):
                h = aside(g, .5)[0]
                if np.hypot(*(h - g)) > 4: continue
                g = h
            if all(np.hypot(*(g - np.array(o[:2]))) > 1.2 for o in S): S.append((*map(float, g), yaw, int(dk.contains(shapely.Point(g))), side))
    return L, S

def export(r, out):
    """public/world/road3d.json: everything above that the game draws as shapes of its own."""
    b64 = lambda a, t: base64.b64encode(np.asarray(a).astype(t).tobytes()).decode(); cm = lambda p: np.round(np.asarray(p) * 100).astype(int).ravel().tolist(); R = lambda v: round(float(v), 2)
    def mesh(ps):  # cut along the posts of the terrain, so that it lies flat on the road
        V, T, n = [], [], 0
        for p in ps:
            x0, z0, x1, z1 = p.bounds; i, j = int((x0 + 1000) // 2), int((z0 + 1000) // 2); v, t = cells(p, i, j, (int((z1 + 1000) // 2) - j + 2, int((x1 + 1000) // 2) - i + 2)); V.append(v); T.append(t.ravel() + n); n += len(v)
        return [b64(np.concatenate(V), '<f4'), b64(np.concatenate(T), '<u4')] if V else ['', '']
    lines_ = [[R(w), int(u), *cm(shapely.get_coordinates(shapely.LineString(p).simplify(.015)))] for w, u, p in r['L'] if BOXIN(p).all()]; shapes = {n: {str(u): mesh([shapely.Polygon(p).buffer(0) for v, p in r[k] if int(v) == u and BOXIN(np.asarray(p)).all()]) for u in (0, 1)} for n, k in (('white', 'F'), ('red', 'B'))}
    d = [dict(i=q['i'], j=q['j'], w=q['h'].shape[1], h=q['h'].shape[0], y=b64(np.round((q['h'] - 240) * 100), '<i2'), road=[b64(q['road'][0], '<f4'), b64(q['road'][1].ravel(), '<u4')], rest=[b64(q['rest'][0], '<f4'), b64(q['rest'][1].ravel(), '<u4')], line=cm(q['line'])) for q in r['decks']]
    json.dump(dict(lines=lines_, shapes=shapes, decks=d, walls=[cm(shapely.get_coordinates(shapely.LineString(w).simplify(.03))) for w in r['walls']], rails=[[k, *sum(([*cm(p), int(u)] for p, u in zip(P, U)), [])] for k, P, U in r['rails']], lamps=[[R(v) for v in l] for l in r['lamps']], lights=[[R(v) for v in l] for l in r['lights']], fine=dict(tiles=[[int(i), int(j)] for i, j in r['tiles']], y=b64(np.round((np.array(r['fine']) - 240) * 100), '<i2'))), open(out, 'w'), separators=(',', ':'))

BOXIN = lambda p: (np.abs(p) < 998).all(1)

def build(geo, full, ground, surf, log=print):
    """Reads the photo and returns everything the world files need."""
    global PHOTO, RGB, ND
    RGB = np.ascontiguousarray(full); PHOTO = RGB[..., ::-1].copy(); P = pieces(f'{geo}/ov_segment.parquet'); ND = (surf - ground).astype(np.float32); C = [(c, line(P, c)) for c in chains(P) if P[c[0][0]]['c'] in BIG]
    pre = sorted([(shapely.LineString(g).intersection(BOX).length, i) for i, (_, g) in enumerate(C)], reverse=True)[:4]; early = {k: dict(w=smooth(C[i][1], DS)[1]) for k, (_, i) in enumerate(pre)}; ground, hole = underpass(early, ground); D = bridges(f'{geo}/ov_infrastructure.parquet', hole); dk = shapely.unary_union(D); shapely.prepare(dk); ND = (surf - ground).astype(np.float32); ND[raster(dk)] = 0
    global ROADS
    ROADS = Q = bigroads(P, dk); arr = []
    with ProcessPoolExecutor(4, mp_context=get_context('fork')) as ex: found = list(ex.map(arrowsof, [q['i'] for q in Q if q['i'] not in DIG]))
    for a in sorted(sum(found, []), reverse=True):
        if all(np.hypot(a[3] - b[3], a[4] - b[4]) > 2.5 for b in arr): arr.append(a)
    xy = np.array([a[3:5] for a in arr])
    for q in Q:  # shafts of arrows are not lane lines
        nr = frame(q['w'])[1]; T = []
        for t in q['T']:
            k = (t[:, 2] / DS).astype(int).clip(0, len(q['s']) - 1); p = q['w'][k] + nr[k] * t[:, 3][:, None]; t = t[(np.hypot(p[:, None, 0] - xy[None, :, 0], p[:, None, 1] - xy[None, :, 1]).min(1) > 2.3) | (t[:, 1] - t[:, 0] > 5.6)]
            if len(t) and keepline(t): T.append(t)
        q['T'] = T
    lines = lanelines(Q); D = bridge_ends(D, Q); dk = shapely.unary_union(D); shapely.prepare(dk); area = shapely.unary_union([*[strip(q['w'], q['le'], q['re']) for q in Q], *[shapely.Polygon(h).buffer(.3) for h in HATCH]]).intersection(BOX); bars, thin, reds = otherpaint(area, lines, arr, dk); log('big roads', len(Q), 'arrows', len(arr), 'lines', len(lines), 'shapes', len(bars), 'red', len(reds))
    road, pave, high, rural, segs, lay = surface([w for w in ways(f'{geo}/ov_segment.parquet') if w[3] not in BIG], Q, bars, dk); W = walls(Q, ground); ground, n = mend(ground, road, D, W); log('mended', n, 'm2'); at, over = heights(ground, surf, road, D); H, T, F = terrain(at, D, W)
    L, Sh, B = marks(Q, lines, arr, bars, thin, reds, road, pave, high, dk, W); lamps, lights = furniture(geo, Q, road, high, pave, dk); g = rails(Q, road, high, at, W); log('walls', [len(w) // 2 for w in W], 'fine tiles', len(T), 'rails', len(g), 'lamps', len(lamps), 'lights', len(lights))
    for q in Q:
        for k in ('off', 'm', 'base', 'r', 'hid', 'nd', 'T'): q.pop(k)  # the unrolled photos
    return dict(P=P, Q=Q, D=D, road=road, pave=pave, high=high, rural=rural, segs=segs, lay=lay, H=H, tiles=T, fine=F, decks=decks(D, high, over), walls=W, rails=g, lamps=lamps, lights=lights, L=L, F=Sh, B=B, ground=ground, nd=ND)
