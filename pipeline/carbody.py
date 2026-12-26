"""Builds the parked cars as closed bodies from data sheets (carspecs.py): python3 carbody.py <out folder> [name ...]

A body is the space inside three outlines: the side view, the plan of the bumpers and the cross-section of the doors, joined with
rounded edges. Rays from a spine inside the car find its skin. Windows, lamps, openings and gaps are given in side, front or rear
view and stored as distances in one small picture per car, so their edges stay sharp at any size. Behind lamps and grilles there
is real depth: reflectors, lenses and bars. Only the left half is stored (x >= 0). s runs from the front bumper backwards."""
import base64, json, os, sys, zlib
import cv2, numpy as np, shapely, shapely.geometry as sg
from scipy.interpolate import PchipInterpolator
from scipy.ndimage import gaussian_filter, gaussian_filter1d, map_coordinates
from scipy.spatial import cKDTree

A = np.asarray
def smooth(a, b, x): t = np.clip((x - a) / (b - a), 0, 1); return t * t * (3 - 2 * t)
def curve(pts, step=.008):
    """Smooth line through points; a third value marks a sharp corner."""
    runs, run = [], []
    for p in pts:
        run.append(p[:2])
        if len(p) > 2 and len(run) > 1: runs.append(run); run = [p[:2]]
    if len(run) > 1: runs.append(run)
    out = []
    for r in runs:
        P = A(r, float); d = np.r_[0, np.cumsum(np.maximum(1e-4, np.hypot(*np.diff(P, axis=0).T)) ** .5)]
        if len(P) == 2: out.append(np.linspace(P[0], P[1], max(2, int(np.hypot(*(P[1] - P[0])) / step)))); continue
        E = np.vstack([2 * P[0] - P[1], P, 2 * P[-1] - P[-2]]); D = np.r_[-(d[1] - d[0]), d, 2 * d[-1] - d[-2]]
        for i in range(1, len(E) - 2):
            n = max(3, int(np.hypot(*(E[i + 1] - E[i])) / step)); t = np.linspace(D[i], D[i + 1], n, endpoint=False)[:, None]; a, b, c, e = D[i - 1:i + 3]; p, q, r2, s = E[i - 1:i + 3]
            A1 = (b - t) / (b - a) * p + (t - a) / (b - a) * q; A2 = (c - t) / (c - b) * q + (t - b) / (c - b) * r2; A3 = (e - t) / (e - c) * r2 + (t - c) / (e - c) * s
            B1 = (c - t) / (c - a) * A1 + (t - a) / (c - a) * A2; B2 = (e - t) / (e - b) * A2 + (t - b) / (e - b) * A3; out.append((c - t) / (c - b) * B1 + (t - b) / (c - b) * B2)
        out.append(P[-1:])
    return np.vstack(out)
def nearest(P, Q):
    """Nearest point on the open polyline P for points Q: running length and distance."""
    L = np.r_[0, np.cumsum(np.hypot(*np.diff(P, axis=0).T))]; _, i = cKDTree(P).query(Q); best, at = np.full(len(Q), 1e9), np.zeros(len(Q))
    for o in (-1, 0):
        k = np.clip(i + o, 0, len(P) - 2); a, d = P[k], P[k + 1] - P[k]; l2 = np.maximum(1e-12, (d ** 2).sum(1)); t = np.clip(((Q - a) * d).sum(1) / l2, 0, 1); e = np.hypot(*(Q - a - d * t[:, None]).T); m = e < best; best[m] = e[m]; at[m] = (L[k] + t * np.sqrt(l2))[m]
    return at, best
class Field:
    """Signed distance to a closed outline, tabulated."""
    def __init__(self, poly, h=.008, pad=.5):
        self.lo = poly.min(0) - pad; n = np.ceil((poly.max(0) + pad - self.lo) / h).astype(int) + 1; g = np.stack(np.meshgrid(*[self.lo[k] + np.arange(n[k]) * h for k in (0, 1)], indexing='ij'), -1).reshape(-1, 2)
        ring = np.vstack([poly, poly[:1]]); d = nearest(ring, g)[1]; self.t = np.where(shapely.contains_xy(sg.Polygon(poly).buffer(0), *g.T), -d, d).reshape(n); self.h = h
    def __call__(self, s, y): return map_coordinates(self.t, [(s - self.lo[0]) / self.h, (y - self.lo[1]) / self.h], order=1, mode='nearest')
def fmax(a, b, r): u, v = np.maximum(a + r, 0), np.maximum(b + r, 0); return np.minimum(np.maximum(a + r, b + r), 0) + np.hypot(u, v) - r
def smin(a, b, k): h = np.clip(.5 + .5 * (b - a) / k, 0, 1); return b * (1 - h) + a * h - k * h * (1 - h)
def pch(p): p = A(p, float); f = PchipInterpolator(p[:, 0], p[:, 1]); return lambda x: f(np.clip(x, p[0, 0], p[-1, 0]))

class Body:
    def __init__(b, c):
        b.c = c; b.L, b.W, b.H = c['dim']; b.ax = [c['fo'], c['fo'] + c['wb']]; b.r = c['r']; w = b.W / 2; belt = b.belt = pch(c['belt']); cs = c['cowl'][0]
        nose, hood, tail = [list(map(tuple, c[k])) for k in ('nose', 'hood', 'tail')]; L = b.L; ts = tail[0][0]
        deck = [(s, float(belt(s)) + .012) for s in np.linspace(cs + .25, ts - .12, 9)]; b.low = curve(nose + hood + [tuple(c['cowl'])] + deck + tail); b.fB = Field(b.low)
        g = curve(c['roof']); b.top = g; b.fG = Field(np.vstack([g, [[g[-1][0], .55], [g[0][0], .55]]]))
        b.pf, b.pr = pch(c['plan']), pch(c['planr']); b.w0 = pch([(s, w * k) for s, k in c['wide']]); b.inset = pch(c['inset']); b.crown = pch(c.get('crown', [(0, .02), (.35, .06), (1.1, .045), (1.6, .02), (L, .02)]))
        y = np.linspace(-.3, 1.7, 800); p = A(c['door'], float); b.dy, b.dx = y, gaussian_filter1d(np.interp(y, p[:, 0], p[:, 1]), .009 / (y[1] - y[0])); b.sill = c.get('sill', .2)
        b.rw = c['roofw'] * w; b.rB = pch(c.get('edge', [(0, .05), (.5, .07), (1.2, .055), (L - .5, .05), (L, .045)])); b.wrap, b.wrapr = c.get('wrap', .17), c.get('wrapr', .13); b.flare = c.get('flare', .014)
        b.ys = pch([(0, c.get('ys', .5)), (1.3, .62), (L - .8, .64), (L, .62)])
    def side(b, s, y):
        k = (y - b.sill) / (b.belt(s) - b.sill); o = b.w0(s) - np.interp(k, b.dy, b.dx)
        for a in b.ax: d = np.hypot(s - a, y - b.r) - b.r - .055; o = o + b.flare * np.where(d < 0, 1, np.exp(-(d / .07) ** 2)) * smooth(1.05, .8, k)
        return o
    def back(b, x, s, y):
        """How far the cabin's rear bends forward away from the middle; at its foot it follows the corner of the body."""
        w = b.wrapr * x * x; return w + np.maximum(0, b.pr(np.clip(np.abs(x) / b.w0(b.L - .5), 0, 1.06)) + .02 - w) * smooth(.34, .02, y - b.belt(s))
    def parts(b, x, s, y):
        x = np.abs(x); w = b.w0(np.clip(s, .5, b.L - .5)); t = np.clip(x / w, 0, 1.06); L = b.L
        se = s - b.pf(t) * (1 - smooth(.55, 1.7, s)) + b.pr(t) * smooth(L - 1.4, L - .45, s); B = fmax(b.fB(se, y + b.crown(s) * t ** 2.4), (x - b.side(s, y)) * .985, b.rB(s))
        m = smooth(2.0, L - 1.2, s); sg_ = s - b.wrap * x * x * (1 - m) + b.back(x, s, y) * m; bl = b.belt(s); wb = b.w0(s) - b.inset(s); T = (wb - b.rw) / (b.H - .09 - bl); h = np.maximum(y - bl, 0); wb = wb - .5 * np.maximum(bl - .03 - y, 0)
        G = fmax(b.fG(sg_, y + .055 * x * x), (x - (wb - T * h + .2 * h * (b.H - .09 - bl - h))) / np.hypot(1, T), .075); return B, G
    def f(b, x, s, y): return smin(*b.parts(x, s, y), b.c.get('blend', .055))
    def normal(b, P, e=.01): g = np.stack([b.f(*(P + e * d).T) - b.f(*(P - e * d).T) for d in np.eye(3)], 1); return g / np.maximum(1e-9, np.linalg.norm(g, axis=1))[:, None]
    def cast(b, O, D, far=1.8, near=0, last=True, n=60):
        """Skin along rays (x, s, y): the last way out from inside, or the first way in from outside."""
        t = np.linspace(near, far, n); v = b.f(*(O[:, None] + D[:, None] * t[None, :, None]).reshape(-1, 3).T).reshape(len(O), n) < 0
        if last: i = n - 1 - np.argmax(v[:, ::-1], 1); i = np.where(v.any(1), i, 0); i = np.minimum(i, n - 2); a, z = t[i], t[i + 1]
        else: i = np.argmax(v, 1); i = np.maximum(1, i); a, z = t[i], t[i - 1]
        for _ in range(15): m = (a + z) / 2; q = b.f(*(O + D * m[:, None]).T) < 0; a = np.where(q, m, a); z = np.where(q, z, m)
        return O + D * a[:, None], v.any(1)
    def skin(b, ns, ny, nx):
        """Quad patches: side, top, bottom, front and rear, sharing their edges."""
        L, X, Y0, Y1 = b.L, b.W / 2 + .1, .06, b.H + .12; s1, s2 = .78, L - .72; q = lambda n: np.linspace(0, 1, n + 1)
        e = max((p for p in b.c['roof'] if p[1] > b.H - .28), key=lambda p: p[0]); c_ = np.clip(e[0], s1, s2); hit = c_ + (e[0] - c_) * (Y1 - float(b.ys(c_))) / (e[1] - float(b.ys(c_))); S = np.linspace(-.12, L + .12, 4000); g = 1 + 5 * np.exp(-((S - hit) / .07) ** 2) + .8 * np.exp(-((S - .1) / .35) ** 2) + .5 * np.exp(-((S - L) / .5) ** 2) + .8 * np.exp(-((S - b.c['cowl'][0]) / .2) ** 2); g = np.r_[0, np.cumsum(g[1:] + g[:-1])]; S = np.interp(q(ns), g / g[-1], S); ey = np.linspace(0, 1, 800); g = np.interp(Y0 + (Y1 - Y0) * ey, [0, .2, .3, 1.02, 1.15, 2], [.6, .8, 1.25, 1.25, .7, .7]); g = np.r_[0, np.cumsum(g[1:] + g[:-1])]; ey = Y0 + (Y1 - Y0) * np.interp(q(ny), g / g[-1], ey); ex = q(nx) ** .82 * X
        P = []; add = lambda s, y, x: P.append(np.stack(np.broadcast_arrays(x, s, y), -1))
        kr = (e[1] - float(b.ys(c_))) / (Y1 - float(b.ys(c_))); bow = lambda x: S[:, None] - b.wrapr * kr * np.asarray(x) ** 2 * (smooth(hit - 1.2, hit - .15, S) * smooth(L + .12, hit + .12, S))[:, None]; add(bow(X), ey[None], X); add(bow(ex[None]), Y1, ex[None]); add(S[:, None], Y0, ex[None, ::4] if nx % 4 == 0 else ex[None]); add(-.12, ey[None], ex[:, None]); add(L + .12, ey[None], ex[:, None]); out = []
        for p in P:
            sh = p.shape; p = p.reshape(-1, 3); sc = np.clip(p[:, 1], s1, s2); O = np.stack([p[:, 0] * 0, sc, b.ys(sc)], 1); D = p - O; D /= np.linalg.norm(D, axis=1)[:, None]; out.append(b.cast(O, D)[0].reshape(sh))
        return out

def valid(p):
    g = [k for k in shapely.get_parts(shapely.get_parts(shapely.make_valid(p))) if k.geom_type == 'Polygon']; return max(g, key=lambda k: k.area)
def rounded(p, r):
    g = p if hasattr(p, 'buffer') else valid(sg.Polygon(p))
    if r: k = g.buffer(-r, 6).buffer(2 * r, 6).buffer(-r, 6); g = k if k.area > .6 * g.area else g
    return g
def dense(p, h=.012, close=True):
    p = A(p, float); q = np.vstack([p, p[:1]]) if close else p; o = []
    for a, b in zip(q[:-1], q[1:]): o.append(np.linspace(a, b, max(2, int(np.hypot(*(b - a)) / h) + 1), endpoint=False))
    return np.vstack(o + ([] if close else [q[-1:]]))
class S(tuple):
    """A point seen from the side (s, y) inside a front or rear outline."""
    def __new__(cls, s, y): return super().__new__(cls, (s, y))
class T(tuple):
    """A point seen from above (x, s) inside a front or rear outline."""
    def __new__(cls, x, s): return super().__new__(cls, (x, s))

class Maps:
    """Flat coordinates on the skin: side (s, y), over (x, length along the middle), front and rear (length around the bumper, y)."""
    def __init__(m, b):
        m.b = b; c = b.c; L = b.L; a = np.linspace(0, np.pi / 2, 160)
        def ring(y, front): O = np.tile([[0, 1.25 if front else L - 1.25, y]], (160, 1)); P = b.cast(O, np.stack([np.sin(a), -np.cos(a) if front else np.cos(a), a * 0], 1))[0]; return P[:, :2]
        m.F, m.R = ring(c.get('yf', .55), 1), ring(c.get('yr', .7), 0); n = 700; t = np.linspace(-.62, np.pi + .62, n); O = np.zeros((n, 3)); k = np.linspace(0, 1, n); O[:, 1] = np.clip(.9 + (L - 1.75) * (k - .22) / .56, .9, L - .85); O[:, 2] = b.ys(O[:, 1]); D = np.stack([t * 0, -np.cos(t), np.sin(t)], 1)
        m.C = b.cast(O, D)[0][:, 1:]; m.C = m.C[np.r_[True, np.hypot(*np.diff(m.C, axis=0).T) > 1e-4]]; m.len = np.hypot(*np.diff(m.C, axis=0).T).sum(); m.k = k = c.get('px', 225.); m.pad = .04
        w, h = [int(np.ceil(v / 4) * 4) for v in ((max(L + .1, m.len + .1, 3.6)) * k, (2 * (b.H + .1) + b.W / 2 + .2) * k)]; m.size = (w, h); m.off = dict(side=(.05, .05), over=(.05, b.H + .12), front=(.05, b.H + b.W / 2 + .24), rear=(1.85, b.H + b.W / 2 + .24))
    def flat(m, P):
        b = m.b; sg_, x, s, y = np.where(P[:, 0] < 0, -1, 1), np.abs(P[:, 0]), P[:, 1], P[:, 2]; L = b.L; w = b.w0(np.clip(s, .5, L - .5)); t = np.clip(x / w, 0, 1.06); up = b.parts(x, s, y); up = up[1] < up[0]; mm = smooth(2.0, L - 1.2, s)
        se = np.where(up, s - b.wrap * x * x * (1 - mm) + b.back(x, s, y) * mm, s - b.pf(t) * (1 - smooth(.55, 1.7, s)) + b.pr(t) * smooth(L - 1.4, L - .45, s)); ye = np.where(up, y + .055 * x * x, y + b.crown(s) * t ** 2.4)
        return dict(side=np.stack([s, y], 1), over=np.stack([nearest(m.C, np.stack([se, ye], 1))[0], x * sg_], 1), front=np.stack([nearest(m.F, np.stack([x, s], 1))[0] * sg_, y], 1), rear=np.stack([nearest(m.R, np.stack([x, s], 1))[0] * sg_, y], 1))
    def uv(m, v, q): o = m.off[v]; return (q + A(o)) * m.k
    def _over(m, l, x):
        b = m.b; L = b.L; q = np.stack([l, x], 1); ln = np.r_[0, np.cumsum(np.hypot(*np.diff(m.C, axis=0).T))]
        t = np.clip(np.abs(x) / b.w0(b.L / 2), 0, 1.06); at = lambda l: np.stack([np.interp(l, ln, m.C[:, j]) for j in (0, 1)], 1); s_, y = at(q[:, 0]).T; mm = smooth(2.0, L - 1.2, s_); B_, G_ = b.parts(x * 0, s_, y); up = G_ < B_
        P = np.stack([x, np.where(up, s_ + b.wrap * x * x * (1 - mm) - b.back(x, s_, y) * mm, s_ + b.pf(t) * (1 - smooth(.55, 1.7, s_)) - b.pr(t) * smooth(L - 1.4, L - .45, s_)), np.where(up, y - .055 * x * x, y - b.crown(s_) * t ** 2.4)], 1); T = at(q[:, 0] + .01) - at(q[:, 0] - .01); T /= np.maximum(1e-9, np.hypot(*T.T))[:, None]
        for _ in range(8): # settle on the skin at the right length along the middle
            P = P - b.normal(P) * np.clip(b.f(*P.T), -.06, .06)[:, None]; e = q[:, 0] - m.flat(P)['over'][:, 0]; P[:, 1:] += T * np.clip(e, -.04, .04)[:, None]; P[:, 0] = x
        P = P - b.normal(P) * np.clip(b.f(*P.T), -.06, .06)[:, None]; ok = (np.abs(b.f(*P.T)) < .006) & (np.hypot(*(m.flat(P)['over'] - q).T) < .006); return P, ok
    def lift(m, v, q, y):
        """Point on the skin for front, rear or top coordinates."""
        if v == 'over': return m._over(A(q, float), A(y, float))
        R = m.F if v == 'front' else m.R; l = np.r_[0, np.cumsum(np.hypot(*np.diff(R, axis=0).T))]; q = A(q, float); aq = np.minimum(np.abs(q), l[-1] - .012); at = lambda t: np.stack([np.interp(t, l, R[:, k]) for k in (0, 1)], 1); c = at(np.minimum(aq, l[-1])); d = at(np.minimum(aq + .01, l[-1])) - at(np.maximum(aq - .01, 0)); d /= np.hypot(*d.T)[:, None]; nx, ns = (d[:, 1], -d[:, 0]) if v == 'front' else (-d[:, 1], d[:, 0]); nx = np.where(aq < .012, 0, nx); ns = np.where(aq < .012, -1 if v == 'front' else 1, ns); O = np.stack([c[:, 0], c[:, 1], A(y, float)], 1); P, ok = m.b.cast(O, np.stack([nx, ns, nx * 0], 1), .16, -.75, True, 90); P[:, 0] *= np.where(q < 0, -1, 1); return P, ok & (np.abs(q) < l[-1])
    def see(m, pts, v):
        """Points of an outline drawn in side, front, rear or top view -> points on the skin."""
        side = A([v == 'side' or isinstance(p, S) for p in pts]); top = A([v == 'top' or isinstance(p, T) for p in pts]); p = A([tuple(q) for q in pts], float); O, D = np.zeros((len(p), 3)), np.zeros((len(p), 3)); L = m.b.L
        O[side] = np.stack([p[side, 0] * 0 + 1.3, p[side, 0], p[side, 1]], 1); D[side] = [-1, 0, 0]; f = ~side & ~top
        if top.any(): k = [1, 0] if v == 'top' else [0, 1]; O[top] = np.stack([p[top, k[0]], p[top, k[1]], p[top, 0] * 0 + 2.2], 1); D[top] = [0, 0, -1]
        if f.any(): O[f] = np.stack([p[f, 0], p[f, 0] * 0 + (-.3 if v == 'front' else L + .3), p[f, 1]], 1); D[f] = [0, 1 if v == 'front' else -1, 0]
        P = m.b.cast(O, D, 1.9, 0, False, 120)[0]
        if v != 'side' and side.any(): # keep to the flank: lower the point until the ray no longer runs across the bonnet
            for _ in range(12):
                bad = side & (P[:, 0] < .78 * m.b.w0(np.clip(O[:, 1], .5, L - .5)))
                if not bad.any(): break
                O[bad, 2] -= .008; P[bad] = m.b.cast(O[bad], D[bad], 1.9, 0, False, 120)[0]
        return P
def mix(pts, h=.015, close=True):
    """Densifies an outline whose points may be seen from different sides (only between equal kinds)."""
    o = []; n = len(pts)
    for i in range(n if close else n - 1):
        a, b = pts[i], pts[(i + 1) % n]; g = S if isinstance(a, S) else T if isinstance(a, T) else lambda *t: t; same = [isinstance(a, k) == isinstance(b, k) for k in (S, T)]; k = max(1, int(np.hypot(a[0] - b[0], a[1] - b[1]) / h)) if all(same) else 1; o += [g(*(a[j] + (b[j] - a[j]) * t / k for j in (0, 1))) for t in range(k)]
    return o if close else o + [pts[-1]]

VIEWS = ('side', 'over', 'front', 'rear')
class Sheet:
    """The distance picture: r glass, g gaps, b openings (lamps, grilles), a dark trim. Positive inside."""
    def __init__(h, m): h.m = m; h.q = 2; w, H = m.size; z = lambda: np.zeros((H * h.q, w * h.q), np.uint8); h.lay = dict(g=z(), i=z()); h.trim, h.gap = z(), z()
    def _px(h, v, q): return np.round(h.m.uv(v, q) * h.q * 16).astype(np.int32)
    def clip(h, v, img, f):
        x0, y0, x1, y1 = [t * h.q for t in h.rect(v)]; t = np.zeros_like(img); f(t); img[y0:y1, x0:x1] |= t[y0:y1, x0:x1]
    def rect(h, v): k = h.m.k; b = h.m.b; W, H = h.m.size; y1, y2, x1 = int((b.H + .1) * k), int((b.H + b.W / 2 + .2) * k), int(1.83 * k); return dict(side=(0, 0, W, y1), over=(0, y1, W, y2), front=(0, y2, x1, H), rear=(x1, y2, W, H))[v]
    def top(h, v): b = h.m.b; return float(b.belt(b.c['cowl'][0] if v == 'front' else b.L)) + .1 # front and rear view end below the windows
    def both(h, v, q): return [q, q * [-1, 1]] if v in ('front', 'rear') else [q, q * [1, -1]] if v == 'over' else [q]
    def area(h, layer, P, v, r=0, cut=()):
        g = rounded(sg.Polygon(h.m.flat(P)[v]).buffer(0), r)
        for k in cut: g = g.difference(k)
        h.fill(layer, g, v)
    def fill(h, layer, g, v):
        for piece in getattr(g, 'geoms', [g]):
            if piece.is_empty or piece.area < 1e-5: continue
            for w in h.both(v, A(piece.exterior.coords)): h.clip(v, layer, lambda t, w=w: cv2.fillPoly(t, [h._px(v, w)], 255, cv2.LINE_8, 4))
    def line(h, P, views):
        F = h.m.flat(P)
        for v in views:
            for w in h.both(v, F[v]): 
                keep = np.hypot(*np.diff(w, axis=0).T) < .06
                if v in ('front', 'rear'): keep &= P[1:, 2] < h.top(v)
                h.clip(v, h.gap, lambda t, w=w, keep=keep: [cv2.line(t, *map(tuple, h._px(v, w[i:i + 2]).tolist()), 255, 1, cv2.LINE_8, 4) for i in np.flatnonzero(keep)])
    def ways(h, st=4):
        """For every view: where its pixels lie in the other views."""
        m, b = h.m, h.m.b; out = {}
        for v in VIEWS:
            x0, y0, x1, y1 = h.rect(v); gx, gy = np.arange(x0, x1 + st, st), np.arange(y0, y1 + st, st); X, Y = np.meshgrid(gx, gy); q = np.stack([X.ravel(), Y.ravel()], 1) / m.k - A(m.off[v])
            if v == 'side': P, ok = b.cast(np.stack([q[:, 0] * 0 + 1.3, q[:, 0], q[:, 1]], 1), np.tile([[-1., 0, 0]], (len(q), 1)), 1.3, 0, False, 80)
            else: P, ok = m.lift(v, q[:, 0], q[:, 1])
            N = b.normal(P); F = m.flat(P); s_ = P[:, 1]; good = dict(side=(P[:, 0] > .35) & (N[:, 0] > .08), over=N[:, 2] > .05, front=(s_ < b.ax[0]) & (N[:, 2] > -.5) & (P[:, 2] < h.top('front')), rear=(s_ > b.ax[1]) & (N[:, 2] > -.5) & (P[:, 2] < h.top('rear'))); sh = X.shape; big = lambda a: cv2.remap(a.reshape(sh).astype(np.float32), *np.meshgrid(((np.arange(x0, x1) + .5 - x0) / st).astype(np.float32), ((np.arange(y0, y1) + .5 - y0) / st).astype(np.float32)), cv2.INTER_LINEAR)
            for w in VIEWS:
                if w == v or {v, w} == {'front', 'rear'}: continue
                u = m.uv(w, F[w]) - A(h.rect(w)[:2]) - .5; out[v, w] = big(u[:, 0]), big(u[:, 1]), big((ok & good[w]).astype(float)) > .999
        return out
    def picture(h):
        way = h.ways(); W, H = h.m.size; out = []
        for img, r, sign in ((h.lay['g'], .04, 1), (h.gap, .03, 0), (h.lay['i'], .04, 1), (h.trim, .04, 1)):
            full = np.zeros((H, W), np.float32); part = {}
            for v in VIEWS:
                x0, y0, x1, y1 = h.rect(v); a = img[y0 * h.q:y1 * h.q, x0 * h.q:x1 * h.q]; dt = lambda z: np.minimum(cv2.distanceTransform((z > 0).astype(np.uint8), cv2.DIST_L2, 5) / (h.m.k * h.q), 1.); d = dt(a) - dt(255 - a) if sign else -dt(255 - a); part[v] = cv2.resize(d.astype(np.float32), (x1 - x0, y1 - y0), interpolation=cv2.INTER_AREA)
            for v in VIEWS:
                d = part[v]
                for w in VIEWS:
                    if (v, w) in way: mx, my, ok = way[v, w]; d = np.maximum(d, np.where(ok, cv2.remap(part[w], mx, my, cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=-1.), -1.))
                x0, y0, x1, y1 = h.rect(v); full[y0:y1, x0:x1] = np.clip(.5 + d / (2 * r), 0, 1) if sign else np.clip(-d / r, 0, 1)
            out.append(full)
        return np.stack(out, -1)

# --- parts with real depth ---
MATT, METAL, PAINT, CHROME, LENS = 1, 2, 3, 4, 5
def rgb(c): return [(c >> 16 & 255), (c >> 8 & 255), c & 255]
class Parts:
    def __init__(p): p.v, p.n, p.c, p.t = [], [], [], []; p.whole = 0
    def tri(p, V, N, I, col, kind):
        I = A(I).reshape(-1); p.v.append(V[I]); p.n.append(N[I]); C = A(col, float); C = np.tile(C, (len(I), 1)) if C.ndim == 1 else C[I]; p.c.append(C); p.t.append(np.full(len(I), kind + p.whole))
    def grid(p, G, col, kind, flip=False, closed=(0, 0)):
        """Smooth surface through a grid of points."""
        a, b = G.shape[:2]; du = np.gradient(G, axis=0); dv = np.gradient(G, axis=1); N = np.cross(dv, du); N /= np.maximum(1e-9, np.linalg.norm(N, axis=-1))[..., None]; N = -N if flip else N; k = np.arange(a * b).reshape(a, b); q = [k[:-1, :-1], k[1:, :-1], k[:-1, 1:], k[1:, 1:]]; q = [x.ravel() for x in q]; I = np.stack([q[0], q[2], q[1], q[1], q[2], q[3]], 1) if not flip else np.stack([q[0], q[1], q[2], q[1], q[3], q[2]], 1); p.tri(G.reshape(-1, 3), N.reshape(-1, 3), I, col, kind)
    def rod(p, P, r, col, kind, n=6, flat=1., up=(0, 0, 1)):
        P = A(P, float); T = np.gradient(P, axis=0); T /= np.maximum(1e-9, np.linalg.norm(T, axis=1))[:, None]; U = np.cross(T, A(up, float)); U /= np.maximum(1e-9, np.linalg.norm(U, axis=1))[:, None]; V = np.cross(U, T); a = np.linspace(0, 2 * np.pi, n + 1); r = np.broadcast_to(r, len(P)); G = P[:, None] + (U[:, None] * np.cos(a)[None, :, None] + V[:, None] * np.sin(a)[None, :, None] * flat) * r[:, None, None]
        N = U[:, None] * np.cos(a)[None, :, None] + V[:, None] * np.sin(a)[None, :, None] / flat; N /= np.linalg.norm(N, axis=-1)[..., None]; a, b = G.shape[:2]; k = np.arange(a * b).reshape(a, b); q = [k[:-1, :-1], k[1:, :-1], k[:-1, 1:], k[1:, 1:]]; q = [x.ravel() for x in q]; I = np.stack([q[0], q[2], q[1], q[1], q[2], q[3]], 1); f = np.einsum('ij,ij->i', np.cross(G.reshape(-1, 3)[I[:, 1]] - G.reshape(-1, 3)[I[:, 0]], G.reshape(-1, 3)[I[:, 2]] - G.reshape(-1, 3)[I[:, 0]]), N.reshape(-1, 3)[I[:, 0]]); I = np.where(f.mean() < 0, I[:, [0, 2, 1, 3, 5, 4]].T, I.T).T; p.tri(G.reshape(-1, 3), N.reshape(-1, 3), I, col, kind)
    def blob(p, at, size, col, kind, e=.6, n=(20, 12), turn=None, half=False):
        """Rounded box; `turn` holds three axes."""
        u = np.linspace(0, 2 * np.pi, n[0] + 1)[:, None]; v = np.linspace(-np.pi / 2, 0 if half else np.pi / 2, n[1] + 1)[None]; f = lambda t, k: np.sign(t) * np.abs(t) ** k; d = np.stack(np.broadcast_arrays(np.cos(v) * np.cos(u), np.cos(v) * np.sin(u), np.sin(v)), -1); q = np.stack([f(np.cos(v), e) * f(np.cos(u), e), f(np.cos(v), e) * f(np.sin(u), e), f(np.sin(v), e) * np.ones_like(u)], -1); M = A(turn if turn is not None else np.eye(3), float); G = A(at) + (q * A(size)) @ M; m = np.stack([f(np.cos(v), 2 - e) * f(np.cos(u), 2 - e), f(np.cos(v), 2 - e) * f(np.sin(u), 2 - e), f(np.sin(v), 2 - e) * np.ones_like(u)], -1) / A(size); m = m @ M; m /= np.maximum(1e-9, np.linalg.norm(m, axis=-1))[..., None]; del d
        a, b = G.shape[:2]; k = np.arange(a * b).reshape(a, b); q = [k[:-1, :-1], k[1:, :-1], k[:-1, 1:], k[1:, 1:]]; q = [x.ravel() for x in q]; p.tri(G.reshape(-1, 3), m.reshape(-1, 3), np.stack([q[0], q[1], q[2], q[2], q[1], q[3]], 1), col, kind)

def inset_sheet(m, v, poly, depth, col, parts, kind, h=.011, grow=.03, off=None):
    """A surface behind an opening: `depth(d, q, y)` below the skin (d: distance to the edge), `col(d, q, y)` its colour."""
    g = poly.buffer(grow); g = g.difference(off) if off is not None else g; x0, y0, x1, y1 = g.bounds; q, y = np.arange(x0, x1 + h, h), np.arange(y0, y1 + h, h); Q, Y = np.meshgrid(q, y, indexing='ij'); P, ok = m.lift(v, Q.ravel(), Y.ravel()); d = np.where(shapely.contains_xy(poly, Q, Y), 1, -1) * shapely.distance(poly.exterior if poly.geom_type == 'Polygon' else poly.boundary, shapely.points(Q, Y)); N = m.b.normal(P).reshape(*Q.shape, 3); P = P.reshape(*Q.shape, 3); P = P - N * depth(d, Q, Y)[..., None]
    du, dv = np.gradient(P, axis=0), np.gradient(P, axis=1); n = np.cross(du, dv); n /= np.maximum(1e-9, np.linalg.norm(n, axis=-1))[..., None]; n *= np.sign((n * N).sum(-1))[..., None]; n = np.stack([gaussian_filter(n[..., j], 1.3) for j in range(3)], -1); n /= np.maximum(1e-9, np.linalg.norm(n, axis=-1))[..., None]; ok = ok.reshape(Q.shape); k = np.arange(Q.size).reshape(Q.shape); inside = shapely.contains_xy(g, Q[:-1, :-1] + h / 2, Y[:-1, :-1] + h / 2) & ok[:-1, :-1] & ok[1:, 1:] & ok[1:, :-1] & ok[:-1, 1:]; a, b, c, e = [t[inside] for t in (k[:-1, :-1], k[1:, :-1], k[:-1, 1:], k[1:, 1:])]
    V = P.reshape(-1, 3); I = np.stack([a, b, c, b, e, c], 1); f = np.einsum('ij,ij->i', np.cross(V[I[:, 1]] - V[I[:, 0]], V[I[:, 2]] - V[I[:, 0]]), n.reshape(-1, 3)[I[:, 0]]); I = np.where((f < 0)[:, None], I[:, [0, 2, 1, 3, 5, 4]], I); parts.tri(V, n.reshape(-1, 3), I, A(col(d, Q, Y), float).reshape(-1, 3), kind)
def on(m, v, pts, depth=0.):
    p = A(pts, float); P, _ = m.lift(v, p[:, 0], p[:, 1]); return P - m.b.normal(P) * depth
def spans(poly, y=None, q=None):
    g = poly.intersection(sg.LineString([(-3, y), (3, y)] if q is None else [(q, -3), (q, 3)])); return [A(t.coords) for t in getattr(g, 'geoms', [g]) if t.geom_type == 'LineString' and t.length > .02]

def lamp(m, v, poly, L, p, front):
    """Headlight or rear light behind its cover. L: units [(q, y, radius, kind)], strips [(points, radius, colour)], zones [(outline, colour)]."""
    base = A(rgb(L.get('base', 0x2a2d30 if front else 0x9c0d13)), float); Z = [(sg.Polygon(z).buffer(0), A(rgb(c), float)) for z, c in L.get('zones', [])]
    def col(d, q, y):
        c = np.tile(base, (*np.shape(q), 1))
        for z, k in Z: w = np.clip(.5 + np.where(shapely.contains_xy(z, q, y), 1, -1) * shapely.distance(z.exterior, shapely.points(q, y)) / .008, 0, 1)[..., None]; c = c * (1 - w) + k * w
        if front: c = c * (1.15 - .3 * smooth(.0, .05, d))[..., None]
        else: c = c * (.86 + .14 * np.cos(q * 2 * np.pi / .017) * np.cos(y * 2 * np.pi / .017))[..., None]
        return np.clip(c, 0, 255)
    deep = L.get('deep', .055 if front else .016); inset_sheet(m, v, poly, lambda d, q, y: .011 + .008 * smooth(0, -.02, d) + deep * smooth(.001, .05 if front else .03, d), col, p, METAL if front else LENS, .0075 if front else .0065, off=L.get('off'))
    for q, y, r, kind in L.get('units', []):
        P = on(m, v, [(q, y)], deep * .55)[0]; N = m.b.normal(P[None] * [1, 1, 1])[0]; ax = A([N[0] * .35, -1. if front else 1., 0]); ax /= np.linalg.norm(ax); u = np.cross(ax, [0, 0, 1.]); u /= np.linalg.norm(u); w = np.cross(u, ax); M = np.stack([u, w, -ax]); a = np.linspace(0, 2 * np.pi, 29); ring = lambda rr, dd: P + np.cos(a)[:, None] * u * rr + np.sin(a)[:, None] * w * rr + ax * dd
        G = np.stack([ring(r * 1.0, .012), ring(r * 1.02, .02), ring(r * .93, .018), ring(r * .84, -.004), ring(r * .72, -.03), ring(.001, -.04)], 1)
        p.grid(G, rgb(0xc9ced2), CHROME, flip=False); p.grid(G, rgb(0xc9ced2), CHROME, flip=True)
        if kind == 'lens': p.blob(P - ax * .014, (r * .7, r * .7, r * .52), rgb(0x9fb0bd), LENS, 1, (20, 10), M)
        elif kind == 'bulb': p.blob(P - ax * .02, (r * .2, r * .2, r * .5), rgb(0xf2f4f5), LENS, 1, (10, 6), M)
        elif kind == 'red': p.blob(P - ax * .02, (r * .85, r * .85, r * .3), rgb(0xc8141c), LENS, 1, (20, 6), M)
    for pts, r, c in L.get('strips', []): p.rod(on(m, v, dense(pts, .015, False), deep * .35), r, rgb(c), LENS, 7)

def grille(m, v, poly, G, p):
    """Opening with bars. bars: 'h' or 'v', gap between them, colour; `mesh`: honeycomb-like net; `rim`: colour of a frame."""
    p.whole = 16 * int(poly.bounds[0] < -.01 < .01 < poly.bounds[2]); inset_sheet(m, v, poly, lambda d, q, y: .016 + .05 * smooth(-.004, .02, d), lambda d, q, y: np.tile(A(rgb(0x0b0c0d), float), (*np.shape(q), 1)), p, MATT, .02)
    x0, y0, x1, y1 = poly.bounds; col, kind = rgb(G.get('col', 0x17191b)), CHROME if G.get('chrome') else MATT; g = G.get('gap', .03); r = G.get('r', .006); big = poly.buffer(.006)
    if 'h' in G.get('bars', 'h'):
        n = max(1, round((y1 - y0) / g))
        for i in range(n): 
            for t in spans(big, y=y0 + (i + .5) * (y1 - y0) / n): p.rod(on(m, v, dense(t, .05, False), .012), r, col, kind, 6, 1.0)
    if 'v' in G.get('bars', 'h'):
        n = max(1, round((x1 - x0) / g))
        for i in range(n):
            for t in spans(big, q=x0 + (i + .5) * (x1 - x0) / n): p.rod(on(m, v, dense(t, .05, False), .01), r, col, kind, 6, 1.0, (0, 1, 0))
    if G.get('rim'):
        for q in getattr(poly, 'geoms', [poly]): e = A(q.exterior.segmentize(.02).coords); e = np.vstack([e, e[1:2]]); p.rod(on(m, v, e, -.001), G.get('rimr', .007), rgb(G['rim']), CHROME if G['rim'] > 0x808080 else MATT, 6)
    p.whole = 0

def b64(a): return base64.b64encode(zlib.compress(a.tobytes(), 9)).decode()
def build(c):
    b = Body(c); m = Maps(b); h = Sheet(m); L, W, H = c["dim"]; p = Parts(); fa, ra = b.ax; r = b.r; see = m.see
    # glass: side windows (one dark frame with panes), windscreen, rear window
    cuts = []; P = see(mix(c['dlo']), 'side'); frame = sg.Polygon(P[:, 1:]).buffer(0)
    for (s0, s1), wd in c['pillars']:
        y0, y1 = frame.bounds[1] - .05, frame.bounds[3] + .05; K = see(mix([(s0 - wd / 2, y0), (s1 - wd / 2, y1), (s1 + wd / 2, y1), (s0 + wd / 2, y0)], .03), 'side'); cuts.append(sg.Polygon(m.flat(K)['side']).buffer(0))
    for pts in c.get('windows', [c['dlo']]): # one dark frame with panes, or windows on their own
        P = see(mix(pts), 'side'); h.area(h.trim, P, 'side', .035 if 'windows' in c else .02); inner = sg.Polygon(P[:, 1:]).buffer(0).buffer(-c.get('seal', .016)); q = A(inner.exterior.coords)[:-1]; h.area(h.lay['g'], see(mix(list(map(tuple, q))), 'side'), 'side', .03 if 'windows' in c else .018, cuts)
    def pane(s0, s1, w0, w1, views, r_, bow0=0., bow1=0.):
        """Windscreen or rear window between two heights of the middle line, from its lower to its upper edge."""
        l = np.r_[0, np.cumsum(np.hypot(*np.diff(m.C, axis=0).T))]; at = lambda s: float(l[np.flatnonzero(m.C[:, 1] > s)[-1]]) if 'rear' in views else nearest(m.C, A([[s, float(np.interp(s, b.top[:, 0], b.top[:, 1]))]]))[0][0]; a, z = at(s0), at(s1); t = np.linspace(-1, 1, 25); lo = np.stack([a + bow0 * t ** 2, w0 * t], 1); hi = np.stack([z + bow1 * t ** 2, w1 * t], 1); g = rounded(sg.Polygon(np.vstack([lo, hi[::-1]])), r_); seal = g.buffer(.016)
        h.fill(h.lay['g'], g, 'over'); h.fill(h.trim, seal, 'over')
        return g
    ws = c['screen']; pane(ws[0], ws[1], ws[2], ws[3], ('over',), .05, .0, .0); rs = c['back']; pane(rs[0], rs[1], rs[2], rs[3], ('over', 'rear'), .05)
    # cowl
    cs = c['cowl'][0]; i = np.linspace(-1, 1, 21); K = np.r_[np.stack([ws[0] - .085 + .1 * i ** 2, i * ws[2] * .97], 1), np.stack([ws[0] + .02 + .1 * i[::-1] ** 2, i[::-1] * ws[2] * .97], 1)]; h.area(h.trim, see([tuple(t) for t in K], 'top'), 'over')
    e = A(rounded(frame, .02).buffer(.003).exterior.segmentize(.03).coords); e = e[:-1]; e = np.roll(e, -int(np.argmin(e[:, 0])), 0); low_ = e[:, 1] < b.belt(e[:, 0]) + c.get('dloup', .03) + .012; E_ = [np.vstack([e, e[:2]])] if c.get('chrome') == 1 else [e[low_][np.argsort(e[low_][:, 0])][:-1]]
    for t in ([] if 'windows' in c else E_): Q = see([tuple(k) for k in t], 'side'); p.rod(Q + b.normal(Q) * .001, .0065, rgb(0xd5dadd if c.get('chrome') else 0x141618), CHROME if c.get('chrome') else MATT, 6)
    # openings and lamps
    def outline(v, pts, rr, w=None): f = m.flat(see(mix(pts), v))[w or v]; return rounded(valid(sg.Polygon(f)), rr)
    def put(v, g, layers):
        for t in layers: h.fill(t, g, v)
    cover = c.get('lowtrim', {}) # dark lower edges of the bumpers and sills
    for v, y in cover.items(): h.clip(v, h.trim, lambda t: cv2.fillPoly(t, [h._px(v, A([[-.05, -.1], [L + .1, -.1], [L + .1, y], [-.05, y]] if v == 'side' else [[-1.7, -.1], [1.7, -.1], [1.7, y], [-1.7, y]]))], 255, cv2.LINE_8, 4))
    if c.get('clad'):
        for a in b.ax:
            t = np.linspace(0, 2 * np.pi, 80); q = np.stack([a + np.cos(t) * (r + c['clad']), r + np.sin(t) * (r + c['clad'])], 1)
            h.clip('side', h.trim, lambda t_: cv2.fillPoly(t_, [h._px('side', q)], 255, cv2.LINE_8, 4))
    for v, key in (('front', 'trimf'), ('rear', 'trimr')):
        for pts, rr in c.get(key, []): put(v, outline(v, pts, rr), [h.trim])
    holes = dict(front=[], rear=[])
    for v, key in (('front', 'grilles'), ('rear', 'grillesr')):
        for G in c.get(key, []):
            g = outline(v, G['at'], G.get('r0', .015)); put(v, g, [h.lay['i'], h.trim]); grille(m, v, g, G, p); holes[v].append(g)
    for v, key in (('front', 'lamp'), ('rear', 'rearlamp')):
        for K in c[key] if isinstance(c[key], list) else [c[key]]:
            w = K.get('view', v); g = outline(v, K['at'], K.get('r0', .02), w); conv = lambda pts: [tuple(t) for t in m.flat(see(pts, v))[w]]; k = dict(K, off=shapely.unary_union(holes[v]) if w == v and holes[v] else None, units=[(*conv([(q, y)])[0], rr, kind) for q, y, rr, kind in K.get('units', [])], strips=[(conv(mix(s, close=False)), rr, col) for s, rr, col in K.get('strips', [])], zones=[(conv(mix(z)), col) for z, col in K.get('zones', [])]); h.fill(h.lay['i'], g, w); lamp(m, w, g, k, p, key == 'lamp')
    # gaps: bonnet, doors, bumpers, hatch, flap
    for v, pts in c['gaps']: pts = pts if pts[0] == pts[-1] or len(pts) < 3 else curve(pts, .012); h.line(see(mix(list(map(tuple, pts)), .012, False), v), {'top': ('over',), 'rear': ('rear', 'over')}.get(v, (v,)))
    # door handles, mirrors, wipers, arch lips, exhaust, aerial, rails
    for s_, y in c['handles']: Q = see([(s_, y), (s_ + .09, y), (s_ - .09, y)], 'side'); N = b.normal(Q); t = Q[1] - Q[2]; t /= np.linalg.norm(t); n = N[0]; u = np.cross(t, n); p.blob(Q[0] + n * .012, (.1, .016, .014), rgb(c.get('handlecol', 0xffffff)), PAINT if 'handlecol' not in c else MATT, .62, (22, 10), np.stack([t, u, n])); p.blob(Q[0] + n * .0005, (.075, .03, .003), rgb(0x0e0f10), MATT, .6, (18, 6), np.stack([t, u, n]))
    ms, my, mk = c['mirror']; Q = see([(ms, my)], 'side')[0]; X = Q[0]; w_, hh, dd = mk; tilt = A([[1, .16, .04], [-.12, 1, 0], [0, 0, 1.]]); C0 = A([X + .055 + w_ * .5, ms - .015, my + .05]); p.blob(C0, (w_ / 2, dd / 2, hh / 2), rgb(c.get('mirrorcol', 0xffffff)), MATT if 'mirrorcol' in c else PAINT, .72, (30, 18), tilt); p.blob(C0 + [.0, dd * .24, 0], (w_ / 2 * .985, dd / 2 * .62, hh / 2 * .97), rgb(0x101112), MATT, .6, (26, 14), tilt); p.blob(C0 + [.0, dd * .56, .002], (w_ / 2 * .86, .003, hh / 2 * .84), rgb(0xaebcc6), CHROME, .5, (24, 8), tilt); p.rod([[X - .02, ms - .01, my - .005], [X + .05, ms - .01, my + .01], [X + .09, ms - .012, my + .03]], [.03, .024, .02], rgb(0x141618), MATT, 8, 1.2, (0, 1, 0))
    for a in b.ax: # wheel arch lips
        t = np.linspace(-.25, np.pi + .25, 40); R = r + .046; q = np.stack([a - np.cos(t) * R, r + np.sin(t) * R], 1); q[:, 1] = np.maximum(q[:, 1], b.sill + .02); Q = see([tuple(k) for k in q], 'side'); I = Q.copy(); I[:, 0] -= .03; G = np.stack([Q + [.0005, 0, 0], I], 1); col, k = (rgb(0xffffff), PAINT) if not c.get('clad') else (rgb(0x222427), MATT); p.grid(G, col, k); p.grid(G, col, k, True)
    if c.get('rails'):
        s0, s1, xx, col = c['rails']; t = np.linspace(s0, s1, 14); Q = see([(s, xx) for s in t], 'top'); up = .035 * np.minimum(1, np.minimum(np.arange(14), np.arange(14)[::-1]) * .9); p.rod(Q + np.stack([up * 0, up * 0, up + .004], 1), .013, rgb(col), METAL if col > 0x606060 else MATT, 8, 1.2)
    t = np.linspace(ws[1] + .04, max(q[0] for q in c['roof'] if q[1] > H - .28) - .08, 12); x = np.linspace(0, b.rw * .96, 7); G = see([(a, k) for a in t for k in x], 'top'); G = (G - b.normal(G) * .035).reshape(12, 7, 3); p.grid(G, rgb(0x8d8a82), MATT, True)
    p.whole = 16
    for x0, x1 in c.get('wipers', ((.62, .03), (-.02, -.58))): # parked at the foot of the windscreen
        x = np.linspace(x0, x1, 12); Q = see([(ws[0] + .035 + .1 * (t / ws[2]) ** 2, t) for t in x], 'top'); p.rod(Q + b.normal(Q) * .012, np.interp(np.linspace(0, 1, 12), [0, .5, 1], [.009, .007, .004]), rgb(0x0e0f10), MATT, 6)
    if c.get('rwiper', 1): x = np.linspace(0, .36, 9); Q = see([(t, rs[0] + .025 + .02 * t) for t in x], 'rear'); p.rod(Q + b.normal(Q) * .014, np.linspace(.012, .005, 9), rgb(0x0e0f10), MATT, 6); p.blob(Q[0] + b.normal(Q[:1])[0] * .008, (.026, .016, .026), rgb(0x0e0f10), MATT, .9, (14, 8))
    for x0, y in c.get('exhaust', []): Q = np.array([[x0, L - .14, y], [x0, L - .03, y]]); p.rod(Q, .032, rgb(0x8d9296), METAL, 14); p.rod(Q + [0, .001, 0], .027, rgb(0x0a0a0a), MATT, 14)
    p.whole = 0
    # skin in three densities
    def mesh(ns, ny, nx):
        V, I, U, K = [], [], [], []; n0 = 0
        for j, G in enumerate(b.skin(ns, ny, nx)):
            a, d = G.shape[:2]; P = G.reshape(-1, 3); N = b.normal(P); f = m.flat(P); k = np.arange(a * d).reshape(a, d); q = [t.ravel() for t in (k[:-1, :-1], k[1:, :-1], k[:-1, 1:], k[1:, 1:])]; cen = (P[q[0]] + P[q[3]]) / 2; cn = N[q[0]] + N[q[1]] + N[q[2]] + N[q[3]]; cn /= np.linalg.norm(cn, axis=1)[:, None]; x, s, y = cen.T; bl = b.belt(s); mid = (s > .9) & (s < L - .45)
            steep = c.get('steep', .86); view = np.full(len(cen), 1); view[(cn[:, 0] > .5)] = 0; view[(s < 1.0) & (cn[:, 2] < steep) & (cn[:, 2] > -.75) & (y < b.belt(cs) + .02)] = 2; view[(s > L - .5) & (y < bl + .06) & (cn[:, 2] < steep)] = 3; view[(cn[:, 2] < -.7) | (y < b.sill + .0) & (cn[:, 2] < -.3)] = 4; del mid
            for w in range(5):
                on_ = view == w
                if not on_.any(): continue
                T = np.stack([t[on_] for t in q], 1); g, inv = np.unique(T, return_inverse=True); inv = inv.reshape(T.shape) + n0; uv = m.uv(VIEWS[w], f[VIEWS[w]][g]) / m.size if w < 4 else np.zeros((len(g), 2)); V.append(np.hstack([P[g], N[g]])); U.append(uv); K.append(np.full(len(g), w)); tri = np.stack([inv[:, 0], inv[:, 1], inv[:, 2], inv[:, 1], inv[:, 3], inv[:, 2]], 1); X = np.vstack(V)[tri[:, :3]]; fl = np.einsum('ij,ij->i', np.cross(X[:, 1, :3] - X[:, 0, :3], X[:, 2, :3] - X[:, 0, :3]), X[:, 0, 3:]).sum() < 0; I.append(tri[:, [0, 2, 1, 3, 5, 4]] if fl else tri); n0 += len(g)
        return np.vstack(V), np.vstack(U), np.concatenate(K), np.vstack(I).reshape(-1)
    box = A([1.3, L, H + .1]); pos = lambda P: np.round(np.clip(P / box, 0, 1) * 65535).astype(np.uint16); nor = lambda N: np.round(N * 127).astype(np.int8); out = {}
    for key, res in (('near', c.get('res', (136, 48, 28))), ('far', (44, 14, 8)), ('tiny', (16, 7, 4))):
        V, U, K, I = mesh(*res); out[key] = dict(p=b64(pos(V[:, :3])), n=b64(nor(V[:, 3:])), u=b64(np.round(np.clip(U, 0, 1) * 65535).astype(np.uint16)), k=b64(K.astype(np.uint8)), i=b64(I.astype(np.uint16)), v=len(V)); assert len(V) < 65536
    V, N, C, T = np.vstack(p.v), np.vstack(p.n), np.vstack(p.c), np.concatenate(p.t); tri = np.arange(len(V)).reshape(-1, 3); sgn = np.einsum('ij,ij->i', np.cross(V[tri[:, 1]] - V[tri[:, 0]], V[tri[:, 2]] - V[tri[:, 0]]), N[tri].sum(1)); keep = np.linalg.norm(np.cross(V[tri[:, 1]] - V[tri[:, 0]], V[tri[:, 2]] - V[tri[:, 0]]), axis=1) > 1e-9; tri = np.where((sgn < 0)[:, None], tri[:, [0, 2, 1]], tri)[keep]; raw = np.hstack([np.round(V[tri.ravel()] / box * 65535), np.round(N[tri.ravel()] * 127), np.round(C[tri.ravel()]), T[tri.ravel(), None]]); u, inv = np.unique(raw, axis=0, return_inverse=True); neg = V[:, 0].min() < -.02
    # half cars mirror their parts; middle parts were built across the centre and are stored whole
    off = A([box[0], 0, 0]); u[:, :3] = 0; first = np.zeros(len(u), int); first[inv.reshape(-1)] = np.arange(len(inv.reshape(-1))); VV = V[tri.ravel()][first]; pp = np.round(np.clip((VV + off) / (box * [2, 1, 1]), 0, 1) * 65535).astype(np.uint16); del neg
    I = inv.reshape(-1).astype(np.uint32 if len(u) > 65535 else np.uint16); out['parts'] = dict(p=b64(pp), n=b64(u[:, 3:6].astype(np.int8)), c=b64(u[:, 6:9].astype(np.uint8)), k=b64(u[:, 9].astype(np.uint8)), i=b64(I), v=len(u), wide=int(len(u) > 65535))
    spot = lambda v, y: (lambda P: [round(float(t), 4) for t in np.r_[P, b.normal(P[None])[0]]])(on(m, v, [(0, y)])[0]); info = dict(name=c['n'], dim=[L, W, H], r=r, axles=b.ax, share=c['share'], rim=c['rim'], plate=[spot('front', c['plate']), spot('rear', c['plateR'])], paint=c.get('paint'), seats=c.get('seats', 5), tall=int(H > 1.6), chrome=int(bool(c.get('chrome'))), box=box.tolist(), screen=[ws[0], ws[1], float(np.interp(ws[0], b.top[:, 0], b.top[:, 1])), ws[2]], room=[fa - float(see([(W * .43, r)], 'front')[0][1]), float(see([(W * .43, r)], 'rear')[0][1]) - ra], track=float(see([(fa, r * 2.05)], 'side')[0][0]), trackr=float(see([(ra, r * 2.05)], 'side')[0][0]), belt=float(b.belt(L / 2)), roofw=b.rw)
    info['trimcol'] = c.get('trimcol')
    return {**info, **out}, h.picture(), (b, m, h)

def main():
    from carspecs import CARS
    out = sys.argv[1]; want = sys.argv[2:]; os.makedirs(out, exist_ok=True)
    for i, c in enumerate(CARS):
        if want and c['n'] not in want: continue
        info, pic, _ = build(c); P = np.round(pic * 255).astype(np.uint8); f = f'{out}/{i:02d}'; cv2.imwrite(f + '.png', np.vstack([P[..., :3], np.repeat(P[..., 3:], 3, 2)])[..., ::-1], [cv2.IMWRITE_PNG_COMPRESSION, 9])
        json.dump(info, open(f + '.json', 'w'), separators=(',', ':')); print(c['n'], f'near {info["near"]["v"]} parts {info["parts"]["v"]}', *[f'{os.path.getsize(f + e) // 1024} KB' for e in ('.json', '.png')], flush=True)
if __name__ == '__main__':
    import carbody; carbody.main() # as a module, so that the data sheets share its classes
