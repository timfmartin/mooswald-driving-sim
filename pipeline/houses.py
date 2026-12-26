"""Houses for the game: shape, colours, windows, doors and balconies of every building.

read:  python3 houses.py read <city.pkl> <surf.npy> <light.json> <weights.npz> <readings.pkl>   (about 20 minutes)
build_world.py then calls assemble() with those readings.

Shapes come from the city's model, or from the state's model where that one fits the measured surface clearly better or the city
has none. Walls the aerial camera could not see take the look of the opposite wall, of the house itself, or of a similar neighbour.
"""
import sys, pickle, json, time, zlib, collections
from itertools import groupby
import numpy as np, cv2, shapely
import city_model as C, facade_read as D
from facades import lab, rgb, linear, srgb, UP

PLAIN, OPEN, SHUT, FRENCH, DOOR, GARAGE, BALCONY = range(7)

# ---------- reading all facades ----------
def _prep(a):
    cv2.setNumThreads(1); f, bs, surf = a; t = C.texture(f); S = np.load(surf, mmap_mode='r'); return [D.prep(b, t, S) for b in bs]
def _decode(a):
    cv2.setNumThreads(1); r, b, P, T = a; return D.decode(r, b, P, T)

def read_all(city, surf, light, weights, out):
    import jax, facade_net as M; from multiprocessing import get_context
    t0 = time.time(); B = pickle.load(open(city, 'rb')); T = np.array(json.load(open(light))); order = sorted(range(len(B)), key=lambda i: B[i]['f']); G = [(k, list(v)) for k, v in groupby(order, key=lambda i: B[i]['f'])]; ctx = get_context('spawn'); res = [None] * len(B); W8 = M.weights(weights); wait = []
    run = jax.jit(lambda P, x: (jax.nn.softmax(M.net(P, x)) * 255 + .5).astype('uint8')); r = np.minimum(np.arange(128) + 1, 128 - np.arange(128)).clip(1, 24) / 24; k2 = (r[:, None] * r[None])[..., None].astype(np.float32)
    with ctx.Pool(3) as p:
        for (f, ids), rec in zip(G, p.imap(_prep, [(f, [B[i] for i in ids], surf) for f, ids in G])):
            tiles, where, maps = [], [], {}
            for a, q in enumerate(rec):
                for w, z in enumerate(q['walls']):
                    if z['im'] is None or z['seen'] < .12: continue
                    mk, im = z['mk'], z['im']; h, ww = mk.shape; H, W = max(h, 128), max(ww, 128); pad = np.zeros((H, W, 4), np.uint8); oy, ox = (H - h) // 2, (W - ww) // 2; pad[oy:oy + h, ox:ox + ww, :3] = np.where(mk[..., None], im, 0); pad[oy:oy + h, ox:ox + ww, 3] = mk * 255; maps[a, w] = [np.zeros((H, W, 5), np.float32), np.zeros((H, W, 1), np.float32), oy, ox, h, ww]
                    for y in sorted({min(k, H - 128) for k in range(0, max(1, H - 32), 88)}):
                        for x in sorted({min(k, W - 128) for k in range(0, max(1, W - 32), 88)}): tiles.append(pad[y:y + 128, x:x + 128]); where.append((a, w, y, x))
            for i in range(0, len(tiles), 16):
                q = np.stack(tiles[i:i + 16]); n = len(q); q = np.concatenate([q, np.zeros((16 - n, 128, 128, 4), np.uint8)]) if n < 16 else q
                for (a, w, y, x), o in zip(where[i:i + 16], np.array(run(W8, q))[:n]): m = maps[a, w]; m[0][y:y + 128, x:x + 128] += o * k2; m[1][y:y + 128, x:x + 128] += k2
            for a, (i, q) in enumerate(zip(ids, rec)):
                P = [None if (a, w) not in maps else np.round((lambda m: (m[0] / m[1])[m[2]:m[2] + m[4], m[3]:m[3] + m[5]])(maps[a, w])).astype(np.uint8) for w in range(len(q['walls']))]; wait.append((i, p.apply_async(_decode, ((q, B[i], P, T),))))
            while wait and (wait[0][1].ready() or len(wait) > 60): i, j = wait.pop(0); res[i] = j.get()
            if len(G) < 20 or G.index((f, ids)) % 20 == 0: print(f'{sum(q is not None for q in res)}/{len(B)} {time.time() - t0:.0f} s', flush=True)
        for i, j in wait: res[i] = j.get()
    pickle.dump(res, open(out, 'wb')); W = [w for q in res for w in q['walls']]; print('done', round(time.time() - t0), 's; walls', len(W), 'readable', sum(w['good'] for w in W), 'windows', sum(len(w['wins']) for w in W), 'balconies', sum(len(w['par']) for w in W), 'houses with shutters', sum(q['style']['sh'] is not None for q in res))

# ---------- putting houses together ----------
HAND = {'1000qRM4H', '1000qRM4G', '1000qRM4t'}  # the stadium, modelled in src/stadium.ts

def white(c):
    """Pale walls with a touch of blue are white walls that mirror the sky."""
    if c is None: return c
    L, a, b = (float(q) for q in lab(np.float32(c).reshape(1, 1, 3))[0, 0]); return rgb(np.float32([L, a * .4, b * .2 + 1])) if L > 60 and b < 2 and np.hypot(a, b) < 13 else c

def kind_of(fn, use, h, area):
    """0 home, 1 garage or shed, 2 public or commercial, 3 roof on posts."""
    if 'berdachung' in fn: return 3
    n = int(fn) if fn.isdigit() else 0
    if n in (2463, 2523, 1313, 2513, 2723, 2724, 2740) or h < 3.4: return 1
    if 1000 <= n < 2000: return 0
    return (0 if h > 4.6 and 35 < area < 420 else 2 if area > 60 else 1) if n in (0, 9998) else 2

class House:
    def __init__(s, bid, fn, use, polys, r):
        s.id, s.fn, s.use, s.r = bid, fn, use, r; s.polys = polys  # [dict(roof, rings [n x 3: x, height, z], n, col, wins)]
        P = np.concatenate([q for p in polys for q in p['rings']]); s.base, s.h = float(P[:, 1].min()), float(np.ptp(P[:, 1])); s.c = P.mean(0); s.flat = shapely.union_all([g for g in (shapely.make_valid(shapely.Polygon(p['rings'][0][:, [0, 2]])).buffer(.02) for p in polys if p['roof']) if not g.is_empty]); s.cls = kind_of(fn, use, s.h, s.flat.area); s.style = dict(r['style']) if r else {}
        for p in polys:
            if p['roof']: continue
            R = p['rings'][0]; p['U'] = np.cross(UP, p['n']); p['U'] /= np.linalg.norm(p['U']); u = R @ p['U']; p['u0'], p['L'], p['v0'], p['H'] = float(u.min()), float(np.ptp(u)), float(R[:, 1].min() - s.base), float(np.ptp(R[:, 1])); q = [np.stack([k @ p['U'] - p['u0'], k[:, 1] - s.base], 1) for k in p['rings']]; g = shapely.Polygon(q[0], q[1:]); p['poly'] = g if g.is_valid else shapely.make_valid(g).buffer(.001); p.setdefault('wins', []); p.setdefault('par', [])
    walls = property(lambda s: [p for p in s.polys if not p['roof']])

def outward(R):
    n = np.cross(R, np.roll(R, -1, 0)).sum(0); return n / (np.linalg.norm(n) + 1e-12)
def fits(p, a, m=.04): return p['poly'].contains(shapely.box(a['u'] - a['w'] / 2 - m, max(p['v0'] + .01, a['v'] - a['h'] / 2 - m), a['u'] + a['w'] / 2 + m, a['v'] + a['h'] / 2 + m))
def free(p, a, gu=.15, gv=.15): return all(abs(a['u'] - b['u']) > (a['w'] + b['w']) / 2 + gu or abs(a['v'] - b['v']) > (a['h'] + b['h']) / 2 + gv for b in p['wins'])

def from_city(b, r):
    polys = []
    F = C.faces(b['tri'], b['uv']); col = {q[0]: q[3] for q in r['roofs']}; W = {w['face']: w for w in r['walls']}
    for k, (n, ix) in enumerate(F):
        if n[1] < -.2: continue
        R = C.rings(b['tri'][ix])
        if not R: continue
        p = dict(roof=n[1] > .2, rings=R[:1] + [q for q in R[1:] if len(q) > 2 and np.linalg.norm(np.cross(q - q[0], np.roll(q, -1, 0) - q[0]).sum(0)) > .3], n=n, col=col.get(k), wins=[], par=[], open=0., good=False)
        if n[1] <= .2 and k in W: w = W[k]; p.update(col=white(w['col']), open=w['open'], good=w['good'], wins=[dict(a, v=a['v'] + w['v0']) for a in w['wins']], par=[(u, v + w['v0'], ww, h, m) for u, v, ww, h, m in w['par']])
        polys.append(p)
    return House(b['id'], b['function'], b['Nutzung'], polys, r)

def from_state(bid, fn, ps, twin):
    """State model shape; colours and windows move over from the city's walls that lie in the same plane."""
    polys = []
    for kind, rs in ps:
        if kind == 'Ground': continue
        R = [np.stack([q[:, 0] - 412000, q[:, 2], 5319000 - q[:, 1]], 1) for q in rs]; n = outward(R[0]); roof = kind == 'Roof'
        if roof and n[1] < 0: R, n = [q[::-1] for q in R], -n
        if np.linalg.norm(np.cross(R[0] - R[0][0], np.roll(R[0], -1, 0) - R[0][0]).sum(0)) < .1: continue
        polys.append(dict(roof=roof, rings=R, n=n, col=None, wins=[], par=[], open=0., good=False))
    h = House(bid, str(fn) if twin is None else twin.fn, '' if twin is None else twin.use, polys, None if twin is None else twin.r)
    if twin is None: return h
    for p in h.polys:
        same = [q for q in twin.polys if q['roof'] == p['roof'] and q['n'] @ p['n'] > .93]
        if p['roof']:
            c = p['rings'][0].mean(0); same = [q for q in same if q['col'] is not None]
            if same: p['col'] = min(same, key=lambda q: np.linalg.norm(q['rings'][0].mean(0) - c))['col']
            continue
        for q in same:
            o = q['U'] * q['u0'] + q['n'] * (q['rings'][0][0] @ q['n']); d = abs(o @ p['n'] - p['rings'][0][0] @ p['n']); a = (q['rings'][0] @ p['U']) - p['u0']
            if d > 1.1 or min(a.max(), p['L']) - max(a.min(), 0) < .5 * min(p['L'], np.ptp(a)): continue
            if p['col'] is None or q['open'] > p['open']: p.update(col=q['col'], open=q['open'], good=q['good'])
            for w in q['wins']:
                w = dict(w, u=float((o + q['U'] * w['u']) @ p['U'] - p['u0']), v=w['v'] + twin.base - h.base)
                if fits(p, w) and free(p, w): p['wins'].append(w)
            p['par'] += [(float((o + q['U'] * u) @ p['U'] - p['u0']), v + twin.base - h.base, ww, hh, m) for u, v, ww, hh, m in q['par']]
    return h

def roof_paint(c, k=1.):
    """Aerial photos wash clay tiles out to pale brown; this gives them back their colour and leaves slate and gravel grey."""
    L, a, b = lab(np.float32(c).reshape(1, 1, 3))[0, 0]; a, b = a + 1.2, b + 1; warm = np.clip((a + b * .5 - 4) / 8, 0, 1); return rgb([np.clip(L * k * (.94 - .08 * warm) - 1, 12, 88), np.clip(a * (1 + 1.75 * warm), -4, 34), np.clip(b * (1 + .75 * warm), -5 + 3 * warm, 34)])

def assemble(city, readings, state, fit, segs, photo, log=print):
    """segs: [(shapely line, width, name, class)] of the streets, photo: aerial photo at 0.5 m per pixel. Returns houses with everything decided, and doors [(point, normal, house, wide)]."""
    twin = {b['id'][-11:]: i for i, b in enumerate(city)}; S = {k[-11:]: v for k, v in state.items()}; H, used, n_state, seen = [], set(), 0, set()
    for i, (b, r) in enumerate(zip(city, readings)):
        k = b['id'][-11:]; c = b['tri'].reshape(-1, 3).mean(0); key = (round(c[0], 1), round(c[2], 1), len(b['tri']))
        if k[-9:] in HAND or key in seen or np.abs(c[[0, 2]]).max() > 1012 or np.ptp(b['tri'][..., 1]) < 1: continue
        seen.add(key); h = from_city(b, r); f = fit.get(k)
        if k in S and f and f[1][1] < f[0][1] - .25: h = from_state(k, S[k][1], S[k][2], h); n_state += 1
        used.add(k); H.append(h)
    extra = 0
    for k, (bid, fn, ps) in S.items():
        if k in used or not ps or k[-9:] in HAND: continue
        z = np.concatenate([q for _, rs in ps for q in rs]); x, y = z[:, 0].mean() - 412000, 5319000 - z[:, 1].mean()
        if np.abs([x, y]).max() > 1000 or np.ptp(z[:, 2]) < 1: continue
        H.append(from_state(k, fn, ps, None)); extra += 1
    log(f'houses {len(H)}: {n_state} with the state shape, {extra} only in the state model')
    tops = np.zeros((4100, 4100), np.float32); px = lambda x, z: (int((z + 1025) * 2), int((x + 1025) * 2))
    for h in H:
        for p in h.polys:
            if p['roof']: q = p['rings'][0]; m = np.round((q[:, [0, 2]] + 1025) * 2).astype(np.int32); lo = m.min(0); s = np.zeros(m.max(0)[::-1] - lo[::-1] + 1, np.uint8); cv2.fillPoly(s, [m - lo], 1); t = tops[lo[1]:lo[1] + s.shape[0], lo[0]:lo[0] + s.shape[1]]; s = s[:t.shape[0], :t.shape[1]]; t[s > 0] = np.maximum(t[s > 0], q[:, 1].mean())
    def blocked(h, p, a):  # a neighbour or another part of the house stands right in front
        for u in (a['u'] - a['w'] * .3, a['u'] + a['w'] * .3):
            for d in (.9, 1.6):
                q = p['U'] * (p['u0'] + u) + p['n'] * (p['rings'][0][0] @ p['n'] + d); j, i = px(q[0], q[2])
                if 0 <= j < 4100 and 0 <= i < 4100 and tops[j, i] > h.base + a['v'] - a['h'] * .2: return True
        return False

    # --- colours ---
    pos = np.array([h.c[[0, 2]] for h in H]); body = [None if not h.style or h.style.get('body') is None else h.style['body'] for h in H]; known = np.array([b is not None and h.cls == 0 for b, h in zip(body, H)]); ki = np.flatnonzero(known)
    from scipy.spatial import cKDTree; tree = cKDTree(pos[ki])
    for i, h in enumerate(H):
        rs = np.random.RandomState(zlib.crc32(h.id[-11:].encode()) & 0xffffffff)
        if body[i] is None: own = [p['col'] for p in h.walls if p['col'] is not None]; body[i] = own[0] if own else np.clip(np.array(H[ki[tree.query(pos[i], 6)[1][rs.randint(6)]]].style['body']) + rs.uniform(-4, 4, 3), 0, 255) if h.cls != 1 or rs.rand() < .7 else np.array([176, 172, 164.])
        roofs = [p for p in h.polys if p['roof']]; area = [shapely.Polygon(p['rings'][0][:, [0, 2]]).area for p in roofs]
        for p, ar in zip(roofs, area):  # large faces: the newer photo from above, small ones and those under trees: the city's pictures
            g = shapely.Polygon(p['rings'][0][:, [0, 2]]); g = (g if g.is_valid else shapely.make_valid(g)).buffer(-.7); q = None
            if ar > 14 and not g.is_empty: b0 = g.bounds; X, Z = np.meshgrid(np.linspace(b0[0], b0[2], 24), np.linspace(b0[1], b0[3], 24)); m = shapely.contains_xy(g, X, Z); q = np.median(photo[np.clip((Z[m] + 1000) * 2, 0, 3999).astype(int), np.clip((X[m] + 1000) * 2, 0, 3999).astype(int)], 0) if m.sum() > 5 else None
            if q is not None and (lab(np.float32(q).reshape(1, 1, 3))[0, 0, 1] > -5 or p['col'] is None): p['col'] = roof_paint(q)
            elif p['col'] is not None: p['col'] = roof_paint(p['col'], .74)
        roofs = [p for p in roofs if p['col'] is not None]
        if roofs:  # light and shade even out over roof faces of the same material
            A = np.array([shapely.Polygon(p['rings'][0][:, [0, 2]]).area / max(.3, p['n'][1]) for p in roofs]); L = np.array([lab(np.float32(p['col']).reshape(1, 1, 3))[0, 0] for p in roofs]); left = np.ones(len(roofs), bool)
            while left.any(): k = int(np.argmax(A * left)); m = left & (np.hypot(*(L[:, 1:] - L[k, 1:]).T) < 15) & (np.abs(L[:, 0] - L[k, 0]) < 26); c = srgb(np.average([linear(roofs[j]['col']) for j in np.flatnonzero(m)], axis=0, weights=A[m])); [roofs[j].update(col=c) for j in np.flatnonzero(m)]; left &= ~m
        main = max(roofs, key=lambda p: shapely.Polygon(p['rings'][0][:, [0, 2]]).area)['col'] if roofs else np.array([120, 84, 70.])
        for p in h.polys:
            if p['col'] is None: p['col'] = main if p['roof'] else main * .85 if p['v0'] > 2.6 and p['L'] < 3.5 and p['H'] < 3 else body[i]
        h.body = body[i]

    # --- windows for walls nobody could see ---
    rich = [i for i, h in enumerate(H) if h.style.get('w') and h.cls != 1 and sum(len(p['wins']) for p in h.walls) >= 3]
    def rhythm(h):
        q = [(p['L'], sum(1 for a in p['wins'] if abs(a['v'] - t) < .5)) for p in h.walls if p['open'] > .5 and p['L'] > 4 for t in {round(a['v']) for a in p['wins'] if .8 < a['h'] < 2}]; n = sum(k for _, k in q); return float(np.clip(sum(l for l, _ in q) / n, 2.2, 6)) if n else 3.6
    for i in rich: H[i].style['pitch'] = rhythm(H[i])
    rt = {c: (cKDTree(np.c_[pos[[i for i in rich if H[i].cls == c]], [H[i].h * 6 for i in rich if H[i].cls == c]]), [i for i in rich if H[i].cls == c]) for c in (0, 2)}; made = 0
    for i, h in enumerate(H):
        if h.cls in (1, 3): continue
        st = dict(h.style); like = H[rt[h.cls][1][rt[h.cls][0].query([*pos[i], h.h * 6])[1]]].style
        for k in ('fl', 'c0', 'w', 'h', 'pitch', 'sh', 'open'):
            if st.get(k) is None or k == 'sh' and not h.r: st[k] = like.get(k)
        st['fl'] = st['fl'] or 2.8; st['c0'] = st['c0'] or 1.65; h.style = st; good = [p for p in h.walls if p['open'] > .4 and p['good'] and p['wins']]
        while st['c0'] > st['fl'] * .5 + .9: st['c0'] -= st['fl']
        if st['c0'] < .8: st['c0'] += st['fl']
        for p in h.walls:
            vis = [a for a in p['wins'] if not a.get('hid')]; p['wins'] = [a for a in p['wins'] if not a.get('hid') or not blocked(h, p, a)]
            if p['L'] < 1.9 or p['H'] < 2.2 or p['v0'] > 2.2 or p['good'] and p['open'] > .33 or len(vis) > 1: continue
            twinw = next((q for q in good if q['n'] @ p['n'] < -.97 and abs(q['L'] - p['L']) < 1 and abs(q['H'] - p['H']) < 1), None); new = []
            if twinw: new = [dict(a, u=p['L'] - a['u'] * p['L'] / twinw['L'], hid=1) for a in twinw['wins']]
            else:
                w, hh = float(np.clip(st['w'] or 1.1, .7, 2.2)), float(np.clip(st['h'] or 1.3, .8, 1.7)); n = max(1, int(p['L'] / max(st['pitch'] or 3.4, w + 1.1))); n = n if p['L'] > w + 1.2 else 0; gable = len(p['rings'][0]) > 4 or p['H'] > h.h - .5 and h.h > 7; k = 0
                while st['c0'] + k * st['fl'] + hh / 2 < p['v0'] + p['H'] and n: new += [dict(u=(j + .5) * p['L'] / n, v=st['c0'] + k * st['fl'], w=w, h=hh, st=1 if st['sh'] is not None and (st['open'] or 0) > .35 else 0, hid=1) for j in range(n)]; k += 1
            for a in new:
                if a['st'] == 1 and p['L'] < 2.2 * a['w'] + .4: a['st'] = 0
                if fits(p, a, .15) and free(p, a) and not blocked(h, p, a): p['wins'].append(a); made += 1
            if new and p['H'] > st['fl'] and not any(a['v'] > p['v0'] + p['H'] * .6 for a in p['wins']) and p['L'] > 5:  # attic window
                a = dict(u=p['L'] / 2, v=p['v0'] + p['H'] - 1.9 - .62, w=.95, h=1.1, st=0, hid=1)
                if fits(p, a, .15) and free(p, a) and not blocked(h, p, a): p['wins'].append(a); made += 1
    log(f'windows added on hidden walls: {made}')
    for h in H:  # large halls and centres: rows of wide windows instead of single house windows, and no balconies
        h.hall = h.cls == 2 and h.flat.area > 900
        if not h.hall: continue
        fl, c0 = h.style['fl'], h.style['c0']
        for p in h.walls:
            p['par'] = []; vis = [a for a in p['wins'] if a['w'] > .65 and .7 < a['h'] < 2.4]; floors = max(1, int(p['H'] / fl))
            if len(vis) >= p['L'] * floors / 7 and not (h.use == 'NODATA' and h.flat.area > 3000): p['wins'] = vis; continue
            rows = collections.Counter(round((a['v'] - c0) / fl) for a in vis); p['wins'] = []; n = int((p['L'] - 1.6) / 3.1)
            for k in [k for k, m in rows.items() if m >= 2 and n >= 2]:
                for j in range(n):
                    a = dict(u=p['L'] / 2 + (j - (n - 1) / 2) * 3.1, v=c0 + k * fl, w=2.7, h=1.45, st=0, hid=1)
                    if fits(p, a, .15) and free(p, a) and not blocked(h, p, a): p['wins'].append(a)

    # --- balconies, French windows, doors ---
    lines = shapely.STRtree([s[0] for s in segs]); doors, balc = [], 0
    for h in H:
        st = h.style; fl, c0 = st.get('fl') or 2.8, st.get('c0') or 1.65
        for p in h.walls:
            for a in p['wins']: a['kind'] = FRENCH if a['h'] > 1.72 and a['w'] < 3.2 and a['st'] == 0 else (PLAIN, OPEN, SHUT)[a['st']]
            for u, v, ww, hh, m in sorted(p['par'], key=lambda q: -q[2]):  # seen from above, a parapet 1.3 m in front appears that much times 1.11 too low
                if h.cls == 1 or m < (.6 if h.h > 9.5 else .72): continue
                k = round((v - hh / 2 + 1.45 - (c0 - 1.45)) / fl); y = c0 - 1.45 + k * fl
                if y < 1.6 or y + 2.4 > p['v0'] + p['H'] + .4 or ww < 1.4: continue
                ww = float(np.clip(ww, 1.8, 9)); u = float(np.clip(u, ww / 2 + .05, p['L'] - ww / 2 - .05)) if p['L'] > ww + .1 else p['L'] / 2; ww = min(ww, p['L'] - .1); b = dict(u=u, v=y + .5, w=ww, h=1., st=0, kind=BALCONY)
                if any(q['kind'] == BALCONY and abs(q['v'] - b['v']) < 1.6 and abs(q['u'] - u) < (q['w'] + ww) / 2 for q in p['wins']) or blocked(h, p, dict(b, h=.2)): continue
                near = [a for a in p['wins'] if a['kind'] != BALCONY and abs(a['u'] - u) < ww / 2 and abs(a['v'] - y - 1.2) < 1.2]
                if near: a = max(near, key=lambda a: a['w']); t = min(max(a['v'] + a['h'] / 2, y + 2.05), y + 2.3); a.update(kind=FRENCH, h=t - y - .05, v=(t + y + .05) / 2, w=float(np.clip(a['w'], .9, 2.8)), st=0)
                elif h.h < 9.5: continue  # on a small house a parapet without a door is something else
                else:
                    a = dict(u=u, v=y + 1.12, w=min(1.8, ww - .5), h=2.1, st=0, kind=FRENCH)
                    if fits(p, a) and free(p, a): p['wins'].append(a)
                    else: continue
                p['wins'] = [a for a in p['wins'] if a['kind'] == BALCONY or abs(a['u'] - u) > ww / 2 or not (y - .6 < a['v'] - a['h'] / 2 < y + .02 and a['kind'] != FRENCH)]; p['wins'].append(b); balc += 1
        if h.cls == 3: continue
        best = None
        for p in h.walls:
            if p['L'] < 2.3 or p['v0'] > 1 or p['H'] < 2.1 or abs(p['n'][1]) > .1: continue
            o = p['U'] * (p['u0'] + p['L'] / 2) + p['n'] * (p['rings'][0][0] @ p['n']); q = shapely.Point(o[0] + p['n'][0] * 3, o[2] + p['n'][2] * 3); j = lines.nearest(q); d = segs[j][0].distance(q)
            if blocked(h, p, dict(u=p['L'] / 2, v=1.1, w=min(1., p['L'] - .3), h=2.)): continue
            if best is None or d < best[0]: best = (d, p, j)
        if not best or best[0] > 60: continue
        d, p, j = best; G = lambda a: a['v'] - a['h'] / 2 - p['v0']
        if h.cls == 1:
            if (h.fn == '2463' or p['L'] < 4.2 and h.h < 3.4) and p['L'] > 2.2:  # garages: one gate per 2.9 m
                n = max(1, int(p['L'] / 2.85)); g = min(2.5, p['L'] / n - .22); t = min(2.12, p['H'] - .2); p['wins'] = [dict(u=(k + .5) * p['L'] / n, v=p['v0'] + t / 2 + .02, w=g, h=t, st=0, kind=GARAGE) for k in range(n)]; doors.append((p, .5 * p['L'], h, j, min(3, g * n)))
            else:
                a = dict(u=p['L'] / 2, v=p['v0'] + 1.02, w=.95, h=2., st=0, kind=DOOR)
                if fits(p, a, .02): p['wins'] = [b for b in p['wins'] if not (abs(b['u'] - a['u']) < (a['w'] + b['w']) / 2 + .1 and abs(b['v'] - a['v']) < (a['h'] + b['h']) / 2)] + [a]
            continue
        cand = [a for a in p['wins'] if a['kind'] == FRENCH and G(a) < .7 and .7 < a['w'] < 1.5]; dw = 1.05 if h.cls == 0 else 1.7
        if cand: a = min(cand, key=lambda a: abs(a['u'] - p['L'] / 2)); t = a['v'] + a['h'] / 2; a.update(kind=DOOR, w=float(np.clip(a['w'], .95, 1.2)), h=min(t - p['v0'], 2.3) - .02); a['v'] = p['v0'] + a['h'] / 2 + .02
        else:
            a = None
            for u in sorted(np.arange(dw / 2 + .35, p['L'] - dw / 2 - .3, .15), key=lambda u: abs(u - p['L'] / 2)):
                t = dict(u=float(u), v=p['v0'] + 1.09, w=dw, h=2.14, st=0, kind=DOOR)
                if fits(p, t, .02) and all(abs(t['u'] - b['u']) > (t['w'] + b['w'] * (2 if b['kind'] == OPEN else 1)) / 2 + .22 or b['v'] - b['h'] / 2 > t['v'] + t['h'] / 2 + .12 for b in p['wins'] if b['kind'] != BALCONY): a = t; break
            if a is None:  # no gap: a hidden or the smallest ground-floor window makes room
                low = [b for b in p['wins'] if G(b) < 1.9 and b['kind'] != BALCONY]
                if low: b = min(low, key=lambda b: (not b.get('hid'), abs(b['u'] - p['L'] / 2))); t = dict(u=b['u'], v=p['v0'] + 1.09, w=dw, h=2.14, st=0, kind=DOOR); a = t if fits(p, t, .02) else None; p['wins'] = [q for q in p['wins'] if q is not b] if a else p['wins']
            if a: p['wins'] = [b for b in p['wins'] if b['kind'] == BALCONY or not (abs(b['u'] - a['u']) < (a['w'] + b['w']) / 2 + .05 and abs(b['v'] - a['v']) < (a['h'] + b['h']) / 2 + .05)] + [a]
        if a: doors.append((p, a['u'], h, j, 1.2 if h.cls == 0 else 2.2))
    K = np.bincount([a['kind'] for h in H for p in h.walls for a in p['wins']], minlength=7); log('windows %d, open shutters %d, closed %d, French %d, doors %d, garage gates %d, balconies %d' % tuple(K))
    return H, doors

if __name__ == '__main__' and sys.argv[1] == 'read': read_all(*sys.argv[2:7])
