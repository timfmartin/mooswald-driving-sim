"""From the network's class maps (facade_net.py) to tidy facades: windows, shutters, balconies and paint colours per wall.

prep() flattens the walls of a building at 10 cm per pixel, the network labels them, decode() turns the labels into boxes, lines
them up in rows and columns, and completes parts that trees or roofs hid from the camera. Lengths in metres, u to the right
along the wall (seen from outside), v up from its lower edge. Row 0 of every picture is the top.
"""
import numpy as np, cv2, shapely
import city_model as C
from facades import UP, lab, rgb, dist, wall_colour, hidden, albedo, paintable, outline
R = .1

def prep(b, tex, S):
    F = C.faces(b['tri'], b['uv']); base = b['tri'][..., 1].min(); H, W = tex.shape[:2]; roofs, walls = [], []
    for k, (n, ix) in enumerate(F):
        t = b['tri'][ix]
        if n[1] > .2:
            q = b['uv'][ix]; w = np.array([[.6, .2, .2], [.2, .6, .2], [.2, .2, .6], [1 / 3] * 3]); s = np.einsum('ik,tkc->tic', w, q).reshape(-1, 2); p = tex[np.clip((s[:, 1] * H).astype(int), 0, H - 1), np.clip((s[:, 0] * W).astype(int), 0, W - 1)]
            roofs.append(dict(face=k, n=n, area=np.linalg.norm(np.cross(t[:, 1] - t[:, 0], t[:, 2] - t[:, 0]), axis=1).sum() / 2, Lab=lab(np.median(p, 0).reshape(1, 1, 3))[0, 0]))
        if abs(n[1]) > .2: continue
        U = np.cross(UP, n); U /= np.linalg.norm(U); s = t @ U; w = dict(face=k, n=n, U=U, L=float(np.ptp(s)), H=float(np.ptp(t[..., 1])), u0=float(s.min()), v0=float(t[..., 1].min() - base), im=None); walls.append(w)
        if w['L'] < .9 or w['H'] < .8 or w['L'] * w['H'] < 1.6: continue
        im, mk, lo = C.flat_image(t, b['uv'][ix], tex, U, UP, .05); h, ww = (np.array(mk.shape) + 1) // 2; im = cv2.resize(im, (ww, h), interpolation=cv2.INTER_AREA); mk = cv2.resize((mk > 0).astype(np.uint8) * 255, (ww, h), interpolation=cv2.INTER_AREA) > 120
        p = t[0, 0]; o = p + U * (lo[0] - p @ U); o[1] = lo[1]; hid = cv2.resize(hidden(S, o, U, n, w['L'], w['H']).astype(np.uint8), (ww, h), interpolation=cv2.INTER_NEAREST) > 0; hid |= im.max(2) < 4
        w.update(im=im, mk=mk, hid=hid, seen=float((mk & ~hid).sum() / max(1, mk.sum())), o=o)
    return dict(id=b['id'], use=b['Nutzung'], base=float(base), h=float(np.ptp(b['tri'][..., 1])), roofs=roofs, walls=walls)

def grow(s, r, reach=4):
    """Moves the four sides of a box so that it gathers the most score."""
    I = cv2.integral(s.astype(np.float32)); h, w = s.shape; x0, y0, x1, y1 = r; f = lambda a, b, c, d: I[d, c] - I[b, c] - I[d, a] + I[b, a]
    for _ in range(3):
        old = (x0, y0, x1, y1)
        x0 = max(range(max(0, x0 - reach), min(x1 - 3, x0 + reach) + 1) or [x0], key=lambda k: f(k, y0, x1, y1)); x1 = max(range(max(x0 + 3, x1 - reach), min(w, x1 + reach) + 1) or [x1], key=lambda k: f(x0, y0, k, y1))
        y0 = max(range(max(0, y0 - reach), min(y1 - 3, y0 + reach) + 1) or [y0], key=lambda k: f(x0, k, x1, y1)); y1 = max(range(max(y0 + 3, y1 - reach), min(h, y1 + reach) + 1) or [y1], key=lambda k: f(x0, y0, x1, k))
        if old == (x0, y0, x1, y1): break
    return x0, y0, x1, y1

def cuts(prof, least, ratio=.62):
    """Splits a profile at clear valleys that leave at least `least` pixels on both sides."""
    out, stack = [], [(0, len(prof))]
    while stack:
        a, b = stack.pop(); best = None
        for i in range(a + least, b - least + 1):
            v = prof[i] / max(1e-6, min(prof[a:i].max(), prof[i:b].max()))
            if v < ratio and (best is None or v < best[0]): best = (v, i)
        if best is None: out.append((a, b))
        else: stack += [(a, best[1]), (best[1], b)]
    return sorted(out)

def boxes(p, vis, wide=5, thr=.5):
    """Boxes (x0, y0, x1, y1, certainty) of one class."""
    P = np.where(vis, p, 0); M = cv2.morphologyEx((P > thr).astype(np.uint8), cv2.MORPH_OPEN, np.ones((3, 3), np.uint8)); n, lb, st, _ = cv2.connectedComponentsWithStats(M, connectivity=4); s = np.where(vis, p - .45, -.12); out = []
    for i in range(1, n):
        x, y, w, h, a = st[i]
        if a < 14: continue
        q = P[y:y + h, x:x + w] * (lb[y:y + h, x:x + w] == i)
        for c0, c1 in cuts(np.convolve(q.sum(0), [.25, .5, .25], 'same'), wide) if w > 2 * wide else [(0, w)]:
            for r0, r1 in cuts(np.convolve(q[:, c0:c1].sum(1), [.25, .5, .25], 'same'), 6) if h > 14 else [(0, h)]:
                k = q[r0:r1, c0:c1]
                if (k > thr).sum() < 12: continue
                cs, rs = k.sum(0), k.sum(1); cx, ry = np.flatnonzero(cs > .3 * cs.max()), np.flatnonzero(rs > .3 * rs.max()); b = grow(s, (x + c0 + cx[0], y + r0 + ry[0], x + c0 + cx[-1] + 1, y + r0 + ry[-1] + 1)); m = float(P[b[1]:b[3], b[0]:b[2]].mean())
                if b[2] - b[0] >= 4 and b[3] - b[1] >= 4: out.append((*b, m))
    out.sort(key=lambda b: -b[4] * (b[2] - b[0]) * (b[3] - b[1])); keep = []
    for b in out:
        if all(min(b[2], k[2]) - max(b[0], k[0]) < 1 or min(b[3], k[3]) - max(b[1], k[1]) < 1 for k in keep): keep.append(b)
    return keep

def flank(w, x0, y0, x1, y1):
    """A wide dark mark can be a window between open shutters: two plain outer strips, each followed by a light window frame. Returns the strip width in pixels and its colour."""
    n = x1 - x0; a, b = y0 + max(1, (y1 - y0) // 5), y1 - max(1, (y1 - y0) // 6); L = w['Lab'][a:b, max(0, x0):x1]; best = None
    if n < 14 or b - a < 5 or L.shape[1] != n: return None
    c = L.mean(0)
    for q in range(3, int(n * .34) + 1):
        if not .27 < q * R < .8 or n - 2 * q < 6: continue
        l, r = c[:q].mean(0), c[n - q:].mean(0); fl, fr = c[q - 1:q + 2, 0].max(), c[n - q - 2:n - q + 1, 0].max(); sc = min(fl - l[0], fr - r[0]) - .5 * dist(l, r) - .6 * (c[1:q, 0].std() + c[n - q:n - 1, 0].std())
        if sc > 9 and (best is None or sc > best[0]): best = (sc, q, (l + r) / 2)
    return best and best[1:]

def raw(w, p):
    """Boxes of one wall in metres."""
    vis = w['mk'] & ~w['hid']; H = w['mk'].shape[0] * R; mean = lambda q, x0, x1, y0, y1: float(q[max(0, y0):max(0, y1), max(0, x0):max(0, x1)].mean()) if x1 > max(0, x0) and y1 > max(0, y0) and x0 < q.shape[1] else 0.
    wins = []; sh = np.where(vis, p[..., 2], 0)
    for x0, y0, x1, y1, m in boxes(p[..., 1], vis):
        f = flank(w, x0, y0, x1, y1) if (x1 - x0) * R > 1.45 and (y1 - y0) * R > .8 else None
        if f: wins.append(dict(s=m, u=(x0 + x1) / 2 * R, v=H - (y0 + y1) / 2 * R, w=(x1 - x0 - 2 * f[0]) * R, h=(y1 - y0) * R, st=1, both=1, inner=0, leaf=f[1])); continue
        ww = x1 - x0; k = int(np.clip(ww * .5, 3, 8)); l, r = mean(sh, x0 - k, x0, y0, y1), mean(sh, x1, x1 + k, y0, y1); inner = mean(sh, x0, x1, y0, y1)
        wins.append(dict(s=m, u=(x0 + x1) / 2 * R, v=H - (y0 + y1) / 2 * R, w=ww * R, h=(y1 - y0) * R, st=1 if max(l, r) > .38 and l + r > .5 else 0, both=l + r, inner=inner))
    for x0, y0, x1, y1, m in boxes(p[..., 2], vis):  # shutters without a window next to them are closed ones, or the rest of the window is hidden
        u, v, ww, hh = (x0 + x1) / 2 * R, H - (y0 + y1) / 2 * R, (x1 - x0) * R, (y1 - y0) * R
        if .75 <= ww <= 2.4 and .8 <= hh <= 2.3 and all(abs(u - q['u']) > (ww + q['w']) / 2 - .1 or abs(v - q['v']) > (hh + q['h']) / 2 - .2 for q in wins if q['st'] != 2) and not any(q['st'] == 1 and abs(v - q['v']) < .5 and abs(u - q['u']) < q['w'] * .5 + ww for q in wins): wins.append(dict(s=m, u=u, v=v, w=min(ww, 1.8), h=hh, st=2, both=0, inner=1))
    par = [((x0 + x1) / 2 * R, H - (y0 + y1) / 2 * R, (x1 - x0) * R, (y1 - y0) * R, m) for x0, y0, x1, y1, m in boxes(p[..., 4], vis, 14) if (x1 - x0) >= 12 and 5 <= y1 - y0 <= 16 and m > .5]
    return wins, par

def levels(W):
    """Floor height and centre of the ground floor windows that fit all walls best."""
    m = np.array([(q['v'] + w['v0'], q['s'] * min(1.5, q['w'])) for w in W for q in w['raw'] if .7 < q['h'] < 1.9])
    if len(m) < 3: return None
    best = None
    for fl in np.arange(2.5, 3.61, .05):
        for c in np.arange(.9, .9 + fl, .05):
            d = (m[:, 0] - c + fl / 2) % fl - fl / 2; s = (m[:, 1] * np.exp(-(d / .25) ** 2)).sum() - abs(fl - 2.8) * .25 * len(m) ** .5
            if best is None or s > best[0]: best = (s, fl, c)
    return float(best[1]), float(best[2]), float(best[0] / m[:, 1].sum())

def snap(q, key, size, reach):
    """Pulls nearly equal positions together (weighted by certainty)."""
    left = sorted(q, key=lambda a: -a['s'] * a['w'])
    while left:
        a = left[0]; g = [b for b in left if abs(key(b) - key(a)) < reach]; t = float(np.average([key(b) for b in g], weights=[b['s'] for b in g])); left = [b for b in left if not any(b is k for k in g)]; yield t, g

fits = lambda poly, u0, v0, u1, v1: poly.contains(shapely.box(u0, v0, u1, v1))
clear = lambda a, o, gu=.12, gv=.15: all(abs(a['u'] - b['u']) > (a['w'] + b['w']) / 2 + gu or abs(a['v'] - b['v']) > (a['h'] + b['h']) / 2 + gv for b in o)

def split(a):
    """Very wide marks are a row of windows."""
    if a['h'] < 1.8 and a['w'] > 2.7 or a['w'] > 3.6: n = int(round(a['w'] / 1.6)); return [dict(a, u=a['u'] + (i - (n - 1) / 2) * a['w'] / n, w=a['w'] / n - .16) for i in range(n)]
    return [a]

def tidy(w, poly, lv, own):
    """Lines the boxes of a wall up and completes hidden places. own: this wall can be seen well."""
    top = lambda a: a['v'] + a['h'] / 2; q = [dict(b, hid=0) for a in w['raw'] if a['s'] > .5 for b in split(a) if b['w'] >= .4 and b['h'] >= .45]
    q = [a for a in q if fits(poly, a['u'] - a['w'] / 2 + .15, max(.02, a['v'] - a['h'] / 2 + .25), a['u'] + a['w'] / 2 - .15, top(a) - .15)]
    for t, g in snap(q, top, 0, .3):  # rows share their top edge, and usually their height
        for ht, g2 in snap(g, lambda a: a['h'], 0, .3):
            for a in g2: a['h'] = ht; a['v'] = t - ht / 2
    for t, g in snap(q, lambda a: a['u'], 0, .35):  # columns share their centre line and width
        for a in g: a['u'] = t
        for wt, g2 in snap(g, lambda a: a['w'], 0, .35):
            for a in g2: a['w'] = wt
    for wt, g in snap(q, lambda a: a['w'], 0, .16):
        for a in g: a['w'] = wt
    out = []
    for a in sorted(q, key=lambda a: -a['s'] * a['w'] * a['h']):
        if clear(a, out, .1, .15): out.append(a)
    if own:
        H = w['mk'].shape[0] * R; bad = ~(w['mk'] & ~w['hid']) | (w['front'] > .5)
        def covered(a): y0, y1, x0, x1 = int((H - top(a)) / R), int((H - a['v'] + a['h'] / 2) / R), int((a['u'] - a['w'] / 2) / R), int((a['u'] + a['w'] / 2) / R); k = bad[max(0, y0):max(1, y1), max(0, x0):max(1, x1)]; return float(k.mean()) if k.size else 1.
        rows = [(t, g) for t, g in snap(list(out), top, 0, .25) if any(.8 < a['h'] for a in g)]; cols = [(t, g) for t, g in snap(list(out), lambda a: a['u'], 0, .3)]; fl = lv[0] if lv else 2.8
        for t, g in rows:  # a column that exists on another floor, where something hides this one
            for u, c in cols:
                a = dict(max(c, key=lambda a: a['s']), hid=1, s=.4); a['h'] = float(np.median([b['h'] for b in g])); a['v'] = t - a['h'] / 2
                if a['w'] > .7 and clear(a, out, .2, .6) and covered(a) > .45 and fits(poly, u - a['w'] / 2 - .1, max(.02, a['v'] - a['h'] / 2), u + a['w'] / 2 + .1, t + .1): out.append(a)
        if rows:  # a whole storey behind hedges, sheds or neighbours
            low = min(t for t, _ in rows); 
            while low - fl > 1.5 - w['v0']:
                add = []
                for a in [b for b in out if abs(top(b) - low) < .25 and b['w'] > .6]:
                    h = min(a['h'], 1.45); c = dict(a, h=h, v=low - fl - h / 2, hid=1, s=.38)
                    if covered(c) > .45 and c['v'] - h / 2 > .3 and clear(c, out + add, .2, .3) and fits(poly, c['u'] - c['w'] / 2, .02, c['u'] + c['w'] / 2, top(c)): add.append(c)
                out += add; low -= fl
    for a in out: a['w'], a['h'] = float(np.clip(a['w'], .45, 3.6)), float(np.clip(a['h'], .5, 2.6)); a['v'] = max(a['v'], a['h'] / 2 + .05)
    fin = []
    for a in sorted(out, key=lambda a: -a['s']):
        if clear(a, fin, .08, .12) and fits(poly, a['u'] - a['w'] / 2 - .03, a['v'] - a['h'] / 2, a['u'] + a['w'] / 2 + .03, top(a) + .03): fin.append(a)
    return fin

def decode(r, b, probs, T):
    """Final reading of one building."""
    W = r['walls']; base = r['base']; A = lambda c, n: lab(albedo(c, n, T).reshape(1, 1, 3))[0, 0]; big = [q['Lab'] for q in sorted(r['roofs'], key=lambda q: -q['area'])[:4]]; F = C.faces(b['tri'], b['uv']); votes = []
    for w, p in zip(W, probs):
        w.update(raw=[], par=[], paint=None, upper=w['v0'] > 2.6, share=0., rough=9., good=False)
        if p is None: continue
        p = p.astype(np.float32) / 255; w['front'] = p[..., 3]; vis = w['mk'] & ~w['hid']; L = lab(cv2.GaussianBlur(w['im'], (0, 0), .6)); w['Lab'] = L; body = vis & (p[..., 0] > .55); w['open'] = float((vis & (p[..., 3] < .5)).sum() / max(1, w['mk'].sum()))
        if w['open'] > .1: w['raw'], w['par'] = raw(w, p)
        if body.sum() > 90:
            H = body.shape[0]; by = np.zeros_like(body)  # the plaster next to the windows is certainly wall; further up it may be roof
            for q in w['raw']:
                if q['s'] > .6: by[max(0, int(H - (q['v'] + q['h'] / 2 + .1) / R)):max(0, int(H - (q['v'] - q['h'] / 2 - .8) / R)), max(0, int((q['u'] - q['w'] / 2 - 1.4) / R)):max(0, int((q['u'] + q['w'] / 2 + 1.4) / R))] = True
            area = body.sum()
            if (body & by).sum() > max(300, .12 * area): body = body & by
            c, share, rough = wall_colour(L, body.astype(np.uint8), [] if w['open'] > .6 and body.sum() > 900 else big)
            if c is not None: w['paint'] = A(c, w['n']); w['share'], w['rough'] = share * area / max(1, vis.sum()), rough
        s = vis & (cv2.erode((p[..., 2] > .55).astype(np.uint8), np.ones((2, 2), np.uint8)) > 0)
        if s.sum() > 25 and not w['upper']: votes.append((A(np.median(L[s], 0), w['n']), float(s.sum())))
        votes += [(A(q['leaf'], w['n']), q['w'] * q['h'] * 60) for q in w['raw'] if 'leaf' in q and not w['upper']]; w['area'] = (area if body.sum() > 90 else body.sum()) * R * R; w['good'] = w['open'] > .3 and w['paint'] is not None and paintable(w['paint'], w['upper']) and w['share'] > .2
    ok = [w for w in W if w['good']]; main = [w for w in ok if not w['upper']]; lv = levels(main)
    def vote(q):
        if not q: return None
        a = np.array([w['paint'] for w in q]); k = np.array([w['area'] * w['share'] / (1 + w['rough']) * (1 + max(0, w['paint'][0] - 60) / 60) for w in q]); s = [(k * (dist(a, c) < 11)).sum() for c in a]; m = dist(a, a[int(np.argmax(s))]) < 11; return np.average(a[m], axis=0, weights=k[m])
    body, top = vote(main), vote([w for w in ok if w['upper']]); n1 = sum(q['st'] == 1 for w in main for q in w['raw']); nw = sum(q['w'] > .6 and q['h'] < 1.9 for w in main for q in w['raw'])
    sh = None
    if votes and n1 + sum(q['st'] == 2 for w in main for q in w['raw']) >= max(1, .12 * nw):
        V = np.array([v for v, _ in votes]); k = np.array([a for _, a in votes]); m = dist(V, V[int(np.argmax([(k * (dist(V, c) < 14)).sum() for c in V]))]) < 14; sh = np.average(V[m], axis=0, weights=k[m])
    out = dict(id=r['id'], use=r['use'], base=base, h=r['h'], walls=[], roofs=[(q['face'], q['n'], q['area'], rgb(q['Lab'])) for q in r['roofs']])
    for w in W:
        own = w['good'] and w['open'] > .5 and w['share'] > .35 and w['area'] > 6 and (body is None or dist(w['paint'], body) > 12); col = w['paint'] if own or w['upper'] and w['good'] else top if w['upper'] and top is not None else body
        wins = tidy(w, outline(b, w, F[w['face']][1], base), lv, not w['upper']) if w['raw'] or w['good'] else []
        for a in wins:
            if sh is None and a['st'] == 1: a['st'] = 0
            for k in ('both', 'inner', 'leaf'): a.pop(k, None)
        out['walls'].append({k: w[k] for k in ('face', 'L', 'H', 'u0', 'v0', 'n', 'U', 'upper', 'good')} | dict(open=w.get('open', 0.), col=None if col is None else rgb(col), wins=wins, par=w['par']))
    big = lambda a: a['w'] > .75 and 1. < a['h'] < 1.9
    for w in out['walls']:  # a house has shutters at all its larger windows, not at one or two; a few are missed in the pictures
        W2 = [a for a in w['wins'] if big(a)]; n1 = sum(a['st'] == 1 for a in W2); all1 = sum(a['st'] == 1 for v in out['walls'] for a in v['wins']); allw = sum(big(a) for v in out['walls'] for a in v['wins'])
        if sh is None or w['upper'] or not W2 or not (n1 >= .4 * len(W2) or n1 and all1 >= .35 * allw): continue
        for a in W2:
            if a['st'] == 0 and a['w'] < 1.9 and a['w'] < a['u'] and a['u'] < w['L'] - a['w'] and all(b is a or abs(b['v'] - a['v']) > (a['h'] + b['h']) / 2 or abs(b['u'] - a['u']) > a['w'] + b['w'] * (1. if b['st'] == 1 else .5) + .05 for b in w['wins']): a['st'] = 1
    q = [a for w in out['walls'] if not w['upper'] for a in w['wins'] if not a['hid'] and .8 < a['h'] < 1.9]
    out['style'] = dict(fl=lv[0] if lv and lv[2] > .45 else None, c0=lv[1] if lv and lv[2] > .45 else None, sh=None if sh is None else rgb(sh), w=float(np.median([a['w'] for a in q])) if len(q) > 1 else None, h=float(np.median([a['h'] for a in q])) if len(q) > 1 else None, open=float(np.mean([a['st'] > 0 for a in q])) if q else 0., body=None if body is None else rgb(body)); return out
