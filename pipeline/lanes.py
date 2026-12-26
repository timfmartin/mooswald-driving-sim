"""The lanes other cars drive in: python3 lanes.py <streets.pkl> <ov_segment.parquet> <public/world>

Comes after build_world.py and writes lanes.json. Every measured road of roads.py gets one or two lanes per direction. They keep clear of
the painted lines. Where roads meet, turning curves join the lanes. The result is a net of pieces with the pieces that can follow,
stop lines of the traffic lights, speed limits, and the stretches where two pieces cross or merge.
"""
import base64
import json
import pickle
import sys
from collections import defaultdict

import numpy as np
import pyarrow.parquet as pq
import shapely
from scipy.ndimage import binary_closing, binary_opening, gaussian_filter1d, map_coordinates, maximum_filter1d, uniform_filter1d
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components
from scipy.spatial import cKDTree

import roads

EDGE = 992      # the district ends here, metres from the middle
STEP = 2.       # distance of the points along a lane
CLEAR = 1.55    # metres from the middle of a lane to painted lines
APART = 3.      # metres between two lanes in the same direction
TIGHT = 5.2     # smallest radius of a turn
NEAR = 2.1      # lanes closer than this are in each other's way


HATCHED = shapely.unary_union([shapely.Polygon(h).buffer(.7) for h in roads.HATCH]); shapely.prepare(HATCHED)

def length(p): return np.r_[0, np.cumsum(np.hypot(*np.diff(p, axis=0).T))]
def at(p, s): L = length(p); return np.stack([np.interp(s, L, p[:, i]) for i in (0, 1)], -1)
def heading(p): t = np.gradient(p, axis=0); return t / np.hypot(*t.T)[:, None]


def painted(r):
    """Points on all lines along the road, on the ground and on bridges. Dashes are extended to close the gaps between them."""
    out = []
    def longer(q):
        if length(q)[-1] > 8 or len(q) < 2: return q
        a, b = q[0] - q[1], q[-1] - q[-2]; return np.concatenate([[q[0] + a / np.hypot(*a) * 4.5], q, [q[-1] + b / np.hypot(*b) * 4.5]])
    for up in (0, 1):
        p = [longer(np.asarray(q)) for _, u, q in r['L'] if int(u) == up]
        out.append(cKDTree(np.concatenate([at(q, np.arange(0, length(q)[-1] + .3, .3)) for q in p])))
    return out


def best_offset(q, k, want, lo, hi, paint):
    """Sideways position of a lane for each point k of road q: near `want`, clear of painted lines and edges, without swerving."""
    nr = roads.frame(q['w'])[1][k]; w = q['w'][k]; o = np.arange(-9, 9.05, .15); n = len(k)
    cost = np.empty((n, len(o)))
    for i, x in enumerate(o):
        p = w + nr * x; d = np.where(q['up'][k], paint[1].query(p, distance_upper_bound=3)[0], paint[0].query(p, distance_upper_bound=3)[0])
        cost[:, i] = 9 * np.clip((CLEAR - d) / CLEAR, 0, 1) ** 2 + .25 * (x - want) ** 2 + 40 * np.clip(lo + 1.1 - x, 0, None) ** 2 + 40 * np.clip(x - hi + 1.1, 0, None) ** 2 + 8 * shapely.contains_xy(HATCHED, p)
    step = 14 * (o[:, None] - o[None]) ** 2; best = cost[0]; back = []
    for i in range(1, n): t = best[None] + step; j = t.argmin(1); back.append(j); best = t[np.arange(len(o)), j] + cost[i]
    j = int(best.argmin()); path = [j]
    for b in back[::-1]: j = int(b[j]); path.append(j)
    return gaussian_filter1d(o[path[::-1]], 3, mode='nearest')


def lanes_of(q, paint, taken=None):
    """[(points, on a bridge, along the road or against it, number from the right)]. `taken`: no second lane at these points, nor on short stretches beside them."""
    k = np.arange(0, len(q['w']), int(STEP / roads.DS)); k = np.r_[k, len(q['w']) - 1] if k[-1] != len(q['w']) - 1 else k
    le, re = (gaussian_filter1d(q[e][k].astype(float), 4, mode='nearest') for e in ('le', 're')); nr = roads.frame(q['w'])[1][k]; out = []
    if q['one']: re = (re[None] + .015 * STEP * np.abs(np.arange(len(k))[:, None] - np.arange(len(k)))).min(1) # where another road joins, the lane stays where it was
    w = re - le; edge = np.clip(w * .25, 1.75, 1.9)
    def add(want, lo, hi, way, num):
        p = q['w'][k] + nr * best_offset(q, k, want, lo, hi, paint)[:, None]; up = q['up'][k].astype(int)
        out.append((p, up, way, num) if way > 0 else (p[::-1], up[::-1], way, num))
    if not q['one']: add(np.minimum(re * .5, 2.6), 0, re, 1, 0); add(np.maximum(le * .5, -2.6), le, 0, -1, 0); return out, None
    if np.median(w) < 6.4: add((le + re) / 2, le, re, 1, 0); return out, None
    # two lanes, where they fit and a line is painted between them
    o0 = best_offset(q, k, re - edge, le, re, paint); o1 = np.minimum(best_offset(q, k, o0 - 3.4, le, o0 - APART + 1.1, paint), o0 - APART); mid = q['w'][k] + nr * ((o0 + o1) / 2)[:, None]
    fits = (o1 > le + 1) & ~shapely.contains_xy(HATCHED, q['w'][k] + nr * o1[:, None]); line = (np.where(q['up'][k], paint[1].query(mid)[0], paint[0].query(mid)[0]) < .8) & ~shapely.contains_xy(HATCHED, mid); both = fits & (uniform_filter1d(line.astype(float), 25, mode='nearest') > .4)
    n = int(100 / STEP); both = binary_opening(np.pad(binary_closing(np.pad(both, n, mode='edge'), np.ones(n))[n:-n], n, mode='edge'), np.ones(int(30 / STEP)))[n:-n]
    for way in (1, -1): # two lanes that nearly reach the end of the road go on to the end
        b, f = both[::way], fits[::way]; e = int(b.argmax())
        if b[e] and e * STEP < 70 and f[:e].all(): b[:e] = True
    right = both.copy()
    if taken is not None:
        both &= ~taken; runs = np.split(np.arange(len(both)), np.nonzero(np.diff(both))[0] + 1)
        for g in runs:
            if both[g[0]] and len(g) * STEP < 350 and (g[0] and taken[g[0] - 1] or g[-1] + 1 < len(both) and taken[g[-1] + 1]): both[g] = False
    if taken is not None and both.sum() * STEP < 350: right = both # a slip road: its lane is in the middle
    one = gaussian_filter1d(np.where(right, o0, best_offset(q, k, (le + re) / 2, le, re, paint)), 5, mode='nearest')
    for o in (one, o1): out.append((q['w'][k] + nr * o[:, None], q['up'][k].astype(int), 1, len(out)))
    return out, both


def curve(a, ta, b, tb):
    d = np.hypot(*(b - a)); t = np.linspace(0, 1, max(4, int(d / 1.) + 2))[:, None]; m = d * 1.1
    p = (2 * t ** 3 - 3 * t ** 2 + 1) * a + (t ** 3 - 2 * t ** 2 + t) * m * ta + (-2 * t ** 3 + 3 * t ** 2) * b + (t ** 3 - t ** 2) * m * tb
    return at(p, np.linspace(0, length(p)[-1], max(3, int(round(length(p)[-1] / STEP)) + 1)))


def network(r):
    paint = painted(r); Q = r['Q']; P = r['P']; lanes = []; key = lambda p: tuple(np.round(p * 5).astype(int))
    def lay(qi, taken=None):
        q = Q[qi]; made, both = lanes_of(q, paint, taken)
        for p, up, way, num in made:
            ok = (np.abs(p) < EDGE).all(1); ok = ok & both if num else ok; runs = np.split(np.arange(len(p)), np.nonzero(np.diff(ok))[0] + 1)
            for k in runs:
                if ok[k[0]] and len(k) > 4: lanes.append(dict(q=qi, p=p[k], up=up[k], way=way, num=num, cls=q['cl'], n=q['n'], start=k[0] == 0, end=k[-1] == len(p) - 1, k=(k[0], k[-1]), n_=len(p), cut={}))
    for qi in range(len(Q)): lay(qi)
    # beside a junction the strip of a ramp also covers a part of the main road: no second lane there, and none that meets oncoming cars
    size = lambda l: Q[l['q']]['s'][-1]; narrow = {}
    for l in [l for l in lanes if l['num']]:
        m = [m for m in lanes if m['q'] != l['q']]; d, j = cKDTree(np.concatenate([q['p'] for q in m])).query(l['p']); way = np.concatenate([heading(q['p']) for q in m])[j]; same = (way * heading(l['p'])).sum(-1)
        level = np.concatenate([q['up'] for q in m])[j] == l['up']; big = np.concatenate([np.full(len(q['p']), size(q) > size(l)) for q in m])[j]
        beside = (d < 2.2) & (same > .9) & level & big; meets = (d < 2.4) & (same < -.9) & level
        if beside.sum() * STEP > 10 or meets.any(): narrow.setdefault(l['q'], np.zeros(l['n_'], bool))[l['k'][0]:l['k'][1] + 1] |= maximum_filter1d(((beside if beside.sum() * STEP > 10 else False) | meets).astype(int), 3) > 0
    lanes[:] = [l for l in lanes if l['q'] not in narrow]
    for qi, taken in sorted(narrow.items()): lay(qi, taken)
    # junctions: end points of map pieces that several roads share
    node = defaultdict(set)
    for qi, q in enumerate(Q):
        for i, f in q['c']:
            for e in (0, -1): node[key(P[i]['g'][e])].add(qi)
    places = {n: np.array(n) / 5 for n, s in node.items() if len(s) > 1}
    curves = []
    for n, x in places.items():
        come, go = [], []
        for li, l in enumerate(lanes):
            if l['q'] not in node[n]: continue
            d = np.hypot(*(l['p'] - x).T); i = int(d.argmin()); L = length(l['p'])
            if d[i] > 9: continue
            s, t = L[i], heading(l['p']); arms = min(11., L[-1] * .4)
            if s > 5 or (l['start'] and s > 2): come.append((li, max(0., s - arms), t, s))
            if L[-1] - s > 5: go.append((li, min(L[-1], s + arms), t, s))
        lanes_here = lambda side, q: 1 + max(lanes[o]['num'] for o, *_ in side if lanes[o]['q'] == q)
        for a, sa, ta, ma in come:
            for b, sb, tb, mb in go:
                A, B = lanes[a], lanes[b]
                if A['q'] == B['q']: continue
                La, Lb = length(A['p']), length(B['p']); u = ta[int(np.abs(La - sa).argmin())]; v = tb[int(np.abs(Lb - sb).argmin())]; turn = np.degrees(np.arctan2(-(u[0] * v[1] - u[1] * v[0]), u @ v))  # left is positive
                if abs(turn) > 125: continue
                left, right = turn > 25, turn < -25; ca, cb = lanes_here(come, A['q']), lanes_here(go, B['q'])
                if left and A['num'] != ca - 1 or right and A['num'] != 0: continue
                if left and B['num'] != cb - 1 or right and B['num'] != 0: continue
                ends = bool(A['end'] and La[-1] - ma < 12); begins = bool(B['start'] and mb < 12)
                joins = ends and Q[B['q']]['one'] and any(lanes[o]['num'] == B['num'] and size(lanes[o]) > 1.5 * size(A) and to[int(np.abs(length(lanes[o]['p']) - so).argmin())] @ v > .97 for o, so, to, _ in come if o != a)
                if joins and not left: # a slip road onto a road that goes on: into its right lane
                    if B['num']: continue
                elif not left and not right and A['num'] != B['num'] and not (ends and B['num'] == cb - 1 < A['num'] or begins and A['num'] == ca - 1 < B['num']): continue
                pa, pb = at(A['p'], sa), at(B['p'], sb)
                if (pb - pa) @ u < 1 or (pb - pa) @ v < 1: continue
                curves.append(dict(a=a, sa=sa, b=b, sb=sb, turn=turn, ends=ends or begins))
    # where the second lane begins or ends between junctions, cars change into the first one
    for b, B in enumerate(lanes):
        if not B['num']: continue
        for a, A in enumerate(lanes):
            if A['q'] != B['q'] or A['num']: continue
            for i, out_ in ((B['k'][0], True), (B['k'][1], False)):
                j = i - A['k'][0]; n = int(40 / STEP) * (-1 if out_ else 1); La, Lb = length(A['p']), length(B['p'])
                if not 3 < j + n < len(La) - 3 or not 3 < j < len(La) - 3 or np.abs(A['p'][j]).max() > EDGE - 20: continue
                if any(c['b'] == b and c['sb'] < 20 if out_ else c['a'] == b and c['sa'] > Lb[-1] - 20 for c in curves): continue # it already leads on into another road
                end = (b, 0. if out_ else Lb[-1]); on = (a, La[j + n]); (x, sx), (y, sy) = (on, end) if out_ else (end, on)
                curves.append(dict(a=x, sa=sx, b=y, sb=sy, turn=0., ends=True))
    # cut the lanes where curves leave or join
    def cut(l, s):
        L = length(lanes[l]['p'])[-1]; s = 0. if s < 3 else L if s > L - 3 else s
        for c in lanes[l]['cut']:
            if abs(c - s) < 3: return c
        lanes[l]['cut'][s] = 1; return s
    for c in curves: c['sa'] = cut(c['a'], c['sa']); c['sb'] = cut(c['b'], c['sb'])
    seg = []; first, last = {}, {}
    for li, l in enumerate(lanes):
        L = length(l['p']); cuts = sorted({0., L[-1], *l['cut']}); prev = None
        for s0, s1 in zip(cuts, cuts[1:]):
            m = max(2, int(round((s1 - s0) / STEP)) + 1); s = np.linspace(s0, s1, m); i = len(seg)
            seg.append(dict(p=at(l['p'], s), up=(np.interp(s, L, l['up']) > .5).astype(int), next=[], rank=2 if l['cls'] != 'link' and L[-1] > 150 else 1, lane=li)); first[li, s0] = i; last[li, s1] = i
            if prev is not None: seg[prev]['next'].append(i)
            prev = i
    for c in curves:
        if (c['a'], c['sa']) not in last or (c['b'], c['sb']) not in first: continue
        A, B = seg[last[c['a'], c['sa']]], seg[first[c['b'], c['sb']]]; i = len(seg); ta, tb = heading(A['p'])[-1], heading(B['p'])[0]
        p = curve(A['p'][-1], ta, B['p'][0], tb); h = heading(p); bend = np.abs(h[:-1, 0] * h[1:, 1] - h[:-1, 1] * h[1:, 0]) / np.hypot(*np.diff(p, axis=0).T)
        if bend.max() > 1 / TIGHT or shapely.contains_xy(HATCHED, p).any(): continue
        flat = abs(c['turn']) <= 25; seg.append(dict(p=p, up=None, next=[first[c['b'], c['sb']]], rank=min(A['rank'], B['rank']) if flat and c['ends'] else 0, lane=-1)); n = len(p); seg[i]['up'] = np.where(np.arange(n) < n / 2, A['up'][-1], B['up'][0]); A['next'].append(i)
    return lanes, prune(seg)


def prune(seg):
    """Keeps what leads somewhere: pieces that end inside the district without a next one would make cars vanish in view."""
    keep = set(range(len(seg))); rim = lambda p: np.abs(p).max() > EDGE - 12
    while True:
        fed = {n for i in keep for n in seg[i]['next']}; bad = {i for i in keep if not [n for n in seg[i]['next'] if n in keep] and not rim(seg[i]['p'][-1]) or i not in fed and not rim(seg[i]['p'][0])}
        if not bad: break
        keep -= bad
    num = {i: k for k, i in enumerate(sorted(keep))}
    return [seg[i] | dict(next=[num[n] for n in seg[i]['next'] if n in num]) for i in sorted(keep)]


def levels(seg, world):
    """Decides for every point whether it lies on a bridge or on the ground below: whatever continues the road on both sides without a step."""
    num = lambda s: np.frombuffer(base64.b64decode(s), np.int16).astype(float) / 100; road = json.load(open(f'{world}/road3d.json')); H = num(json.load(open(f'{world}/terrain.json'))[0]).reshape(1001, 1001)
    fine = num(road['fine']['y']).reshape(-1, 81, 81); tile = {tuple(t): i for i, t in enumerate(road['fine']['tiles'])}; look = lambda a, x, z: float(map_coordinates(a, [[z], [x]], order=1, mode='nearest')[0])
    def ground(x, z): t = int((x + 1000) // 40), int((z + 1000) // 40); return look(fine[tile[t]], (x + 1000) % 40 * 2, (z + 1000) % 40 * 2) if t in tile else look(H, (x + 1000) / 2, (z + 1000) / 2)
    decks = [(shapely.Polygon(np.array(d['line']).reshape(-1, 2) / 100), num(d['y']).reshape(d['h'], d['w']), d['i'], d['j']) for d in road['decks']]
    where = [(i, k) for i, s in enumerate(seg) for k in range(len(s['p']))]; no = {w: n for n, w in enumerate(where)}; low = np.empty(len(where)); high = np.full(len(where), np.nan)
    for n, (i, k) in enumerate(where):
        x, z = seg[i]['p'][k]; low[n] = ground(x, z)
        for g, y, a, b in decks:
            if shapely.contains_xy(g, x, z): high[n] = look(y, (x + 1000) / 2 - a, (z + 1000) / 2 - b); break
    both = high - low > 1; links = [(no[i, k], no[i, k + 1]) for i, s in enumerate(seg) for k in range(len(s['p']) - 1)] + [(no[i, len(s['p']) - 1], no[n, 0]) for i, s in enumerate(seg) for n in s['next']]
    inner = np.array([l for l in links if both[l[0]] and both[l[1]]]).reshape(-1, 2); _, part = connected_components(coo_matrix((np.ones(len(inner)), inner.T), shape=(len(where),) * 2), directed=False); vote = np.zeros(part.max() + 1)
    for a, b in links:
        if both[a] == both[b]: continue
        a, b = (a, b) if both[a] else (b, a); y = high[b] if np.isfinite(high[b]) else low[b]; vote[part[a]] += abs(y - low[a]) - abs(y - high[a])
    up = np.where(both, vote[part] > 0, np.isfinite(high)); new = [up[no[i, 0]:no[i, 0] + len(s['p'])].astype(int) for i, s in enumerate(seg)]; print('level changed at', sum(int((a != s['up']).sum()) for a, s in zip(new, seg)), 'of', len(where), 'points')
    for s, u in zip(seg, new): s['up'] = u


def conflicts(seg):
    """[a, from, to, b, from, to]: metres along two pieces between which their cars would touch."""
    out = []; lines = [shapely.LineString(s['p']) for s in seg]; near = lambda v, w: maximum_filter1d(v.astype(int), w) > 0; tree = shapely.STRtree(lines); dense = [at(s['p'], np.arange(0, length(s['p'])[-1] + .25, .5)) for s in seg]; after = [set(s['next']) for s in seg]
    level = [np.interp(np.arange(0, length(s['p'])[-1] + .25, .5), length(s['p']), s['up']) > .5 for s in seg]; high, low = [near(v, 17) for v in level], [near(~v, 17) for v in level]; feeds = defaultdict(set) # where a bridge begins, both count for 4 m
    for i, s in enumerate(seg):
        for n in s['next']: feeds[n].add(i)
    for a in range(len(seg)):
        for b in tree.query(lines[a], 'dwithin', NEAR):
            if b <= a or b in after[a] or a in after[b] or feeds[a] & feeds[b]: continue
            d, j = cKDTree(dense[b]).query(dense[a]); hit = (d < NEAR) & (high[a] & high[b][j] | low[a] & low[b][j])
            if not hit.any(): continue
            e, i = cKDTree(dense[a]).query(dense[b]); back = (e < NEAR) & (high[b] & high[a][i] | low[b] & low[a][i]); ka, kb = np.nonzero(hit)[0] / 2, np.nonzero(back)[0] / 2
            if len(kb): out.append([a, ka[0], ka[-1], int(b), kb[0], kb[-1]])
    return out


def signals(r, seg):
    """For each piece the traffic lights that count for it: [metres along, number of the light]. Cars stop at the painted line, if there is one."""
    bars = []
    for up, p in r['F']:
        p = np.asarray(p); e = np.roll(p, -1, 0) - p; n = np.hypot(*e.T); i = int(n.argmax())
        if 1.6 < n[i] < 14 and shapely.Polygon(p).area / n[i] < .75: bars.append((p.mean(0), e[i] / n[i], int(up)))
    C = np.array([b[0] for b in bars]); found = defaultdict(list)
    for li, (x, z, yaw, up, side) in enumerate(r['lights']):
        u = -np.array([np.sin(yaw), np.cos(yaw)]); right = np.array([-u[1], u[0]])
        for i, s in enumerate(seg):
            v = np.array([x, z]) - s['p']; along, off = v @ u, v @ right * side; t = heading(s['p']); k = int(np.abs(along).argmin())
            if abs(along[k]) > 1.6 or not .3 < off[k] < 9.5 or t[k] @ u < .92: continue
            pos = length(s['p'])[k]; near = [b for b, c in zip(bars, C) if np.hypot(*(c - s['p'][k])) < 16 and abs(b[1] @ t[k]) < .35 and abs((c - s['p'][k]) @ np.array([-t[k][1], t[k][0]])) < 2.6 and -14 < (c - s['p'][k]) @ t[k] < 5]
            stop = pos + (min(near, key=lambda b: abs((b[0] - s['p'][k]) @ t[k]))[0] - s['p'][k]) @ t[k] if near else pos
            found[i].append([float(stop), li, bool(near)])
    # one stop per piece and place; a line that lies before the start of the piece belongs to the piece before
    out = [[] for _ in seg]; feeds = defaultdict(list)
    for i, s in enumerate(seg):
        for n in s['next']: feeds[n].append(i)
    def put(i, s, li, depth=0):
        if s < 0 and feeds[i] and depth < 4:
            for f in feeds[i]: put(f, length(seg[f]['p'])[-1] + s, li, depth + 1)
        elif not any(abs(s - q[0]) < 9 for q in out[i]): out[i].append([max(0., s), li])
    for i, f in found.items():
        for s, li, _ in sorted(f, key=lambda q: not q[2]): put(i, s, li)
    return out


def limits(file, seg):
    """Speed limits in km/h along each piece: [[metres along, limit], ...]. Limits for certain hours are left out; 50 where the map has none."""
    at_, way, top = [], [], []
    for t in pq.read_table(file, columns=['subtype', 'class', 'speed_limits', 'geometry']).to_pylist():
        if t['subtype'] != 'road' or t['class'] not in ('motorway', 'trunk', 'primary', 'secondary', 'tertiary'): continue
        g = np.array(roads.geom(t['geometry']).coords)[:, :2]; L = length(g); s = np.arange(0, L[-1], 4.); q = at(g, s); v = np.zeros(len(s))
        for x in t['speed_limits'] or []:
            if x['max_speed'] and not any((x['when'] or {}).values()): a, b = x['between'] or (0, 1); v[(s >= a * L[-1]) & (s <= b * L[-1])] = x['max_speed']['value']
        if len(q) > 1: at_.append(q[v > 0]); way.append(heading(q)[v > 0]); top.append(v[v > 0])
    at_, way, top = map(np.concatenate, (at_, way, top)); tree = cKDTree(at_); out = []
    for s in seg:
        d, j = tree.query(s['p'], 12); j = np.minimum(j, len(top) - 1); fits = (d < 14) & (np.abs((way[j] * heading(s['p'])[:, None]).sum(-1)) > .85)
        v = np.where(fits.any(1), top[j[np.arange(len(j)), fits.argmax(1)]], 50); L = length(s['p']); runs = [[0, v[0]]]
        for k in range(1, len(v)):
            if v[k] != runs[-1][1]: runs.append([L[k], v[k]])
        while len(runs) > 1: # a short stretch takes over the limit beside it
            n = [(runs[i + 1][0] if i + 1 < len(runs) else L[-1]) - q[0] for i, q in enumerate(runs)]; i = int(np.argmin(n))
            if n[i] > 40: break
            if i: runs.pop(i)
            else: runs[1][0] = 0; runs.pop(0)
            runs = [q for i, q in enumerate(runs) if not i or q[1] != runs[i - 1][1]]
        out.append([[round(float(a), 1), int(b)] for a, b in runs])
    return out


def main():
    r = pickle.load(open(sys.argv[1], 'rb')); lanes, seg = network(r); levels(seg, sys.argv[3]); C = conflicts(seg); V = limits(sys.argv[2], seg); fast = lambda i, a: [v for m, v in V[i] if m <= a][-1] > 60 # a light beside a fast road belongs to its slip road
    S = [[q for q in s if not fast(i, q[0])] for i, s in enumerate(signals(r, seg))]; cm = lambda p: np.round(np.asarray(p) * 100).astype(int).ravel().tolist()
    json.dump(dict(pieces=[dict(p=cm(s['p']), up=s['up'].tolist() if s['up'].any() else 0, next=s['next'], rank=s['rank'], limit=V[i], stops=[[round(a, 1), l] for a, l in sorted(S[i])]) for i, s in enumerate(seg)],
                   crossings=[[a, round(b, 1), round(c, 1), d, round(e, 1), round(f, 1)] for a, b, c, d, e, f in C]), open(f'{sys.argv[3]}/lanes.json', 'w'), separators=(',', ':'))
    total = sum(length(s['p'])[-1] for s in seg); print(len(lanes), 'lanes', len(seg), 'pieces', round(total), 'm', len(C), 'crossings', sum(map(len, S)), 'stops; lights used', len({l for s in S for _, l in s}), 'of', len(r['lights']))


if __name__ == '__main__': main()
