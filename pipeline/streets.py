"""Street layout measured in the 20 cm aerial photo: paved width, pavements, parking lanes and the planted beds between parked cars."""
import numpy as np, cv2, shapely, zlib
# Streets with marked parking lanes on both sides, checked by eye in the photo: name -> (kerb to kerb, pavement, parking lane) in metres. None are entered yet.
LANES = {}

def strips(l, photo, height, U):
    """Cross-sections every metre along a street: colour and height above ground at the offsets U (left is negative)."""
    t = np.arange(1, l.length - 1, 1.); a = shapely.get_coordinates(shapely.line_interpolate_point(l, t)); b = shapely.get_coordinates(shapely.line_interpolate_point(l, t + .5)); d = b - a; d /= np.linalg.norm(d, axis=1, keepdims=True) + 1e-9
    w = a[:, None] + U[None, :, None] * np.stack([-d[:, 1], d[:, 0]], 1)[:, None]; f = lambda im, s: cv2.remap(im, ((w[..., 0] + 1000) * s).astype(np.float32), ((w[..., 1] + 1000) * s).astype(np.float32), cv2.INTER_LINEAR)
    return f(photo, 5).astype(np.float32), f(height.astype(np.float32), 1), w

def layout(segs, photo, height, log=print):
    """For each street of segs: (kerb to kerb, width of the pavement, width of the parking lane)."""
    U = np.arange(-9, 9.01, .2); by = {}
    for i, (l, w, name, c) in enumerate(segs): by.setdefault((name, c) if name else i, []).append(i)
    out = [None] * len(segs)
    for name in LANES: by[(name, 'long')] = [i for i, q in enumerate(segs) if q[2] == name and q[0].length > 200]; by[(name, 'residential')] = [i for i, q in enumerate(segs) if q[2] == name and q[0].length <= 200]
    for key, ids in by.items():
        if not ids: continue
        l, w, name, c = segs[ids[0]]; got = (w, 1.85, 0.)
        if name in LANES and l.length <= 200: got = LANES[name]  # long blocks are measured like any other street
        elif c in ('residential', 'living_street', 'unclassified'):
            C = [strips(segs[i][0], photo, height, U)[:2] for i in ids if segs[i][0].length > 8]; T = None
            if C:
                rgb, h = np.concatenate([q[0] for q in C]), np.concatenate([q[1] for q in C]); m = rgb.mean(2); g = (2 * rgb[..., 1] - rgb[..., 0] - rgb[..., 2]) / (m * 3 + 1); known = (m > 62) & (h < 1.9); paved = known & (g < .035) & (rgb[..., 0] - rgb[..., 2] < 42); n = known.sum(0); f = paved.sum(0) / np.maximum(n, 1); mid = len(U) // 2; lo = hi = mid
                while hi < len(U) - 1 and (f[hi + 1] > .55 or n[hi + 1] < 12): hi += 1
                while lo > 0 and (f[lo - 1] > .55 or n[lo - 1] < 12): lo -= 1
                if n[mid - 5:mid + 6].mean() > 15 and f[mid - 5:mid + 6].mean() > .6: T = float(np.clip(U[hi] - U[lo] + .2, 4.4, 10.5))
            if T is not None and abs(w - 6) < .1 or T is not None and c != 'residential': p = float(np.clip((T - 4.2) * .3, .35, 1.9)); got = (round(T - 2 * p, 1), round(p, 2), 0.)
            elif T is None and w <= 6: got = (5.4, 1.3, 0.)
        for i in ids: out[i] = got
    r = np.array([o[:2] for (q, o) in zip(segs, out) if q[3] == 'residential']); log(f'streets {len(segs)}: residential kerb to kerb {np.percentile(r[:, 0], [10, 50, 90]).round(1)}, pavement {np.percentile(r[:, 1], [10, 50, 90]).round(2)}'); return out

def beds(segs, lay, trees, junction):
    """Planted beds in the parking lanes, one at each real street tree standing there: (x, z, direction, half length, half width)."""
    out = []
    for (l, _, name, c), (w, p, k) in zip(segs, lay):
        if not k: continue
        for x, z in trees:
            q = shapely.Point(x, z); d = l.distance(q)
            if not w / 2 - k - .5 < d < w / 2 + .8 or junction(x, z, l) < 9: continue
            t = l.project(q); a, b = l.interpolate(t), l.interpolate(t + .5); u = np.array([b.x - a.x, b.y - a.y]) * 2; n = np.array([-u[1], u[0]]); n = n * np.sign(n @ [x - a.x, z - a.y]); o = np.array([a.x, a.y]) + n * (w / 2 - k / 2 + .05)
            if all(np.hypot(o[0] - e[0], o[1] - e[1]) > 5.5 for e in out): out.append((float(o[0]), float(o[1]), float(np.arctan2(u[1], u[0])), 1.15 + .5 * (zlib.crc32(b'%d' % int(x * 7)) % 100) / 100, k / 2 - .12))
    return out
