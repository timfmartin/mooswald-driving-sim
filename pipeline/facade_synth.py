"""Makes artificial aerial facade pictures with known windows, to train the facade reader (facade_net.py).

Python: sample(rs, patches) -> image (128 x 128 x 4: colour and wall mask) and labels at 10 cm per pixel.
Labels: 0 wall, 1 window or door, 2 shutter, 3 something in front of the wall (roof, tree, shed), 4 balcony parapet, 5 narrow strip of wall between
windows (counts as wall, but matters more in training), 255 outside the wall.
"""
import numpy as np, cv2

N = 256  # drawn at 5 cm, halved at the end
def box(im, lb, x0, y0, x1, y1, col, l=None):
    a, b, c, d = [int(round(v)) for v in (x0, y0, x1, y1)]; a, b, c, d = max(a, 0), max(b, 0), min(c, N), min(d, N)
    if c > a and d > b:
        im[b:d, a:c] = col
        if l is not None: lb[b:d, a:c] = l
def noise(rs, k, amp, ch=1): return cv2.resize(rs.randn(k, k, ch).astype(np.float32), (N, N), interpolation=cv2.INTER_CUBIC).reshape(N, N, ch) * amp
def wallpaint(rs):
    r = rs.rand()
    if r < .5: c = np.array([1, 1, 1]) * rs.uniform(205, 250) + rs.uniform(-6, 6, 3)
    elif r < .72: c = np.array([240, 222, 185]) * rs.uniform(.82, 1.04) + rs.uniform(-14, 14, 3)
    elif r < .82: c = np.array([225, 165, 130]) * rs.uniform(.8, 1.1) + rs.uniform(-18, 18, 3)
    elif r < .9: c = np.array([170, 180, 205]) * rs.uniform(.75, 1.15) + rs.uniform(-15, 15, 3)
    elif r < .95: c = np.array([195, 80, 75]) * rs.uniform(.8, 1.1) + rs.uniform(-15, 15, 3)
    else: c = rs.uniform(90, 200) + rs.uniform(-25, 25, 3)
    return c.astype(np.float32)
SHUT = np.array([[110, 60, 55], [70, 50, 45], [60, 70, 100], [60, 90, 75], [150, 175, 205], [205, 205, 205], [150, 70, 65], [120, 120, 125], [95, 125, 165], [170, 140, 110]], np.float32)

def window(rs, im, lb, st, x, y, w, h, wall):
    """x: centre, y: top edge, all in 5 cm pixels."""
    x0, x1, y1 = x - w / 2, x + w / 2, y + h
    if st['trim'] is not None: t = st['trimw']; box(im, lb, x0 - t, y - t, x1 + t, y1 + t, st['trim'])
    u = rs.rand(); closed = st['shut'] is not None and u < st['pclosed']
    if closed: box(im, lb, x0, y, x1, y1, st['shut'] * rs.uniform(.92, 1.08), 2); box(im, lb, x - .5, y, x + .5, y1, st['shut'] * .7)
    else:
        box(im, lb, x0, y, x1, y1, st['frame'], 1); n = max(1, int(round(w / rs.uniform(14, 24)))) if st['sash'] else 1; f = st['fw']; g = st['glass'] * rs.uniform(.6, 1.4) + rs.uniform(-10, 10)
        for i in range(n):
            a = x0 + f + i * (w - f) / n; b = x0 + (i + 1) * (w - f) / n; box(im, lb, a, y + f, b, y1 - f, g + rs.uniform(-12, 12))
            if rs.rand() < .4: box(im, lb, a, y + f, a + (b - a) * rs.uniform(.2, .5), y1 - f, np.clip(g + rs.uniform(30, 110), 0, 235))
            if rs.rand() < .15: box(im, lb, a, y + h * .45, b, y + h * .45 + 1.5, st['frame'])
        if rs.rand() < st['pblind']: box(im, lb, x0, y, x1, y + h * (1 if rs.rand() < .4 else rs.uniform(.15, .8)), st['blind'] * rs.uniform(.92, 1.05))
    d = st['recess']
    if d > 0 and rs.rand() < .9: box(im, lb, x0, y, x1, y + d, wall * st['shade'])
    if st['side']: box(im, lb, *((x0, y, x0 + abs(st['side']), y1) if st['side'] > 0 else (x1 - abs(st['side']), y, x1, y1)), wall * st['shade'])
    if st['sill']: box(im, lb, x0 - 2, y1, x1 + 2, y1 + st['sill'], np.clip(wall * 1.12 + 8, 0, 255) if st['sillb'] else wall * .7); box(im, lb, x0 - 1, y1 + st['sill'], x1 + 1, y1 + st['sill'] + rs.uniform(0, 3), wall * .72)
    if st['shut'] is not None and not closed and w < 40:
        sw = w * st['shw']
        for s in (-1, 1):
            if rs.rand() < .06: continue
            a = x + s * (w / 2 + sw / 2 + st['gap']); c = st['shut'] * rs.uniform(.92, 1.08); box(im, lb, a - sw / 2, y - 1, a + sw / 2, y1 + 1, c, 2)
            if st['slats']:
                for q in np.arange(y + 2, y1 - 1, 3): box(im, lb, a - sw / 2 + 1, q, a + sw / 2 - 1, q + 1, c * .82)
            box(im, lb, a - sw / 2, y1 + 1, a + sw / 2, y1 + 3, wall * .8)

def cover(im, lb, m, patch, l=3, keep=False):
    m = m[..., None]; im[:] = im * (1 - m) + patch * m
    if not keep: lb[m[..., 0] > .5] = l

def sample(rs, patches):
    wall = wallpaint(rs); im = np.empty((N, N, 3), np.float32); im[:] = wall; im += noise(rs, 5, 4) + noise(rs, 60, rs.uniform(0, 5)); lb = np.zeros((N, N), np.uint8); mk = np.ones((N, N), np.uint8); pat = lambda: patches[rs.randint(len(patches))].astype(np.float32) * rs.uniform(.75, 1.2)
    y0 = rs.randint(-60, 50) if rs.rand() < .8 else rs.randint(-200, 0); left, right = (rs.randint(-80, 60), N - rs.randint(-80, 60)); fl = rs.uniform(50, 62); H = int(rs.randint(1, 5) * fl + rs.uniform(5, 30)); gable = rs.rand() < .38
    if rs.rand() < .12: c = wallpaint(rs); q = int(y0 + rs.uniform(.3, .8) * H); im[max(0, q):] = c; wall2 = c  # another colour below
    if rs.rand() < .08:  # planks
        for x in range(0, N, rs.randint(5, 14)): im[:, x:x + 1] *= .75
    base = rs.uniform(20, 75); st = dict(frame=np.array([238, 238, 236.]) * rs.uniform(.85, 1.05) if rs.rand() < .72 else np.array([95, 65, 50.]) * rs.uniform(.7, 1.5) if rs.rand() < .5 else np.array([70, 74, 80.]), fw=rs.uniform(1.2, 3), sash=rs.rand() < .8, glass=np.array([base, base * 1.05, base * 1.15]) if rs.rand() < .75 else np.array([110, 125, 145.]) * rs.uniform(.7, 1.25), pblind=rs.choice([0, .1, .4, .8]), blind=np.array([1, 1, .97]) * rs.uniform(150, 245) if rs.rand() < .85 else np.array([130, 95, 70.]), recess=rs.uniform(0, 4) * (rs.rand() < .7), shade=rs.uniform(.45, .8), side=rs.choice([0, 0, 1]) * rs.uniform(1, 3) * rs.choice([-1, 1]), sill=rs.uniform(1, 3) * (rs.rand() < .75), sillb=rs.rand() < .7,
              trim=np.clip(wall * rs.uniform(.75, 1.25) + rs.uniform(-15, 15, 3), 0, 255) if rs.rand() < .25 else None, trimw=rs.uniform(1.5, 4), shut=None, shw=rs.uniform(.38, .56), gap=rs.uniform(-.5, 1.5), slats=rs.rand() < .7, pclosed=rs.choice([0, .05, .25]))
    if rs.rand() < .52:
        for _ in range(20):  # shutters stand out from the wall at least a little
            st['shut'] = SHUT[rs.randint(len(SHUT))] * rs.uniform(.75, 1.25) + rs.uniform(-18, 18, 3) if rs.rand() < .75 else rs.uniform(50, 215) + rs.uniform(-45, 45, 3)
            if np.abs(st['shut'] - wall).max() > 32: break
    ww, wh = rs.uniform(11, 34), rs.uniform(18, 31); pitch = ww * (2.15 if st['shut'] is not None else 1) + rs.uniform(10, 60); x0 = left + rs.uniform(12, 45); cols = [x + rs.uniform(-5, 5) for x in np.arange(x0 + pitch / 2, right - ww * .8, pitch)]; kinds = [rs.choice(['n', 'n', 'n', 'n', 'p', 's', 'f', 'b', '0']) for _ in cols]
    top = y0 + (rs.uniform(12, 30) if not gable else rs.uniform(30, 70)); r = 0
    while top + r * fl < N:
        y = top + r * fl
        for x, k in zip(cols, kinds):
            if rs.rand() < .07 or k == '0': continue
            if gable and abs(x - (left + right) / 2) > (y - y0) * 1.1 + 5: continue
            if k == 's': window(rs, im, lb, dict(st, shut=None), x, y + rs.uniform(0, 5), ww * .55, wh * rs.uniform(.5, .9), wall)
            elif k == 'f': window(rs, im, lb, st, x, y, ww * rs.uniform(.9, 1.3), 42, wall); [box(im, lb, x - ww * .7, q, x + ww * .7, q + .8, (90, 90, 90)) for q in range(int(y) + 22, int(y) + 42, 4)] if rs.rand() < .5 else None
            elif k == 'b':
                bw = rs.uniform(50, 100); d = wall * rs.uniform(.35, .9); box(im, lb, x - bw / 2, y - 6, x + bw / 2, y + 40, d); window(rs, im, lb, dict(st, shut=None), x + rs.uniform(-12, 12), y, rs.uniform(25, 45), 40, wall); p = np.array([wallpaint(rs), [150, 165, 170], [235, 235, 232], [110, 75, 60]][rs.randint(4)], np.float32); box(im, lb, x - bw / 2, y + rs.uniform(16, 24), x + bw / 2, y + 44, p, 4)
                if rs.rand() < .5: [box(im, lb, q, y + 22, q + 1, y + 43, p * .7) for q in np.arange(x - bw / 2, x + bw / 2, rs.uniform(3, 12))]
            elif k == 'p':  # two or three windows close together
                n, w1, g = rs.randint(2, 4), rs.uniform(11, 24), rs.uniform(3, 11)
                for i in range(n): window(rs, im, lb, dict(st, shut=None), x + (i - (n - 1) / 2) * (w1 + g), y, w1, wh, wall)
            else: window(rs, im, lb, st, x, y, ww * rs.uniform(.97, 1.03), wh, wall)
        r += 1
    if rs.rand() < .3:  # front door with canopy
        x = rs.uniform(20, N - 20); y = rs.uniform(90, 220); box(im, lb, x - 11, y, x + 11, y + 42, np.array([[90, 60, 45], [225, 225, 222], [60, 65, 72], [120, 40, 40]][rs.randint(4)]) * rs.uniform(.8, 1.2), 1); m = np.zeros((N, N), np.float32); cv2.fillConvexPoly(m, np.int32([[x - 18, y - 2], [x + 18, y - 2], [x + 24 + rs.randint(-14, 14), y + 14], [x - 24 + rs.randint(-14, 14), y + 14]]), 1.); cover(im, lb, m, pat())
    for _ in range(rs.choice([0, 0, 1, 2])): x = rs.uniform(0, N); box(im, lb, x, 0, x + rs.uniform(1, 2.6), N, wall * rs.uniform(.35, .8)); 
    if rs.rand() < .35:  # cast shadow with a straight or leafy edge
        m = np.zeros((N, N), np.float32); p = rs.randint(-60, N + 60, (rs.randint(3, 6), 2)); cv2.fillPoly(m, [cv2.convexHull(p.astype(np.int32))], 1.)
        if rs.rand() < .4: m *= (noise(rs, 40, 1)[..., 0] + noise(rs, 12, 1)[..., 0] > -.3)
        m = cv2.GaussianBlur(m, (0, 0), rs.uniform(1, 4))[..., None]; im *= 1 - m * (1 - np.array([.5, .56, .68]) * rs.uniform(.8, 1.3))
    # outline: eaves or gable, with the roof edge in the picture
    yy, xx = np.mgrid[0:N, 0:N].astype(np.float32); cx = (left + right) / 2; edge = y0 + (np.abs(xx - cx) * rs.uniform(.55, 1.2) if gable else 0) + 0 * xx; mk[(yy < edge) | (xx < left) | (xx >= right)] = 0; d = rs.uniform(0, 26) if rs.rand() < .8 else 0
    if d > 1: cover(im, lb, ((yy >= edge - 1) & (yy < edge + d)).astype(np.float32), pat()); g = (yy >= edge + d) & (yy < edge + d + rs.uniform(1, 5)); im[g] *= rs.uniform(.3, .8)
    # neighbours' roofs, sheds
    for _ in range(rs.choice([0, 0, 1, 1, 2])):
        h = rs.uniform(60, 210) if rs.rand() < .85 else rs.uniform(200, 330); m = np.zeros((N, N), np.float32); a = rs.uniform(-60, N); b = a + rs.uniform(50, 240); s = rs.uniform(-70, 70); p = [[a + s, N - h], [b + s, N - h + rs.uniform(-30, 30)], [b, N + 9], [a, N + 9]] if rs.rand() < .7 else [[(a + b) / 2, N - h], [b, N - h * .3], [b, N + 9], [a, N + 9], [a, N - h * .3]]
        cv2.fillPoly(m, [np.int32(p)], 1.); cover(im, lb, m, pat())
        if rs.rand() < .6: q = np.int32(p[:2]); cv2.line(im, tuple(map(int, q[0])), tuple(map(int, q[1])), tuple(map(float, rs.choice([40., 235.]) * np.ones(3))), rs.randint(1, 4))
    if rs.rand() < .42:  # trees and hedges
        c = np.array([[80, 95, 50], [120, 115, 60], [150, 120, 50], [60, 70, 45], [110, 90, 75]][rs.randint(5)], np.float32); t = c * (1 + noise(rs, 70, .28) + noise(rs, 25, .2)); m = np.zeros((N, N), np.float32)
        for _ in range(rs.randint(1, 4)): cv2.ellipse(m, (int(rs.uniform(0, N)), int(rs.uniform(N * .4, N * 1.1))), (int(rs.uniform(12, 70)), int(rs.uniform(12, 80))), 0, 0, 360, 1., -1)
        dens = rs.uniform(-.9, .4); m *= (noise(rs, 45, .8)[..., 0] + noise(rs, 12, .6)[..., 0] > dens); cover(im, lb, m, t, keep=dens > 0)
    if rs.rand() < .22:  # bare branches: the wall behind them still counts
        for _ in range(rs.randint(8, 50)): x, y = rs.uniform(0, N), rs.uniform(60, N); a = rs.uniform(-2.6, -.5); l = rs.uniform(20, 90); cv2.line(im, (int(x), int(y)), (int(x + np.cos(a) * l), int(y + np.sin(a) * l)), tuple(map(float, np.array([120, 105, 90.]) * rs.uniform(.5, 1.3))), 1)
    # camera: blur, over-sharpening, noise, compression, light
    im = cv2.GaussianBlur(im, (0, 0), sigmaX=rs.uniform(.8, 2.4), sigmaY=rs.uniform(.8, 3.2)); im = cv2.resize(np.clip(im, 0, 255), (N // 2, N // 2), interpolation=cv2.INTER_AREA)
    k = rs.uniform(0, 2.2); im += (im - cv2.GaussianBlur(im, (0, 0), rs.uniform(.8, 1.6))) * k; g = rs.uniform(.62, 1.1); im = im * g * (np.array([.93, .98, 1.1]) if g < .9 and rs.rand() < .7 else 1 + rs.uniform(-.04, .04, 3)); im = (im - 128) * rs.uniform(.85, 1.3) + 128 + rs.uniform(-8, 22); im += cv2.GaussianBlur(rs.randn(N // 2, N // 2, 3).astype(np.float32), (0, 0), rs.uniform(.4, 1)) * rs.uniform(0, 14)
    im = np.clip(im, 0, 255).astype(np.uint8)
    if rs.rand() < .7: im = cv2.imdecode(cv2.imencode('.jpg', im, [1, int(rs.randint(45, 92))])[1], 1)
    lb = lb[::2, ::2]; mk = mk[::2, ::2]; w = ((lb == 1) | (lb == 2)).astype(np.uint8); near = cv2.morphologyEx(w, cv2.MORPH_CLOSE, np.ones((1, 9), np.uint8)) | cv2.morphologyEx(w, cv2.MORPH_CLOSE, np.ones((9, 1), np.uint8)); lb = np.where((lb == 0) & (near > 0), 5, lb).astype(np.uint8); im[mk == 0] = 0; lb = lb.copy(); lb[mk == 0] = 255
    if rs.rand() < .5: im, lb, mk = im[:, ::-1], lb[:, ::-1], mk[:, ::-1]
    return np.dstack([im, mk * 255]), lb
