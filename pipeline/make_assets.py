"""Packs tree models and makes tileable surface textures.

Usage: python3 make_assets.py <raw.json from trees/bake.cjs> <ez-tree package folder> <public folder>
Surface textures hold the normal in red/green and brightness in blue, so one image does two jobs.
"""
import sys, json, base64
import numpy as np
from PIL import Image
RAW, EZ, OUT = sys.argv[1:4]
rs = np.random.RandomState(7)
b = lambda a: base64.b64encode(a.tobytes()).decode()

# ---------- trees ----------
def pack(p, n, u, i, scale):
    p = p * scale; q = float(abs(p).max()) / 32000
    used, inv = np.unique(i, return_inverse=True)
    uv = u[used] - np.floor(u[used].min(0))
    uq = float(max(uv.max(), 1)) / 65535
    return dict(q=q, uq=uq, p=b(np.round(p[used] / q).astype('<i2')), n=b(np.round(n[used] * 127).astype('i1')), u=b(np.round(np.clip(uv, 0, None) / uq).astype('<u2')), i=b(inv.astype('<u2' if len(used) < 65536 else '<u4')), wide=int(len(used) >= 65536), t=len(i) // 3)
trees = []
for t in json.load(open(RAW)):
    g = {}
    for k in 'bl':
        d = lambda x, ty, w: np.frombuffer(base64.b64decode(t[k][x]), ty).reshape(-1, w)
        g[k] = d('p', '<f4', 3).astype(float), d('n', '<f4', 3).astype(float), d('u', '<f4', 2).astype(float), d('i', '<u4', 3)
    top = max(g['b'][0][:, 1].max(), g['l'][0][:, 1].max()); s = 1 / top
    crown = float(np.percentile(np.hypot(g['l'][0][:, 0], g['l'][0][:, 2]), 92) * s)
    P, N, U, I = g['l']
    # leaf normals point away from the crown centre: soft, full-looking light
    c = np.array([0, P[:, 1].mean() * .85, 0]); Nn = P - c; Nn /= np.linalg.norm(Nn, axis=1, keepdims=True) + 1e-9; Nn = Nn * .8 + N * .3; Nn /= np.linalg.norm(Nn, axis=1, keepdims=True) + 1e-9
    quads = I.reshape(-1, 6); pick = rs.permutation(len(quads))[:max(150, len(quads) // 5)]; P1 = P.copy()
    for f in quads[pick]:
        v = np.unique(f); m = P[v].mean(0); P1[v] = m + (P[v] - m) * 2.0
    BP, BN, BU, BI = g['b']; e = np.stack([np.linalg.norm(BP[BI[:, a]] - BP[BI[:, (a + 1) % 3]], axis=1) for a in range(3)], 1).min(1); thick = BI[e >= np.quantile(e, .78)]
    trees.append(dict(name=t['name'], leaf=t['leaf'], bark=t['bark'], crown=round(crown, 3), lod=[dict(b=pack(BP, BN, BU, BI.ravel(), s), l=pack(P, Nn, U, I.ravel(), s)), dict(b=pack(BP, BN, BU, thick.ravel(), s), l=pack(P1, Nn, U, quads[pick].ravel(), s))]))
    print(t['name'], 'crown', round(crown, 2), 'triangles', [l['b']['t'] + l['l']['t'] for l in trees[-1]['lod']])
json.dump(trees, open(f'{OUT}/world/trees3d.json', 'w'), separators=(',', ':'))
for n in ('ash', 'aspen', 'oak', 'pine'): 
    im = Image.open(f'{EZ}/src/lib/assets/leaves/{n}_color.png').convert('RGBA').resize((512, 512), Image.LANCZOS); a = np.array(im)
    if n == 'aspen': a[..., :3] = np.clip(a[..., :3] * [.52, .9, .85], 0, 255); im = Image.fromarray(a)  # summer green instead of autumn yellow
    print(n, 'leaf colour', a[a[..., 3] > 128][:, :3].mean(0).round()); im.save(f'{OUT}/tex/leaf_{n}.webp', quality=88)
for n in ('oak', 'birch', 'pine'):
    for k in ('color', 'normal'): Image.open(f'{EZ}/src/lib/assets/bark/{n}_{k}_1k.jpg').convert('RGB').resize((512, 512), Image.LANCZOS).save(f'{OUT}/tex/bark_{n}_{k}.jpg', quality=85)
g = Image.open(f'{EZ}/src/app/public/grass.jpg').convert('RGB'); print('grass', g.size, np.array(g).mean((0, 1)).round()); g.resize((1024, 1024), Image.LANCZOS).save(f'{OUT}/tex/grass.jpg', quality=86)

# ---------- surfaces ----------
def noise(n, lo, hi, seed):  # tileable band-limited noise, features between lo and hi cycles
    r = np.random.RandomState(seed); f = np.fft.fftfreq(n) * n; k = np.hypot(*np.meshgrid(f, f)); s = np.fft.fft2(r.randn(n, n)) * ((k >= lo) & (k <= hi)) / np.maximum(k, 1) ** .5
    a = np.fft.ifft2(s).real; return a / a.std()
def save(name, h, lum, strength):  # h in texels
    gx = (np.roll(h, -1, 1) - np.roll(h, 1, 1)) * strength; gy = (np.roll(h, -1, 0) - np.roll(h, 1, 0)) * strength; l = np.sqrt(gx ** 2 + gy ** 2 + 1)
    Image.fromarray(np.clip(np.dstack([128 - gx / l * 127, 128 - gy / l * 127, lum * 255]), 0, 255).astype(np.uint8)).save(f'{OUT}/tex/{name}.jpg', quality=90, subsampling=0)
n = 1024; yy, xx = np.mgrid[0:n, 0:n]
stone = noise(n, 90, 260, 1); grit = noise(n, 200, 500, 2); big = noise(n, 1, 6, 3); mid = noise(n, 8, 40, 4)
crack = np.exp(-(noise(n, 1, 9, 5) / .018) ** 2) * (noise(n, 1, 4, 6) > .55)
save('asphalt', np.clip(stone, -1, 2) * .7 + grit * .3 - crack * 2.5, np.clip(.5 + .1 * np.clip(stone, -1.5, 2.5) + .05 * grit + .05 * big + .03 * mid - .3 * crack, 0, 1), .55)
def bond(cols, rows, gap, shift, seed, bevel):  # stone courses: distance to joint and a random value per stone
    r = np.random.RandomState(seed); v = yy / n * rows; row = np.floor(v).astype(int); u = xx / n * cols + row * shift; col = np.floor(u).astype(int) % cols
    fx = np.minimum(u % 1, 1 - u % 1) * n / cols; fy = np.minimum(v % 1, 1 - v % 1) * n / rows; d = np.minimum(fx, fy)
    return np.clip((d - gap) / bevel, 0, 1), r.rand(rows, cols)[row % rows, col]
e, v = bond(8, 8, 2.2, .5, 7, 5); save('slabs', e * 3.2 + grit * .22 + (v - .5) * e * 1.2, np.clip(.24 + e * (.3 + (v - .5) * .12 + .045 * mid + .03 * grit + .03 * big), 0, 1), .5)
e, v = bond(8, 16, 2.2, .5, 8, 5); save('pavers', e * 3.5 + grit * .25 + (v - .5) * e * 2, np.clip(.2 + e * (.32 + (v - .5) * .2 + .04 * mid + .03 * grit), 0, 1), .5)
n = 512; yy, xx = np.mgrid[0:n, 0:n]; f1, f2, f3 = noise(n, 40, 120, 11), noise(n, 110, 250, 12), noise(n, 1, 8, 13)
save('plaster', f1 * .55 + f2 * .4, np.clip(.52 + .02 * f1 + .02 * f2 + .035 * f3, 0, 1), .5)
cols, rows = 5, 3; u = xx / n * cols; row = np.floor(yy / n * rows).astype(int); w = (yy / n * rows) % 1; c = np.floor(u).astype(int) % cols; f = u % 1
wave = np.where(f < .62, np.clip(np.sin(f / .62 * np.pi), 0, 1) ** .8, .12 + .1 * np.cos((f - .62) / .38 * np.pi * 2)); step = np.clip((1 - w) * 12, 0, 1)
val = np.random.RandomState(14).rand(rows, cols)[row % rows, c]; h = wave * 15 + (w * 9) * step
save('tiles', h + f1 * .3, np.clip(.36 + wave * .2 + (val - .5) * .16 + .03 * f1 + .03 * f3 - .28 * (1 - step) - .1 * np.exp(-((f - .62) / .05) ** 2), 0, 1), .5)
