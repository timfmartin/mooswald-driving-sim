"""Colour and visibility helpers for reading the aerial facade pictures of the city model: wall paint, sun and shade, hidden places."""
import numpy as np, cv2
import city_model as C
UP = np.array([0, 1, 0.])
lab = lambda im: cv2.cvtColor(np.asarray(im, np.float32) / 255, cv2.COLOR_RGB2LAB)
rgb = lambda c: np.clip(cv2.cvtColor(np.float32(c).reshape(1, 1, 3), cv2.COLOR_LAB2RGB)[0, 0] * 255, 0, 255)
dist = lambda a, b: np.linalg.norm((np.asarray(a) - b) * [.7, 1, 1], axis=-1)

def wall_colour(L, mk, roofs):
    """Most common colour that is not greenery, deep shadow or roof: (Lab colour, share of the wall, roughness)."""
    p = L[mk > 0]
    if len(p) < 150: return None, 0., 9.
    hp = np.abs(L[..., 0] - cv2.GaussianBlur(L[..., 0], (0, 0), 3)); rough = cv2.GaussianBlur(hp, (0, 0), 4)[mk > 0]
    w = np.ones(len(p)); w[(p[:, 1] < -5) & (p[:, 2] > 5)] = .05; w[p[:, 0] < 32] = .15; w *= .5 + p[:, 0] / 100; w /= 1 + (rough / 2.2) ** 3
    for r in roofs: w[dist(p, r) < 11] *= .07
    if len(p) > 9000: k = len(p) // 6000 + 1; p, w, rough = p[::k], w[::k], rough[::k]
    b = np.floor((p + [0, 128, 128]) / [5, 5, 5]).astype(int); H = np.zeros((22, 54, 54), np.float32); np.add.at(H, tuple(np.clip(b, 0, [21, 53, 53]).T), w)
    for ax in range(3): H = (H * 2 + np.roll(H, 1, ax) + np.roll(H, -1, ax)) / 4
    c = (np.array(np.unravel_index(H.argmax(), H.shape)) + .5) * 5 - [0, 128, 128]
    for _ in range(4):
        d = dist(p, c) < 9
        if d.sum() < 20: break
        c = p[d].mean(0)
    d = dist(p, c) < 12
    return c, float(d.mean()), float(np.median(rough[d])) if d.any() else 9.

def hidden(S, o, U, n, w, h, step=.2, pitch=48):
    """Parts of a wall that neighbours or trees hid from the slanted aerial camera. S: surface heights (1 m, origin at -1300). Row 0 is the top."""
    us, vs = (np.arange(int(w / step) + 1) + .5) * step, (np.arange(int(h / step) + 1) + .5) * step; P = o[None, None] + us[None, :, None] * U + vs[:, None, None] * UP; m = np.zeros(P.shape[:2], bool); t = np.tan(np.radians(pitch)); f = np.array([n[0], 0, n[2]]); f /= np.linalg.norm(f)
    for d in np.arange(1.8, 40, .8):
        q = P + f * d; m |= S[np.clip((q[..., 2] + 1300).astype(int), 0, 2599), np.clip((q[..., 0] + 1300).astype(int), 0, 2599)] > q[..., 1] + d * t + .4
    k = 7 if m.shape[1] > 12 else 3
    return cv2.medianBlur(cv2.copyMakeBorder(m.astype(np.uint8), k, k, k, k, cv2.BORDER_REPLICATE), k)[k:-k, k:-k][::-1] > 0

linear = lambda c: np.where(np.asarray(c) / 255. <= .04045, np.asarray(c) / 255. / 12.92, ((np.asarray(c) / 255. + .055) / 1.055) ** 2.4)
srgb = lambda c: np.clip(np.where(np.asarray(c) <= .0031308, np.asarray(c) * 12.92, 1.055 * np.maximum(c, 1e-9) ** (1 / 2.4) - .055), 0, 1) * 255

def albedo(c, n, T):
    """Paint colour (sRGB) of a Lab reading on a wall facing n. White paint reflects about 82 %."""
    a = np.degrees(np.arctan2(n[0], -n[2])) % 360 / 15; i = int(a) % 24; f = a - int(a); ref = T[i] * (1 - f) + T[(i + 1) % 24] * f
    return srgb(np.minimum(linear(rgb(c)) / ref * .82, .88))

def paintable(c, upper=False):
    """Whether a corrected Lab colour can be wall paint; roof tiles, solar panels and deep shade are not."""
    L, a, b = c; ch = np.hypot(a, b)
    if upper and L > 24 and ch < 16: return True  # slate or metal on dormers
    if ch > 34 and L > 42 and a > 0: return True  # strong red or orange paint
    return L > 60 and not (a > 9 and b < 7 and L < 74) and not (b < -11 and L < 68) and not (L < 66 and a > 12)

def outline(b, w, ix, base):
    import shapely
    r = [np.stack([q @ w['U'] - w['u0'], q[:, 1] - base - w['v0']], 1) for q in C.rings(b['tri'][ix])]; g = shapely.Polygon(r[0], [k for k in r[1:] if len(k) > 2]); return g if g.is_valid else shapely.make_valid(g).buffer(.001)
