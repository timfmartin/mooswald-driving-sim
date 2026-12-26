"""Small U-Net (JAX, processor only) that marks windows, shutters, balconies and things in the way on facade pictures.

train: python3 facade_net.py train <patches.npy> <weights.npz> <minutes> [weights to continue from]
"""
import sys, time, functools
import numpy as np, jax, jax.numpy as jnp

CH = (20, 40, 80, 112); K = 5
def init(key):
    P, k = {}, [key]
    def conv(name, a, b, s=3): k[0], q = jax.random.split(k[0]); P[name] = jax.random.normal(q, (s, s, a, b)) * (2 / (s * s * a)) ** .5; P[name + 'b'] = jnp.zeros(b); P[name + 'g'] = jnp.ones(b)
    a = 4
    for i, c in enumerate(CH): conv(f'd{i}a', a, c); conv(f'd{i}b', c, c); a = c
    for i in (2, 1, 0): conv(f'u{i}a', a + CH[i], CH[i]); conv(f'u{i}b', CH[i], CH[i]); a = CH[i]
    conv('out', a, K, 1); return P
def cv(P, n, x, act=True):
    y = jax.lax.conv_general_dilated(x, P[n], (1, 1), 'SAME', dimension_numbers=('NHWC', 'HWIO', 'NHWC'))
    if act:
        g = y.reshape(*y.shape[:3], 4, -1); g = (g - g.mean((1, 2, 4), keepdims=True)) / jnp.sqrt(g.var((1, 2, 4), keepdims=True) + 1e-4); y = jax.nn.relu(g.reshape(y.shape) * P[n + 'g'] + P[n + 'b'])
    else: y = y + P[n + 'b']
    return y
pool = lambda x: jax.lax.reduce_window(x, -jnp.inf, jax.lax.max, (1, 2, 2, 1), (1, 2, 2, 1), 'VALID')
up = lambda x: jnp.repeat(jnp.repeat(x, 2, 1), 2, 2)
def net(P, x):
    x = x.astype(jnp.float32) / 128 - 1; S = []
    for i in range(4):
        if i: x = pool(x)
        x = cv(P, f'd{i}b', cv(P, f'd{i}a', x)); S.append(x)
    for i in (2, 1, 0): x = cv(P, f'u{i}b', cv(P, f'u{i}a', jnp.concatenate([up(x), S[i]], -1)))
    return cv(P, 'out', x, False)
W = jnp.array([1., 1.6, 2.2, 1.1, 1.5])
def loss(P, x, y):
    l = net(P, x); m = (y < 255); gap = y == 5; t = jnp.where(m & ~gap, y, 0).astype(jnp.int32); lp = jax.nn.log_softmax(l); ce = -jnp.take_along_axis(lp, t[..., None], -1)[..., 0]; w = W[t] * m * (1 + 2.5 * gap); return (ce * w).sum() / w.sum()

def many(a):
    import cv2; cv2.setNumThreads(1); import facade_synth as Y
    seed, n, f = a; P = np.load(f); rs = np.random.RandomState(seed); r = [Y.sample(rs, P) for _ in range(n)]; return np.stack([q[0] for q in r]), np.stack([q[1] for q in r])

def train(patches, out, minutes, start=None):
    import optax; from multiprocessing import get_context
    t0 = time.time(); ctx = get_context('spawn')
    with ctx.Pool(4) as p: R = p.map(many, [((900 if start else 100) + i, 375, patches) for i in range(40 if start else 28)], chunksize=1)
    X, Y = np.concatenate([r[0] for r in R]), np.concatenate([r[1] for r in R]); print('samples', len(X), round(time.time() - t0), 's', flush=True); vx, vy, X, Y = X[:200], Y[:200], X[200:], Y[200:]
    vy = np.where(vy == 5, 0, vy); P = {k: jnp.array(v) for k, v in np.load(start).items()} if start else init(jax.random.PRNGKey(0)); top = 1.4e-3 if start else 2e-3; steps = 4000; frac = lambda: min(1, (time.time() - t0) / 60 / minutes); opt = optax.inject_hyperparams(optax.adamw)(learning_rate=2e-3, weight_decay=1e-4); O = opt.init(P)
    @jax.jit
    def step(P, O, x, y): l, g = jax.value_and_grad(loss)(P, x, y); u, O = opt.update(g, O, P); return optax.apply_updates(P, u), O, l
    ev = jax.jit(lambda P, x: net(P, x).argmax(-1)); rs = np.random.RandomState(1); avg = 0
    for i in range(steps):
        q = rs.randint(len(X), size=12); x, y = X[q].copy(), Y[q]
        if rs.rand() < .5: x, y = x[:, :, ::-1], y[:, :, ::-1]
        x[..., :3] = np.where(x[..., 3:] > 0, np.clip(x[..., :3] * rs.uniform(.8, 1.15) + rs.uniform(-12, 12), 0, 255), 0).astype(np.uint8); O.hyperparams['learning_rate'] = jnp.float32(top * min(1, (i + 1) / 60) * (.5 + .5 * np.cos(np.pi * frac())) + 1e-5); P, O, l = step(P, O, x, y); avg += (float(l) - avg) * .05
        if i % 100 == 99 or frac() >= 1:
            pr = np.concatenate([np.array(ev(P, vx[k:k + 25])) for k in range(0, 200, 25)]); iou = [((pr == c) & (vy == c)).sum() / max(1, (((pr == c) | (vy == c)) & (vy < 255)).sum()) for c in range(K)]; print(i + 1, round((time.time() - t0) / 60, 1), 'min', 'loss', round(avg, 3), 'overlap', np.round(iou, 2).tolist(), flush=True); np.savez_compressed(out, **{k: np.array(v) for k, v in P.items()})
        if frac() >= 1: break

# ---------- reading real walls ----------
@functools.lru_cache(1)
def weights(f): return {k: jnp.array(v) for k, v in np.load(f).items()}
_run = jax.jit(lambda P, x: jax.nn.softmax(net(P, x)))
def read(f, im, mk):
    """Class probabilities (h, w, 5) for a wall picture at 10 cm per pixel. Large walls are read in overlapping pieces."""
    P = weights(f); h, w = mk.shape; H, W_ = max(h, 128), max(w, 128); pad = np.zeros((H, W_, 4), np.uint8); oy, ox = (H - h) // 2, (W_ - w) // 2; pad[oy:oy + h, ox:ox + w, :3] = np.where(mk[..., None] > 0, im, 0); pad[oy:oy + h, ox:ox + w, 3] = (mk > 0) * 255
    ys, xs = [sorted({min(k, n - 128) for k in range(0, max(1, n - 32), 88)}) for n in (H, W_)]; tiles = [(y, x) for y in ys for x in xs]; X = np.stack([pad[y:y + 128, x:x + 128] for y, x in tiles]); out = np.zeros((H, W_, K), np.float32); ww = np.zeros((H, W_, 1), np.float32); r = np.minimum(np.arange(128) + 1, 128 - np.arange(128)).clip(1, 24) / 24; k2 = (r[:, None] * r[None])[..., None]
    for i in range(0, len(X), 8):  # always eight at a time, so nothing is compiled twice
        q = X[i:i + 8]; n = len(q); q = np.concatenate([q, np.zeros((8 - n, 128, 128, 4), np.uint8)]) if n < 8 else q
        for (y, x), p in zip(tiles[i:i + 8], np.array(_run(P, q))[:n]): out[y:y + 128, x:x + 128] += p * k2; ww[y:y + 128, x:x + 128] += k2
    return (out / ww)[oy:oy + h, ox:ox + w]

if __name__ == '__main__': train(sys.argv[2], sys.argv[3], float(sys.argv[4]), *sys.argv[5:6])
