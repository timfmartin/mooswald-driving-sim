"""Turns the raw geodata into the small files the game loads (public/world).

Usage: python3 build_world.py <geo folder> <folder with city.pkl, readings.pkl, fit.pkl> <output folder>
World space: x = east, z = south, y = height, in metres, centred on the 2 x 2 km tile.
"""
import sys, re, glob, json, zlib, base64, pickle
from concurrent.futures import ProcessPoolExecutor
import numpy as np
from PIL import Image, ImageDraw
from scipy import ndimage as ndi
from scipy.spatial import cKDTree
import cv2
import pyarrow.parquet as pq
import shapely, shapely.affinity
from pyproj import Transformer
import houses, roads as net, streets

Image.MAX_IMAGE_PIXELS = None
GEO, WORK, OUT = sys.argv[1:4]
E0, N0, Y0, HALF = 412000, 5319000, 240.0, 1000
Q = 28  # building vertices: 1/28 m
TILES = [(e, n) for e in (411, 412) for n in (5318, 5319)]

def save(name, *arrays):
    """Binary data as base64 in JSON: every web host serves that, unlike raw .bin files."""
    json.dump([base64.b64encode(b''.join(a.tobytes() for a in arrays)).decode()], open(f'{OUT}/{name}.json', 'w'))

# ---------- rasters (row 0 = north, 1 m cells, 2000 x 2000) ----------
def dgm(t):
    f = glob.glob(f'{GEO}/dgm/*/*/dgm1_32_{t[0]}_{t[1]}_1_bw_*.xyz')[0]
    a = np.array(open(f).read().split(), dtype=np.float64).reshape(-1, 3)
    g = np.zeros((1000, 1000), np.float32)
    g[(t[1] * 1000 + 1000 - a[:, 1]).astype(int), (a[:, 0] - t[0] * 1000).astype(int)] = a[:, 2]
    return g
def dom(t): return np.array(Image.open(glob.glob(f'{GEO}/dom/x/*/dom1_32_{t[0]}_{t[1]}_1_bw_*.tif')[0]))
def dop(t):
    im = Image.open(glob.glob(f'{GEO}/dop/x/*/dop20rgb_32_{t[0]}_{t[1]}_1_bw_*.tif')[0]).convert('RGB')
    return np.array(im)  # 0.2 m
def mosaic(parts):
    d = dict(zip(TILES, parts))
    return np.vstack([np.hstack([d[411, n], d[412, n]]) for n in (5319, 5318)])

def parse(f):
    t = open(f, encoding='utf-8').read(); out = []
    for b in re.findall(r'<core:cityObjectMember>.*?</core:cityObjectMember>', t, re.S):
        bid = re.search(r'<bldg:Building gml:id="([^"]+)"', b)
        if not bid: continue
        fn = re.search(r'<bldg:function>\d+_(\d+)<', b)
        polys = []
        for kind, body in re.findall(r'<bldg:(Roof|Wall|Ground)Surface\b(.*?)</bldg:\1Surface>', b, re.S):
            for p in re.findall(r'<gml:Polygon.*?</gml:Polygon>', body, re.S):
                rings = [np.array(r.split(), float).reshape(-1, 3)[:-1] for r in re.findall(r'<gml:posList[^>]*>([^<]*)<', p)]
                rings = [r for r in rings if len(r) > 2]
                if rings: polys.append((kind, rings))
        out.append((bid[1], int(fn[1]) if fn else 0, polys))
    return out

def main():
    with ProcessPoolExecutor(4) as ex:
        fh, fs, fp = ex.map(dgm, TILES), ex.map(dom, TILES), ex.map(dop, TILES)
        fb = ex.map(parse, sorted(glob.glob(f'{GEO}/lod2/LoD2_32_411_5318*/*/*.gml')))
        ground, surf, full = mosaic(fh), mosaic(fs), mosaic(fp)
        blds = {b[0]: b for part in fb for b in part}
    photo = cv2.resize(full, (4000, 4000), interpolation=cv2.INTER_AREA); photo1 = cv2.resize(full, (2000, 2000), interpolation=cv2.INTER_AREA).astype(np.float32)
    world = lambda e, n: (e - E0, -(n - N0))
    px = lambda x, z, s=1.0: ((np.asarray(x) + HALF) * s, (np.asarray(z) + HALF) * s)

    # ---------- streets read from the photo, and the terrain that goes with them (roads.py) ----------
    keep = f'{WORK}/streets.pkl'  # with 'keep' as a further argument the streets of the last run are used again
    if 'keep' in sys.argv: st = pickle.load(open(keep, 'rb'))
    else: st = net.build(GEO, full, ground, surf); pickle.dump(st, open(keep, 'wb'))
    nd = st['nd']; save('terrain', np.round((st['H'] - Y0) * 100).astype('<i2')); net.export(st, f'{OUT}/road3d.json')

    # ---------- streets, water, pitches (Overture / OpenStreetMap) ----------
    tr = Transformer.from_crs(4326, 25832, always_xy=True)
    def geom(b): return shapely.transform(shapely.from_wkb(b), lambda c: np.stack(world(*tr.transform(c[:, 0], c[:, 1])), 1))
    lines = lambda g: [g] if g.geom_type == 'LineString' else [q for q in getattr(g, 'geoms', []) if q.geom_type == 'LineString']
    box = shapely.box(-1000, -1000, 1000, 1000)
    W = dict(service=3.4, unknown=3, track=3, pedestrian=4, cycleway=2.6, path=2, footway=2, steps=2)
    path_g, water_g, yard_g, rails = [], [], [], []; ways = net.ways(f'{GEO}/ov_segment.parquet')
    for t in pq.read_table(f'{GEO}/ov_segment.parquet').to_pylist():
        g = geom(t['geometry']).intersection(box)
        if g.is_empty: continue
        lv = [q['value'] for q in (t['level_rules'] or [])]
        if t['subtype'] == 'rail':
            if t['class'] == 'tram': rails += [np.round(np.array(l.coords)[:, :2].ravel(), 1).tolist() for l in lines(g)]
            continue
        if t['subtype'] != 'road' or (lv and min(lv) < 0): continue
        if t['class'] not in net.W0: path_g.append(g.buffer(W.get(t['class'], 3) / 2))
    for t in pq.read_table(f'{GEO}/ov_water.parquet').to_pylist():
        g = geom(t['geometry']).intersection(box)
        if g.is_empty or t['subtype'] == 'physical': continue
        water_g.append(g if 'Polygon' in g.geom_type else g.buffer(5 if t['subtype'] == 'river' else 1.1))
    def draw(im, g, fill, s):
        d = ImageDraw.Draw(im)
        for q in getattr(shapely.unary_union(g), 'geoms', [shapely.unary_union(g)]):
            if q.geom_type != 'Polygon': continue
            d.polygon([tuple((np.array(c[:2]) + HALF) * s) for c in q.exterior.coords], fill=fill)
            for i in q.interiors: d.polygon([tuple((np.array(c[:2]) + HALF) * s) for c in i.coords], fill=0)
    def sdf(g, soft=1.6):  # signed distance, 0.25 m raster -> 4096 texture, +-4 m
        n = 8192; s = n / 2000; im = Image.new('L', (n, n)); draw(im, g, 255, s); a = np.array(im) > 127
        dt = lambda m: cv2.distanceTransform(m.astype(np.uint8), cv2.DIST_L2, cv2.DIST_MASK_PRECISE)
        d = dt(~a) - dt(a)
        d = d.reshape(4096, 2, 4096, 2).mean((1, 3)) / s
        d = cv2.GaussianBlur(d.astype(np.float32), (0, 0), soft)  # steadier kerbs, softly rounded corners
        return np.clip(np.round(128 + d * 32), 0, 255).astype(np.uint8), d
    def sdf_exact(g, soft=.8):  # for kerbs: distances to the outline itself, without the steps of a raster
        g = shapely.unary_union(g); r8, d = sdf([g], .5); shapely.prepare(g); j, i = np.nonzero(np.abs(d) < 4.4); x, z = (i + .5) / 2.048 - HALF, (j + .5) / 2.048 - HALF
        P = [np.asarray(q.coords) for q in shapely.get_parts(shapely.boundary(g))]; seg = np.concatenate([np.stack([q[:-1], q[1:]], 1) for q in P]); L = np.linalg.norm(seg[:, 1] - seg[:, 0], axis=1)
        n = np.maximum(1, np.ceil(L / .6)).astype(int); k = np.repeat(np.arange(len(seg)), n); t = (np.arange(n.sum()) - np.repeat(np.cumsum(n) - n, n) + .5) / n[k]; mid = seg[k, 0] + (seg[k, 1] - seg[k, 0]) * t[:, None]  # dense points on the outline find the nearest edge quickly
        near = cKDTree(mid).query(np.stack([x, z], 1), k=3, workers=4)[1]; best = np.full(len(x), 9.)
        for q in near.T: A, D = seg[k[q], 0], seg[k[q], 1] - seg[k[q], 0]; u = np.clip(((x - A[:, 0]) * D[:, 0] + (z - A[:, 1]) * D[:, 1]) / np.maximum((D ** 2).sum(1), 1e-9), 0, 1); best = np.minimum(best, np.hypot(x - A[:, 0] - D[:, 0] * u, z - A[:, 1] - D[:, 1] * u))
        sign = np.sign(d[j, i]); close = np.abs(d[j, i]) < .6; sign[close] = np.where(shapely.contains_xy(g, x[close], z[close]), -1, 1); d[j, i] = best * sign; d = cv2.GaussianBlur(d, (0, 0), soft); return np.clip(np.round(128 + d * 32), 0, 255).astype(np.uint8), d
    a1 = cv2.medianBlur(np.clip(photo1, 0, 255).astype(np.uint8), 5).astype(np.float32); exg = (2 * a1[..., 1] - a1[..., 0] - a1[..., 2]) / (a1.sum(2) + 1); veg = ndi.gaussian_filter(exg, 1.2) > .035
    lay0 = streets.layout(ways, full, surf - ground, log=lambda *_: 0); segs0 = [(l, o[0], n, c) for (l, _, n, c), o in zip(ways, lay0)]  # for the houses: every street as it is in the map
    segs = [(l, o[0], n, c) for (l, _, n, c), o in zip(st['segs'], st['lay'])]; lay = list(st['lay']); roads = [dict(n=n, c=c, w=w, v=o[1], k=o[2], p=np.round(np.array(l.simplify(.15).coords)[:, :2].ravel(), 1).tolist()) for (l, w, n, c), o in zip(segs, lay)]
    for q in st['Q']:  # the big roads, as wide as measured; on a bridge: u = 1
        nr = net.frame(q['w'])[1]; mid = q['w'] + nr * ((q['le'] + q['re']) / 2)[:, None]; cut = np.r_[0, np.nonzero(np.diff(q['up'].astype(int)))[0] + 1, len(mid)]
        for a, b in zip(cut, cut[1:]):
            for l in lines(shapely.LineString(mid[a:b + 1]).intersection(box)) if b - a > 4 else []:
                l = l.simplify(.05); w = round(float(np.median((q['re'] - q['le'])[a:b])), 1); v = round(float(np.median(np.r_[q['vl'][a:b], q['vr'][a:b]])), 2); up = bool(q['up'][a]); roads.append(dict(n=q['n'], c=q['cl'], w=w, v=v, k=0, one=int(q['one']), u=int(up), p=np.round(np.array(l.coords)[:, :2].ravel(), 1).tolist()))
                if not up: segs.append((l, w, q['n'], q['cl'])); lay.append((w, v, 0.))
    # ---------- buildings (houses.py decides shapes, colours, windows and doors) ----------
    at = lambda im, p, s=2.048: im[int(np.clip((p[1] + HALF) * s, 0, im.shape[0] - 1)), int(np.clip((p[0] + HALF) * s, 0, im.shape[1] - 1))]
    city, readings, fit = (pickle.load(open(f'{WORK}/{n}.pkl', 'rb')) for n in ('city', 'readings', 'fit'))
    H_, gates = houses.assemble(city, readings, blds, fit, segs0, photo); span = shapely.unary_union(st['D']).buffer(4); onroad = st['road'].buffer(.1); shapely.prepare(onroad); H_ = [h for h in H_ if not any(h.flat.intersects(a) and h.flat.intersection(a).area > .5 * h.flat.area for a in (span, onroad))]  # road bridges are built from roads.py
    foot = Image.new('L', (4000, 4000)); fd = ImageDraw.Draw(foot); B, P, V, W_, doors = [], [], [], [], []; clip = lambda c: [int(v) for v in np.clip(np.round(c), 0, 255)]
    for h in H_:
        for g in getattr(h.flat, 'geoms', [h.flat]):
            if g.geom_type == 'Polygon': X, Z = px(*np.array(g.exterior.coords)[:, :2].T, 2); fd.polygon(list(zip(X, Z)), fill=255)
        sh = clip(h.style['sh']) if h.style.get('sh') is not None else [90, 74, 60]; B += [round((h.base - Y0) * Q), h.cls | (zlib.crc32(h.id[-11:].encode()) & 127) << 8, sh[0] | sh[1] << 8, sh[2]]; nb = len(B) // 4 - 1
        for p in h.polys:
            if h.cls == 3 and not p['roof']: continue  # roofs on posts have no walls
            r, g, b = clip(p['col'])
            for i, R in enumerate(p['rings']): P += [len(R), int(p['roof']) | (i > 0) << 1, nb, len(p['wins']) if i == 0 else 0, r | g << 8, b]; V.append(R - [0, Y0, 0])
            for a in p['wins']: W_ += [round(a['u'] * 100), round(a['v'] * 100), round(a['w'] * 100), round(a['h'] * 100), a['kind'] | (zlib.crc32(b'%d%d' % (len(W_), nb)) & 127) << 8]
    for p, u, h, j, wide in gates:  # a paved path or driveway leads from the door to the kerb
        l, w, *_ = segs0[j]; o3 = p['U'] * (p['u0'] + u) + p['n'] * (p['rings'][0][0] @ p['n'] + .2); o, nrm = o3[[0, 2]], p['n'][[0, 2]]; q = l.interpolate(l.project(shapely.Point(*(o + nrm * 2)))); q = np.array([q.x, q.y]); run = np.linalg.norm(q - o) - w / 2
        if 1 < run < 16 and np.dot(q - o, nrm) > 0: yard_g.append(shapely.LineString([o, o + nrm * 1.6, q]).buffer(max(.62, wide / 2 - .1), cap_style='flat')); doors.append((o, q))
    V = np.round(np.concatenate(V) * Q); assert abs(V).max() < 32767 and len(B) // 4 < 65535
    save('buildings', np.array(B, np.int64).astype('<i2'), np.array(P, '<u2'), V.astype('<i2'), np.array(W_, '<i2'))
    foot1 = np.array(foot.resize((2000, 2000), Image.BOX)) > 100
    if 'quick' in sys.argv: json.dump(json.load(open(f'{OUT}/meta.json')) | dict(buildings=len(B) // 4, polygons=len(P) // 6, vertices=len(V), windows=len(W_) // 5), open(f'{OUT}/meta.json', 'w')); return  # only the houses, for tests
    # ---------- trees: local height peaks that are green and not a building ----------
    near_b = ndi.binary_dilation(foot1, iterations=1); a = a1
    arena = [(779.9, -487), (845.6, -297), (693.6, -244.2), (627.7, -433.8)]  # corners of src/stadium.ts
    in_arena = lambda x, z: all((c[0] - a[0]) * (z - a[1]) - (c[1] - a[1]) * (x - a[0]) > -3 * 180 for a, c in zip(arena, arena[1:] + arena[:1]))
    up = lambda d: cv2.resize(d.astype(np.float32), (2000, 2000), interpolation=cv2.INTER_AREA)
    ok = (nd > 3) & ~near_b & (ndi.gaussian_filter(exg, 2) > .02)
    sm = ndi.gaussian_filter(np.where(near_b, 0, nd), 1.0)
    pk = np.argwhere((sm == ndi.maximum_filter(sm, size=7)) & ok & (sm > 2.6))
    T = [(x + .5 - HALF, z + .5 - HALF, float(ndi.maximum(nd[max(0,z-1):z+2, max(0,x-1):x+2])), a[z, x]) for z, x in pk]
    names = {}; [names.setdefault(q[2], []).append(q[0]) for q in segs]
    cross = [q for l, w, n, c in segs0 for q in (shapely.Point(l.coords[0]), shapely.Point(l.coords[-1])) if any(m != n and v.distance(q) < .5 for v, _, m, _ in segs0)]; crossings = shapely.unary_union(cross)
    beds = streets.beds(segs, lay, [t[:2] for t in T], lambda x, z, l: crossings.distance(shapely.Point(x, z))); print('planted beds', len(beds))
    for i, t in enumerate(T):  # street trees stand in the middle of their bed
        near = [q for q in beds if np.hypot(t[0] - q[0], t[1] - q[1]) < 1.9]
        if near and not any(u[:2] == near[0][:2] for u in T): T[i] = (near[0][0], near[0][1], *t[2:])
    plots = shapely.unary_union([shapely.affinity.rotate(shapely.box(x - hl, z - hw, x + hl, z + hw), np.degrees(d)) for x, z, d, hl, hw in beds]) if beds else shapely.Polygon()
    main_g, pave_g = [st['road'].difference(plots)], [shapely.unary_union([st['pave'], st['road']]).difference(plots)]
    park = shapely.unary_union([l.buffer(w / 2 + .3, cap_style='flat').difference(l.buffer(w / 2 - o[2], cap_style='flat')) for (l, w, *_), o in zip(segs, lay) if o[2]] or [shapely.Polygon()]).difference(shapely.unary_union([q.buffer(9) for q in cross])); drive_g = [main_g[0].difference(park)]
    town = shapely.unary_union([l.buffer(w / 2 + 5) for l, w, n, c in segs if c not in ('trunk', 'motorway')]).difference(st['rural'].buffer(1.5)); slab = shapely.unary_union([l.buffer(w / 2 + 2.2) for (l, w, n, _), o in zip(segs, lay) if zlib.crc32(n.encode()) % 10 > 6 and not o[2]]).intersection(town)
    (r8, rd), (w8, wd), (d8, _), (v8, vd) = sdf_exact(main_g), sdf(water_g), sdf_exact(drive_g), sdf_exact(pave_g); kind, k2 = Image.new('L', (4096, 4096)), Image.new('L', (4096, 4096)); draw(kind, [town], 90, 2.048); draw(k2, [slab], 255, 2.048); kind = np.maximum(np.array(kind), np.array(k2))  # 0: no kerb, 90: asphalt pavement, 255: slabs
    Image.fromarray(np.dstack([d8, v8, kind])).save(f'{OUT}/street.png', optimize=True)

    (p8, pd), (y8, yd) = sdf(path_g, 1.0), sdf(yard_g, .6)
    Image.fromarray(np.dstack([r8, p8, w8])).save(f'{OUT}/lines.png')
    # direction of the nearest street, so that paving runs along it
    gy, gx2 = np.mgrid[0:1024, 0:1024]; pts = shapely.points((gx2.ravel() + .5) / .512 - HALF, (gy.ravel() + .5) / .512 - HALF)
    parts = [(shapely.LineString([c0, c1]), np.arctan2(c1[1] - c0[1], c1[0] - c0[0]) % np.pi) for l, *_ in segs for c0, c1 in zip(l.simplify(.4).coords, l.simplify(.4).coords[1:])]
    near = shapely.STRtree([q for q, _ in parts]).nearest(pts); ang = np.array([t for _, t in parts])[near].reshape(1024, 1024)
    Image.fromarray(np.round(ang / np.pi * 250).astype(np.uint8)).save(f'{OUT}/dir.png', optimize=True)

    # ---------- ground colour and cover, from the real photo ----------
    a = cv2.medianBlur(cv2.resize(full, (4096, 4096), interpolation=cv2.INTER_AREA), 5).astype(np.float32); R, G, Bl = a[..., 0], a[..., 1], a[..., 2]
    big = lambda m, sg=0: cv2.resize(cv2.GaussianBlur(m.astype(np.float32), (0, 0), sg) if sg else m.astype(np.float32), (4096, 4096), interpolation=cv2.INTER_LINEAR)
    exg4 = cv2.GaussianBlur((2 * G - R - Bl) / (R + G + Bl + 1), (0, 0), 2); foot4 = np.array(foot.resize((4096, 4096))) > 100
    canopy = big((nd > 2.5) & veg & ~foot1, .8); veg4 = np.clip((exg4 - .015) / .045, 0, 1); veg4 = np.maximum(veg4, (canopy > .4) * 1.0)
    def fill(mask, sg, prior):  # colour of the surroundings, for places the photo cannot see
        w = mask.astype(np.float32); return (cv2.GaussianBlur(a * w[..., None], (0, 0), sg) + np.array(prior, np.float32) * .02) / (cv2.GaussianBlur(w, (0, 0), sg)[..., None] + .02)
    open_g = (veg4 > .6) & (canopy < .15) & ~foot4 & (a.mean(2) > 62); lawn = fill(open_g, 14, [94, 110, 70])
    bare = (veg4 < .3) & (canopy < .15) & ~foot4 & (a.mean(2) > 70); stone = fill(bare, 9, [140, 136, 128])
    k = np.clip((a.mean(2) - 60) / 50, 0, 1)[..., None] * (canopy < .15)[..., None] * ~foot4[..., None]  # deep shadow, crowns and roofs take the colour around them
    own = a * k + np.where(veg4[..., None] > .5, lawn, stone) * (1 - k); m = veg4[..., None]
    col = own * (1 - m) + (lawn * .55 + own * .45) * m
    col = Image.fromarray(np.clip(col, 0, 255).astype(np.uint8))
    for r in pq.read_table(f'{GEO}/ov_land_use.parquet').to_pylist():
        g = geom(r['geometry']).intersection(box)
        if g.is_empty or 'Polygon' not in g.geom_type: continue
        sf = r['surface'] or dict(r['source_tags'] or []).get('surface') or ''
        if r['class'] == 'playground': draw(col, [g], (196, 174, 130), 2.048)
    col.save(f'{OUT}/ground.jpg', quality=84)
    near_wall = cv2.distanceTransform((~foot4).astype(np.uint8), cv2.DIST_L2, 5) / 2.048
    shade = np.clip(big(cv2.GaussianBlur(((nd > 3) & veg & ~foot1).astype(np.float32), (0, 0), 2.2)), 0, 1)
    Image.fromarray(np.dstack([veg4 * 255, np.clip(shade * 200 + 55 * np.exp(-near_wall / 1.1), 0, 255), y8]).astype(np.uint8)).save(f'{OUT}/cover.jpg', quality=88, subsampling=0)

    # ---------- roof photos: one overview, and 25 sharp tiles of 400 m at 0.2 m ----------
    import os; os.makedirs(f'{OUT}/photo', exist_ok=True)
    keep = cv2.dilate(np.array(foot.resize((10000, 10000))), np.ones((9, 9), np.uint8)) > 60
    grey = np.array([120, 112, 106], np.uint8); roofs = np.where(keep[..., None], full, grey)
    for j in range(5):
        for i in range(5): Image.fromarray(roofs[j * 2000:j * 2000 + 2000, i * 2000:i * 2000 + 2000]).resize((2048, 2048), Image.BICUBIC).save(f'{OUT}/photo/{i}{j}.jpg', quality=80)
    Image.fromarray(cv2.resize(roofs, (4096, 4096), interpolation=cv2.INTER_AREA)).save(f'{OUT}/roofs.jpg', quality=78)

    # ---------- hedges and fences along front gardens ----------
    F = []; dist_door = shapely.STRtree([shapely.LineString([p, q]) for p, q in doors]); lines_d = [shapely.LineString([p, q]) for p, q in doors]
    for (l, w, name, c), (_, pw, _) in zip(segs, lay):
        if c not in ('residential', 'living_street') or l.length < 25: continue
        for side in (-1, 1):
            off = w / 2 + pw + .3
            for t in np.arange(8, l.length - 8, 1.0):
                p, p2 = l.interpolate(t), l.interpolate(t + .5); u = np.array([p2.x - p.x, p2.y - p.y]) * 2; q = np.array([p.x, p.y]) + np.array([-u[1], u[0]]) * side * off; inn = q + np.array([-u[1], u[0]]) * side * 1.2
                if at(vd, q) < .12 or at(pd, q) < .8 or at(veg4, inn) < .5 or at(near_wall, q) < 1: continue
                pt = shapely.Point(*q); di = dist_door.nearest(pt); dd = lines_d[di].distance(pt)
                if dd < 1.15 or dd > 28: continue
                kind = int(zlib.crc32(b'%d' % di) % 5); F += [round(q[0] * Q), round(q[1] * Q), round(np.arctan2(u[1], u[0]) * 1000), kind]
    save('fences', np.array(F, '<i2'))

    # ---------- trees ----------
    a = a1; T = [t for t in T if not in_arena(t[0], t[1]) and ((at(rd, t) > .3 and at(yd, t) > .2) or min((np.hypot(t[0] - q[0], t[1] - q[1]) for q in beds), default=9) < .1)]
    rd1 = up(rd)
    seen = {(int(t[0] // 4), int(t[1] // 4)) for t in T}
    for r in pq.read_table(f'{GEO}/ov_land.parquet', columns=['class', 'geometry']).to_pylist():
        if r['class'] != 'tree': continue
        g = geom(r['geometry']); k = (int(g.x // 4), int(g.y // 4))
        if not box.contains(g) or any((k[0] + i, k[1] + j) in seen for i in (-1, 0, 1) for j in (-1, 0, 1)): continue
        x, z = int(g.x + HALF), int(g.y + HALF)
        if near_b[z, x] or rd1[z, x] < .2: continue
        T.append((g.x, g.y, max(4.5, min(18, float(nd[z, x]))), a[z, x])); seen.add(k)
    tb = []
    for x, z, h, c in T:
        conifer = c[2] > c[0] * 1.12 and c.mean() < 115 and h > 9
        tb += [round(x * Q), round(z * Q), round(min(h, 36) * 10), int(conifer)]
    save('trees', np.array(tb, '<i2'))

    # ---------- shrubs: lower green peaks in gardens and beside paths ----------
    s1 = ndi.gaussian_filter(np.where(near_b, 0, nd), .6); can = (s1 > .6) & (s1 < 4.6) & (ndi.maximum_filter(sm, size=5) < 5.5) & ~foot1 & (ndi.gaussian_filter(exg, .8) > .028) & (up(vd) > .5) & (up(yd) > .5) & (up(pd) > .5) & (up(wd) > .5); peak = s1 == ndi.maximum_filter(s1, size=3)
    fl = {(int(F[i] / Q), int(F[i + 1] / Q)) for i in range(0, len(F), 4)}; sb = []; rs = np.random.default_rng(5); lowp = np.argwhere(can); lowp = lowp[np.argsort(rs.random(len(lowp)) - peak[can] * 1.)]; free = np.ones((2004, 2004), bool)  # first the peaks, then whatever green is left between them
    for t in T: i, j = int(t[1] + HALF), int(t[0] + HALF); free[i + 1:i + 4, j + 1:j + 4] = False
    for r in rails:  # nothing grows on the tram tracks
        for z, x in np.argwhere(shapely.contains_xy(k := shapely.LineString(np.reshape(r, (-1, 2))).buffer(2.4), *np.meshgrid(*(np.arange(int(a), int(b) + 2) for a, b in ((k.bounds[0], k.bounds[2]), (k.bounds[1], k.bounds[3])))))): free[(int(k.bounds[1]) + z + HALF + 2).clip(0, 2003), (int(k.bounds[0]) + x + HALF + 2).clip(0, 2003)] = False
    for z, x in lowp:
        if not free[z + 2, x + 2]: continue
        X, Z = x + rs.random() - HALF, z + rs.random() - HALF
        if in_arena(X, Z) or any((int(X) + i, int(Z) + j) in fl for i in (-1, 0, 1) for j in (-1, 0, 1)): continue
        free[z + 1:z + 4, x + 1:x + 4] = False; c = a1[z, x]; sb += [round(X * Q), round(Z * Q), round(min(2.9, float(s1[z, x]) * 1.15) * 100), int(np.clip(c[0], 0, 255)) | int(np.clip(c[1], 0, 255)) << 8, int(np.clip(c[2], 0, 255))]
    save('shrubs', np.array(sb, np.int64).astype('<i2')); print('shrubs', len(sb) // 5)

    # ---------- minimap ----------
    mm = np.where(veg[..., None], (167, 196, 132), (222, 217, 205)).astype(np.uint8)
    mm[(nd > 4) & ~near_b & veg] = (126, 166, 104)
    up2 = up
    mm[up2(wd) < .4] = (110, 170, 205); mm[up2(pd) < 0] = (240, 234, 220); mm[foot1] = (168, 142, 122); mm[up2(rd) < .5] = (255, 255, 255)
    Image.fromarray(mm).resize((1500, 1500), Image.LANCZOS).save(f'{OUT}/map.jpg', quality=84)

    json.dump(roads, open(f'{OUT}/roads.json', 'w'), ensure_ascii=False, separators=(',', ':'))
    meta = dict(buildings=len(B) // 4, polygons=len(P) // 6, vertices=len(V), windows=len(W_) // 5, trees=len(tb) // 4, beds=[[round(v, 2) for v in q] for q in beds], q=Q, y0=Y0, rails=rails)
    json.dump(meta, open(f'{OUT}/meta.json', 'w'), separators=(',', ':'))
    print({k: v for k, v in meta.items() if k != 'rails'}, 'roads', len(roads), 'rails', len(rails), 'conifers', sum(tb[3::4]), 'doors', len(doors), 'fence pieces', len(F) // 4)
main()
