"""Silhouette measurements of unit 09 through the contract camera (no Blender).

    python units/09-winter/measure.py [--frames 235 250 279 288] [--module path/to/build.py]

Rasterises the tree meshes with 3x3 samples per pixel at 1920x1080 and
reports, per frame: the projected centre and diameter of the polished ball,
the share of its disc hidden by other geometry (depth tested), and the share
of crown gaps (background seen through the crown inside the silhouette).
Everything is measured on geometry only: no light, material, transparency or
anti-aliasing of a real render.  Needs numpy; ``--png DIR`` writes coverage
masks for local viewing (keep them in build/, never in the repository).
"""
import argparse
import importlib.util
import inspect
import json
import math
import sys
from pathlib import Path

sys.dont_write_bytecode = True
HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]


def load(path):
    spec = importlib.util.spec_from_file_location("winter_measure_%d" % abs(hash(str(path))), path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def call(fn, *args, **kwargs):
    """Pass only the keyword arguments a given version of build.py accepts."""
    params = inspect.signature(fn).parameters
    return fn(*args, **{k: v for k, v in kwargs.items() if k in params})


class Camera:
    def __init__(self, contract, spec, frame, width, height):
        self.x, self.y, self.z, self.shift = contract.pose(frame)
        self.k = spec["camera"]["lens"] / spec["camera"]["sensor"]
        self.aspect = width / height
        self.w, self.h = width, height

    def project(self, np, pts):
        d = pts[:, 1] - self.y
        u = 0.5 - self.shift + (pts[:, 0] - self.x) * self.k / d
        v = 0.5 - (pts[:, 2] - self.z) * self.k * self.aspect / d
        return u * self.w, v * self.h, d

    def ray(self, np, px, py):
        u, v = px / self.w, py / self.h
        return np.stack([(u - 0.5 + self.shift) / self.k, np.ones_like(u),
                         -(v - 0.5) / (self.k * self.aspect)], axis=-1)


def triangles(np, bufs, center, skip=()):
    verts, tris = [], []
    base = 0
    for name, buf in bufs.items():
        if name in skip:
            continue
        v = np.asarray(buf.verts, dtype=np.float64) + np.asarray(center)
        for f in buf.faces:
            for i in range(1, len(f) - 1):
                tris.append((base + f[0], base + f[i], base + f[i + 1]))
        verts.append(v)
        base += len(v)
    return np.concatenate(verts), np.asarray(tris, dtype=np.int64)


def raster(np, cam, verts, tris, box, ss, depth=False):
    """Coverage (and nearest depth) on an ss-supersampled grid inside box."""
    x0, y0, x1, y1 = box
    gw, gh = (x1 - x0) * ss, (y1 - y0) * ss
    cover = np.zeros(gh * gw, dtype=bool)
    zbuf = np.full(gh * gw, np.inf) if depth else None
    px, py, d = cam.project(np, verts)
    ok = (d[tris] > 0.05).all(axis=1)
    tx = (px[tris] - x0) * ss
    ty = (py[tris] - y0) * ss
    tz = 1.0 / d[tris]
    lo_x, hi_x = np.floor(tx.min(1)), np.ceil(tx.max(1))
    lo_y, hi_y = np.floor(ty.min(1)), np.ceil(ty.max(1))
    ok &= (hi_x >= 0) & (lo_x < gw) & (hi_y >= 0) & (lo_y < gh)
    area = (tx[:, 1] - tx[:, 0]) * (ty[:, 2] - ty[:, 0]) - (tx[:, 2] - tx[:, 0]) * (ty[:, 1] - ty[:, 0])
    ok &= np.abs(area) > 1e-12
    size = np.maximum(hi_x - lo_x, hi_y - lo_y)
    for limit in (8, 24, 64, 256, 4096):
        sel = np.nonzero(ok & (size <= limit))[0]
        ok[sel] = False
        if limit == 4096:
            sel = np.concatenate([sel, np.nonzero(ok)[0]])
        n = int(min(limit, max(1, size[sel].max() if len(sel) else 1))) + 1
        oy, ox = np.mgrid[0:n, 0:n]
        ox, oy = ox.ravel(), oy.ravel()
        step = max(1, 4_000_000 // (n * n))
        for c in range(0, len(sel), step):
            idx = sel[c:c + step]
            sx = lo_x[idx, None] + ox[None, :] + 0.5
            sy = lo_y[idx, None] + oy[None, :] + 0.5
            ax, ay = tx[idx, 0, None], ty[idx, 0, None]
            bx, by = tx[idx, 1, None], ty[idx, 1, None]
            cx, cy = tx[idx, 2, None], ty[idx, 2, None]
            w0 = (bx - ax) * (sy - ay) - (by - ay) * (sx - ax)
            w1 = (cx - bx) * (sy - by) - (cy - by) * (sx - bx)
            w2 = (ax - cx) * (sy - cy) - (ay - cy) * (sx - cx)
            sign = np.sign(area[idx])[:, None]
            inside = (w0 * sign >= 0) & (w1 * sign >= 0) & (w2 * sign >= 0)
            inside &= (sx >= 0) & (sx < gw) & (sy >= 0) & (sy < gh)
            flat = (sy.astype(np.int64) * gw + sx.astype(np.int64))
            cover[flat[inside]] = True
            if depth:
                a2 = area[idx][:, None]
                l0, l1, l2 = w1 / a2, w2 / a2, w0 / a2
                inv = l0 * tz[idx, 0, None] + l1 * tz[idx, 1, None] + l2 * tz[idx, 2, None]
                dep = 1.0 / np.where(inv > 0, inv, 1e-9)
                np.minimum.at(zbuf, flat[inside], dep[inside])
    return cover.reshape(gh, gw), (zbuf.reshape(gh, gw) if depth else None)


def ball_metrics(np, cam, ball_center, radius, verts, tris, ss):
    c = np.asarray(ball_center, dtype=np.float64)
    px, py, d = cam.project(np, c[None, :])
    ang = math.asin(min(1.0, radius / math.dist(c, (cam.x, cam.y, cam.z))))
    # silhouette extent: sample the rim from the camera
    rim_r = d[0] * math.tan(ang) * cam.k * cam.w / max(d[0], 1e-9)
    half = int(rim_r * 1.3) + 3
    box = (int(px[0]) - half, int(py[0]) - half, int(px[0]) + half + 1, int(py[0]) + half + 1)
    x0, y0, x1, y1 = box
    gy, gx = np.mgrid[0:(y1 - y0) * ss, 0:(x1 - x0) * ss]
    spx = x0 + (gx + 0.5) / ss
    spy = y0 + (gy + 0.5) / ss
    ray = cam.ray(np, spx, spy)
    o = np.array([cam.x, cam.y, cam.z])
    oc = o - c
    a = (ray * ray).sum(-1)
    b = 2.0 * (ray * oc).sum(-1)
    q = (oc * oc).sum() - radius * radius
    disc = b * b - 4 * a * q >= 0
    t = (-b - np.sqrt(np.maximum(b * b - 4 * a * q, 0.0))) / (2 * a)
    _, zbuf = raster(np, cam, verts, tris, box, ss, depth=True)
    hidden = disc & (zbuf < t)
    cols = np.nonzero(disc.any(axis=0))[0]
    diameter_px = (cols.max() - cols.min() + 1) / ss if len(cols) else 0.0
    return {"center_uv": [round(float(px[0] / cam.w), 4), round(float(py[0] / cam.h), 4)],
            "center_px": [round(float(px[0]), 1), round(float(py[0]), 1)],
            "diameter_px": round(float(diameter_px), 1),
            "diameter_u": round(float(diameter_px / cam.w), 4),
            "hidden_share": round(float(hidden.sum() / max(1, disc.sum())), 4)}


def crown_gaps(np, cam, verts, tris, center, height, ss, png=None, frame=0):
    px, py, d = cam.project(np, verts)
    x0 = max(0, int(px.min()) - 2)
    x1 = min(cam.w, int(px.max()) + 3)
    y0 = max(0, int(py.min()) - 2)
    y1 = min(cam.h, int(py.max()) + 3)
    cover, _ = raster(np, cam, verts, tris, (x0, y0, x1, y1), ss)
    h, w = cover.shape[0] // ss, cover.shape[1] // ss
    pix = cover.reshape(h, ss, w, ss).mean(axis=(1, 3))
    # crown rows: 0.45 m up to 90 % of the height, at the depth of the trunk
    depth = center[1] - cam.y
    row = lambda z: (0.5 - (z - cam.z) * cam.k * cam.aspect / depth) * cam.h - y0
    r_top, r_bot = int(max(0, row(0.9 * height))), int(min(h, row(0.45)))
    inner = full = inner_n = full_n = 0.0
    for r in range(r_top, r_bot):
        cols = np.nonzero(pix[r] > 0.5)[0]
        if len(cols) < 10:
            continue
        lo, hi = cols.min(), cols.max()
        span = hi - lo + 1
        a, b = int(lo + 0.12 * span), int(hi - 0.12 * span) + 1
        full += (1.0 - pix[r, lo:hi + 1]).sum()
        full_n += span
        inner += (1.0 - pix[r, a:b]).sum()
        inner_n += b - a
    if png:
        try:
            from PIL import Image
            Image.fromarray(((1.0 - pix) * 255).astype("uint8")).save(Path(png) / ("coverage_%04d.png" % frame))
        except ImportError:
            pass
    return {"crown_gap_inner": round(inner / max(1, inner_n), 4), "crown_gap_full": round(full / max(1, full_n), 4),
            "crown_bbox_px": [x0, y0, x1, y1]}


def trunk_exposure(np, w, cam, model, scale, center, occ_v, occ_t, ss, png=None, frame=0):
    """Share of the trunk inside the crown rows that the camera still sees."""
    kz, kr = scale["scale_z"], scale["scale_r"]
    tb = w.Buf("trunk")
    w.tube(tb, model["trunk"].points, model["trunk"].radii, 12)
    tv = np.asarray([(x * kr + center[0], y * kr + center[1], z * kz + center[2]) for x, y, z in tb.verts])
    tt = np.asarray([(f[0], f[i], f[i + 1]) for f in tb.faces for i in range(1, len(f) - 1)], dtype=np.int64)
    px, py, _ = cam.project(np, tv)
    depth = center[1] - cam.y
    row = lambda z: (0.5 - (z - cam.z) * cam.k * cam.aspect / depth) * cam.h
    box = (max(0, int(px.min()) - 1), max(0, int(row(0.9 * model.get("height", 2.36)))),
           min(cam.w, int(px.max()) + 2), min(cam.h, int(row(0.45))))
    trunk_cov, trunk_z = raster(np, cam, tv, tt, box, ss, depth=True)
    _, occ_z = raster(np, cam, occ_v, occ_t, box, ss, depth=True)
    seen = trunk_cov & (occ_z >= trunk_z - 1e-4)
    if png:
        try:
            from PIL import Image
            img = np.full(seen.shape + (3,), 255, dtype="uint8")
            img[np.isfinite(occ_z)] = (90, 110, 90)
            img[seen] = (220, 40, 40)
            Image.fromarray(img).save(Path(png) / ("trunk_%04d.png" % frame))
        except ImportError:
            pass
    return round(float(seen.sum() / max(1, trunk_cov.sum())), 4)


def main(argv=None, module=None, density=None, quiet=False):
    import numpy as np
    ap = argparse.ArgumentParser()
    ap.add_argument("--frames", type=int, nargs="+", default=[235, 250, 279, 288])
    ap.add_argument("--module", type=Path, default=HERE / "build.py")
    ap.add_argument("--ss", type=int, default=3)
    ap.add_argument("--png", type=Path)
    ap.add_argument("--variant", help="density preset of build.VARIANTS, e.g. fat or shoots")
    opt = ap.parse_args(argv)
    w = module or load(opt.module.resolve())
    spec = json.loads((ROOT / "spec" / "shot.json").read_text(encoding="utf8"))
    contract = w.load_contract(ROOT)
    front = w.front_azimuth(spec, contract)
    period = spec["frames"] / spec["fps"]
    density = density or (w.VARIANTS[opt.variant] if opt.variant else None)
    model = call(w.tree_model, spec["seed"], front=front, period=period, spec=spec, density=density)
    bufs, scale = call(w.tree_buffers, model, spec["seed"], spec=spec)
    center = getattr(w, "tree_center", lambda s: w.TREE_CENTER)(spec)
    height = getattr(w, "tree_height", lambda s: w.TREE_HEIGHT)(spec)
    ball = model["ornaments"]["polished"]
    ball_c = tuple(ball["center"][i] + center[i] for i in range(3))
    stats = {k: w.mesh_stats(b) for k, b in bufs.items()}
    report = {"module": str(opt.module.name), "variant": opt.variant or "default", "ball_center_world": [round(v, 4) for v in ball_c],
              "ball_radius": ball["radius"],
              "tris": sum(s["tris"] for s in stats.values()),
              "mesh_mb": round(sum(s["data_bytes"] + s["cache_bytes"] for s in stats.values()) / 1e6, 2),
              "frames": {}}
    if opt.png:
        opt.png.mkdir(parents=True, exist_ok=True)
    all_v, all_t = triangles(np, bufs, center)
    occ_v, occ_t = triangles(np, bufs, center, skip={w.PREFIX + "ornament_polished"})
    limbs = w.Buf(w.PREFIX + "limbs")
    for item in model["branches"] + model["twigs"]:
        w.tube(limbs, item["line"].points, item["line"].radii, {1: 6, 2: 4}.get(item["order"], 3))
    kz, kr = scale["scale_z"], scale["scale_r"]
    limbs.verts = [(x * kr, y * kr, z * kz) for x, y, z in limbs.verts]
    parts = {k: b for k, b in bufs.items() if k != w.PREFIX + "spruce_wood"}
    parts[limbs.name] = limbs
    cover_v, cover_t = triangles(np, parts, center)
    for f in opt.frames:
        cam = Camera(contract, spec, f, 1920, 1080)
        row = ball_metrics(np, cam, ball_c, ball["radius"], occ_v, occ_t, opt.ss)
        row.update(crown_gaps(np, cam, all_v, all_t, center, height, opt.ss, opt.png, f))
        row["trunk_seen"] = trunk_exposure(np, w, cam, model, scale, center, cover_v, cover_t, opt.ss,
                                           opt.png, f)
        report["frames"][f] = row
    if not quiet:
        print(json.dumps(report, indent=1))
    return report


if __name__ == "__main__":
    main()
