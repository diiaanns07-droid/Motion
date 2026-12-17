"""Geometry measurements of unit 09 through the shot camera (no Blender, needs numpy).

    python units/09-winter/measure.py [--frames 279 288 320 342 352 372 408 432]
                                      [--module path/to/build.py] [--variant fat]
                                      [--width 960] [--png DIR]
    python units/09-winter/measure.py --image build/round3-09/home/0279.png
                                      [--at 554 289 14]

The camera is the contract camera up to the hold (288) and the documented
close-up after it (camera_at in build.py, a mirror of core/extension.py).
The tree meshes are rasterised with 3x3 samples per pixel.  Per frame:

* ball: projected centre, disc diameter, share of the disc hidden by other
  geometry (depth tested) and visible share of the cap;
* reflection: share of the disc whose mirror ray reaches the window plane
  (y = 0, panes x -4.8..4.8, z 0..3.1) and the share of those rays that tree
  geometry blocks within 1.2 m of the ball;
* glints: bulbs whose mirror image falls on the visible disc (count, how
  many inside 0.7 of the radius, strongest relative weight);
* frames up to 288 also report crown gaps and the visible trunk share;
* round 4: rim contact, the share of 3-degree bins on the outer upper arc of
  the outline (45..225 degrees, image y up) with needles inside the halo band
  of build.HALO (2 cm beyond the outline, at most 15 cm behind the ball
  centre), the same for a 3 px band down to 0.25 m and for all depths, and the
  gap in px from the outline to the nearest such needle; lamp levels of the
  two lead groups; the window posts in the mirror image (width in px, share
  blocked by the tree, glints on them, roughness blur); on 432 the zone around
  (0.47, 0.47): tree geometry in front, tree geometry or bulbs in the mirror.

Everything is geometry only: no light, material, noise or denoising of a real
render.  ``--image`` is the one exception: it reads a rendered 8 or 16 bit PNG
(zlib and numpy only) and prints the medians of the pixels within the given
radius of the given point (defaults: the ball on frame 279 at 960x540, scaled
to the width of the image): per channel, luma L = (299 R + 587 G + 114 B) / 1000
and the channel mean, all on the 0..255 scale.  It also gives the share of
grey values below 12 in the needle box x 560..657, y 238..429 of frame 279
(grey as Pillow converts RGB to L: (19595 R + 38470 G + 7471 B + 32768) >> 16).  ``--module`` measures another version of build.py (for example the
previous commit) with the camera of the current one.  ``--png DIR`` writes
coverage masks for local viewing (keep them in build/, never in the repo).
"""
import argparse
import importlib.util
import inspect
import json
import math
import sys
import zlib
from pathlib import Path

sys.dont_write_bytecode = True
HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
ACCEPT = [279, 288, 320, 342, 352, 372, 408, 432]
REGION = (554.0, 289.0, 14.0, 960)   # x, y, radius in px of a 960 px wide frame 279
NEEDLE_BOX = (560, 238, 657, 429)    # x0, y0, x1, y1 (inclusive) of the needles next to it, same frame
ZONE = (0.47, 0.47, 0.04)            # frame 432: u, v and radius (share of the width) kept free
WINDOW = {"x": (-4.8, 4.8), "z": (0.0, 3.1)}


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
    """Pinhole camera of the shot at one frame, image rows from the top."""

    def __init__(self, rig, spec, contract, frame, width, height):
        self.eye, self.fwd, self.shift, self.lens, _ = rig.camera_at(frame, spec, contract.pose)
        self.right, self.up = rig.camera_axes(self.fwd)
        self.k = self.lens / spec["camera"]["sensor"]
        self.aspect = width / height
        self.w, self.h = width, height
        self.x, self.y, self.z = self.eye

    def project(self, np, pts):
        d = pts - np.asarray(self.eye)
        depth = d @ np.asarray(self.fwd)
        u = 0.5 - self.shift + (d @ np.asarray(self.right)) * self.k / depth
        v = 0.5 - (d @ np.asarray(self.up)) * self.k * self.aspect / depth
        return u * self.w, v * self.h, depth

    def ray(self, np, px, py):
        """Directions whose forward component is 1, so the ray parameter is depth."""
        u, v = px / self.w, py / self.h
        a = (u - 0.5 + self.shift) / self.k
        b = (0.5 - v) / (self.k * self.aspect)
        return (np.asarray(self.fwd) + a[..., None] * np.asarray(self.right)
                + b[..., None] * np.asarray(self.up))


def triangles(np, bufs, center, skip=(), keep=None):
    verts, tris = [], []
    base = 0
    for name, buf in bufs.items():
        if name in skip:
            continue
        v = np.asarray(buf.verts, dtype=np.float64) + np.asarray(center)
        for f, m in zip(buf.faces, buf.mats):
            if keep is not None and not keep(name, f, m, buf):
                continue
            for i in range(1, len(f) - 1):
                tris.append((base + f[0], base + f[i], base + f[i + 1]))
        verts.append(v)
        base += len(v)
    return np.concatenate(verts), np.asarray(tris, dtype=np.int64).reshape(-1, 3)


def raster(np, cam, verts, tris, box, ss, depth=False):
    """Coverage (and nearest depth) on an ss-supersampled grid inside box."""
    x0, y0, x1, y1 = box
    gw, gh = (x1 - x0) * ss, (y1 - y0) * ss
    cover = np.zeros(gh * gw, dtype=bool)
    zbuf = np.full(gh * gw, np.inf) if depth else None
    if len(tris) == 0 or gw <= 0 or gh <= 0:
        return cover.reshape(max(gh, 0), max(gw, 0)), (zbuf.reshape(max(gh, 0), max(gw, 0)) if depth else None)
    px, py, d = cam.project(np, verts)
    ok = (d[tris] > 0.01).all(axis=1)
    tx = (px[tris] - x0) * ss
    ty = (py[tris] - y0) * ss
    tz = 1.0 / np.where(d[tris] > 0.01, d[tris], 1.0)
    lo_x, hi_x = np.floor(tx.min(1)), np.ceil(tx.max(1))
    lo_y, hi_y = np.floor(ty.min(1)), np.ceil(ty.max(1))
    ok &= (hi_x >= 0) & (lo_x < gw) & (hi_y >= 0) & (lo_y < gh)
    area = (tx[:, 1] - tx[:, 0]) * (ty[:, 2] - ty[:, 0]) - (tx[:, 2] - tx[:, 0]) * (ty[:, 1] - ty[:, 0])
    ok &= np.abs(area) > 1e-12
    lo_x, lo_y = np.maximum(lo_x, 0), np.maximum(lo_y, 0)
    hi_x, hi_y = np.minimum(hi_x, gw), np.minimum(hi_y, gh)
    size = np.maximum(hi_x - lo_x, hi_y - lo_y)
    for limit in (8, 24, 64, 256, 1024, 8192):
        sel = np.nonzero(ok & (size <= limit))[0]
        ok[sel] = False
        if not len(sel):
            continue
        n = int(min(limit, size[sel].max())) + 1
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


def disc_samples(np, cam, center, radius, ss, margin=1.3):
    """Supersampled pixels around the ball with the ray depth of the sphere."""
    c = np.asarray(center, dtype=np.float64)
    px, py, d = cam.project(np, c[None, :])
    rim = math.tan(math.asin(min(1.0, radius / math.dist(center, cam.eye)))) * cam.k * cam.w
    half = int(rim * margin) + 3
    box = (int(px[0]) - half, int(py[0]) - half, int(px[0]) + half + 1, int(py[0]) + half + 1)
    x0, y0, x1, y1 = box
    gy, gx = np.mgrid[0:(y1 - y0) * ss, 0:(x1 - x0) * ss]
    spx, spy = x0 + (gx + 0.5) / ss, y0 + (gy + 0.5) / ss
    ray = cam.ray(np, spx, spy)
    oc = np.asarray(cam.eye) - c
    a = (ray * ray).sum(-1)
    b = 2.0 * (ray @ oc)
    q = oc @ oc - radius * radius
    disc = b * b - 4 * a * q >= 0
    t = (-b - np.sqrt(np.maximum(b * b - 4 * a * q, 0.0))) / (2 * a)
    return box, (px[0], py[0]), ray, disc, t


def ball_metrics(np, cam, ball_center, radius, occ_v, occ_t, cap_v, cap_t, ss):
    box, (cx, cy), ray, disc, t = disc_samples(np, cam, ball_center, radius, ss)
    _, zbuf = raster(np, cam, occ_v, occ_t, box, ss, depth=True)
    hidden = disc & (zbuf < t)
    cols = np.nonzero(disc.any(axis=0))[0]
    diameter = (cols.max() - cols.min() + 1) / ss if len(cols) else 0.0
    cap_cov, cap_z = raster(np, cam, cap_v, cap_t, box, ss, depth=True)
    cap_seen = cap_cov & (zbuf >= cap_z - 1e-5)
    return {"center_uv": [round(float(cx / cam.w), 5), round(float(cy / cam.h), 5)],
            "center_px": [round(float(cx), 1), round(float(cy), 1)],
            "diameter_px": round(float(diameter), 1),
            "hidden_share": round(float(hidden.sum() / max(1, disc.sum())), 4),
            "cap_visible_share": round(float(cap_seen.sum() / max(1, cap_cov.sum())), 4)}


def window_reflection(np, cam, ball_center, radius, verts, tris, grid=28, reach=1.2):
    """Mirror rays from the visible disc: share reaching the window, share blocked by the tree."""
    c = np.asarray(ball_center, dtype=np.float64)
    tri = verts[tris]
    cen = tri.mean(axis=1)
    size = np.linalg.norm(tri - cen[:, None, :], axis=2).max(axis=1)
    near = np.linalg.norm(cen - c, axis=1) < reach + radius
    tri, cen, size = tri[near], cen[near], size[near]
    e1, e2 = tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0]
    box, _, ray, disc, t = disc_samples(np, cam, ball_center, radius, 1, margin=1.0)
    ys, xs = np.nonzero(disc)
    if len(ys) > grid * grid:
        pick = np.linspace(0, len(ys) - 1, grid * grid).astype(int)
        ys, xs = ys[pick], xs[pick]
    window = blocked = 0
    for yy, xx in zip(ys, xs):
        inc = ray[yy, xx] / np.linalg.norm(ray[yy, xx])
        hit = np.asarray(cam.eye) + ray[yy, xx] * t[yy, xx]
        n = (hit - c) / radius
        out = inc - 2.0 * (inc @ n) * n
        if out[1] >= -1e-6:
            continue
        k = -hit[1] / out[1]
        wp = hit + out * k
        if not (WINDOW["x"][0] <= wp[0] <= WINDOW["x"][1] and WINDOW["z"][0] <= wp[2] <= WINDOW["z"][1]):
            continue
        window += 1
        rel = cen - hit
        along = rel @ out
        perp = np.linalg.norm(rel - along[:, None] * out, axis=1)
        cand = np.nonzero((along > 0) & (along < min(k, reach)) & (perp < size + 1e-4))[0]
        if not len(cand):
            continue
        p = np.cross(out, e2[cand])
        det = (e1[cand] * p).sum(1)
        ok = np.abs(det) > 1e-14
        inv = np.where(ok, 1.0 / np.where(ok, det, 1.0), 0.0)
        s = hit - tri[cand, 0]
        uu = (s * p).sum(1) * inv
        q = np.cross(s, e1[cand])
        vv = (out * q).sum(1) * inv
        tt = (e2[cand] * q).sum(1) * inv
        if np.any(ok & (uu >= 0) & (vv >= 0) & (uu + vv <= 1) & (tt > 1e-6) & (tt < min(k, reach))):
            blocked += 1
    total = len(ys)
    return {"window_share": round(window / max(1, total), 4),
            "window_blocked_share": round(blocked / max(1, window), 4)}


def glints(np, cam, ball_center, radius, bulbs, points=None):
    """Mirror images of the bulbs on the visible disc of the ball (positions to ``points``)."""
    c = np.asarray(ball_center, dtype=np.float64)
    e = np.asarray(cam.eye)
    cpx, cpy, _ = cam.project(np, c[None, :])
    rim = math.tan(math.asin(min(1.0, radius / math.dist(ball_center, cam.eye)))) * cam.k * cam.w
    out = []
    for b in bulbs:
        L = np.asarray(b["center"], dtype=np.float64)
        n = (e - c) / np.linalg.norm(e - c) + (L - c) / np.linalg.norm(L - c)
        n /= np.linalg.norm(n)
        for _ in range(30):
            p = c + radius * n
            m = (e - p) / np.linalg.norm(e - p) + (L - p) / np.linalg.norm(L - p)
            n = m / np.linalg.norm(m)
        p = c + radius * n
        if n @ (e - p) <= 0 or n @ (L - p) <= 0:
            continue
        px, py, d = cam.project(np, p[None, :])
        if points is not None:
            points.append((float(px[0]), float(py[0])))
        r = math.hypot(px[0] - cpx[0], py[0] - cpy[0]) / rim
        weight = b.get("weight", 1.0) / max(1e-6, float(np.linalg.norm(L - p)) ** 2)
        out.append((r, weight))
    out.sort(key=lambda x: -x[1])
    top = out[0][1] if out else 0.0
    return {"glints": len(out), "glints_central": sum(1 for r, _ in out if r < 0.7),
            "glint_top_radius": round(out[0][0], 3) if out else None,
            "glint_second_to_first": round(out[1][1] / top, 3) if len(out) > 1 else 0.0}


def crown_gaps(np, cam, verts, tris, center, height, ss, png=None, frame=0):
    px, py, d = cam.project(np, verts)
    x0 = max(0, int(px.min()) - 2)
    x1 = min(cam.w, int(px.max()) + 3)
    y0 = max(0, int(py.min()) - 2)
    y1 = min(cam.h, int(py.max()) + 3)
    cover, _ = raster(np, cam, verts, tris, (x0, y0, x1, y1), ss)
    h, w = cover.shape[0] // ss, cover.shape[1] // ss
    pix = cover.reshape(h, ss, w, ss).mean(axis=(1, 3))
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
    return {"crown_gap_inner": round(inner / max(1, inner_n), 4), "crown_gap_full": round(full / max(1, full_n), 4)}


def trunk_exposure(np, w, cam, model, scale, center, occ_v, occ_t, ss):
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
    return round(float(seen.sum() / max(1, trunk_cov.sum())), 4)


def rim_contact(np, cam, ball_center, radius, verts, tris, ss, band, depth_back, arc, gap_px=None):
    """Bins of the outer upper outline touched by needles in a band beyond it.

    ``band`` in metres at the ball (or ``gap_px`` pixels); only needles from
    1.2 radii in front of the ball centre down to ``depth_back`` behind it
    count.  Also returns the gap from the outline to the nearest such needle
    on the arc, searched up to four bands out.
    """
    c = np.asarray(ball_center, dtype=np.float64)
    eye = np.asarray(cam.eye)
    dist = float(np.linalg.norm(c - eye))
    rho = math.asin(radius / dist)
    pix = 1.0 / (cam.k * cam.w)
    delta = gap_px * pix if gap_px else math.asin(min(1.0, (radius + band) / dist)) - rho
    px, py, _ = cam.project(np, c[None, :])
    R = math.tan(rho) * cam.k * cam.w
    half = int(R + 4.0 * delta / pix) + 4
    box = (int(px[0]) - half, int(py[0]) - half, int(px[0]) + half + 1, int(py[0]) + half + 1)
    x0, y0, x1, y1 = box
    cover, zbuf = raster(np, cam, verts, tris, box, ss, depth=True)
    gy, gx = np.mgrid[0:(y1 - y0) * ss, 0:(x1 - x0) * ss]
    spx, spy = x0 + (gx + 0.5) / ss, y0 + (gy + 0.5) / ss
    ray = cam.ray(np, spx, spy)
    ray /= np.linalg.norm(ray, axis=-1, keepdims=True)
    ang = np.arccos(np.clip(ray @ ((c - eye) / dist), -1.0, 1.0))
    d_ball = float((c - eye) @ np.asarray(cam.fwd))
    near = cover & (zbuf > d_ball - 1.2 * radius) & (zbuf < d_ball + depth_back)
    th = np.degrees(np.arctan2(-(spy - py[0]), spx - px[0])) % 360.0
    on_arc = (th >= arc[0]) & (th < arc[1])
    ring = (ang > rho) & (ang <= rho + delta)
    hit = ring & near & on_arc
    nb = int(round((arc[1] - arc[0]) / 3.0))
    touched = np.zeros(nb, dtype=bool)
    touched[np.clip(((th[hit] - arc[0]) // 3).astype(int), 0, nb - 1)] = True
    outside = near & on_arc & (ang > rho)
    gap = float((ang[outside].min() - rho) / pix) if outside.any() else 4.0 * delta / pix
    return {"bins": round(float(touched.mean()), 3),
            "cover": round(float(hit.sum() / max(1, (ring & on_arc).sum())), 4),
            "band_px": round(delta / pix, 2), "gap_px": round(gap, 2), "gap_searched": not outside.any()}


def lamp_levels(w, bulbs, frame, fps):
    """Mean relative emission of the lead groups A and B (round 3 on)."""
    a = [b for b in bulbs if b.get("team") == 1]
    b2 = [b for b in bulbs if b.get("team") == 2]
    if not a or not b2:
        return None
    t = (frame - 1) / fps
    la = sum(w.bulb_level(x, t) for x in a) / len(a)
    lb = sum(w.bulb_level(x, t) for x in b2) / len(b2)
    return {"A": round(la, 4), "B": round(lb, 4), "A_to_B": round(la / lb, 3),
            "all": round(sum(w.bulb_level(x, t) for x in bulbs), 4)}


def _first_hits(np, origins, dirs, verts, tris, reach):
    """Per ray: does it hit a triangle within reach (Moller-Trumbore, numpy)."""
    tri = verts[tris]
    cen = tri.mean(axis=1)
    size = np.linalg.norm(tri - cen[:, None, :], axis=2).max(axis=1)
    e1, e2 = tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0]
    out = np.zeros(len(origins), dtype=bool)
    for i, (o, d) in enumerate(zip(origins, dirs)):
        rel = cen - o
        along = rel @ d
        perp = np.linalg.norm(rel - along[:, None] * d, axis=1)
        cand = np.nonzero((along > -size) & (along < reach + size) & (perp < size + 1e-4))[0]
        if not len(cand):
            continue
        p = np.cross(d, e2[cand])
        det = (e1[cand] * p).sum(1)
        ok = np.abs(det) > 1e-14
        inv = np.where(ok, 1.0 / np.where(ok, det, 1.0), 0.0)
        sv = o - tri[cand, 0]
        uu = (sv * p).sum(1) * inv
        q = np.cross(sv, e1[cand])
        vv = (d * q).sum(1) * inv
        tt = (e2[cand] * q).sum(1) * inv
        out[i] = bool(np.any(ok & (uu >= 0) & (vv >= 0) & (uu + vv <= 1) & (tt > 1e-6) & (tt < reach)))
    return out


def _mirror(np, cam, ball_center, radius, spx, spy):
    """Hit points and mirror directions on the ball for image samples (NaN when off)."""
    c = np.asarray(ball_center, dtype=np.float64)
    ray = cam.ray(np, spx, spy)
    ray = ray / np.linalg.norm(ray, axis=-1, keepdims=True)
    oc = np.asarray(cam.eye) - c
    b = ray @ oc
    disc = b * b - (oc @ oc - radius * radius)
    ok = (disc >= 0) & (b < 0)
    t = -b - np.sqrt(np.maximum(disc, 0.0))
    hit = np.asarray(cam.eye) + ray * t[..., None]
    n = (hit - c) / radius
    out = ray - 2.0 * (ray * n).sum(-1)[..., None] * n
    return ok, hit, out


def window_posts(np, cam, ball_center, radius, verts, tris, spec, roughness, glint_px, ss=2, reach=1.2):
    """Window posts in the mirror image: width in px, blocked share, glints on them."""
    box, (cx, cy), _, disc, _ = disc_samples(np, cam, ball_center, radius, ss, margin=1.02)
    x0, y0, x1, y1 = box
    gy, gx = np.mgrid[0:(y1 - y0) * ss, 0:(x1 - x0) * ss]
    spx, spy = x0 + (gx + 0.5) / ss, y0 + (gy + 0.5) / ss
    ok, hit, out = _mirror(np, cam, ball_center, radius, spx, spy)
    ok &= out[..., 1] < -1e-6
    k = np.where(ok, -hit[..., 1] / np.where(ok, out[..., 1], -1.0), 0.0)
    wp = hit + out * k[..., None]
    zr = spec["room"]["z"]
    half = spec["panes"]["post_width"] / 2.0
    post = np.full(ok.shape, -1)
    for i, e in enumerate(spec["panes"]["edges"]):
        on = ok & (np.abs(wp[..., 0] - e) <= half) & (wp[..., 2] >= zr[0]) & (wp[..., 2] <= zr[1])
        post[on] = i
    ys, xs = np.nonzero(post >= 0)
    blocked = np.zeros(len(ys), dtype=bool)
    if len(ys):
        pick = np.arange(len(ys)) if len(ys) <= 900 else np.linspace(0, len(ys) - 1, 900).astype(int)
        hits = _first_hits(np, hit[ys[pick], xs[pick]], out[ys[pick], xs[pick]], verts, tris, reach)
        blocked = hits
    widths = []
    for i in range(len(spec["panes"]["edges"])):
        rows = [np.count_nonzero(post[r] == i) / ss for r in range(post.shape[0]) if (post[r] == i).any()]
        if rows:
            widths.append(float(np.median(rows)))
    on_post = 0
    for gxp, gyp in glint_px:
        ix, iy = int((gxp - x0) * ss), int((gyp - y0) * ss)
        if 0 <= iy < post.shape[0] and 0 <= ix < post.shape[1] and post[iy, ix] >= 0:
            on_post += 1
    R = math.tan(math.asin(radius / math.dist(ball_center, cam.eye))) * cam.k * cam.w
    return {"posts_seen": len(widths), "post_px": [round(v, 1) for v in widths],
            "post_blocked_share": round(float(blocked.mean()) if len(blocked) else 0.0, 4),
            "glints_on_posts": on_post, "blur_px": round(R * 3.0 * roughness * roughness, 2)}


def free_zone(np, cam, ball_center, radius, occ_v, occ_t, tree_v, tree_t, glint_px, zone, ss=2, reach=2.0):
    """Frame 432: the zone around (u, v) on the ball: geometry in front, in the mirror, glints."""
    zx, zy, zr = zone[0] * cam.w, zone[1] * cam.h, zone[2] * cam.w
    box = (int(zx - zr) - 1, int(zy - zr) - 1, int(zx + zr) + 2, int(zy + zr) + 2)
    x0, y0, x1, y1 = box
    gy, gx = np.mgrid[0:(y1 - y0) * ss, 0:(x1 - x0) * ss]
    spx, spy = x0 + (gx + 0.5) / ss, y0 + (gy + 0.5) / ss
    inside = (spx - zx) ** 2 + (spy - zy) ** 2 <= zr * zr
    ok, hit, out = _mirror(np, cam, ball_center, radius, spx, spy)
    cover, zbuf = raster(np, cam, occ_v, occ_t, box, ss, depth=True)
    t_ball = ((hit - np.asarray(cam.eye)) @ np.asarray(cam.fwd))
    front = inside & cover & (~ok | (zbuf < t_ball))
    ys, xs = np.nonzero(inside & ok)
    pick = np.arange(len(ys)) if len(ys) <= 400 else np.linspace(0, len(ys) - 1, 400).astype(int)
    mirrored = _first_hits(np, hit[ys[pick], xs[pick]], out[ys[pick], xs[pick]], tree_v, tree_t, reach)
    glints_in = sum(1 for gxp, gyp in glint_px if (gxp - zx) ** 2 + (gyp - zy) ** 2 <= zr * zr)
    return {"zone": list(zone), "on_ball": round(float((inside & ok).sum() / max(1, inside.sum())), 3),
            "tree_in_front": int(front.sum()), "tree_in_mirror_share": round(float(mirrored.mean()), 4),
            "glints_in_zone": glints_in}


def needle_clearance(np, bufs, center, ball_center, radius, prefix):
    """Smallest distance from a needle triangle to the ball surface, metres."""
    v, f = triangles(np, {prefix + "spruce_needles": bufs[prefix + "spruce_needles"]}, center)
    c = np.asarray(ball_center)
    tri = v[f]
    close = np.linalg.norm(tri.mean(axis=1) - c, axis=1) < radius + 0.1
    best = np.inf
    for a, b, cc in tri[close]:
        best = min(best, _point_triangle(np, c, a, b, cc))
    return float(best - radius)


def _point_triangle(np, p, a, b, c):
    ab, ac, ap = b - a, c - a, p - a
    d1, d2 = ab @ ap, ac @ ap
    if d1 <= 0 and d2 <= 0:
        return float(np.linalg.norm(ap))
    bp = p - b
    d3, d4 = ab @ bp, ac @ bp
    if d3 >= 0 and d4 <= d3:
        return float(np.linalg.norm(bp))
    cp = p - c
    d5, d6 = ab @ cp, ac @ cp
    if d6 >= 0 and d5 <= d6:
        return float(np.linalg.norm(cp))
    vc = d1 * d4 - d3 * d2
    if vc <= 0 and d1 >= 0 and d3 <= 0:
        return float(np.linalg.norm(p - (a + ab * d1 / (d1 - d3))))
    vb = d5 * d2 - d1 * d6
    if vb <= 0 and d2 >= 0 and d6 <= 0:
        return float(np.linalg.norm(p - (a + ac * d2 / (d2 - d6))))
    va = d3 * d6 - d5 * d4
    if va <= 0 and (d4 - d3) >= 0 and (d5 - d6) >= 0:
        return float(np.linalg.norm(p - (b + (c - b) * (d4 - d3) / ((d4 - d3) + (d5 - d6)))))
    den = 1.0 / (va + vb + vc)
    return float(np.linalg.norm(p - (a + ab * vb * den + ac * vc * den)))


def point_triangle_many(np, P, A, B, C):
    """Distances from points P (n, 3) to triangles A, B, C (m, 3 each), shape (n, m)."""
    P = P[:, None, :]
    A, B, C = A[None], B[None], C[None]
    ab, ac, ap = B - A, C - A, P - A
    d1, d2 = (ab * ap).sum(-1), (ac * ap).sum(-1)
    bp = P - B
    d3, d4 = (ab * bp).sum(-1), (ac * bp).sum(-1)
    cp = P - C
    d5, d6 = (ab * cp).sum(-1), (ac * cp).sum(-1)
    va, vb, vc = d3 * d6 - d5 * d4, d5 * d2 - d1 * d6, d1 * d4 - d3 * d2
    den = va + vb + vc
    den = np.where(np.abs(den) < 1e-30, 1e-30, den)
    X = A + ab * (vb / den)[..., None] + ac * (vc / den)[..., None]

    def safe(x):
        return np.where(np.abs(x) < 1e-30, 1e-30, x)
    done = np.zeros(d1.shape, dtype=bool)
    for cond, val in (((d1 <= 0) & (d2 <= 0), lambda: A + 0 * ab),
                      ((d3 >= 0) & (d4 <= d3), lambda: B + 0 * ab),
                      ((d6 >= 0) & (d5 <= d6), lambda: C + 0 * ab),
                      ((vc <= 0) & (d1 >= 0) & (d3 <= 0), lambda: A + ab * (d1 / safe(d1 - d3))[..., None]),
                      ((vb <= 0) & (d2 >= 0) & (d6 <= 0), lambda: A + ac * (d2 / safe(d2 - d6))[..., None]),
                      ((va <= 0) & (d4 - d3 >= 0) & (d5 - d6 >= 0),
                       lambda: B + (C - B) * ((d4 - d3) / safe((d4 - d3) + (d5 - d6)))[..., None])):
        sel = cond & ~done
        if sel.any():
            X = np.where(sel[..., None], val(), X)
        done |= sel
    return np.linalg.norm(P - X, axis=-1)


def tri_arrays(np, buf, keep=None, shift=(0.0, 0.0, 0.0)):
    """Corner arrays A, B, C of the triangles of a buffer (fans), optionally filtered by material."""
    V = np.asarray(buf.verts, dtype=np.float64) + np.asarray(shift)
    tris = [(f[0], f[i], f[i + 1]) for f, m in zip(buf.faces, buf.mats) if keep is None or m in keep
            for i in range(1, len(f) - 1)]
    T = np.asarray(tris, dtype=np.int64).reshape(-1, 3)
    return V[T[:, 0]], V[T[:, 1]], V[T[:, 2]]


def needle_sphere_hits(np, buf, center, radius, reach=0.06):
    """Needle triangles that touch or enter the ball (count, smallest surface clearance in metres)."""
    A, B, C = tri_arrays(np, buf)
    c = np.asarray(center, dtype=np.float64)
    cen = (A + B + C) / 3.0
    near = np.nonzero(np.linalg.norm(cen - c, axis=1) < radius + reach)[0]
    if not len(near):
        return 0, float("inf")
    dist = np.concatenate([point_triangle_many(np, c[None], A[near[i:i + 20000]], B[near[i:i + 20000]],
                                               C[near[i:i + 20000]])[0] for i in range(0, len(near), 20000)])
    return int((dist <= radius).sum()), float(dist.min() - radius)


def _seg_seg_np(np, P0, P1, Q0, Q1):
    """Closest distance and parameter on Q of one segment P against many segments Q."""
    d1, d2, r = P1 - P0, Q1 - Q0, P0 - Q0
    a, e, f = d1 @ d1, (d2 * d2).sum(-1), (d2 * r).sum(-1)
    c, b = r @ d1, d2 @ d1
    den = a * e - b * b
    s = np.where(den > 1e-24, np.clip((b * f - c * e) / np.where(den > 1e-24, den, 1.0), 0, 1), 0.0)
    t = (b * s + f) / np.where(e > 1e-24, e, 1.0)
    s = np.where(t < 0, np.clip(-c / max(a, 1e-24), 0, 1), np.where(t > 1, np.clip((b - c) / max(a, 1e-24), 0, 1), s))
    t = np.clip(t, 0, 1)
    p = P0 + d1 * s[:, None]
    q = Q0 + d2 * t[:, None]
    return np.linalg.norm(p - q, axis=1), t


def capsule_arrays(np, lines):
    a, b, ra, rb = [], [], [], []
    for line in lines:
        P, R = line.points, line.radii
        for i in range(len(P) - 1):
            a.append(P[i]), b.append(P[i + 1]), ra.append(R[i]), rb.append(R[i + 1])
    return np.asarray(a), np.asarray(b), np.asarray(ra), np.asarray(rb)


def polyline_capsule_hits(np, points, radius, caps, tol=1e-7):
    """Segments of a tube polyline (radius) that cut into capsules (index, depth in metres)."""
    QA, QB, RA, RB = caps
    lo, hi = np.minimum(QA, QB) - np.maximum(RA, RB)[:, None], np.maximum(QA, QB) + np.maximum(RA, RB)[:, None]
    P = np.asarray(points, dtype=np.float64)
    hits = []
    for i in range(len(P) - 1):
        plo, phi = np.minimum(P[i], P[i + 1]) - radius, np.maximum(P[i], P[i + 1]) + radius
        cand = np.nonzero(((lo <= phi) & (hi >= plo)).all(1))[0]
        if not len(cand):
            continue
        d, t = _seg_seg_np(np, P[i], P[i + 1], QA[cand], QB[cand])
        clear = d - (RA[cand] + (RB[cand] - RA[cand]) * t) - radius
        if clear.min() < -tol:
            hits.append((i, float(clear.min())))
    return hits


def bulb_rest(np, w, model, bufs, scale, center=(0.0, 0.0, 0.0)):
    """Per bulb: distance from its centre to the nearest needle or bark surface,
    and the deepest point of its body inside a branch (negative = inside)."""
    kz, kr = scale["scale_z"], scale["scale_r"]
    shift = np.asarray(center)
    pts = np.asarray([(b["center"][0] * kr, b["center"][1] * kr, b["center"][2] * kz) for b in model["bulbs"]]) + shift
    out = []
    for name in (w.PREFIX + "spruce_needles", w.PREFIX + "spruce_wood"):
        A, B, C = tri_arrays(np, bufs[name], shift=center)
        cen = (A + B + C) / 3.0
        best = np.full(len(pts), np.inf)
        for i, p in enumerate(pts):
            sel = np.nonzero(np.abs(cen - p).max(axis=1) < 0.04)[0]
            if len(sel):
                best[i] = point_triangle_many(np, p[None], A[sel], B[sel], C[sel]).min()
        out.append(best)
    caps = capsule_arrays(np, [model["trunk"]] + [it["line"] for it in model["branches"] + model["twigs"]
                                                   + model.get("near_small", [])])
    QA, QB, RA, RB = caps
    body = []
    ra, rl = w.BULB_SIZE
    for b in model["bulbs"]:                       # ellipsoid surface samples against the capsules
        ax = np.asarray(b["axis"])
        u = np.cross(ax, [0.0, 0.0, 1.0] if abs(ax[2]) < 0.9 else [1.0, 0.0, 0.0])
        u /= np.linalg.norm(u)
        v = np.cross(ax, u)
        c = np.asarray(b["center"])
        worst = np.inf
        for th in np.linspace(0.0, np.pi, 7):
            for ph in np.linspace(0.0, 2 * np.pi, 12, endpoint=False):
                q = c + ax * rl * np.cos(th) + (u * np.cos(ph) + v * np.sin(ph)) * ra * np.sin(th)
                ab = QB - QA
                f = np.clip(((q - QA) * ab).sum(1) / np.maximum((ab * ab).sum(1), 1e-24), 0, 1)
                d = np.linalg.norm(q - (QA + ab * f[:, None]), axis=1) - (RA + (RB - RA) * f)
                worst = min(worst, float(d.min()))
        body.append(worst)
    return {"surface_m": np.minimum(out[0], out[1]), "needle_m": out[0], "wood_m": out[1],
            "body_clearance_m": np.asarray(body)}


def _part_tris(np, buf, span, shift):
    sub = type(buf)("part") if hasattr(type(buf), "__call__") else None
    faces = buf.faces[span[0]:span[1]]
    V = np.asarray(buf.verts, dtype=np.float64) + np.asarray(shift)
    T = np.asarray([(f[0], f[i], f[i + 1]) for f in faces for i in range(1, len(f) - 1)], dtype=np.int64)
    return V[T[:, 0]], V[T[:, 1]], V[T[:, 2]], np.unique(T.ravel())


def _mesh_gap(np, A1, B1, C1, V1, A2, B2, C2, V2, verts1, verts2, around, reach):
    """Smallest vertex-to-triangle distance between two meshes near a point."""
    best = np.inf
    for (A, B, C), pts in (((A2, B2, C2), verts1[V1]), ((A1, B1, C1), verts2[V2])):
        pts = pts[np.linalg.norm(pts - around, axis=1) < reach]
        cen = (A + B + C) / 3.0
        sel = np.nonzero(np.linalg.norm(cen - around, axis=1) < reach + 0.005)[0]
        if len(pts) and len(sel):
            best = min(best, float(point_triangle_many(np, pts, A[sel], B[sel], C[sel]).min()))
    return best


def chain_mesh(np, w, model, bufs, scale, center=(0.0, 0.0, 0.0)):
    """Round 5: the hanger chain measured on the built meshes (metres).

    carrier-hook, hook-eyelet and eyelet-cap: smallest vertex-to-triangle
    distance near each contact (0 when the surfaces touch or cross);
    hook_into_bark: deepest hook vertex inside the carrier tube (signed,
    from the carrier capsule); bead_glass: signed distance of the cap bead
    triangles to the ball surface (negative = pressed in).
    """
    hero = model["ornaments"]["polished"]
    pol = bufs[w.PREFIX + "ornament_polished"]
    wood = bufs[w.PREFIX + "spruce_wood"]
    sh = np.asarray(center)
    parts = {k: _part_tris(np, pol, span, sh) for k, span in hero["parts"].items()}
    car = _part_tris(np, wood, scale["carrier_faces"], sh)
    Vp = np.asarray(pol.verts) + sh
    Vw = np.asarray(wood.verts) + sh
    c = np.asarray(hero["center"]) + sh
    support = np.asarray(hero["chain"]["support_point"]) + sh
    hook, eye, cap = parts["hook"], parts["eyelet"], parts["cap"]
    out = {"carrier_hook": _mesh_gap(np, *car, *hook, Vw, Vp, support, 0.004)}
    low = c + np.asarray((0.0, 0.0, hero["radius"] + w.CAP[0] + w.EYELET[2] + w.EYELET[3] + w.EYELET[1]))
    out["hook_eyelet"] = _mesh_gap(np, *hook, *eye, Vp, Vp, low, 0.003)
    capt = c + np.asarray((0.0, 0.0, hero["radius"] + w.CAP[0]))
    out["eyelet_cap"] = _mesh_gap(np, *eye, *cap, Vp, Vp, capt, 0.003)
    # hook vertices against the carrier capsule (the modelled axis, scaled like the mesh)
    line = next(b for b in model["branches"] if b.get("carrier"))["line"]
    kz, kr = scale["scale_z"], scale["scale_r"]
    P = np.asarray([(x * kr, y * kr, z * kz) for x, y, z in line.points]) + sh
    R = np.asarray(line.radii)
    hv = Vp[hook[3]]
    ab = P[1:] - P[:-1]
    depth = np.inf
    for q in hv[np.linalg.norm(hv - support, axis=1) < 0.012]:
        f = np.clip(((q - P[:-1]) * ab).sum(1) / (ab * ab).sum(1), 0, 1)
        d = np.linalg.norm(q - (P[:-1] + ab * f[:, None]), axis=1) - (R[:-1] + (R[1:] - R[:-1]) * f)
        depth = min(depth, float(d.min()))
    out["hook_into_bark"] = depth
    A, B, C, _ = cap
    near = np.nonzero(np.abs((A[:, 2] + B[:, 2] + C[:, 2]) / 3.0 - (c[2] + hero["radius"])) < 0.004)[0]
    out["bead_glass"] = float(point_triangle_many(np, c[None], A[near], B[near], C[near]).min() - hero["radius"])
    return out


def needle_capsule_hits(np, buf, points, radius, mats=None, reach=0.03):
    """Needle triangles that come closer than ``radius`` to a wire centre line (count, clearance m)."""
    A, B, C = tri_arrays(np, buf, keep=mats)
    P = np.asarray(points, dtype=np.float64)
    lo, hi = P.min(axis=0) - reach, P.max(axis=0) + reach
    cen = (A + B + C) / 3.0
    sel = np.nonzero(((cen >= lo) & (cen <= hi)).all(axis=1))[0]
    best, hits = np.inf, 0
    if not len(sel):
        return 0, best
    samples = []
    for wa, wb, wc in ((1, 0, 0), (0, 1, 0), (0, 0, 1), (.5, .5, 0), (0, .5, .5), (.5, 0, .5), (1 / 3, 1 / 3, 1 / 3)):
        samples.append(A[sel] * wa + B[sel] * wb + C[sel] * wc)
    S = np.stack(samples, axis=1)                         # (m, 7, 3) points on each triangle
    d_min = np.full(len(sel), np.inf)
    for a, b in zip(P[:-1], P[1:]):
        ab = b - a
        f = np.clip(((S - a) @ ab) / max(ab @ ab, 1e-24), 0, 1)
        d = np.linalg.norm(S - (a + f[..., None] * ab), axis=-1).min(axis=1)
        d_min = np.minimum(d_min, d)
    return int((d_min < radius).sum()), float(d_min.min() - radius)


def visible_scale(np, cam, pts, margin=0.0):
    """Pixels per metre at each point and whether it is inside the image."""
    P = np.asarray(pts, dtype=np.float64)
    px, py, depth = cam.project(np, P)
    inside = (depth > 0.05) & (px >= -margin) & (px <= cam.w + margin) & (py >= -margin) & (py <= cam.h + margin)
    return np.where(depth > 0.05, cam.k * cam.w / np.maximum(depth, 1e-6), 0.0), inside


def central_occlusion(np, cam, ball_center, radius, occ_v, occ_t, ss, zone=0.7):
    """Share of the central zone (r <= zone of the disc radius) and of the whole disc hidden by geometry."""
    box, (cx, cy), ray, disc, t = disc_samples(np, cam, ball_center, radius, ss, margin=1.02)
    x0, y0, x1, y1 = box
    gy, gx = np.mgrid[0:(y1 - y0) * ss, 0:(x1 - x0) * ss]
    spx, spy = x0 + (gx + 0.5) / ss, y0 + (gy + 0.5) / ss
    R = math.tan(math.asin(radius / math.dist(ball_center, cam.eye))) * cam.k * cam.w
    centre = disc & ((spx - cx) ** 2 + (spy - cy) ** 2 <= (zone * R) ** 2)
    # only geometry nearer than the far side of the ball can hide it
    depth = (occ_v - np.asarray(cam.eye)) @ np.asarray(cam.fwd)
    far = float((np.asarray(ball_center) - np.asarray(cam.eye)) @ np.asarray(cam.fwd)) + radius
    occ_t = occ_t[depth[occ_t].min(axis=1) < far]
    _, zbuf = raster(np, cam, occ_v, occ_t, box, ss, depth=True)
    hidden = disc & (zbuf < t)
    return (float((hidden & centre).sum() / max(1, centre.sum())), float(hidden.sum() / max(1, disc.sum())),
            int(centre.sum()), R)


def round5_report(np, w, rig, spec, contract, model, bufs, scale, center, frames=(288, 365, 381, 432),
                  sweep=range(288, 433), width=960):
    """Round 5 numbers: ray sweep, intersections, chain, staircase, budgets, layer parity."""
    out = {}
    hero = model["ornaments"]["polished"]
    ball_c = tuple(hero["center"][i] + center[i] for i in range(3))
    r = hero["radius"]
    name = w.PREFIX + "ornament_polished"
    pol = bufs[name]
    lo, hi = hero["parts"]["ball"]
    sub = {k: b for k, b in bufs.items() if k != name}
    hw = w.Buf("hardware")
    hw.verts = pol.verts
    hw.faces = pol.faces[hi:]
    hw.mats = pol.mats[hi:]
    sub["hardware"] = hw
    occ_v, occ_t = triangles(np, sub, center)
    tree_v, tree_t = triangles(np, {k: b for k, b in bufs.items() if k != name}, center)
    # 1. camera rays to the ball, every frame 288..432: the central zone against
    # everything (tree and the ball's own hanger), the whole disc against the tree
    rows = []
    for f in sweep:
        cam = Camera(rig, spec, contract, f, width, width * 9 // 16)
        ss = 2 if math.tan(math.asin(r / math.dist(ball_c, cam.eye))) * cam.k * cam.w > 60 else 4
        c_occ, _, n, R = central_occlusion(np, cam, ball_c, r, occ_v, occ_t, ss)
        _, d_occ, _, _ = central_occlusion(np, cam, ball_c, r, tree_v, tree_t, ss)
        rows.append((f, c_occ, d_occ, n, R))
    worst = max(rows, key=lambda x: (x[1], x[2]))
    out["sweep"] = {"frames": [sweep[0], sweep[-1]], "count": len(rows),
                    "central_zone": 0.7, "worst_central": round(worst[1], 6), "worst_central_frame": worst[0],
                    "worst_disc_by_tree": round(max(x[2] for x in rows), 6),
                    "worst_disc_frame": max(rows, key=lambda x: x[2])[0],
                    "samples_min": min(x[3] for x in rows)}
    # 2. intersections
    needles = bufs[w.PREFIX + "spruce_needles"]
    n_ball, c_ball = needle_sphere_hits(np, needles, hero["center"], r)
    n_hook, c_hook = needle_capsule_hits(np, needles, hero["hook"], w.HOOK[0])
    n_eye, c_eye = needle_capsule_hits(np, needles, hero["eyelet"], w.EYELET[0])
    out["intersections"] = {"needles_through_ball": n_ball, "needle_ball_clearance_mm": round(c_ball * 1000, 3),
                            "needles_through_hook": n_hook, "needle_hook_clearance_mm": round(c_hook * 1000, 3),
                            "needles_through_eyelet": n_eye, "needle_eyelet_clearance_mm": round(c_eye * 1000, 3)}
    # 3. chain gaps, and the largest magnification at which each contact is in frame
    gaps = chain_mesh(np, w, model, bufs, scale)
    ch = hero["chain"]
    spots = {"carrier_hook": ch["support_point"],
             "hook_eyelet": (hero["center"][0], hero["center"][1], hero["center"][2] + r + w.CAP[0] + w.EYELET[2]
                             + w.EYELET[3] + w.EYELET[1]),
             "eyelet_cap": (hero["center"][0], hero["center"][1], hero["center"][2] + r + w.CAP[0]),
             "bead_glass": (hero["center"][0] + w.CAP_BEAD[0], hero["center"][1], hero["cap"][0])}
    zoom = {}
    for key, p in spots.items():
        pw = np.asarray([[p[i] + center[i] for i in range(3)]])
        best = (0.0, None)
        for f in sweep:
            cam = Camera(rig, spec, contract, f, width, width * 9 // 16)
            k, inside = visible_scale(np, cam, pw)
            if inside[0] and k[0] > best[0]:
                best = (float(k[0]), f)
        zoom[key] = best
    out["chain"] = {k: {"mesh_mm": round(gaps[k] * 1000, 4), "px_at_max_zoom": round(abs(gaps[k]) * zoom[k][0], 4),
                        "max_zoom_frame": zoom[k][1], "px_per_mm": round(zoom[k][0] / 1000, 3)}
                    for k in spots}
    out["chain"]["hook_into_bark_mm"] = round(gaps["hook_into_bark"] * 1000, 4)
    out["support_gap_design_mm"] = round(ch["support_gap"] * 1000, 4)
    # 4. staircase: largest chord sag of each faceted part on screen, frames 1..432 where in frame
    kz, kr = scale["scale_z"], scale["scale_r"]
    allf = list(range(1, sweep[-1] + 1))
    cams = [Camera(rig, spec, contract, f, width, width * 9 // 16) for f in allf]

    def zoom_of(pts):
        best = 0.0
        P = np.asarray(pts, dtype=np.float64)
        for cam in cams:
            k, inside = visible_scale(np, cam, P)
            if inside.any():
                best = max(best, float(k[inside].max()))
        return best

    def world(pts):
        return [(x * kr + center[0], y * kr + center[1], z * kz + center[2]) for x, y, z in pts]
    near_keys = {(it["order"],) + tuple(it["key"]) for it in model.get("near_items", [])}
    stair = {}
    stair["ball"] = zoom_of([ball_c]) * r * (1 - math.cos(math.pi / w.HERO_SEGMENTS[0]))
    stair["cap_bead"] = zoom_of([ball_c]) * w.CAP_BEAD[1] * (1 - math.cos(math.pi / 8))
    stair["hook_wire"] = zoom_of([tuple(q[i] + center[i] for i in range(3)) for q in hero["hook"]]) * \
        max(w.HOOK[0] * (1 - math.cos(math.pi / w.WIRE_SIDES)), w.HOOK[1] * (1 - math.cos(math.radians(3.0))))
    stair["eyelet_wire"] = zoom_of([tuple(q[i] + center[i] for i in range(3)) for q in hero["eyelet"]]) * \
        max(w.EYELET[0] * (1 - math.cos(math.pi / w.WIRE_SIDES)), w.EYELET[1] * (1 - math.cos(math.radians(3.0))))
    groups = {"near_shoots": [], "far_wood": [], "carrier": []}
    for it in model["branches"] + model["twigs"] + model.get("near_small", []):
        key = (it["order"],) + tuple(it["key"])
        if it.get("carrier"):
            g, sides = "carrier", it.get("sides", w.CARRIER_SIDES)
        elif key in near_keys:
            g, sides = "near_shoots", it.get("sides", w.SHOOT_SIDES[it["order"]])
        else:
            g, sides = "far_wood", {1: 6, 2: 4, 3: 3}[it["order"]]
        groups[g].append((it, sides))
    for g, items in groups.items():
        worst = 0.0
        for it, sides in items:
            pts = world(it["line"].points)
            if g == "far_wood":                 # unchanged since round 4: one bound per branch
                worst = max(worst, zoom_of(pts) * max(it["line"].radii) * (1 - math.cos(math.pi / sides)))
                continue
            for q, rad in zip(pts, it["line"].radii):
                worst = max(worst, zoom_of([q]) * rad * (1 - math.cos(math.pi / sides)))
        stair[g] = worst
    # near needles: the polyline of the bent axis against the true parabola
    fine = model.get("near_fine", set())
    bend_px = 0.0
    for tf in model.get("near_tufts", []):
        p = world([tf[0]])
        k = zoom_of(p)
        du = 1.0 / 3.0 if tf[-1] in fine else 0.5
        bend_px = max(bend_px, k * tf[4] * 1.12 * w.NEAR_BEND[1] * du * du / 4.0)
    stair["near_needle_bend"] = bend_px
    out["staircase_px"] = {k: round(v, 4) for k, v in stair.items()}
    # 5. budgets of the two layers
    wood = bufs[w.PREFIX + "spruce_wood"]
    near_tris = sum(len(f) - 2 for f, m_ in zip(needles.faces, needles.mats) if m_ == 1)
    far_tris = sum(len(f) - 2 for f, m_ in zip(needles.faces, needles.mats) if m_ == 0)
    shoot_tris = 0
    for it, sides in groups["near_shoots"] + groups["carrier"]:
        n = len(it["line"].points)
        shoot_tris += 2 * sides * (n - 1) + sides
    stats = {k: w.mesh_stats(b) for k, b in bufs.items()}
    out["budget"] = {"near_needles_tris": near_tris, "near_shoot_tris": shoot_tris,
                     "far_needles_tris": far_tris, "far_wood_tris": stats[w.PREFIX + "spruce_wood"]["tris"] - shoot_tris,
                     "near_tufts": len(model.get("near_tufts", [])), "far_tufts": len(model["tufts"]) - len(model.get("near_tufts", [])),
                     "near_branches": len(model.get("near_units", [])), "near_fine_tufts": len(fine),
                     "total_tris": sum(s["tris"] for s in stats.values()),
                     "mesh_mb": round(sum(s["data_bytes"] + s["cache_bytes"] for s in stats.values()) / 1e6, 2)}
    out["ranking_top"] = [[round(L, 1), f, list(k)] for L, f, k in model.get("near_ranking", [])[:w.NEAR_BRANCHES]]
    # 6. compared frames
    table = {}
    for f in frames:
        cam = Camera(rig, spec, contract, f, width, width * 9 // 16)
        row = dict(next(({"central_occlusion": round(x[1], 6), "disc_occlusion_by_tree": round(x[2], 6),
                          "disc_radius_px": round(x[4], 2)} for x in rows if x[0] == f), {}))
        px, py, d = cam.project(np, np.asarray([ball_c]))
        row["center_px"] = [round(float(px[0]), 1), round(float(py[0]), 1)]
        tp = np.asarray([[tf[0][0] * kr + center[0], tf[0][1] * kr + center[1], tf[0][2] * kz + center[2]]
                         for tf in model["tufts"]])
        k, inside = visible_scale(np, cam, tp)
        ln = np.asarray([tf[4] for tf in model["tufts"]]) * k
        own = np.asarray([tf[-1] in {t[-1] for t in model.get("near_tufts", [])} for tf in model["tufts"]])
        row["near_tufts_in_frame"] = int((inside & own).sum())
        row["far_tufts_in_frame"] = int((inside & ~own).sum())
        row["near_needle_px_median"] = round(float(np.median(ln[inside & own])), 1) if (inside & own).any() else None
        row["far_blade_px_max"] = round(float(ln[inside & ~own].max()), 1) if (inside & ~own).any() else None
        hk, hin = visible_scale(np, cam, np.asarray([tuple(q[i] + center[i] for i in range(3)) for q in hero["hook"]]))
        row["hook_in_frame_share"] = round(float(hin.mean()), 3)
        row["hook_px_per_mm"] = round(float(hk[hin].max()) / 1000, 3) if hin.any() else None
        table[f] = row
    out["frames"] = table
    return out


def layer_parity(np, w, model, seed, samples=40, dirs=18, res=0.00015):
    """Mean silhouette area of the near needles over the rows they replace, on real near tufts."""
    import random as _random
    near = model.get("near_tufts", [])
    if not near:
        return None
    pick = _random.Random(7).sample(near, min(samples, len(near)))
    ratios = []
    for tf in pick:
        a, b = w.Buf("rows"), w.Buf("near")
        w._needle_rows(a, [tf], seed)
        w._needles_near(b, [tf], seed)
        ra = np.mean([_ortho_area(np, a, d, res) for d in _sphere_dirs(np, dirs)])
        rb = np.mean([_ortho_area(np, b, d, res) for d in _sphere_dirs(np, dirs)])
        ratios.append(rb / ra)
    r = np.asarray(ratios)
    return {"tufts": len(r), "mean": round(float(r.mean()), 3), "p10": round(float(np.percentile(r, 10)), 3),
            "p90": round(float(np.percentile(r, 90)), 3)}


def _sphere_dirs(np, n):
    i = np.arange(n) + 0.5
    z = 1 - 2 * i / n
    rr = np.sqrt(np.maximum(0, 1 - z * z))
    th = i * math.pi * (3 - math.sqrt(5))
    return np.stack([rr * np.cos(th), rr * np.sin(th), z], axis=1)


def _ortho_area(np, buf, d, res):
    """Union area (m^2) of a buffer's triangles projected along d (orthographic raster)."""
    d = d / np.linalg.norm(d)
    a = np.array([1.0, 0, 0]) if abs(d[0]) < 0.9 else np.array([0, 1.0, 0])
    u = np.cross(d, a)
    u /= np.linalg.norm(u)
    v = np.cross(d, u)
    V = np.asarray(buf.verts, dtype=np.float64)
    X, Y = V @ u, V @ v
    x0, y0 = X.min() - res, Y.min() - res
    gw, gh = int((X.max() - x0) / res) + 2, int((Y.max() - y0) / res) + 2
    img = np.zeros((gh, gw), dtype=bool)
    for f in buf.faces:
        for i in range(1, len(f) - 1):
            idx = [f[0], f[i], f[i + 1]]
            tx, ty = (X[idx] - x0) / res, (Y[idx] - y0) / res
            lx, hx = max(0, int(tx.min())), min(gw - 1, int(math.ceil(tx.max())))
            ly, hy = max(0, int(ty.min())), min(gh - 1, int(math.ceil(ty.max())))
            area = (tx[1] - tx[0]) * (ty[2] - ty[0]) - (tx[2] - tx[0]) * (ty[1] - ty[0])
            if hx < lx or hy < ly or abs(area) < 1e-12:
                continue
            gy, gx = np.mgrid[ly:hy + 1, lx:hx + 1]
            px, py = gx + 0.5, gy + 0.5
            s = np.sign(area)
            w0 = ((tx[1] - tx[0]) * (py - ty[0]) - (ty[1] - ty[0]) * (px - tx[0])) * s
            w1 = ((tx[2] - tx[1]) * (py - ty[1]) - (ty[2] - ty[1]) * (px - tx[1])) * s
            w2 = ((tx[0] - tx[2]) * (py - ty[2]) - (ty[0] - ty[2]) * (px - tx[2])) * s
            img[ly:hy + 1, lx:hx + 1] |= (w0 >= 0) & (w1 >= 0) & (w2 >= 0)
    return img.sum() * res * res


def shoot_readability(np, cam, model, bufs, scale, center, w, ss=2):
    """Share of the near shoots' image that no needle covers (brown shows between the needles)."""
    near_keys = {(it["order"],) + tuple(it["key"]) for it in model.get("near_items", [])}
    kz, kr = scale["scale_z"], scale["scale_r"]
    shoots = w.Buf("shoots")
    for it in model.get("near_items", []):
        if it.get("carrier") or it["order"] == 1:
            continue
        w.tube(shoots, it["line"].points, it["line"].radii, it.get("sides", w.SHOOT_SIDES[it["order"]]))
    shoots.verts = [(x * kr, y * kr, z * kz) for x, y, z in shoots.verts]
    shoots.mats = [0] * len(shoots.faces)
    sv, st = triangles(np, {"s": shoots}, center)
    nv, nt = triangles(np, {"n": bufs[w.PREFIX + "spruce_needles"]}, center)
    px, py, d = cam.project(np, sv)
    ok = (d > 0.05) & (px > 0) & (px < cam.w) & (py > 0) & (py < cam.h)
    if not ok.any():
        return None
    box = (max(0, int(px[ok].min())), max(0, int(py[ok].min())), min(cam.w, int(px[ok].max()) + 1),
           min(cam.h, int(py[ok].max()) + 1))
    cov, z_s = raster(np, cam, sv, st, box, ss, depth=True)
    _, z_n = raster(np, cam, nv, nt, box, ss, depth=True)
    seen = cov & (z_n >= z_s)
    return round(float(seen.sum() / max(1, cov.sum())), 4)


def read_png(np, path, rows=None):
    """Pixels of a non-interlaced 8/16 bit grey, grey+alpha, RGB or RGBA PNG.

    Returns an array (rows, width, channels) on the 0..255 scale; ``rows``
    stops decoding after that many rows (the filters only look upward).
    """
    data = Path(path).read_bytes()
    if data[:8] != b"\x89PNG\r\n\x1a\n":
        raise ValueError("%s is not a PNG" % path)
    pos, head, idat = 8, None, []
    while pos + 8 <= len(data):
        size = int.from_bytes(data[pos:pos + 4], "big")
        kind, body = data[pos + 4:pos + 8], data[pos + 8:pos + 8 + size]
        pos += size + 12
        if kind == b"IHDR":
            head = body
        elif kind == b"IDAT":
            idat.append(body)
        elif kind == b"IEND":
            break
    width, height = int.from_bytes(head[0:4], "big"), int.from_bytes(head[4:8], "big")
    depth, ctype, interlace = head[8], head[9], head[12]
    if interlace or depth not in (8, 16) or ctype not in (0, 2, 4, 6):
        raise ValueError("unsupported PNG: depth %d, colour type %d, interlace %d" % (depth, ctype, interlace))
    channels = {0: 1, 2: 3, 4: 2, 6: 4}[ctype]
    bpp = channels * depth // 8
    stride = width * bpp
    raw = zlib.decompress(b"".join(idat))
    rows = height if rows is None else min(height, rows)
    out = np.zeros((rows, stride), np.int64)
    prev = np.zeros(stride, np.int64)
    for y in range(rows):
        start = y * (stride + 1)
        kind = raw[start]
        line = np.frombuffer(raw, np.uint8, stride, start + 1).astype(np.int64)
        if kind == 0:
            cur = line
        elif kind == 1:                  # Sub: running sum per byte lane
            cur = np.empty_like(line)
            for lane in range(bpp):
                cur[lane::bpp] = np.cumsum(line[lane::bpp]) & 255
        elif kind == 2:                  # Up
            cur = (line + prev) & 255
        elif kind in (3, 4):             # Average, Paeth: sequential
            cur = line.tolist()
            up = prev.tolist()
            for i in range(stride):
                a = cur[i - bpp] if i >= bpp else 0
                b = up[i]
                if kind == 3:
                    cur[i] = (cur[i] + (a + b) // 2) & 255
                else:
                    c = up[i - bpp] if i >= bpp else 0
                    pa, pb, pc = abs(b - c), abs(a - c), abs(a + b - 2 * c)
                    cur[i] = (cur[i] + (a if pa <= pb and pa <= pc else b if pb <= pc else c)) & 255
            cur = np.array(cur, np.int64)
        else:
            raise ValueError("bad PNG filter %d in row %d" % (kind, y))
        out[y] = cur
        prev = cur
    if depth == 16:
        out = (out[:, 0::2] * 256 + out[:, 1::2]) / 257.0
    return out.reshape(rows, width, channels).astype(np.float64)


def gray_l(np, rgb):
    """8-bit grey as Pillow's RGB -> L conversion (ITU-R 601-2 weights)."""
    q = np.round(rgb).astype(np.int64)
    return (q[..., 0] * 19595 + q[..., 1] * 38470 + q[..., 2] * 7471 + 0x8000) >> 16


def region_stats(np, path, at=None):
    """Medians of the pixels within the radius around the point (see --image)."""
    head = Path(path).read_bytes()[16:24]
    width, height = int.from_bytes(head[0:4], "big"), int.from_bytes(head[4:8], "big")
    k = width / REGION[3]
    if at is None:
        at = (REGION[0] * k, REGION[1] * k, REGION[2] * k)
    cx, cy, r = at
    box = [int(round(v * k)) for v in NEEDLE_BOX]
    img = read_png(np, path, rows=max(int(math.floor(cy + r)) + 1, min(height, box[3] + 1)))
    ys, xs = np.mgrid[0:img.shape[0], 0:width]
    pick = img[(xs - cx) ** 2 + (ys - cy) ** 2 <= r * r]
    if pick.shape[-1] in (1, 2):
        rgb = np.repeat(pick[:, :1], 3, axis=1)
    else:
        rgb = pick[:, :3]
    luma = (299 * rgb[:, 0] + 587 * rgb[:, 1] + 114 * rgb[:, 2]) / 1000.0
    full = img if img.shape[-1] >= 3 else np.repeat(img[..., :1], 3, axis=-1)
    patch = gray_l(np, full[box[1]:box[3] + 1, box[0]:box[2] + 1, :3])
    return {"image": str(path), "size": [width, height], "at": [round(v, 2) for v in at],
            "needle_box": box, "needle_dark_share": round(float((patch < 12).mean()), 4) if patch.size else None,
            "needle_gray_median": float(np.median(patch)) if patch.size else None,
            "pixels": int(len(rgb)),
            "median_rgb": [float(np.median(rgb[:, i])) for i in range(3)],
            "median_luma": float(np.median(luma)), "median_mean": float(np.median(rgb.mean(axis=1))),
            "mean_luma": round(float(luma.mean()), 2)}


def main(argv=None, module=None, density=None, quiet=False):
    import numpy as np
    ap = argparse.ArgumentParser()
    ap.add_argument("--frames", type=int, nargs="+", default=ACCEPT)
    ap.add_argument("--module", type=Path, default=HERE / "build.py")
    ap.add_argument("--width", type=int, default=960)
    ap.add_argument("--ss", type=int, default=3)
    ap.add_argument("--png", type=Path)
    ap.add_argument("--variant", help="density preset of build.VARIANTS, e.g. fat or shoots")
    ap.add_argument("--image", type=Path, help="rendered PNG: medians of the region (see --at)")
    ap.add_argument("--round5", action="store_true",
                    help="round 5 report: ray sweep 288..432, intersections, chain, staircase, budgets")
    ap.add_argument("--at", type=float, nargs=3, metavar=("X", "Y", "R"),
                    help="region centre and radius in px of the image (default: frame 279 ball)")
    opt = ap.parse_args(argv)
    if opt.image:
        report = region_stats(np, opt.image, tuple(opt.at) if opt.at else None)
        if not quiet:
            print(json.dumps(report, indent=1))
        return report
    w = module or load(opt.module.resolve())
    rig = load(HERE / "build.py")
    spec = json.loads((ROOT / "spec" / "shot.json").read_text(encoding="utf8"))
    contract = rig.load_contract(ROOT)
    front = w.front_azimuth(spec, contract)
    period = spec["frames"] / spec["fps"]
    density = density or (w.VARIANTS[opt.variant] if opt.variant else None)
    cams = w.hero_cameras(spec, contract) if hasattr(w, "hero_cameras") else None
    model = call(w.tree_model, spec["seed"], front=front, period=period, spec=spec, density=density,
                 pose=contract.pose, cams=cams)
    bufs, scale = call(w.tree_buffers, model, spec["seed"], spec=spec)
    center = getattr(w, "tree_center", lambda s: w.TREE_CENTER)(spec)
    height = getattr(w, "tree_height", lambda s: w.TREE_HEIGHT)(spec)
    ball = model["ornaments"]["polished"]
    ball_c = tuple(ball["center"][i] + center[i] for i in range(3))
    stats = {k: w.mesh_stats(b) for k, b in bufs.items()}
    hero_name = w.PREFIX + "ornament_polished"
    top = ball["center"][2] + ball["radius"]
    report = {"module": str(opt.module.name), "variant": opt.variant or "default",
              "ball_center_world": [round(v, 4) for v in ball_c], "ball_radius": ball["radius"],
              "tris": sum(s["tris"] for s in stats.values()),
              "tris_by_object": {k: s["tris"] for k, s in stats.items()},
              "mesh_mb": round(sum(s["data_bytes"] + s["cache_bytes"] for s in stats.values()) / 1e6, 2),
              "needle_clearance_mm": round(1000 * needle_clearance(np, bufs, center, ball_c, ball["radius"],
                                                                   w.PREFIX), 2),
              "frames": {}}
    if opt.png:
        opt.png.mkdir(parents=True, exist_ok=True)
    kz, kr = scale["scale_z"], scale["scale_r"]
    bulbs = [{"center": (b["center"][0] * kr + center[0], b["center"][1] * kr + center[1],
                         b["center"][2] * kz + center[2])} for b in model["bulbs"]]
    all_v, all_t = triangles(np, bufs, center)
    occ_v, occ_t = triangles(np, bufs, center, skip={hero_name})

    def is_cap(name, f, m, buf):
        if name != hero_name or m != 1:
            return False
        pts = [buf.verts[i] for i in f]
        return all(math.hypot(p[0] - ball["center"][0], p[1] - ball["center"][1]) < 0.022
                   and top - 0.01 < p[2] < top + 0.0125 for p in pts)
    cap_v, cap_t = triangles(np, bufs, center, keep=is_cap)
    limbs = w.Buf(w.PREFIX + "limbs")
    for item in model["branches"] + model["twigs"]:
        w.tube(limbs, item["line"].points, item["line"].radii, {1: 6, 2: 4}.get(item["order"], 3))
    limbs.verts = [(x * kr, y * kr, z * kz) for x, y, z in limbs.verts]
    parts = {k: b for k, b in bufs.items() if k != w.PREFIX + "spruce_wood"}
    parts[limbs.name] = limbs
    cover_v, cover_t = triangles(np, parts, center)
    needle_name = w.PREFIX + "spruce_needles"
    needle_v, needle_t = triangles(np, {needle_name: bufs[needle_name]}, center)
    rough = getattr(w, "HERO_ROUGHNESS", 0.07)
    last = rig.continuity(spec)["marks"]["closeup_last"]
    if opt.round5:
        report["round5"] = round5_report(np, w, rig, spec, contract, model, bufs, scale, center,
                                         frames=tuple(opt.frames), width=opt.width)
        report["round5"]["layer_parity"] = layer_parity(np, w, model, spec["seed"])
        report["round5"]["shoot_readable"] = {f: shoot_readability(
            np, Camera(rig, spec, contract, f, opt.width, opt.width * 9 // 16), model, bufs, scale, center, w)
            for f in opt.frames if f > spec["frames"]}
    for f in opt.frames:
        cam = Camera(rig, spec, contract, f, opt.width, opt.width * 9 // 16)
        row = ball_metrics(np, cam, ball_c, ball["radius"], occ_v, occ_t, cap_v, cap_t, opt.ss)
        row.update(window_reflection(np, cam, ball_c, ball["radius"], occ_v, occ_t))
        spots = []
        row.update(glints(np, cam, ball_c, ball["radius"], bulbs, spots))
        big = row["diameter_px"] > 120
        ss = 2 if big else 4
        row["rim"] = rim_contact(np, cam, ball_c, ball["radius"], needle_v, needle_t, ss,
                                 rig.HALO[0], rig.HALO[1], rig.HALO_ARC)
        row["rim_3px_25cm"] = rim_contact(np, cam, ball_c, ball["radius"], needle_v, needle_t, ss,
                                          None, 0.25, rig.HALO_ARC, gap_px=3.0)
        row["rim_3px_all"] = rim_contact(np, cam, ball_c, ball["radius"], needle_v, needle_t, ss,
                                         None, 99.0, rig.HALO_ARC, gap_px=3.0)
        row["lamps"] = lamp_levels(w, model["bulbs"], f, spec["fps"])
        if f > spec["frames"]:
            row["posts"] = window_posts(np, cam, ball_c, ball["radius"], occ_v, occ_t, spec, rough, spots)
        if f == last:
            row["free_zone"] = free_zone(np, cam, ball_c, ball["radius"], occ_v, occ_t, occ_v, occ_t,
                                         spots, ZONE)
        if f <= spec["frames"]:
            row.update(crown_gaps(np, cam, all_v, all_t, center, height, opt.ss, opt.png, f))
            row["trunk_seen"] = trunk_exposure(np, w, cam, model, scale, center, cover_v, cover_t, opt.ss)
        report["frames"][f] = row
    if not quiet:
        print(json.dumps(report, indent=1))
    return report


if __name__ == "__main__":
    main()
