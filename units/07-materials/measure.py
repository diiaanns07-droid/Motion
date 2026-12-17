"""Round 2 measurements for unit 07 (calculation, not a render).

    python units/07-materials/measure.py
    python units/07-materials/measure.py --baseline build/07-materials/materials_r1.py

Prints the tables quoted in NOTES.md: glass stacks for 1, 2 and 4 optical
surfaces, board and panel joints on synthetic geometry that carries the
attributes of unit 05 (05_element, 05_rand, metre UVMap), stone veins across
the island edge, sub-pixel relief per material at 960 and 1920 px and screen
motion for frames 173-174 and 279-280. Values come from emulate.py and from
core/contract.py; nothing here runs Blender. With --baseline the same tables
are printed for an older materials.py (e.g. the round 1 file from git).
"""
import argparse
import importlib.util
import json
import math
import sys
import zlib
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(ROOT / "core"))
import bpy_mock  # noqa: E402
import emulate as E  # noqa: E402
import contract  # noqa: E402

SPEC = json.loads((ROOT / "spec" / "shot.json").read_text(encoding="utf8"))
# Round 2 values when an older spec has no continuity block (from tasks/direction.md).
CONTINUITY = dict({"veneer_target": [1.50, 5.6, 1.00], "hero": {"center": [3.40, 2.38, 1.34], "radius": 0.085}},
                  **SPEC.get("continuity", {}))
WIDTHS = (960, 1920)
PIXEL_ANGLE = SPEC["camera"]["sensor"] / SPEC["camera"]["lens"]      # image width / depth


def load_module(path):
    loader = importlib.util.spec_from_file_location("unit07_measure_%d" % zlib.crc32(str(path).encode()), path)
    module = importlib.util.module_from_spec(loader)
    loader.loader.exec_module(module)
    return module


def load(path):
    module = load_module(path)
    return module, module.make_materials(bpy_mock.Bpy("4.2"), SPEC)


def hash01(*keys):
    return zlib.crc32(":".join(map(str, keys)).encode()) / 0xFFFFFFFF


# ------------------------------------------------------------------ glass
def plane_response(mat, degrees, ray):
    th = math.radians(degrees)
    s = E.Sample(np.zeros((1, 3)), (0.0, -1.0, 0.0), (0.0, -math.cos(th), math.sin(th)), ray=ray)
    w = E.closure_weights(mat, s)
    lum = lambda key: float(E.luminance(w[key])[0]) if key in w else 0.0
    return lum("glossy"), lum("transparent")


def stack(r, t, n):
    """Incoherent stack of n identical symmetric surfaces (adding method)."""
    R, T = r, t
    for _ in range(n - 1):
        R, T = R + T * T * r / (1.0 - R * r), T * t / (1.0 - R * r)
    return R, T


def fresnel_pane(degrees, n=1.52):
    """Exact unpolarised reflectance of one clear pane (two interfaces, incoherent)."""
    c = math.cos(math.radians(degrees))
    ct = math.sqrt(1.0 - (1.0 - c * c) / (n * n))
    out = []
    for a, b in ((c - n * ct, c + n * ct), (n * c - ct, n * c + ct)):
        r = (a / b) ** 2
        out.append(2.0 * r / (1.0 + r))
    return sum(out) / 2.0


def frame_angles(frame):
    """Incidence on the y = 0 glass along the image centre row at u = 0, 0.5, 1."""
    c = SPEC["camera"]
    shift = contract.pose(frame)[3]
    return [math.degrees(math.atan(abs((u - 0.5 + shift) * c["sensor"] / c["lens"]))) for u in (0.0, 0.5, 1.0)]


def glass_table(mats, label):
    print("\n### Glass, %s: one response per optical surface" % label)
    print("| angle | ray | r surface | t surface | 1 surface R/T | 2 surfaces R/T (target) | 4 surfaces R/T (old boxes) | T/R 2 vs 4 | exact pane r |")
    print("|---|---|---|---|---|---|---|---|---|")
    rows = {}
    for deg in (0, 35, 65):
        for ray in ("camera", "shadow"):
            r, t = plane_response(mats["glass"], deg, ray)
            one, two, four = stack(r, t, 1), stack(r, t, 2), stack(r, t, 4)
            rows[(deg, ray)] = (r, t, two, four)
            ratio = ("%.2f vs %.2f" % (two[1] / two[0], four[1] / four[0])) if r > 0 else "no reflection"
            print("| %d° | %s | %.4f | %.4f | %.3f / %.3f | %.3f / %.3f | %.3f / %.3f | %s | %.4f |" % (
                deg, ray, r, t, one[0], one[1], two[0], two[1], four[0], four[1], ratio, fresnel_pane(deg)))
    for frame in (173, 279):
        print("frame %d, incidence on the centre row at u = 0 / 0.5 / 1: %s" % (
            frame, " / ".join("%.1f°" % a for a in frame_angles(frame))))
    return rows


# ------------------------------------------------------------- 05-like parts
def floor_parts(xs, ys, seed=7):
    """Boards along Y in rows across X, like unit 05: id from 1, rand, metre UV + offset."""
    width, gap = 0.19, 0.002
    elem = np.zeros(len(xs))
    rand = np.zeros(len(xs))
    uv = np.zeros((len(xs), 2))
    edge = np.full(len(xs), np.inf)
    part = 0
    for row in range(-8, 8):
        x0 = row * (width + gap)
        y = 0.0
        k = 0
        while y < 7.0:
            length = 1.1 + 1.0 * hash01(seed, row, k)
            part += 1
            inside = (xs >= x0) & (xs < x0 + width) & (ys >= y) & (ys < y + length)
            elem[inside] = part
            rand[inside] = hash01(seed, "rand", row, k)
            uv[inside] = np.stack([xs[inside], ys[inside]], 1) + [10 * hash01(seed, "u", row, k),
                                                                   10 * hash01(seed, "v", row, k)]
            d = np.minimum.reduce([xs - x0, x0 + width - xs, ys - y, y + length - ys])
            edge[inside] = d[inside]
            y += length + gap
            k += 1
    return {"05_element": elem, "05_rand": rand, "UVMap": uv}, edge


def wall_parts(xs, zs, seed=11):
    """Veneer panels on the back wall from x = -0.72, 0.6 m wide, consecutive ids."""
    x0, width, gap = -0.72, 0.6, 0.004
    elem = np.zeros(len(xs))
    rand = np.zeros(len(xs))
    uv = np.zeros((len(xs), 2))
    for k in range(12):
        a = x0 + k * (width + gap)
        inside = (xs >= a) & (xs < a + width)
        elem[inside] = k + 1
        rand[inside] = hash01(seed, k)
        uv[inside] = np.stack([xs[inside], zs[inside]], 1) + [10 * hash01(seed, "u", k), 10 * hash01(seed, "v", k)]
    return {"05_element": elem, "05_rand": rand, "UVMap": uv}


def circular_spread(delta):
    """1 - |mean(exp(2 pi i delta))|: 0 when a ring pattern continues, ~1 when it restarts."""
    return float(1.0 - abs(np.mean(np.exp(2j * np.pi * delta))))


def ring_phase(mat, P, normal, attrs):
    return E.labelled(mat, E.Sample(P, normal, attrs=attrs), "growth ring 0..1")


def restart(mat, pa, pb, normal, aa, ab, keep=None):
    """How much the wood pattern restarts between two lines of points: the circular
    spread of the ring phase when rings are drawn, else 1 - corr of the figure streaks
    (round 4 leaves the sub-pixel rings out)."""
    labels = {n.label for n in mat.node_tree.nodes}
    if "growth ring 0..1" in labels:
        ra, rb = ring_phase(mat, pa, normal, aa), ring_phase(mat, pb, normal, ab)
        delta = rb - ra
        return circular_spread(delta if keep is None else delta[keep])
    va = E.labelled(mat, E.Sample(pa, normal, attrs=aa), "figure streaks")
    vb = E.labelled(mat, E.Sample(pb, normal, attrs=ab), "figure streaks")
    if keep is not None:
        va, vb = va[keep], vb[keep]
    return float(1.0 - np.corrcoef(va, vb)[0, 1])


def joint_table(mats, label):
    print("\n### Joints, %s (synthetic unit-05 parts with 05_element, 05_rand, UVMap)" % label)
    print("| place | samples | pattern restart across the line (ring-phase spread, or 1 - corr of streaks) | "
          "mean abs lum step |")
    print("|---|---|---|---|")
    mat = mats["parquet"]
    ys = np.arange(2.7, 5.5, 0.004)
    rows = {}
    for name, offsets in (("board side joints (3 mm apart)", (0.1895, 0.1925)),
                          ("inside one board (3 mm apart)", (0.090, 0.093))):
        spreads, steps, count = [], [], 0
        for row in range(-5, 5):
            x0 = row * 0.192
            pts = [np.stack([np.full_like(ys, x0 + o), ys, np.zeros_like(ys)], 1) for o in offsets]
            att = [floor_parts(q[:, 0], q[:, 1])[0] for q in pts]
            keep = (att[0]["05_element"] > 0) & (att[1]["05_element"] > 0)
            la, lb = (E.luminance(E.bsdf_values(mat, E.Sample(q, (0, 0, 1), attrs=a))["Base Color"])
                      for q, a in zip(pts, att))
            spreads.append(restart(mat, pts[0], pts[1], (0, 0, 1), att[0], att[1], keep))
            steps.append(float(np.mean(np.abs(lb - la)[keep])))
            count += int(keep.sum())
        rows[name] = (float(np.mean(spreads)), float(np.mean(steps)))
        print("| parquet, %s | %d | %.2f | %.4f |" % (name, count, rows[name][0], rows[name][1]))
    oak = mats["oak"]
    zs = np.arange(0.6, 2.4, 0.004)
    for name, offsets in (("panel joints (5 mm apart)", (-0.0025, 0.0025)),
                          ("inside one panel (5 mm apart)", (0.2, 0.205))):
        spreads, steps = [], []
        for k in range(1, 7):
            xj = -0.72 + k * 0.604 - 0.002
            pts = [np.stack([np.full_like(zs, xj + o), np.full_like(zs, 5.6), zs], 1) for o in offsets]
            att = [wall_parts(q[:, 0], zs) for q in pts]
            la, lb = (E.luminance(E.bsdf_values(oak, E.Sample(q, (0, -1, 0), attrs=a))["Base Color"])
                      for q, a in zip(pts, att))
            spreads.append(restart(oak, pts[0], pts[1], (0, -1, 0), att[0], att[1]))
            steps.append(float(np.mean(np.abs(lb - la))))
        rows[name] = (float(np.mean(spreads)), float(np.mean(steps)))
        print("| veneer, %s | %d | %.2f | %.4f |" % (name, 6 * len(zs), rows[name][0], rows[name][1]))
    # painted joints where the physical board has none
    xs = np.linspace(-1.0, 1.0, 4001)
    P = np.stack([xs, np.full_like(xs, 4.0), np.zeros_like(xs)], 1)
    attrs, edge = floor_parts(xs, P[:, 1])
    rough = E.bsdf_values(mat, E.Sample(P, (0, 0, 1), attrs=attrs))["Roughness"]
    inside = (edge > 0.004) & (attrs["05_element"] > 0)
    seams = int(np.sum(np.diff((rough[inside] > 0.7).astype(int)) == 1))
    print("painted seams inside physical boards along a 2 m line: %d" % seams)
    shown = "growth ring 0..1" if any(n.label == "growth ring 0..1" for n in mat.node_tree.nodes) else "figure streaks"
    print("neighbours across one side joint (x, y, %s, luminance, part):" % shown)
    for row in (-2, 1):
        x0 = row * 0.192
        for y in (3.31, 4.07):
            vals = []
            for o in (0.1895, 0.1925):
                q = np.array([[x0 + o, y, 0.0]])
                a = floor_parts(q[:, 0], q[:, 1])[0]
                s_ = E.Sample(q, (0, 0, 1), attrs=a)
                vals.append("(%.4f, %.2f) %.2f %.3f #%d" % (x0 + o, y, E.labelled(mat, s_, shown)[0],
                                                            E.luminance(E.bsdf_values(mat, s_)["Base Color"])[0],
                                                            a["05_element"][0]))
            print("  " + " | ".join(vals))
    return rows


# ------------------------------------------------------------------ stone
def stone_table(mats, label):
    print("\n### Stone, %s" % label)
    mat = mats["stone"]
    labels = [lab for lab in ("vein", "island vein", "broad layer", "sharp vein", "hairline")
              if any(n.label == lab for n in mat.node_tree.nodes)]
    # three island edges: top/front, top/end (x = -0.9), front/end (vertical corner)
    t = np.linspace(0.0, 1.0, 3001)
    edges = {"top-front": (np.stack([-3.5 + 2.6 * t, np.full_like(t, 3.0), np.full_like(t, 0.92)], 1),
                           (0, 0, 1), (0, -1, 0), (0, 0.0005, 0), (0, 0, -0.0005)),
             "top-end": (np.stack([np.full_like(t, -0.9), 3.0 + 1.3 * t, np.full_like(t, 0.92)], 1),
                         (0, 0, 1), (1, 0, 0), (-0.0005, 0, 0), (0, 0, -0.0005)),
             "front-end": (np.stack([np.full_like(t, -0.9), np.full_like(t, 3.0), 0.92 * t], 1),
                           (0, -1, 0), (1, 0, 0), (-0.0005, 0, 0), (0, 0.0005, 0))}
    print("| edge | layer | crossings | corr(face A, face B 0.5 mm from the edge) |")
    print("|---|---|---|---|")
    for name, (line, na, nb, da, db) in edges.items():
        for lab in labels:
            va = E.labelled(mat, E.Sample(line + da, na), lab)
            vb = E.labelled(mat, E.Sample(line + db, nb), lab)
            crossings = int(np.sum(np.diff((va > 0.5).astype(int)) == 1))
            corr = float(np.corrcoef(va, vb)[0, 1]) if va.std() > 1e-9 and vb.std() > 1e-9 else float("nan")
            print("| %s | %s | %d | %s |" % (name, lab, crossings, "%.3f" % corr if corr == corr else "no signal"))
    for name, origin, u, v, n, size in (("top", (-3.5, 3.0, 0.92), (1, 0, 0), (0, 1, 0), (0, 0, 1), (2.6, 1.3)),
                                        ("front", (-3.5, 3.0, 0.0), (1, 0, 0), (0, 0, 1), (0, -1, 0), (2.6, 0.92)),
                                        ("end", (-0.9, 3.0, 0.0), (0, 1, 0), (0, 0, 1), (1, 0, 0), (1.3, 0.92)),
                                        ("back wall", (-6.0, 5.6, 0.0), (1, 0, 0), (0, 0, 1), (0, -1, 0), (5.28, 2.8))):
        step = 0.004
        smp, _ = E.plane(origin, u, v, size, (int(size[0] / step), int(size[1] / step)), n)
        parts = ["%s %.2f%%" % (lab, 100 * float((E.labelled(mat, smp, lab) > 0.5).mean())) for lab in labels]
        print("  area share on %-9s %s" % (name, ", ".join(parts)))


# ---------------------------------------------------------- sub-pixel relief
PROBES = {"concrete": ((0.0, 5.6, 1.2), (1, 0, 0), (0, 0, 1), (0, -1, 0), 7.46),
          "oak": ((1.5, 5.6, 1.0), (1, 0, 0), (0, 0, 1), (0, -1, 0), 7.46),
          "stone": ((-2.0, 3.6, 0.92), (1, 0, 0), (0, 1, 0), (0, 0, 1), 5.5),
          "parquet": ((0.3, 4.0, 0.0), (1, 0, 0), (0, 1, 0), (0, 0, 1), 6.0),
          "textile": ((1.0, 3.6, 0.37), (1, 0, 0), (0, 1, 0), (0, 0, 1), 5.5)}


def relief(mat):
    tree = mat.node_tree
    bumps = [n for n in tree.nodes if n.bl_idname == "ShaderNodeBump"]
    if not bumps:
        return None
    b = bumps[0]
    return b.inputs["Distance"].default_value * b.inputs["Strength"].default_value


def subpixel_table(mats, label):
    print("\n### Relief slope at the main distance, %s (RMS, degrees)" % label)
    print("| material | depth m | bump distance×strength m | px mm 960/1920 | visible 960 | sub-pixel 960 | visible 1920 | sub-pixel 1920 |")
    print("|---|---|---|---|---|---|---|---|")
    out = {}
    for key, (origin, u, v, n, depth) in PROBES.items():
        mat = mats[key]
        scale = relief(mat)
        step, size = 0.00025, 0.072
        res = int(size / step)
        s, _ = E.plane(origin, u, v, (size, size), (res, res), n)
        h = E.height_values(mat, s).reshape(res, res) * scale
        gx = np.diff(h, axis=1)[:-1, :] / step
        gy = np.diff(h, axis=0)[:, :-1] / step
        cells = []
        for width in WIDTHS:
            px = depth * PIXEL_ANGLE / width
            k = max(1, int(round(px / step)))
            m = (gx.shape[0] // k) * k
            bx = gx[:m, :m].reshape(m // k, k, m // k, k)
            by = gy[:m, :m].reshape(m // k, k, m // k, k)
            vis = math.degrees(math.atan(math.sqrt(bx.mean(axis=(1, 3)).var() + by.mean(axis=(1, 3)).var())))
            sub = math.degrees(math.atan(math.sqrt(bx.var(axis=(1, 3)).mean() + by.var(axis=(1, 3)).mean())))
            cells += ["%.2f" % vis, "%.2f" % sub]
            out[(key, width)] = (vis, sub)
        print("| %s | %.2f | %.5f | %.1f / %.1f | %s |" % (key, depth, scale, depth * PIXEL_ANGLE / 960 * 1000,
                                                           depth * PIXEL_ANGLE / 1920 * 1000, " | ".join(cells)))
    return out


# --------------------------------------------------------------- frame pairs
def project(frame, point, aspect=16 / 9):
    """Image UV from top left; same formula as contract.project, which older bases lack."""
    if hasattr(contract, "project"):
        return contract.project(frame, point)
    x, y, z, shift = contract.pose(frame)
    scale = SPEC["camera"]["lens"] / ((point[1] - y) * SPEC["camera"]["sensor"])
    return 0.5 - shift + (point[0] - x) * scale, 0.5 - (point[2] - z) * scale * aspect


def frames_table():
    print("\n### Screen motion between frames (calculated from core/contract.py pose)")
    probes = {"veneer target": tuple(CONTINUITY["veneer_target"]), "sofa seat": (1.0, 3.6, 0.45),
              "island end": (-1.0, 3.0, 0.92), "stone wall": (-3.0, 5.6, 1.5),
              "hero ball": tuple(CONTINUITY["hero"]["center"])}
    print("| frames | probe | u,v | motion px 960 | motion px 1920 | pixel mm 960/1920 |")
    print("|---|---|---|---|---|---|")
    for f in (173, 279):
        for name, p in probes.items():
            u0, v0 = project(f, p)
            u1, v1 = project(f + 1, p)
            if not (0 <= u0 <= 1):
                continue
            depth = p[1] - contract.pose(f)[1]
            print("| %d-%d | %s | %.3f,%.3f | %.2f | %.2f | %.1f / %.1f |" % (
                f, f + 1, name, u0, v0, (u1 - u0) * 960, (u1 - u0) * 1920,
                depth * PIXEL_ANGLE / 960 * 1000, depth * PIXEL_ANGLE / 1920 * 1000))


# ---------------------------------------------------------------- previews
PREVIEWS = {  # key: origin, u, v, size m, normal, pixel mm at 1920, attribute maker
    "oak": ((-0.72, 5.6, 0.7), (1, 0, 0), (0, 0, 1), (1.8, 0.9), (0, -1, 0), 4.4, "wall"),
    "parquet": ((-0.5, 3.4, 0.0), (1, 0, 0), (0, 1, 0), (1.0, 1.0), (0, 0, 1), 3.5, "floor"),
    "textile": ((0.6, 3.3, 0.37), (1, 0, 0), (0, 1, 0), (0.5, 0.5), (0, 0, 1), 3.2, None),
    "concrete": ((0.0, 5.6, 1.0), (1, 0, 0), (0, 0, 1), (0.8, 0.5), (0, -1, 0), 4.4, None),
    "stone": ((-2.3, 3.0, 0.92), (1, 0, 0), (0, 1, 0), (1.4, 0.9), (0, 0, 1), 2.8, None),
    "stone_front": ((-2.3, 3.0, 0.0), (1, 0, 0), (0, 0, 1), (1.4, 0.92), (0, -1, 0), 2.8, None),
    "stone_end": ((-0.9, 3.0, 0.0), (0, 1, 0), (0, 0, 1), (1.3, 0.92), (1, 0, 0), 2.8, None),
}


def shaded(mat, key, scale_px_mm, supersample=4):
    """Albedo times a grazing light on the bump normal, averaged over sub-pixel samples."""
    origin, u, v, size, normal, _, maker = PREVIEWS[key]
    res = (int(size[0] * 1000 / scale_px_mm), int(size[1] * 1000 / scale_px_mm))
    smp, shape = E.plane(origin, u, v, size, res, normal, supersample)
    if maker:
        P = smp.P
        attrs = floor_parts(P[:, 0], P[:, 1])[0] if maker == "floor" else wall_parts(P[:, 0], P[:, 2])
        smp = E.Sample(P, normal, attrs=attrs)
    albedo = E.bsdf_values(mat, smp)["Base Color"]
    h = E.height_values(mat, smp)
    if h is None:
        return E.downsample(albedo, shape)[::-1]
    nv, nu, k = shape
    h = h.reshape(nv * k, nu * k) * relief(mat)
    step = scale_px_mm / 1000.0 / k
    gu = np.gradient(h, step, axis=1)
    gv = np.gradient(h, step, axis=0)
    light = np.array([-math.cos(math.radians(20)), 0.0, math.sin(math.radians(20))])
    n = np.stack([-gu, -gv, np.ones_like(h)], -1)
    n /= np.linalg.norm(n, axis=-1, keepdims=True)
    lit = np.clip(n @ light, 0.0, None) / light[2]
    img = albedo.reshape(nv * k, nu * k, 3) * lit[..., None]
    return img.reshape(nv, k, nu, k, 3).mean(axis=(1, 3))[::-1]


def previews(libraries, out, only=None):
    out.mkdir(parents=True, exist_ok=True)
    for key, spec in PREVIEWS.items():
        if only and key not in only:
            continue
        for width in WIDTHS:
            px = spec[5] * 1920 / width
            tiles = [shaded(mats[key.split("_")[0]], key, px) for _, mats in libraries]
            gap = np.ones((tiles[0].shape[0], 4, 3))
            sheet = np.concatenate(sum(([t, gap] for t in tiles), [])[:-1], axis=1)
            path = out / ("r2_%s_%d.png" % (key, width))
            E.write_png(path, np.clip(sheet * 0.9, 0, 1))
            print("preview", path.name, "(%s)" % " | ".join(label for label, _ in libraries))


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--baseline", help="older materials.py to compare with")
    parser.add_argument("--previews", help="folder for shaded previews (local, e.g. build/07-materials)")
    parser.add_argument("--only", nargs="*", help="preview keys")
    args = parser.parse_args(argv)
    libraries = [("current", HERE / "materials.py")]
    if args.baseline:
        libraries.insert(0, ("baseline", Path(args.baseline)))
    if args.previews:
        previews([(label, load(path)[1]) for label, path in libraries], Path(args.previews), args.only)
        return
    for label, path in libraries:
        module, mats = load(path)
        print("\n## %s: %s, VERSION %s" % (label, path.name, getattr(module, "VERSION", "?")))
        glass_table(mats, label)
        joint_table(mats, label)
        stone_table(mats, label)
        subpixel_table(mats, label)
    frames_table()


if __name__ == "__main__":
    main()
