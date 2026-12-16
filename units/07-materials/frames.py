"""Round 3 checks for unit 07 along the real camera path (calculation, not a render).

    python units/07-materials/frames.py
    python units/07-materials/frames.py --baseline build/07-materials/materials_r2.py

Frame pairs 114-115, 173-174, 279-280 at 960x540: every pixel of a 24x24
window is averaged from 4x4 camera rays that hit the surface, as a 16-sample
render would average its texture. Printed per frame: luminance step between
neighbouring pixels (readable texture), spread inside a pixel (what ripples
at low sample counts), relief slope inside a pixel and mean roughness. The
glass is followed through 330-349 with clip_start 0.012 m and both planes of
spec.continuity.glass_y, and from the ornament back to the window at 384-432.
Camera: core/extension.camera_at when present, else the round-3 formula.
No lighting, no BSDF integration; Blender is not used.
"""
import argparse
import json
import math
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(ROOT / "core"))
import emulate as E  # noqa: E402
import measure as M  # noqa: E402
import contract  # noqa: E402

try:                                    # round 3 base
    import extension
except ImportError:                     # older base: same formula as tasks/round-three.md
    extension = None

SPEC = M.SPEC
CONT = dict({"hero": {"center": [3.40, 2.38, 1.34], "radius": 0.085}, "glass_y": [-0.012, 0.012],
             "closeup": {"end_xyz": [3.465, 1.842, 1.36], "end_lens_mm": 51, "arc_xz": [-0.30, 0.09]},
             "island": {"x": [-3.5, -0.9], "y": [3.0, 4.3], "top_z": 0.92}}, **SPEC.get("continuity", {}))
WIDTH, HEIGHT, ASPECT, CLIP, HOLD, LAST = 960, 540, 16 / 9, 0.012, 288, 432


def unit(v):
    v = np.asarray(v, dtype=np.float64)
    return v / np.linalg.norm(v)


def camera(frame):
    """eye, forward, shift_x, lens_mm for frames 1..432."""
    if frame <= HOLD:
        x, y, z, shift = contract.pose(frame)
        return np.array([x, y, z]), np.array([0.0, 1.0, 0.0]), shift, SPEC["camera"]["lens"]
    if extension is not None:
        eye, forward, shift, lens, _ = extension.camera_at(frame)
        return np.array(eye), np.array(forward), shift, lens
    x, y, z, shift0 = contract.pose(HOLD)
    a, b, h = np.array([x, y, z]), np.array(CONT["closeup"]["end_xyz"]), np.array(CONT["hero"]["center"])
    t = (frame - HOLD) / (LAST - HOLD)
    u = t ** 3 * (10 - 15 * t + 6 * t * t)
    d0, d1 = np.linalg.norm(a - h), np.linalg.norm(b - h)
    p = (d0 - d0 * (d1 / d0) ** u) / (d0 - d1)
    eye = a + (b - a) * p + np.array([CONT["closeup"]["arc_xz"][0], 0.0, CONT["closeup"]["arc_xz"][1]]) * math.sin(math.pi * p) ** 2
    k = 1 - (1 - u) ** 4
    forward = unit(np.array([0.0, 1.0, 0.0]) + (unit(h - eye) - np.array([0.0, 1.0, 0.0])) * k)
    lens = SPEC["camera"]["lens"] + (CONT["closeup"]["end_lens_mm"] - SPEC["camera"]["lens"]) * u
    return eye, forward, shift0 * (1 - k), lens


def rays(frame, u, v):
    eye, forward, shift, lens = camera(frame)
    right = unit(np.cross(forward, [0.0, 0.0, 1.0]))
    up = np.cross(right, forward)
    s = SPEC["camera"]["sensor"] / lens
    d = forward[None, :] + s * ((u - 0.5 + shift)[:, None] * right[None, :] + ((0.5 - v) / ASPECT)[:, None] * up[None, :])
    return eye, forward, d / np.linalg.norm(d, axis=1, keepdims=True)


def project(frame, point):
    eye, forward, shift, lens = camera(frame)
    right = unit(np.cross(forward, [0.0, 0.0, 1.0]))
    up = np.cross(right, forward)
    delta = np.asarray(point) - eye
    depth = delta @ forward
    scale = lens / (SPEC["camera"]["sensor"] * depth)
    return 0.5 - shift + (delta @ right) * scale, 0.5 - (delta @ up) * scale * ASPECT, depth


# ------------------------------------------------------------ pixel windows
def concrete_panels(P):
    """Formwork panels like unit 05 walls: 1.2 x 1.4 m, ids from 1, rand, metre UV + offset."""
    i = np.floor((P[:, 0] + 6.0) / 1.2)
    j = np.floor(P[:, 2] / 1.4)
    ident = 1 + i * 3 + j
    rand = np.array([M.hash01("panel", a) for a in ident])
    uv = np.stack([P[:, 0], P[:, 2]], 1) + np.stack([[10 * M.hash01("pu", a), 10 * M.hash01("pv", a)]
                                                     for a in ident])
    return {"05_element": ident, "05_rand": rand, "UVMap": uv}


PROBES = [  # frames, label, material, point on the surface, normal, attribute maker
    ((114, 115), "concrete back wall", "concrete", (-1.4, 5.6, 1.3), (0, -1, 0), concrete_panels),
    ((114, 115), "concrete without parts", "concrete", (-1.4, 5.6, 1.3), (0, -1, 0), None),
    ((173, 174), "veneer back wall", "oak", (1.5, 5.6, 1.0), (0, -1, 0), lambda P: M.wall_parts(P[:, 0], P[:, 2])),
    ((173, 174), "island end face", "stone", (-0.9, 3.45, 0.62), (1, 0, 0), None),
    ((279, 280), "sofa seat near the front edge", "textile", (1.0, 3.10, 0.37), (0, 0, 1), None),
    ((279, 280), "veneer back wall", "oak", (5.0, 5.6, 1.2), (0, -1, 0), lambda P: M.wall_parts(P[:, 0], P[:, 2])),
]


def window(mat, frame, point, normal, maker, size=24, sub=4):
    u0, v0, _ = project(frame, point)
    if not (0.02 < u0 < 0.98 and 0.02 < v0 < 0.98):
        return None
    i0, j0 = int(u0 * WIDTH), int(v0 * HEIGHT)
    k = (np.arange(sub) + 0.5) / sub
    ii, jj, ki, kj = np.meshgrid(np.arange(i0 - size // 2, i0 + size // 2), np.arange(j0 - size // 2, j0 + size // 2),
                                 k, k, indexing="ij")
    u = ((ii + ki) / WIDTH).ravel()
    v = ((jj + kj) / HEIGHT).ravel()
    eye, forward, d = rays(frame, u, v)
    n = np.asarray(normal, dtype=np.float64)
    t = ((np.asarray(point) - eye) @ n) / (d @ n)
    P = eye + d * t[:, None]
    facing = np.where((d @ n)[:, None] < 0, n, -n)
    smp = E.Sample(P, facing[0], -d, attrs=maker(P) if maker else None, camera=(eye, forward))
    values = E.bsdf_values(mat, smp)
    lum = E.luminance(values["Base Color"]).reshape(size, size, sub * sub)
    rough = values["Roughness"].reshape(size, size, sub * sub)
    h = E.height_values(mat, smp)
    scale = M.relief(mat) or 0.0
    out = {"step": float(np.abs(np.diff(lum.mean(-1), axis=0)).mean()),
           "spread": float(lum.std(-1).mean()), "rough": float(rough.mean())}
    if h is not None:
        hm = (h * scale).reshape(size, size, sub, sub)
        Pg = P.reshape(size, size, sub, sub, 3)
        du = np.linalg.norm(np.diff(Pg, axis=2), axis=-1)
        slope = np.diff(hm, axis=2) / np.maximum(du, 1e-9)
        out["slope"] = float(np.degrees(np.arctan(np.sqrt((slope ** 2).mean()))))
    else:
        out["slope"] = 0.0
    return out


def pairs_table(mats, label):
    print("\n### Frame pairs at 960x540, %s (24x24 px, 4x4 rays per pixel)" % label)
    print("| frames | probe | lum step between pixels | spread inside pixel | slope inside pixel ° | roughness |")
    print("|---|---|---|---|---|---|")
    rows = {}
    for frames, name, key, point, normal, maker in PROBES:
        cells = [window(mats[key], f, point, normal, maker) for f in frames]
        if None in cells:
            print("| %d-%d | %s | outside the frame | | | |" % (frames[0], frames[1], name))
            continue
        rows[(frames, name)] = cells
        print("| %d-%d | %s | %.4f / %.4f | %.4f / %.4f | %.2f / %.2f | %.3f |" % (
            frames[0], frames[1], name, cells[0]["step"], cells[1]["step"], cells[0]["spread"], cells[1]["spread"],
            cells[0]["slope"], cells[1]["slope"], cells[0]["rough"]))
    return rows


LARGE = [  # frame, label, material, point, normal, attribute maker: a 160x90 px window
    (114, "concrete back wall with 05 panels", "concrete", (-1.4, 5.6, 1.3), (0, -1, 0), concrete_panels),
    (114, "concrete back wall, bare mesh", "concrete", (-1.4, 5.6, 1.3), (0, -1, 0), None),
    (173, "veneer back wall with 05 panels", "oak", (1.5, 5.6, 1.0), (0, -1, 0),
     lambda P: M.wall_parts(P[:, 0], P[:, 2])),
    (279, "veneer back wall with 05 panels", "oak", (5.0, 5.6, 1.2), (0, -1, 0),
     lambda P: M.wall_parts(P[:, 0], P[:, 2])),
]


def large_window(mat, frame, point, normal, maker, size=(160, 90), sub=2):
    u0, v0, _ = project(frame, point)
    i0, j0 = int(u0 * WIDTH), int(v0 * HEIGHT)
    k = (np.arange(sub) + 0.5) / sub
    ii, jj, ki, kj = np.meshgrid(np.arange(i0 - size[0] // 2, i0 + size[0] // 2),
                                 np.arange(j0 - size[1] // 2, j0 + size[1] // 2), k, k, indexing="ij")
    eye, forward, d = rays(frame, ((ii + ki) / WIDTH).ravel(), ((jj + kj) / HEIGHT).ravel())
    n = np.asarray(normal, dtype=np.float64)
    P = eye + d * (((np.asarray(point) - eye) @ n) / (d @ n))[:, None]
    smp = E.Sample(P, np.where((d[0] @ n) < 0, n, -n), -d, attrs=maker(P) if maker else None, camera=(eye, forward))
    values = E.bsdf_values(mat, smp)
    lum = E.luminance(values["Base Color"]).reshape(size[0], size[1], sub * sub).mean(-1)
    rough = values["Roughness"].reshape(size[0], size[1], sub * sub).mean(-1)
    p5, p95 = np.percentile(lum, [5, 95])
    blocks = lum[:size[0] // 8 * 8, :size[1] // 8 * 8].reshape(size[0] // 8, 8, size[1] // 8, 8).mean(axis=(1, 3))
    return {"std": float(lum.std()), "p5": float(p5), "p95": float(p95), "mean": float(lum.mean()),
            "rough_std": float(rough.std()), "block_std": float(blocks.std())}


def readability_table(mats, label):
    print("\n### Large structure at 960x540, %s (160x90 px window, 2x2 rays per pixel)" % label)
    print("| frame | probe | luminance mean | std of pixels | std of 8 px blocks | p5-p95 | roughness std |")
    print("|---|---|---|---|---|---|---|")
    out = {}
    for frame, name, key, point, normal, maker in LARGE:
        r = large_window(mats[key], frame, point, normal, maker)
        out[(frame, name)] = r
        print("| %d | %s | %.3f | %.4f | %.4f | %.3f-%.3f | %.4f |" % (
            frame, name, r["mean"], r["std"], r["block_std"], r["p5"], r["p95"], r["rough_std"]))
    return out


def island_table(mats, label):
    """Pixels of the island end face (x = x1) and how many of them carry a vein."""
    print("\n### Island end face at 960x540, %s" % label)
    print("| frame | face pixels | island vein pixels (> 0.5) | widest run in a row, px | island vein on the top line 0.1 m from the end |")
    print("|---|---|---|---|---|")
    mat = mats["stone"]
    isl = CONT["island"]
    x1, (y0, y1), top = isl["x"][1], isl["y"], isl["top_z"]
    labels = {n.label for n in mat.node_tree.nodes}
    use = "island vein" if "island vein" in labels else "vein"
    out = {}
    for frame in (144, 173, 207):
        corners = [project(frame, (x1, y, z))[:2] for y in (y0, y1) for z in (0.0, top)]
        us, vs = [c[0] for c in corners], [c[1] for c in corners]
        if max(us) < 0 or min(us) > 1:
            continue
        i_lo, i_hi = int(max(0, min(us)) * WIDTH), int(min(1, max(us)) * WIDTH) + 1
        j_lo, j_hi = int(max(0, min(vs)) * HEIGHT), int(min(1, max(vs)) * HEIGHT) + 1
        ii, jj = np.meshgrid(np.arange(i_lo, i_hi), np.arange(j_lo, j_hi), indexing="ij")
        eye, forward, d = rays(frame, ((ii + 0.5) / WIDTH).ravel(), ((jj + 0.5) / HEIGHT).ravel())
        t = (x1 - eye[0]) / d[:, 0]
        P = eye + d * t[:, None]
        face = (t > 0) & (P[:, 1] >= y0) & (P[:, 1] <= y1) & (P[:, 2] >= 0) & (P[:, 2] <= top)
        if not face.any():
            continue
        v = E.labelled(mat, E.Sample(P[face], (1.0, 0.0, 0.0), -d[face], camera=(eye, forward)), use)
        grid = np.zeros(ii.shape, dtype=bool).ravel()
        grid[np.flatnonzero(face)[v > 0.5]] = True
        grid = grid.reshape(ii.shape)
        runs = [np.max(np.diff(np.flatnonzero(np.diff(np.r_[0, row.astype(int), 0]))))
                if row.any() else 0 for row in grid.T]
        ts = np.linspace(y0, y1, 400)
        topline = np.stack([np.full_like(ts, x1 - 0.1), ts, np.full_like(ts, top)], 1)
        vt = E.labelled(mat, E.Sample(topline, (0.0, 0.0, 1.0), camera=(eye, forward)), use)
        out[frame] = (int(face.sum()), int(grid.sum()), int(max(runs[::2] + runs[1::2] or [0])), float((vt > 0.5).mean()))
        print("| %d | %d | %d | %d | %.0f %% of the top line |" % (frame, out[frame][0], out[frame][1], out[frame][2],
                                                               100 * out[frame][3]))
    return out


# --------------------------------------------------------------------- glass
def glass_at(mat, frame, eye, forward, d, plane):
    """(r, t) of one glass surface where ray d meets y = plane, or None if clipped or behind."""
    if abs(d[1]) < 1e-9:
        return None
    t = (plane - eye[1]) / d[1]
    if t <= 0 or t * (d @ forward) <= CLIP:
        return None
    P = eye + d * t
    normal = (0.0, -1.0, 0.0) if d[1] > 0 else (0.0, 1.0, 0.0)
    smp = E.Sample(P[None, :], normal, -d[None, :], ray="camera", camera=(eye, forward))
    w = E.closure_weights(mat, smp)
    r = float(E.luminance(w["glossy"])[0]) if "glossy" in w else 0.0
    return r, float(E.luminance(w["transparent"])[0])


def combine(layers):
    R, T = 0.0, 1.0
    for r, t in layers:
        R, T = R + T * T * r / (1.0 - R * r), T * t / (1.0 - R * r)
    return R, T


def crossing_table(mats, label):
    print("\n### Glass on the way in, %s (centre ray and 4 corners, clip_start %.3f m)" % (label, CLIP))
    print("| frame | eye y m | depth to -0.012 / +0.012 m | surfaces seen centre | T / R centre | T min / max corners |")
    print("|---|---|---|---|---|---|")
    mat, series = mats["glass"], []
    for frame in range(330, 350):
        eye, forward, d = rays(frame, np.array([0.5, 0.02, 0.98, 0.02, 0.98]), np.array([0.5, 0.02, 0.02, 0.98, 0.98]))
        results = []
        for k in range(5):
            layers = [g for g in (glass_at(mat, frame, eye, forward, d[k], y) for y in CONT["glass_y"]) if g]
            results.append((len(layers),) + combine(layers))
        series.append((frame, results[0][1], results[0][2]))
        depths = ["%+.3f" % ((y - eye[1]) / d[0][1] * (d[0] @ forward)) for y in CONT["glass_y"]]
        print("| %d | %+.3f | %s | %d | %.3f / %.3f | %.3f / %.3f |" % (
            frame, eye[1], " / ".join(depths), results[0][0], results[0][2], results[0][1],
            min(r[2] for r in results), max(r[2] for r in results)))
    dT = max(abs(b[2] - a[2]) for a, b in zip(series, series[1:]))
    dR = max(abs(b[1] - a[1]) for a, b in zip(series, series[1:]))
    print("largest frame-to-frame change on the centre ray: T %.3f, R %.3f" % (dT, dR))
    return series, dT, dR


def ball_table(mats, label):
    print("\n### Ornament -> window -> city, %s (perfect mirror ball, glossy rays at the glass)" % label)
    print("| frame | rays on the disc | to the window | T city median | R room median | T > 0.6 |")
    print("|---|---|---|---|---|---|")
    mat = mats["glass"]
    centre, radius = np.array(CONT["hero"]["center"]), CONT["hero"]["radius"]
    edges = SPEC["panes"]["edges"]
    out = {}
    for frame in (384, 408, 432):
        u0, v0, depth = project(frame, centre)
        _, _, _, lens = camera(frame)
        r_uv = radius / depth * lens / SPEC["camera"]["sensor"]
        g = np.linspace(-r_uv, r_uv, 41)
        uu, vv = np.meshgrid(u0 + g, v0 + g * ASPECT)
        eye, forward, d = rays(frame, uu.ravel(), vv.ravel())
        off = eye - centre
        b = d @ off
        disc = b * b - off @ off + radius ** 2
        hit = (disc > 0) & (b < 0)
        k = -b[hit] - np.sqrt(disc[hit])
        P = eye + d[hit] * k[:, None]
        n = (P - centre) / radius
        refl = d[hit] - 2 * (d[hit] * n).sum(1)[:, None] * n
        towards = refl[:, 1] < 0
        t_glass = (0.0 - P[:, 1]) / np.where(towards, refl[:, 1], -1.0)
        G = P + refl * t_glass[:, None]
        opening = towards & (np.abs(G[:, 0]) < edges[-1]) & (G[:, 2] > 0.05) & (G[:, 2] < 2.75)
        for e in edges:
            opening &= np.abs(G[:, 0] - e) > SPEC["panes"]["post_width"] / 2
        Ts, Rs = [], []
        for dr in refl[opening][::7]:
            smp = E.Sample(np.zeros((1, 3)), (0.0, 1.0, 0.0), -dr[None, :], ray="glossy", camera=(eye, forward))
            w = E.closure_weights(mat, smp)
            r = float(E.luminance(w["glossy"])[0]) if "glossy" in w else 0.0
            t = float(E.luminance(w["transparent"])[0])
            R2, T2 = combine([(r, t), (r, t)])
            Ts.append(T2)
            Rs.append(R2)
        out[frame] = (int(hit.sum()), float(opening.mean() if hit.any() else 0), float(np.median(Ts)), float(np.median(Rs)))
        print("| %d | %d | %.0f %% | %.3f | %.3f | %.0f %% |" % (
            frame, hit.sum(), 100 * opening.sum() / max(hit.sum(), 1), np.median(Ts), np.median(Rs),
            100 * float(np.mean(np.array(Ts) > 0.6))))
    return out


# -------------------------------------------------------------- seat edge
def seat_table(mats, label, radius=0.05):
    """Front edge of the seat as a quarter cylinder (idealised; unit 06 owns the shape).
    Sheen grows where the view grazes the cloth: |cos| between normal and view small."""
    print("\n### Seat front edge at 960x540, %s (R %.2f m, sheen weight / roughness from the material)" % (label, radius))
    print("| frame | cos top / front | arc share with cos < 0.35 | that band on screen, px | sheen |")
    print("|---|---|---|---|---|")
    sofa = CONT.get("sofa", {"x": [-0.58, 2.38], "y": [3.02, 4.40], "seat_z": 0.37})
    x = 1.0 if "x" not in sofa else min(max(1.0, sofa["x"][0] + 0.3), sofa["x"][1] - 0.3)
    y0, z0 = sofa["y"][0], sofa["seat_z"]
    centre = np.array([x, y0 + radius, z0 - radius])
    bsdf = mats["textile"].node_tree.nodes.get("07_bsdf")
    sheen = [s_.default_value for s_ in bsdf.inputs if s_.name in ("Sheen Weight", "Sheen Roughness")]
    out = {}
    for frame in (207, 279, 288):
        eye = camera(frame)[0]
        phi = np.radians(np.linspace(0.0, 90.0, 181))
        n = np.stack([np.zeros_like(phi), -np.sin(phi), np.cos(phi)], 1)
        P = centre + radius * n
        v = eye - P
        v /= np.linalg.norm(v, axis=1, keepdims=True)
        cos = (n * v).sum(1)
        band = np.abs(cos) < 0.35
        if band.any():
            ends = [project(frame, q)[1] * HEIGHT for q in (P[band][0], P[band][-1])]
            px = abs(ends[1] - ends[0])
        else:
            px = 0.0
        out[frame] = (float(cos[0]), float(cos[-1]), float(band.mean()), float(px))
        print("| %d | %.2f / %.2f | %.0f %% | %.1f | %s |" % (frame, cos[0], cos[-1], 100 * band.mean(), px,
                                                         " / ".join("%.2f" % v_ for v_ in sheen)))
    return out


# ------------------------------------------------------------------- gloss
def gloss_table(mats, label):
    print("\n### Gloss under one light, %s: GGX peak D = 1/(pi a^2), a = roughness^2" % label)
    print("| material | median roughness | peak D | relative to oak |")
    print("|---|---|---|---|")
    peaks = {}
    for key, point, normal in (("oak", (1.5, 5.6, 1.0), (0, -1, 0)), ("stone", (-0.9, 3.45, 0.62), (1, 0, 0)),
                               ("textile", (1.0, 3.1, 0.37), (0, 0, 1)), ("parquet", (0.5, 4.0, 0.0), (0, 0, 1))):
        u_ax, v_ax = _axes(normal)
        smp, _ = E.plane(np.asarray(point) - 0.1 * u_ax - 0.1 * v_ax, u_ax, v_ax, (0.2, 0.2), (40, 40), normal)
        r = float(np.median(E.bsdf_values(mats[key], smp)["Roughness"]))
        peaks[key] = (r, 1.0 / (math.pi * (r * r) ** 2))
    for key, (r, peak) in peaks.items():
        print("| %s | %.3f | %.2f | %.2f |" % (key, r, peak, peak / peaks["oak"][1]))
    return peaks


def _axes(normal):
    n = np.asarray(normal, dtype=np.float64)
    a = np.array([0.0, 0.0, 1.0]) if abs(n[2]) < 0.9 else np.array([1.0, 0.0, 0.0])
    u = np.cross(a, n)
    u /= np.linalg.norm(u)
    return u, np.cross(n, u)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--baseline", help="older materials.py to compare with")
    args = parser.parse_args(argv)
    libraries = [("current", HERE / "materials.py")]
    if args.baseline:
        libraries.insert(0, ("baseline", Path(args.baseline)))
    print("camera source:", "core/extension.py" if extension else "round-3 formula (older base)")
    for label, path in libraries:
        module, mats = M.load(path)
        print("\n## %s: %s, VERSION %s" % (label, path.name, getattr(module, "VERSION", "?")))
        pairs_table(mats, label)
        readability_table(mats, label)
        island_table(mats, label)
        crossing_table(mats, label)
        ball_table(mats, label)
        gloss_table(mats, label)
        seat_table(mats, label)


if __name__ == "__main__":
    main()
