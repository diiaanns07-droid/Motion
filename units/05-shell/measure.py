"""Unit 05 · reproducible calculations for rounds 2 to 4 (no Blender, standard library only).

Run from the repository root:

    python units/05-shell/measure.py
    python units/05-shell/measure.py --before build/r3_build.py   # side by side
    python units/05-shell/measure.py --before build/r3_build.py --only first site edge light

`--before` takes an older build.py, for example the round 3 version:
git show 3916def:units/05-shell/build.py > build/r3_build.py

Every number printed here is a calculation on the module geometry and on the
contract camera. It is not a render: materials 07 and lights 08 are replaced by
the plain models described in each section, so the values compare variants and
do not predict pixel brightness.
"""
import argparse
import hashlib
import importlib.util
import math
import sys
from pathlib import Path

sys.dont_write_bytecode = True
HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT / "core"))
from contract import SPEC, pose, screen_x, spans  # noqa: E402

K = SPEC["camera"]["lens"] / SPEC["camera"]["sensor"]
ASPECT = 16 / 9
CONT = {   # values of spec.continuity on main, used when the local spec has none
    "island": {"x": [-3.5, -0.9], "y": [3.0, 4.3], "top_z": 0.92},
    "sofa": {"x": [-0.58, 2.38], "y": [3.02, 4.4], "seat_z": 0.37, "back_z": 0.7},
    "table": {"center_xy": [1.2, 2.0], "size_xy": [1.16, 0.68], "top_z": 0.4},
    "tree": {"center": [3.65, 2.75, 0], "height": 2.36, "radius": 0.82},
}
CONSOLE = ((0.12, 5.02, 0.22), (3.18, 5.58, 0.56))    # review 06, finish and home
RELIEF06 = ((0.40, 5.30, 0.98), (2.25, 5.60, 2.47))   # review 06, home relief zone


def load(path):
    loader = importlib.util.spec_from_file_location("unit05_%d" % abs(hash(str(path))), path)
    module = importlib.util.module_from_spec(loader)
    loader.loader.exec_module(module)
    return module


def cont(key):
    return SPEC.get("continuity", {}).get(key, CONT.get(key))


def project(frame, p):
    """Contract projection, v from the top, as core.contract.project on main."""
    x, y, z, shift = pose(frame)
    k = K / (p[1] - y)
    return 0.5 - shift + (p[0] - x) * k, 0.5 - (p[2] - z) * k * ASPECT


def px(frame, p, q, width):
    (u0, v0), (u1, v1) = project(frame, p), project(frame, q)
    return math.hypot((u1 - u0) * width, (v1 - v0) * width / ASPECT)


def ray(frame, u, v):
    """Camera origin and direction per metre of depth through image point (u, v)."""
    x, y, z, shift = pose(frame)
    return (x, y, z), ((u - 0.5 + shift) / K, 1.0, (0.5 - v) / (K * ASPECT))


def table(rows, head):
    widths = [max(len(str(r[i])) for r in rows + [head]) for i in range(len(head))]
    line = "  ".join(str(h).ljust(w) for h, w in zip(head, widths))
    print(line)
    print("  ".join("-" * w for w in widths))
    for r in rows:
        print("  ".join(str(c).ljust(w) for c, w in zip(r, widths)))
    print()


def f3(v):
    return "—" if v is None else ("%.3f" % v)


def f1(v):
    return "—" if v is None else ("%.1f" % v)


# --------------------------------------------------------------------------- 1
def section_project(mods):
    print("## 1. Projected size of joints and relief, px (960 / 1920)\n")
    rows = []
    for label, m in mods:
        L = m.layout(SPEC)
        fw, cl = L["formwork"], L["cladding"]
        rel, base = L.get("relief"), L.get("base")
        y1 = L["room"]["y"][1]
        items = [
            ("formwork main axis x=-2.4", 1, (-2.4, y1, 1.0), fw.get("main_joint", fw["joint"]), "x"),
            ("formwork joint", 1, (-3.6, y1, 1.0), fw["joint"], "x"),
            ("tie hole", 1, (-3.3, y1, 1.0), fw.get("tie_open", fw["tie"]), "x"),
            ("slab edge band (kicker)", 1, (-2.4, y1, 0.0), base["kicker"] if base else None, "z"),
            ("isolation gap at the kicker", 1, (-2.4, y1 - 0.008, 0.0), base["isolation"] if base else None, "y"),
            ("floor saw cut on the main axis", 1, (-2.4, 4.0, 0.0),
             L["saw_cuts"].get("main_width", L["saw_cuts"]["width"]), "x"),
            ("floor saw cut", 1, (-3.6, 4.0, 0.0), L["saw_cuts"]["width"], "x"),
            ("stone joint", 173, (-2.04, y1, 1.0), cl.get("stone_visible", cl["stone_joint"]), "x"),
            ("veneer joint", 173, (0.96, y1, 1.0), cl.get("veneer_visible", cl["veneer_joint"]), "x"),
            ("floor shadow gap", 173, (0.96, y1, 0.0), cl["shadow_gap"], "z"),
        ]
        if rel:
            r0 = rel["ribs"][0]
            items += [
                ("rib face", 173, (r0[0], y1, 1.5), rel["width"], "x"),
                ("rib pitch", 173, (r0[0], y1, 1.5), rel["pitch"], "x"),
                ("rib groove", 173, (r0[0], y1, 1.5), rel["groove"][0], "x"),
                ("rib gap (backing)", 173, (r0[1], y1, 1.5), rel["pitch"] - rel["width"], "x"),
                ("rib pitch at 288", 288, (r0[0], y1, 1.5), rel["pitch"], "x"),
                ("stone end rounding", 173, (rel["x"][0], y1, 1.5), rel["round"], "x"),
            ]
        for name, frame, p, size, axis in items:
            if size is None:
                rows.append((label, name, frame, "—", "—", "—"))
                continue
            q = tuple(c + (size if a == axis else 0.0) for c, a in zip(p, "xyz"))
            rows.append((label, name, frame, "%.4f" % size,
                         f1(px(frame, p, q, 960)), f1(px(frame, p, q, 1920))))
    table(rows, ("version", "detail", "frame", "metres", "px 960", "px 1920"))


# --------------------------------------------------------------------------- 2
def _slab(o, d, lo, hi):
    t0, t1 = 0.0, 1e9
    for k in range(3):
        if abs(d[k]) < 1e-12:
            if not lo[k] <= o[k] <= hi[k]:
                return None
            continue
        a, b = (lo[k] - o[k]) / d[k], (hi[k] - o[k]) / d[k]
        t0, t1 = max(t0, min(a, b)), min(t1, max(a, b))
    return t0 if t0 <= t1 and t1 > 0 else None


def occluders(state):
    """Boxes standing in for neighbour units, from spec.continuity and reviews."""
    out = []
    edges, post = SPEC["panes"]["edges"], 0.065 / 2   # opaque core of the mullion
    for e in edges:
        out.append(("post", (e - post, -0.05, -1.0), (e + post, 0.05, 4.0)))
    if state in ("finish", "home"):
        isl = cont("island")
        out.append(("island", (isl["x"][0], isl["y"][0], 0.0), (isl["x"][1], isl["y"][1], isl["top_z"])))
        out.append(("console 06", CONSOLE[0], CONSOLE[1]))
    if state == "home":
        s, t, tr = cont("sofa"), cont("table"), cont("tree")
        out.append(("sofa", (s["x"][0], s["y"][0], 0.0), (s["x"][1], s["y"][1], s["back_z"])))
        (cx, cy), (sx, sy) = t["center_xy"], t["size_xy"]
        out.append(("table", (cx - sx / 2, cy - sy / 2, 0.0), (cx + sx / 2, cy + sy / 2, t["top_z"])))
        c, r = tr["center"], tr["radius"] * 0.7   # a cone as its mean box
        out.append(("tree", (c[0] - r, c[1] - r, 0.0), (c[0] + r, c[1] + r, tr["height"])))
        out.append(("relief 06", (0.40, 5.50, 0.98), (2.25, 5.60, 2.47)))
    return out


def classify(frame, u, v, state, L):
    o, d = ray(frame, u, v)
    (x0, x1), (y0, y1), (z0, z1) = L["room"]["x"], L["room"]["y"], L["room"]["z"]
    ceil, niche_y = L["ceiling"], L["niche"]["y"][0]
    j0, j1 = L["reveals"]["jambs"]
    t_glass = (y0 - o[1]) / d[1]
    gx, gz = o[0] + t_glass * d[0], o[2] + t_glass * d[2]
    if not (j0 < gx < j1 and z0 < gz < ceil):
        return "reveal"
    best, what = 1e9, None
    for name, lo, hi in occluders(state):
        t = _slab(o, d, lo, hi)
        if t is not None and t < best:
            best, what = t, name
    planes = []
    if d[2] < 0:
        planes.append(((z0 - o[2]) / d[2], "floor"))
    if d[2] > 0:
        t = (ceil - o[2]) / d[2]
        planes.append((t if o[1] + t * d[1] < niche_y else (z1 - o[2]) / d[2], "ceiling"))
    planes.append(((y1 - o[1]) / d[1], "back"))
    if d[0] > 0:
        planes.append(((x1 - o[0]) / d[0], "side"))
    if d[0] < 0:
        planes.append(((x0 - o[0]) / d[0], "side"))
    t_room, surf = min(planes)
    if best < t_room:
        return what
    if surf == "back":
        x = o[0] + t_room * d[0]
        z = o[2] + t_room * d[2]
        return ("back", x, z)
    return surf


def section_coverage(L, frames=(115, 173), w=240, h=135):
    print("## 2. Back wall readable from the contract camera (share of frame)\n")
    rows = []
    for frame in frames:
        sp = spans(frame)
        counts, centre, total, zones, mid = {}, [0, 0], 0, {}, {}
        for j in range(h):
            for i in range(w):
                u, v = (i + 0.5) / w, (j + 0.5) / h
                state = next(s for s, (a, b) in sp.items() if a <= u <= b)
                c = classify(frame, u, v, state, L)
                key = c[0] if isinstance(c, tuple) else c
                counts[key] = counts.get(key, 0) + 1
                total += 1
                if 1 / 3 <= u < 2 / 3:
                    centre[1] += 1
                    centre[0] += key == "back"
                if key == "back":
                    x = c[1]
                    zone = ("stone" if x < -0.72 else "reveal+ribs" if x < 0.03 else
                            "veneer block" if x < 0.40 else "zone 06" if x < 2.25 else "veneer")
                    zones[zone] = zones.get(zone, 0) + 1
                    if 1 / 3 <= u < 2 / 3:
                        mid[zone] = mid.get(zone, 0) + 1
        share = {k: counts[k] / total for k in counts}
        rows.append((frame, "+".join(sp), "%.3f" % share.get("back", 0),
                     "%.3f" % (centre[0] / centre[1]),
                     " ".join("%s %.3f" % (k, share[k]) for k in sorted(share) if k != "back"),
                     " ".join("%s %.3f" % (k, zones[k] / total) for k in sorted(zones)),
                     " ".join("%s %.3f" % (k, mid[k] / centre[1]) for k in sorted(mid))))
    table(rows, ("frame", "state", "back wall", "centre third", "other",
                 "back wall zones, whole frame", "back wall zones, centre third"))


# --------------------------------------------------------------------------- 3
STRIP_X = (-5.9, 5.9)


def rib_plan(variant, L):
    """Plan polygons (counter-clockwise x, y) of the relief and its neighbours."""
    y1 = L["room"]["y"][1]
    polys = []
    if variant == "flat":       # round 1: continuous veneer and stone at y=5.60
        polys.append([(-3.0, y1), (3.0, y1), (3.0, y1 + 0.1), (-3.0, y1 + 0.1)])
        return polys, []
    p = variant
    face, back, c = p["face_y"], p["backing_y"], p["chamfer"]
    x_stone, x_block = p["x"]
    # stone with an optional rounded arris at the reveal
    r = p.get("round", 0.0)
    stone = [(-3.0, y1 + 0.2), (-3.0, y1)]
    if r:
        cx, cy = x_stone - r, y1 + r
        stone += [(cx + r * math.sin(a), cy - r * math.cos(a))
                  for a in [k * math.pi / 8 for k in range(5)]]
    else:
        stone += [(x_stone, y1)]
    stone += [(x_stone, y1 + 0.2)]
    polys.append(stone)
    polys.append([(x_stone, back), (x_block, back), (x_block, y1 + 0.2), (x_stone, y1 + 0.2)])
    polys.append([(x_block, y1 + c), (x_block + c, y1), (3.0, y1), (3.0, y1 + 0.2), (x_block, y1 + 0.2)])
    gw, gd = p.get("groove", (0.0, 0.0))
    for a, b in p["ribs"]:
        m = (a + b) / 2
        poly = [(a, back), (a, face + c), (a + c, face)]
        if gw:
            poly += [(m - gw / 2, face), (m - gw / 2, face + gd), (m + gw / 2, face + gd), (m + gw / 2, face)]
        poly += [(b - c, face), (b, face + c), (b, back)]
        polys.append(poly)
    return polys, p["ribs"]


def _segments(polys):
    segs = []
    for poly in polys:
        for (ax, ay), (bx, by) in zip(poly, poly[1:] + poly[:1]):
            ln = math.hypot(bx - ax, by - ay)
            if ln < 1e-12:
                continue
            nx, ny = (by - ay) / ln, -(bx - ax) / ln    # outward for counter-clockwise
            segs.append((ax, ay, bx, by, nx, ny))
    return segs


def _cross(ax, ay, bx, by, px_, py_, dx, dy):
    """Parameter along (px,py)+t(dx,dy) where it crosses segment a-b, or None."""
    ex, ey = bx - ax, by - ay
    den = dx * ey - dy * ex
    if abs(den) < 1e-15:
        return None
    t = ((ax - px_) * ey - (ay - py_) * ex) / den
    s = ((ax - px_) * dy - (ay - py_) * dx) / den
    return t if -1e-12 <= s <= 1 + 1e-12 else None


def _blocked(segs, p, q):
    """True when the plan segment p-q crosses a polygon edge (excluding its ends)."""
    dx, dy = q[0] - p[0], q[1] - p[1]
    for ax, ay, bx, by, _, _ in segs:
        t = _cross(ax, ay, bx, by, p[0], p[1], dx, dy)
        if t is not None and 1e-6 < t < 1 - 1e-9:
            return True
    return False


def shade(segs, hit, normal, light):
    """Irradiance from the niche line (plan occlusion) plus a room ambient term."""
    ly, lz = light
    hx, hy, hz = hit
    nx, ny = normal
    aim = (0.0, 0.2, -1.74)
    al = math.sqrt(sum(a * a for a in aim))
    aim = tuple(a / al for a in aim)
    e = 0.0
    n_steps = 240
    step = (STRIP_X[1] - STRIP_X[0]) / n_steps
    near = [s for s in segs if min(s[1], s[3]) < hy + 1e-9]
    for k in range(n_steps):
        sx = STRIP_X[0] + (k + 0.5) * step
        vx, vy, vz = sx - hx, ly - hy, lz - hz
        r2 = vx * vx + vy * vy + vz * vz
        r = math.sqrt(r2)
        cos_s = (nx * vx + ny * vy) / r
        cos_e = -(aim[0] * vx + aim[1] * vy + aim[2] * vz) / r
        if cos_s <= 0 or cos_e <= 0:
            continue
        # leave the surface by a hair to avoid the own edge
        p0 = (hx + nx * 1e-5, hy + ny * 1e-5)
        if _blocked(near, p0, (sx, ly)):
            continue
        e += cos_s * cos_e / r2 * step
    # ambient: plan view factor of the room half plane (dy < 0) not blocked
    amb, n_dir = 0.0, 90
    for k in range(n_dir):
        a = -math.pi + (k + 0.5) * math.pi / n_dir     # directions with dy < 0
        dx, dy = math.cos(a), math.sin(a)
        c = nx * dx + ny * dy
        if c <= 0:
            continue
        p0 = (hx + nx * 1e-5, hy + ny * 1e-5)
        if _blocked(near, p0, (p0[0] + dx * 0.6, p0[1] + dy * 0.6)):
            continue
        amb += c * (math.pi / n_dir) / 2
    return e, amb


def rib_profile(variant, L, frame, z_row=1.5, width=1920, sub=4, light=None):
    light = light or (L["light_line"]["y"], L["light_line"]["z"])
    polys, ribs = rib_plan(variant, L)
    segs = _segments(polys)
    y1 = L["room"]["y"][1]
    u_lo = project(frame, (-0.95, y1, z_row))[0]
    u_hi = project(frame, (0.45, y1, z_row))[0]
    v = project(frame, (0.0, y1, z_row))[1]
    i0, i1 = int(u_lo * width), int(u_hi * width) + 1
    flat_e, flat_a = shade(segs, (2.8, y1, z_row), (0.0, -1.0), light)
    k_amb = 0.35 * flat_e / flat_a     # ambient = 35 % of the line on a flat wall
    norm = flat_e + k_amb * flat_a     # the flat wall reads 1.0
    out = []
    for i in range(i0, i1):
        acc = 0.0
        for s in range(sub):
            u = (i + (s + 0.5) / sub) / width
            o, d = ray(frame, u, v)
            best, nrm = 1e9, None
            for ax, ay, bx, by, nx, ny in segs:
                if nx * d[0] + ny * d[1] >= 0:
                    continue
                t = _cross(ax, ay, bx, by, o[0], o[1], d[0], d[1])
                if t is not None and 0 < t < best:
                    best, nrm = t, (nx, ny)
            hit = (o[0] + best * d[0], o[1] + best * d[1], o[2] + best * d[2])
            e, a = shade(segs, hit, nrm, light)
            acc += (e + k_amb * a) / norm
        out.append(acc / sub)
    return out, ribs


def _metrics(prof):
    s = sorted(prof)
    lo, hi = s[int(0.05 * (len(s) - 1))], s[int(0.95 * (len(s) - 1))]
    mean = sum(prof) / len(prof)
    rms = math.sqrt(sum((p - mean) ** 2 for p in prof) / len(prof))
    return (hi - lo) / (hi + lo), rms / mean, lo, hi, sum(p < 0.10 for p in prof) / len(prof)


def _down(prof):
    return [(a + b) / 2 for a, b in zip(prof[0::2], prof[1::2])]


def rib_variants(L):
    y1 = L["room"]["y"][1]
    a_ribs = [(-0.62 + k * 0.65 / 7, -0.62 + k * 0.65 / 7 + 0.052) for k in range(7)]
    A = {"x": (-0.72, 0.03), "face_y": y1 - 0.09, "backing_y": y1, "chamfer": 0.003,
         "ribs": a_ribs, "pitch": 0.65 / 7, "width": 0.052, "round": 0.0}
    rel = L.get("relief")
    if rel:
        B = dict(rel)
    else:
        b_ribs = [(-0.62 + k * 0.13, -0.62 + k * 0.13 + 0.05) for k in range(5)]
        B = {"x": (-0.72, 0.03), "face_y": y1 - 0.03, "backing_y": y1 + 0.06, "chamfer": 0.003,
             "ribs": b_ribs, "pitch": 0.13, "width": 0.05, "groove": (0.012, 0.008), "round": 0.016}
    return A, B


def section_ribs(L, frames=(173, 207)):
    print("## 3. Relief at x=-0.72…0.03 lit by the niche line y=%.2f z=%.2f\n"
          % (L["light_line"]["y"], L["light_line"]["z"]))
    print("Plan occlusion of a 240-point line, Lambert emitter aimed at the wall, ambient "
          "35 % of the line on a flat wall; one albedo for every face. Luminance is "
          "relative to the flat wall at z=1.5 m (flat wall = 1.00). 'dark' is the share of "
          "1920 px below 0.10; '1 vs 4 samples' is the RMS difference between one sample "
          "per pixel and four, relative to the mean: a moiré and shimmer risk.\n")
    A, B = rib_variants(L)
    rows = []
    for frame in frames:
        for name, var in (("round 1 flat", "flat"), ("A pilot battens", A), ("B recessed ribs", B)):
            p1920, ribs = rib_profile(var, L, frame)
            p960 = _down(p1920)
            c19, r19, lo, hi, dark = _metrics(p1920)
            c96, r96, _, _, _ = _metrics(p960)
            pitch = None if var == "flat" else px(frame, (ribs[0][0], 5.6, 1.5),
                                                  (ribs[0][0] + var["pitch"], 5.6, 1.5), 960)
            gap = None if var == "flat" else px(frame, (ribs[0][1], 5.6, 1.5),
                                                (ribs[1][0], 5.6, 1.5), 960)
            # point-sampled 960 profile versus the box filtered one (shimmer risk)
            p_point = rib_profile(var, L, frame, width=960, sub=1)[0]
            n = min(len(p_point), len(p960))
            alias = math.sqrt(sum((p_point[i] - p960[i]) ** 2 for i in range(n)) / n) / (sum(p960) / len(p960))
            rows.append((frame, name, "%.2f" % c96, "%.2f" % c19, "%.2f" % r96,
                         "%.2f / %.2f" % (lo, hi), "%.2f" % dark, f1(pitch), f1(gap), "%.3f" % alias))
    table(rows, ("frame", "variant", "contrast 960", "contrast 1920", "rms/mean 960",
                 "p5 / p95", "dark <0.10", "pitch px960", "gap px960", "1 vs 4 samples 960"))
    clear = L["light_clearance"]
    for name, var in (("A", A), ("B", B)):
        print("%s: rib face y=%.3f, %.3f m from the niche line, %.3f m from the fixture zone; "
              "enters the room by %.3f m" % (name, var["face_y"], var["face_y"] - L["light_line"]["y"],
                                              var["face_y"] - clear["y"][1], L["room"]["y"][1] - var["face_y"]))
    print()


# --------------------------------------------------------------------------- 4
def gap_section(L, frame=173, x=1.5):
    """Plan-free section y-z through the floor shadow gap of the back wall."""
    y1 = L["room"]["y"][1]
    base = L.get("base")
    cl = L["cladding"]
    gap = cl["shadow_gap"]
    if base:
        parquet_end, back, floor_back = base["parquet_end"], base["trap_back"], base["trap_floor"]
        metal = None
    else:   # round 1: parquet into the gap, aluminium 25 mm behind the face
        parquet_end, back, floor_back = y1 + 0.015, y1 + 0.025 - 0.0015, 0.0
        metal = (y1 + 0.025 - 0.0015, -0.03, 0.03)
    o, _ = ray(frame, 0.5, 0.5)
    cam = (o[1], o[2])
    seen, metal_h, vf = [], 0.0, []
    n = 400
    for k in range(n):
        z_face = gap * (k + 0.5) / n        # where the view ray crosses the wall plane
        dy, dz = y1 - cam[0], z_face - cam[1]
        # march into the gap until the back plane or the floor of the trap
        t_back = (back - cam[0]) / dy
        z_back = cam[1] + t_back * dz
        # parquet edge blocks rays that dip under z=0 before parquet_end
        t_pe = (parquet_end - cam[0]) / dy
        if parquet_end > y1 and cam[1] + t_pe * dz < 0.0:
            continue     # ray lands on the parquet inside the gap
        if z_back < floor_back:
            t_fl = (floor_back - cam[1]) / dz
            hit = (cam[0] + t_fl * dy, floor_back, "floor")
        else:
            hit = (back, z_back, "back")
        seen.append(hit)
        if metal and hit[2] == "back":
            metal_h += gap / n
        # window view factor through the slot (2D, vertical receiver at the back)
        if hit[2] == "back":
            hy, hz = hit[0], hit[1]
            lo_edge = math.atan2(0.0 - hz, parquet_end - hy) if parquet_end < y1 else \
                math.atan2(0.0 - hz, y1 - hy)
            hi_edge = math.atan2(gap - hz, y1 - hy)
            win_lo = math.atan2(0.0 - hz, 0.0 - hy)
            win_hi = math.atan2(L["ceiling"] - hz, 0.0 - hy)
            # angles measured from -y; convert to elevation
            el = sorted(math.pi - abs(a) if a > 0 else -(math.pi - abs(a)) for a in (lo_edge, hi_edge))
            ew = sorted(math.pi - abs(a) if a > 0 else -(math.pi - abs(a)) for a in (win_lo, win_hi))
            a0, a1 = max(el[0], ew[0]), min(el[1], ew[1])
            vf.append(max(0.0, (math.sin(a1) - math.sin(a0)) / 2))
    back_hits = [h for h in seen if h[2] == "back"]
    return {
        "slot px 960": px(frame, (x, y1, 0.0), (x, y1, gap), 960),
        "slot px 1920": px(frame, (x, y1, 0.0), (x, y1, gap), 1920),
        "depth m": back - y1,
        "metal share": metal_h / gap if metal else 0.0,
        "back seen share": len(back_hits) / n,
        "window view factor": (sum(vf) / len(vf)) if vf else 0.0,
    }


def section_gap(mods):
    print("## 4. Floor shadow gap of the back wall, section at frame 173\n")
    rows = []
    for label, m in mods:
        r = gap_section(m.layout(SPEC))
        rows.append((label, "%.3f" % r["depth m"], f1(r["slot px 960"]), f1(r["slot px 1920"]),
                     "%.2f" % r["back seen share"], "%.2f" % r["metal share"],
                     "%.4f" % r["window view factor"]))
    table(rows, ("version", "trap depth m", "slot px 960", "slot px 1920", "back seen",
                 "metal seen", "window view factor at back"))


# --------------------------------------------------------------------------- 5
def pocket_dark(shape, alpha_deg, n=120):
    """Share of the pocket opening that is unlit by a grazing key light, frontal view.

    shape: ("square", side, depth, taper) or ("octagon", r_open, r_bottom, depth).
    The light comes from -u at alpha above the wall plane.
    """
    a = math.radians(alpha_deg)
    lu, lw = math.cos(a), math.sin(a)      # direction towards the light: (-lu, 0, lw)
    if shape[0] == "square":
        _, side, depth, taper = shape
        ro, rb = side / 2, side / 2 - taper
        sides = 4
        rot = math.pi / 4
        ro_c, rb_c = ro * math.sqrt(2), rb * math.sqrt(2)
    else:
        _, ro_c, rb_c, depth = shape
        sides, rot = 8, math.pi / 8
    poly_o = [(ro_c * math.cos(rot + 2 * math.pi * k / sides), ro_c * math.sin(rot + 2 * math.pi * k / sides))
              for k in range(sides)]
    poly_b = [(rb_c * math.cos(rot + 2 * math.pi * k / sides), rb_c * math.sin(rot + 2 * math.pi * k / sides))
              for k in range(sides)]

    def inside(poly, x, y):
        return all((bx - ax) * (y - ay) - (by - ay) * (x - ax) >= -1e-12
                   for (ax, ay), (bx, by) in zip(poly, poly[1:] + poly[:1]))

    def surface(x, y):
        """Depth and normal of the pocket surface under (x, y)."""
        if inside(poly_b, x, y):
            return -depth, (0.0, 0.0, 1.0)
        for k in range(sides):     # sloped wall k between opening and bottom edges
            ang = rot + 2 * math.pi * (k + 0.5) / sides
            cx, cy = math.cos(ang), math.sin(ang)
            ap_o = ro_c * math.cos(math.pi / sides)
            ap_b = rb_c * math.cos(math.pi / sides)
            s = x * cx + y * cy
            if ap_b - 1e-12 <= s <= ap_o + 1e-12:
                # the wall that owns the point: the sector by angle
                pa = math.atan2(y, x)
                da = (pa - ang + math.pi) % (2 * math.pi) - math.pi
                if abs(da) <= math.pi / sides + 1e-9:
                    w = -depth + depth * (s - ap_b) / max(ap_o - ap_b, 1e-12)
                    run = ap_o - ap_b
                    nrm = (-cx * depth, -cy * depth, run)
                    ln = math.sqrt(sum(c * c for c in nrm))
                    return w, tuple(c / ln for c in nrm)
        return -depth, (0.0, 0.0, 1.0)

    total = dark = 0
    lum = 0.0
    for i in range(n):
        for j in range(n):
            x = -ro_c + (i + 0.5) * 2 * ro_c / n
            y = -ro_c + (j + 0.5) * 2 * ro_c / n
            if not inside(poly_o, x, y):
                continue
            total += 1
            w, nrm = surface(x, y)
            facing = -nrm[0] * lu + nrm[2] * lw
            t = -w / lw                       # rise to the face plane w=0
            ex, ey = x - lu * t, y
            lit = facing > 0 and inside(poly_o, ex, ey)
            dark += not lit
            lum += facing if lit else 0.0
    return dark / total, lum / total / lw


def section_ties(mods):
    print("## 5. Tie pockets under a grazing key light, frontal view\n")
    rows = []
    for label, m in mods:
        fw = m.layout(SPEC)["formwork"]
        if "tie_open" in fw:
            shapes = [("open cone", ("octagon", fw["tie_open"] / 2, fw["tie_bottom"] / 2, fw["tie_depth"])),
                      ("plugged", ("octagon", fw["tie_open"] / 2, fw["plug"] / 2, fw["plug_depth"][1]))]
        else:
            shapes = [("square pocket", ("square", fw["tie"], 0.016, 0.003))]
        for name, shape in shapes:
            cells = []
            for alpha in (15, 30, 45):
                d, lrel = pocket_dark(shape, alpha)
                cells.append("%.2f/%.2f" % (d, lrel))
            rows.append((label, name, *cells))
    table(rows, ("version", "pocket", "15°: dark/lum", "30°: dark/lum", "45°: dark/lum"))
    for label, m in mods:
        counts = m.layout(SPEC)["formwork"].get("tie_counts")
        if counts:
            print("%s: tie pockets %s" % (label, ", ".join("%s %d" % kv for kv in sorted(counts.items()))))
        else:
            print("%s: 144 square pockets 24 mm, all 16 mm deep (round 1 layout)" % label)
    print("dark = share of the opening without key light, lum = mean luminance in the "
          "opening relative to the flat wall.\n")


# --------------------------------------------------------------------------- 6
class Faces:
    def __init__(self, parts):
        self.items = []
        for name, _, b in parts:
            for ids in b.faces:
                pts = [b.verts[i] for i in ids]
                n = _newell(pts)
                ln = math.sqrt(sum(c * c for c in n))
                n = tuple(c / ln for c in n)
                d = sum(a * c for a, c in zip(n, pts[0]))
                lo = tuple(min(p[k] for p in pts) for k in range(3))
                hi = tuple(max(p[k] for p in pts) for k in range(3))
                axis = max(range(3), key=lambda k: abs(n[k]))
                a, c = [k for k in range(3) if k != axis]
                self.items.append((n, d, lo, hi, a, c, [(p[a], p[c]) for p in pts], name))

    def near(self, lo, hi):
        return [f for f in self.items if all(f[2][k] <= hi[k] and f[3][k] >= lo[k] for k in range(3))]


def _newell(pts):
    nx = ny = nz = 0.0
    for (ax, ay, az), (bx, by, bz) in zip(pts, pts[1:] + pts[:1]):
        nx += (ay - by) * (az + bz)
        ny += (az - bz) * (ax + bx)
        nz += (ax - bx) * (ay + by)
    return nx, ny, nz


def _inside2(poly, x, y):
    c = False
    for (ax, ay), (bx, by) in zip(poly, poly[1:] + poly[:1]):
        if (ay > y) != (by > y) and x < ax + (y - ay) * (bx - ax) / (by - ay):
            c = not c
    return c


def first_hit(items, o, d, tmax):
    best, who = tmax, None
    for n, dist, lo, hi, a, c, poly, name in items:
        den = n[0] * d[0] + n[1] * d[1] + n[2] * d[2]
        if abs(den) < 1e-12:
            continue
        t = (dist - (n[0] * o[0] + n[1] * o[1] + n[2] * o[2])) / den
        if t <= 1e-7 or t >= best:
            continue
        p = (o[0] + t * d[0], o[1] + t * d[1], o[2] + t * d[2])
        if any(p[k] < lo[k] - 1e-9 or p[k] > hi[k] + 1e-9 for k in range(3)):
            continue
        if _inside2(poly, p[a], p[c]):
            best, who = t, name
    return best, who


def sphere(n):
    g = math.pi * (3 - math.sqrt(5))
    out = []
    for i in range(n):
        z = 1 - 2 * (i + 0.5) / n
        r = math.sqrt(1 - z * z)
        out.append((r * math.cos(g * i), r * math.sin(g * i), z))
    return out


def probe(items, L, p, box, n=500):
    """Rays from a point in a gap: blocked, open to the room, run in a cavity, escape."""
    (x0, x1), (y0, y1), (z0, z1) = L["room"]["x"], L["room"]["y"], L["room"]["z"]
    ceil, niche_y = L["ceiling"], L["niche"]["y"][0]
    e = 1e-4
    room = ((x0 + e, y0 + e, z0 + e), (x1 - e, y1 - e, ceil - e))
    niche = ((x0 + e, niche_y + e, ceil - e), (x1 - e, y1 - e, z1 - e))
    out = {"blocked": 0, "room": 0, "cavity": 0, "escape": 0}
    lo, hi = box
    for d in sphere(n):
        t_exit = _slab_exit(p, d, lo, hi)
        t_hit, _ = first_hit(items, p, d, t_exit)
        ts = [t for t in (_slab(p, d, *room), _slab(p, d, *niche)) if t is not None]
        t_room = min(ts) if ts else 1e9
        if t_hit < min(t_room, t_exit):
            out["blocked"] += 1
        elif t_room < t_exit:
            out["room"] += 1
        else:
            q = tuple(p[k] + t_exit * d[k] for k in range(3))
            inner = q[0] > -6.45 and q[0] < 6.45 and -0.30 < q[1] < 6.05 and -0.33 < q[2] < 3.40
            out["cavity" if inner else "escape"] += 1
    return out


def _slab_exit(o, d, lo, hi):
    t1 = 1e9
    for k in range(3):
        if abs(d[k]) < 1e-12:
            continue
        a, b = (lo[k] - o[k]) / d[k], (hi[k] - o[k]) / d[k]
        t1 = min(t1, max(a, b))
    return t1


def strip_reach(items, L, p, x_range=(4.9, 5.9), n=40):
    ly, lz = L["light_line"]["y"], L["light_line"]["z"]
    free = 0
    for k in range(n):
        sx = x_range[0] + (k + 0.5) * (x_range[1] - x_range[0]) / n
        d = (sx - p[0], ly - p[1], lz - p[2])
        ln = math.sqrt(sum(c * c for c in d))
        d = tuple(c / ln for c in d)
        t, _ = first_hit(items, p, d, ln - 1e-6)
        free += t >= ln - 1e-6
    return free / n


def section_leaks(mods):
    print("## 6. Right corners in finish: rays from points inside the gaps\n")
    rows = []
    for label, m in mods:
        L = m.layout(SPEC)
        faces = Faces(m.geometry(SPEC, "finish"))
        base = L.get("base")
        for corner, pts, box in (
            ("back right", [("floor gap", (5.95, 5.61, 0.012)), ("corner joint", (6.012, 5.598, 0.9)),
                            ("top gap", (6.012, 5.1, 2.79)), ("behind niche end", (6.0245, 5.4, 2.94)),
                            ("deep in the trap", (5.95, 5.66, -0.01))],
             ((4.6, 4.2, -0.6), (6.7, 6.3, 3.7))),
            ("front right", [("floor gap", (6.012, 0.05, 0.012)), ("front joint", (6.010, 0.0015, 0.9))],
             ((4.6, -0.6, -0.6), (6.7, 1.5, 3.7))),
        ):
            items = faces.near(*box)
            for name, p in pts:
                if name == "deep in the trap" and not base:
                    continue      # inside the wall concrete before the trap existed
                r = probe(items, L, p, box)
                reach = strip_reach(items, L, p)
                rows.append((label, corner, name, "(%.3f, %.3f, %.3f)" % p, r["blocked"], r["room"],
                             r["cavity"], r["escape"], "%.2f" % reach))
    table(rows, ("version", "corner", "probe", "point", "blocked", "to room", "cavity run",
                 "escape", "niche line seen"))
    print("500 rays per point inside a 2.1 m box around the corner. 'to room' are rays that "
          "leave the gap through its opening; 'escape' would be a straight path out of the "
          "envelope; 'niche line seen' is the share of the line x=4.9…5.9 visible from the point.\n")


# --------------------------------------------------------------------------- 7
def digest(b):
    h = hashlib.sha256()
    h.update(repr((b.verts, b.faces, b.uvs, b.element, b.rand)).encode())
    return h.hexdigest()[:12]


def section_hashes(mods):
    print("## 7. Hashes by state\n")
    for label, m in mods:
        d = {s: {n: digest(b) for n, _, b in m.geometry(SPEC, s)} for s in m.STATES}
        names = sorted({n for s in d for n in d[s]})
        rows = [(n, *[d[s].get(n, "—") for s in m.STATES]) for n in names]
        print("### %s" % label)
        table(rows, ("object",) + tuple(m.STATES))
        print("shell == drawing: %s; finish == home: %s; common parts equal in all states: %s\n" % (
            d["shell"] == d["drawing"], d["finish"] == d["home"],
            all(len({d[s].get(n) for s in m.STATES}) == 1 for n in names
                if all(n in d[s] for s in m.STATES))))
    label, m = mods[-1]
    old = {k: v for k, v in SPEC.items() if k != "continuity"}
    new = dict(old, continuity={"soffit_z": 2.8, "cove_start_y": 5.2, "cove_yz": [5.4, 2.94],
                                "stone_x": [-6.0, -0.72], "glass_y": [-0.012, 0.012],
                                "island": CONT["island"], "sofa": CONT["sofa"]})
    same = all(digest(a[2]) == digest(b[2]) for s in m.STATES
               for a, b in zip(m.geometry(old, s), m.geometry(new, s)))
    print("%s: spec without continuity and spec with main continuity give the same geometry: %s\n"
          % (label, same))


# --------------------------------------------------------------------------- 8
def section_floor(mods, step=0.05):
    print("## 8. Floor continuity and clearances\n")
    rows = []
    for label, m in mods:
        L = m.layout(SPEC)
        (x0, x1), (y0, y1) = L["room"]["x"], L["room"]["y"]
        isl = cont("island")
        for stage in ("shell", "finish"):
            parts = m.geometry(SPEC, stage)
            floor = [p for p in parts if "floor" in p[0] or p[0] in ("05_slab_floor",)]
            grid = {}
            items = Faces(floor).items
            for idx, f in enumerate(items):
                if abs(f[0][2]) < 1e-6:
                    continue
                for gx in range(int(math.floor(f[2][0] / 0.1)), int(math.floor(f[3][0] / 0.1)) + 1):
                    for gy in range(int(math.floor(f[2][1] / 0.1)), int(math.floor(f[3][1] / 0.1)) + 1):
                        grid.setdefault((gx, gy), []).append(f)
            top = joint = hole = 0
            under = [0, 0]
            nx_, ny_ = int((x1 - x0) / step), int((y1 - y0) / step)
            for i in range(nx_):
                for j in range(ny_):
                    x = x0 + (i + 0.37) * step
                    y = y0 + (j + 0.61) * step
                    cand = grid.get((int(math.floor(x / 0.1)), int(math.floor(y / 0.1))), [])
                    t, _ = first_hit(cand, (x, y, 1.0), (0.0, 0.0, -1.0), 2.0)
                    z = 1.0 - t
                    if t >= 2.0:
                        hole += 1
                    elif z >= -0.0016:
                        top += 1
                    else:
                        joint += 1
                    if isl["x"][0] < x < isl["x"][1] and isl["y"][0] < y < isl["y"][1]:
                        under[0] += 1
                        under[1] += z >= -0.0016 and t < 2.0
            # clearance of everything above the floor to island, console and 06 relief zone
            others = [p for p in parts if p not in floor and p[0] not in
                      ("05_walls", "05_slab_ceiling", "05_soffit", "05_slab_floor")]
            gi = min_gap(others, ((isl["x"][0], isl["y"][0], 0.0), (isl["x"][1], isl["y"][1], isl["top_z"])))
            gc = min_gap(others, CONSOLE)
            gr = protrusion(parts, RELIEF06, y1)
            total = top + joint + hole
            rows.append((label, stage, "%.4f" % (top / total), "%.4f" % (joint / total), hole,
                         "%d/%d" % (under[1], under[0]), f3(gi), f3(gc), f3(gr)))
    table(rows, ("version", "state", "floor top", "in joints", "holes", "top under island",
                 "gap to island m", "gap to console m", "in front of wall in zone 06 m"))
    print("Vertical rays every %.2f m over the whole floor. Gaps are box distances from every "
          "part of the unit above the floor (walls and slabs excluded, cladding, ribs and site "
          "objects included) to the neighbour boxes of review 06; a part counts by its bounding "
          "box, so a gap is a lower bound. The last column is how far any face of the unit "
          "stands in front of the wall plane y=5.60 inside x=0.40…2.25, z=0.98…2.47.\n" % step)


def _part_boxes(parts):
    for _, _, b in parts:
        boxes = {}
        for ids, part in zip(b.faces, b.element):
            lo, hi = boxes.setdefault(part, ([9.0] * 3, [-9.0] * 3))
            for i in ids:
                for k in range(3):
                    lo[k], hi[k] = min(lo[k], b.verts[i][k]), max(hi[k], b.verts[i][k])
        yield from boxes.values()


def min_gap(parts, box):
    lo, hi = box
    best = 9.0
    for plo, phi in _part_boxes(parts):
        if phi[2] < 1e-4:
            continue
        d = math.sqrt(sum(max(lo[k] - phi[k], 0.0, plo[k] - hi[k]) ** 2 for k in range(3)))
        best = min(best, d)
    return best


def protrusion(parts, zone, y1):
    (x0, _, z0), (x1, _, z1) = zone
    worst = 0.0
    for _, _, b in parts:
        for ids in b.faces:
            pts = [b.verts[i] for i in ids]
            if max(p[0] for p in pts) > x0 and min(p[0] for p in pts) < x1 and \
                    max(p[2] for p in pts) > z0 and min(p[2] for p in pts) < z1:
                worst = max(worst, y1 - min(p[1] for p in pts))
    return worst


# --------------------------------------------------------------------------- 9  round 3
POST = 0.085          # posts of unit 02 on the mullion axes, modelled as opaque boxes
RAIL = ((-2.460, 4.60, 0.0), (-2.415, 5.40, 0.020))   # variant B: a 45x20 batten by the floor joint
BAND = (0.92, 1.25)   # assumed band of the main dimension of 10 on the island front plane


def crop_portrait(position=0.43, size=(390, 844)):
    """Visible u range and CSS px per 960 px: object-fit cover, object-position-x."""
    w, h = size
    shown = h * ASPECT
    left = (shown - w) * position / shown
    return (left, left + w / shown), shown / 960, (shown - w) * position


def crop_landscape(size=(844, 390)):
    w, h = size
    shown = w / ASPECT
    top = (shown - h) / 2 / shown
    return (top, 1 - top), w / 960


def box_faces(name, lo, hi):
    out = []
    for a in range(3):
        b, d = (a + 1) % 3, (a + 2) % 3
        for s in (0, 1):
            pts = []
            for pb, pd in ((0, 0), (1, 0), (1, 1), (0, 1)):
                p = [0.0, 0.0, 0.0]
                p[a], p[b], p[d] = (lo, hi)[s][a], (lo, hi)[pb][b], (lo, hi)[pd][d]
                pts.append(tuple(p))
            want = [0.0, 0.0, 0.0]
            want[a] = 1.0 if s else -1.0
            if sum(c * w for c, w in zip(_newell(pts), want)) < 0:
                pts = pts[::-1]
            out.append((name, pts))
    return out


def posts():
    return [f for e in SPEC["panes"]["edges"]
            for f in box_faces("02 posts (model)", (e - POST / 2, -POST / 2, 0.0), (e + POST / 2, POST / 2, 2.8))]


def polys_of(parts):
    return [(name, [b.verts[i] for i in ids]) for name, _, b in parts for ids in b.faces]


class Raster:
    """Z-buffer of pixel subsamples in a screen window, contract camera, back faces culled."""

    def __init__(self, frame, window, width=960, ss=2):
        x, y, z, self.shift = pose(frame)
        self.o, self.ss = (x, y, z), ss
        self.W, self.H = width * ss, round(width / ASPECT) * ss
        u0, v0, u1, v1 = window
        self.i0, self.i1 = max(0, math.floor(u0 * self.W)), min(self.W, math.ceil(u1 * self.W))
        self.j0, self.j1 = max(0, math.floor(v0 * self.H)), min(self.H, math.ceil(v1 * self.H))
        self.depth, self.name = {}, {}

    def uv(self, p):
        k = K / (p[1] - self.o[1])
        return 0.5 - self.shift + (p[0] - self.o[0]) * k, 0.5 - (p[2] - self.o[2]) * k * ASPECT

    def add(self, polys):
        o, W, H = self.o, self.W, self.H
        for name, pts in polys:
            if min(p[1] for p in pts) - o[1] < 0.05:
                continue
            n = _newell(pts)
            if sum(c * (p - q) for c, p, q in zip(n, pts[0], o)) >= 0:
                continue                      # faces away from the camera
            q = [self.uv(p) for p in pts]
            xs, ys = [a * W for a, _ in q], [b * H for _, b in q]
            ia, ib = max(self.i0, math.floor(min(xs))), min(self.i1, math.ceil(max(xs)))
            ja, jb = max(self.j0, math.floor(min(ys))), min(self.j1, math.ceil(max(ys)))
            if ia >= ib or ja >= jb:
                continue
            dist = sum(c * p for c, p in zip(n, pts[0]))
            no = sum(c * p for c, p in zip(n, o))
            poly = list(zip(xs, ys))
            for i in range(ia, ib):
                u = (i + 0.5) / W
                du = (u - 0.5 + self.shift) / K
                for j in range(ja, jb):
                    if not _inside2(poly, i + 0.5, j + 0.5):
                        continue
                    dv = (0.5 - (j + 0.5) / H) / (K * ASPECT)
                    den = n[0] * du + n[1] + n[2] * dv
                    if abs(den) < 1e-15:
                        continue
                    t = (dist - no) / den
                    if 0 < t < self.depth.get((i, j), 1e9):
                        self.depth[(i, j)], self.name[(i, j)] = t, name

    def samples(self, name):
        return [((i + 0.5) / self.W, (j + 0.5) / self.H) for (i, j), n in self.name.items() if n == name]


def window_of(frame, verts, margin=3 / 960):
    uv = [project(frame, v) for v in verts]
    us, vs = [a for a, _ in uv], [b for _, b in uv]
    return (max(0.0, min(us) - margin), max(0.0, min(vs) - margin * ASPECT),
            min(1.0, max(us) + margin), min(1.0, max(vs) + margin * ASPECT))


def visible(parts, extra, frame, target, ss=2):
    """Visible subsamples (u, v) of one object, occluded by the unit and the modelled posts."""
    verts = [p for name, pts in polys_of(parts) + extra if name == target for p in pts]
    if not verts:
        return [], ss
    r = Raster(frame, window_of(frame, verts), ss=ss)
    r.add(polys_of(parts) + extra)
    return r.samples(target), ss


def css_box(samples, frame_px, crop, ss):
    (a, b), scale, offset = crop
    inside = [(u, v) for u, v in samples if a <= u <= b]
    if not inside:
        return 0.0, "—"
    us, vs = [u for u, _ in inside], [v for _, v in inside]
    area = len(inside) / ss ** 2 * scale ** 2
    x0, x1 = min(us) * 960 * scale - offset, max(us) * 960 * scale - offset
    y0, y1 = min(vs) * 540 * scale, max(vs) * 540 * scale
    return area, "x %d–%d, y %d–%d" % (x0, x1, y0, y1)


def section_phone(mods):
    print("## 9. First frames on a phone: visible area of the site objects\n")
    p43, land = crop_portrait(0.43), crop_landscape()
    rows, shown = [], {}
    variants = []
    for label, m in mods:
        variants.append((label, m, [], ("05_stack", "05_sample")))
    if len(mods) > 1:
        variants.insert(1, ("before + rail (variant B)", mods[0][1], box_faces("rail B", *RAIL),
                            ("rail B",)))
    for label, m, extra, targets in variants:
        parts = m.geometry(SPEC, "shell")
        for target in targets:
            for frame in (1, 81):
                smp, ss = visible(parts, extra + posts(), frame, target)
                full = len(smp) / ss ** 2
                pa, pbox = css_box(smp, 960, p43, ss)
                (la, lb), lscale = land
                lan = len([1 for u, v in smp if la <= v <= lb]) / ss ** 2 * lscale ** 2
                us = [u for u, _ in smp]
                rows.append((label, target, frame, "%.0f" % full, "%.0f" % pa, pbox, "%.0f" % lan,
                             ("%.3f–%.3f" % (min(us), max(us))) if us else "—"))
                shown[(label, target, frame)] = (full, pa, smp)
    table(rows, ("version", "object", "frame", "px² 960×540", "CSS px² 390×844", "box in 390×844",
                 "CSS px² 844×390", "u range"))
    (a, b), _, _ = p43
    print("Portrait 390×844 with object-fit: cover and object-position-x 43 %% shows u %.4f…%.4f "
          "of the frame (1 CSS px = %.3f px of 960). Landscape 844×390 with cover shows the full "
          "width. Visible means the nearest surface of a subsample (2×2 per pixel) belongs to "
          "the object: the unit itself and the posts of 02 (85 mm boxes) occlude, other units "
          "are not in this build.\n" % (a, b, 960 / (844 * ASPECT)))
    label, m = mods[-1]
    L = m.layout(SPEC)
    sm = L["site"].get("sample")
    if isinstance(sm, dict):
        x0_, x1_ = sm["x"]
        rows = []
        for pos in (0.43, 0.44, 0.46, 0.474):
            (a, b), _, _ = crop_portrait(pos)
            cut = []
            for frame in (1, 81):
                us = [project(frame, (x, L["room"]["y"][1] - 0.06, 0.2))[0] for x in (x0_, x1_)]
                part = max(0.0, min(max(us), b) - max(min(us), a)) / (max(us) - min(us))
                cut.append("%.2f" % part)
            rows.append(("%.1f %%" % (pos * 100), "%.4f…%.4f" % (a, b), *cut))
        table(rows, ("object-position-x", "u shown", "share of the sample width, 1", "81"))
        print("43 % is the start position given by the brief. Unit 11 moves the crop to 58.8 % "
              "near 288; 47.4 % would be a linear move already at 81, 46 % a smoothstep.\n")
    main = L["formwork"]["main_axis"]
    y1 = L["room"]["y"][1]
    for frame in (1, 81):
        u = project(frame, (main, y1, 1.0))[0]
        (a, b), scale, offset = p43
        print("frame %d: main joint on the back wall at u=%.3f, %s" % (
            frame, u, ("x=%.0f CSS px of 390" % (u * 960 * scale - offset)) if a <= u <= b else "outside the portrait crop"))
    print()


def _segments_px(frame, edges):
    out = []
    for p, q in edges:
        (a, b), (c, d) = project(frame, p), project(frame, q)
        out.append((a * 960, b * 540, c * 960, d * 540))
    return out


def _dist_seg(x, y, s):
    ax, ay, bx, by = s
    dx, dy = bx - ax, by - ay
    t = max(0.0, min(1.0, ((x - ax) * dx + (y - ay) * dy) / (dx * dx + dy * dy or 1.0)))
    return math.hypot(x - ax - t * dx, y - ay - t * dy)


def island_edges():
    isl = cont("island")
    (x0, x1), (y0, y1), z1 = isl["x"], isl["y"], isl["top_z"]
    c = [(x, y, z) for z in (0.0, z1) for y in (y0, y1) for x in (x0, x1)]
    pairs = [(0, 1), (2, 3), (4, 5), (6, 7), (0, 2), (1, 3), (4, 6), (5, 7), (0, 4), (1, 5), (2, 6), (3, 7)]
    return [(c[a], c[b]) for a, b in pairs]


def section_dims(mods):
    print("## 10. Site objects against the drawing of 10 on 110, 115 and 122\n")
    isl = cont("island")
    rows = []
    for label, m in mods:
        parts = m.geometry(SPEC, "drawing")
        for frame in (110, 115, 122):
            segs = _segments_px(frame, island_edges())
            band = [project(frame, p) for p in ((isl["x"][0], isl["y"][0], BAND[0]), (isl["x"][1], isl["y"][0], BAND[0]),
                                                 (isl["x"][1], isl["y"][0], BAND[1]), (isl["x"][0], isl["y"][0], BAND[1]))]
            band = [(a * 960, b * 540) for a, b in band]
            for target in ("05_stack", "05_sample"):
                smp, ss = visible(parts, posts(), frame, target)
                near = min((_dist_seg(u * 960, v * 540, sg) for u, v in smp for sg in segs), default=None)
                inband = sum(_inside2(band, u * 960, v * 540) for u, v in smp)
                gap_band = min((v * 540 - max(y for _, y in band) for u, v in smp), default=None)
                on_lines = sum(1 for u, v in smp if any(_dist_seg(u * 960, v * 540, sg) < 3.0 for sg in segs))
                rows.append((label, frame, target, "%.0f" % (len(smp) / ss ** 2), f1(near), on_lines, inband,
                             f1(gap_band)))
    table(rows, ("version", "frame", "object", "visible px²", "min px to island edges",
                 "subsamples within 3 px", "in dimension band", "px below the band"))
    print("Island edges: the 12 edges of continuity.island as 10 draws them; dimension band: the "
          "front plane y=%.2f between z=%.2f and %.2f over the island length (assumed place of the "
          "main chain and its digits, above the front top edge). The site objects are the same in "
          "shell and drawing.\n" % (isl["y"][0], BAND[0], BAND[1]))


def _slot_share(m, frame, z=1.0, n=400):
    """Rays across the main joint at height z: share that ends deeper than the chamfers."""
    L = m.layout(SPEC)
    y1, main = L["room"]["y"][1], L["formwork"]["main_axis"]
    parts = [p for p in m.geometry(SPEC, "shell") if p[0] in ("05_formwork", "05_walls")]
    items = Faces(parts).near((main - 0.05, y1 - 0.01, z - 0.05), (main + 0.05, y1 + 0.5, z + 0.05))
    o = pose(frame)[:3]
    bevel = getattr(m, "MAIN_BEVEL", 0.0)
    deep = 0
    for k in range(n):
        x = main - 0.015 + 0.03 * (k + 0.5) / n
        d = (x - o[0], y1 - o[1], z - o[2])
        t, _ = first_hit(items, o, d, 2.0)
        deep += o[1] + t * d[1] > y1 + bevel + 0.0005
    return deep / n, px(frame, (main - 0.015, y1, z), (main + 0.015, y1, z), 960)


def section_traces(mods):
    print("## 11. Construction traces: main joint, chip and removed tie\n")
    rows = []
    for label, m in mods:
        L = m.layout(SPEC)
        fw, y1 = L["formwork"], L["room"]["y"][1]
        main = fw["main_axis"]
        gap = fw["main_joint"] - 2 * getattr(m, "MAIN_BEVEL", 0.0)
        for frame in (1, 81):
            share, span = _slot_share(m, frame)
            rows.append((label, frame, "%.1f / %.1f" % (px(frame, (main, y1, 1.0), (main + fw["main_joint"], y1, 1.0), 960),
                                                        px(frame, (main, y1, 1.0), (main + fw["main_joint"], y1, 1.0), 1920)),
                         "%.4f" % gap, f3(px(frame, (main, y1, 1.0), (main + gap, y1, 1.0), 960)),
                         "%.3f" % (share * span)))
    table(rows, ("version", "frame", "V width px 960 / 1920", "slot m", "slot px 960", "rays deeper than the chamfers, px 960"))
    label, m = mods[-1]
    L = m.layout(SPEC)
    fw, y1, ly, lz = L["formwork"], L["room"]["y"][1], L["light_line"]["y"], L["light_line"]["z"]
    chip, tr = fw.get("chip"), fw.get("trace")
    if chip and tr:
        rows = []
        cz = sum(chip["z"]) / 2
        tz = tr["z"]
        for frame in (1, 81, 115):
            cu, cv = project(frame, (chip["x"], y1, cz))
            tu, tv = project(frame, (tr["x"], y1, tz))
            rows.append((frame, "(%.3f, %.3f)" % (cu, cv),
                         "%.1f / %.1f" % (px(frame, (chip["x"], y1, cz), (chip["x"] + chip["width"] - getattr(m, "MAIN_BEVEL", 0.0), y1, cz), 960),
                                          px(frame, (chip["x"], y1, chip["z"][0]), (chip["x"], y1, chip["z"][1]), 960)),
                         "(%.3f, %.3f)" % (tu, tv),
                         f1(px(frame, (tr["x"] - tr["open"] / 2, y1, tz), (tr["x"] + tr["open"] / 2, y1, tz), 960))))
        table(rows, ("frame", "chip centre (u, v)", "chip extra width / length px 960", "trace (u, v)", "trace px 960"))
        alpha = math.degrees(math.atan2(y1 - ly, lz - tz))
        rows = []
        for name, shape in (("open cone", ("octagon", fw["tie_open"] / 2, fw["tie_bottom"] / 2, fw["tie_depth"])),
                            ("plug", ("octagon", fw["tie_open"] / 2, fw["plug"] / 2, fw["plug_depth"][1])),
                            ("removed tie", ("octagon", tr["open"] / 2, tr["bottom"] / 2, tr["depth"]))):
            rows.append((name, *["%.2f / %.2f" % pocket_dark(shape, a) for a in (alpha, 15, 30)]))
        table(rows, ("pocket", "niche light %.1f°: dark / lum" % alpha, "15°", "30°"))
        print("The niche line at y=%.2f, z=%.2f grazes the trace at %.1f° from the wall plane. "
              "Chip: chamfer widened from %.0f to %.0f mm over z=%.2f…%.2f on the right arris of "
              "the joint; trace: %.0f mm dish, %.1f mm deep, flat floor %.0f mm.\n"
              % (ly, lz, alpha, getattr(m, "MAIN_BEVEL", 0.0) * 1000, chip["width"] * 1000,
                 chip["z"][0], chip["z"][1], tr["open"] * 1000, tr["depth"] * 1000, tr["bottom"] * 1000))


def axis_frame(x):
    lo, hi = 1.0, float(SPEC["frames"])
    for _ in range(60):
        mid = (lo + hi) / 2
        lo, hi = (mid, hi) if pose(mid)[0] < x else (lo, mid)
    return (lo + hi) / 2


def section_handoff(mods):
    print("## 12. Hand-off to drawing 10: the joint plane meets the island\n")
    label, m = mods[-1]
    L = m.layout(SPEC)
    h, y1 = L.get("handoff"), L["room"]["y"][1]
    if not h:
        print("no hand-off in this version\n")
        return
    fa = axis_frame(h["axis_x"])
    isl = cont("island")
    rows = []
    for frame in (66, 81, fa, 92, 110, 115, 122):
        tu, tv = project(frame, h["island_top"])
        fu, fv = project(frame, h["island_floor"])
        su = project(frame, (h["axis_x"], y1, 1.0))[0]
        x, y, z, shift = pose(frame)
        xe = x + (su - 0.5 + shift) * (isl["y"][0] - y) / K
        ze = z + (isl["top_z"] - z) * (y1 - y) / (isl["y"][0] - y)
        rows.append(("%.2f" % frame, "(%.3f, %.3f)" % (tu, tv), "(%.3f, %.3f)" % (fu, fv), "%.3f" % su,
                     "%.1f" % ((su - tu) * 960), "%.3f" % xe, "%.3f" % ze))
    table(rows, ("frame", "island top at joint (u, v)", "island foot at joint (u, v)", "joint u",
                 "joint − point px 960", "edge x under the joint", "joint z behind the edge"))
    print("At frame %.2f the camera is on the joint axis: the joint of the back wall drops "
          "vertically onto the island front top edge at %s. The floor saw cut meets the island "
          "foot at %s in every frame (both lie on z=0). 'edge x under the joint' is the point of "
          "the front top edge that the joint crosses on screen; 'joint z behind the edge' is where "
          "the edge hides the joint; the chip spans z=%.2f…%.2f.\n"
          % (fa, h["island_top"], h["island_floor"], *h["chip_z"]))


def section_ribs173(mods):
    print("## 13. Frame 173: side profile of the ribs, the foot of the wall and the backing\n")
    rows = []
    for label, m in mods:
        L = m.layout(SPEC)
        rel, y1 = L["relief"], L["room"]["y"][1]
        faces = Faces(m.geometry(SPEC, "finish"))
        items = faces.near((rel["x"][0] - 0.1, y1 - 0.1, -0.1), (rel["block"][1] + 0.1, y1 + 0.2, 3.2))
        o = pose(173)[:3]
        c = rel["chamfer"]
        for k, (a, b) in enumerate(rel["ribs"]):
            seen = 0
            n = 60
            for i in range(n):
                y = rel["face_y"] + c + (rel["backing_y"] - rel["face_y"] - c) * (i + 0.5) / n
                p = (b, y, 1.5)
                d = tuple(pp - oo for pp, oo in zip(p, o))
                t, _ = first_hit(items, o, d, 1.0 + 1e-6)
                seen += t > 1.0 - 1e-5
            w9 = px(173, (b, rel["face_y"] + c, 1.5), (b, rel["backing_y"], 1.5), 960)
            rows.append((label, k + 1, "%.3f" % b, "%.2f" % (seen / n), "%.2f / %.2f" % (w9 * seen / n, 2 * w9 * seen / n)))
    table(rows, ("version", "rib", "right side x", "side seen", "visible side px 960 / 1920"))
    label, m = mods[-1]
    L = m.layout(SPEC)
    rel, y1 = L["relief"], L["room"]["y"][1]
    faces = Faces(m.geometry(SPEC, "finish"))
    items = faces.near((rel["x"][0] - 0.1, y1 - 0.1, -0.1), (rel["block"][1] + 0.1, y1 + 0.2, 3.2))
    o = pose(173)[:3]
    behind = stone = total = 0
    for i in range(120):
        x = rel["x"][0] + 0.002 + (rel["block"][0] - rel["x"][0] - 0.004) * (i + 0.5) / 120
        for j in range(40):
            z = 0.05 + 2.95 * (j + 0.5) / 40
            d = (x - o[0], y1 - o[1], z - o[2])
            t, _ = first_hit(items, o, d, 2.0)
            total += 1
            if o[1] + t * d[1] > rel["backing_y"] + 1e-4:
                if o[0] + t * d[0] < rel["x"][0]:
                    stone += 1        # through a joint of the deep stone column, left of the backing
                else:
                    behind += 1
    ly, lz = L["light_line"]["y"], L["light_line"]["z"]
    lit = rays = 0
    for i in range(40):
        lx = rel["x"][0] - 0.4 + (rel["block"][1] - rel["x"][0] + 0.8) * (i + 0.5) / 40
        for j in range(30):
            px_ = rel["x"][0] + (rel["block"][0] - rel["x"][0]) * (j + 0.5) / 30
            for z in (0.3, 1.5, 2.7):
                q = (px_, rel["backing_y"] + 0.012, z)
                d = tuple(a - b for a, b in zip(q, (lx, ly, lz)))
                t, _ = first_hit(items, (lx, ly, lz), d, 1.0 - 1e-6)
                rays += 1
                lit += t >= 1.0 - 1e-6
    print("Camera rays of 173 over the relief (x=%.2f…%.2f, z=0.05…3.00): %d of %d end behind the "
          "backing; %d pass a 6 mm joint of the deep stone column and end on the pocket wall. "
          "Rays from the niche line to points inside the backing (12 mm behind its face): %d of "
          "%d arrive.\n" % (rel["x"][0], rel["block"][0], behind, total, stone, lit, rays))


def camera_closeup(frame):
    """Camera of the continuation, the formula of the brief (core/extension.py on main)."""
    try:
        import extension            # noqa: PLC0415  main only
        eye, fwd, shift, lens, _ = extension.camera_at(frame)
        return eye, fwd, shift, lens
    except Exception:
        pass
    c = SPEC.get("continuity", {})
    A = pose(288)[:3]
    B = tuple(c.get("closeup", {}).get("end_xyz", (3.465, 1.842, 1.36)))
    H = tuple(c.get("hero", {}).get("center", (3.40, 2.38, 1.34)))
    t = (frame - 288) / 144
    u = t ** 3 * (10 - 15 * t + 6 * t * t)
    d0, d1 = math.dist(A, H), math.dist(B, H)
    p = (d0 - d0 * (d1 / d0) ** u) / (d0 - d1)
    bend = math.sin(math.pi * p) ** 2
    E = tuple(a + (b - a) * p for a, b in zip(A, B))
    E = (E[0] - 0.30 * bend, E[1], E[2] + 0.09 * bend)
    k = 1 - (1 - u) ** 4
    to = [h - e for h, e in zip(H, E)]
    ln = math.sqrt(sum(v * v for v in to))
    f = [(0, 1, 0)[i] + (to[i] / ln - (0, 1, 0)[i]) * k for i in range(3)]
    ln = math.sqrt(sum(v * v for v in f))
    return E, tuple(v / ln for v in f), pose(288)[3] * (1 - k), 32 + 19 * u


def section_reflection(mods, frame=432, n=480):
    print("## 14. Frame 432: the floor at the window in the reflection of the sphere\n")
    eye, fwd, shift, lens = camera_closeup(frame)
    c = SPEC.get("continuity", {})
    H = tuple(c.get("hero", {}).get("center", (3.40, 2.38, 1.34)))
    R = c.get("hero", {}).get("radius", 0.085)
    right = (fwd[1], -fwd[0], 0.0)
    ln = math.hypot(right[0], right[1])
    right = (right[0] / ln, right[1] / ln, 0.0)
    up = (right[1] * fwd[2] - right[2] * fwd[1], right[2] * fwd[0] - right[0] * fwd[2],
          right[0] * fwd[1] - right[1] * fwd[0])
    s = SPEC["camera"]["sensor"] / lens

    def reflect(u, v):
        d = [f + s * ((u - 0.5 + shift) * r + (0.5 - v) * w / ASPECT) for f, r, w in zip(fwd, right, up)]
        ln_ = math.sqrt(sum(x * x for x in d))
        d = [x / ln_ for x in d]
        off = [e - h for e, h in zip(eye, H)]
        b = sum(x * y for x, y in zip(d, off))
        disc = b * b - sum(x * x for x in off) + R * R
        if disc < 0 or b >= 0:
            return None
        t = -b - math.sqrt(disc)
        p = [e + t * x for e, x in zip(eye, d)]
        nn = [(a - h) / R for a, h in zip(p, H)]
        k = 2 * sum(x * y for x, y in zip(d, nn))
        return p, [x - k * y for x, y in zip(d, nn)]

    rows = []
    for label, m in mods:
        L = m.layout(SPEC)
        th = L.get("threshold")
        gy = (th["glass_y"] if th else c.get("glass_y", (-0.012, 0.012)))
        g_in = max(gy)
        floor_from = th["floor_from"] if th else L["parquet"]["y"][0]
        sill_to = th["y"][1] if th else -L["saw_cuts"]["width"] / 2
        j0, j1 = L["reveals"]["jambs"]
        count = {"floor in front": 0, "floor behind the pane": 0, "open gap": 0, "sill": 0}
        for i in range(n):
            for j in range(n):
                u, v = 0.27 + 0.46 * (i + 0.5) / n, 0.1 + 0.8 * (j + 0.5) / n
                r = reflect(u, v)
                if not r:
                    continue
                p, d = r
                if d[1] >= 0 or d[2] >= 0:
                    continue
                tf = -p[2] / d[2]
                xf, yf = p[0] + tf * d[0], p[1] + tf * d[1]
                if not (j0 < xf < j1 and -0.10 <= yf <= 0.10):
                    continue          # only the 20 cm band of floor and sill at the glass line
                if yf >= floor_from:
                    count["floor in front" if yf >= g_in else "floor behind the pane"] += 1
                elif yf > sill_to:
                    count["open gap"] += 1
                else:
                    count["sill"] += 1
        area = (0.46 * 960 / n) * (0.8 * 540 / n)
        rows.append((label, "%.4f" % (floor_from - g_in), "%.4f" % (floor_from - sill_to),
                     *["%.2f" % (count[k] * area) for k in count]))
    table(rows, ("version", "floor edge − inner pane m", "open gap m", "floor in front px²",
                 "floor under the pane px²", "open gap px²", "sill px²"))
    r = reflect(0.47, 0.47)
    p, d = r
    t = -p[1] / d[1] if d[1] < 0 else None
    where = "goes into the room" if t is None else "meets y=0 at x=%.2f, z=%.2f" % (p[0] + t * d[0], p[2] + t * d[2])
    print("Rays over the sphere image at 432 (%dx%d samples, frame 960×540, %s camera), reflected "
          "by a perfect mirror and followed to z=0 inside the opening, within 10 cm of y=0. "
          "'floor under the pane' is floor that runs past the inner pane; 'open gap' is the slot "
          "between the floor edge and the sill, down to the slab. The reflection around "
          "(0.47, 0.47) %s, through the opening x=%.2f…%.2f: no surface of 05 there.\n"
          % (n, n, "core/extension.py" if _has_extension() else "brief formula", where, *mods[-1][1].layout(SPEC)["reveals"]["jambs"]))


# --------------------------------------------------------------------------- 15  round 4
GROUP = ("05_stack", "05_sample")      # the site group of shell and drawing
FIRST = (1, 12, 30, 60, 81)            # frames of the brief, measured at 60 fps
DISTINCT = (1.5, 4.0)                  # a narrow face reads: px wide at 960 and px² visible in the crop
PART_NAMES = {("05_stack", 1): "pad L", ("05_stack", 2): "pad R", ("05_stack", 3): "base",
              ("05_stack", 4): "sheet", ("05_sample", 1): "sample"}


def _unit(n):
    ln = math.sqrt(sum(c * c for c in n))
    return tuple(c / ln for c in n)


def group_polys(parts, extra=()):
    """All polygons; faces of the site group are labelled 'object#face'."""
    return [("%s#%d" % (name, k) if name in GROUP else name, [b.verts[i] for i in ids])
            for name, _, b in parts for k, ids in enumerate(b.faces)] + list(extra)


def end_faces(parts):
    """{(object, face): (part, area, unit normal)} for the narrow faces of the site group.

    A narrow face has less than a quarter of the area of the largest face of its
    part and turns more than 10° from it: sheet edges, end grain, bevel, chip.
    """
    out = {}
    for name, _, b in parts:
        if name not in GROUP:
            continue
        faces = []
        for k, (ids, part) in enumerate(zip(b.faces, b.element)):
            n = _newell([b.verts[i] for i in ids])
            faces.append((k, part, 0.5 * math.sqrt(sum(c * c for c in n)), _unit(n)))
        big = {}
        for k, part, area, n in faces:
            if area > big.get(part, (0.0, None))[0]:
                big[part] = (area, n)
        for k, part, area, n in faces:
            am, nm = big[part]
            if area < 0.25 * am and abs(sum(a * c for a, c in zip(n, nm))) < math.cos(math.radians(10)):
                out[(name, k)] = (part, area, n)
    return out


def face_width(frame, pts, width=960):
    """Mean projected width of a narrow face in px: projected area over the longest projected edge."""
    q = [project(frame, p) for p in pts]
    q = [(a * width, b * width / ASPECT) for a, b in q]
    area = abs(sum(a * d - c * b for (a, b), (c, d) in zip(q, q[1:] + q[:1]))) / 2
    edge = max(math.hypot(q[i][0] - q[i - 1][0], q[i][1] - q[i - 1][1]) for i in range(len(q)))
    return area / edge if edge else 0.0


def first_frames(m, frames=FIRST, crop=None, ss=2, stage="shell"):
    """Visible site group inside a screen crop; the unit and the posts of 02 occlude.

    Per frame: area in CSS px², visible box and width in CSS px, and every narrow
    face seen inside the crop with its projected width (px of 960) and its
    visible area (px² of 960).
    """
    (a, b), scale, offset = crop or crop_portrait(0.43)
    parts = m.geometry(SPEC, stage)
    polys = group_polys(parts, posts())
    ends = end_faces(parts)
    faces = {(name, k): [g.verts[i] for i in ids] for name, _, g in parts if name in GROUP
             for k, ids in enumerate(g.faces)}
    verts = [p for pts in faces.values() for p in pts]
    out = {}
    for f in frames:
        r = Raster(f, window_of(f, verts), ss=ss)
        r.add(polys)
        inside = [((i + 0.5) / r.W, (j + 0.5) / r.H, n) for (i, j), n in r.name.items()
                  if n.split("#")[0] in GROUP and a <= (i + 0.5) / r.W <= b]
        res = {"area": len(inside) / ss ** 2 * scale ** 2, "box": None, "width": 0.0, "ends": []}
        if inside:
            us, vs = [u for u, _, _ in inside], [v for _, v, _ in inside]
            res["box"] = (min(us) * 960 * scale - offset, max(us) * 960 * scale - offset,
                          min(vs) * 540 * scale, max(vs) * 540 * scale)
            res["width"] = res["box"][1] - res["box"][0]
        count = {}
        for _, _, n in inside:
            name, k = n.split("#")
            if (name, int(k)) in ends:
                count[(name, int(k))] = count.get((name, int(k)), 0) + 1
        for key, c in sorted(count.items(), key=lambda kv: -kv[1]):
            part, _, normal = ends[key]
            res["ends"].append({"object": key[0], "face": key[1], "normal": normal, "px2": c / ss ** 2,
                                "part": PART_NAMES.get((key[0], part), "%s/%d" % (key[0], part)),
                                "width": face_width(f, faces[key]),
                                "dx": max(p[0] for p in faces[key]) - min(p[0] for p in faces[key])})
        out[f] = res
    return out


def distinct(ends):
    return [e for e in ends if e["width"] >= DISTINCT[0] and e["px2"] >= DISTINCT[1]]


def _face_kind(e):
    n, part = e["normal"], e["part"]
    if abs(n[0]) > 0.9:
        return "side end"
    if n[1] < -0.9:
        return "end grain" if part.startswith("pad") else "front edge"
    if n[2] > 0.9:
        return "top edge"
    if n[1] < -0.2 and n[2] > 0.2:
        return "chip" if e["dx"] < 0.05 else "bevel"
    return "(%.2f, %.2f, %.2f)" % n


def section_first(mods):
    print("## 15. Frames 1…81: the site group in the portrait crop and on a 1440×900 screen\n")
    rows, ends = [], {}
    crops = (("390×844, 43 %", crop_portrait(0.43), 390 * 844),
             ("1440×900, 43 %", crop_portrait(0.43, (1440, 900)), 1440 * 900),
             ("1440×900, 50 %", crop_portrait(0.50, (1440, 900)), 1440 * 900))
    for label, m in mods:
        for cname, crop, screen in crops:
            frames = FIRST if cname.startswith("390") else (1, 30, 81)
            for f, r in first_frames(m, frames, crop).items():
                box = ("x %.0f–%.0f, y %.0f–%.0f" % r["box"]) if r["box"] else "—"
                rows.append((label, cname, f, "%.0f" % r["area"], "%.2f %%" % (100 * r["area"] / screen),
                             "%.1f" % r["width"], box, len(distinct(r["ends"]))))
                if cname.startswith("390") and f == 1:
                    ends[label] = r["ends"]
    table(rows, ("version", "screen, object-position-x", "frame", "CSS px²", "share of screen",
                 "visible width CSS px", "box CSS px", "narrow faces that read"))
    rows = []
    for label, es in ends.items():
        for e in es:
            rows.append((label, e["object"], e["part"], e["face"], _face_kind(e), "%.2f" % e["width"],
                         "%.1f" % (e["width"] * 844 * ASPECT / 960), "%.1f" % e["px2"],
                         "yes" if e in distinct(es) else "no"))
    table(rows, ("version", "object", "part", "face", "kind", "width px of 960", "width CSS px",
                 "visible px² of 960", "reads"))
    print("Cover crop: the video is scaled to the screen height and object-position-x picks the "
          "visible strip (390×844 at 43 %%: u %.4f…%.4f; 1440×900 at 43 %%: u %.4f…%.4f). Area and "
          "box count 2×2 subsamples per pixel whose nearest surface belongs to 05_stack or "
          "05_sample; the unit and the posts of 02 occlude. A narrow face is smaller than a quarter "
          "of the largest face of its part and turns more than 10° from it; it reads when it is at "
          "least %.1f px wide at 960 (%.1f CSS px on the phone) and %.0f px² of it are visible "
          "inside the crop. Geometry only: whether a face reads in the render also depends on "
          "07 and 08.\n" % (*crop_portrait(0.43)[0], *crop_portrait(0.43, (1440, 900))[0],
                            DISTINCT[0], DISTINCT[0] * 844 * ASPECT / 960, DISTINCT[1]))


# --------------------------------------------------------------------------- 16
def site_parts(m, stage="shell"):
    """{label: faces} of the convex parts of the site group."""
    out = {}
    for name, _, b in m.geometry(SPEC, stage):
        if name in GROUP:
            for ids, part in zip(b.faces, b.element):
                out.setdefault(PART_NAMES.get((name, part), "%s/%d" % (name, part)), []).append(
                    [b.verts[i] for i in ids])
    return out


def _planes(faces):
    allv = [p for f in faces for p in f]
    c = tuple(sum(p[k] for p in allv) / len(allv) for k in range(3))
    out = []
    for f in faces:
        n = _unit(_newell(f))
        d = sum(a * b for a, b in zip(n, f[0]))
        if sum(a * b for a, b in zip(n, c)) > d:
            n, d = tuple(-x for x in n), -d
        out.append((n, d))
    return out


def _probes(faces):
    for f in faces:
        yield from f
        yield tuple(sum(p[k] for p in f) / len(f) for k in range(3))
        for p, q in zip(f, f[1:] + f[:1]):
            yield tuple((a + b) / 2 for a, b in zip(p, q))


def penetration(a, b):
    """Deepest probe point of the faces a inside the convex solid b, m; negative: a lower bound of the gap."""
    pl = _planes(b)
    return max(-max(sum(x * y for x, y in zip(n, p)) - d for n, d in pl) for p in _probes(a))


def convex(faces, tol=1e-9):
    pl = _planes(faces)
    return all(sum(x * y for x, y in zip(n, p)) - d <= tol for p in _probes(faces) for n, d in pl)


def _seg_dist(p, a, b):
    d = [y - x for x, y in zip(a, b)]
    t = max(0.0, min(1.0, sum((x - y) * z for x, y, z in zip(p, a, d)) / (sum(z * z for z in d) or 1.0)))
    return math.dist(p, [x + t * z for x, z in zip(a, d)])


def _one_way(a, b):
    edges = [(p, q) for f in b for p, q in zip(f, f[1:] + f[:1])]
    pts = list(_probes(a)) + [tuple(p + (q - p) * k / 20 for p, q in zip(e0, e1))
                              for f in a for e0, e1 in zip(f, f[1:] + f[:1]) for k in range(1, 20)]
    best = min(_seg_dist(p, *e) for p in pts for e in edges)
    for f in b:      # points of a over the faces of b
        n = _unit(_newell(f))
        ax = max(range(3), key=lambda k: abs(n[k]))
        i, j = [k for k in range(3) if k != ax]
        poly = [(v[i], v[j]) for v in f]
        for p in pts:
            h = sum(x * (pc - fc) for x, pc, fc in zip(n, p, f[0]))
            q = [pc - h * nc for pc, nc in zip(p, n)]
            if _inside2(poly, q[i], q[j]):
                best = min(best, abs(h))
    return best


def clearance(a, b):
    """Smallest distance between two separate solids, m: vertices, sampled edges and faces both ways."""
    return min(_one_way(a, b), _one_way(b, a))


def section_site(mods):
    print("## 16. Supports, contacts and clearances of the site group\n")
    label, m = mods[-1]
    L = m.layout(SPEC)
    site, y1, z0 = L["site"], L["room"]["y"][1], L["room"]["z"][0]
    S = site_parts(m)
    rows = []
    for a, b in ((x, y) for x in S for y in S if x != y):
        d = penetration(S[a], S[b])
        if d > -0.002:
            rows.append((a, b, "%.5f" % d))
    table(rows, ("part", "rests in", "depth m"))
    pads, base, sh, sm = site["pads"], site["base"], site["sheet"], site["sample"]
    rows = [
        ("pads on the floor bays (z=%.3f)" % z0, "%.4f" % (z0 - pads["z"][0])),
        ("sheet head in the formwork (y=%.3f)" % y1, "%.4f" % (sh["back_top"][0] - y1)),
        ("sample head in the formwork", "%.4f" % (sm["back_top"][0] - y1)),
        ("slot under the base: height", "%.4f" % (base["z"][0] - z0)),
        ("slot under the base: open length between the pads",
         "%.3f" % (pads["x"][1][0] - pads["x"][0][1])),
        ("base behind: off the formwork", "%.4f" % (y1 - base["y"][1])),
        ("sample to sheet: smallest distance", "%.4f" % clearance(S["sample"], S["sheet"])),
        ("sample overhang past the right end of the base", "%.3f" % (sm["x"][1] - base["x"][1])),
        ("sample right edge to the joint axis", "%.3f" % (L["formwork"]["main_axis"] - sm["x"][1])),
        ("group front to the back of the island", "%.3f" % (site["stack"][0][1] - cont("island")["y"][1])),
        ("group front to the inner pane", "%.3f" % (site["stack"][0][1] - L["threshold"]["glass_y"][1])),
        ("sample top above the sheet top", "%.3f" % (sm["top"] - sh["top"])),
        ("thickness: sample, sheets, pads", "%.3f, %.3f, %.3f×%.3f" % (sm["size"][2], base["thickness"],
                                                                    *pads["size"])),
        ("lean: sample, sheet (degrees from vertical)", "%.1f, %.1f" % (sm["lean"], sh["lean"])),
        ("sample convex (chip included)", "yes" if convex(S["sample"]) else "NO"),
    ]
    table(rows, ("check, current version", "m"))
    print("Depth: the deepest vertex, face centre or edge midpoint of one part inside the convex "
          "solid of another; every pair closer than 2 mm is listed, so an unlisted pair stands "
          "at least 2 mm apart. Pads bite into the floor bays and the heads of the leaning parts "
          "bite into the formwork by the same EMBED; their back lower arrises rest on the base. "
          "The base rests on the two pads only; the centre of the sample (x=%.3f) lies between "
          "the pads (x=%.3f and %.3f), and its right end passes the shorter base by %.3f m, so "
          "the base corner stays off the joint on screen.\n"
          % (sum(sm["x"]) / 2, sum(pads["x"][0]) / 2, sum(pads["x"][1]) / 2, sm["x"][1] - base["x"][1]))


# --------------------------------------------------------------------------- 17
def bevel_line(L):
    """Lower arris of the light bevel of the sample: two points along x, outside the chip."""
    sm = L["site"]["sample"]
    th = math.radians(sm["lean"])
    (y, z), (_, length, thick), c = sm["foot"], sm["size"], sm["bevel"]
    vv, ww = length - c, thick
    p = (y + vv * math.sin(th) - ww * math.cos(th), z + vv * math.cos(th) + ww * math.sin(th))
    x0 = sm["x"][0] + max(dx for dx, _ in sm["chip"])
    return (x0, p[0], p[1]), (sm["x"][1], p[0], p[1])


def section_edge(mods, frames=(1, 30, 66, 81, 95, 110, 115, 122)):
    print("## 17. The bevel of the sample, the joint and the front edge of the island of 10\n")
    label, m = mods[-1]
    L = m.layout(SPEC)
    isl, main, y1 = cont("island"), L["formwork"]["main_axis"], L["room"]["y"][1]
    a, b = bevel_line(L)
    e0, e1 = (isl["x"][0], isl["y"][0], isl["top_z"]), (isl["x"][1], isl["y"][0], isl["top_z"])
    rows = []
    for f in frames:
        (ua, va), (ub, vb) = project(f, a), project(f, b)
        (uc, vc), (ud, vd) = project(f, e0), project(f, e1)
        ang_b = math.degrees(math.atan2((vb - va) * 540, (ub - ua) * 960))
        ang_e = math.degrees(math.atan2((vd - vc) * 540, (ud - uc) * 960))
        uj = project(f, (main, y1, b[2]))[0]
        uh = project(f, L["handoff"]["island_top"])
        st = ", ".join(k for k, (p, q) in spans(f).items() if p <= ub <= q)
        rows.append((f, st, "%.3f" % ang_b, "%.3f" % ang_e, "%.1f" % (va * 540), "%.1f" % (vc * 540),
                     "%.1f" % ((va - vc) * 540), "%.1f" % ((uj - ub) * 960),
                     "%.1f, %.1f" % ((uh[0] - ub) * 960, (uh[1] - va) * 540)))
    table(rows, ("frame", "state at the bevel end", "bevel angle °", "island edge angle °", "bevel v px",
                 "island edge v px", "bevel below the edge px", "bevel end → joint px",
                 "bevel end → hand-off point px (x, y)"))
    print("Both lines run along x: the bevel arris from x=%.3f to %.3f at y=%.4f, z=%.4f and the "
          "front top edge of continuity.island at y=%.2f, z=%.2f. The camera has no roll or yaw, "
          "so both stay horizontal on screen at every frame. The bevel ends %.2f m left of the "
          "joint axis at the height of the joint chip (z=%.2f…%.2f): the eye runs along the light "
          "line to the joint, and 10 starts the island at the same axis.\n"
          % (a[0], b[0], a[1], a[2], isl["y"][0], isl["top_z"], main - b[0], *L["handoff"]["chip_z"]))
    print("Posts of 02 against the site group, full 16:9 frame (u of the projected vertices):\n")
    rows = []
    verts = [p for name, _, g in m.geometry(SPEC, "shell") if name in GROUP for p in g.verts]
    (pa, pb), _, _ = crop_portrait(0.43)
    last = None
    for f in range(1, 289):
        us = [project(f, p)[0] for p in verts]
        lo, hi = min(us), max(us)
        cross = [e for e in SPEC["panes"]["edges"] if lo <= screen_x(f, e) <= hi]
        state = "cut by post %s" % ", ".join("%.1f" % e for e in cross) if cross else ""
        if hi < pa:
            state = (state + "; " if state else "") + "outside the portrait crop"
        if state != last:
            rows.append((f, "%.3f…%.3f" % (lo, hi), state or "whole, between posts",
                         ", ".join("%s %.3f…%.3f" % (k, p, q) for k, (p, q) in spans(f).items())))
            last = state
    table(rows, ("from frame", "group u", "group", "states on screen"))
    print("A row starts where the situation changes. The boundary between two states is the "
          "centre of an opaque post; shell and drawing build the group from the same data, so the "
          "shell/drawing boundary passes it without a change. At the drawing/finish boundary the "
          "group ends at the post centre, under the post.\n")


# --------------------------------------------------------------------------- 18
def _items(polys):
    out = []
    for name, pts in polys:
        n = _unit(_newell(pts))
        d = sum(a * c for a, c in zip(n, pts[0]))
        lo = tuple(min(p[k] for p in pts) for k in range(3))
        hi = tuple(max(p[k] for p in pts) for k in range(3))
        ax = max(range(3), key=lambda k: abs(n[k]))
        i, j = [k for k in range(3) if k != ax]
        out.append((n, d, lo, hi, i, j, [(p[i], p[j]) for p in pts], name))
    return out


def emitter(kind, L, nu, nv):
    """Lambert patches of equal radiance: the glazed opening (kind 'window') or the soffit."""
    (x0, x1), (y0, _) = L["room"]["x"], L["room"]["y"]
    if kind == "window":
        j0, j1 = L["reveals"]["jambs"]
        head = L["ceiling"]
        da = (j1 - j0) * head / (nu * nv)
        return [((j0 + (i + 0.5) * (j1 - j0) / nu, 0.0, (k + 0.5) * head / nv), (0, 1, 0), da)
                for i in range(nu) for k in range(nv)]
    ceil, ny = L["ceiling"], L["niche"]["y"][0]
    da = (x1 - x0) * (ny - y0) / (nu * nv)
    return [((x0 + (i + 0.5) * (x1 - x0) / nu, y0 + (k + 0.5) * (ny - y0) / nv, ceil), (0, 0, -1), da)
            for i in range(nu) for k in range(nv)]


def irradiance(items, p, n, src):
    e = 0.0
    for q, nq, da in src:
        d = [b - a for a, b in zip(p, q)]
        r = math.sqrt(sum(c * c for c in d))
        d = [c / r for c in d]
        cp, cq = sum(a * b for a, b in zip(n, d)), -sum(a * b for a, b in zip(nq, d))
        if cp > 0 and cq > 0 and first_hit(items, p, d, r - 1e-4)[0] >= r - 1e-4:
            e += cp * cq * da / (r * r)
    return e / math.pi


def light_points(L):
    site, (_, y1) = L["site"], L["room"]["y"]
    sm, base = site["sample"], site["base"]
    th = math.radians(sm["lean"])
    up, fn = (0, math.sin(th), math.cos(th)), (0, -math.cos(th), math.sin(th))
    (yf, zf), (_, length, thick), c = sm["foot"], sm["size"], sm["bevel"]
    xm = sum(sm["x"]) / 2
    xb = (base["x"][0] + sm["x"][0]) / 2     # base edge left of the sample, in front of the sheet

    def on(s, w):
        return (xm, yf + s * up[1] + w * fn[1], zf + s * up[2] + w * fn[2])

    return {
        "sample face (middle)": (on(length / 2, thick + 1e-3), fn),
        "sample bevel (middle)": (on(length - c / 2 + 7e-4, thick - c / 2 + 7e-4),
                                  _unit([a + b for a, b in zip(up, fn)])),
        "base front edge": ((xb, base["y"][0] - 1e-3, sum(base["z"]) / 2), (0, -1, 0)),
        "floor in the slot under the base": ((xb, sum(base["y"]) / 2, 1e-3), (0, 0, 1)),
        "floor 0.6 m in front of the group": ((xb, base["y"][0] - 0.6, 1e-3), (0, 0, 1)),
        "base top in front of the sample foot": ((xm, sm["front_foot"][0] - 4e-3, base["z"][1] + 1e-3), (0, 0, 1)),
        "wall 15 mm above the sample": ((xm, y1 - 1e-3, sm["top"] + 0.015), (0, -1, 0)),
        "wall at z=1.0 (reference)": ((xm, y1 - 1e-3, 1.0), (0, -1, 0)),
    }


def section_light(mods, stage="shell"):
    print("## 18. Plain light models at the site group (current version)\n")
    label, m = mods[-1]
    L = m.layout(SPEC)
    box = ((-4.2, 4.9, -0.1), (-1.9, 5.75, 0.9))
    polys = [pp for pp in polys_of(m.geometry(SPEC, stage))
             if all(min(p[k] for p in pp[1]) <= box[1][k] and max(p[k] for p in pp[1]) >= box[0][k]
                    for k in range(3))]
    items = _items(polys + posts())
    src = {"window": emitter("window", L, 48, 14), "soffit": emitter("soffit", L, 48, 24)}
    rows = []
    for name, (p, n) in light_points(L).items():
        rows.append((name, *("%.3f" % irradiance(items, p, n, s) for s in src.values())))
    table(rows, ("point", "glazed opening", "soffit"))
    print("Relative irradiance, Lambert patches of equal radiance (the glazed opening between the "
          "jambs up to the head, or the soffit up to the niche), occluded by the unit near the "
          "group and by the posts of 02. Neither is the light of 08: the two columns bracket a "
          "window key and a top light. The bevel turns 45° towards the soffit, the base edge "
          "faces the opening and the slot under the base stays dark in both.\n")

def _has_extension():
    try:
        import extension  # noqa: F401, PLC0415
        return True
    except Exception:
        return False


SECTIONS = ("project", "coverage", "ribs", "gap", "ties", "leaks", "hashes", "floor",
            "phone", "dims", "traces", "handoff", "ribs173", "reflection",
            "first", "site", "edge", "light")


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--before", type=Path, help="an older build.py to print next to the current one")
    ap.add_argument("--only", choices=SECTIONS, nargs="*")
    args = ap.parse_args()
    mods = []
    if args.before:
        mods.append(("before", load(args.before)))
    mods.append(("current", load(HERE / "build.py")))
    L = mods[-1][1].layout(SPEC)
    print("# Unit 05 measurements, spec seed %s, continuity %s\n"
          % (SPEC.get("seed"), "present" if "continuity" in SPEC else "absent (fallback values)"))
    want = args.only or SECTIONS
    if "project" in want:
        section_project(mods)
    if "coverage" in want:
        section_coverage(L)
    if "ribs" in want:
        section_ribs(L)
    if "gap" in want:
        section_gap(mods)
    if "ties" in want:
        section_ties(mods)
    if "leaks" in want:
        section_leaks(mods)
    if "hashes" in want:
        section_hashes(mods)
    if "floor" in want:
        section_floor(mods)
    if "phone" in want:
        section_phone(mods)
    if "dims" in want:
        section_dims(mods)
    if "traces" in want:
        section_traces(mods)
    if "handoff" in want:
        section_handoff(mods)
    if "ribs173" in want:
        section_ribs173(mods)
    if "reflection" in want:
        section_reflection(mods)
    if "first" in want:
        section_first(mods)
    if "site" in want:
        section_site(mods)
    if "edge" in want:
        section_edge(mods)
    if "light" in want:
        section_light(mods)


if __name__ == "__main__":
    main()
