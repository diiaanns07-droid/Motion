"""Unit 05 · reproducible calculations for round 2 (no Blender, standard library only).

Run from the repository root:

    python units/05-shell/measure.py
    python units/05-shell/measure.py --before build/r1_build.py   # side by side

`--before` takes an older build.py, for example the round 1 version:
git show 94eed62:units/05-shell/build.py > build/r1_build.py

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
from contract import SPEC, pose, spans  # noqa: E402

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


SECTIONS = ("project", "coverage", "ribs", "gap", "ties", "leaks", "hashes", "floor")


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


if __name__ == "__main__":
    main()
