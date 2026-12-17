"""Measure unit 06 without Blender: triangles, contacts, visible widths and softness.

python units/06-furniture/measure.py                      # current build.py
python units/06-furniture/measure.py --module OLD.py      # any earlier build.py, e.g. round 1
python units/06-furniture/measure.py --set THROW_STYLE=waves   # a compared variant
python units/06-furniture/measure.py --compare OLD.py      # silhouette shift against OLD.py
Standard library only. Widths are projected silhouettes clipped to each stage's span on the
contract camera (no occlusion); softness figures are computed on the generated meshes.
"""
import argparse
import importlib.util
import json
import math
import sys
from pathlib import Path

sys.dont_write_bytecode = True
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1] / "core"))
from contract import SPEC, pose, spans  # noqa: E402  (old and new bases both provide these)

FRAMES = (173, 207, 235, 250, 279, 288)
KEY3 = (235, 279, 288, 320, 342, 372)  # round 3 acceptance frames, 289+ only in home
WIDTH, HEIGHT = 1920, 1080
STAGE_OF = {"island": ("finish", "home"), "console": ("finish", "home")}
C = SPEC.get("continuity", {})
HERO = tuple(C.get("hero", {}).get("center", (3.40, 2.38, 1.34)))
HERO_R = C.get("hero", {}).get("radius", 0.085)

try:  # round 3 base: the shared close-up camera
    from extension import camera_at as _camera_at  # noqa: E402
except ImportError:  # old base: the formula published in the round 3 brief
    _camera_at = None


def camera(frame):
    """(eye, forward, shift, lens mm) for 1..432; 289..432 is the home close-up."""
    hold, last = 288, 432
    x, y, z, shift = pose(min(frame, hold))
    if frame <= hold:
        return (x, y, z), (0.0, 1.0, 0.0), shift, SPEC["camera"]["lens"]
    if _camera_at is not None:
        eye, forward, shift, lens, _ = _camera_at(frame)
        return eye, forward, shift, lens
    a, b = (3.98, -1.86, 1.43), (3.465, 1.842, 1.36)
    t = (frame - hold) / (last - hold)
    u = t ** 3 * (10 - 15 * t + 6 * t * t)
    d0, d1 = math.dist(a, HERO), math.dist(b, HERO)
    p = (d0 - d0 * (d1 / d0) ** u) / (d0 - d1)
    bend = math.sin(math.pi * p) ** 2
    eye = tuple(a[i] + (b[i] - a[i]) * p + (-0.30, 0.0, 0.09)[i] * bend for i in range(3))
    k = 1 - (1 - u) ** 4
    to = _unit([HERO[i] - eye[i] for i in range(3)])
    forward = _unit([(0.0, 1.0, 0.0)[i] + (to[i] - (0.0, 1.0, 0.0)[i]) * k for i in range(3)])
    return eye, tuple(forward), -0.18706 * (1 - k), 32.0 + 19.0 * u


def view(frame, p, width=WIDTH):
    """Image fraction (u, v) from the top left, depth along the axis, and px per metre."""
    eye, fwd, shift, lens = camera(frame)
    right = _unit([fwd[1], -fwd[0], 0.0])
    up = [right[1] * fwd[2] - right[2] * fwd[1], right[2] * fwd[0] - right[0] * fwd[2],
          right[0] * fwd[1] - right[1] * fwd[0]]
    d = [p[i] - eye[i] for i in range(3)]
    depth = sum(d[i] * fwd[i] for i in range(3))
    k = lens / (SPEC["camera"]["sensor"] * depth)
    return (0.5 - shift + sum(d[i] * right[i] for i in range(3)) * k,
            0.5 - sum(d[i] * up[i] for i in range(3)) * k * 16 / 9, depth, k * width)


def load(path):
    spec = importlib.util.spec_from_file_location("unit06_measured", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def project(frame, p):
    x, y, z, shift = pose(frame)
    k = SPEC["camera"]["lens"] / ((p[1] - y) * SPEC["camera"]["sensor"])
    return 0.5 - shift + (p[0] - x) * k, 0.5 - (p[2] - z) * k * WIDTH / HEIGHT


def groups(parts):
    out = {}
    for p in parts:
        key = p["group"]
        if p["name"].startswith(("06_throw", "06_pillow")):
            key = p["name"][3:].split("_")[0]
        out.setdefault(key, []).append(p)
    return out


def widths(parts):
    """Visible silhouette width and height in px per group, frame and stage span."""
    table = {}
    for name, members in groups(parts).items():
        pts = [v for p in members for v in p["verts"][::5]]
        for f in FRAMES:
            uv = [project(f, v) for v in pts]
            u0, u1 = min(u for u, _ in uv), max(u for u, _ in uv)
            v0, v1 = min(v for _, v in uv), max(v for _, v in uv)
            for stage, (a, b) in spans(f).items():
                if stage not in STAGE_OF.get(name, ("home",)):
                    continue
                w = (min(u1, b, 1.0) - max(u0, a, 0.0)) * WIDTH
                h = (min(v1, 1.0) - max(v0, 0.0)) * HEIGHT
                if w > 0 and h > 0:
                    table.setdefault(name, {})["%d %s" % (f, stage)] = (round(w), round(h))
    return table


def area_normal(v, f):
    n = [0.0, 0.0, 0.0]
    for i in range(len(f)):
        a, b = v[f[i]], v[f[(i + 1) % len(f)]]
        n[0] += (a[1] - b[1]) * (a[2] + b[2])
        n[1] += (a[2] - b[2]) * (a[0] + b[0])
        n[2] += (a[0] - b[0]) * (a[1] + b[1])
    return n


def _unit(n):
    s = math.sqrt(sum(c * c for c in n)) or 1.0
    return [c / s for c in n]


def pillow_softness(body, welt):
    """Flat share of the camera-facing panel, outline concavity and corner spread."""
    v, faces = body["verts"], body["faces"]
    normals = [area_normal(v, f) for f in faces]
    front = [n for n in normals if n[1] < -0.2 * math.sqrt(sum(c * c for c in n))]
    n0 = _unit([sum(n[k] for n in front) for k in range(3)])
    total = flat = tilt = 0.0
    for n in normals:
        a = math.sqrt(sum(c * c for c in n))
        if a < 1e-15:
            continue
        cos = sum(n[k] * n0[k] for k in range(3)) / a
        if cos > 0.5:
            total += a
            flat += a if cos > math.cos(math.radians(8.0)) else 0.0
            tilt += a * math.degrees(math.acos(min(1.0, cos)))
    ring = 10
    pts = welt["verts"]
    centres = [[sum(pts[i + j][k] for j in range(ring)) / ring for k in range(3)]
               for i in range(0, len(pts) - ring + 1, ring)]
    e1 = _unit([n0[1], -n0[0], 0.0])
    e2 = [n0[1] * e1[2] - n0[2] * e1[1], n0[2] * e1[0] - n0[0] * e1[2], n0[0] * e1[1] - n0[1] * e1[0]]
    flat2 = [(sum(c[k] * e1[k] for k in range(3)), sum(c[k] * e2[k] for k in range(3))) for c in centres]
    cx = sum(p[0] for p in flat2) / len(flat2)
    cy = sum(p[1] for p in flat2) / len(flat2)
    poly = sorted(flat2, key=lambda p: math.atan2(p[1] - cy, p[0] - cx))
    area = abs(sum(a[0] * b[1] - b[0] * a[1] for a, b in zip(poly, poly[1:] + poly[:1]))) / 2
    hull = convex_hull(flat2)
    hull_area = abs(sum(a[0] * b[1] - b[0] * a[1] for a, b in zip(hull, hull[1:] + hull[:1]))) / 2
    radii = [math.hypot(p[0] - cx, p[1] - cy) for p in poly]
    quarter = len(radii) // 4
    corners = [max(radii[i * quarter:(i + 1) * quarter]) for i in range(4)]
    mean = sum(corners) / 4
    spread = math.sqrt(sum((c - mean) ** 2 for c in corners) / 4) / mean
    return dict(flat_share_8deg=round(flat / total, 3), mean_tilt_deg=round(tilt / total, 1),
                concavity=round(1 - area / hull_area, 4), corner_spread=round(spread, 4))


def convex_hull(points):
    pts = sorted(set(points))
    if len(pts) < 3:
        return pts

    def turn(o, a, b):
        return (a[0] - o[0]) * (b[1] - o[1]) - (a[1] - o[1]) * (b[0] - o[0])

    lower, upper = [], []
    for p in pts:
        while len(lower) >= 2 and turn(lower[-2], lower[-1], p) <= 0:
            lower.pop()
        lower.append(p)
    for p in reversed(pts):
        while len(upper) >= 2 and turn(upper[-2], upper[-1], p) <= 0:
            upper.pop()
        upper.append(p)
    return lower[:-1] + upper[:-1]


def top_line(part, axis=0, bins=16):
    """Spread of the upper envelope along x in mm: 0 for a ruler-straight top edge."""
    v = part["verts"]
    lo, hi = min(p[axis] for p in v), max(p[axis] for p in v)
    tops = [-1e9] * bins
    for p in v:
        k = min(bins - 1, int((p[axis] - lo) / (hi - lo) * bins))
        tops[k] = max(tops[k], p[2])
    core = tops[bins // 10:-(bins // 10)]
    return round(1000 * (max(core) - min(core)), 1), round(max(core), 4), round(min(core), 4)


def folds(throw):
    """Gravity folds along the hem: runs where the outer surface stands more than 2 mm off
    its lowest line, with their widths across the throw and their depth."""
    if throw.get("hem"):
        hem = throw["hem"]  # round 3: outer face of the upper layer along the hem
    else:
        v = throw["verts"]
        rows, cols = throw.get("grid") or (len(v) // 2 // 49, 48)
        hem = [v[j * rows + rows - 1] for j in range(cols + 1)]
    base = min(p[0] for p in hem)
    runs, start = [], None
    for j, p in enumerate(hem + [None]):
        lifted = p is not None and p[0] - base > 0.002
        if lifted and start is None:
            start = j
        if not lifted and start is not None:
            seg = hem[start:j]
            runs.append((round(seg[-1][1] - seg[0][1], 3), round(1000 * (max(q[0] for q in seg) - base), 1)))
            start = None
    # Hem lift at each fold: highest hem point of the run above the straight hem line
    # through the run's two ends (the slanted cut of the throw).
    lifts, start = [], None
    for j, p in enumerate(hem + [None]):
        lifted = p is not None and p[0] - base > 0.002
        if lifted and start is None:
            start = j
        if not lifted and start is not None:
            a, b = hem[max(start - 1, 0)], hem[min(j, len(hem) - 1)]
            line = lambda q: a[2] + (b[2] - a[2]) * (q[1] - a[1]) / ((b[1] - a[1]) or 1.0)
            lifts.append(round(1000 * max(q[2] - line(q) for q in hem[start:j]), 1))
            start = None
    return dict(folds=len(runs), widths_m=[r[0] for r in runs], depths_mm=[r[1] for r in runs],
                hem_rise_mm=round(1000 * (max(p[2] for p in hem) - min(p[2] for p in hem)), 1),
                hem_lift_mm=lifts)


def throw_gaps(U, throw, by):
    """Air between the throw's underside and the seat or arm, sampled per grid vertex."""
    v = throw["verts"]
    half = len(v) // 2
    solids = [by[n]["solid"] for n in throw.get("drapes", []) if by[n].get("solid")]
    zones = {"seat": [], "arm top": [], "inner face": [], "outer face": []}
    if throw.get("probe"):  # round 3: underside of the lower layer with its outward normal
        pairs = throw["probe"]
    else:
        pairs = [(v[half + i], _unit([v[i][k] - v[half + i][k] for k in range(3)])) for i in range(0, half, 3)]
    for low, d in pairs:
        hit = None
        for step in range(1, 61):
            t = step * 0.001
            q = tuple(low[k] - d[k] * t for k in range(3))
            if any(U.inside(s, q) > 0 for s in solids):
                hit = t
                break
        if hit is None:
            continue
        zone = ("arm top" if low[2] > 0.48 else "seat") if d[2] > 0.9 else \
            ("outer face" if d[0] > 0.9 else ("inner face" if d[0] < -0.9 else None))
        if zone:
            zones[zone].append(hit)
    out = {}
    for zone, gaps in zones.items():
        if gaps:
            gaps.sort()
            out[zone] = dict(n=len(gaps), min_mm=round(1000 * gaps[0], 1),
                             median_mm=round(1000 * gaps[len(gaps) // 2], 1),
                             max_mm=round(1000 * gaps[-1], 1))
    return out


def depth_px(frame, point, metres):
    """Size in px at WIDTH of a length seen face-on at point on the given frame."""
    x, y, z, shift = pose(frame)
    return metres * SPEC["camera"]["lens"] / ((point[1] - y) * SPEC["camera"]["sensor"]) * WIDTH


def table_edge(U, by):
    """Projected height of the visible front edge band: from the start of the arris on the
    top to the top of the undercut, at the middle of the long edge."""
    top = by["06_table_top"]
    lo, hi = U.bounds(top["verts"])
    t = U.TABLE
    arris, under = U.TABLE_EDGE[U.TABLE_EDGE_STYLE] if hasattr(U, "TABLE_EDGE") else (0.010, 0.022)
    x = t["centre"][0]
    a = (x, lo[1] + arris, t["top"])
    b = (x, lo[1], t["top"] - t["thick"] + under)
    out = {}
    for f in (250, 279, 288):
        out[f] = round((project(f, b)[1] - project(f, a)[1]) * HEIGHT, 1)
    out["flat_band_mm"] = round(1000 * (t["thick"] - under - arris), 1)
    return out


def air_above_back(U, home):
    """Clear px between the lowest relief point and the highest back cushion or pillow."""
    relief = [v for p in home if p["group"] == "relief" for v in p["verts"][::5]]
    if not relief:
        return None
    soft = [v for p in home if p["name"].startswith(("06_sofa_back", "06_pillow")) for v in p["verts"][::5]]
    return {f: round((min(project(f, v)[1] for v in soft) - max(project(f, v)[1] for v in relief)) * HEIGHT, 1)
            for f in (250, 279, 288)}


def nearest_seam(home):
    """Projected welt diameter at 960 and 1920 px on each acceptance frame (nearest cord)."""
    welts = [p for p in home if p["welt"]]
    out = {}
    for f in KEY3:
        best = None
        for p in welts:
            v = p["verts"]
            for i in range(0, len(v), 10):
                c = [sum(v[i + j][k] for j in range(10)) / 10 for k in range(3)]
                r = math.dist(c, v[i])
                u, w, depth, ppm = view(f, c)
                if depth <= 0.05 or not (0.0 <= u <= 1.0 and 0.0 <= w <= 1.0):
                    continue
                if f <= 288 and "home" not in spans(f):
                    continue
                if f <= 288:
                    a, b = spans(f)["home"]
                    if not a <= u <= b:
                        continue
                if best is None or depth < best[0]:
                    best = (depth, p["name"], 2 * r * ppm)
        if best:
            out[f] = dict(cord=best[1][3:], depth_m=round(best[0], 3),
                          px_960=round(best[2] / 2, 2), px_1920=round(best[2], 2))
    return out


def lamp_and_ball(home, frames=range(320, 373, 4)):
    """Clear px at 960 between the projected ornament disc and the lamp shade outline."""
    shade = [v for p in home if p["name"] in ("06_lamp_diffuser", "06_lamp_cup") for v in p["verts"][::3]]
    if not shade:
        return None
    out = {}
    for f in list(frames) + [372]:
        u, w, depth, ppm = view(f, HERO, 960)
        radius = HERO_R * ppm
        pts = [view(f, v, 960) for v in shade]
        hull = convex_hull([(a * 960, b * 540) for a, b, _, _ in pts])
        centre = (u * 960, w * 540)
        gap = min(_seg_dist(centre, a, b) for a, b in zip(hull, hull[1:] + hull[:1]))
        inside_hull = _point_in(centre, hull)
        out[f] = round((-gap if inside_hull else gap) - radius, 1)
    return out


def _seg_dist(p, a, b):
    vx, vy = b[0] - a[0], b[1] - a[1]
    t = max(0.0, min(1.0, ((p[0] - a[0]) * vx + (p[1] - a[1]) * vy) / (vx * vx + vy * vy or 1.0)))
    return math.hypot(p[0] - a[0] - t * vx, p[1] - a[1] - t * vy)


def _point_in(p, poly):
    inside = False
    for (x1, y1), (x2, y2) in zip(poly, poly[1:] + poly[:1]):
        if (y1 > p[1]) != (y2 > p[1]) and p[0] < x1 + (p[1] - y1) * (x2 - x1) / (y2 - y1):
            inside = not inside
    return inside


def widths3(parts):
    """Silhouette widths in px at 1920 on the acceptance frames (home after 288)."""
    table = {}
    for name, members in groups(parts).items():
        pts = [v for p in members for v in p["verts"][::5]]
        for f in KEY3:
            uv = [view(f, v) for v in pts]
            uv = [(a, b) for a, b, depth, _ in uv if depth > 0.05]
            if not uv:
                continue
            lo, hi = 0.0, 1.0
            if f <= 288:
                if "home" not in spans(f) and name not in STAGE_OF:
                    continue
                lo, hi = spans(f).get("home", (0.0, 1.0))
            u0, u1 = min(a for a, _ in uv), max(a for a, _ in uv)
            v0, v1 = min(b for _, b in uv), max(b for _, b in uv)
            w = (min(u1, hi, 1.0) - max(u0, lo, 0.0)) * WIDTH
            h = (min(v1, 1.0) - max(v0, 0.0)) * HEIGHT
            if w > 0 and h > 0:
                table.setdefault(name, {})[f] = (round(w), round(h))
    return table


def compare(old_path, new_path=None, names=None):
    """Largest vertex shift of matching parts between two module versions, in mm and in px
    at 960 and 1920 on frames 279, 288, 320 and 342 (projected at the shifted vertex). It is
    an upper bound of how far the projected silhouette can move."""
    old, new = load(old_path), load(new_path or HERE / "build.py")
    a = {p["name"]: p for p in old.plan("home")}
    b = {p["name"]: p for p in new.plan("home")}
    out = {}
    for name in names or sorted(set(a) & set(b)):
        va, vb = a[name]["verts"], b[name]["verts"]
        if len(va) != len(vb):
            out[name[3:]] = "topology changed (%d -> %d vertices)" % (len(va), len(vb))
            continue
        shift, at = max((math.dist(p, q), q) for p, q in zip(va, vb))
        if shift < 1e-6:
            continue
        px = {f: round(shift * view(f, at, 960)[3], 2) for f in (279, 288, 320, 342)}
        out[name[3:]] = dict(mm=round(1000 * shift, 1), px_960=px, px_1920={f: round(2 * v, 2) for f, v in px.items()})
    return out


def mask(parts, frame, width=960, height=540):
    """Projected coverage of the parts (geometry only: no shading, no other objects)."""
    cover = set()
    for p in parts:
        uv = []
        for q in p["verts"]:
            u, w, d, _ = view(frame, q, width)
            uv.append((u * width, w * height, d))
        for f in p["faces"]:
            for i in range(1, len(f) - 1):
                (ax, ay, ad), (bx, by, bd), (cx, cy, cd) = uv[f[0]], uv[f[i]], uv[f[i + 1]]
                if min(ad, bd, cd) <= 0.05:
                    continue
                den = (by - cy) * (ax - cx) + (cx - bx) * (ay - cy)
                if abs(den) < 1e-12:
                    continue
                for y in range(max(0, int(min(ay, by, cy))), min(height, int(max(ay, by, cy)) + 1)):
                    for x in range(max(0, int(min(ax, bx, cx))), min(width, int(max(ax, bx, cx)) + 1)):
                        px, py = x + 0.5, y + 0.5
                        w0 = ((by - cy) * (px - cx) + (cx - bx) * (py - cy)) / den
                        w1 = ((cy - ay) * (px - cx) + (ax - cx) * (py - cy)) / den
                        if w0 >= 0 and w1 >= 0 and w0 + w1 <= 1:
                            cover.add((x, y))
    return cover


def _boundary(m):
    return [p for p in m if any((p[0] + dx, p[1] + dy) not in m for dx, dy in ((1, 0), (-1, 0), (0, 1), (0, -1)))]


def contour_change(old_parts, new_parts, frame):
    """Silhouette change in px at 960x540: area of each mask, the largest and the mean
    distance from the new outline to the old one (computed, not a rendered image)."""
    a, b = mask(old_parts, frame), mask(new_parts, frame)
    ea, eb = _boundary(a), _boundary(b)
    grid = {}
    for p in ea:
        grid.setdefault((p[0] // 8, p[1] // 8), []).append(p)

    def near(q):
        best, r = float("inf"), 0
        while best == float("inf") or r <= best / 8 + 1:
            for cx in range(q[0] // 8 - r, q[0] // 8 + r + 1):
                for cy in range(q[1] // 8 - r, q[1] // 8 + r + 1):
                    if max(abs(cx - q[0] // 8), abs(cy - q[1] // 8)) != r:
                        continue
                    for p in grid.get((cx, cy), ()):
                        best = min(best, math.hypot(p[0] - q[0], p[1] - q[1]))
            r += 1
            if r > 80:
                break
        return best

    shifts = [near(q) for q in eb] if ea and eb else [0.0]
    return dict(area_before=len(a), area_after=len(b), changed=len(a ^ b),
                max_px=round(max(shifts), 1), mean_px=round(sum(shifts) / len(shifts), 2))


def ray_inside(verts, faces, p):
    """Point-in-closed-mesh by ray parity along +x (Moller-Trumbore on the triangle fan)."""
    hits = 0
    d = (1.0, 0.0, 0.0)
    for f in faces:
        a = verts[f[0]]
        for i in range(1, len(f) - 1):
            b, c = verts[f[i]], verts[f[i + 1]]
            e1 = [b[k] - a[k] for k in range(3)]
            e2 = [c[k] - a[k] for k in range(3)]
            h = (d[1] * e2[2] - d[2] * e2[1], d[2] * e2[0] - d[0] * e2[2], d[0] * e2[1] - d[1] * e2[0])
            det = sum(e1[k] * h[k] for k in range(3))
            if abs(det) < 1e-14:
                continue
            s = [p[k] - a[k] for k in range(3)]
            u = sum(s[k] * h[k] for k in range(3)) / det
            if u < 0 or u > 1:
                continue
            q = (s[1] * e1[2] - s[2] * e1[1], s[2] * e1[0] - s[0] * e1[2], s[0] * e1[1] - s[1] * e1[0])
            v = sum(d[k] * q[k] for k in range(3)) / det
            if v < 0 or u + v > 1:
                continue
            if sum(e2[k] * q[k] for k in range(3)) / det > 1e-9:
                hits += 1
    return hits % 2 == 1


def seam_inside(body, welt, ring=10):
    """Share of welt cord centres that ended up inside the cushion body (seam sunk in)."""
    v = welt["verts"]
    centres = [[sum(v[i + j][k] for j in range(ring)) / ring for k in range(3)] for i in range(0, len(v), ring)]
    sunk = sum(ray_inside(body["verts"], body["faces"], c) for c in centres)
    return sunk, len(centres)


def ornament_cover(home, frames=range(1, 433, 7)):
    """Vertices of unit 06 that fall on the ornament disc and lie in front of it."""
    worst = 0
    for f in frames:
        if f <= 288 and "home" not in spans(f):
            continue
        u0, w0, d0, ppm = view(f, HERO, 960)
        r = HERO_R * ppm
        for p in home:
            for q in p["verts"][::4]:
                u, w, d, _ = view(f, q, 960)
                if d > 0.05 and d < d0 - HERO_R and math.hypot((u - u0) * 960, (w - w0) * 540) < r:
                    worst += 1
    return worst


def report(path=None, overrides=()):
    U = load(path or HERE / "build.py")
    for key, value in overrides:
        setattr(U, key, value)
    out = {}
    for stage in ("finish", "home"):
        parts = U.plan(stage)
        by_group = {}
        for p in parts:
            by_group[p["group"]] = by_group.get(p["group"], 0) + sum(len(f) - 2 for f in p["faces"])
        out["triangles_" + stage] = dict(by_group, total=sum(by_group.values()))
    home = U.plan("home")
    by = {p["name"]: p for p in home}
    out["floor_min_z"] = {p["name"]: round(min(v[2] for v in p["verts"]), 6) for p in home if p["floor"]}
    out["wall_gap_mm"] = {p["name"]: round(1000 * (5.60 - max(v[1] for v in p["verts"])), 1)
                          for p in home if p["group"] in ("console", "relief")}
    out["leans_mm"] = {p["name"]: [round(1000 * max(U.inside(by[t]["solid"], v) for v in p["verts"][::2]), 1)
                                   for t in p["leans"]] for p in home if p.get("leans")}
    out["throw_gap"] = throw_gaps(U, by["06_throw"], by)
    out["throw_folds"] = folds(by["06_throw"])
    out["pillows"] = {n: pillow_softness(by["06_" + n], by["06_%s_welt" % n]) for n in ("pillow_A", "pillow_B")}
    out["back_top_mm"] = {n: top_line(by["06_sofa_back_" + n]) for n in ("L", "R")}
    out["seat_top_mm"] = {n: top_line(by["06_sofa_seat_" + n]) for n in ("L", "R")}
    out["table_edge_px"] = table_edge(U, by)
    out["air_above_back_px"] = air_above_back(U, home)
    at = (1.3, 4.1, 0.7)
    out["px_at_288"] = dict(
        back_slump=round(depth_px(288, at, out["back_top_mm"]["R"][0] / 1000), 1),
        pillow_side_pull=round(depth_px(288, at, 0.075 * 0.24 if hasattr(U, "pillow_shape") else 0.0), 1),
        throw_fold_depth=round(depth_px(288, (2.40, 3.47, 0.3), max(out["throw_folds"].get("depths_mm") or [0]) / 1000), 1))
    out["widths_px"] = widths(home)
    finish = U.plan("finish")
    out["widths_px_finish"] = widths(finish)
    out["round3_widths_px"] = widths3(home)
    out["round3_nearest_seam"] = nearest_seam(home)
    out["round3_lamp_ball_gap_px960"] = lamp_and_ball(home)
    return out


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--module", type=Path)
    ap.add_argument("--json", action="store_true")
    ap.add_argument("--set", action="append", default=[], metavar="NAME=VALUE",
                    help="override a module constant, e.g. PILLOW_STYLE=dome")
    ap.add_argument("--compare", type=Path, metavar="OLD.py",
                    help="report the largest silhouette shift of every part against OLD.py")
    args = ap.parse_args()
    if args.compare:
        result = compare(args.compare, args.module)
        print(json.dumps(result, indent=1, ensure_ascii=False))
        raise SystemExit(0)
    result = report(args.module, [tuple(item.split("=", 1)) for item in args.set])
    if args.json:
        print(json.dumps(result, indent=1, ensure_ascii=False))
    else:
        for key, value in result.items():
            print(key, ":", value if not isinstance(value, dict) else "")
            if isinstance(value, dict):
                for k, val in value.items():
                    print("   ", k, val)
