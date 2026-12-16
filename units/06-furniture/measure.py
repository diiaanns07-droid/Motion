"""Measure unit 06 without Blender: triangles, contacts, visible widths and softness.

python units/06-furniture/measure.py                      # current build.py
python units/06-furniture/measure.py --module OLD.py      # any earlier build.py, e.g. round 1
python units/06-furniture/measure.py --set THROW_STYLE=waves   # a compared variant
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
WIDTH, HEIGHT = 1920, 1080
STAGE_OF = {"island": ("finish", "home"), "console": ("finish", "home")}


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
    return dict(folds=len(runs), widths_m=[r[0] for r in runs], depths_mm=[r[1] for r in runs],
                hem_rise_mm=round(1000 * (max(p[2] for p in hem) - min(p[2] for p in hem)), 1))


def throw_gaps(U, throw, by):
    """Air between the throw's underside and the seat or arm, sampled per grid vertex."""
    v = throw["verts"]
    half = len(v) // 2
    solids = [by[n]["solid"] for n in throw.get("drapes", []) if by[n].get("solid")]
    zones = {"seat": [], "arm top": [], "inner face": [], "outer face": []}
    for i in range(0, half, 3):
        top, low = v[i], v[half + i]
        d = _unit([top[k] - low[k] for k in range(3)])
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
    return out


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--module", type=Path)
    ap.add_argument("--json", action="store_true")
    ap.add_argument("--set", action="append", default=[], metavar="NAME=VALUE",
                    help="override a module constant, e.g. PILLOW_STYLE=dome")
    args = ap.parse_args()
    result = report(args.module, [tuple(item.split("=", 1)) for item in args.set])
    if args.json:
        print(json.dumps(result, indent=1, ensure_ascii=False))
    else:
        for key, value in result.items():
            print(key, ":", value if not isinstance(value, dict) else "")
            if isinstance(value, dict):
                for k, val in value.items():
                    print("   ", k, val)
