"""Reflected view of the city for unit 01: exact nearest-first visibility per screen column.

    python units/01-layout/view.py            # round 1 against round 2, review frames and 288 frames

The camera has zero roll and yaw, so a screen column is a vertical plane through the mirrored
camera, and every lot box crosses it in one depth interval. Its visible part is the near edge
of that interval, from the roof edge down to the ground. Every box stands on the ground and
rises above the camera, so a farther box shows only where it rises above all nearer ones:
sorting by entry depth and stacking gives the exact view of the column, the nearest house
first. Roofs lie above the camera and appear only as the silhouette edge. Screen coordinates
follow core.contract.project: u by width, v by height, origin top left. The mirror is one
glass layer of spec.continuity. Everything here projects lot boxes; it is not a render.
"""
import importlib.util
import json
import math
import statistics
import sys
from pathlib import Path

sys.dont_write_bytecode = True
HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
ASPECT = 16 / 9
BAND = ((0.30, 0.70), (0.25, 0.55))     # central band of the frame: u range, v range
FRAMES = (81, 115, 173, 208, 250, 279)  # frames of the round-2 review
START = range(1, 82)                    # opening of the shot, before the first post crossing
HERO_RING = 2.0                         # vicinity of the hero ball, in ball radii
BINS = 64


def _load(path, name):
    loader = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(loader)
    loader.loader.exec_module(module)
    return module


L = _load(HERE / "layout.py", "unit_01_layout_view")


def edges(lot):
    return (lot["x"] - lot["width"] / 2, lot["x"] + lot["width"] / 2,
            lot["y"] - lot["depth"] / 2, lot["y"] + lot["depth"] / 2)


class View:
    """Reflection of the lots in one glass layer, seen from the camera pose of one frame."""

    def __init__(self, spec, lots, pose, glass_y=0.0):
        self.x, self.y, self.z, self.shift = pose
        cam = spec["camera"]
        self.k = cam["sensor"] / cam["lens"]
        self.kv = cam["lens"] * ASPECT / cam["sensor"]
        self.base = 2 * glass_y - self.y          # mirrored depth of a point at y is base - y
        self.ground = L.continuity(spec)["ground_z"]
        self.row = {lot["id"]: lot["id"] // 10000 - 1 for lot in lots}
        self.boxes, self.bins = [], [[] for _ in range(BINS)]
        for lot in lots:
            x0, x1, y0, y1 = edges(lot)
            slopes = [(px - self.x) / (self.base - py) for px in (x0, x1) for py in (y0, y1)]
            u0, u1 = self.u(min(slopes)), self.u(max(slopes))
            box = (u0, u1, x0, x1, self.base - y1, self.base - y0, lot["id"], self.ground + lot["height"])
            self.boxes.append(box)
            for b in range(self._bin(u0), self._bin(u1) + 1):
                self.bins[b].append(box)

    def _bin(self, u):
        return min(BINS - 1, max(0, int((u + 0.5) / 2 * BINS)))

    def u(self, slope):
        return slope / self.k + 0.5 - self.shift

    def v(self, depth, z):
        return 0.5 - (z - self.z) * self.kv / depth

    def column(self, u):
        """Visible building pieces of column u as (v_top, v_bottom, depth, id, face), nearest first.

        Below the first piece the column shows ground, above the last one sky.
        """
        s = (u - 0.5 + self.shift) * self.k
        hits = []
        for u0, u1, x0, x1, near, far, ident, roof in self.bins[self._bin(u)]:
            if not u0 <= u <= u1:
                continue
            if s:
                a, b = (x0 - self.x) / s, (x1 - self.x) / s
                lo, hi = min(a, b), max(a, b)
            else:
                lo, hi = -math.inf, math.inf
            d_in, d_out = max(near, lo), min(far, hi)
            if d_in > d_out or d_in <= 0:
                continue
            face = "front" if d_in == near else ("east" if s < 0 else "west")
            hits.append((d_in, ident, face, roof))
        hits.sort()
        pieces, top = [], 1.0
        for depth, ident, face, roof in hits:
            v_top, v_bottom = self.v(depth, roof), self.v(depth, self.ground)
            upper = min(top, v_bottom)
            if v_top < upper:
                pieces.append((max(0.0, v_top), min(1.0, upper), depth, ident, face))
                top = v_top
            if top <= 0:
                break
        return pieces


def columns(n):
    return [(i + 0.5) / n for i in range(n)]


def band_share(view, n=384, band=BAND):
    """Share of the band covered by row 0 and by any house, nearest surfaces only, and the
    (depth, length) of every visible piece in it."""
    (u0, u1), (v0, v1) = band
    cols = [u for u in columns(n) if u0 <= u <= u1]
    area = len(cols) * (v1 - v0)
    first = built = 0.0
    depths = []
    for u in cols:
        for a, b, depth, ident, _ in view.column(u):
            part = max(0.0, min(b, v1) - max(a, v0))
            if part:
                built += part
                depths.append((depth, part))
                if view.row[ident] == 0:
                    first += part
    return first / area, built / area, depths


def one_scale_share(depths, tolerance=0.05):
    """Largest share of the built band whose depth stays within ±tolerance of one value."""
    total = sum(p for _, p in depths)
    if not total:
        return 0.0
    ordered = sorted(depths)
    best = 0.0
    for centre, _ in ordered:
        best = max(best, sum(p for d, p in ordered if abs(d - centre) <= tolerance * centre))
    return best / total


def quantile(pairs, q):
    pairs = sorted(pairs)
    goal, acc = q * sum(p for _, p in pairs), 0.0
    for value, weight in pairs:
        acc += weight
        if acc >= goal:
            return value
    return pairs[-1][0]


def contrast(view, n=192):
    """Near/far scale ratio of the whole frame: depth quantile 0.9 over 0.1 of visible houses."""
    _, _, depths = band_share(view, n, ((0.0, 1.0), (0.0, 1.0)))
    return quantile(depths, 0.9) / quantile(depths, 0.1)


def hero_disc(spec, pose):
    """Screen centre and radius (in frame widths) of the hero ball seen directly through glass."""
    hx, hy, hz = L.continuity(spec)["hero"]["center"]
    x, y, z, shift = pose
    cam = spec["camera"]
    scale = cam["lens"] / ((hy - y) * cam["sensor"])
    return (0.5 - shift + (hx - x) * scale, 0.5 - (hz - z) * scale * ASPECT,
            L.continuity(spec)["hero"]["radius"] * scale)


def hero_vicinity(view, spec, pose, ring=HERO_RING, n=4096):
    """Nearest visible face, median depth and row-0 share within ring radii of the ball, or
    None while the ball is outside the frame."""
    uc, vc, r = hero_disc(spec, pose)
    ru, rv = ring * r, ring * r * ASPECT
    area = first = 0.0
    depths = []
    for i in range(int((uc - ru) * n), int((uc + ru) * n) + 1):
        u = (i + 0.5) / n
        t = (u - uc) / ru
        if not 0 <= u <= 1 or abs(t) > 1:
            continue
        half = rv * math.sqrt(1 - t * t)
        lo, hi = max(0.0, vc - half), min(1.0, vc + half)
        if hi <= lo:
            continue
        area += hi - lo
        for a, b, depth, ident, _ in view.column(u):
            part = max(0.0, min(b, hi) - max(a, lo))
            if part:
                depths.append((depth, part))
                if view.row[ident] == 0:
                    first += part
    if not area:
        return None
    return {"uv": (uc, vc), "nearest": min(d for d, _ in depths) if depths else None,
            "median": quantile(depths, 0.5) if depths else None, "row0": first / area}


def silhouettes(view, n=384, band=BAND[0]):
    """Steps between neighbouring nearest-house silhouettes across the band, in frame height.

    In every column the nearest house draws the roofline seen against whatever lies behind it;
    a column that switches to another house adds one step, the jump of that roofline.
    """
    steps, last = [], None
    for u in columns(n):
        if not band[0] <= u <= band[1]:
            continue
        pieces = view.column(u)
        current = (pieces[0][3], pieces[0][0]) if pieces else (None, 0.5)
        if last and current[0] != last[0]:
            steps.append(abs(current[1] - last[1]))
        last = current
    return steps


def metrics(spec, lots, frame, path=None, glass_y=0.0, n=384):
    path = path or L.camera_path(spec)
    view = View(spec, lots, path[frame - 1], glass_y)
    first, built, depths = band_share(view, n)
    return {"frame": frame, "row0": first, "built": built, "one_scale": one_scale_share(depths),
            "steps": silhouettes(view, n), "hero": hero_vicinity(view, spec, path[frame - 1]),
            "contrast": contrast(view)}


def sweep(spec, lots, path=None, glass_y=0.0, n=128):
    """Metrics of every frame of the shot at a coarser column count."""
    path = path or L.camera_path(spec)
    return {f: metrics(spec, lots, f, path, glass_y, n) for f in range(1, len(path) + 1)}


# --- Round 3: the city inside the hero ball --------------------------------------------------

CLOSEUP = (372, 384, 408, 432)                  # close-up frames of the round-3 review
SPHERE_BAND = ((0.43, 0.53), (0.42, 0.53))      # screen band traced through the ball
ACCENT = (0.47, 0.47)                           # reflection kept clear for the local accent at 432
PIXELS = (960, 540)                             # numeric comparison size of round 3
POST_DEPTH = 0.13                               # depth of the opaque mullion profile across y=0
# spec.continuity of the round-3 base; a historical spec falls back to these values.
CLOSEUP_FALLBACK = {"marks": {"hold": 288, "closeup_last": 432},
                    "closeup": {"end_xyz": [3.465, 1.842, 1.36], "end_lens_mm": 51, "arc_xz": [-0.30, 0.09]}}


def _dot(a, b):
    return sum(x * y for x, y in zip(a, b))


def _unit(v):
    n = math.sqrt(_dot(v, v))
    return tuple(x / n for x in v)


def _cross(a, b):
    return (a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0])


def _lerp(a, b, t):
    return tuple(x + (y - x) * t for x, y in zip(a, b))


def closeup_camera(spec, frame, path=None):
    """Eye, forward, horizontal shift and lens for frames 1...432.

    The same move as core/extension.py camera_at, rebuilt from spec.continuity so that a base
    without that file still measures the close-up; tests compare both where the file exists.
    """
    given = spec.get("continuity") or {}
    marks = dict(CLOSEUP_FALLBACK["marks"], **given.get("marks", {}))
    close = dict(CLOSEUP_FALLBACK["closeup"], **given.get("closeup", {}))
    hero = tuple(L.continuity(spec)["hero"]["center"])
    path = path or L.camera_path(spec)
    hold, last = marks["hold"], marks["closeup_last"]
    if not 1 <= frame <= last:
        raise ValueError("frame outside the film")
    x, y, z, shift = path[min(frame, hold) - 1]
    start, lens = (x, y, z), spec["camera"]["lens"]
    if frame <= hold:
        return start, (0.0, 1.0, 0.0), shift, lens
    t = (frame - hold) / (last - hold)
    u = t * t * t * (10 + t * (6 * t - 15))
    end = tuple(close["end_xyz"])
    d0, d1 = math.dist(start, hero), math.dist(end, hero)
    p = (d0 - d0 * math.exp(math.log(d1 / d0) * u)) / (d0 - d1)
    ex, ey, ez = _lerp(start, end, p)
    bend = math.sin(math.pi * p) ** 2
    eye = (ex + close["arc_xz"][0] * bend, ey, ez + close["arc_xz"][1] * bend)
    blend = 1 - (1 - u) ** 4
    forward = _unit(_lerp((0.0, 1.0, 0.0), _unit(tuple(h - e for h, e in zip(hero, eye))), blend))
    return eye, forward, shift * (1 - blend), lens + (close["end_lens_mm"] - lens) * u


def sphere_ray(spec, camera, u, v):
    """Point on the hero ball and mirror direction for screen (u, v), or None past the disc."""
    eye, forward, shift, lens = camera
    right = _unit(_cross(forward, (0.0, 0.0, 1.0)))
    up = _cross(right, forward)
    s = spec["camera"]["sensor"] / lens
    ray = _unit(tuple(a + s * ((u - 0.5 + shift) * b + (0.5 - v) * c / ASPECT)
                      for a, b, c in zip(forward, right, up)))
    hero = L.continuity(spec)["hero"]
    off = tuple(e - c for e, c in zip(eye, hero["center"]))
    b = _dot(ray, off)
    disc = b * b - _dot(off, off) + hero["radius"] ** 2
    if disc < 0 or b >= 0:
        return None
    hit = tuple(e + (-b - math.sqrt(disc)) * d for e, d in zip(eye, ray))
    normal = _unit(tuple(h - c for h, c in zip(hit, hero["center"])))
    return hit, tuple(d - 2 * _dot(ray, normal) * n for d, n in zip(ray, normal))


class City:
    """Lot boxes, ground and street that a reflected ray meets after it leaves the room."""

    def __init__(self, spec, lots):
        shot = L.continuity(spec)
        street = dict(L.FALLBACK["street"], **(spec.get("continuity") or {}).get("street", {}))
        self.ground, self.road, self.edge = shot["ground_z"], street["road_z"], shot["street_end_y"]
        self.spec = spec
        self.boxes = []
        for lot in lots:
            x0, x1, y0, y1 = edges(lot)
            self.boxes.append((lot["id"], lot["id"] // 10000 - 1, (x0, y0, self.ground),
                               (x1, y1, self.ground + lot["height"])))
        lo = [min(b[2][i] for b in self.boxes) for i in range(3)]
        hi = [max(b[3][i] for b in self.boxes) for i in range(3)]
        self.bounds = (tuple(lo), tuple(hi))
        last = max(lot["id"] // 10000 for lot in lots)
        self.skyline = self.ground + statistics.median(lot["height"] for lot in lots if lot["id"] // 10000 == last)
        self.roofs = self.ground + statistics.median(lot["height"] for lot in lots)

    def leave_room(self, origin, direction):
        """None when the ray leaves through glazing, else what stops it: interior or frame."""
        oy, dy = origin[1], direction[1]
        room, panes = self.spec["room"], self.spec["panes"]
        at = lambda y: tuple(o + d * (y - oy) / dy for o, d in zip(origin, direction))
        x, _, z = at(0.0)
        if not (panes["edges"][0] <= x <= panes["edges"][-1] and room["z"][0] <= z <= room["z"][1]):
            return "interior"
        half = panes["post_width"] / 2
        for y in (-POST_DEPTH / 2, POST_DEPTH / 2):
            if any(abs(at(y)[0] - e) < half for e in panes["edges"]):
                return "frame"
        return None

    def first(self, origin, direction):
        """First thing a ray from inside the room meets outside: (kind, id, row, distance, point)."""
        best = (math.inf, "void", None, None)
        for ident, row, lo, hi in self.boxes:
            t0, t1 = 0.0, math.inf
            for o, d, a, b in zip(origin, direction, lo, hi):
                if abs(d) < 1e-15:
                    if not a <= o <= b:
                        t0, t1 = 1.0, 0.0
                        break
                    continue
                ta, tb = (a - o) / d, (b - o) / d
                t0, t1 = max(t0, min(ta, tb)), min(t1, max(ta, tb))
            if t0 <= t1 and t0 < best[0]:
                best = (t0, "house", ident, row)
        oz, dz = origin[2], direction[2]
        if dz < 0:
            for z, kind, keep in ((self.road, "street", lambda y: self.edge < y < 0),
                                  (self.ground, "ground", lambda y: y <= self.edge)):
                t = (z - oz) / dz
                if 0 < t < best[0] and keep(origin[1] + direction[1] * t):
                    best = (t, kind, None, None)
            t = (self.edge - origin[1]) / direction[1]          # curb face at the street edge
            if 0 < t < best[0] and self.road <= oz + dz * t <= self.ground:
                best = (t, "street", None, None)
        t, kind, ident, row = best
        if kind == "void":
            # Past the footprint of the city: sky if the ray is above the roofs it leaves, else
            # a void where buildings would still stand (far edge: median roof of the closed row).
            lo, hi = self.bounds
            leave, axis = min((((b if d > 0 else a) - o) / d, i)
                              for i, (o, d, a, b) in enumerate(zip(origin, direction, lo, hi)) if d)
            z = oz + dz * leave
            kind = "sky" if z >= (self.skyline if axis == 1 else self.roofs) or axis == 2 else "void"
            return kind, None, None, None, None
        point = tuple(o + d * t for o, d in zip(origin, direction))
        return kind, ident, row, t, point


def sphere_view(spec, lots, frame, band=SPHERE_BAND, pixels=PIXELS, path=None):
    """What the viewer sees of the city in the hero ball across a screen band at one frame.

    Pixel centres of a 960×540 frame inside the band are traced: rays past the disc and mirror
    rays that turn away from the street are dropped, rays stopped by the room or a mullion are
    external constraints (frame, wall), the rest run to the first house, the street or ground,
    the sky above the city, or a void past its edge. Ball material, glass response, roughness and
    the branches of the tree are not modelled.
    """
    camera = closeup_camera(spec, frame, path)
    city = City(spec, lots)
    (u0, u1), (v0, v1) = band
    w, h = pixels
    cols = [(i + 0.5) / w for i in range(w) if u0 <= (i + 0.5) / w <= u1]
    rows = [(j + 0.5) / h for j in range(h) if v0 <= (j + 0.5) / h <= v1]
    counts, seen, grid = {}, {}, {}
    for v in rows:
        for u in cols:
            ray = sphere_ray(spec, camera, u, v)
            if ray is None:
                kind, hit = "miss", None
            elif ray[1][1] >= 0:
                kind, hit = "away", None
            else:
                kind, hit = city.leave_room(*ray), None
                if kind is None:
                    hit = city.first(*ray)
                    kind = hit[0] if hit[0] != "house" else ("row0", "row1")[hit[2]] if hit[2] < 2 else "deeper"
            counts[kind] = counts.get(kind, 0) + 1
            grid[(u, v)] = (kind, hit, ray)
            if hit and hit[1] is not None:
                near = seen.setdefault(hit[1], [math.inf, 0])
                near[0], near[1] = min(near[0], hit[3]), near[1] + 1
    traced = sum(n for k, n in counts.items() if k not in ("miss", "away"))
    outside = traced - counts.get("interior", 0) - counts.get("frame", 0)
    share = {k: n / outside for k, n in counts.items() if k not in ("miss", "away", "interior", "frame")} if outside else {}
    nearest = sorted(seen.items(), key=lambda item: item[1][0])[:3]
    return {"frame": frame, "spec": spec, "camera": camera, "counts": counts, "traced": traced, "outside": outside,
            "share": share, "nearest": [(ident, d, n) for ident, (d, n) in nearest], "grid": grid,
            "cols": cols, "rows": rows}


def accent_gap(view, accent=ACCENT):
    """Pixel row nearest the accent: its kind and the clear run of pixels around it, with the
    plan angle of the mirror rays across that run (degrees), the opening of row 0."""
    v = min(view["rows"], key=lambda r: abs(r - accent[1]))
    u = min(view["cols"], key=lambda c: abs(c - accent[0]))
    clear = lambda c: view["grid"][(c, v)][0] in ("row1", "deeper", "sky", "ground")
    kind, hit, _ = view["grid"][(u, v)]
    run = [u] if clear(u) else []
    if run:
        i = view["cols"].index(u)
        lo = hi = i
        while lo > 0 and clear(view["cols"][lo - 1]):
            lo -= 1
        while hi < len(view["cols"]) - 1 and clear(view["cols"][hi + 1]):
            hi += 1
        run = view["cols"][lo:hi + 1]
    angle = 0.0
    if run:
        heading = [math.degrees(math.atan2(view["grid"][(c, v)][2][1][0], -view["grid"][(c, v)][2][1][1])) for c in run]
        angle = max(heading) - min(heading)
    return {"uv": (u, v), "kind": kind, "id": hit[1] if hit else None,
            "distance": hit[3] if hit else None, "pixels": len(run), "angle": angle}


def accent_clearance(view, accent=ACCENT, pixels=PIXELS):
    """Distance in pixels of a 960-wide frame from the accent to the nearest pixel of row 0,
    the frame, the room or the street: the free reflection left for the local accent."""
    w, h = pixels
    au, av = accent
    blocked = [(u, v) for (u, v), (kind, _, _) in view["grid"].items()
               if kind in ("row0", "frame", "interior", "street")]
    if not blocked:
        return math.inf
    return min(math.hypot((u - au) * w, (v - av) * h) for u, v in blocked)


def receding_streets(view, plan, height=8.0):
    """Mirror rays that pass rows 0 and 1 near the ground and end deeper: views down a street.
    Returns {opening at the build line: count}, the opening named by the cross street or the
    passage the ray passes in row 0."""
    rows, found = plan["rows"], {}
    for kind, hit, ray in view["grid"].values():
        if kind not in ("deeper", "ground") or hit[4] is None or hit[4][1] > rows[1]["back"]:
            continue
        if hit[4][2] - L.continuity(view["spec"])["ground_z"] > height:
            continue
        (ox, oy, _), (dx, dy, _) = ray
        x = ox + dx * (rows[0]["front"] - oy) / dy
        name = next((f"cross street {c['cross']}" for c in plan["crossings"] if c["x0"] <= x <= c["x1"]),
                    next(("passage" for p in plan["passages"] if p["x0"] <= x <= p["x1"]), "gap"))
        found[name] = found.get(name, 0) + 1
    return found


def first_line_opening(view, lots, row):
    """Share of mirror rays whose plan path crosses the band of row 0 without a row-0 footprint,
    the ground-level measure of round 2 (street wall open), across the sphere band."""
    front, back = row["front"], row["back"]
    first = [edges(lot) for lot in lots if lot["id"] // 10000 == 1]
    total = opened = 0
    for kind, hit, ray in view["grid"].values():
        if kind in ("miss", "away", "interior", "frame"):
            continue
        (ox, oy, _), (dx, dy, _) = ray
        xa, xb = ox + dx * (front - oy) / dy, ox + dx * (back - oy) / dy
        lo, hi = min(xa, xb), max(xa, xb)
        total += 1
        if not any(x0 < hi and lo < x1 for x0, x1, _, _ in first):
            opened += 1
    return opened / total if total else 0.0


NOT_MODELLED = ("ball material and roughness (09, 07)", "glass response and refraction of the 8/16/8 unit (02, 07)",
                "tree branches around the ball (09)", "lights, windows and street light (03, 04, 08)")


def visible_ids(view):
    """Lots seen in the sphere band: (id, pixels, nearest distance from the ball, face), largest first."""
    found = {}
    for kind, hit, _ in view["grid"].values():
        if hit and hit[1] is not None:
            entry = found.setdefault(hit[1], [0, math.inf])
            entry[0] += 1
            entry[1] = min(entry[1], hit[3])
    return sorted(((ident, n, d) for ident, (n, d) in found.items()), key=lambda item: (-item[1], item[0]))


def sphere_summary(spec, plan, frame, path=None):
    """Helper result of round 3 for one close-up frame; layout(spec) itself is unchanged."""
    view = sphere_view(spec, plan["lots"], frame, path=path)
    accent = dict(accent_gap(view), free=accent_clearance(view))
    return {"frame": frame, "share": view["share"], "counts": view["counts"], "outside": view["outside"],
            "nearest": view["nearest"], "visible": visible_ids(view)[:6], "accent": accent,
            "receding": receding_streets(view, plan), "opening": first_line_opening(view, plan["lots"], plan["rows"][0]),
            "external": {"frame": view["counts"].get("frame", 0), "interior": view["counts"].get("interior", 0),
                         "not modelled": NOT_MODELLED}}


def _row(m):
    h, steps = m["hero"], m["steps"]
    hero = ("ball outside the frame" if h is None else
            f"{h['nearest']:5.1f} m, median {h['median']:5.1f} m, row 0 {h['row0']:4.0%}")
    return (f"{m['frame']:5} | {m['row0']:6.1%} | {m['one_scale']:6.1%} | "
            f"{len(steps):2} steps, mean {statistics.mean(steps) if steps else 0:.3f}, "
            f"max {max(steps) if steps else 0:.3f} | {hero}")


def _plans(spec):
    """Plans compared in the reports; round 4 keeps the round-3 geometry, its candidate is not applied."""
    return {"round 1": L.plan(spec, variant=1), "round 2": L.plan(spec, setbacks=L.ROUND2_SETBACKS),
            "round 3": L.plan(spec), "round 4 candidate": L.plan(spec, lift=L.SECOND_ROW_CANDIDATE)}


def report(spec):
    path = L.camera_path(spec)
    plans = _plans(spec)
    for name, plan in plans.items():
        lots = plan["lots"]
        print(f"\n{name}: {len(lots)} lots | band u {BAND[0]}, v {BAND[1]} | hero ring {HERO_RING} radii")
        print("frame | row 0  | 1 scale | neighbour silhouettes            | nearest visible face at the ball")
        for f in FRAMES:
            print(_row(metrics(spec, lots, f, path)))
        full = sweep(spec, lots, path)
        share = [m["row0"] for m in full.values()]
        hero = [m["hero"]["nearest"] for m in full.values() if m["hero"] and m["hero"]["nearest"]]
        start = min(full[f]["contrast"] for f in START)
        print(f"288 frames: row 0 in band {min(share):.1%} ... {max(share):.1%}, mean {statistics.mean(share):.1%}; "
              f"ball in frame {len(hero)} frames, nearest face {min(hero):.1f} ... {max(hero):.1f} m; "
              f"start contrast min {start:.2f}")
    spread = 0.0
    for f in FRAMES:
        values = [metrics(spec, plans["round 3"]["lots"], f, path, g) for g in L.continuity(spec)["glass_y"]]
        spread = max(spread, abs(values[0]["row0"] - values[1]["row0"]))
    print(f"\nglass layers {L.continuity(spec)['glass_y']}: largest row-0 share difference {spread:.4%}")


def sphere_report(spec):
    path = L.camera_path(spec)
    plans = _plans(spec)
    kinds = ("row0", "row1", "deeper", "sky", "void", "street", "ground")
    print(f"\nhero ball, band u {SPHERE_BAND[0]}, v {SPHERE_BAND[1]} at {PIXELS[0]}x{PIXELS[1]}; shares of rays that leave the room")
    for name in ("round 1", "round 2", "round 3"):
        print(f"\n{name}")
        for f in CLOSEUP:
            m = sphere_summary(spec, plans[name], f, path)
            shares = " ".join(f"{k} {m['share'].get(k, 0):.1%}" for k in kinds)
            print(f"{f}: {shares} | opening {m['opening']:.1%} | frame {m['external']['frame']}, room {m['external']['interior']}"
                  f" of {sum(m['counts'].values())} | streets {m['receding']}")
            print(f"     nearest {[(i, round(d, 1)) for i, d, _ in m['nearest']]} | most seen {[(i, n, round(d, 1)) for i, n, d in m['visible'][:4]]}")
            if f == CLOSEUP[-1]:
                a = m["accent"]
                print(f"     accent {ACCENT}: {a['kind']} {a['id']} at {a['distance']:.1f} m, free radius {a['free']:.1f} px, "
                      f"clear run {a['pixels']} px = {a['angle']:.1f} deg")
    print("\nnot modelled: " + "; ".join(NOT_MODELLED))


# --- Round 4: the far plane in the ball -------------------------------------------------------

SCREENING = (372, 384, 408, 420, 432)           # close-up frames of the round-4 screening
SCREEN_BAND = ((0.41, 0.55), (0.39, 0.58))      # wider band traced through the ball
NEAR_FACADE = 15002                             # near house east of the passage, on the build line
QUIET = 12.0                                    # pixels around the accent kept free of slits


def plane_of(cell):
    """Depth plane of a traced pixel: 0 front row, 1 second row, 2 farther rows, sky, or None."""
    kind, hit, _ = cell
    if hit and hit[1]:
        return min(hit[1] // 10000 - 1, 2)
    return "sky" if kind == "sky" else None


def planes_per_column(view, run=3):
    """Mean number of depth planes per screen column that stay at least `run` pixels tall, and
    the share of columns showing all four: front, second row, farther rows and sky."""
    counts = []
    for u in view["cols"]:
        column = [plane_of(view["grid"][(u, v)]) for v in view["rows"]]
        tallest, k = {}, 0
        while k < len(column):
            j = k
            while j < len(column) and column[j] == column[k]:
                j += 1
            if column[k] is not None:
                tallest[column[k]] = max(tallest.get(column[k], 0), j - k)
            k = j
        counts.append(sum(1 for n in tallest.values() if n >= run))
    return statistics.mean(counts), sum(1 for c in counts if c >= 4) / len(counts)


def second_row_clearance(view, near=NEAR_FACADE):
    """Pixels of second-row houses standing directly above the roof of `near`, per column where
    it is seen: (minimum, mean, columns of at least 3 px, columns)."""
    runs = []
    for u in view["cols"]:
        ids = [cell[1][1] if cell[1] and cell[1][1] else None for cell in (view["grid"][(u, v)] for v in view["rows"])]
        if near not in ids:
            continue
        top, run = ids.index(near), 0
        for k in range(top - 1, -1, -1):
            if ids[k] is None or ids[k] // 10000 != 2:
                break
            run += 1
        runs.append(run)
    if not runs:
        return 0, 0.0, 0, 0
    return min(runs), statistics.mean(runs), sum(1 for r in runs if r >= 3), len(runs)


def street_openings(view, plan):
    """Median width in pixels, per pixel row, of far content seen between front-row houses,
    named by the opening it passes at the build line: passage, cross street or other."""
    front = plan["rows"][0]["front"]
    widths = {}
    for v in view["rows"]:
        line = [view["grid"][(u, v)] for u in view["cols"]]
        k = 0
        while k < len(line):
            if line[k][0] not in ("row1", "deeper", "sky", "ground"):
                k += 1
                continue
            j = k
            while j < len(line) and line[j][0] in ("row1", "deeper", "sky", "ground"):
                j += 1
            if k and j < len(line) and line[k - 1][0] == "row0" and line[j][0] == "row0":
                (ox, oy, _), (dx, dy, _) = line[(k + j) // 2][2]
                x = ox + dx * (front - oy) / dy
                name = next((f"cross street {c['cross']}" for c in plan["crossings"] if c["x0"] <= x <= c["x1"]),
                            next(("passage" for q in plan["passages"] if q["x0"] <= x <= q["x1"]), "other"))
                widths.setdefault(name, []).append(j - k)
            k = j
    return {name: statistics.median(w) for name, w in widths.items()}


def narrow_slits(view, jump=15.0, pixels=PIXELS, accent=ACCENT):
    """One- and two-pixel runs of farther content between two nearer surfaces (depth jump over
    `jump` metres): {(left id, right id): smallest distance to the accent in pixels}."""
    depth = lambda c: c[1][3] if c[1] and c[1][3] else (math.inf if c[0] in ("sky", "void") else None)
    name = lambda c: c[1][1] if c[1] and c[1][1] else c[0]
    found = {}
    for v in view["rows"]:
        line = [view["grid"][(u, v)] for u in view["cols"]]
        for k in range(1, len(line) - 2):
            for w in (1, 2):
                left, right, mid = line[k - 1], line[k + w], line[k:k + w]
                dl, dr = depth(left), depth(right)
                if dl is None or dr is None or math.isinf(dl) or math.isinf(dr):
                    continue
                if all(depth(m) is not None and depth(m) > max(dl, dr) + jump for m in mid) \
                        and name(left) != name(mid[0]) != name(right):
                    gap = math.hypot((view["cols"][k] - accent[0]) * pixels[0], (v - accent[1]) * pixels[1])
                    key = (name(left), name(right))
                    found[key] = min(found.get(key, math.inf), gap)
    return found


def screening_summary(spec, plan, frame, path=None):
    """Helper result of round 4 for one close-up frame of the wider band."""
    view = sphere_view(spec, plan["lots"], frame, band=SCREEN_BAND, path=path)
    front, far, sky = {}, {}, view["counts"].get("sky", 0)
    for cell in view["grid"].values():
        if cell[1] and cell[1][1]:
            group = front if cell[1][1] // 10000 == 1 else far
            group[cell[1][1]] = group.get(cell[1][1], 0) + 1
    planes, four = planes_per_column(view)
    slits = narrow_slits(view)
    return {"frame": frame, "front": sorted(front.items(), key=lambda t: -t[1]),
            "far": sorted(far.items(), key=lambda t: -t[1]), "sky": sky, "share": view["share"],
            "planes": planes, "four": four, "clearance": second_row_clearance(view),
            "openings": street_openings(view, plan), "slits": slits,
            "quiet": sorted(k for k, d in slits.items() if d <= QUIET),
            "accent": dict(accent_gap(view), free=accent_clearance(view)) if frame == SCREENING[-1] else None}


def far_plane(spec, lots, frame, path=None, n=384):
    """Share of the visible houses of the direct view (glass y=0) that stand in rows 2 and beyond."""
    path = path or L.camera_path(spec)
    view = View(spec, lots, path[frame - 1])
    area = {}
    for u in columns(n):
        for a, b, _, ident, _ in view.column(u):
            area[ident // 10000 - 1] = area.get(ident // 10000 - 1, 0.0) + b - a
    return sum(v for k, v in area.items() if k >= 2) / sum(area.values())


def screening_report(spec):
    path = L.camera_path(spec)
    plans = _plans(spec)
    print(f"\nround 4 screening: band u {SCREEN_BAND[0]}, v {SCREEN_BAND[1]} at {PIXELS[0]}x{PIXELS[1]}, frames {SCREENING}")
    for name in ("round 3", "round 4 candidate"):
        rows = [screening_summary(spec, plans[name], f, path) for f in SCREENING]
        print(f"\n{name}")
        for m in rows:
            c = m["clearance"]
            print(f"{m['frame']}: planes/column {m['planes']:.2f}, all four {m['four']:.0%} | second row over {NEAR_FACADE}: "
                  f"min {c[0]} mean {c[1]:.1f} px, {c[2]}/{c[3]} columns >= 3 px | openings {m['openings']} | "
                  f"slits {len(m['slits'])}, near the accent {m['quiet']}")
        last = rows[-1]
        a = last["accent"]
        print(f"     432 front {last['front'][:5]} | far {last['far'][:6]} | sky {last['sky']} px")
        print(f"     432 accent: {a['kind']} {a['id']}, free radius {a['free']:.1f} px, clear run {a['pixels']} px")
        stable = {k: min(m["openings"].get(k, 0) for m in rows) for k in rows[-1]["openings"]}
        pairs = [set(m["slits"]) for m in rows]
        flicker = set().union(*pairs) - set.intersection(*pairs)
        print(f"     stable over the five frames: openings {stable}, second row over {NEAR_FACADE} at least "
              f"{min(m['clearance'][0] for m in rows)} px, slit pairs {len(set().union(*pairs))}, flickering {len(flicker)}")
        direct = {f: metrics(spec, plans[name]["lots"], f, path) for f in (1, 81, 115, 173)}
        steps = [round(min(direct[f]["steps"]), 3) for f in (1, 81, 115, 173)]
        far = ["%.1f%%" % (100 * far_plane(spec, plans[name]["lots"], f, path)) for f in (173, 250, 279)]
        print(f"     direct view: smallest neighbour step at 1/81/115/173 {steps}, far plane (rows 2+) at 173/250/279 {far}")


if __name__ == "__main__":
    shot = json.loads((ROOT / "spec" / "shot.json").read_text(encoding="utf8"))
    if "--screening" in sys.argv:
        screening_report(shot)
    elif "--sphere" in sys.argv:
        sphere_report(shot)
    else:
        report(shot)
        sphere_report(shot)
        screening_report(shot)
