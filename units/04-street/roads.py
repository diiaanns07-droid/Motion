"""04 · District roads from the integrator's centerlines (round 5).

ctx["district"] is in a local city system: x east, y north, z up, metres. It is never mixed with
the room axes of the old film (X along the facade, Y into the room, glass y=0).

road_mesh(data, widths, bounds=None) is pure Python: it turns the road centerlines of a district
and the widths the integrator passes into separate, non-overlapping layers (carriageway, curb,
path, snow) plus a report. build_roads(ctx, data, widths) makes Blender data-blocks from them
through ctx["bpy"]: no bpy.ops, no camera, world or render settings, every object in
ctx["collection"], every name with the 04_ prefix.

Widths are never invented. A band whose width, or the width of a band inside it, was not passed
stays unknown and gets no geometry. Every used width keeps its source label. Centerlines are used
as given: no smoothing, no fitted arcs.

    widths = {"r1": {"carriageway": [7.0, "measured"], "curb": [0.3, "estimate"],
                     "snow": [1.2, "estimate"]},
              "f1": {"path": [1.4, "OSM"]}}

A band value is metres with a source ([m, source], (m, source) or {"m": m, "source": s}); a bare
number is accepted and labelled "unspecified"; None means unknown. 0 for curb or snow means the
band is known to be absent.
"""
import json
import math
from pathlib import Path

PREFIX = "04_"
SNAP = 0.01                 # m: vertices closer than this are one node, shorter segments are dropped
EPS = 1e-9                  # m: half-plane tolerance when clipping
MIN_AREA = 1e-8             # m2: smaller pieces are numerical slivers
MIN_THICK = 1e-6            # m: thinner pieces are slivers
MITER_LIMIT = 2.0           # an outer corner reaches at most this many half-widths from its vertex
CELL = 6.0                  # m: spatial hash cell
ANG_EPS = 1e-7              # rad: two ends leaving a node closer than this run together
GAP_EPS = 1e-6              # rad: a gap must exceed pi by this to need a corner piece
FOOT_TYPES = frozenset({"footway", "pedestrian", "path", "steps", "corridor", "bridleway", "cycleway"})
BANDS = ("carriageway", "curb", "snow", "path")
LAYERS = ("carriageway", "curb", "path", "snow")      # overlap priority, highest first
RAISED = frozenset({"curb", "snow"})                   # tops at curb height, flush with each other
OUTWARD = {"vehicle": ("carriageway", "curb", "snow"), "foot": ("path", "snow")}
CURB_HEIGHT = 0.15          # m, the street's curb in spec.continuity.street; used when the spec has none


# ------------------------------------------------------------------------------ input

def _finite(*values):
    return all(isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(v) for v in values)


def parse_roads(data):
    """District road records as (id, type, [(x, y, z), ...]). z is optional and defaults to 0."""
    records = (data or {}).get("roads") or []
    out, seen = [], set()
    for item in records:
        if not isinstance(item, (list, tuple)) or len(item) < 3:
            raise ValueError(f"road record {item!r}: expected [id, type, [[x, y], ...]]")
        rid, kind, points = str(item[0]), str(item[1]), item[2]
        if rid in seen:
            raise ValueError(f"road {rid}: duplicate id")
        seen.add(rid)
        pts = []
        for q in points or []:
            if not isinstance(q, (list, tuple)) or len(q) not in (2, 3):
                raise ValueError(f"road {rid}: vertex {q!r} is not [x, y] or [x, y, z]")
            z = q[2] if len(q) == 3 and q[2] is not None else 0.0
            if not _finite(q[0], q[1], z):
                raise ValueError(f"road {rid}: vertex {q!r} is not finite")
            pts.append((float(q[0]), float(q[1]), float(z)))
        out.append((rid, kind, pts))
    return out


def parse_structures(data):
    """District structures as (id, ring [(x, y), ...] without the closing vertex, height, label,
    source). The ring closes implicitly."""
    out = []
    for item in (data or {}).get("structures") or []:
        if not isinstance(item, (list, tuple)) or len(item) < 2:
            raise ValueError(f"structure record {item!r}: expected [id, ring, height, label, source]")
        ring = [(float(q[0]), float(q[1])) for q in item[1]]
        if len(ring) > 1 and math.dist(ring[0], ring[-1]) <= SNAP:
            ring = ring[:-1]
        if len(ring) < 3 or not all(_finite(*q) for q in ring):
            raise ValueError(f"structure {item[0]}: ring needs three finite vertices")
        rest = list(item[2:5]) + [None] * (5 - len(item))
        out.append((str(item[0]), ring, rest[0], rest[1], rest[2]))
    return out


def parse_width(value, where):
    """(metres, source) from a band value, or None when the width is unknown."""
    if value is None:
        return None
    if _finite(value):
        metres, source = value, "unspecified"
    elif isinstance(value, dict):
        metres, source = value.get("m", value.get("width")), value.get("source")
    elif isinstance(value, (list, tuple)) and len(value) == 2:
        metres, source = value
    else:
        raise ValueError(f"{where}: width {value!r} is not metres with a source")
    if metres is None:
        return None
    if not _finite(metres) or metres < 0:
        raise ValueError(f"{where}: width {metres!r} must be finite and not negative")
    return float(metres), str(source) if source not in (None, "") else "unspecified"


def road_kind(kind):
    return "foot" if kind in FOOT_TYPES else "vehicle"


def cross_section(rid, kind, given):
    """Band status and outer half-widths of one road.

    Bands are stacked outward from the centerline: carriageway, curb, snow on a vehicle road,
    path, snow on a foot road. A band is placed only when its own width and every width inside it
    are known. Returns (status, half) where status[band] is a dict with m, source and state:
    used, zero, unknown, unplaced (an inner width is unknown), refused or n/a."""
    given = given or {}
    unknown_bands = set(given).difference(BANDS)
    if unknown_bands:
        raise ValueError(f"road {rid}: unknown bands {sorted(unknown_bands)}, expected {BANDS}")
    widths = {band: parse_width(given.get(band), f"road {rid} {band}") for band in BANDS}
    category = road_kind(kind)
    order = OUTWARD[category]
    status, half = {}, {}
    for band in BANDS:
        w = widths[band]
        entry = {"m": None if w is None else w[0], "source": None if w is None else w[1]}
        if band not in order:  # a carriageway on a foot road, a curb along a path, a path on a street
            entry["state"] = "refused" if w else "n/a"
        status[band] = entry
    outer, blocked = 0.0, False
    for i, band in enumerate(order):
        w, entry = widths[band], status[band]
        if blocked:
            entry["state"] = "unplaced" if w else "unknown"
            continue
        if w is None:
            entry["state"] = "unknown"
            blocked = True
            continue
        if w[0] == 0.0:
            entry["state"] = "zero"
            if i == 0:
                blocked = True
            continue
        outer += w[0] if i else w[0] / 2
        half[band] = outer
        entry["state"] = "used"
    return status, half


# ------------------------------------------------------------------------- 2D geometry

def _area(poly):
    """Signed area, counter-clockwise positive, taken about the first vertex."""
    x0, y0 = poly[0]
    s = 0.0
    for (x1, y1), (x2, y2) in zip(poly[1:], poly[2:]):
        s += (x1 - x0) * (y2 - y0) - (x2 - x0) * (y1 - y0)
    return 0.5 * s


def _tidy(poly):
    """Drop repeated vertices; None for a sliver."""
    out = []
    for p in poly:
        if not out or abs(p[0] - out[-1][0]) > 1e-12 or abs(p[1] - out[-1][1]) > 1e-12:
            out.append(p)
    if len(out) > 1 and abs(out[0][0] - out[-1][0]) <= 1e-12 and abs(out[0][1] - out[-1][1]) <= 1e-12:
        out.pop()
    if len(out) < 3:
        return None
    area = _area(out)
    if area <= MIN_AREA:
        return None
    longest = max(math.dist(a, b) for a, b in zip(out, out[1:] + out[:1]))
    if area / longest <= MIN_THICK:
        return None
    return tuple(out)


def _clip(poly, nx, ny, c):
    """Part of a convex counter-clockwise polygon where nx*x + ny*y >= c (within EPS)."""
    out = []
    px, py = poly[-1]
    dp = nx * px + ny * py - c
    for x, y in poly:
        d = nx * x + ny * y - c
        if d >= -EPS:
            if dp < -EPS and d > EPS:
                t = dp / (dp - d)
                out.append((px + (x - px) * t, py + (y - py) * t))
            out.append((x, y))
        elif dp > EPS:
            t = dp / (dp - d)
            out.append((px + (x - px) * t, py + (y - py) * t))
        px, py, dp = x, y, d
    return out


def _halfplanes(poly):
    """Inner half-planes (nx, ny, c) of a convex counter-clockwise polygon."""
    out = []
    for (x1, y1), (x2, y2) in zip(poly, poly[1:] + poly[:1]):
        ex, ey = x2 - x1, y2 - y1
        length = math.hypot(ex, ey)
        if length > 1e-12:
            nx, ny = -ey / length, ex / length
            out.append((nx, ny, nx * x1 + ny * y1))
    return out


def _subtract(poly, planes):
    """Convex pieces of poly outside the convex polygon given by its inner half-planes."""
    pieces, rest = [], poly
    for nx, ny, c in planes:
        out = _tidy(_clip(rest, -nx, -ny, -c))
        if out:
            pieces.append(out)
        rest = _tidy(_clip(rest, nx, ny, c))
        if rest is None:
            return pieces
    return pieces


def _intersect(poly, planes):
    for nx, ny, c in planes:
        poly = _tidy(_clip(poly, nx, ny, c))
        if poly is None:
            return None
    return poly


def _bbox(poly):
    xs = [p[0] for p in poly]
    ys = [p[1] for p in poly]
    return min(xs), min(ys), max(xs), max(ys)


def _bbox_overlap(a, b):
    return a[0] < b[2] - EPS and b[0] < a[2] - EPS and a[1] < b[3] - EPS and b[1] < a[3] - EPS


def _convex(poly):
    n = len(poly)
    for i in range(n):
        (x0, y0), (x1, y1), (x2, y2) = poly[i - 1], poly[i], poly[(i + 1) % n]
        if (x1 - x0) * (y2 - y1) - (y1 - y0) * (x2 - x1) < -1e-12:
            return False
    return True


class Grid:
    """Uniform spatial hash of bounding boxes."""

    def __init__(self, cell=CELL):
        self.cell, self.cells = cell, {}

    def _keys(self, box):
        c = self.cell
        for i in range(math.floor(box[0] / c), math.floor(box[2] / c) + 1):
            for j in range(math.floor(box[1] / c), math.floor(box[3] / c) + 1):
                yield i, j

    def add(self, item, box):
        for key in self._keys(box):
            self.cells.setdefault(key, []).append(item)

    def query(self, box):
        found = set()
        for key in self._keys(box):
            found.update(self.cells.get(key, ()))
        return sorted(found)


# ----------------------------------------------------------------------- road network

def _dedupe(points):
    """Consecutive vertices closer than SNAP are one: a zero-length segment never breaks the band."""
    out = []
    for p in points:
        if out and math.hypot(p[0] - out[-1][0], p[1] - out[-1][1]) <= SNAP:
            continue
        out.append(p)
    return out


def _length(points, dims=2):
    return sum(math.dist(a[:dims], b[:dims]) for a, b in zip(points, points[1:]))


class Network:
    """Roads after validation, cleaning and node merging, in local coordinates."""

    def __init__(self, data, widths):
        widths = widths or {}
        unknown_ids = set(map(str, widths)).difference(r[0] for r in parse_roads(data))
        self.unused_widths = sorted(unknown_ids)
        self.roads = []
        for rid, kind, pts in parse_roads(data):
            status, half = cross_section(rid, kind, widths.get(rid))
            self.roads.append(dict(id=rid, type=kind, kind=road_kind(kind), raw=pts, status=status,
                                   half=half, input_m=_length(pts), input_3d_m=_length(pts, 3)))
        everything = [p for r in self.roads for p in r["raw"]]
        self.origin = (math.floor(min(p[0] for p in everything)), math.floor(min(p[1] for p in everything))) \
            if everything else (0.0, 0.0)
        ox, oy = self.origin
        for r in self.roads:
            r["pts"] = _dedupe([(x - ox, y - oy, z) for x, y, z in r["raw"]])
            r["zero_segments"] = len(r["raw"]) - len(r["pts"])
        self._merge_nodes()
        # wider first, then by id: owns the shared ground where two roads of a layer overlap
        self.rank = sorted(range(len(self.roads)), key=lambda i: (
            -max(self.roads[i]["half"].values(), default=0.0), self.roads[i]["id"]))
        self.order = {i: k for k, i in enumerate(self.rank)}

    def _merge_nodes(self):
        """One node per position: vertices within SNAP of each other, across all roads."""
        grid, nodes, parent = {}, [], []

        def find(i):
            while parent[i] != i:
                parent[i] = parent[parent[i]]
                i = parent[i]
            return i

        refs = []
        for r in self.roads:
            ids = []
            for p in r["pts"]:
                k = len(nodes)
                nodes.append((p[0], p[1]))
                parent.append(k)
                cx, cy = math.floor(p[0] / SNAP), math.floor(p[1] / SNAP)
                for i in (cx - 1, cx, cx + 1):
                    for j in (cy - 1, cy, cy + 1):
                        for other in grid.get((i, j), ()):
                            if math.dist(nodes[other], nodes[k]) <= SNAP:
                                a, b = find(other), find(k)
                                if a != b:
                                    parent[max(a, b)] = min(a, b)
                grid.setdefault((cx, cy), []).append(k)
                ids.append(k)
            refs.append(ids)
        best = {}
        for k in range(len(nodes)):
            root = find(k)
            best[root] = min(best.get(root, nodes[k]), nodes[k])
        self.node_xy = {}
        for r, ids in zip(self.roads, refs):
            pts, keep = [], []
            for p, k in zip(r["pts"], ids):
                root = find(k)
                if keep and keep[-1] == root:
                    continue
                keep.append(root)
                self.node_xy[root] = best[root]
                pts.append((*best[root], p[2]))
            r["pts"], r["nodes"] = pts, keep

    def segments(self):
        """(road index, segment index, node a, node b, pa, pb) of every road with geometry."""
        for i, r in enumerate(self.roads):
            if not r["half"] or len(r["pts"]) < 2:
                continue
            for k, (pa, pb) in enumerate(zip(r["pts"], r["pts"][1:])):
                yield i, k, r["nodes"][k], r["nodes"][k + 1], pa, pb


def _rect(pa, pb, h):
    """Counter-clockwise rectangle of half-width h around the segment pa-pb, butt ends."""
    ax, ay, bx, by = pa[0], pa[1], pb[0], pb[1]
    length = math.hypot(bx - ax, by - ay)
    ux, uy = (bx - ax) / length, (by - ay) / length
    return ((ax + h * uy, ay - h * ux), (bx + h * uy, by - h * ux),
            (bx - h * uy, by + h * ux), (ax - h * uy, ay + h * ux))


def _plane(pa, pb):
    """z = a*x + b*y + c, rising along the segment as its vertices do, level across it."""
    dx, dy = pb[0] - pa[0], pb[1] - pa[1]
    l2 = dx * dx + dy * dy
    g = (pb[2] - pa[2]) / l2
    a, b = g * dx, g * dy
    return a, b, pa[2] - a * pa[0] - b * pa[1]


def _corner(v, ui, hi, uj, hj, gap, limit):
    """Outer corner between the left side of the end leaving v along ui and the right side of
    the end leaving along uj, across a gap wider than pi. A miter clipped where it would reach
    more than limit half-widths from v; a bevel if the miter would not be convex."""
    ax, ay = v[0] - hi * ui[1], v[1] + hi * ui[0]
    bx, by = v[0] + hj * uj[1], v[1] - hj * uj[0]
    angle = math.atan2(ui[1], ui[0]) + gap / 2
    mx, my = math.cos(angle), math.sin(angle)
    reach = limit * max(hi, hj)
    cross = ui[0] * uj[1] - ui[1] * uj[0]
    poly = None
    if abs(cross) > 1e-12:
        t = ((bx - ax) * uj[1] - (by - ay) * uj[0]) / cross
        s = ((bx - ax) * ui[1] - (by - ay) * ui[0]) / cross
        px, py = ax + t * ui[0], ay + t * ui[1]
        if t <= 0 and s <= 0 and mx * (px - v[0]) + my * (py - v[1]) <= reach:
            poly = (v, (ax, ay), (px, py), (bx, by))
    if poly is None:
        da, db = mx * ui[0] + my * ui[1], mx * uj[0] + my * uj[1]
        if da < -1e-12 and db < -1e-12:
            ta = (reach - (mx * (ax - v[0]) + my * (ay - v[1]))) / da
            tb = (reach - (mx * (bx - v[0]) + my * (by - v[1]))) / db
            poly = (v, (ax, ay), (ax + ta * ui[0], ay + ta * ui[1]), (bx + tb * uj[0], by + tb * uj[1]), (bx, by))
        else:
            poly = (v, (ax, ay), (bx, by))
    poly = _tidy(poly)
    if poly and not _convex(poly):
        poly = _tidy((v, (ax, ay), (bx, by)))
    return poly


def stroke_pieces(net, band, limit=MITER_LIMIT):
    """Raw convex pieces of one band for every road that has it: a rectangle per segment and an
    outer corner wherever the ends leaving a node leave a gap wider than pi. Overlaps are left
    for resolve(). Items are (road index, polygon, plane)."""
    items, ends = [], {}
    for i, k, na, nb, pa, pb in net.segments():
        h = net.roads[i]["half"].get(band)
        if h is None:
            continue
        items.append((i, (min(pa[:2], pb[:2]), max(pa[:2], pb[:2])), _rect(pa, pb, h), _plane(pa, pb)))
        length = math.hypot(pb[0] - pa[0], pb[1] - pa[1])
        u = ((pb[0] - pa[0]) / length, (pb[1] - pa[1]) / length)
        ends.setdefault(na, []).append((math.atan2(u[1], u[0]), u, i, h, pa[2]))
        ends.setdefault(nb, []).append((math.atan2(-u[1], -u[0]), (-u[0], -u[1]), i, h, pb[2]))
    for node, found in ends.items():
        v = net.node_xy[node]
        found.sort(key=lambda e: (e[0], net.order[e[2]]))
        groups = []
        for e in found:
            if groups and e[0] - groups[-1][0][0] < ANG_EPS:
                groups[-1].append(e)
            else:
                groups.append([e])
        if len(groups) > 1 and groups[0][0][0] + 2 * math.pi - groups[-1][0][0] < ANG_EPS:
            groups[0] = groups.pop() + groups[0]
        if len(groups) < 2:
            continue
        for g, h in zip(groups, groups[1:] + groups[:1]):
            gap = (h[0][0] - g[0][0]) % (2 * math.pi)
            if gap <= math.pi + GAP_EPS:
                continue
            ei, ej = max(g, key=lambda e: e[3]), max(h, key=lambda e: e[3])
            poly = _corner(v, ei[1], ei[3], ej[1], ej[3], gap, limit)
            if poly:
                owner = min((ei[2], ej[2]), key=lambda i: net.order[i])
                z = ei[4] if owner == ei[2] else ej[4]
                items.append((owner, (v, v), poly, (0.0, 0.0, z)))
    items.sort(key=lambda it: (net.order[it[0]], it[1]))
    return [(i, poly, plane) for i, _, poly, plane in items]


def resolve(net, limit=MITER_LIMIT):
    """Non-overlapping convex pieces of all layers. Each layer loses what any layer above it
    already covers (carriageway, curb, path, snow); within a layer a road loses what a road
    ranked before it covers, and every piece loses what earlier pieces of its own road cover.
    Returns a list of (layer, road index, polygon, plane)."""
    grid, kept = Grid(), []
    for layer in LAYERS:
        for i, poly, plane in stroke_pieces(net, layer, limit):
            parts = [poly]
            for other in grid.query(_bbox(poly)):
                planes = None
                next_parts = []
                for part in parts:
                    if _bbox_overlap(_bbox(part), kept[other][4]):
                        planes = planes or _halfplanes(kept[other][2])
                        next_parts += _subtract(part, planes)
                    else:
                        next_parts.append(part)
                parts = next_parts
                if not parts:
                    break
            for part in parts:
                box = _bbox(part)
                grid.add(len(kept), box)
                kept.append((layer, i, part, plane, box))
    return [k[:4] for k in kept]


# ---------------------------------------------------------------------------- output

def _z(plane, x, y):
    return plane[0] * x + plane[1] * y + plane[2]


def _canonical(poly):
    k = min(range(len(poly)), key=lambda i: poly[i])
    return poly[k:] + poly[:k]


def overlap_area(pieces):
    """Total area covered twice by the given (layer, road, polygon, plane) pieces."""
    grid, total = Grid(), 0.0
    boxes = [_bbox(p[2]) for p in pieces]
    for n, (box, piece) in enumerate(zip(boxes, pieces)):
        for m in grid.query(box):
            if _bbox_overlap(box, boxes[m]):
                common = _intersect(piece[2], _halfplanes(pieces[m][2]))
                if common:
                    total += _area(common)
        grid.add(n, box)
    return total


def road_mesh(data, widths, bounds=None, curb_height=None, miter_limit=MITER_LIMIT):
    """Separate carriageway, curb, path and snow meshes from district centerlines.

    data: ctx["district"] or None. widths: {road id: {band: [metres, source]}}. bounds: optional
    (x_min, y_min, x_max, y_max) in the district system. Returns {"layers": {layer: {"verts",
    "faces", "face_road"}}, "pieces": [(layer, road id, polygon, plane)], "report": {...}} with
    vertices in district metres; raised layers stand curb_height above the road surface."""
    height = CURB_HEIGHT if curb_height is None else float(curb_height)
    net = Network(data, widths)
    pieces = resolve(net, miter_limit)
    ox, oy = net.origin
    layers = {layer: {"verts": [], "faces": [], "face_road": []} for layer in LAYERS}
    index = {layer: {} for layer in LAYERS}
    out_pieces = []
    for layer, i, poly, plane in pieces:
        lift = height if layer in RAISED else 0.0
        poly = _canonical(poly)
        world = tuple((x + ox, y + oy) for x, y in poly)
        out_pieces.append((layer, net.roads[i]["id"], world, plane))
        target, seen = layers[layer], index[layer]
        face = []
        for (x, y), (wx, wy) in zip(poly, world):
            key = (round(wx, 6), round(wy, 6), round(_z(plane, x, y) + lift, 6))
            if key not in seen:
                seen[key] = len(target["verts"])
                target["verts"].append((wx, wy, _z(plane, x, y) + lift))
            face.append(seen[key])
        target["faces"].append(tuple(face))
        target["face_road"].append(net.roads[i]["id"])
    report = _report(net, pieces, height)
    return {"layers": layers, "pieces": out_pieces, "report": report}


def _report(net, pieces, height):
    owned = {}
    for layer, i, poly, _ in pieces:
        if layer in ("carriageway", "path"):
            owned[i] = owned.get(i, 0.0) + _area(poly)
    widths, unknown, refused, lengths = {}, [], [], {}
    for i, r in enumerate(net.roads):
        widths[r["id"]] = {band: dict(entry) for band, entry in r["status"].items()}
        for band, entry in r["status"].items():
            if entry["state"] in ("unknown", "unplaced"):
                unknown.append((r["id"], band, entry["state"]))
            if entry["state"] == "refused":
                refused.append((r["id"], band, f"no carriageway on a {r['type']}" if band == "carriageway"
                                else f"no {band} band on a {r['kind']} road"))
        centre = OUTWARD[r["kind"]][0]
        width = r["status"][centre]["m"] if r["status"][centre]["state"] == "used" else None
        lengths[r["id"]] = {"input_m": r["input_m"], "input_3d_m": r["input_3d_m"],
                            "owned_m": owned.get(i, 0.0) / width if width else None,
                            "zero_segments": r["zero_segments"]}
    return {"curb_height_m": height, "widths": widths, "unknown": unknown, "refused": refused,
            "unused_width_ids": net.unused_widths, "lengths": lengths,
            "pieces": {layer: sum(1 for p in pieces if p[0] == layer) for layer in LAYERS}}


# --------------------------------------------------------------------------- Blender

_STREET = None


def _street():
    """build.py of this unit, for its material and mesh helpers (loaded once, by file path)."""
    global _STREET
    if _STREET is None:
        import importlib.util
        loader = importlib.util.spec_from_file_location("unit04_street_helpers", Path(__file__).with_name("build.py"))
        module = importlib.util.module_from_spec(loader)
        loader.loader.exec_module(module)
        _STREET = module
    return _STREET


def _world_noise(st, tree, scale, detail, label):
    geo = tree.nodes.new("ShaderNodeNewGeometry")
    return st._noise(tree, geo.outputs["Position"], scale, detail, label)


def _surface(st, bpy, name, albedo, rough, spread, scale, bump=0.1):
    """Principled surface whose albedo and roughness vary with world-space noise in metres."""
    mat, tree, bsdf = st._principled(bpy, PREFIX + name, (albedo[0],) * 3, rough[0])
    coarse = _world_noise(st, tree, scale, 2.0, f"04 {name} coarse")
    fine = _world_noise(st, tree, scale * 40.0, 6.0, f"04 {name} fine")
    tone = st._math(tree, "MULTIPLY_ADD", coarse, albedo[1] - albedo[0], albedo[0])
    tree.links.new(st._math(tree, "MULTIPLY_ADD", fine, spread, st._math(tree, "SUBTRACT", tone, spread / 2)),
                   bsdf.inputs["Base Color"])
    tree.links.new(st._math(tree, "MULTIPLY_ADD", coarse, rough[1] - rough[0], rough[0], clamp=True),
                   bsdf.inputs["Roughness"])
    relief = tree.nodes.new("ShaderNodeBump")
    relief.inputs["Strength"].default_value = bump
    relief.inputs["Distance"].default_value = 0.004
    tree.links.new(fine, relief.inputs["Height"])
    tree.links.new(relief.outputs["Normal"], bsdf.inputs["Normal"])
    return mat


def road_materials(bpy, library):
    """World-anchored layer materials: wet asphalt, dirty snow, trodden path; the curb uses the
    shared concrete, which is only assigned, never edited."""
    st = _street()
    return {
        "carriageway": _surface(st, bpy, "district_asphalt", (0.035, 0.05), (0.16, 0.32), 0.02, 0.35),
        "curb": library["concrete"],
        "path": _surface(st, bpy, "district_path", (0.38, 0.30), (0.55, 0.70), 0.06, 0.6, 0.15),
        "snow": _surface(st, bpy, "district_snow", (0.62, 0.40), (0.80, 0.90), 0.08, 0.45, 0.2),
    }


def build_roads(ctx, data, widths):
    """Layer objects of the district roads in ctx["collection"]; returns the road_mesh report.
    Without district data or widths nothing is created."""
    spec = ctx["spec"]
    street = ((spec.get("continuity") or {}).get("street") or {})
    height = street.get("curb", CURB_HEIGHT)
    result = road_mesh(data, widths or {}, curb_height=height)
    report = result["report"]
    report["curb_height_source"] = "spec.continuity.street.curb" if "curb" in street else "04 default"
    if not any(result["layers"][layer]["faces"] for layer in LAYERS):
        return report
    st, bpy = _street(), ctx["bpy"]
    mats = road_materials(bpy, ctx["materials"])
    for layer in LAYERS:
        part = result["layers"][layer]
        if not part["faces"]:
            continue
        name = f"{PREFIX}district_{layer}"
        geometry = (part["verts"], part["faces"], [0] * len(part["faces"]))
        local, pivot = st.pivoted(geometry)
        obj = st._object(ctx, name, st._mesh(bpy, name, local, [mats[layer]]), pivot)
        roads = sorted(set(part["face_road"]))
        obj[PREFIX + "width_sources"] = json.dumps(
            {rid: {band: [e["m"], e["source"]] for band, e in report["widths"][rid].items() if e["state"] == "used"}
             for rid in roads}, sort_keys=True)
        obj[PREFIX + "unknown_widths"] = json.dumps(sorted(map(list, report["unknown"])))
    return report
