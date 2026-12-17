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
import bisect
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
THROUGH_DEG = 45.0          # two ends within this of a straight line continue through their node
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
        if not out or abs(p[0] - out[-1][0]) > 1e-7 or abs(p[1] - out[-1][1]) > 1e-7:
            out.append(p)
    if len(out) > 1 and abs(out[0][0] - out[-1][0]) <= 1e-7 and abs(out[0][1] - out[-1][1]) <= 1e-7:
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
            r["splits"] = 0
        self.crossings = self._insert_junction_points()
        self._merge_nodes()
        # wider first, then by id: owns the shared ground where two roads of a layer overlap
        self.rank = sorted(range(len(self.roads)), key=lambda i: (
            -max(self.roads[i]["half"].values(), default=0.0), self.roads[i]["id"]))
        self.order = {i: k for k, i in enumerate(self.rank)}
        self._topology()

    def _centre_half(self, i):
        r = self.roads[i]
        return r["half"].get(OUTWARD[r["kind"]][0], 0.0)

    def _insert_junction_points(self):
        """Give both roads a vertex where they meet away from their vertices: the end of one
        road on another road's segment (T) and two segments crossing (X). Only roads with
        geometry take part. Returns the number of crossings."""
        segs, grid = [], Grid()
        for i, r in enumerate(self.roads):
            if not r["half"]:
                continue
            for k, (a, b) in enumerate(zip(r["pts"], r["pts"][1:])):
                box = (min(a[0], b[0]) - SNAP, min(a[1], b[1]) - SNAP, max(a[0], b[0]) + SNAP, max(a[1], b[1]) + SNAP)
                for other in grid.query(box):
                    j, m = segs[other]
                    if j != i:
                        self._meet(j, m, i, k)
                grid.add(len(segs), box)
                segs.append((i, k))
        crossings = 0
        for r in self.roads:
            inserts = r.pop("inserts", {})
            if not inserts:
                continue
            pts = []
            for k, a in enumerate(r["pts"]):
                pts.append(a)
                if k + 1 < len(r["pts"]):
                    b = r["pts"][k + 1]
                    for t, x, y in sorted(set(inserts.get(k, ()))):
                        pts.append((x, y, a[2] + (b[2] - a[2]) * t))
            crossings += sum(len(v) for v in inserts.values())
            r["splits"] = len(pts) - len(r["pts"])
            r["pts"] = _dedupe(pts)
        return crossings

    def _meet(self, i, k, j, m):
        """Record where segment k of road i and segment m of road j touch or cross."""
        a, b = self.roads[i]["pts"][k], self.roads[i]["pts"][k + 1]
        c, d = self.roads[j]["pts"][m], self.roads[j]["pts"][m + 1]

        def on(p, s0, s1):
            """Parameter of p's projection when p lies on the open segment s0-s1, else None."""
            dx, dy = s1[0] - s0[0], s1[1] - s0[1]
            l2 = dx * dx + dy * dy
            t = ((p[0] - s0[0]) * dx + (p[1] - s0[1]) * dy) / l2
            if t * t * l2 <= SNAP * SNAP or (1 - t) * (1 - t) * l2 <= SNAP * SNAP or not 0 < t < 1:
                return None
            if abs((p[0] - s0[0]) * dy - (p[1] - s0[1]) * dx) > SNAP * math.sqrt(l2):
                return None
            return t

        def add(road, seg, t, p):
            self.roads[road].setdefault("inserts", {}).setdefault(seg, []).append((t, p[0], p[1]))

        touched = False
        for p, (road, seg, s0, s1) in ((a, (j, m, c, d)), (b, (j, m, c, d)), (c, (i, k, a, b)), (d, (i, k, a, b))):
            t = on(p, s0, s1)
            if t is not None:
                add(road, seg, t, p)
                touched = True
        if touched:
            return
        rx, ry, sx, sy = b[0] - a[0], b[1] - a[1], d[0] - c[0], d[1] - c[1]
        den = rx * sy - ry * sx
        if abs(den) < 1e-12:
            return
        t = ((c[0] - a[0]) * sy - (c[1] - a[1]) * sx) / den
        u = ((c[0] - a[0]) * ry - (c[1] - a[1]) * rx) / den
        if 0 < t < 1 and 0 < u < 1:
            p = (a[0] + t * rx, a[1] + t * ry)
            if min(math.dist(p, q[:2]) for q in (a, b, c, d)) > SNAP:
                add(i, k, t, p)
                add(j, m, u, p)

    def _topology(self):
        """Ends leaving every node, the pairs of ends that continue straight through it, and the
        stems: ends without a partner at a node where another road runs through. A stem is cut
        along the through road's centerline instead of ending in a square cap that would cross it."""
        self.ends, self.stems, self.stem_ends = {}, {}, {}
        for i, k, na, nb, pa, pb in self.segments():
            length = math.hypot(pb[0] - pa[0], pb[1] - pa[1])
            u = ((pb[0] - pa[0]) / length, (pb[1] - pa[1]) / length)
            self.ends.setdefault(na, []).append((math.atan2(u[1], u[0]), u, i, k, pa[2]))
            self.ends.setdefault(nb, []).append((math.atan2(-u[1], -u[0]), (-u[0], -u[1]), i, k, pb[2]))
        limit = math.radians(THROUGH_DEG)
        self.through_nodes, self.width_steps, self.z_steps = 0, [], []
        for node, found in self.ends.items():
            zs = [e[4] for e in found]
            if max(zs) - min(zs) > 1e-6:
                self.z_steps.append((node, max(zs) - min(zs)))
            groups = _groups(sorted(found, key=lambda e: e[0]))
            if len(groups) == 2:
                a, b = groups[0][0], groups[1][0]
                off = abs(abs((b[0] - a[0] + math.pi) % (2 * math.pi) - math.pi) - math.pi)
                wa, wb = (self._centre_half(e[2]) for e in (a, b))
                if a[2] != b[2] and off <= limit and abs(wa - wb) > 1e-9:
                    self.width_steps.append((node, self.roads[a[2]]["id"], self.roads[b[2]]["id"], 2 * wa, 2 * wb))
            if len(groups) < 3:
                continue
            pairs, taken = [], set()
            for a in range(len(groups)):
                for b in range(a + 1, len(groups)):
                    off = abs(abs((groups[b][0][0] - groups[a][0][0] + math.pi) % (2 * math.pi) - math.pi) - math.pi)
                    if off <= limit:
                        pairs.append((off, a, b))
            for off, a, b in sorted(pairs):
                if a not in taken and b not in taken:
                    taken.update((a, b))
            if not taken:
                continue
            self.through_nodes += 1
            v = self.node_xy[node]
            n = len(groups)
            for g in range(n):
                if g in taken:
                    continue
                cw = next(groups[(g - s) % n][0] for s in range(1, n) if (g - s) % n in taken)
                ccw = next(groups[(g + s) % n][0] for s in range(1, n) if (g + s) % n in taken)
                sweep = (ccw[0] - cw[0]) % (2 * math.pi)
                wedge = (v, cw[1], ccw[1], sweep)
                for e in groups[g]:
                    self.stems.setdefault(e[2], []).append(wedge)
                    self.stem_ends[(e[2], e[3], node)] = wedge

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


def _groups(ends):
    """Ends sorted by angle, gathered where they leave a node in the same direction."""
    groups = []
    for e in ends:
        if groups and e[0] - groups[-1][0][0] < ANG_EPS:
            groups[-1].append(e)
        else:
            groups.append([e])
    if len(groups) > 1 and groups[0][0][0] + 2 * math.pi - groups[-1][0][0] < ANG_EPS:
        groups[0] = groups.pop() + groups[0]
    return groups


def _wedge(poly, wedge):
    """Parts of poly inside the wedge swept counter-clockwise from ray cw to ray ccw at v."""
    v, cw, ccw, sweep = wedge[:4]
    h1 = (-cw[1], cw[0], -cw[1] * v[0] + cw[0] * v[1])        # counter-clockwise of cw
    h2 = (ccw[1], -ccw[0], ccw[1] * v[0] - ccw[0] * v[1])     # clockwise of ccw
    if sweep <= math.pi:
        part = _intersect(poly, (h1, h2))
        return [part] if part else []
    parts = (_intersect(poly, (h1,)), _intersect(poly, ((-h1[0], -h1[1], -h1[2]), h2)))
    return [p for p in parts if p]


def _stem_reach(wedge, w, h):
    """How far a stem leaving its node along w runs on behind the node, so that both of its edges
    reach the centerline it ends in before the wedge cuts it there: on an oblique junction the
    obtuse corner is then filled instead of ending in a square cap short of the through road."""
    if wedge is None:
        return 0.0
    _, cw, ccw, _ = wedge[:4]
    reach = 0.0
    for ray, side in ((ccw, 1.0), (cw, -1.0)):
        cos = w[0] * ray[0] + w[1] * ray[1]
        sin = side * (w[0] * ray[1] - w[1] * ray[0])
        if cos < 0.0:                      # obtuse on this side: the edge meets the ray behind the node
            reach = max(reach, h * -cos / sin if sin > 1e-9 else 4.0 * h)
    return min(reach, 4.0 * h)


def stroke_pieces(net, band, limit=MITER_LIMIT):
    """Raw convex pieces of one band for every road that has it: a rectangle per segment and an
    outer corner wherever the ends leaving a node leave a gap wider than pi. A stem is cut along
    the centerline of the road it ends in. Overlaps are left for resolve(). Items are
    (road index, polygon, plane)."""
    items, ends = [], {}
    for i, k, na, nb, pa, pb in net.segments():
        h = net.roads[i]["half"].get(band)
        if h is None:
            continue
        length = math.hypot(pb[0] - pa[0], pb[1] - pa[1])
        u = ((pb[0] - pa[0]) / length, (pb[1] - pa[1]) / length)
        cuts = [w for w in (net.stem_ends.get((i, k, na)), net.stem_ends.get((i, k, nb))) if w]
        back = _stem_reach(net.stem_ends.get((i, k, na)), u, h)
        ahead = _stem_reach(net.stem_ends.get((i, k, nb)), (-u[0], -u[1]), h)
        qa = (pa[0] - back * u[0], pa[1] - back * u[1])
        qb = (pb[0] + ahead * u[0], pb[1] + ahead * u[1])
        items.append((i, (min(pa[:2], pb[:2]), max(pa[:2], pb[:2])), _rect(qa, qb, h), _plane(pa, pb), cuts))
        ends.setdefault(na, []).append((math.atan2(u[1], u[0]), u, i, h, pa[2]))
        ends.setdefault(nb, []).append((math.atan2(-u[1], -u[0]), (-u[0], -u[1]), i, h, pb[2]))
    for node, found in ends.items():
        v = net.node_xy[node]
        groups = _groups(sorted(found, key=lambda e: (e[0], net.order[e[2]])))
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
                items.append((owner, (v, v), poly, (0.0, 0.0, z), []))
    items.sort(key=lambda it: (net.order[it[0]], it[1]))
    out = []
    for i, _, poly, plane, cuts in items:
        parts = [poly]
        for wedge in cuts:               # only the segment that ends at the stem's node is cut
            parts = [q for p in parts for q in _wedge(p, wedge)]
        out += [(i, p, plane) for p in parts]
    return out


def resolve(net, limit=MITER_LIMIT):
    """Non-overlapping convex pieces of all layers. Each layer loses what any layer above it
    already covers (carriageway, curb, path, snow); within a layer a road loses what a road
    ranked before it covers, and every piece loses what earlier pieces of its own road cover.
    Returns a list of (layer, road index, polygon, plane)."""
    grid, kept = Grid(), []
    for layer in LAYERS:
        for i, poly, plane in stroke_pieces(net, layer, limit):
            parts = [_canonical(poly)]   # same start vertex whatever the input order: same cuts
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
                part = _canonical(part)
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


def boundary(polys):
    """Unshared edges of non-overlapping convex counter-clockwise polygons, as (p, q, index) with
    the covered side on the left of p->q. Collinear edges are matched along their common line,
    so a long edge against two short ones cancels exactly where they lie along it."""
    edges = []
    for n, poly in enumerate(polys):
        for a, b in zip(poly, poly[1:] + poly[:1]):
            dx, dy = b[0] - a[0], b[1] - a[1]
            if dx * dx + dy * dy < 1e-18:
                continue
            angle, sign = math.atan2(dy, dx), 1
            if angle < -1e-12:
                angle, sign = angle + math.pi, -1
            elif angle >= math.pi - 1e-12:
                angle, sign = angle - math.pi, -1
            edges.append((angle, a, b, sign, n))
    edges.sort(key=lambda e: e[0])
    out, start = [], 0
    while start < len(edges):
        stop = start + 1
        while stop < len(edges) and edges[stop][0] - edges[stop - 1][0] <= 1e-9:
            stop += 1
        ex, ey = math.cos(edges[start][0]), math.sin(edges[start][0])
        family = sorted(((-ey * e[1][0] + ex * e[1][1]), e) for e in edges[start:stop])
        first = 0
        while first < len(family):
            last = first + 1
            while last < len(family) and family[last][0] - family[last - 1][0] <= 1e-7:
                last += 1
            out += _line_boundary([e for _, e in family[first:last]], ex, ey)
            first = last
        start = stop
    return out


def _line_boundary(edges, ex, ey):
    """Uncovered stretches of collinear edges: where the edges running each way do not cancel."""
    spans = []
    for _, a, b, sign, n in edges:
        sa, sb = ex * a[0] + ey * a[1], ex * b[0] + ey * b[1]
        spans.append((min(sa, sb), max(sa, sb), sign, a, b, sa, sb, n))
    cuts = sorted({s for span in spans for s in span[:2]})
    out = []
    for lo, hi in zip(cuts, cuts[1:]):
        if hi - lo <= 1e-9:
            continue
        mid = (lo + hi) / 2
        over = [s for s in spans if s[0] <= mid <= s[1]]
        net = sum(s[2] for s in over)
        if net == 0:
            continue
        edge = next(s for s in over if s[2] == (1 if net > 0 else -1))
        _, _, sign, a, b, sa, sb, n = edge
        pa = _along(a, b, sa, sb, lo if sign > 0 else hi)
        pb = _along(a, b, sa, sb, hi if sign > 0 else lo)
        if out and out[-1][2] == n and out[-1][1] == pa:
            out[-1] = (out[-1][0], pb, n)
        else:
            out.append((pa, pb, n))
    return out


def _along(a, b, sa, sb, s):
    if s == sa:
        return a
    if s == sb:
        return b
    t = (s - sa) / (sb - sa)
    return a[0] + (b[0] - a[0]) * t, a[1] + (b[1] - a[1]) * t


def _bounds_planes(bounds, origin):
    x0, y0, x1, y1 = (float(v) for v in bounds)
    if not (x0 < x1 and y0 < y1):
        raise ValueError(f"bounds {bounds!r} must be (x_min, y_min, x_max, y_max)")
    ox, oy = origin
    return ((1.0, 0.0, x0 - ox), (-1.0, 0.0, -(x1 - ox)), (0.0, 1.0, y0 - oy), (0.0, -1.0, -(y1 - oy)))


def _seg_range(a, b, planes):
    """Parameters (t0, t1) of segment a-b inside the half-planes, or None (Cyrus-Beck)."""
    t0, t1 = 0.0, 1.0
    dx, dy = b[0] - a[0], b[1] - a[1]
    for nx, ny, c in planes:
        den = nx * dx + ny * dy
        num = c - (nx * a[0] + ny * a[1])
        if abs(den) < 1e-15:
            if num > EPS:
                return None
            continue
        t = num / den
        if den > 0:
            t0 = max(t0, t)
        else:
            t1 = min(t1, t)
        if t1 - t0 <= 1e-12:
            return None
    return t0, t1


def _segment_in_box(a, b, planes):
    span = _seg_range(a, b, planes)
    return (span[1] - span[0]) * math.hypot(b[0] - a[0], b[1] - a[1]) if span else 0.0


def _union_length(spans):
    total, end = 0.0, -math.inf
    for t0, t1 in sorted(spans):
        if t1 > end:
            total += t1 - max(t0, end)
            end = t1
    return total


def axis_cover(net, pieces, planes=None):
    """Centerline metres of every road with geometry that lie under its own centre band, under
    another piece (the junction it runs into) and under nothing at all (a gap), inside bounds."""
    grid = Grid()
    for n, piece in enumerate(pieces):
        grid.add(n, _bbox(piece[2]))
    out = {}
    for i, r in enumerate(net.roads):
        if not r["half"] or len(r["pts"]) < 2:
            continue
        centre = OUTWARD[r["kind"]][0]
        own = other = gap = 0.0
        for a, b in zip(r["pts"], r["pts"][1:]):
            length = math.hypot(b[0] - a[0], b[1] - a[1])
            limits = _seg_range(a, b, planes) if planes else (0.0, 1.0)
            if not limits:
                continue
            mine, theirs = [], []
            box = (min(a[0], b[0]), min(a[1], b[1]), max(a[0], b[0]), max(a[1], b[1]))
            for n in grid.query(box):
                layer, j, poly, _ = pieces[n]
                span = _seg_range(a, b, [(nx, ny, c - 1e-6) for nx, ny, c in _halfplanes(poly)])
                if span:
                    (mine if j == i and layer == centre else theirs).append(span)
            covered_own = _union_length(mine)
            covered = _union_length(mine + theirs)
            own += covered_own * length
            other += (covered - covered_own) * length
            gap += max(0.0, (limits[1] - limits[0]) - covered) * length
        out[r["id"]] = {"own_m": own, "other_m": other, "gap_m": gap}
    return out


def dangling_ends(net):
    """Free ends that stop near another road without meeting it: (road, other road, metres from
    the other centerline, metres from the other road's centre-band edge; negative is inside)."""
    grid, segs = Grid(), []
    for i, k, na, nb, pa, pb in net.segments():
        grid.add(len(segs), (min(pa[0], pb[0]), min(pa[1], pb[1]), max(pa[0], pb[0]), max(pa[1], pb[1])))
        segs.append((i, pa, pb))
    out = []
    for node, found in sorted(net.ends.items()):
        if len(found) != 1:
            continue
        v, i = net.node_xy[node], found[0][2]
        reach = max(net.roads[i]["half"].values()) + max(max(r["half"].values(), default=0.0) for r in net.roads)
        best = {}
        for n in grid.query((v[0] - reach, v[1] - reach, v[0] + reach, v[1] + reach)):
            j, pa, pb = segs[n]
            if j == i:
                continue
            dx, dy = pb[0] - pa[0], pb[1] - pa[1]
            t = max(0.0, min(1.0, ((v[0] - pa[0]) * dx + (v[1] - pa[1]) * dy) / (dx * dx + dy * dy)))
            d = math.hypot(pa[0] + t * dx - v[0], pa[1] + t * dy - v[1])
            if d <= max(net.roads[i]["half"].values()) + max(net.roads[j]["half"].values()):
                best[j] = min(best.get(j, math.inf), d)
        for j, d in sorted(best.items()):
            out.append((net.roads[i]["id"], net.roads[j]["id"], d, d - net._centre_half(j)))
    return out


def road_mesh(data, widths, bounds=None, curb_height=None, miter_limit=MITER_LIMIT, route=None, spec=None,
              speed_kmh=None):
    """Separate carriageway, curb, path, snow and tyre-track meshes from district centerlines.

    data: ctx["district"] or None. widths: {road id: {band: [metres, source]}}. bounds: optional
    (x_min, y_min, x_max, y_max) in the district system; pieces are cut exactly at it. route:
    optional permitted car route (see route_entries); its tyre tracks are cut into the
    carriageway. Returns {"layers": {layer: {"verts", "faces", "face_road", "walls"}}, "pieces":
    [(layer, road id, polygon, plane z = a x + b y + c)], "route": Route or None, "report": {...}}
    in district metres. Curb and snow stand curb_height above the road surface, flush with each
    other, with walls wherever they end."""
    height = CURB_HEIGHT if curb_height is None else float(curb_height)
    net = Network(data, widths)
    pieces = resolve(net, miter_limit)
    car = path = poses = None
    if route is not None:
        car = car_shape()
        path = route_path(data, widths, route, car)
        paths, poses = wheel_paths(path, car)
        pieces = [(layer, i, poly, plane) for layer, i, poly, plane in
                  _cut_tracks(pieces, _track_pieces(paths, net.origin, car["tyre"] / 2))]
    planes = _bounds_planes(bounds, net.origin) if bounds is not None else None
    if planes:
        pieces = [(layer, i, part, plane) for layer, i, poly, plane in pieces
                  for part in [_intersect(poly, planes)] if part]
    ox, oy = net.origin
    layers = {layer: {"verts": [], "faces": [], "face_road": [], "walls": 0} for layer in LAYERS + ("tracks",)}
    index = {layer: {} for layer in layers}

    def vertex(layer, x, y, z):
        target, seen = layers[layer], index[layer]
        wx, wy = x + ox, y + oy
        key = (round(wx, 6), round(wy, 6), round(z, 6))
        if key not in seen:
            seen[key] = len(target["verts"])
            target["verts"].append((wx, wy, z))
        return seen[key]

    out_pieces = []
    for layer, i, poly, plane in pieces:
        lift = height if layer in RAISED else 0.0
        poly = _canonical(poly)
        world_plane = (plane[0], plane[1], plane[2] - plane[0] * ox - plane[1] * oy)
        out_pieces.append((layer, net.roads[i]["id"], tuple((x + ox, y + oy) for x, y in poly), world_plane))
        face = []
        for x, y in poly:                 # vertices within 1e-6 m share an index: drop the repeats
            k = vertex(layer, x, y, _z(plane, x, y) + lift)
            if not face or face[-1] != k:
                face.append(k)
        while len(face) > 1 and face[0] == face[-1]:
            face.pop()
        if len(set(face)) < 3 or len(set(face)) != len(face):
            layers[layer]["dropped"] = layers[layer].get("dropped", 0) + 1
            continue
        layers[layer]["faces"].append(tuple(face))
        layers[layer]["face_road"].append(net.roads[i]["id"])
    raised = [p for p in pieces if p[0] in RAISED]
    for a, b, n in boundary([p[2] for p in raised]) if height > 0 else ():
        layer, i, _, plane = raised[n]
        za, zb = _z(plane, *a), _z(plane, *b)
        face = (vertex(layer, a[0], a[1], za), vertex(layer, b[0], b[1], zb),
                vertex(layer, b[0], b[1], zb + height), vertex(layer, a[0], a[1], za + height))
        layers[layer]["faces"].append(face)
        layers[layer]["face_road"].append(net.roads[i]["id"])
        layers[layer]["walls"] += 1
    report = _report(net, pieces, height, planes, parse_structures(data))
    report["junctions"]["surface_step_m"] = surface_step(pieces, height)
    if path is not None:
        report["route"] = _route_report(path, route, out_pieces, parse_structures(data), car, spec, speed_kmh)
    return {"layers": layers, "pieces": out_pieces, "route": path, "report": report}


def surface_step(pieces, height):
    """Largest height mismatch along an edge shared by two pieces whose tops should meet: both
    raised or both on the road. Zero for a continuous surface; walls are not steps."""
    edges = []
    for n, (layer, _, poly, plane) in enumerate(pieces):
        lift = height if layer in RAISED else 0.0
        for a, b in zip(poly, poly[1:] + poly[:1]):
            edges.append((a, b, n, lift, layer in RAISED))
    worst, grid = 0.0, Grid()
    for k, (a, b, *_) in enumerate(edges):
        grid.add(k, (min(a[0], b[0]), min(a[1], b[1]), max(a[0], b[0]), max(a[1], b[1])))
    for k, (a, b, n, lift, raised) in enumerate(edges):
        dx, dy = b[0] - a[0], b[1] - a[1]
        length = math.hypot(dx, dy)
        if length < 1e-9:
            continue
        for m in grid.query((min(a[0], b[0]), min(a[1], b[1]), max(a[0], b[0]), max(a[1], b[1]))):
            c, d, o, olift, oraised = edges[m]
            if o <= n or oraised != raised:
                continue
            if max(abs((c[0] - a[0]) * dy - (c[1] - a[1]) * dx), abs((d[0] - a[0]) * dy - (d[1] - a[1]) * dx)) > 1e-7 * length:
                continue                                  # not on the same line
            tc = ((c[0] - a[0]) * dx + (c[1] - a[1]) * dy) / (length * length)
            td = ((d[0] - a[0]) * dx + (d[1] - a[1]) * dy) / (length * length)
            lo, hi = max(0.0, min(tc, td)), min(1.0, max(tc, td))
            if hi - lo <= 1e-9:
                continue
            for t in (lo, hi):
                x, y = a[0] + dx * t, a[1] + dy * t
                worst = max(worst, abs(_z(pieces[n][3], x, y) + lift - _z(pieces[o][3], x, y) - olift))
    return worst


def _route_report(path, route, pieces, structures, car, spec, speed_kmh):
    """Drive timing, grades, wheel contact, where the body leaves the carriageway and how close it
    comes to a structure, over the stretch the keyed frames drive."""
    spec = spec or {"fps": 60, "frames": 288}
    _, opts = route_entries(route)
    speed = float(opts.get("speed_kmh") or speed_kmh or _street().PARAMS["speed_kmh"])
    last = int((opts.get("frames") or (1, ((spec.get("continuity") or {}).get("marks") or {}).get(
        "closeup_last", spec["frames"])))[1])
    first = int((opts.get("frames") or (1, last))[0])
    start = float(opts.get("start_m", 0.0))
    end = room(path, car)
    driven = min(end, start + speed / 3.6 * (last - 1) / spec["fps"])
    n = max(1, math.ceil((driven - start) / TRACK_STEP))
    poses = [car_pose(path, start + (driven - start) * k / n, car) for k in range(n + 1)]
    grid = Grid()
    roads = [p for p in pieces if p[0] in ("carriageway", "tracks")]
    for n, piece in enumerate(roads):
        grid.add(n, _bbox(piece[2]))
    off, near, wide = [], math.inf, 0.0
    rings = [ring for _, ring, *_ in structures]
    for pose in poses:
        k = bisect.bisect_right(path.s, pose["s_front"]) - 1
        wide = max(wide, min(_point_segment(pose["front"], path.pts[j], path.pts[j + 1])
                             for j in range(max(0, k - 1), min(len(path.pts) - 1, k + 2))))
        corners = [c[:2] for c in pose["footprint"]]
        out = [c for c in corners if not any(inside_convex(roads[n][2], c) for n in grid.query((c[0], c[1], c[0], c[1])))]
        if out:
            off.append(pose["s"])
        for ring in rings:
            near = min(near, poly_ring_distance(tuple(corners), ring))
    def runs(marks):
        out = []
        for s in marks:
            if out and s - out[-1][1] <= TRACK_STEP * 1.5:
                out[-1][1] = s
            else:
                out.append([s, s])
        return [tuple(x) for x in out]

    spans = runs(off)
    steer, beyond = [], []
    for a, b in zip(poses, poses[1:]):
        bend = abs((b["yaw"] - a["yaw"] + math.pi) % (2 * math.pi) - math.pi) / max(b["s"] - a["s"], 1e-12)
        angle = math.degrees(math.atan(car["wheelbase"] * bend))
        steer.append(angle)
        if angle > MAX_STEER_DEG:
            beyond += [a["s"], b["s"]]
    grades = [abs(b[2] - a[2]) / math.hypot(b[0] - a[0], b[1] - a[1]) for a, b in zip(path.pts, path.pts[1:])]
    held = next((f for f in range(first, last + 1) if start + speed / 3.6 * (f - 1) / spec["fps"] > end), None)
    return dict(roads=path.names, length_m=path.length, plan_length_m=path.plan_length, drivable_m=end,
                speed_kmh=speed, frames=[first, last], start_m=start, driven_to_m=driven, holds_from_frame=held,
                max_grade=max(grades),
                body_off_carriageway_m=spans, front_axle_off_route_m=wide, max_steer_deg=max(steer, default=0.0),
                steer_beyond_lock_m=runs(sorted(set(beyond))),
                body_clearance_to_structures_m=None if near == math.inf else near,
                max_contact_gap_m=max(abs(g) for p in poses for g in p["contact_gap"].values()))


def _report(net, pieces, height, planes=None, structures=()):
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
                            "zero_segments": r["zero_segments"], "junction_vertices": r["splits"]}
        if planes:
            lengths[r["id"]]["bounds_m"] = sum(_segment_in_box(a, b, planes) for a, b in zip(r["pts"], r["pts"][1:]))
    clearance, touching = structure_clearance([(layer, net.roads[i]["id"], poly, plane) for layer, i, poly, plane
                                               in pieces], structures, net.origin)
    need = 2 * (_street().BODY_HALF_WIDTH + CAR_MARGIN)
    impassable = []
    for r in net.roads:
        cw = r["status"]["carriageway"]
        if r["kind"] == "foot":
            impassable.append((r["id"], f"no carriageway on a {r['type']}"))
        elif cw["state"] != "used":
            impassable.append((r["id"], "carriageway width unknown"))
        elif cw["m"] < need:
            impassable.append((r["id"], f"carriageway {cw['m']:.2f} m, the car needs {need:.2f} m"))
        blocked = sorted({sid for rid, sid, layer in touching if rid == r["id"] and layer in ("carriageway", "tracks")})
        if blocked:
            impassable.append((r["id"], "carriageway runs into " + ", ".join(blocked)))
    for rid, cover in axis_cover(net, pieces, planes).items():
        lengths[rid].update({"axis_own_m": cover["own_m"], "axis_other_m": cover["other_m"],
                             "axis_gap_m": cover["gap_m"]})
    ox, oy = net.origin
    return {"curb_height_m": height, "widths": widths, "unknown": unknown, "refused": refused,
            "unused_width_ids": net.unused_widths, "lengths": lengths, "impassable": impassable,
            "structure_clearance_m": clearance, "structure_contacts": touching,
            "junctions": {"inserted_vertices": net.crossings, "through_nodes": net.through_nodes,
                          "stems": sum(len(w) for w in net.stems.values()),
                          "width_steps": [((net.node_xy[n][0] + ox, net.node_xy[n][1] + oy), a, b, wa, wb)
                                          for n, a, b, wa, wb in net.width_steps],
                          "z_steps_m": [((net.node_xy[n][0] + ox, net.node_xy[n][1] + oy), dz) for n, dz in net.z_steps],
                          "dangling": dangling_ends(net)},
            "pieces": {layer: sum(1 for p in pieces if p[0] == layer) for layer in LAYERS}}


# ------------------------------------------------------------------------- the route car

CAR_MARGIN = 0.25           # m each side of the body: a narrower carriageway is impassable for the car
JOIN = 0.05                 # m: consecutive roads of a route must meet within this
TRACK_STEP = 0.25           # m of rear-axle travel between samples of the wheel paths (tyre tracks)
WHEEL_STEP = 0.02           # m of rear-axle travel per step when the wheels' rolled distance is summed
CLEAR_REACH = 25.0          # m: structures farther than this from a road are not measured
MAX_STEER_DEG = 35.0        # assumed steering lock of a passenger car: sharper chord turns are impassable
SHARP_DEG = 60.0            # turning within a wheelbase above which the body follows the arc, not the chord


def car_shape():
    """The car of build.py: wheel centres in car space (origin on the road between the axles),
    wheel radius, wheelbase, tyre width, body outline, headlamp glint points, beam origins."""
    st = _street()
    xs = [x for x, _ in st.BODY_PROFILE]
    return dict(wheels=dict(zip(st.WHEEL_NAMES, st.WHEEL_LOCAL)), radius=st.WHEEL_RADIUS,
                wheelbase=st.WHEEL_LOCAL[0][0] - st.WHEEL_LOCAL[2][0], tyre=2 * st.WHEEL_HALF_WIDTH,
                body=(min(xs), max(xs), st.BODY_HALF_WIDTH), lamps=st.GLINT_LOCAL, beams=st.BEAM_LOCAL)


def route_entries(route):
    """([(road id, 0 | +1 | -1)], options) from a list of ids or {"roads": [...], "start_m",
    "speed_kmh", "frames"}. +1 or -1 fixes the way along a road's vertex order."""
    if isinstance(route, dict):
        ids, opts = route.get("roads") or [], {k: v for k, v in route.items() if k != "roads"}
    else:
        ids, opts = route or [], {}
    unknown = set(opts).difference({"start_m", "speed_kmh", "frames"})
    if unknown:
        raise ValueError(f"route options {sorted(unknown)}: expected start_m, speed_kmh, frames")
    entries = []
    for item in ids:
        if isinstance(item, (list, tuple)):
            if len(item) != 2 or item[1] not in (1, -1):
                raise ValueError(f"route entry {item!r}: expected [road id, +1 or -1]")
            entries.append((str(item[0]), int(item[1])))
        else:
            entries.append((str(item), 0))
    if not entries:
        raise ValueError("route names no road")
    return entries, opts


def route_problems(data, widths, entries, car=None):
    """Why named roads cannot carry the car: not in the district, a foot type, an unknown
    carriageway width, or a carriageway narrower than the car body plus CAR_MARGIN each side."""
    car = car or car_shape()
    roads = {rid: kind for rid, kind, _ in parse_roads(data)}
    need = 2 * (car["body"][2] + CAR_MARGIN)
    problems = []
    for rid, _ in entries:
        if rid not in roads:
            problems.append((rid, "not in the district roads"))
            continue
        if road_kind(roads[rid]) == "foot":
            problems.append((rid, f"no carriageway on a {roads[rid]}"))
            continue
        _, half = cross_section(rid, roads[rid], (widths or {}).get(rid))
        if "carriageway" not in half:
            problems.append((rid, "carriageway width unknown"))
        elif 2 * half["carriageway"] < need:
            problems.append((rid, f"carriageway {2 * half['carriageway']:.2f} m, the car needs {need:.2f} m"))
    return problems


def _cumulative(pts):
    out = [0.0]
    for a, b in zip(pts, pts[1:]):
        out.append(out[-1] + math.hypot(b[0] - a[0], b[1] - a[1]))
    return out


def _project(p, pts, cum, tol):
    """(distance, arc length) of the nearest point of the polyline to p when within tol."""
    best = None
    for k, (a, b) in enumerate(zip(pts, pts[1:])):
        dx, dy = b[0] - a[0], b[1] - a[1]
        l2 = dx * dx + dy * dy
        t = max(0.0, min(1.0, ((p[0] - a[0]) * dx + (p[1] - a[1]) * dy) / l2))
        d = math.hypot(a[0] + t * dx - p[0], a[1] + t * dy - p[1])
        if d <= tol and (best is None or d < best[0]):
            best = (d, cum[k] + t * math.sqrt(l2))
    return best


def _meetings(pa, ca, pb, cb, tol=JOIN):
    """Where two polylines meet, as (x, y, arc length on a, arc length on b): shared vertices, a
    vertex on the other's segment, crossings. Meetings closer than tol are one."""
    found = []
    for p, s in zip(pa, ca):
        hit = _project(p, pb, cb, tol)
        if hit:
            found.append((p[0], p[1], s, hit[1]))
    for p, s in zip(pb, cb):
        hit = _project(p, pa, ca, tol)
        if hit:
            found.append((p[0], p[1], hit[1], s))
    for k, (a0, a1) in enumerate(zip(pa, pa[1:])):
        for m, (b0, b1) in enumerate(zip(pb, pb[1:])):
            rx, ry, sx, sy = a1[0] - a0[0], a1[1] - a0[1], b1[0] - b0[0], b1[1] - b0[1]
            den = rx * sy - ry * sx
            if abs(den) < 1e-12:
                continue
            t = ((b0[0] - a0[0]) * sy - (b0[1] - a0[1]) * sx) / den
            u = ((b0[0] - a0[0]) * ry - (b0[1] - a0[1]) * rx) / den
            if 0 < t < 1 and 0 < u < 1:
                found.append((a0[0] + t * rx, a0[1] + t * ry, ca[k] + t * (ca[k + 1] - ca[k]),
                              cb[m] + u * (cb[m + 1] - cb[m])))
    merged = []
    for f in sorted(found, key=lambda f: (f[2], f[3])):
        if not any(math.hypot(f[0] - g[0], f[1] - g[1]) <= tol for g in merged):
            merged.append(f)
    return merged


def _gap(pa, pb):
    """Shortest distance between two polylines that do not meet."""
    return min(min(_project(p, other, _cumulative(other), math.inf)[0] for p in pts)
               for pts, other in ((pa, pb), (pb, pa)))


def _between(pts, cum, s0, s1):
    """3D points of a polyline from arc length s0 to s1, backwards when s1 < s0."""
    def at(s):
        for k in range(len(pts) - 1):
            if s <= cum[k + 1] or k == len(pts) - 2:
                t = (s - cum[k]) / (cum[k + 1] - cum[k])
                return tuple(a + (b - a) * t for a, b in zip(pts[k], pts[k + 1]))
    lo, hi = sorted((s0, s1))
    out = [at(lo)] + [p for p, c in zip(pts, cum) if lo + 1e-9 < c < hi - 1e-9] + [at(hi)]
    return out if s0 <= s1 else out[::-1]


class Route:
    """A permitted car route: 3D centerline points in district metres, the road of every segment,
    cumulative 3D arc length (slope included) and the plane of every segment."""

    def __init__(self, pts, roads, names):
        keep_pts, keep_roads = [pts[0]], []
        for p, rid in zip(pts[1:], roads):
            if math.hypot(p[0] - keep_pts[-1][0], p[1] - keep_pts[-1][1]) > SNAP:
                keep_pts.append(p)
                keep_roads.append(rid)
        if len(keep_pts) < 2:
            raise ValueError("route has no length")
        self.pts, self.roads, self.names = keep_pts, keep_roads, names
        self.s = [0.0]
        for a, b in zip(keep_pts, keep_pts[1:]):
            self.s.append(self.s[-1] + math.dist(a, b))
        self.length = self.s[-1]
        self.plan_length = _length(keep_pts)
        self.planes = [_plane(a, b) for a, b in zip(keep_pts, keep_pts[1:])]
        self.turns = []                     # (arc length, plan deflection in rad) of every inner vertex
        for k in range(1, len(keep_pts) - 1):
            a, v, b = keep_pts[k - 1], keep_pts[k], keep_pts[k + 1]
            turn = abs((math.atan2(b[1] - v[1], b[0] - v[0]) - math.atan2(v[1] - a[1], v[0] - a[0]) + math.pi)
                       % (2 * math.pi) - math.pi)
            if turn > math.radians(179.0):
                raise ValueError(f"route reverses on itself at {v[0]:.2f}, {v[1]:.2f}")
            self.turns.append((self.s[k], turn))


def route_path(data, widths, route, car=None):
    """The centerline a car follows through the named roads, exactly as given (no smoothing).
    Consecutive roads must meet; each road is driven from where it is entered to where the next
    one leaves it, the first from its farther end, the last to its farther end. Raises ValueError
    on a route break, an ambiguous meeting or an impassable road."""
    entries, _ = route_entries(route)
    problems = route_problems(data, widths, entries, car)
    if problems:
        raise ValueError("impassable route: " + "; ".join(f"{rid}: {why}" for rid, why in problems))
    roads = {rid: _dedupe(pts) for rid, _, pts in parse_roads(data)}
    lines = [(rid, way, roads[rid], _cumulative(roads[rid])) for rid, way in entries]
    joins = []
    for (ra, _, pa, ca), (rb, _, pb, cb) in zip(lines, lines[1:]):
        meet = _meetings(pa, ca, pb, cb)
        if not meet:
            raise ValueError(f"route break between {ra} and {rb}: {_gap(pa, pb):.2f} m apart")
        if len(meet) > 1:
            raise ValueError(f"route is ambiguous: {ra} and {rb} meet {len(meet)} times")
        joins.append(meet[0])
    pts, ids = [], []
    for n, (rid, way, line, cum) in enumerate(lines):
        total = cum[-1]
        s_in = joins[n - 1][3] if n else None
        s_out = joins[n][2] if n < len(joins) else None
        if s_in is None:
            s_in = (0.0 if way > 0 else total) if way else (
                0.0 if (total if s_out is None else s_out) >= total - (0.0 if s_out is None else s_out) else total)
        if s_out is None:
            s_out = (total if way > 0 else 0.0) if way else (total if total - s_in >= s_in else 0.0)
        if way and (s_out - s_in) * way < 0:
            raise ValueError(f"route runs against the direction given for {rid}")
        if abs(s_out - s_in) <= SNAP:
            continue
        piece = _between(line, cum, s_in, s_out)
        if pts:
            piece = piece[1:]
        pts += piece
        ids += [rid] * (len(piece) - (0 if len(pts) > len(piece) else 1))
    return Route(pts, ids, [rid for rid, _ in entries])


def _point_segment(p, a, b):
    """3D distance from p to segment a-b."""
    d = [b[i] - a[i] for i in range(3)]
    l2 = sum(c * c for c in d)
    t = max(0.0, min(1.0, sum((p[i] - a[i]) * d[i] for i in range(3)) / l2)) if l2 else 0.0
    return math.dist(p, [a[i] + t * d[i] for i in range(3)])


def _locate(route, s):
    s = min(max(s, 0.0), route.length)
    k = min(max(bisect.bisect_right(route.s, s) - 1, 0), len(route.pts) - 2)
    a, b = route.pts[k], route.pts[k + 1]
    t = (s - route.s[k]) / (route.s[k + 1] - route.s[k])
    return tuple(a[i] + (b[i] - a[i]) * t for i in range(3)), k, t


def _front(route, s, wheelbase):
    """The front axle point, its segment and arc length; None at the end of the route.

    Normally the first point of the route ahead of the rear axle point (arc length s) that lies
    exactly one wheelbase away in 3D, so both axles ride the given polyline. Where the route turns
    by more than SHARP_DEG within a wheelbase that point swings round the bend too fast (and past
    90 degrees it jumps across it), so there the body points from the rear axle at the route point
    one wheelbase further along the arc and the front axle cuts wide of the polyline (reported).
    Both rules agree whenever the sharp vertex enters or leaves the wheelbase: no jump."""
    rear, k, t0 = _locate(route, s)
    if sum(turn for at, turn in route.turns if s < at <= s + wheelbase) > math.radians(SHARP_DEG):
        if s + wheelbase > route.length:
            return None
        ahead, j, _ = _locate(route, s + wheelbase)
        d = [ahead[i] - rear[i] for i in range(3)]
        norm = math.sqrt(sum(c * c for c in d))
        return tuple(rear[i] + wheelbase * d[i] / norm for i in range(3)), j, s + wheelbase
    for j in range(k, len(route.pts) - 1):
        a, b = route.pts[j], route.pts[j + 1]
        d = [b[i] - a[i] for i in range(3)]
        w = [a[i] - rear[i] for i in range(3)]
        qa = sum(x * x for x in d)
        qb = 2 * sum(x * y for x, y in zip(d, w))
        qc = sum(x * x for x in w) - wheelbase * wheelbase
        disc = qb * qb - 4 * qa * qc
        if disc < 0:
            continue
        t = (-qb + math.sqrt(disc)) / (2 * qa)
        lo = t0 if j == k else 0.0
        if lo - 1e-12 <= t <= 1.0 + 1e-12:
            t = min(max(t, lo), 1.0)
            return tuple(a[i] + d[i] * t for i in range(3)), j, route.s[j] + (route.s[j + 1] - route.s[j]) * t
    return None


def room(route, car=None):
    """Largest rear-axle arc length at which the whole wheelbase still fits on the route."""
    wheelbase = (car or car_shape())["wheelbase"]
    if _front(route, 0.0, wheelbase) is None:
        raise ValueError(f"route of {route.length:.2f} m is shorter than the car's wheelbase")
    lo, hi = 0.0, route.length
    for _ in range(80):
        mid = (lo + hi) / 2
        lo, hi = (mid, hi) if _front(route, mid, wheelbase) else (lo, mid)
    return lo


def _rotation(yaw, pitch):
    """World matrix of Blender's XYZ Euler (0, -pitch, yaw): car +X forward and nose up, +Y left."""
    cy, sy, cp, sp = math.cos(yaw), math.sin(yaw), math.cos(pitch), math.sin(pitch)
    return ((cy * cp, -sy, -cy * sp), (sy * cp, cy, -sy * sp), (sp, 0.0, cp))


def car_pose(route, s, car=None, tilt_deg=None):
    """Pose of the car with its rear axle at arc length s: both axle midpoints on the route,
    heading and pitch from the chord between them, so the body tilts with the slope. Wheel
    centres, contact patches (foot of the wheel centre on the tilted road plane under it),
    headlamp glint points, beams and the body footprint, all in district metres."""
    car = car or car_shape()
    found = _front(route, s, car["wheelbase"])
    if found is None:
        raise ValueError(f"no room for the car at {s:.3f} m of {route.length:.3f} m")
    rear, k, _ = _locate(route, s)
    front, j, s_front = found
    dx, dy, dz = (front[i] - rear[i] for i in range(3))
    yaw, pitch = math.atan2(dy, dx), math.atan2(dz, math.hypot(dx, dy))
    origin = tuple((rear[i] + front[i]) / 2 for i in range(3))
    m = _rotation(yaw, pitch)

    def world(local):
        return tuple(origin[i] + m[i][0] * local[0] + m[i][1] * local[1] + m[i][2] * local[2] for i in range(3))

    wheels, contacts, gaps = {}, {}, {}
    for tag, local in car["wheels"].items():
        centre = world(local)
        plane = route.planes[k if local[0] < 0 else j]
        norm = math.sqrt(plane[0] ** 2 + plane[1] ** 2 + 1.0)
        n = (-plane[0] / norm, -plane[1] / norm, 1.0 / norm)
        above = (centre[2] - _z(plane, centre[0], centre[1])) / norm
        wheels[tag] = centre
        contacts[tag] = tuple(centre[i] - above * n[i] for i in range(3))
        gaps[tag] = above - car["radius"]
    tilt = math.radians(_street().PARAMS["beam_tilt_deg"] if tilt_deg is None else tilt_deg)
    aim = (math.cos(tilt), 0.0, -math.sin(tilt))
    beam = tuple(m[i][0] * aim[0] + m[i][2] * aim[2] for i in range(3))
    x0, x1, half = car["body"]
    return dict(s=s, s_front=s_front, rear=rear, front=front, origin=origin, yaw=yaw, pitch=pitch,
                matrix=m, wheels=wheels, contacts=contacts, contact_gap=gaps,
                lamps=[world(g) for g in car["lamps"]], beams=[(world(b), beam) for b in car["beams"]],
                footprint=[world((x, y, 0.0)) for x, y in ((x0, -half), (x1, -half), (x1, half), (x0, half))])


def _travel_table(route, s0, s1, car, step=WHEEL_STEP):
    """Prefix sums of the distance rolled by every wheel centre on the grid s0 + k*step up to s1."""
    n = int((s1 - s0) / step)
    prev = car_pose(route, s0, car)["wheels"]
    table = [dict.fromkeys(prev, 0.0)]
    grid = [prev]
    for k in range(1, n + 1):
        cur = car_pose(route, s0 + k * step, car)["wheels"]
        table.append({tag: table[-1][tag] + math.dist(prev[tag], cur[tag]) for tag in prev})
        grid.append(cur)
        prev = cur
    return table, grid


def wheel_travel(route, s0, s, car=None, step=WHEEL_STEP, _table=None):
    """Metres rolled by each wheel centre while the rear axle runs from s0 to s: summed in 3D on
    a fixed grid from s0, so slope counts and any frame, in any order, gives the same value."""
    car = car or car_shape()
    table, grid = _table or _travel_table(route, s0, s, car, step)
    k = int((s - s0) / step)
    here = car_pose(route, s, car)["wheels"]
    return {tag: table[k][tag] + math.dist(grid[k][tag], here[tag]) for tag in here}


def drive(route, spec, speed_kmh, opts=None, car=None):
    """Rear-axle arc length, pose and wheel angles at every contract frame of the keyed range:
    s = start + v * (f - 1) / fps, held at the end of the route. Returns (frames, rows, info)."""
    car = car or car_shape()
    opts = opts or {}
    fps = spec["fps"]
    marks = (spec.get("continuity") or {}).get("marks") or {}
    first, last = (int(f) for f in (opts.get("frames") or (1, marks.get("closeup_last", spec["frames"]))))
    speed = float(opts.get("speed_kmh") or speed_kmh)
    start = float(opts.get("start_m", 0.0))
    end = room(route, car)
    if not (first <= last and speed > 0 and 0.0 <= start <= end):
        raise ValueError(f"route drive: frames {first}..{last}, speed {speed} km/h, start {start} m of {end:.2f} m")
    frames = list(range(first, last + 1))
    wanted = [start + speed / 3.6 * (f - 1) / fps for f in frames]
    s_of = [min(s, end) for s in wanted]
    table = _travel_table(route, start, max(s_of), car)
    rows, yaw = [], None
    for f, s in zip(frames, s_of):
        pose = car_pose(route, s, car)
        turn = pose["yaw"] if yaw is None else yaw + (pose["yaw"] - yaw + math.pi) % (2 * math.pi) - math.pi
        yaw = turn
        rolled = wheel_travel(route, start, s, car, _table=table)
        rows.append(dict(frame=f, s=s, pose=pose, yaw=turn,
                         wheels={tag: d / car["radius"] for tag, d in rolled.items()}))
    held = next((f for f, s in zip(frames, wanted) if s > end), None)
    info = dict(roads=route.names, length_m=route.length, plan_length_m=route.plan_length, speed_kmh=speed,
                frames=[first, last], start_m=start, end_m=end, holds_from_frame=held)
    return frames, rows, info


def wheel_paths(route, car=None, step=TRACK_STEP):
    """Contact-patch paths of the four wheels over the whole drivable route, in district metres.
    The car only turns or pitches while a route vertex lies between its axles, so the paths are
    sampled every step there and are straight lines elsewhere."""
    car = car or car_shape()
    end = room(route, car)
    marks = {0.0, end}
    for vertex in route.s[1:-1]:
        lo, hi = max(0.0, vertex - car["wheelbase"] - step), min(end, vertex + step)
        n = max(1, math.ceil((hi - lo) / step))
        marks.update(lo + (hi - lo) * k / n for k in range(n + 1))
    poses = [car_pose(route, s, car) for s in sorted(m for m in marks if 0.0 <= m <= end)]
    paths = {}
    for tag in car["wheels"]:
        pts = [poses[0]["contacts"][tag]]
        for here, ahead in zip(poses[1:], poses[2:] + [None]):
            p = here["contacts"][tag]
            if ahead is not None:
                q, o = ahead["contacts"][tag], pts[-1]
                bend = (p[0] - o[0]) * (q[1] - p[1]) - (p[1] - o[1]) * (q[0] - p[0])
                if abs(bend) < 1e-10 and abs((p[2] - o[2]) * math.dist(p[:2], q[:2])
                                             - (q[2] - p[2]) * math.dist(o[:2], p[:2])) < 1e-10:
                    continue                              # straight on, in plan and in profile
            pts.append(p)
        paths[tag] = pts
    return paths, poses


def road_glint(route, lamp, eye, half_width):
    """Where the mirror image of a headlamp appears on the wet road seen from eye: the point of
    the route's carriageway whose tilted plane reflects lamp to eye. None when no segment does."""
    for k, (a, b) in enumerate(zip(route.pts, route.pts[1:])):
        pa, pb, pc = route.planes[k]
        norm = math.sqrt(pa * pa + pb * pb + 1.0)
        n = (-pa / norm, -pb / norm, 1.0 / norm)
        above = (eye[2] - _z(route.planes[k], eye[0], eye[1])) / norm
        mirror = tuple(eye[i] - 2 * above * n[i] for i in range(3))
        h_lamp = (lamp[2] - _z(route.planes[k], lamp[0], lamp[1])) / norm
        h_mirror = (mirror[2] - _z(route.planes[k], mirror[0], mirror[1])) / norm
        if h_lamp <= 0 or h_mirror >= 0:
            continue
        t = h_lamp / (h_lamp - h_mirror)
        g = tuple(lamp[i] + (mirror[i] - lamp[i]) * t for i in range(3))
        dx, dy = b[0] - a[0], b[1] - a[1]
        length = math.hypot(dx, dy)
        along = ((g[0] - a[0]) * dx + (g[1] - a[1]) * dy) / length
        across = abs((g[0] - a[0]) * dy - (g[1] - a[1]) * dx) / length
        if -1e-9 <= along <= length + 1e-9 and across <= half_width:
            return g
    return None


def _track_pieces(paths, origin, half):
    """Convex pieces of the tyre tracks, in local coordinates, overlapping each other freely."""
    ox, oy = origin
    raw = []
    for tag in sorted(paths):
        pts = _dedupe([(x - ox, y - oy, z) for x, y, z in paths[tag]])
        raw += [_canonical(_rect(a, b, half)) for a, b in zip(pts, pts[1:])]
        for a, v, b in zip(pts, pts[1:], pts[2:]):
            ua = math.atan2(a[1] - v[1], a[0] - v[0])
            ub = math.atan2(b[1] - v[1], b[0] - v[0])
            gap = (ub - ua) % (2 * math.pi)
            ends = ((ua, ub, gap),) if gap > math.pi + GAP_EPS else (
                ((ub, ua, 2 * math.pi - gap),) if 2 * math.pi - gap > math.pi + GAP_EPS else ())
            for first, second, g in ends:
                poly = _corner(v[:2], (math.cos(first), math.sin(first)), half,
                               (math.cos(second), math.sin(second)), half, g, MITER_LIMIT)
                if poly:
                    raw.append(_canonical(poly))
    return raw


def _cut_tracks(pieces, raw):
    """Tracks where they lie on the carriageway, cut out of it: no surface lies on another."""
    grid = Grid()
    for n, (layer, _, poly, _) in enumerate(pieces):
        if layer == "carriageway":
            grid.add(n, _bbox(poly))
    tracks, tgrid = [], Grid()
    for poly in raw:
        for n in grid.query(_bbox(poly)):
            _, i, road, plane = pieces[n]
            part = _intersect(poly, _halfplanes(road))
            parts = [part] if part else []
            for m in tgrid.query(_bbox(part)) if part else ():
                planes = _halfplanes(tracks[m][1])
                parts = [q for p in parts for q in (_subtract(p, planes) if _bbox_overlap(_bbox(p), tracks[m][3]) else [p])]
            for q in parts:
                q = _canonical(q)
                tgrid.add(len(tracks), _bbox(q))
                tracks.append((i, q, plane, _bbox(q)))
    out = []
    for layer, i, poly, plane in pieces:
        parts = [poly]
        if layer == "carriageway":
            for m in tgrid.query(_bbox(poly)):
                planes = _halfplanes(tracks[m][1])
                parts = [q for p in parts for q in (_subtract(p, planes) if _bbox_overlap(_bbox(p), tracks[m][3]) else [p])]
        out += [(layer, i, _canonical(q), plane) for q in parts]
    return out + [("tracks", i, q, plane) for i, q, plane, _ in tracks]


def _inside_ring(p, ring):
    hit = False
    for (x1, y1), (x2, y2) in zip(ring, ring[1:] + ring[:1]):
        if (y1 > p[1]) != (y2 > p[1]) and p[0] < x1 + (p[1] - y1) * (x2 - x1) / (y2 - y1):
            hit = not hit
    return hit


def _seg_seg(a, b, c, d):
    """Distance between segments a-b and c-d in the plane, 0 when they cross."""
    def cross(o, p, q):
        return (p[0] - o[0]) * (q[1] - o[1]) - (p[1] - o[1]) * (q[0] - o[0])
    d1, d2, d3, d4 = cross(c, d, a), cross(c, d, b), cross(a, b, c), cross(a, b, d)
    if (d1 > 0) != (d2 > 0) and (d3 > 0) != (d4 > 0):
        return 0.0

    def point(p, s0, s1):
        dx, dy = s1[0] - s0[0], s1[1] - s0[1]
        l2 = dx * dx + dy * dy
        t = 0.0 if l2 == 0 else max(0.0, min(1.0, ((p[0] - s0[0]) * dx + (p[1] - s0[1]) * dy) / l2))
        return math.hypot(s0[0] + t * dx - p[0], s0[1] + t * dy - p[1])
    return min(point(a, c, d), point(b, c, d), point(c, a, b), point(d, a, b))


def poly_ring_distance(poly, ring):
    """Clearance between a convex piece and a structure footprint; 0 when they touch or overlap."""
    if any(_inside_ring(p, ring) for p in poly) or any(inside_convex(poly, q) for q in ring):
        return 0.0
    return min(_seg_seg(a, b, c, d) for a, b in zip(poly, poly[1:] + poly[:1])
               for c, d in zip(ring, ring[1:] + ring[:1]))


def inside_convex(poly, p, eps=1e-9):
    n = len(poly)
    return all((poly[(i + 1) % n][0] - poly[i][0]) * (p[1] - poly[i][1])
               - (poly[(i + 1) % n][1] - poly[i][1]) * (p[0] - poly[i][0]) >= -eps for i in range(n))


def structure_clearance(pieces, structures, origin, layers=None):
    """Smallest distance from each road's pieces to any structure footprint within CLEAR_REACH (0
    where they touch or overlap), and the touching (road, structure, layer) triples."""
    grid = Grid()
    for n, piece in enumerate(pieces):
        if layers is None or piece[0] in layers:
            grid.add(n, _bbox(piece[2]))
    ox, oy = origin
    best, touching = {}, set()
    for sid, ring, *_ in structures:
        ring = [(x - ox, y - oy) for x, y in ring]
        box = _bbox(ring)
        for n in grid.query((box[0] - CLEAR_REACH, box[1] - CLEAR_REACH, box[2] + CLEAR_REACH, box[3] + CLEAR_REACH)):
            layer, rid, poly, _ = pieces[n]
            other = _bbox(poly)
            gap = math.hypot(max(other[0] - box[2], box[0] - other[2], 0.0), max(other[1] - box[3], box[1] - other[3], 0.0))
            if gap > min(best.get(rid, CLEAR_REACH), CLEAR_REACH) or (gap > 0.0 and gap == best.get(rid)):
                continue                  # its bounding box is already farther than the nearest found
            d = poly_ring_distance(poly, ring)
            if d <= CLEAR_REACH:
                best[rid] = min(best.get(rid, math.inf), d)
                if d == 0.0:
                    touching.add((rid, sid, layer))
    return best, sorted(touching)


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
    """World-anchored layer materials: wet asphalt, darker glossier tyre tracks, dirty snow,
    trodden path. The curb uses the shared concrete, which is only assigned, never edited."""
    st = _street()
    return {
        "carriageway": _surface(st, bpy, "district_asphalt", (0.035, 0.05), (0.16, 0.32), 0.02, 0.35),
        "tracks": _surface(st, bpy, "district_tracks", (0.022, 0.03), (0.08, 0.16), 0.01, 0.9, 0.05),
        "curb": library["concrete"],
        "path": _surface(st, bpy, "district_path", (0.38, 0.30), (0.55, 0.70), 0.06, 0.6, 0.15),
        "snow": _surface(st, bpy, "district_snow", (0.62, 0.40), (0.80, 0.90), 0.08, 0.45, 0.2),
    }


def build_roads(ctx, data, widths, route=None, overrides=None):
    """Layer objects of the district roads in ctx["collection"] and, only along an explicit route,
    the one car keyed on every contract frame. Returns the road_mesh report. Without district
    data or widths nothing is created; a route over unknown, foot or broken roads raises."""
    spec = ctx["spec"]
    st, bpy = _street(), ctx["bpy"]
    p = st.settings(overrides, spec)          # car looks and speed: spec.continuity.street, else PARAMS
    street = ((spec.get("continuity") or {}).get("street") or {})
    height = street.get("curb", CURB_HEIGHT)
    result = road_mesh(data, widths or {}, curb_height=height, route=route, spec=spec, speed_kmh=p["speed_kmh"])
    report = result["report"]
    report["curb_height_source"] = "spec.continuity.street.curb" if "curb" in street else "04 default"
    layers = LAYERS + ("tracks",)
    if not any(result["layers"][layer]["faces"] for layer in layers):
        return report
    mats = road_materials(bpy, ctx["materials"])
    for layer in layers:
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
    if result["route"] is not None:
        _, opts = route_entries(route)
        frames, rows, info = drive(result["route"], spec, p["speed_kmh"], opts)
        keys = {"location": [(r["frame"], r["pose"]["origin"]) for r in rows],
                "rotation_euler": [(r["frame"], (0.0, -r["pose"]["pitch"], r["yaw"])) for r in rows],
                "props": {"route": json.dumps(info["roads"]), "route_m": info["length_m"],
                          "route_start_m": info["start_m"]}}
        for tag in st.WHEEL_NAMES:
            keys[tag] = [(r["frame"], r["wheels"][tag]) for r in rows]
        st._build_car(ctx, p, st._car_materials(bpy, p, ctx["materials"]), keys)
        report["route"].update(frames=info["frames"], speed_kmh=info["speed_kmh"], start_m=info["start_m"],
                               holds_from_frame=info["holds_from_frame"])
    return report
