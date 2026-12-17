"""01 · Site check of the city angles: district data, camera claims and 3D lines of sight.

    python units/01-layout/site.py DISTRICT.json                       # checked district
    python units/01-layout/site.py DISTRICT.json --camera 1 --kind terrace --support TR1 --eye 1.6
    python units/01-layout/site.py DISTRICT.json --origin 73 4 10.6 --target 25 -8 1.6
    python units/01-layout/site.py DISTRICT.json --origin 73 4 10.6 --target T2       # share of T2 in sight
    python units/01-layout/site.py DISTRICT.json --camera 1 --kind terrace --support TR1 --eye 1.6 \
        --target T2 --svg > build/01-layout/check.svg                  # plan and section diagram
    python units/01-layout/site.py --example                           # synthetic district

The input is the optional city input of the film, data = ctx.get("district"), a dict with
    structures [[id, [[x, y], ...], height_m | null, label, "measured" | "estimate" | "OSM" | "CTBUH"], ...]
    roads      [[id, type, [[x, y], ...]], ...]
    cameras    [[east, north, azimuth_deg, focus_px, horizon_px, tilt], ...]
in local metres: x east, y north, z up, ground at z=0. This is not the room frame of the shot
(x along the facade, y into the room) and nothing here converts between the two. Rings close
implicitly. Accepted values keep their source as given; nothing is filled in: no road, no height,
no floor level and no eye height is invented, a missing one leaves the answer unknown.

A structure is the prism ring x [0, height]. A label that names a terrace or platform marks a
platform whose top is a floor; a label that names a canopy or arch marks a raised slab whose
lower edge is known only when height is the optional pair [bottom, top]. Pure Python, double
precision, no Blender and no network; the CLI reads only the JSON file named on its command line
and writes to stdout.
"""
import argparse
import json
import math
import re
import sys
from collections import Counter
from pathlib import Path

FORMAT = "district/1"
SOURCES = ("measured", "estimate", "OSM", "CTBUH")
# Assumed positional uncertainty of each source in metres, (plan, height): a survey, a register of
# tall-building heights, an open map footprint with a height from levels, a rough estimate.
SIGMA = {"measured": (0.10, 0.10), "CTBUH": (1.0, 0.5), "OSM": (1.0, 3.0), "estimate": (3.0, 5.0)}
EPS = 1e-9                # relative tolerance of the predicates, times the size of the district
GRAZE = 1e3               # a contact longer than GRAZE tolerances slides along a face (graze)
STREET_REACH = 25.0       # a street angle needs a mapped path within this many metres
EYE_RANGE = (0.0, 3.0)    # eye above the terrace floor, metres: a standing person or a tripod
KINDS = ("street", "terrace")
ROLE_ROOTS = {"platform": ("terrace", "platform", "террас", "площадк"),
              "canopy": ("canopy", "arch", "навес", "арк", "козыр")}
CAMERA_FIELDS = ("east", "north", "azimuth", "focus_px", "horizon_px", "tilt")


class District(dict):
    """Result of normalize_district; the other functions accept it without checking it again."""


# --- values -------------------------------------------------------------------------------------

def _num(value):
    """The value as a finite float, or None: bools, strings, None, NaN and infinities are rejected."""
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return None
    try:
        value = float(value)
    except OverflowError:
        return None
    return value if math.isfinite(value) else None


def _what(value):
    if value is None:
        return "missing_value"
    if isinstance(value, float) and math.isnan(value):
        return "nan"
    if isinstance(value, float):
        return "not_finite"
    return "not_a_number"


def _show(value):
    text = repr(value)
    return text if len(text) <= 40 else text[:37] + "..."


def _problem(code, detail):
    return {"code": code, "detail": detail}


def _phi(x):
    """Standard normal distribution function: the chance that an error of one sigma per unit of x
    does not undo a margin of x sigmas."""
    return 0.5 * (1.0 + math.erf(x / math.sqrt(2.0)))


# --- plan geometry, always in a local frame around a point of the query --------------------------

def _signed(ring, x, y):
    """Distance from (x, y) to the boundary of the ring, positive inside. Every edge is used,
    the implicit closing edge from the last vertex to the first included."""
    inside, best = False, math.inf
    ax, ay = ring[-1]
    for bx, by in ring:
        ex, ey, wx, wy = bx - ax, by - ay, x - ax, y - ay
        ee = ex * ex + ey * ey
        s = (wx * ex + wy * ey) / ee if ee else 0.0
        s = 0.0 if s < 0.0 else 1.0 if s > 1.0 else s
        best = min(best, math.hypot(wx - s * ex, wy - s * ey))
        if (ay > y) != (by > y) and x < ax + (y - ay) * ex / ey:
            inside = not inside
        ax, ay = bx, by
    return best if inside else -best


def _point_segment(px, py, ax, ay, bx, by):
    ex, ey, wx, wy = bx - ax, by - ay, px - ax, py - ay
    ee = ex * ex + ey * ey
    s = (wx * ex + wy * ey) / ee if ee else 0.0
    s = 0.0 if s < 0.0 else 1.0 if s > 1.0 else s
    return math.hypot(wx - s * ex, wy - s * ey), s


def _gap(a, b, c, d):
    """Smallest distance between the plan segments ab and cd, zero when they cross."""
    def side(p, q, r):
        return (q[0] - p[0]) * (r[1] - p[1]) - (q[1] - p[1]) * (r[0] - p[0])
    s1, s2, s3, s4 = side(a, b, c), side(a, b, d), side(c, d, a), side(c, d, b)
    if s1 * s2 < 0 and s3 * s4 < 0:
        return 0.0
    return min(_point_segment(*a, *c, *d)[0], _point_segment(*b, *c, *d)[0],
               _point_segment(*c, *a, *b)[0], _point_segment(*d, *a, *b)[0])


# --- records ------------------------------------------------------------------------------------

def _vertices(raw, name):
    """Float pairs of a list of [x, y], or the problems found in it."""
    if not isinstance(raw, (list, tuple)):
        return None, [_problem(name, f"{name} is not a list of [x, y]")]
    points, problems = [], []
    for k, vertex in enumerate(raw):
        if not isinstance(vertex, (list, tuple)) or len(vertex) != 2:
            problems.append(_problem("vertex", f"vertex {k} is {_show(vertex)}, not [x, y]"))
            continue
        bad = [c for c in vertex if _num(c) is None]
        if bad:
            problems.append(_problem(_what(bad[0]), f"vertex {k} holds {_show(bad[0])}"))
            continue
        points.append((float(vertex[0]), float(vertex[1])))
    return (None if problems else points), problems


def _check_ring(raw):
    """(points, facts, problems, notes) of an implicitly closed ring, checked edge by edge."""
    points, problems = _vertices(raw, "ring")
    if problems:
        return None, None, problems, []
    n, notes = len(points), []
    if n < 3:
        return None, None, [_problem("too_few_vertices", f"{n} vertices, a ring needs at least 3")], notes
    ox, oy = points[0]
    local = [(x - ox, y - oy) for x, y in points]
    xs, ys = [p[0] for p in local], [p[1] for p in local]
    tol = EPS * math.hypot(max(xs) - min(xs), max(ys) - min(ys))
    edges = [(local[i], local[(i + 1) % n]) for i in range(n)]          # closing edge last
    closed = math.hypot(*local[-1]) <= tol
    if closed:
        problems.append(_problem("repeated_first_vertex", f"vertex {n - 1} repeats vertex 0; rings close implicitly"))
    for i, (a, b) in enumerate(edges):
        length = math.hypot(b[0] - a[0], b[1] - a[1])
        if length <= tol and not (closed and i == n - 1):
            problems.append(_problem("zero_edge", f"edge {i}-{(i + 1) % n} has zero length"))
        elif length < 0.01:
            notes.append(_problem("short_edge", f"edge {i}-{(i + 1) % n} is {length:.4f} m"))
    if problems:
        return None, None, problems, notes
    for i in range(n):
        a, b, c = local[i - 1], local[i], local[(i + 1) % n]
        ux, uy, vx, vy = b[0] - a[0], b[1] - a[1], c[0] - b[0], c[1] - b[1]
        if abs(ux * vy - uy * vx) <= EPS * math.hypot(ux, uy) * math.hypot(vx, vy):
            if ux * vx + uy * vy < 0:
                problems.append(_problem("spike", f"the ring turns back on itself at vertex {i}"))
            else:
                notes.append(_problem("collinear_vertex", f"vertex {i} lies on the line of its neighbours"))
    boxes = [(min(a[0], b[0]), min(a[1], b[1]), max(a[0], b[0]), max(a[1], b[1])) for a, b in edges]
    for i in range(n):
        for j in range(i + 2, n):
            if i == 0 and j == n - 1:
                continue
            p, q = boxes[i], boxes[j]
            if p[0] > q[2] + tol or q[0] > p[2] + tol or p[1] > q[3] + tol or q[1] > p[3] + tol:
                continue
            if _gap(*edges[i], *edges[j]) <= tol:
                problems.append(_problem("self_intersection", f"edges {i} and {j} cross or touch"))
    twice = sum(a[0] * b[1] - b[0] * a[1] for a, b in edges)
    perimeter = sum(math.hypot(b[0] - a[0], b[1] - a[1]) for a, b in edges)
    if abs(twice) <= 2 * tol * perimeter:
        problems.append(_problem("zero_area", "the ring encloses no area"))
    if problems:
        return None, None, problems, notes
    facts = {"area": abs(twice) / 2, "orientation": "ccw" if twice > 0 else "cw", "perimeter": perimeter,
             "bbox": [min(x for x, _ in points), min(y for _, y in points),
                      max(x for x, _ in points), max(y for _, y in points)]}
    return points, facts, problems, notes


def _check_height(raw, problems):
    """(bottom, top) above the ground with None for an unknown top; None after a problem."""
    if raw is None:
        return 0.0, None
    if isinstance(raw, (list, tuple)):
        if len(raw) == 2 and all(_num(v) is not None for v in raw) and 0 <= raw[0] < raw[1]:
            return float(raw[0]), float(raw[1])
        problems.append(_problem("height", "a height pair is [bottom, top] with 0 <= bottom < top"))
        return None
    value = _num(raw)
    if value is None:
        problems.append(_problem(_what(raw), f"height holds {_show(raw)}"))
        return None
    if value <= 0:
        problems.append(_problem("height", f"height {value:g} m is not positive"))
        return None
    return 0.0, value


def _role(label):
    words = re.findall(r"\w+", label.lower())
    found = sorted(role for role, roots in ROLE_ROOTS.items() if any(w.startswith(r) for w in words for r in roots))
    return (found[0] if len(found) == 1 else "building"), len(found) > 1


def _check_structure(record):
    if not isinstance(record, (list, tuple)) or len(record) != 5:
        return None, [_problem("record", "a structure is [id, [[x, y], ...], height_m | null, label, source]")], []
    ident, raw_ring, height, label, source = record
    problems = []
    if not isinstance(ident, str) or not ident.strip():
        problems.append(_problem("missing_value" if ident is None else "id", "id must be a non-empty string"))
    if not isinstance(label, str):
        problems.append(_problem("missing_value" if label is None else "label", "label must be a string"))
    if not isinstance(source, str) or source not in SOURCES:
        problems.append(_problem("missing_value" if source is None else "source",
                                 f"source {_show(source)} is not one of {', '.join(SOURCES)}"))
    span = _check_height(height, problems)
    _, facts, ring_problems, notes = _check_ring(raw_ring)
    problems += ring_problems
    if problems:
        return None, problems, notes
    role, ambiguous = _role(label)
    if ambiguous:
        notes.append(_problem("ambiguous_role", f"label {label!r} names more than one role; treated as a building"))
    bottom, top = span
    if role == "canopy" and not isinstance(height, (list, tuple)):
        bottom = None                                   # the lower edge of the slab is not given
    entry = {"id": ident, "ring": [list(v) for v in raw_ring],
             "height": list(height) if isinstance(height, (list, tuple)) else height,
             "label": label, "source": source, "role": role, "z": [bottom, top]}
    entry.update(facts)
    return entry, [], notes


def _check_road(record):
    if not isinstance(record, (list, tuple)) or len(record) != 3:
        return None, [_problem("record", "a road is [id, type, [[x, y], ...]]")], []
    ident, kind, raw = record
    problems = []
    if not isinstance(ident, str) or not ident.strip():
        problems.append(_problem("missing_value" if ident is None else "id", "id must be a non-empty string"))
    if not isinstance(kind, str) or not kind.strip():
        problems.append(_problem("missing_value" if kind is None else "type", "type must be a non-empty string"))
    points, line_problems = _vertices(raw, "line")
    problems += line_problems
    if points is not None and len(points) < 2:
        problems.append(_problem("too_few_vertices", "a road needs at least two points"))
    if problems:
        return None, problems, []
    ox, oy = points[0]
    local = [(x - ox, y - oy) for x, y in points]
    tol = EPS * max(math.hypot(x, y) for x, y in local)
    pieces = [math.hypot(b[0] - a[0], b[1] - a[1]) for a, b in zip(local, local[1:])]
    for i, length in enumerate(pieces):
        if length <= tol:
            problems.append(_problem("zero_edge", f"segment {i}-{i + 1} has zero length"))
    if problems:
        return None, problems, []
    return {"id": ident, "type": kind, "line": [list(v) for v in raw], "length": sum(pieces),
            "bbox": [min(x for x, _ in points), min(y for _, y in points),
                     max(x for x, _ in points), max(y for _, y in points)]}, [], []


def _check_camera(record):
    if not isinstance(record, (list, tuple)) or len(record) != 6:
        return None, [_problem("record", "a camera is [east, north, azimuth_deg, focus_px, horizon_px, tilt]")], []
    problems = [_problem(_what(v), f"{name} holds {_show(v)}") for name, v in zip(CAMERA_FIELDS, record) if _num(v) is None]
    if not problems and record[3] <= 0:
        problems.append(_problem("focus_px", "the focal length in pixels must be positive"))
    if problems:
        return None, problems, []
    entry = dict(zip(CAMERA_FIELDS, record))
    turn = math.radians(float(record[2]))
    entry["direction"] = [math.sin(turn), math.cos(turn)]       # azimuth clockwise from north
    return entry, [], []


def _rough_bbox(key, record):
    """Box of the finite vertices of a rejected record, so that a line near it stays unknown."""
    try:
        raw = record[1] if key == "structures" else record[2]
        points = [(float(v[0]), float(v[1])) for v in raw if isinstance(v, (list, tuple)) and len(v) == 2
                  and _num(v[0]) is not None and _num(v[1]) is not None]
    except (TypeError, IndexError, KeyError):
        return None
    if not points:
        return None
    return [min(x for x, _ in points), min(y for _, y in points), max(x for x, _ in points), max(y for _, y in points)]


def _record_id(record):
    if isinstance(record, (list, tuple)) and record and isinstance(record[0], str) and record[0].strip():
        return record[0]
    return None


def normalize_district(data):
    """Checked copy of the optional district input; safe for any value, None included.

    Returns a District dict: format, status ("absent", "invalid", "partial" or "ok"), present (which
    of the three lists were given), structures, roads and cameras that passed, rejected records with
    their problems, warnings, and extent, the plan diagonal that scales the tolerances. Accepted
    records keep their values, height and source as given; each gets its index in the input.
    """
    if isinstance(data, District):
        return data
    out = District(format=FORMAT, status="ok", present={"structures": False, "roads": False, "cameras": False},
                   structures=[], roads=[], cameras=[], rejected=[], warnings=[], extent=0.0)
    if data is None:
        out["status"] = "absent"
        return out
    if not isinstance(data, dict):
        out["status"] = "invalid"
        out["rejected"].append({"kind": "district", "index": None, "id": None, "bbox": None,
                                "errors": [_problem("district", "the district is a dict of structures, roads and cameras")]})
        return out
    for key in sorted((k for k in data if k not in ("structures", "roads", "cameras")), key=str):
        out["warnings"].append({"kind": "district", "index": None, "id": None, "code": "unknown_key",
                                "detail": f"key {str(key)!r} is ignored"})
    for key, check in (("structures", _check_structure), ("roads", _check_road), ("cameras", _check_camera)):
        kind, records = key[:-1], data.get(key)
        if records is None:
            out["warnings"].append({"kind": kind, "index": None, "id": None, "code": "missing",
                                    "detail": f"no {key}: answers that need them stay unknown"})
            continue
        if not isinstance(records, (list, tuple)):
            out["rejected"].append({"kind": key, "index": None, "id": None, "bbox": None,
                                    "errors": [_problem("list", f"{key} is not a list")]})
            continue
        out["present"][key] = True
        for index, record in enumerate(records):
            entry, problems, notes = check(record)
            ident = None if key == "cameras" else _record_id(record)
            out["warnings"] += [dict(kind=kind, index=index, id=ident, **note) for note in notes]
            if problems:
                out["rejected"].append({"kind": kind, "index": index, "id": ident, "errors": problems,
                                        "bbox": None if key == "cameras" else _rough_bbox(key, record)})
            else:
                entry["index"] = index
                out[key].append(entry)
    for key in ("structures", "roads"):
        kind = key[:-1]
        seen = Counter([e["id"] for e in out[key]] + [r["id"] for r in out["rejected"] if r["kind"] == kind and r["id"]])
        twice = {i for i, n in seen.items() if n > 1}
        for entry in [e for e in out[key] if e["id"] in twice]:
            out[key].remove(entry)
            out["rejected"].append({"kind": kind, "index": entry["index"], "id": entry["id"], "bbox": entry["bbox"], "errors": []})
        for r in out["rejected"]:
            if r["kind"] == kind and r["id"] in twice:
                r["errors"].append(_problem("duplicate_id", f"id {r['id']!r} is used by more than one {kind}"))
    order = {"district": 0, "structures": 1, "structure": 1, "roads": 2, "road": 2, "cameras": 3, "camera": 3}
    out["rejected"].sort(key=lambda r: (order[r["kind"]], -1 if r["index"] is None else r["index"]))
    out["status"] = "partial" if out["rejected"] else "ok"
    boxes = [s["bbox"] for s in out["structures"]] + [r["bbox"] for r in out["roads"]]
    if boxes:
        out["extent"] = math.hypot(max(b[2] for b in boxes) - min(b[0] for b in boxes),
                                   max(b[3] for b in boxes) - min(b[1] for b in boxes))
    return out


# --- line of sight ------------------------------------------------------------------------------

def _splits(ring, dx, dy, tol, tol_t):
    """Parameters t in [0, 1] where the plan projection t*(dx, dy) meets an edge of the ring."""
    ts = [0.0, 1.0]
    dd = dx * dx + dy * dy
    if dd > 0.0:
        dl = math.sqrt(dd)
        ax, ay = ring[-1]
        for bx, by in ring:
            ex, ey = bx - ax, by - ay
            el = math.hypot(ex, ey)
            den = dx * ey - dy * ex
            if abs(den) <= EPS * dl * el:                         # parallel to this edge
                if abs(dx * ay - dy * ax) <= tol * dl:            # and on its line
                    ts += [(px * dx + py * dy) / dd for px, py in ((ax, ay), (bx, by))]
            else:
                t, u = (ax * ey - ay * ex) / den, (ax * dy - ay * dx) / den
                if -tol / el <= u <= 1 + tol / el:
                    ts.append(t)
            ax, ay = bx, by
    ts = sorted(min(1.0, max(0.0, t)) for t in ts if -tol_t <= t <= 1 + tol_t)
    out = [0.0]
    for t in ts:
        if t - out[-1] > tol_t:
            out.append(t)
    out[-1] = 1.0
    return out


def _prism(s, a, d, length, tol):
    """Contacts of the segment a + t*d, t in [0, 1], with the prism of structure s.

    Returns None when the prism lies far from the segment, else a dict with the pieces
    [t_in, t_out, kind, depth_m, depth_sigma] (kind "solid" crosses the interior, "touch" only
    meets the boundary), the state of both ends (inside, on, outside) and the normalized
    clearance of the segment from the prism (sigmas of the source), ends on the prism excluded.
    """
    ax, ay, az = a
    dx, dy, dz = d
    bottom, top = s["z"]
    z0 = (0.0 if bottom is None else bottom) - az
    z1 = (math.inf if top is None else top) - az
    sx, sz = SIGMA[s["source"]]
    reach = 6 * max(sx, sz) + tol
    x0, y0, x1, y1 = s["bbox"]
    if (x0 - ax > max(0.0, dx) + reach or x1 - ax < min(0.0, dx) - reach or y0 - ay > max(0.0, dy) + reach
            or y1 - ay < min(0.0, dy) - reach or z0 > max(0.0, dz) + reach or z1 < min(0.0, dz) - reach):
        return None
    ring = [(float(x) - ax, float(y) - ay) for x, y in s["ring"]]
    tol_t = tol / length

    def depth(t):
        plan, z = _signed(ring, t * dx, t * dy), t * dz
        return min(plan, z - z0, z1 - z), min(plan / sx, (z - z0) / sz, (z1 - z) / sz)

    ts = _splits(ring, dx, dy, tol, tol_t)
    if dz:
        lo, hi = sorted(((z0 - tol) / dz, (z1 + tol) / dz))      # contact band, widened by tol
        lo0, hi0 = sorted((z0 / dz, z1 / dz))                    # the faces themselves
    elif z0 - tol <= 0.0 <= z1 + tol:
        lo = lo0 = -math.inf
        hi = hi0 = math.inf
    else:
        lo = lo0 = math.inf
        hi = hi0 = -math.inf
    raw = []
    for ta, tb in zip(ts, ts[1:]):
        t_in, t_out = max(ta, lo), min(tb, hi)
        mid = 0.5 * (ta + tb)
        if t_out < t_in or _signed(ring, mid * dx, mid * dy) < -tol:
            continue
        span = t_out - t_in
        probes = [t_in + f * span for f in (0.1, 0.3, 0.5, 0.7, 0.9)] if span > tol_t else [t_in + 0.5 * span]
        values = [depth(t) for t in probes]
        m, n = max(v[0] for v in values), max(v[1] for v in values)
        if m > tol:
            raw.append([max(ta, lo0), min(tb, hi0), "solid", m, n])
        elif m >= -tol:
            raw.append([t_in, t_out, "touch", m, n])
    for t in ts:
        if lo <= t <= hi and abs(_signed(ring, t * dx, t * dy)) <= tol:
            m, n = depth(t)
            if -tol <= m <= tol:
                raw.append([t, t, "touch", m, n])
    def merge(items):
        out = []
        for p in sorted(items, key=lambda p: (p[0], p[1])):
            if out and p[0] <= out[-1][1] + tol_t:
                last = out[-1]
                last[1], last[3], last[4] = max(last[1], p[1]), max(last[3], p[3]), max(last[4], p[4])
            else:
                out.append(p)
        return out

    solid = merge(p for p in raw if p[2] == "solid")
    touch = [p for p in merge(p for p in raw if p[2] == "touch")
             if not any(q[0] - tol_t <= p[0] and p[1] <= q[1] + tol_t for q in solid)]
    pieces = sorted(solid + touch, key=lambda p: (p[0], p[1]))
    states = []
    for t in (0.0, 1.0):
        m = depth(t)[0]
        states.append("inside" if m > tol else "on" if m >= -tol else "outside")
    own = {"origin": None, "target": None}
    if states[0] == "inside" and pieces and pieces[0][2] == "solid" and pieces[0][0] <= tol_t:
        own["origin"] = pieces.pop(0)
    if states[1] == "inside" and pieces and pieces[-1][2] == "solid" and pieces[-1][1] >= 1 - tol_t:
        own["target"] = pieces.pop()
    point = lambda p: p[2] == "touch" and p[1] - p[0] <= GRAZE * tol_t
    if states[0] == "on":                      # the surface the origin rests on: own floor, facade
        pieces = [p for p in pieces if not (point(p) and p[0] <= tol_t)]
    if states[1] == "on":
        pieces = [p for p in pieces if not (point(p) and p[1] >= 1 - tol_t)]
    clearance = None
    if "outside" == states[0] == states[1] and not any(p[2] == "solid" for p in pieces):
        dd = dx * dx + dy * dy
        probes = set(ts) | {k / 16 for k in range(17)}
        if dd:
            probes |= {min(1.0, max(0.0, (px * dx + py * dy) / dd)) for px, py in ring}
        if dz:
            probes |= {min(1.0, max(0.0, z / dz)) for z in (z0, z1) if math.isfinite(z)}
        clearance = math.inf
        for t in probes:
            plan, z = _signed(ring, t * dx, t * dy), t * dz
            out_z = max(0.0, z0 - z, z - z1)
            clearance = min(clearance, 0.0 if plan > 0 and out_z == 0 else math.hypot(max(0.0, -plan) / sx, out_z / sz))
    return {"pieces": pieces, "states": states, "own": own, "clearance": clearance, "z": (z0 + az, z1 + az), "ring": ring}


def _where(info, t, d, tol):
    """Name of the surface of a prism at parameter t: roof edge, lower edge, vertical edge, facade,
    roof, underside or interior."""
    ring, (z0, z1), tol = info["ring"], info["z"], 8 * tol
    x, y, z = t * d[0], t * d[1], info["az"] + t * d[2]
    plan = _signed(ring, x, y)
    corner = min(math.hypot(x - px, y - py) for px, py in ring) <= tol
    top, low = abs(z - z1) <= tol, abs(z - z0) <= tol and z0 > tol
    if abs(plan) <= tol:
        return "roof edge" if top else "lower edge" if low else "vertical edge" if corner else "facade"
    return "roof" if top else "underside" if low else "interior"


def _sight(district, a, b):
    """Line of sight between two points; see line_of_sight."""
    length = math.dist(a, b)
    result = {"origin": list(a), "target": list(b), "length": length, "verdict": "unknown", "visible": None,
              "distance": None, "id": None, "confidence": None, "code": "", "reason": "", "events": [],
              "possible": [], "rejected": [], "near": None}
    if not district["present"]["structures"]:
        result["code"], result["reason"] = "no_structures", "the district has no structure list"
        return result
    if length == 0.0:
        result["code"], result["reason"] = "same_point", "origin and target coincide"
        return result
    tol = EPS * max(length, district["extent"])
    d = tuple(q - p for p, q in zip(a, b))
    solid, possible, touch, clear = [], [], [], []
    for s in district["structures"]:
        info = _prism(s, a, d, length, tol)
        if info is None:
            continue
        info["az"] = a[2]
        definite = None not in s["z"]
        for t_in, t_out, kind, m, n in info["pieces"]:
            item = {"id": s["id"], "t0": t_in, "t1": t_out, "depth": m, "sigmas": n, "info": info}
            if kind == "solid":
                (solid if definite else possible).append(item)
            elif definite:
                touch.append(item)
        for end, piece in info["own"].items():
            if piece:
                t = piece[1] if end == "origin" else piece[0]
                result["events"].append({"event": "leaves own" if end == "origin" else "enters own", "id": s["id"],
                                         "distance": t * length, "where": _where(info, t, d, tol)})
        if info["clearance"] is not None:
            clear.append((info["clearance"], s["id"]))
    for r in district["rejected"]:
        if r["kind"] == "structure" and r["bbox"] and _crosses_box(a, b, r["bbox"], SIGMA["estimate"][0]):
            result["rejected"].append(r["id"] or f"#{r['index']}")
    result["rejected"].sort()
    key = lambda item: (item["t0"], item["id"])
    for group, names in ((solid, ("enter", "exit")), (possible, ("possible", "possible end"))):
        for item in sorted(group, key=key):
            for name, t in zip(names, (item["t0"], item["t1"])):
                result["events"].append({"event": name, "id": item["id"], "distance": t * length,
                                         "where": _where(item["info"], t, d, tol)})
    for item in sorted(touch, key=key):
        event = {"event": "touch", "id": item["id"], "distance": item["t0"] * length,
                 "where": _where(item["info"], item["t0"], d, tol)}
        if (item["t1"] - item["t0"]) * length > GRAZE * tol:      # slides along a face or a roof
            event.update(event="graze", until=item["t1"] * length,
                         where=_where(item["info"], 0.5 * (item["t0"] + item["t1"]), d, tol))
        result["events"].append(event)
    result["events"].sort(key=lambda e: (e["distance"], e["id"], e["event"]))
    result["possible"] = [{"id": i["id"], "distance": i["t0"] * length} for i in sorted(possible, key=key)]
    own = [e for e in result["events"] if e["event"] in ("leaves own", "enters own")]
    if solid:
        first = min(solid, key=key)
        result.update(verdict="blocked", visible=False, distance=first["t0"] * length, id=first["id"],
                      confidence=max(_phi(i["sigmas"]) for i in solid), code="blocked",
                      reason=f"enters {first['id']} through the {_where(first['info'], first['t0'], d, tol)} "
                             f"at {first['t0'] * length:.2f} m")
        earlier = [i for i in result["possible"] if i["distance"] < result["distance"]]
        if earlier:
            result["reason"] += f"; height of {earlier[0]['id']} at {earlier[0]['distance']:.2f} m is unknown"
    elif own:
        first = min(own, key=lambda e: (e["distance"], e["id"]))
        result.update(code="inside_structure", distance=first["distance"], id=first["id"],
                      reason=f"an end lies inside {first['id']}; the line crosses its {first['where']} at "
                             f"{first['distance']:.2f} m and no opening there is in the data")
    elif possible or result["rejected"]:
        result.update(code="possible_obstacle" if possible else "rejected_nearby")
        if possible:
            first = min(possible, key=key)
            result.update(distance=first["t0"] * length, id=first["id"],
                          reason=f"crosses {first['id']} at {first['t0'] * length:.2f} m, where its height or lower edge is unknown")
        else:
            result["reason"] = f"passes rejected structure {', '.join(result['rejected'])}"
    else:
        worst = min(clear) if clear else (math.inf, None)
        touched = sorted(touch, key=key)
        result.update(verdict="clear", visible=True, code="touch" if touched else "clear",
                      confidence=0.5 if touched else _phi(worst[0]) if math.isfinite(worst[0]) else 1.0)
        if touched:
            contact = next(e for e in result["events"] if e["event"] in ("touch", "graze"))
            result["reason"] = (f"{'slides along' if contact['event'] == 'graze' else 'touches'} the "
                                f"{contact['where']} of {contact['id']} at {contact['distance']:.2f} m")
        else:
            result["reason"] = "no structure in the way" + (
                f"; closest {worst[1]} at {worst[0]:.1f} sigma" if worst[1] is not None and worst[0] < 6 else "")
        if worst[1] is not None and math.isfinite(worst[0]):
            result["near"] = {"id": worst[1], "sigmas": worst[0]}
    return result


def _crosses_box(a, b, box, margin):
    """Whether the plan projection of segment ab meets box [x0, y0, x1, y1] grown by margin."""
    t0, t1 = 0.0, 1.0
    for p, q, lo, hi in ((a[0], b[0], box[0] - margin, box[2] + margin), (a[1], b[1], box[1] - margin, box[3] + margin)):
        step = q - p
        if step == 0.0:
            if not lo <= p <= hi:
                return False
            continue
        u, v = sorted(((lo - p) / step, (hi - p) / step))
        t0, t1 = max(t0, u), min(t1, v)
        if t0 > t1:
            return False
    return True


def _xyz(value, name):
    if isinstance(value, (list, tuple)) and len(value) == 3 and all(_num(c) is not None for c in value):
        return tuple(float(c) for c in value), None
    return None, f"{name} must be [x, y, z] in metres, got {_show(value)}"


def _facing(s, origin):
    """Sample points on the vertical faces of s that face the origin: three along each edge, four
    heights over the known span, with the index of their edge."""
    bottom, top = s["z"]
    ring = [(float(x), float(y)) for x, y in s["ring"]]
    sign = 1.0 if s["orientation"] == "ccw" else -1.0
    points = []
    for i, (a, b) in enumerate(zip(ring, ring[1:] + ring[:1])):
        ex, ey = b[0] - a[0], b[1] - a[1]
        for f in (0.25, 0.5, 0.75):
            px, py = a[0] + f * ex, a[1] + f * ey
            if sign * (ey * (origin[0] - px) - ex * (origin[1] - py)) > 0:     # outward normal side
                points += [((px, py, bottom + g * (top - bottom)), i) for g in (0.125, 0.375, 0.625, 0.875)]
    return points


def _embedded(district, s, point):
    """Id of another definite prism that holds the point inside it, or None."""
    x, y, z = point
    tol = EPS * district["extent"]
    for other in sorted(district["structures"], key=lambda o: o["id"]):
        bottom, top = other["z"]
        if other is s or bottom is None or top is None or not bottom < z < top:
            continue
        if _depth_at(other, (x, y)) > tol and min(z - bottom, top - z) > tol:
            return other["id"]
    return None


def _structure_sight(district, a, ident):
    """Visibility of the faces of one structure: share of its facing sample points in sight."""
    base = {"origin": list(a), "target": ident, "verdict": "unknown", "visible": None, "share": None, "distance": None,
            "id": None, "confidence": None, "code": "", "reason": "", "samples": {}, "by": {}, "points": []}
    s = next((x for x in district["structures"] if x["id"] == ident), None)
    if s is None:
        base["code"], base["reason"] = "no_target", f"target {ident} is not an accepted structure"
        return base
    if None in s["z"]:
        base["code"], base["reason"] = "target_height", f"target {ident} has no known height or lower edge"
        return base
    counts = {"facing": 0, "embedded": 0, "self_hidden": 0, "clear": 0, "hidden": 0, "unknown": 0}
    clear_conf, hidden_conf, nearest = [], [], {}
    for point, edge in _facing(s, a):
        counts["facing"] += 1
        holder = _embedded(district, s, point)
        if holder:
            counts["embedded"] += 1
            base["points"].append({"point": list(point), "edge": edge, "status": "embedded", "id": holder})
            continue
        r = _sight(district, a, point)
        status = {"clear": "clear", "blocked": "hidden"}.get(r["verdict"], "unknown")
        if status == "hidden" and r["id"] == ident:
            status = "self_hidden"
        counts[status] += 1
        base["points"].append({"point": list(point), "edge": edge, "status": status, "id": r["id"],
                               "distance": r["distance"], "confidence": r["confidence"]})
        if status == "clear":
            clear_conf.append(r["confidence"])
        elif status == "hidden":
            hidden_conf.append(r["confidence"])
            base["by"][r["id"]] = base["by"].get(r["id"], 0) + 1
            nearest[r["id"]] = min(nearest.get(r["id"], math.inf), r["distance"])
    base["samples"] = counts
    seen = counts["clear"] + counts["hidden"] + counts["unknown"]
    if not seen:
        base["code"], base["reason"] = "no_face", f"no free face of {ident} faces the origin"
        return base
    base["share"] = counts["clear"] / seen
    if base["by"]:
        main = min(base["by"], key=lambda i: (-base["by"][i], i))
        base["id"], base["distance"] = main, nearest[main]
    text = (f"{counts['clear']} of {seen} facing points of {ident} in sight"
            + (", hidden by " + ", ".join(f"{i} ({n})" for i, n in sorted(base["by"].items())) if base["by"] else "")
            + (f", {counts['unknown']} unknown" if counts["unknown"] else ""))
    if counts["clear"] == seen:
        base.update(verdict="clear", visible=True, code="clear", confidence=min(clear_conf))
    elif not counts["clear"]:
        base.update(verdict="blocked" if counts["hidden"] == seen else "unknown",
                    visible=False if counts["hidden"] == seen else None,
                    code="blocked" if counts["hidden"] == seen else "possible_obstacle",
                    confidence=min(hidden_conf) if counts["hidden"] == seen else None)
    else:
        base.update(verdict="partial", visible=True, code="partial",
                    confidence=min(max(clear_conf), max(hidden_conf)) if hidden_conf else max(clear_conf))
    base["reason"] = text
    return base


def line_of_sight(data, origin, target):
    """Visibility from origin [x, y, z] to target through the structure prisms, in 3D.

    target is a point [x, y, z] or the id of a structure. For a point: the interior of a prism
    blocks; its boundary only touches (a ray along a facade, over a roof edge or along the lower
    edge of an arch is clear, with confidence 0.5 on contact). The surface an end rests on (own
    floor, facade point) is no obstacle; the slab beyond it is, as its edge hides the near street
    from a terrace. The inside of a prism an end lies in is no obstacle up to its first exit, but
    without an opening in the data the answer stays unknown; a later re-entry, as into the far
    wing of a concave corpus, blocks.
    Returns verdict ("clear", "blocked" or "unknown"), visible, distance in metres from the origin
    to the first obstacle and its id, confidence 0...1 from the margin in sigmas of the sources,
    code and reason, and the entry, exit, touch and graze events in order. Unknown heights, an
    unknown lower edge and rejected records near the line give "unknown" unless a definite
    obstacle blocks anyway. For a structure: points on its faces that face the origin, minus
    those buried in another volume, are traced; verdict "clear", "partial", "blocked" or
    "unknown", share in sight, the main hiding obstacle and its nearest distance, per-point results.
    """
    district = normalize_district(data)
    a, problem = _xyz(origin, "origin")
    if isinstance(target, str) and not problem:
        return _structure_sight(district, a, target)
    b, other = _xyz(target, "target")
    if problem or other:
        return {"verdict": "unknown", "visible": None, "distance": None, "id": None, "confidence": None,
                "code": "bad_point", "reason": problem or other, "events": [], "possible": [], "rejected": [], "near": None}
    return _sight(district, a, b)


# --- camera claims ------------------------------------------------------------------------------

def _check(name, status, detail, confidence=None):
    return {"check": name, "status": status, "detail": detail, "confidence": confidence}


def _depth_at(s, point):
    """Signed plan distance of a point to the footprint of s, positive inside, in its own frame."""
    x, y = point
    return _signed([(float(px) - x, float(py) - y) for px, py in s["ring"]], 0.0, 0.0)


def _nearest_road(district, point):
    x, y = point
    best = None
    for road in district["roads"]:
        line = [(float(px) - x, float(py) - y) for px, py in road["line"]]
        for (ax, ay), (bx, by) in zip(line, line[1:]):
            dist, s = _point_segment(0.0, 0.0, ax, ay, bx, by)
            key = (dist, road["id"])
            if best is None or key < best[0]:
                best = (key, {"id": road["id"], "type": road["type"], "distance": dist,
                              "point": [x + ax + s * (bx - ax), y + ay + s * (by - ay)]})
    return best[1] if best else None


def _road_text(road):
    return f"nearest path {road['id']} ({road['type']}) at {road['distance']:.2f} m" if road else "no mapped path"


def _street_open(c):
    """The point stands outside every footprint that rises from the ground."""
    worst, over = math.inf, []
    for s, depth in c["depths"]:
        sx = SIGMA[s["source"]][0]
        if s["z"][0] is None or s["z"][0] > 0:
            if depth > 0:
                over.append(s["id"])                          # under a canopy or an arch
            continue
        if depth > sx:
            return _check("open_ground", "fail", f"inside the footprint of {s['id']} by {depth:.2f} m", _phi(depth / sx))
        if depth > -sx:
            return _check("open_ground", "unknown", f"on the facade line of {s['id']} ({depth:+.2f} m)")
        worst = min(worst, -depth / sx)
    if c["unsure"]:
        return _check("open_ground", "unknown", f"rejected structure {c['unsure'][0]} may stand here")
    detail = "outside every footprint" + (f", under {', '.join(sorted(over))}" if over else "")
    return _check("open_ground", "pass", detail, _phi(worst) if math.isfinite(worst) else 1.0)


def _street_path(c):
    road = c["road"]
    if not c["district"]["present"]["roads"] or not c["district"]["roads"]:
        return _check("mapped_path", "unknown", "the district has no road to name")
    if road["distance"] <= STREET_REACH:
        return _check("mapped_path", "pass", _road_text(road), 1.0)
    return _check("mapped_path", "unknown", f"{_road_text(road)}, beyond {STREET_REACH:g} m")


def _terrace_support_given(c):
    if c["support_id"] is None:
        return _check("support_given", "unknown", "a terrace angle needs support_id, the structure it stands on")
    return _check("support_given", "pass", f"support {c['support_id']}", 1.0)


def _terrace_support_found(c):
    if c["support_id"] is None:
        return _check("support_found", "unknown", "no support named")
    if c["support"] is not None:
        return _check("support_found", "pass", f"{c['support_id']}: {c['support']['label']}", 1.0)
    rejected = [r for r in c["district"]["rejected"] if r["kind"] == "structure" and r["id"] == c["support_id"]]
    if rejected:
        codes = ", ".join(sorted({e["code"] for r in rejected for e in r["errors"]}))
        return _check("support_found", "unknown", f"support {c['support_id']} was rejected: {codes}")
    return _check("support_found", "unknown", f"support {c['support_id']} is not in the district")


def _terrace_inside_support(c):
    """The camera point lies inside the contour of the support, by more than its plan sigma."""
    s = c["support"]
    if s is None:
        return _check("inside_support", "unknown", "no support to test")
    depth, sx = _depth_at(s, c["point"]), SIGMA[s["source"]][0]
    if depth < -sx:
        return _check("inside_support", "fail", f"{-depth:.2f} m outside the contour of {s['id']}; "
                      f"{_road_text(c['road'])}", _phi(-depth / sx))
    if depth <= sx:
        return _check("inside_support", "unknown", f"on the edge of {s['id']} ({depth:+.2f} m, sigma {sx:g} m)")
    return _check("inside_support", "pass", f"{depth:.2f} m inside {s['id']}", _phi(depth / sx))


def _terrace_on_structure(c):
    """Whatever the support, a terrace point must stand on some footprint, not on open ground."""
    best = None
    for s, depth in c["depths"]:
        if s["z"][0] != 0.0:
            continue
        sx = SIGMA[s["source"]][0]
        if depth > sx:
            return _check("on_structure", "pass", f"within the footprint of {s['id']}", 1.0)
        if depth > -sx:
            best = s
    if best is not None:
        return _check("on_structure", "unknown", f"on the edge of {best['id']}")
    if c["unsure"]:
        return _check("on_structure", "unknown", f"rejected structure {c['unsure'][0]} may stand here")
    return _check("on_structure", "fail", f"open ground; {_road_text(c['road'])}", 1.0)


def _terrace_free(c):
    """No other volume stands where the camera would stand on the terrace floor."""
    s = c["support"]
    if s is None or s["z"][1] is None:
        return _check("free_standing", "unknown", "the floor level is unknown")
    level, tol = s["z"][1], EPS * max(1.0, c["district"]["extent"])
    given = _num(c["eye"])
    eye = given if given is not None and 0 < given <= EYE_RANGE[1] else EYE_RANGE[1]
    found = None
    for other, depth in c["depths"]:
        if other is s:
            continue
        sx = SIGMA[other["source"]][0]
        bottom, top = other["z"]
        if depth <= -sx or (top is not None and top <= level + tol) or (bottom is not None and bottom >= level + eye):
            continue
        if top is None or bottom is None or depth <= sx:
            found = found or _check("free_standing", "unknown", f"{other['id']} may stand at the camera point")
            continue
        return _check("free_standing", "fail", f"inside {other['id']}, which rises to {top:g} m over the "
                      f"{level:g} m floor", _phi(depth / sx))
    return found or _check("free_standing", "pass", "no other volume at the camera point", 1.0)


def _terrace_eye(c):
    eye = c["eye"]
    if eye is None:
        return _check("eye_height", "unknown", "the eye height above the terrace floor is required")
    if _num(eye) is None:
        return _check("eye_height", "unknown", f"eye height {_show(eye)} is not a number")
    if not EYE_RANGE[0] < eye <= EYE_RANGE[1]:
        return _check("eye_height", "fail", f"eye {eye:g} m above the floor is no standing camera "
                      f"({EYE_RANGE[0]:g} < eye <= {EYE_RANGE[1]:g})", 1.0)
    return _check("eye_height", "pass", f"eye {eye:g} m above the floor", 1.0)


def _terrace_platform(c):
    s = c["support"]
    if s is None:
        return _check("platform", "unknown", "no support")
    if s["role"] != "platform":
        return _check("platform", "unknown", f"{s['id']} ({s['label']}) is a plain {s['role']} contour, "
                      "not a confirmed platform")
    return _check("platform", "pass", f"{s['id']} is a platform", 1.0)


def _terrace_level(c):
    s = c["support"]
    if s is None or s["z"][1] is None:
        return _check("floor_level", "unknown", "no floor level: the height of the support is unknown")
    return _check("floor_level", "pass", f"floor at {s['z'][1]:g} m", 1.0)


def _terrace_confirmed(c):
    s = c["support"]
    if s is None:
        return _check("confirmed", "unknown", "no support")
    if s["source"] != "measured":
        return _check("confirmed", "unknown", f"the floor of {s['id']} comes from {s['source']}, not a measurement")
    return _check("confirmed", "pass", "measured", 1.0)


STREET_CHECKS = (_street_open, _street_path)
# Order of the reasons; the verdict is fail if any check fails, else unknown if any is unknown.
TERRACE_CHECKS = (_terrace_support_given, _terrace_support_found, _terrace_inside_support, _terrace_on_structure,
                  _terrace_free, _terrace_eye, _terrace_platform, _terrace_level, _terrace_confirmed)


def _resolve_camera(district, camera):
    if isinstance(camera, int) and not isinstance(camera, bool):
        for entry in district["cameras"]:
            if entry["index"] == camera:
                return entry, None
        rejected = [r for r in district["rejected"] if r["kind"] == "camera" and r["index"] == camera]
        if rejected:
            return None, f"camera {camera} was rejected: " + ", ".join(e["code"] for e in rejected[0]["errors"])
        return None, f"camera {camera} is not in the district"
    entry, problems, _ = _check_camera(camera)
    if problems:
        return None, "camera: " + "; ".join(p["detail"] for p in problems)
    entry["index"] = None
    return entry, None


def _camera_sight(district, report, target):
    """Line of sight from the eye of a checked camera to a target point or structure id. Only an
    angle that passed has an eye level: the panorama of a claimed terrace is never traced."""
    level = report["support"]["level"] if report["kind"] == "terrace" and report["support"] else 0.0
    eye = report["eye"]
    if report["verdict"] != "pass" or _num(eye) is None or eye <= 0:
        why = (f"the {report['kind']} claim is {report['verdict']}, so its eye level is not established"
               if report["verdict"] != "pass" else "the eye height is required")
        return {"origin": None, "target": target, "verdict": "unknown", "visible": None, "distance": None, "id": None,
                "confidence": None, "code": "no_eye_level", "reason": why}
    origin = (report["point"][0], report["point"][1], level + eye)
    sight = line_of_sight(district, origin, target)
    if isinstance(target, str):
        s = next((x for x in district["structures"] if x["id"] == target), None)
        aim = None if s is None else ((s["bbox"][0] + s["bbox"][2]) / 2, (s["bbox"][1] + s["bbox"][3]) / 2)
    else:
        aim = (float(target[0]), float(target[1])) if _xyz(target, "target")[0] else None
    if aim is not None and (aim[0] - origin[0] or aim[1] - origin[1]):
        bearing = math.degrees(math.atan2(aim[0] - origin[0], aim[1] - origin[1])) % 360.0
        sight["bearing"] = bearing
        sight["off_axis"] = (bearing - float(report["azimuth"]) + 180.0) % 360.0 - 180.0
    return sight


def camera_report(data, camera, kind, support_id=None, *, eye=None, target=None):
    """Check what an angle may be called: kind "street" or "terrace".

    camera is an index into data["cameras"] or one camera record. A street angle passes when the
    point stands outside every footprint rising from the ground and a mapped path lies within
    STREET_REACH; the nearest path is named. A terrace angle needs support_id, a point inside the
    support contour by more than its plan sigma, no other volume at that point, the eye height
    above the floor (keyword eye, metres), a support labelled as a terrace or platform and its
    measured height as the floor level; a plain building contour, an unknown or estimated level
    or a missing eye height leave it unknown. A point outside the support, on the pavement or on
    the path, fails, whatever the panorama. Returns verdict ("pass", "fail" or "unknown"), code,
    reason, confidence, the individual checks, the nearest path, the support and the eye level.
    With target (a point or a structure id) and a known eye level the report adds the line of
    sight from the eye, with the bearing and its angle off the camera azimuth.
    """
    district = normalize_district(data)
    report = {"kind": kind, "camera": camera if isinstance(camera, int) else None, "support_id": support_id,
              "verdict": "unknown", "code": "", "reason": "", "confidence": None, "checks": [],
              "point": None, "azimuth": None, "nearest_road": None, "inside": [], "support": None, "eye": eye,
              "eye_z": None}
    entry, problem = _resolve_camera(district, camera)
    if kind not in KINDS or problem:
        report["code"] = "bad_kind" if kind not in KINDS else "bad_camera"
        report["reason"] = f"kind must be one of {', '.join(KINDS)}" if kind not in KINDS else problem
        return report
    point = (float(entry["east"]), float(entry["north"]))
    support = next((s for s in district["structures"] if s["id"] == support_id), None) if support_id is not None else None
    depths = [(s, _depth_at(s, point)) for s in district["structures"]]
    margin = SIGMA["estimate"][0]
    unsure = sorted(r["id"] or f"#{r['index']}" for r in district["rejected"] if r["kind"] == "structure" and r["bbox"]
                    and r["bbox"][0] - margin <= point[0] <= r["bbox"][2] + margin
                    and r["bbox"][1] - margin <= point[1] <= r["bbox"][3] + margin)
    context = {"district": district, "point": point, "support_id": support_id, "support": support, "eye": eye,
               "depths": depths, "road": _nearest_road(district, point), "unsure": unsure}
    checks = [check(context) for check in (STREET_CHECKS if kind == "street" else TERRACE_CHECKS)]
    failed = [c for c in checks if c["status"] == "fail"]
    unknown = [c for c in checks if c["status"] == "unknown"]
    first = (failed or unknown or [None])[0]
    report.update(point=list(point), azimuth=entry["azimuth"], nearest_road=context["road"], checks=checks,
                  inside=[{"id": s["id"], "depth": d} for s, d in sorted(depths, key=lambda p: p[0]["id"])
                          if d > -SIGMA[s["source"]][0]])
    if support is not None:
        report["support"] = {"id": support["id"], "role": support["role"], "level": support["z"][1],
                             "source": support["source"]}
        if support["z"][1] is not None and _num(eye) is not None:
            report["eye_z"] = support["z"][1] + eye
    if kind == "street" and _num(eye) is not None:
        report["eye_z"] = float(eye)
    if failed:
        report.update(verdict="fail", confidence=max(c["confidence"] or 0.0 for c in failed))
    elif unknown:
        report["verdict"] = "unknown"
    else:
        report.update(verdict="pass", confidence=min(c["confidence"] for c in checks))
    if first:
        report["code"], report["reason"] = first["check"], first["detail"]
    else:
        report["code"] = "pass"
        report["reason"] = "; ".join(c["detail"] for c in checks if c["check"] in ("mapped_path", "inside_support", "floor_level"))
    if target is not None:
        report["sight"] = _camera_sight(district, report, target)
    return report


# --- synthetic data and command line --------------------------------------------------------------

def example_district():
    """Synthetic district around an arbitrary local zero, metres; no real place or building.

    West: a block with an inner courtyard. Concave corpus A1 (open to the south) is closed by
    two bars A2 and A3 with 0.25 m slits beside its legs and a 4 m passage between them under the
    arch A4 (lower edge 4.5 m). East: stylobate P1 with towers T1 and T2, the measured roof terrace
    TR1 over its west half and the estimated terrace TR2 over its east half. A pavilion K1 has no
    height. Street R1, boulevard footpath R2 and courtyard path R3 run through the arch.
    """
    return {
        "structures": [
            ["A1", [[0, 0], [10, 0], [10, 30], [40, 30], [40, 0], [50, 0], [50, 40], [0, 40]], 21.0,
             "корпус А", "measured"],
            ["A2", [[10.25, 0], [23, 0], [23, 8], [10.25, 8]], 15.0, "корпус Б", "measured"],
            ["A3", [[27, 0], [39.75, 0], [39.75, 8], [27, 8]], 15.0, "корпус В", "OSM"],
            ["A4", [[23, 0], [27, 0], [27, 8], [23, 8]], [4.5, 15.0], "арка над проходом", "measured"],
            ["P1", [[70, 0], [130, 0], [130, 40], [70, 40]], 9.0, "стилобат", "measured"],
            ["T1", [[76, 8], [96, 8], [96, 28], [76, 28]], 72.0, "башня 1", "CTBUH"],
            ["T2", [[104, 12], [124, 12], [124, 32], [104, 32]], 64.0, "башня 2", "CTBUH"],
            ["TR1", [[70, 0], [100, 0], [100, 40], [70, 40]], 9.0, "терраса квартиры", "measured"],
            ["TR2", [[100, 0], [130, 0], [130, 40], [100, 40]], 9.0, "терраса", "estimate"],
            ["K1", [[150, -6], [154, -6], [154, -2], [150, -2]], None, "павильон", "OSM"],
        ],
        "roads": [
            ["R1", "street", [[-60, -20], [180, -20]]],
            ["R2", "footpath", [[-60, -8], [180, -8]]],
            ["R3", "footpath", [[25, -8], [25, 20]]],
        ],
        "cameras": [
            [100, -8, 0, 1500, 540, 0],       # 0: boulevard footpath in front of the stylobate
            [73, 4, 250, 1500, 540, -4],      # 1: roof terrace TR1 west of tower T1
            [25, 16, 180, 1500, 540, 0],      # 2: courtyard path, looking out through the arch
            [86, 18, 250, 1500, 540, 0],      # 3: inside the footprint of tower T1
            [115, 4, 250, 1500, 540, 0],      # 4: stylobate roof east of TR1, on the estimated TR2
        ],
    }


VERDICT_COLOURS = {"pass": "#2e8b57", "clear": "#2e8b57", "fail": "#c0392b", "blocked": "#c0392b",
                   "unknown": "#d68910", "partial": "#7d3c98"}
POINT_COLOURS = {"clear": "#2e8b57", "hidden": "#c0392b", "unknown": "#d68910", "embedded": "#aaaaaa",
                 "self_hidden": "#d5b8e0"}
SOURCE_DASH = {"measured": "", "CTBUH": "6 2", "OSM": "3 2", "estimate": "1 2"}


def _plan_spans(s, a, b):
    """Distances along ab, in plan, over which the segment lies above the footprint of s."""
    d = (b[0] - a[0], b[1] - a[1])
    length = math.dist(a, b)
    ring = [(float(x) - a[0], float(y) - a[1]) for x, y in s["ring"]]
    tol = EPS * max(length, 1.0)
    ts = _splits(ring, d[0], d[1], tol, tol / length)
    return [(ta * length, tb * length) for ta, tb in zip(ts, ts[1:])
            if _signed(ring, 0.5 * (ta + tb) * d[0], 0.5 * (ta + tb) * d[1]) > tol]


def svg(data, report=None, sight=None, width=960):
    """Plan of the district, the camera claim and the line of sight, and a section along a point
    sight: a review diagram in local metres, not a render. Returns SVG text."""
    district = normalize_district(data)
    xs, ys = [], []
    for s in district["structures"]:
        xs += [s["bbox"][0], s["bbox"][2]]
        ys += [s["bbox"][1], s["bbox"][3]]
    for r in district["roads"]:
        xs += [r["bbox"][0], r["bbox"][2]]
        ys += [r["bbox"][1], r["bbox"][3]]
    for c in district["cameras"]:
        xs.append(float(c["east"]))
        ys.append(float(c["north"]))
    ends = [] if not sight or not sight.get("origin") else [sight["origin"]] + ([sight["target"]] if isinstance(sight.get("target"), list) else [])
    for e in ends:
        xs.append(e[0])
        ys.append(e[1])
    if not xs:
        return f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="60"><text x="10" y="30">no geometry</text></svg>\n'
    pad = 0.06 * max(max(xs) - min(xs), max(ys) - min(ys), 1.0)
    x0, x1, y0, y1 = min(xs) - pad, max(xs) + pad, min(ys) - pad, max(ys) + pad
    k = (width - 20) / (x1 - x0)
    plan_h = (y1 - y0) * k
    px = lambda x: 10 + (x - x0) * k
    py = lambda y: 40 + (y1 - y) * k
    path = lambda pts: " ".join(f"{px(float(x)):.1f},{py(float(y)):.1f}" for x, y in pts)
    tall = max([s["z"][1] for s in district["structures"] if s["z"][1] is not None] or [1.0])
    out = [f'<rect width="100%" height="100%" fill="#fbfaf7"/>',
           f'<text x="10" y="22" font-size="14">district {district["status"]}: {len(district["structures"])} structures, '
           f'{len(district["roads"])} roads, {len(district["cameras"])} cameras, {len(district["rejected"])} rejected; '
           f'local metres, north up; a diagram, not a render</text>']
    for r in district["roads"]:
        wide = r["type"] == "street"
        out.append(f'<polyline points="{path(r["line"])}" fill="none" stroke="{"#b9b2a6" if wide else "#c9a66b"}" '
                   f'stroke-width="{6 if wide else 2}"{_dash("" if wide else "5 3")}/>')
    order = lambda s: (s["role"] == "canopy", s["z"][1] is None, s["z"][1] or 0.0, s["role"] == "platform", s["id"])
    labels = []
    for s in sorted(district["structures"], key=order):
        top = s["z"][1]
        grey = 225 - int(150 * min(1.0, (top or 0) / tall))
        fill = ("none" if s["role"] == "canopy" else "#a9d3a0" if s["role"] == "platform" else
                "#f2c9c9" if top is None else f"rgb({grey},{grey},{grey + 6})")
        dash = SOURCE_DASH[s["source"]] or ("4 3" if s["role"] == "canopy" else "")
        out.append(f'<polygon points="{path(s["ring"])}" fill="{fill}" fill-opacity="{0.55 if s["role"] == "platform" else 1}" '
                   f'stroke="#333" stroke-width="1"{_dash(dash)}/>')
        h = "?" if top is None else f"{top:g}"
        if s["role"] == "platform":
            labels.append(f'<text x="{px(s["bbox"][0]) + 3:.1f}" y="{py(s["bbox"][3]) + 11:.1f}" font-size="10" '
                          f'fill="#1d5e1d">{s["id"]} {h}</text>')
        else:
            cx, cy = (s["bbox"][0] + s["bbox"][2]) / 2, (s["bbox"][1] + s["bbox"][3]) / 2
            labels.append(f'<text x="{px(cx):.1f}" y="{py(cy):.1f}" font-size="10" text-anchor="middle">{s["id"]} {h}</text>')
    out += labels
    for c in district["cameras"]:
        cx, cy = float(c["east"]), float(c["north"])
        dx, dy = c["direction"]
        out.append(f'<circle cx="{px(cx):.1f}" cy="{py(cy):.1f}" r="3" fill="#222"/>'
                   f'<line x1="{px(cx):.1f}" y1="{py(cy):.1f}" x2="{px(cx) + 22 * dx:.1f}" y2="{py(cy) - 22 * dy:.1f}" stroke="#222"/>'
                   f'<text x="{px(cx) + 5:.1f}" y="{py(cy) + 12:.1f}" font-size="10">{c["index"]}</text>')
    lines = []
    if report and report.get("point"):
        colour = VERDICT_COLOURS.get(report["verdict"], "#555")
        cx, cy = report["point"]
        support = next((s for s in district["structures"] if s["id"] == report.get("support_id")), None)
        if support:
            out.append(f'<polygon points="{path(support["ring"])}" fill="none" stroke="#1f5fbf" stroke-width="3"/>')
        if report.get("nearest_road"):
            rx, ry = report["nearest_road"]["point"]
            out.append(f'<line x1="{px(cx):.1f}" y1="{py(cy):.1f}" x2="{px(rx):.1f}" y2="{py(ry):.1f}" stroke="#c9a66b" stroke-width="1.5"/>')
        out.append(f'<circle cx="{px(cx):.1f}" cy="{py(cy):.1f}" r="7" fill="none" stroke="{colour}" stroke-width="3"/>')
        lines.append((colour, f'{report["kind"]} angle, camera {report["camera"]}: {report["verdict"]} ({report["code"]}) {report["reason"]}'))
    section = None
    if sight:
        colour = VERDICT_COLOURS.get(sight["verdict"], "#555")
        a = sight.get("origin") or (report or {}).get("point")
        if not sight.get("origin"):
            pass
        elif isinstance(sight.get("target"), list):
            b = sight["target"]
            out.append(f'<line x1="{px(a[0]):.1f}" y1="{py(a[1]):.1f}" x2="{px(b[0]):.1f}" y2="{py(b[1]):.1f}" stroke="{colour}" stroke-width="2"/>')
            for e in sight["events"]:
                t = e["distance"] / sight["length"]
                ex, ey = a[0] + t * (b[0] - a[0]), a[1] + t * (b[1] - a[1])
                out.append(f'<circle cx="{px(ex):.1f}" cy="{py(ey):.1f}" r="3" fill="{"#c0392b" if e["event"] == "enter" else "#fff"}" stroke="#000"/>')
            section = (a, b)
        else:
            for p in sight.get("points", []):
                (qx, qy, _), status = p["point"], p["status"]
                out.append(f'<line x1="{px(a[0]):.1f}" y1="{py(a[1]):.1f}" x2="{px(qx):.1f}" y2="{py(qy):.1f}" '
                           f'stroke="{POINT_COLOURS[status]}" stroke-opacity="0.35"/>')
        conf = "" if sight["confidence"] is None else f', confidence {sight["confidence"]:.2f}'
        lines.append((colour, f'sight to {sight["target"]}: {sight["verdict"]}{conf}; {sight["reason"]}'))
    height = int(40 + plan_h + 10)
    for i, (colour, text) in enumerate(lines):
        out.append(f'<text x="10" y="{height + 16 + 18 * i}" font-size="13" fill="{colour}">{_escape(text)}</text>')
    height += 18 * len(lines) + 10
    if section:
        a, b = section
        length = math.dist(a, b)
        crossed = sorted(((s, span) for s in district["structures"] for span in _plan_spans(s, a, b)),
                         key=lambda item: (item[1], item[0]["id"]))
        names = {}
        for s, span in crossed:
            names.setdefault((span, tuple(s["z"])), []).append(s["id"])
        top = max([a[2], b[2]] + [s["z"][1] or 0 for s, _ in crossed]) * 1.15 + 1
        sh, sk = 220, (width - 20) / length
        sx = lambda dist: 10 + dist * sk
        sz = lambda z: height + 10 + sh * (1 - z / top)
        out.append(f'<rect x="10" y="{height + 10}" width="{width - 20}" height="{sh}" fill="#eef3fb" stroke="#999"/>')
        for s, (u0, u1) in crossed:
            bottom, roof = s["z"]
            lo, hi = (0.0 if bottom is None else bottom), (top if roof is None else roof)
            unknown = bottom is None or roof is None
            out.append(f'<rect x="{sx(u0):.1f}" y="{sz(hi):.1f}" width="{max(1.0, (u1 - u0) * sk):.1f}" height="{sz(lo) - sz(hi):.1f}" '
                       f'fill="{"#f2c9c9" if unknown else "#9a9a9a"}" fill-opacity="0.8" stroke="#333"'
                       f'{_dash("4 3" if unknown else "")}/>')
            group = names.pop(((u0, u1), tuple(s["z"])), None)
            if group:
                out.append(f'<text x="{sx((u0 + u1) / 2):.1f}" y="{sz(hi) - 3:.1f}" font-size="10" '
                           f'text-anchor="middle">{"/".join(group)}</text>')
        out.append(f'<line x1="{sx(0):.1f}" y1="{sz(a[2]):.1f}" x2="{sx(length):.1f}" y2="{sz(b[2]):.1f}" '
                   f'stroke="{VERDICT_COLOURS.get(sight["verdict"], "#555")}" stroke-width="2"/>'
                   f'<text x="12" y="{height + 24}" font-size="11">section along the sight, {length:.1f} m, z up to {top:.0f} m</text>')
        height += sh + 20
    return (f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" font-family="sans-serif">'
            + "".join(out) + "</svg>\n")


def _dash(pattern):
    return f' stroke-dasharray="{pattern}"' if pattern else ""


def _escape(text):
    return str(text).replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")


def _clean(value):
    """JSON-safe copy: infinities become None, tuples lists."""
    if isinstance(value, dict):
        return {k: _clean(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_clean(v) for v in value]
    if isinstance(value, float) and not math.isfinite(value):
        return None
    return value


def _target_arg(values, parser):
    if values is None:
        return None
    if len(values) == 1:
        return values[0]
    try:
        if len(values) == 3:
            return [float(v) for v in values]
    except ValueError:
        pass
    parser.error("--target is X Y Z or one structure id")


def main(argv=None):
    parser = argparse.ArgumentParser(description="Check district data, camera claims and lines of sight. "
                                     "Reads only the JSON file named here and writes to stdout.")
    parser.add_argument("district", nargs="?", help="district JSON file")
    parser.add_argument("--example", action="store_true", help="print the synthetic district and stop")
    parser.add_argument("--camera", type=int, help="index into the cameras of the district")
    parser.add_argument("--kind", choices=KINDS, help="what the angle claims to be")
    parser.add_argument("--support", help="id of the structure a terrace angle stands on")
    parser.add_argument("--eye", type=float, help="eye height above the terrace floor or the ground, metres")
    parser.add_argument("--origin", type=float, nargs=3, metavar=("X", "Y", "Z"), help="start of a line of sight")
    parser.add_argument("--target", nargs="+", metavar="T", help="X Y Z or a structure id, from --origin or the camera eye")
    parser.add_argument("--svg", action="store_true", help="write a plan and section diagram instead of JSON")
    args = parser.parse_args(argv)
    if args.example:
        print(json.dumps(example_district(), ensure_ascii=False, indent=1))
        return 0
    if not args.district:
        parser.error("name a district JSON file or use --example")
    if (args.camera is None) != (args.kind is None):
        parser.error("--camera and --kind go together")
    target = _target_arg(args.target, parser)
    if args.origin is not None and target is None:
        parser.error("--origin needs --target")
    try:
        data = json.loads(Path(args.district).read_text(encoding="utf8"))
    except (OSError, ValueError) as error:
        print(json.dumps({"error": f"cannot read {args.district}: {error}"}, ensure_ascii=False))
        return 1
    district = normalize_district(data)
    out = {"district": district}
    if args.kind:
        out["camera"] = camera_report(district, args.camera, args.kind, args.support, eye=args.eye,
                                      target=None if args.origin is not None else target)
    if target is not None and (args.origin is not None or not args.kind):
        if args.origin is None:
            parser.error("--target needs --origin or --camera with --kind")
        out["sight"] = line_of_sight(district, args.origin, target)
    if args.svg:
        sight = out.get("sight") or out.get("camera", {}).get("sight")
        print(svg(district, out.get("camera"), sight), end="")
        return 0
    print(json.dumps(_clean(out), ensure_ascii=False, indent=1, allow_nan=False))
    return 0


if __name__ == "__main__":
    sys.exit(main())
