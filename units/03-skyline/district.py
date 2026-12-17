"""03 · District: buildings on their own footprints for the two city views (round 5).

    mesh_district(data, view=None, facade=None)        plain Python, no bpy
    build_district(ctx, data, view=None, facade=None)  one collection, shared materials

build(ctx) in build.py takes this path when ctx.get("district") holds data; without it the
procedural reflection city of rounds 1-4 is built exactly as before.

Input, every key optional:
    data["structures"] = [[id, [[x, y], ...], height_m | None, label, source], ...]
    data["roads"]      = [[id, kind, [[x, y], ...]], ...]
    data["cameras"]    = [[east, north, azimuth_deg, focal_px, horizon_px, tilt_deg], ...]
A ring closes implicitly, either orientation. source is "measured", "estimate", "OSM" or "CTBUH".

City frame: local, x east, y north, z up, metres. It is never mixed with the room axes. The output
is relative to an integer origin near the middle of the data (returned as "origin"), so float32
storage in Blender keeps every corner far inside 1 mm.

Body. Rings are put on a 0.1 mm grid; corners and T-contacts of different rings closer than
0.5 mm merge. All rings are noded by iterated snap rounding (checked exactly; exact rational
overlay as the fallback) and every face of the overlay takes the highest structure covering it.
Walls stand only where the height changes, from the lower to the higher side, split at every
height that meets at their vertical edges; roofs are ear-clipped per owner region with holes and
flipped to the constrained Delaunay triangulation; a bottom below grade closes the body. No face
is duplicated or hidden inside the body: no double roof, no coplanar overlap, no T-junction.
Heights are used as given; no floors are added to the body.

Facade detail only with explicit parameters (facade=...): glass rows on the facade coordinates of
every footprint edge, as one flush ribbon per floor (bands; mullions drawn by the 03_bay map) or
set back with reveals, mullions and belts (relief). It only cuts into the body. The level is
chosen once per building from the nearest point of the drive (view["path"] or view["road"]).

Measured facades: the corners of walls that a photo camera shows whole and unhidden carry
homogeneous (a, b, w); the material divides per sample and clips behind the optical plane.
Walls the photos do not show stay unknown; nothing is copied around a building. Nothing here
animates, reads the frame or the stage, downloads or opens files.
"""
import math
from collections import Counter
from fractions import Fraction
from functools import cmp_to_key

QDEN = 10_000            # plan grid: 1 / QDEN m = 0.1 mm
Q = 1.0 / QDEN
SNAP = 5                 # grid units (0.5 mm): shared corners and T-contacts closer than this merge
CELL = 100_000           # grid units (10 m): buckets for candidate segment pairs
EDGE_CELL = 40_000       # grid units (4 m): buckets for corner-to-edge snapping
BELOW = 1.0              # walls and bottom reach this far below the ground line (m)
DEFAULT_HEIGHT = 12.0    # used when a record has no usable height (reported)
MAX_HEIGHT = 1000.0
MIN_AREA = 0.01          # m2; smaller rings are skipped (reported)
SOURCES = ("measured", "CTBUH", "OSM", "estimate")   # rank for equal heights on an overlap
OUTSIDE = -1
LIBRARY = {"wall": "concrete", "roof": "concrete", "frame": "aluminum", "belt": "stone"}

# Facade detail is built only when facade=... is passed explicitly; these are its defaults.
FACADE = dict(bay=1.5,       # target pitch of one pane plus one mullion along the facade (m)
              floor=3.6,     # floor height from the ground line z=0 (m)
              mullion=0.08,  # thin frame between panes (m)
              sill=0.9,      # solid band under the glass of every floor (m)
              head=0.4,      # solid band over the glass (m)
              recess=0.15,   # glass set back into the wall at the relief level (m); reveals join it
              pier=0.8,      # solid wall kept at each corner of a ring edge (m)
              parapet=1.0,   # solid band under the roof line (m)
              base=1,        # lowest floors kept solid
              belt=0,        # every n-th floor is a solid belt instead of glass (0: none)
              labels=None,   # only structures with these labels get the facade (None: all)
              lod=None)      # force "body", "bands" or "relief"; None: chosen once for the drive
LODS = ("body", "bands", "relief")
MIN_PANE, MIN_MULLION, MIN_GAP, EDGE_MARGIN = 0.3, 0.02, 0.1, 0.05
RELIEF_PX = 1.5               # recess or mullion at least this many px at the nearest point: relief
FOCAL_PX = 1920 * 32 / 36     # the contract lens (32 mm on 36 mm) on a 1920 px frame
TRI_BUDGET = 2_000_000        # estimated before any mesh; farthest relief buildings fall back to bands

# Photo cameras of measured facades: [east, north, azimuth_deg, focal_px, horizon_px, tilt_deg].
# azimuth: clockwise from north (+y) towards east (+x); horizon_px: row of the horizon below the
# principal point (image centre), so the pitch is atan(horizon_px / focal_px), up when positive;
# tilt: roll about the optical axis, counter-clockwise seen from behind the camera.
EYE_Z = 1.6                   # camera height above the ground line when the record has none (m)
W_NEAR = 0.1                  # optical plane clearance (m): samples nearer than this are behind it
DEFAULT_FOV = 60.0            # horizontal field (deg, 4:3) assumed when view["image_px"] is absent
SAMPLE_STEP = 3.0             # visibility samples on a wall about every 3 m, at least 2 x 2


class DistrictError(RuntimeError):
    pass


# ------------------------------------------------------------------ exact plan predicates
def _orient(a, b, c):
    return (b[0] - a[0]) * (c[1] - a[1]) - (b[1] - a[1]) * (c[0] - a[0])


def _n(v):
    """Exact coordinate: a Fraction with denominator one becomes an int (equal value and hash)."""
    if isinstance(v, Fraction) and v.denominator == 1:
        return v.numerator
    return v


def _on_open(a, b, p):
    """p, collinear with a-b, lies strictly between a and b."""
    return ((p[0] - a[0]) * (b[0] - a[0]) + (p[1] - a[1]) * (b[1] - a[1]) > 0 and
            (p[0] - b[0]) * (a[0] - b[0]) + (p[1] - b[1]) * (a[1] - b[1]) > 0)


def _area2(ring):
    n = len(ring)
    return sum(ring[i][0] * ring[(i + 1) % n][1] - ring[(i + 1) % n][0] * ring[i][1] for i in range(n))


def _inside(ring, px, py):
    """Even-odd test, exact; the point is never on the ring (overlay face sample points)."""
    c = False
    n = len(ring)
    for i in range(n):
        x1, y1 = ring[i]
        x2, y2 = ring[(i + 1) % n]
        if (y1 > py) != (y2 > py):
            lhs = (x1 - px) * (y2 - y1) + (py - y1) * (x2 - x1)      # (x_edge - px) * (y2 - y1)
            if lhs != 0 and (lhs > 0) == (y2 > y1):
                c = not c
    return c


def _cells_along(a, b, cell):
    """Every bucket the segment a-b passes, conservatively (3 x 3 around samples every half cell)."""
    dx, dy = b[0] - a[0], b[1] - a[1]
    steps = int(max(abs(dx), abs(dy)) // (cell // 2)) + 1
    out = set()
    for k in range(steps + 1):
        cx, cy = int((a[0] + dx * k / steps) // cell), int((a[1] + dy * k / steps) // cell)
        for gx in (cx - 1, cx, cx + 1):
            for gy in (cy - 1, cy, cy + 1):
                out.add((gx, gy))
    return out


# ------------------------------------------------------------------ input
def _num(v):
    if isinstance(v, bool):
        return None
    try:
        f = float(v)
    except (TypeError, ValueError):
        return None
    return f if math.isfinite(f) else None


def _records(data, report, skipped):
    structures = data.get("structures") if isinstance(data, dict) else None
    out, seen = [], Counter()
    for k, rec in enumerate(structures or ()):
        if not isinstance(rec, (list, tuple)) or len(rec) < 2:
            report.append("skip record %d: expected [id, ring, height, label, source]" % k)
            skipped.append("#%d" % k)
            continue
        sid = "#%d" % k if rec[0] is None else str(rec[0])
        pts = []
        for p in rec[1] if isinstance(rec[1], (list, tuple)) else ():
            x = _num(p[0]) if isinstance(p, (list, tuple)) and len(p) >= 2 else None
            y = _num(p[1]) if x is not None else None
            if y is None:
                pts = None
                break
            pts.append((x, y))
        if not pts or len(pts) < 3:
            report.append("skip %s: the ring needs three finite [x, y] points" % sid)
            skipped.append(sid)
            continue
        h = _num(rec[2]) if len(rec) > 2 else None
        if h is None or h <= 0:
            h, how = DEFAULT_HEIGHT, "default"
        elif h > MAX_HEIGHT:
            h, how = MAX_HEIGHT, "clamped"
        else:
            how = "data"
        label = "" if len(rec) < 4 or rec[3] is None else str(rec[3])
        source = "estimate" if len(rec) < 5 or rec[4] is None else str(rec[4])
        seen[sid] += 1
        out.append(dict(index=k, id=sid, pts=pts, height=h, height_from=how, label=label, source=source))
    for sid, count in sorted(seen.items()):
        if count > 1:
            report.append("id %s is used by %d records; faces keep the record index" % (sid, count))
    defaults = sum(1 for r in out if r["height_from"] == "default")
    if defaults:
        report.append("%d structures without a usable height take %.1f m" % (defaults, DEFAULT_HEIGHT))
    return out


def _origin(recs, view):
    given = (view or {}).get("origin")
    if given is not None:
        o = [_num(v) for v in list(given)[:2]]
        if len(o) == 2 and None not in o:
            return o[0], o[1]
    if not recs:
        return 0.0, 0.0
    xs = [p[0] for r in recs for p in r["pts"]]
    ys = [p[1] for r in recs for p in r["pts"]]
    return float(math.floor((min(xs) + max(xs)) / 2 + 0.5)), float(math.floor((min(ys) + max(ys)) / 2 + 0.5))


def _quantize(pts, origin):
    ox, oy = origin
    return [(int(round((x - ox) * QDEN)), int(round((y - oy) * QDEN))) for x, y in pts]


def _clean(ring):
    """Drop repeated corners, the explicit closing corner and zero-width spikes."""
    out = []
    for p in ring:
        if not out or out[-1] != p:
            out.append(p)
    while len(out) > 1 and out[-1] == out[0]:
        out.pop()
    changed = True
    while changed and len(out) >= 3:
        changed = False
        n = len(out)
        for i in range(n):
            a, b, c = out[i - 1], out[i], out[(i + 1) % n]
            if a == b or a == c or (_orient(a, b, c) == 0 and
                                    (b[0] - a[0]) * (c[0] - b[0]) + (b[1] - a[1]) * (c[1] - b[1]) < 0):
                del out[i]
                changed = True
                break
    return out if len(out) >= 3 else []


def _snap_corners(rings):
    """Corners closer than SNAP merge to the first of them in coordinate order (order free)."""
    reps, grid, moved = {}, {}, 0
    for p in sorted({p for r in rings for p in r}):
        cx, cy = p[0] // SNAP, p[1] // SNAP
        best = None
        for gx in (cx - 1, cx, cx + 1):
            for gy in (cy - 1, cy, cy + 1):
                for q in grid.get((gx, gy), ()):
                    d2 = (p[0] - q[0]) ** 2 + (p[1] - q[1]) ** 2
                    if d2 <= SNAP * SNAP and (best is None or (d2, q) < best):
                        best = (d2, q)
        if best is None:
            grid.setdefault((cx, cy), []).append(p)
            reps[p] = p
        else:
            reps[p] = best[1]
            moved += 1
    return [[reps[p] for p in r] for r in rings], moved


def _snap_contacts(rings):
    """A corner closer than SNAP to another edge becomes a corner of that edge (T-contact)."""
    grid = {}
    for p in sorted({p for r in rings for p in r}):
        grid.setdefault((p[0] // EDGE_CELL, p[1] // EDGE_CELL), []).append(p)
    out, inserted = [], 0
    for r in rings:
        new = []
        for i, a in enumerate(r):
            b = r[(i + 1) % len(r)]
            new.append(a)
            dx, dy = b[0] - a[0], b[1] - a[1]
            length2 = dx * dx + dy * dy
            found = set()
            for cell in _cells_along(a, b, EDGE_CELL):
                for p in grid.get(cell, ()):
                    if p == a or p == b:
                        continue
                    t = (p[0] - a[0]) * dx + (p[1] - a[1]) * dy
                    if 0 < t < length2:
                        cr = (p[0] - a[0]) * dy - (p[1] - a[1]) * dx
                        if cr * cr <= SNAP * SNAP * length2:
                            found.add((t, p))
            for _, p in sorted(found):
                new.append(p)
                inserted += 1
        out.append(new)
    return out, inserted


def _simple(ring):
    """No two edges of the ring meet except consecutive ones at their common corner (exact)."""
    segs = [(ring[i], ring[(i + 1) % len(ring)]) for i in range(len(ring))]
    n = len(segs)
    for i, j in _pairs([(a, b) if a < b else (b, a) for a, b in segs]):
        if j - i in (1, n - 1):
            a, b = segs[i]
            c, d = segs[j]
            if _orient(a, b, c) == 0 and _orient(a, b, d) == 0 and _crossing(segs[i], segs[j]):
                return False                       # consecutive edges folding back on each other
            continue
        if _crossing(segs[i], segs[j]) or set(segs[i]) & set(segs[j]):
            return False
    return True


def _rings(recs, origin, report, skipped):
    """Grid rings, snapped and counter-clockwise; records that do not survive are reported."""
    rings = [_clean(_quantize(r["pts"], origin)) for r in recs]
    rings, moved = _snap_corners(rings)
    rings = [_clean(r) for r in rings]
    rings, inserted = _snap_contacts(rings)
    keep, out = [], []
    for rec, ring in zip(recs, rings):
        ring = _clean(ring)
        a2 = _area2(ring) if ring else 0
        simple = bool(ring) and _simple(ring)
        if not ring or (simple and abs(a2) * Q * Q / 2 < MIN_AREA) or \
                all(_orient(ring[0], ring[i], ring[i + 1]) == 0 for i in range(1, len(ring) - 1)):
            report.append("skip %s: footprint below %.2f m2 after cleaning" % (rec["id"], MIN_AREA))
            skipped.append(rec["id"])
            continue
        if not simple:
            report.append("%s: self-intersecting ring, its even-odd region is used" % rec["id"])
        keep.append(rec)
        out.append(ring if a2 >= 0 else ring[::-1])
    if moved or inserted:
        report.append("snapped %d corners and %d T-contacts within %.1f mm" % (moved, inserted, SNAP * Q * 1000))
    return keep, out


# ------------------------------------------------------------------ exact overlay
def _split_pair(s, t, add_s, add_t):
    a, b = s
    c, d = t
    d1, d2, d3, d4 = _orient(a, b, c), _orient(a, b, d), _orient(c, d, a), _orient(c, d, b)
    if d1 == 0 and d2 == 0:
        for p in (c, d):
            if _on_open(a, b, p):
                add_s(p)
        for p in (a, b):
            if _on_open(c, d, p):
                add_t(p)
        return
    if ((d1 > 0 > d2) or (d1 < 0 < d2)) and ((d3 > 0 > d4) or (d3 < 0 < d4)):
        k = Fraction(d3, d3 - d4)
        p = (_n(a[0] + k * (b[0] - a[0])), _n(a[1] + k * (b[1] - a[1])))
        add_s(p)
        add_t(p)
        return
    if d1 == 0 and _on_open(a, b, c):
        add_s(c)
    if d2 == 0 and _on_open(a, b, d):
        add_s(d)
    if d3 == 0 and _on_open(c, d, a):
        add_t(a)
    if d4 == 0 and _on_open(c, d, b):
        add_t(b)


def _pairs(segs):
    """Index pairs of segments whose boxes meet (bucketed, deterministic)."""
    boxes = [(min(a[0], b[0]), min(a[1], b[1]), max(a[0], b[0]), max(a[1], b[1])) for a, b in segs]
    buckets = {}
    for k, (a, b) in enumerate(segs):
        for cell in _cells_along(a, b, CELL):
            buckets.setdefault(cell, []).append(k)
    pairs = set()
    for ks in buckets.values():
        for x in range(len(ks)):
            for y in range(x + 1, len(ks)):
                i, j = ks[x], ks[y]
                bi, bj = boxes[i], boxes[j]
                if bi[0] <= bj[2] and bj[0] <= bi[2] and bi[1] <= bj[3] and bj[1] <= bi[3]:
                    pairs.add((i, j))
    return sorted(pairs)


def _pixel(v):
    """Centre of the half-open grid pixel [c - 1/2, c + 1/2) holding the exact coordinate v."""
    if isinstance(v, int):
        return v
    return (2 * v.numerator + v.denominator) // (2 * v.denominator)


def _pixel_hit(p, q, c):
    """Entry key of the segment p-q (grid ends) into the half-open pixel of centre c, or None."""
    lo, lo_c, hi, hi_c = Fraction(0), True, Fraction(1), True
    for ax in (0, 1):
        a, d = 2 * p[ax], 2 * (q[ax] - p[ax])
        m0, m1 = 2 * c[ax] - 1, 2 * c[ax] + 1          # need m0 <= x < m1 (doubled units)
        if d == 0:
            if not m0 <= a < m1:
                return None
            continue
        t0, t1 = Fraction(m0 - a, d), Fraction(m1 - a, d)
        lower, upper = ((t0, True), (t1, False)) if d > 0 else ((t1, False), (t0, True))
        if lower[0] > lo or (lower[0] == lo and not lower[1]):
            lo, lo_c = lower
        if upper[0] < hi or (upper[0] == hi and not upper[1]):
            hi, hi_c = upper
    if lo < hi or (lo == hi and lo_c and hi_c):
        return lo, 0 if lo_c else 1
    return None


def _snap_round(segs, hot):
    """Iterated snap rounding: every fragment passes through the centre of each hot pixel it meets.

    Fragments then meet only at pixel centres, and no centre is closer than half a pixel
    (0.05 mm) to a fragment that does not end there (Hobby; Halperin and Packer)."""
    grid = {}
    for c in hot:
        grid.setdefault((c[0] // CELL, c[1] // CELL), []).append(c)
    cap = 2 * len(hot) + 4
    chains = []
    for a, b in segs:
        chain, changed = [a, b], True
        while changed:
            changed, out = False, [chain[0]]
            for p, q in zip(chain, chain[1:]):
                dx, dy = q[0] - p[0], q[1] - p[1]
                length2 = dx * dx + dy * dy
                x0, x1, y0, y1 = min(p[0], q[0]) - 1, max(p[0], q[0]) + 1, min(p[1], q[1]) - 1, max(p[1], q[1]) + 1
                mids = []
                for cell in _cells_along(p, q, CELL):
                    for c in grid.get(cell, ()):
                        if c == p or c == q or not (x0 < c[0] < x1 and y0 < c[1] < y1):
                            continue
                        cr = dx * (c[1] - p[1]) - dy * (c[0] - p[0])
                        if 2 * cr * cr > length2:             # farther than half a pixel diagonal
                            continue
                        key = _pixel_hit(p, q, c)
                        if key is not None:
                            mids.append((key, c))
                if mids:
                    changed = True
                    out += [c for _, c in sorted(mids)]
                out.append(q)
            chain = out
            if len(chain) > cap:
                raise DistrictError("snap rounding did not settle")
        chains.append(chain)
    return chains


def _crossing(s, t):
    """True when two distinct segments share more than a common end point."""
    found = []
    _split_pair(s, t, found.append, found.append)
    return bool(found)


def _noding(rings, report, exact=False):
    """Non-crossing pieces of all ring edges, the rings as chains of pieces, and piece -> (ring, edge).

    Snap rounding on the 0.1 mm grid first; the result is verified exactly and, if anything still
    touches, the exact rational overlay is used instead (pieces end on rational points)."""
    owners = {}
    for k, r in enumerate(rings):
        for i, a in enumerate(r):
            b = r[(i + 1) % len(r)]
            owners.setdefault((a, b) if a < b else (b, a), []).append((k, i, a < b))
    segs = sorted(owners)
    splits = [set() for _ in segs]
    for i, j in _pairs(segs):
        _split_pair(segs[i], segs[j], splits[i].add, splits[j].add)
    hot = {p for s in segs for p in s} | {(_pixel(p[0]), _pixel(p[1])) for sp in splits for p in sp}
    mode = "snap-rounded"
    try:
        if exact:
            raise DistrictError("requested")
        chains = _snap_round(segs, hot)
        pieces = sorted({(p, q) if p < q else (q, p) for ch in chains for p, q in zip(ch, ch[1:]) if p != q})
        if any(_crossing(pieces[i], pieces[j]) for i, j in _pairs(pieces)):
            raise DistrictError("rounded pieces still touch")
    except DistrictError as exc:
        report.append("exact rational overlay used (%s)" % exc)
        mode, chains = "exact", []
        for (a, b), sp in zip(segs, splits):
            dx, dy = b[0] - a[0], b[1] - a[1]
            chains.append([a] + sorted(sp, key=lambda p: (p[0] - a[0]) * dx + (p[1] - a[1]) * dy) + [b])
    origin_of, loops = {}, [[] for _ in rings]
    per_edge = {}
    for seg, chain in zip(segs, chains):
        for k, i, forward in owners[seg]:
            per_edge[(k, i)] = chain if forward else chain[::-1]
            for p, q in zip(chain, chain[1:]):
                if p != q:
                    origin_of.setdefault((p, q) if p < q else (q, p), []).append((k, i))
    for k, r in enumerate(rings):
        loop = []
        for i in range(len(r)):
            for p in per_edge[(k, i)][:-1]:
                if not loop or loop[-1] != p:
                    loop.append(p)
        while len(loop) > 1 and loop[-1] == loop[0]:
            loop.pop()
        loops[k] = loop
    pieces = sorted(origin_of)
    moved = sum(1 for sp in splits for p in sp if (_pixel(p[0]), _pixel(p[1])) != p)
    return pieces, loops, origin_of, dict(mode=mode, crossings=sum(len(sp) for sp in splits), rounded=moved)


class Overlay:
    """Planar overlay of non-crossing pieces: vertices, half-edges (2k: i->j, 2k+1: j->i), faces, holes."""

    def __init__(self, pieces):
        self.pts, index, edges = [], {}, set()

        def vid(p):
            p = (_n(p[0]), _n(p[1]))
            i = index.get(p)
            if i is None:
                i = index[p] = len(self.pts)
                self.pts.append(p)
            return i

        for p, q in pieces:
            i, j = vid(p), vid(q)
            if i != j:
                edges.add((i, j) if i < j else (j, i))
        self.index = index
        self.edges = sorted(edges)
        self._halfedges()
        self._faces()

    def dst(self, h):
        return self.org[h ^ 1]

    def _halfedges(self):
        P, nh = self.pts, 2 * len(self.edges)
        self.org = [0] * nh
        for k, (i, j) in enumerate(self.edges):
            self.org[2 * k], self.org[2 * k + 1] = i, j
        out = [[] for _ in P]
        for h in range(nh):
            out[self.org[h]].append(h)

        def direction(h):
            a, b = P[self.org[h]], P[self.org[h ^ 1]]
            return b[0] - a[0], b[1] - a[1]

        def cmp(h1, h2):
            d1, d2 = direction(h1), direction(h2)
            u1 = 0 if d1[1] > 0 or (d1[1] == 0 and d1[0] > 0) else 1
            u2 = 0 if d2[1] > 0 or (d2[1] == 0 and d2[0] > 0) else 1
            if u1 != u2:
                return u1 - u2
            cr = d1[0] * d2[1] - d1[1] * d2[0]
            if cr == 0:
                raise DistrictError("two overlay edges leave a vertex in one direction")
            return -1 if cr > 0 else 1

        self.pos = [0] * nh
        for hs in out:
            hs.sort(key=cmp_to_key(cmp))
            for i, h in enumerate(hs):
                self.pos[h] = i
        self.out = out
        self.nxt = [0] * nh
        for h in range(nh):
            hs = out[self.org[h ^ 1]]
            self.nxt[h] = hs[(self.pos[h ^ 1] - 1) % len(hs)]

    def _faces(self):
        P, nh = self.pts, 2 * len(self.edges)
        cyc, self.cycles = [-1] * nh, []
        for h in range(nh):
            if cyc[h] >= 0:
                continue
            c, hs, x = len(self.cycles), [], h
            while cyc[x] < 0:
                cyc[x] = c
                hs.append(x)
                x = self.nxt[x]
            if x != h:
                raise DistrictError("broken face cycle")
            self.cycles.append(hs)
        self.area2 = []
        self.cbox = []
        for hs in self.cycles:
            vs = [P[self.org[h]] for h in hs]
            self.area2.append(_area2(vs))
            self.cbox.append((min(p[0] for p in vs), min(p[1] for p in vs),
                              max(p[0] for p in vs), max(p[1] for p in vs)))
        parent = list(range(len(P)))

        def find(x):
            while parent[x] != x:
                parent[x] = parent[parent[x]]
                x = parent[x]
            return x

        for i, j in self.edges:
            ri, rj = find(i), find(j)
            if ri != rj:
                parent[max(ri, rj)] = min(ri, rj)
        comp = [find(v) for v in range(len(P))]
        self.faces = [c for c, a in enumerate(self.area2) if a > 0]
        fid = {c: f for f, c in enumerate(self.faces)}
        self.holes = [[] for _ in self.faces]
        self.left = [OUTSIDE] * nh
        for c, f in fid.items():
            for h in self.cycles[c]:
                self.left[h] = f
        outer = Counter()
        for c, hs in enumerate(self.cycles):
            if self.area2[c] > 0:
                continue
            v = self.org[hs[0]]              # outer cycle of a part (zero area: a collapsed ring)
            outer[comp[v]] += 1
            p, best = P[v], None
            for f, fc in enumerate(self.faces):
                bx = self.cbox[fc]
                if comp[self.org[self.cycles[fc][0]]] == comp[v] or not (bx[0] < p[0] < bx[2] and bx[1] < p[1] < bx[3]):
                    continue
                if (best is None or self.area2[fc] < self.area2[self.faces[best]]) and \
                        _inside([P[self.org[h]] for h in self.cycles[fc]], p[0], p[1]):
                    best = f
            if best is not None:
                self.holes[best].append(c)
                for h in hs:
                    self.left[h] = best
        if any(n != 1 for n in outer.values()):
            raise DistrictError("a connected part of the overlay has %s outer cycles" % sorted(set(outer.values())))

    def sample(self, f):
        """A point strictly inside bounded face f: half way along the inward normal of an edge."""
        P = self.pts
        h = self.cycles[self.faces[f]][0]
        a, b = P[self.org[h]], P[self.org[h ^ 1]]
        mx, my = Fraction(a[0] + b[0], 2), Fraction(a[1] + b[1], 2)
        nx, ny = -(b[1] - a[1]), b[0] - a[0]
        best = None
        for c in [self.faces[f]] + self.holes[f]:
            for g in self.cycles[c]:
                if g == h:
                    continue
                p, q = P[self.org[g]], P[self.org[g ^ 1]]
                ex, ey = q[0] - p[0], q[1] - p[1]
                den = nx * ey - ny * ex
                if den == 0:
                    continue
                wx, wy = p[0] - mx, p[1] - my
                s = (wx * ey - wy * ex) / den
                t = (wx * ny - wy * nx) / den
                if s > 0 and 0 <= t <= 1 and (best is None or s < best):
                    best = s
        if best is None:
            raise DistrictError("open face")
        return mx + best / 2 * nx, my + best / 2 * ny


# ------------------------------------------------------------------ triangulation
def _in_cone(P, ids, prv, nxt, i, q):
    """Direction from node i to point q lies strictly inside the interior angle at i (left side)."""
    a, a0, a1 = P[ids[i]], P[ids[prv[i]]], P[ids[nxt[i]]]
    if _orient(a, a1, a0) >= 0:             # convex or straight corner
        return _orient(a, q, a0) > 0 and _orient(q, a, a1) > 0
    return not (_orient(a, q, a1) >= 0 and _orient(q, a, a0) >= 0)


def _blocks(p, q, e0, e1):
    """The edge e0-e1 touches the open segment p-q, or p or q lies inside the open edge."""
    d1, d2, d3, d4 = _orient(p, q, e0), _orient(p, q, e1), _orient(e0, e1, p), _orient(e0, e1, q)
    if ((d1 > 0 > d2) or (d1 < 0 < d2)) and ((d3 > 0 > d4) or (d3 < 0 < d4)):
        return True
    if (d1 == 0 and _on_open(p, q, e0)) or (d2 == 0 and _on_open(p, q, e1)):
        return True
    if (d3 == 0 and _on_open(e0, e1, p)) or (d4 == 0 and _on_open(e0, e1, q)):
        return True
    return d1 == 0 and d2 == 0 and {e0, e1} == {p, q}


def _strictly_in_angle(corner, b, c, q):
    """q seen from corner lies strictly between the rays corner->b and corner->c (CCW, < 180)."""
    return _orient(corner, b, q) > 0 and _orient(corner, c, q) < 0


class _Poly:
    def __init__(self, P, outer):
        self.P = P
        self.ids = list(outer)
        n = len(outer)
        self.nxt = [(i + 1) % n for i in range(n)]
        self.prv = [(i - 1) % n for i in range(n)]
        self.alive = [True] * n

    def nodes(self, start=0):
        i = start
        while True:
            yield i
            i = self.nxt[i]
            if i == start:
                return

    def add_hole(self, hole, others):
        """Splice a clockwise hole into the polygon through a visible bridge (Eberly)."""
        P = self.P
        m = max(range(len(hole)), key=lambda k: (P[hole[k]][0], P[hole[k]][1], -k))
        start = len(self.ids)
        seq = hole[m:] + hole[:m]
        hn = len(seq)
        self.ids += seq
        self.nxt += [start + (k + 1) % hn for k in range(hn)]
        self.prv += [start + (k - 1) % hn for k in range(hn)]
        self.alive += [True] * hn
        M, pm = start, P[seq[0]]
        live = [i for i in range(start) if self.alive[i]]
        live.sort(key=lambda i: ((P[self.ids[i]][0] - pm[0]) ** 2 + (P[self.ids[i]][1] - pm[1]) ** 2, i))
        edges = [(self.P[self.ids[i]], self.P[self.ids[self.nxt[i]]]) for i in range(len(self.ids)) if self.alive[i]]
        edges += [(P[o[k]], P[o[(k + 1) % len(o)]]) for o in others for k in range(len(o))]
        for v in live:
            pv = P[self.ids[v]]
            if pv == pm:
                if self._cone_holds(v, M):
                    return self._splice(v, M, start, hn, same=True)
                continue
            if not (_in_cone(P, self.ids, self.prv, self.nxt, v, pm) and
                    _in_cone(P, self.ids, self.prv, self.nxt, M, pv)):
                continue
            if any(_blocks(pm, pv, e0, e1) for e0, e1 in edges):
                continue
            return self._splice(v, M, start, hn, same=False)
        raise DistrictError("no bridge for a hole")

    def _cone_holds(self, v, M):
        """A hole touching the polygon at v: the hole's edges at M lie inside the angle at v."""
        P = self.P
        return all(_in_cone(P, self.ids, self.prv, self.nxt, v, P[self.ids[x]])
                   for x in (self.prv[M], self.nxt[M]) if P[self.ids[x]] != P[self.ids[v]])

    def _splice(self, v, M, start, hn, same):
        last = start + hn - 1                     # hole node before M
        after = self.nxt[v]
        if same:                                  # touching hole: v, hole after M ..., M(=v) -> after
            self.nxt[v], self.prv[start + 1 if hn > 1 else M] = (start + 1 if hn > 1 else M), v
            self.ids[M] = self.ids[v]
            self.nxt[last], self.prv[M] = M, last
            self.nxt[M], self.prv[after] = after, M
            return
        m2, v2 = len(self.ids), len(self.ids) + 1  # duplicates of M and v close the bridge
        self.ids += [self.ids[M], self.ids[v]]
        self.alive += [True, True]
        self.nxt += [v2, after]
        self.prv += [last, m2]
        self.nxt[v], self.prv[M] = M, v
        self.nxt[last] = m2
        self.prv[after] = v2

    def _ear(self, b):
        P, ids = self.P, self.ids
        a, c = self.prv[b], self.nxt[b]
        pa, pb, pc = P[ids[a]], P[ids[b]], P[ids[c]]
        if _orient(pa, pb, pc) <= 0:
            return False
        if not (_in_cone(P, ids, self.prv, self.nxt, a, pc) and _in_cone(P, ids, self.prv, self.nxt, c, pa)):
            return False
        for x in self.nodes(c):
            if x in (a, b, c):
                continue
            px = P[ids[x]]
            y = self.nxt[x]
            if y not in (a, c) and x not in (a, c) and _blocks(pa, pc, px, P[ids[y]]):
                return False
            if px in (pa, pb, pc):
                corner = (pa, pb, pc).index(px)
                rays = ((pb, pc), (pc, pa), (pa, pb))[corner]
                for z in (self.prv[x], self.nxt[x]):
                    if _strictly_in_angle(px, rays[0], rays[1], P[ids[z]]):
                        return False
                continue
            o1, o2, o3 = _orient(pa, pb, px), _orient(pb, pc, px), _orient(pc, pa, px)
            if o1 >= 0 and o2 >= 0 and o3 >= 0:
                return False
        return True

    def clip(self):
        tris = []
        count = sum(self.alive)
        cur = next(i for i, a in enumerate(self.alive) if a)
        misses = 0
        while count > 3:
            if self._ear(cur):
                a, c = self.prv[cur], self.nxt[cur]
                tris.append((self.ids[a], self.ids[cur], self.ids[c]))
                self.nxt[a], self.prv[c] = c, a
                self.alive[cur] = False
                count -= 1
                misses = 0
                cur = a
            else:
                cur = self.nxt[cur]
                misses += 1
                if misses > count:
                    raise DistrictError("no ear left in a roof polygon")
        a, c = self.prv[cur], self.nxt[cur]
        if _orient(self.P[self.ids[a]], self.P[self.ids[cur]], self.P[self.ids[c]]) <= 0:
            raise DistrictError("degenerate last triangle")
        tris.append((self.ids[a], self.ids[cur], self.ids[c]))
        return tris


def _incircle(a, b, c, d):
    """Positive when d lies strictly inside the circumcircle of the counter-clockwise triangle abc."""
    adx, ady, bdx, bdy, cdx, cdy = a[0] - d[0], a[1] - d[1], b[0] - d[0], b[1] - d[1], c[0] - d[0], c[1] - d[1]
    ad, bd, cd = adx * adx + ady * ady, bdx * bdx + bdy * bdy, cdx * cdx + cdy * cdy
    return adx * (bdy * cd - bd * cdy) - ady * (bdx * cd - bd * cdx) + ad * (bdx * cdy - bdy * cdx)


def _delaunay(P, tris, fixed):
    """Lawson flips towards the constrained Delaunay triangulation; outline edges never move.

    Ear clipping may leave a diagonal a hair's breadth from a vertex (a sliver that float32 can
    turn over); such a vertex lies inside the circumcircle, so the diagonal is flipped away."""
    tris = [list(t) for t in tris]
    at = {}
    for i, (a, b, c) in enumerate(tris):
        for e in ((a, b), (b, c), (c, a)):
            if e in at:
                return [tuple(t) for t in tris]          # repeated directed edge: keep the ear result
            at[e] = i
    todo = [e for e in at if (e[1], e[0]) in at and frozenset(e) not in fixed]
    guard = 50 * len(tris) * len(tris) + 100
    while todo and guard:
        guard -= 1
        u, v = todo.pop()
        i, j = at.get((u, v)), at.get((v, u))
        if i is None or j is None:
            continue
        w = next(x for x in tris[i] if x not in (u, v)) if len(set(tris[i])) == 3 else None
        x = next(y for y in tris[j] if y not in (u, v)) if len(set(tris[j])) == 3 else None
        if w is None or x is None or w == x:
            continue
        pu, pv, pw, px = P[u], P[v], P[w], P[x]
        if _incircle(pu, pv, pw, px) <= 0 or _orient(px, pv, pw) <= 0 or _orient(pw, pu, px) <= 0:
            continue
        for e in ((u, v), (v, w), (w, u)):
            at.pop(e, None)
        for e in ((v, u), (u, x), (x, v)):
            at.pop(e, None)
        tris[i], tris[j] = [x, v, w], [w, u, x]
        for k, (a, b, c) in ((i, tris[i]), (j, tris[j])):
            for e in ((a, b), (b, c), (c, a)):
                at[e] = k
        todo += [e for e in ((v, w), (w, u), (u, x), (x, v)) if frozenset(e) not in fixed]
    return [tuple(t) for t in tris]


def triangulate(P, outer, holes=()):
    """Triangles (CCW) of one polygon with holes; only its own vertices are used.

    P maps vertex ids to exact coordinates; outer is counter-clockwise, holes clockwise.
    Repeated positions (pinches, holes touching the outline) are allowed. Ear clipping gives a
    valid tiling, Lawson flips make it the constrained Delaunay one. The result is checked: every
    triangle is strictly positive and the triangles' boundary equals the polygon's, which by the
    winding argument means an exact tiling."""
    poly = _Poly(P, outer)
    order = sorted(range(len(holes)), key=lambda k: max((P[v][0], P[v][1]) for v in holes[k]), reverse=True)
    for n, k in enumerate(order):
        poly.add_hole(list(holes[k]), [holes[j] for j in order[n + 1:]])
    fixed = {frozenset((r[k], r[(k + 1) % len(r)])) for r in [outer] + list(holes) for k in range(len(r))}
    tris = _delaunay(P, poly.clip(), fixed)
    if any(_orient(P[a], P[b], P[c]) <= 0 for a, b, c in tris):
        raise DistrictError("a flipped triangle is not positive")
    chain = Counter()          # oriented 1-chain: triangle boundaries minus the outline
    for a, b, c in tris:
        for e in ((a, b), (b, c), (c, a)):
            chain[e] += 1
    for ring in [outer] + list(holes):
        for k in range(len(ring)):
            chain[(ring[k], ring[(k + 1) % len(ring)])] -= 1
    for (a, b), k in chain.items():
        if k - chain.get((b, a), 0) != 0:
            raise DistrictError("triangulation does not match its outline")
    return tris


# ------------------------------------------------------------------ body
class _Part:
    """Triangles of one building: vertices shared by key, UV on face corners."""

    def __init__(self):
        self.key, self.verts, self.faces, self.uv, self.role, self.slot, self.bay = {}, [], [], [], [], [], []
        self.wall, self.current = [], -1                  # the wall each face belongs to (-1: roof, bottom)

    def vert(self, key, pos):
        i = self.key.get(key)
        if i is None:
            i = self.key[key] = len(self.verts)
            self.verts.append(pos)
        return i

    def tri(self, corners, role, slot, bay=None):
        """corners: three (key, position, uv, ...); bay: optional three (u, v) of the band UV map."""
        self.faces.append(tuple(self.vert(c[0], c[1]) for c in corners))
        self.uv.extend(c[2] for c in corners)
        self.bay.extend(bay or ((0.0, 0.0),) * 3)
        self.role.append(role)
        self.slot.append(slot)
        self.wall.append(self.current)

    def poly(self, corners, role, slot, centre=None, bay=None):
        """A convex planar polygon given counter-clockwise from outside; a fan from `centre` (a
        corner tuple strictly inside) when it has more than four corners, so collinear corners on
        its sides stay corners of the triangles."""
        n = len(corners)
        bay = bay or [(0.0, 0.0)] * n
        if n <= 4:
            for i in range(1, n - 1):
                self.tri([corners[0], corners[i], corners[i + 1]], role, slot, [bay[0], bay[i], bay[i + 1]])
            return
        cb = (sum(b[0] for b in bay) / n, sum(b[1] for b in bay) / n)
        for i in range(n):
            j = (i + 1) % n
            self.tri([centre, corners[i], corners[j]], role, slot, [cb, bay[i], bay[j]])


def _perimeter(ring):
    """Cumulative length (m) at every ring corner."""
    s, out = 0.0, []
    for i, a in enumerate(ring):
        out.append(s)
        b = ring[(i + 1) % len(ring)]
        s += math.hypot(b[0] - a[0], b[1] - a[1]) * Q
    return out, s


def _facade_s(ring, per, edge, p, q):
    """Facade coordinate (m along the owner's ring) of overlay points p and q on ring edge `edge`."""
    a, b = ring[edge], ring[(edge + 1) % len(ring)]
    dx, dy = b[0] - a[0], b[1] - a[1]
    length = math.hypot(dx, dy)
    out = []
    for r in (p, q):
        t = float((r[0] - a[0]) * dx + (r[1] - a[1]) * dy) / length
        out.append(per[edge] + min(max(t, 0.0), length) * Q)
    return out


# ------------------------------------------------------------------ facade detail (explicit only)
def facade_params(facade, report=None):
    """Explicit facade parameters merged over FACADE, or None (body only) for an empty value."""
    report = [] if report is None else report
    if not facade:
        return None
    if not isinstance(facade, dict):
        report.append("facade ignored: expected a dict of parameters")
        return None
    f = dict(FACADE)
    f.update({k: v for k, v in facade.items() if k in FACADE and v is not None})
    for key in ("bay", "floor", "mullion", "sill", "head", "recess", "pier", "parapet", "base", "belt"):
        value = _num(f[key])
        if value is None or value < 0:
            report.append("facade ignored: %s must be a number >= 0" % key)
            return None
        f[key] = value
    f["base"], f["belt"] = int(f["base"]), int(f["belt"])
    f["mullion"] = max(f["mullion"], MIN_MULLION)
    f["head"] = max(f["head"], MIN_GAP - f["sill"])
    f["bay"] = max(f["bay"], MIN_PANE + f["mullion"])
    if f["floor"] < f["sill"] + f["head"] + MIN_PANE:
        report.append("facade ignored: floor %.2f m leaves no glass between sill and head" % f["floor"])
        return None
    if f["lod"] not in (None,) + LODS:
        report.append("facade lod %r unknown; chosen per building instead" % (f["lod"],))
        f["lod"] = None
    f["labels"] = None if f["labels"] is None else {str(x) for x in f["labels"]}
    return f


def _columns(length, f):
    """Panes along one ring edge of `length` m: [(start, end)] from its first corner, and the pitch.

    The pitch is fitted so that a whole number of bays fills the edge between the corner piers."""
    span, m = length - 2 * f["pier"], f["mullion"]
    n = int(round((span + m) / f["bay"])) if span > 0 else 0
    while n > 0 and (span + m) / n - m < MIN_PANE:
        n -= 1
    if n <= 0:
        return [], None
    p = (span + m) / n
    return [(f["pier"] + i * p, f["pier"] + i * p + p - m) for i in range(n)], p


def _rows(height, f):
    """Glass rows (and belts every `belt` floors) of one building, from the ground line z=0."""
    rows, j = [], f["base"]
    while f["floor"] > 0 and (j + 1) * f["floor"] <= height - f["parapet"] + 1e-9:
        kind = "belt" if f["belt"] and (j + 1) % f["belt"] == 0 else "glass"
        rows.append((j * f["floor"] + f["sill"], (j + 1) * f["floor"] - f["head"], kind))
        j += 1
    return rows


def _seg_dist2(p, q, a, b):
    """Squared plan distance between segments p-q and a-b (floats)."""
    def pt(x, s0, s1):
        dx, dy = s1[0] - s0[0], s1[1] - s0[1]
        den = dx * dx + dy * dy
        t = 0.0 if den == 0 else max(0.0, min(1.0, ((x[0] - s0[0]) * dx + (x[1] - s0[1]) * dy) / den))
        return (s0[0] + t * dx - x[0]) ** 2 + (s0[1] + t * dy - x[1]) ** 2
    d1, d2 = _orient(p, q, a), _orient(p, q, b)
    d3, d4 = _orient(a, b, p), _orient(a, b, q)
    if ((d1 > 0 > d2) or (d1 < 0 < d2)) and ((d3 > 0 > d4) or (d3 < 0 < d4)):
        return 0.0
    return min(pt(a, p, q), pt(b, p, q), pt(p, a, b), pt(q, a, b))


def _clip_depth(poly, bound, above):
    """The part of a plan polygon given as (s, d) points with d >= bound (above) or d <= bound."""
    out = []
    for k, q in enumerate(poly):
        r = poly[(k + 1) % len(poly)]
        q_in = q[1] >= bound if above else q[1] <= bound
        r_in = r[1] >= bound if above else r[1] <= bound
        if q_in:
            out.append(q)
        if q_in != r_in:
            t = (bound - q[1]) / (r[1] - q[1])
            out.append((q[0] + t * (r[0] - q[0]), bound))
    return out


def _blocked(w, walls, grid, depth):
    """s-intervals of wall w where no pane may be set back.

    Every other wall o owns a recess region: its segment swept `depth` into the body. Where that
    region (or the wall itself) enters the strip of w (depth plus a margin inward), a recess of w
    could meet the recess of o at a corner, cut through a thin part or an acute corner, or come
    through the facing wall; the s-range of the overlap, widened by the margin, is blocked."""
    (ux, uy), (tx, ty), (nx, ny) = w["xy_u"], w["t"], w["n"]
    margin = w["margin"]
    lim = depth + margin
    out = []
    for i in sorted({i for cell in w["cells"] for i in grid.get(cell, ())}):
        o = walls[i]
        if o is w:
            continue
        (ax, ay), (bx, by), (mx, my) = o["xy_u"], o["xy_v"], o["n"]
        quad = [(ax, ay), (bx, by), (bx + depth * mx, by + depth * my), (ax + depth * mx, ay + depth * my)]
        poly = [((px - ux) * tx + (py - uy) * ty, (px - ux) * nx + (py - uy) * ny) for px, py in quad]
        poly = _clip_depth(_clip_depth(poly, 0.0, True), lim, False)
        if poly:
            out.append((min(q[0] for q in poly) - margin, max(q[0] for q in poly) + margin))
    return out


def _lods(f, recs, walls, view, roads, origin, report):
    """One level of detail per building for the whole drive: never per frame, never per stage."""
    lod = {k: "body" for k in range(len(recs))}
    if f is None:
        return lod, {}
    chosen = [k for k in lod if f["labels"] is None or recs[k]["label"] in f["labels"]]
    if f["lod"]:
        lod.update({k: f["lod"] for k in chosen})
        return lod, {}
    path = _drive(view, roads, origin, report)
    if not path:
        lod.update({k: "bands" for k in chosen})
        report.append("facade: no drive path, bands for all %d buildings" % len(chosen))
        return lod, {}
    focal = _num((view or {}).get("focal_px")) or FOCAL_PX
    size = max(f["recess"], f["mullion"])
    near = {}
    for w in walls:
        if w["k"] in chosen:
            d2 = min(_seg_dist2(w["xy_u"], w["xy_v"], a, b) for a, b in zip(path, path[1:] or path))
            near[w["k"]] = min(near.get(w["k"], float("inf")), d2)
    for k in chosen:
        d = math.sqrt(near.get(k, float("inf")))
        lod[k] = "relief" if d < float("inf") and size * focal / max(d, 1.0) >= RELIEF_PX else "bands"
    return lod, {k: math.sqrt(v) for k, v in near.items()}


def _drive(view, roads, origin, report):
    """The camera drive in local plan metres: view["path"] points, or the road named view["road"]."""
    view = view or {}
    pts = view.get("path")
    if pts is None and view.get("road") is not None:
        for road in roads or ():
            if isinstance(road, (list, tuple)) and len(road) >= 3 and str(road[0]) == str(view["road"]):
                pts = road[2]
        if pts is None:
            report.append("facade: road %r not found" % (view["road"],))
    out = []
    for p in pts or ():
        x = _num(p[0]) if isinstance(p, (list, tuple)) and len(p) >= 2 else None
        y = _num(p[1]) if x is not None else None
        if y is not None:
            out.append((x - origin[0], y - origin[1]))
    return out


# ------------------------------------------------------------------ photo projection
def cameras(data, view=None, origin=(0.0, 0.0), report=None):
    """Photo cameras in the local frame: position, basis (right, up, forward), focal and image size.

    Homogeneous texture coordinates of a point X are (a, b, w) = (f x_c, -f y_c, z_c) with
    (x_c, y_c, z_c) its coordinates in the camera frame: linear in X, so they interpolate exactly
    across a planar triangle, and a/w, b/w are pixels right and down of the principal point."""
    report = [] if report is None else report
    recs = data.get("cameras") if isinstance(data, dict) else None
    view = view or {}
    sizes = view.get("image_px")
    out = []
    for k, rec in enumerate(recs or ()):
        vals = [_num(v) for v in rec[:6]] if isinstance(rec, (list, tuple)) and len(rec) >= 6 else None
        if not vals or None in vals or vals[3] <= 0:
            report.append("camera %d skipped: expected [east, north, azimuth, focal_px, horizon_px, tilt]" % k)
            out.append(None)
            continue
        east, north, az, f, horizon, tilt = vals
        z = _num(rec[6]) if len(rec) > 6 else None
        size = sizes[k] if isinstance(sizes, (list, tuple)) and sizes and isinstance(sizes[0], (list, tuple)) else sizes
        if isinstance(size, (list, tuple)) and len(size) == 2 and all((_num(s) or 0) > 0 for s in size):
            width, height = float(size[0]), float(size[1])
        else:
            width = 2 * f * math.tan(math.radians(DEFAULT_FOV / 2))
            height = 0.75 * width
        a, pitch, roll = math.radians(az), math.atan2(horizon, f), math.radians(tilt)
        fwd = (math.cos(pitch) * math.sin(a), math.cos(pitch) * math.cos(a), math.sin(pitch))
        r0 = (math.cos(a), -math.sin(a), 0.0)
        u0 = _cross3(r0, fwd)
        right = tuple(math.cos(roll) * r0[i] + math.sin(roll) * u0[i] for i in range(3))
        up = tuple(-math.sin(roll) * r0[i] + math.cos(roll) * u0[i] for i in range(3))
        out.append(dict(index=k, pos=(east - origin[0], north - origin[1], EYE_Z if z is None else z),
                        right=right, up=up, fwd=fwd, f=f, width=width, height=height))
    return out


def project(cam, p):
    """(a, b, w) of point p for camera cam; a/w, b/w only where w > W_NEAR (in front of the plane)."""
    d = tuple(p[i] - cam["pos"][i] for i in range(3))
    xc = sum(d[i] * cam["right"][i] for i in range(3))
    yc = sum(d[i] * cam["up"][i] for i in range(3))
    zc = sum(d[i] * cam["fwd"][i] for i in range(3))
    return cam["f"] * xc, -cam["f"] * yc, zc


def _occluded(cam, p, walls, own, grid):
    """The segment camera -> p crosses a wall of the body within its height range (2.5D test)."""
    c = cam["pos"]
    dx, dy, dz = p[0] - c[0], p[1] - c[1], p[2] - c[2]
    for i in _ray_walls(grid, c, p):
        w = walls[i]
        if w is own:
            continue
        (ax, ay), (bx, by) = w["xy_u"], w["xy_v"]
        ex, ey = bx - ax, by - ay
        den = dx * ey - dy * ex
        if den == 0:
            continue
        t = ((ax - c[0]) * ey - (ay - c[1]) * ex) / den
        s = ((ax - c[0]) * dy - (ay - c[1]) * dx) / den
        if 1e-9 < t < 1 - 1e-6 and 0 <= s <= 1 and w["lo"] < c[2] + t * dz < w["hi"]:
            return True
    return False


def _ray_walls(grid, a, b, cell=8.0):
    """Wall indices in the 8 m buckets along the plan segment a-b, clipped to the buckets in use
    (a camera far outside the district costs no more than one inside it)."""
    bounds = grid.get(None)
    if bounds is None:
        keys = [k for k in grid if k is not None]
        if not keys:
            return []
        bounds = grid[None] = ((min(k[0] for k in keys) - 1) * cell, (max(k[0] for k in keys) + 2) * cell,
                               (min(k[1] for k in keys) - 1) * cell, (max(k[1] for k in keys) + 2) * cell)
    x0, x1, y0, y1 = bounds
    t0, t1 = 0.0, 1.0
    for p, d, lo, hi in ((a[0], b[0] - a[0], x0, x1), (a[1], b[1] - a[1], y0, y1)):
        if d == 0:
            if not lo <= p <= hi:
                return []
            continue
        ta, tb = (lo - p) / d, (hi - p) / d
        t0, t1 = max(t0, min(ta, tb)), min(t1, max(ta, tb))
    if t0 > t1:
        return []
    a, b = (a[0] + t0 * (b[0] - a[0]), a[1] + t0 * (b[1] - a[1])), (a[0] + t1 * (b[0] - a[0]), a[1] + t1 * (b[1] - a[1]))
    dx, dy = b[0] - a[0], b[1] - a[1]
    steps = int(max(abs(dx), abs(dy)) / (cell / 2)) + 1
    found = set()
    for k in range(steps + 1):
        cx, cy = int((a[0] + dx * k / steps) // cell), int((a[1] + dy * k / steps) // cell)
        for gx in (cx - 1, cx, cx + 1):
            for gy in (cy - 1, cy, cy + 1):
                found.update(grid.get((gx, gy), ()))
    return sorted(found)


def _wall_grid(walls):
    grid = {}
    for w in walls:
        (xu, yu), (xv, yv) = w["xy_u"], w["xy_v"]
        for gx in range(int(min(xu, xv) // 8), int(max(xu, xv) // 8) + 1):
            for gy in range(int(min(yu, yv) // 8), int(max(yu, yv) // 8) + 1):
                grid.setdefault((gx, gy), []).append(w["id"])
    return grid


def _framed(cam, p):
    a, b, z = project(cam, p)
    return z > W_NEAR and abs(a / z) <= cam["width"] / 2 and abs(b / z) <= cam["height"] / 2


def _choose_cameras(walls, recs, cams, grid):
    """For every wall of a measured structure, the photo that shows most of it (visible samples
    above ground, then pixel density); walls no photo shows at all get none."""
    chosen = {}
    cams = [c for c in cams if c is not None]
    for w in walls:
        if not cams or recs[w["k"]]["source"] != "measured" or w["hi"] <= 0.0:
            continue
        lo = max(w["lo"], 0.0)
        ns = max(2, min(12, int(w["length"] / SAMPLE_STEP) + 1))
        nz = max(2, min(12, int((w["hi"] - lo) / SAMPLE_STEP) + 1))
        (ux, uy), (tx, ty) = w["xy_u"], w["t"]
        out_n = (ty, -tx)
        mid = ((w["xy_u"][0] + w["xy_v"][0]) / 2, (w["xy_u"][1] + w["xy_v"][1]) / 2)
        samples = [(ux + tx * w["length"] * (i + 0.5) / ns, uy + ty * w["length"] * (i + 0.5) / ns,
                    lo + (w["hi"] - lo) * (j + 0.5) / nz) for i in range(ns) for j in range(nz)]
        best = None
        for cam in cams:
            c = cam["pos"]
            if (c[0] - mid[0]) * out_n[0] + (c[1] - mid[1]) * out_n[1] <= 0:
                continue        # turned away: an early out; for a closed body occlusion says the same
            seen = [p for p in samples if _framed(cam, p) and not _occluded(cam, p, walls, w, grid)]
            if seen:
                depth = sum(project(cam, p)[2] for p in seen) / len(seen)
                score = (len(seen) / len(samples), cam["f"] / depth)
                if best is None or score > best[0]:
                    best = (score, cam["index"])
        if best is not None:
            chosen[w["id"]] = best[1]
    return chosen


def _face_known(cam, pts, wall, walls, grid):
    """A face of a chosen wall takes the photo only if no corner (pulled 1 cm into the face) is
    hidden by the body and one of them is framed in front of the optical plane; the shader clips
    the rest of the frustum and the optical plane per sample. Half-hidden faces stay unknown."""
    c = tuple(sum(p[i] for p in pts) / 3 for i in range(3))
    pulled = []
    for p in pts:
        d = math.dist(p, c)
        k = min(0.01 / d, 0.5) if d > 0 else 0.0
        pulled.append(tuple(p[i] + k * (c[i] - p[i]) for i in range(3)))
    if any(p[2] < 0.0 for p in pulled):
        return False                                  # below the ground line: never in a photo
    if any(_occluded(cam, p, walls, wall, grid) for p in pulled + [c]):
        return False
    return any(_framed(cam, p) for p in pulled + [c])


def _ladder(left, right):
    """Triangles between two vertical chains (z ascending, same ends), counter-clockwise in (s, z)."""
    out, i, j = [], 0, 0
    while i < len(left) - 1 or j < len(right) - 1:
        if j < len(right) - 1 and (i == len(left) - 1 or right[j + 1][0] <= left[i + 1][0]):
            out.append((left[i], right[j], right[j + 1]))
            j += 1
        else:
            out.append((left[i], right[j], left[i + 1]))
            i += 1
    return out


def _plain_wall(part, w, stack, XY):
    """A wall without detail: a ladder between its two vertical chains (every meeting height)."""
    u, v, lo, hi = w["u"], w["v"], w["lo"], w["hi"]
    su, sv = w["s"]
    left = [(z, u, su) for z in [lo] + sorted(z for z in stack[u] if lo < z < hi) + [hi]]
    right = [(z, v, sv) for z in [lo] + sorted(z for z in stack[v] if lo < z < hi) + [hi]]
    for tri in _ladder(left, right):
        part.tri([((n, z), (XY[n][0], XY[n][1], z), (s, z)) for z, n, s in tri], "wall", "wall")


def _quad(part, corners, want, role, slot):
    """Two triangles of a planar quad, turned so that its normal follows `want`."""
    a, b, c = (x[1] for x in corners[:3])
    n = _cross3(tuple(b[i] - a[i] for i in range(3)), tuple(c[i] - a[i] for i in range(3)))
    if sum(n[i] * want[i] for i in range(3)) < 0:
        corners = corners[::-1]
    part.tri([corners[0], corners[1], corners[2]], role, slot)
    part.tri([corners[0], corners[2], corners[3]], role, slot)


def _cross3(p, q):
    return p[1] * q[2] - p[2] * q[1], p[2] * q[0] - p[0] * q[2], p[0] * q[1] - p[1] * q[0]


def _detail_wall(part, w, f, lod, stack, XY):
    """Horizontal bands over the whole wall: glass rows (panes with mullions and piers, recessed
    with reveals at relief, one flush ribbon at bands), belts and solid spandrels. Every band edge
    carries the cuts of both neighbouring bands and every side carries the vertical stack, so no
    vertex lies on another triangle's edge. Detail only goes into the body: the silhouette and the
    roof line stay those of the plain wall."""
    u, v, lo, hi, L, wid = w["u"], w["v"], w["lo"], w["hi"], w["length"], w["id"]
    (ux, uy), (tx, ty), (nx, ny) = w["xy_u"], w["t"], w["n"]
    su, sv = w["s"]
    depth = f["recess"] if lod == "relief" else 0.0
    e0, sign = w["edge_s"][0], (1.0 if w["forward"] else -1.0)

    def U(s):
        return su + (sv - su) * s / L

    def V(s, z, d=0.0, uv=None):
        if d == 0.0 and s == 0.0:
            return (u, z), (XY[u][0], XY[u][1], z), uv or (su, z), s, z
        if d == 0.0 and s == L:
            return (v, z), (XY[v][0], XY[v][1], z), uv or (sv, z), s, z
        return ("w", wid, s, z, d), (ux + s * tx + d * nx, uy + s * ty + d * ny, z), uv or (U(s), z), s, z

    def bay(s, z, z0, z1):
        return ((e0 + sign * s - f["pier"]) / w["pitch"], (z - z0) / (z1 - z0))

    def side(node, z0, z1):
        return sorted(z for z in stack[node] if z0 < z < z1)

    kinds = {(z0, z1): kind for z0, z1, kind in w["rows"]}
    levels = sorted({lo, hi} | {z for z0, z1, _ in w["rows"] for z in (z0, z1)})
    bands = [(levels[i], levels[i + 1], kinds.get((levels[i], levels[i + 1]), "plain")) for i in range(len(levels) - 1)]
    cols = w["cols"]
    panes = cols if lod == "relief" else ([(cols[0][0], cols[-1][1])] if cols else [])
    cuts = sorted({s for p in panes for s in p})
    glass = [kind == "glass" and bool(panes) for _, _, kind in bands]

    def line(i):
        """s positions on level i: the wall ends and the cuts of a glass band above or below."""
        on = (i > 0 and glass[i - 1]) or (i < len(bands) and glass[i])
        return [0.0] + (cuts if on else []) + [L]

    def outline(a, b, z0, z1, bottom, top):
        pts = [V(s, z0) for s in bottom]
        pts += [V(L, z) for z in side(v, z0, z1)] if b == L else []
        pts += [V(s, z1) for s in reversed(top)]
        pts += [V(0.0, z) for z in reversed(side(u, z0, z1))] if a == 0.0 else []
        return pts

    for i, (z0, z1, kind) in enumerate(bands):
        if not glass[i]:
            pts = outline(0.0, L, z0, z1, line(i), line(i + 1))
            centre = V(L / 2, (z0 + z1) / 2) if len(pts) > 4 else None
            part.poly(pts, "belt" if kind == "belt" else "wall", "belt" if kind == "belt" else "wall", centre)
            continue
        bounds = [0.0] + cuts + [L]
        for a, b in zip(bounds, bounds[1:]):
            if (a, b) not in panes:
                pts = outline(a, b, z0, z1, [a, b], [a, b])
                centre = V((a + b) / 2, (z0 + z1) / 2) if len(pts) > 4 else None
                slot = "frame" if 0.0 < a and b < L else "wall"
                part.poly(pts, "mullion" if slot == "frame" else "wall", slot, centre)
                continue
            if depth <= 0.0:
                corners = [V(a, z0), V(b, z0), V(b, z1), V(a, z1)]
                if lod == "relief":
                    part.poly(corners, "glass", "glass")
                else:
                    part.poly(corners, "band", "band", bay=[bay(c[3], c[4], z0, z1) for c in corners])
                continue
            part.poly([V(a, z0, depth), V(b, z0, depth), V(b, z1, depth), V(a, z1, depth)], "glass", "glass")
            for z, want in ((z0, (0.0, 0.0, 1.0)), (z1, (0.0, 0.0, -1.0))):
                _quad(part, [V(a, z), V(b, z), V(b, z, depth, (U(b), z + depth)), V(a, z, depth, (U(a), z + depth))],
                      want, "reveal", "frame")
            for s, want in ((a, (tx, ty, 0.0)), (b, (-tx, -ty, 0.0))):
                _quad(part, [V(s, z0), V(s, z1), V(s, z1, depth, (U(s) + depth, z1)), V(s, z0, depth, (U(s) + depth, z0))],
                      want, "reveal", "frame")


def _estimate(w, lod):
    """Triangles a detailed wall will take, counted from its layout before any mesh exists."""
    rows = len(w["rows"])
    n = len(w["cols"])
    if lod == "relief":
        return rows * (12 * n + 4) + (rows + 1) * (4 * n + 6)
    return rows * 6 + (rows + 1) * 10


def _body(recs, rings, below, report, exact=False, fac=None, view=None, roads=None, origin=(0.0, 0.0), cams=()):
    pieces, loops, origin_of, noding = _noding(rings, report, exact)
    ov = Overlay(pieces)
    P = ov.pts
    boxes = [(min(p[0] for p in r), min(p[1] for p in r), max(p[0] for p in r), max(p[1] for p in r)) for r in loops]
    rank = {s: i for i, s in enumerate(SOURCES)}
    owner = []
    for f in range(len(ov.faces)):
        px, py = ov.sample(f)
        best = None
        for k, bx in enumerate(boxes):
            if bx[0] < px < bx[2] and bx[1] < py < bx[3] and _inside(loops[k], px, py):
                r = recs[k]
                key = (-r["height"], rank.get(r["source"], len(SOURCES)), r["id"], r["index"])
                if best is None or key < best[0]:
                    best = (key, k)
        owner.append(None if best is None else best[1])
    z_out = -below

    def height(f):
        return z_out if f < 0 or owner[f] is None else recs[owner[f]]["height"]

    # regions: faces of one owner joined across shared edges
    parent = list(range(len(ov.faces)))

    def find(x):
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    nh = 2 * len(ov.edges)
    for h in range(0, nh, 2):
        fl, fr = ov.left[h], ov.left[h + 1]
        if fl >= 0 and fr >= 0 and owner[fl] is not None and owner[fl] == owner[fr]:
            a, b = find(fl), find(fr)
            if a != b:
                parent[max(a, b)] = min(a, b)
    region = [find(f) if owner[f] is not None else -1 for f in range(len(ov.faces))]

    def reg(f):
        return -1 if f < 0 else region[f]

    edge_of = [reg(ov.left[h]) >= 0 and reg(ov.left[h]) != reg(ov.left[h ^ 1]) for h in range(nh)]
    nb = {}
    for h in range(nh):
        if not edge_of[h]:
            continue
        r, hs = reg(ov.left[h]), ov.out[ov.dst(h)]
        i = ov.pos[h ^ 1]
        for step in range(1, len(hs) + 1):
            e = hs[(i - step) % len(hs)]
            if edge_of[e] and reg(ov.left[e]) == r:
                nb[h] = e
                break
    seen, loops = [False] * nh, {}
    for h in range(nh):
        if edge_of[h] and not seen[h]:
            loop, x = [], h
            while not seen[x]:
                seen[x] = True
                loop.append(x)
                x = nb[x]
            loops.setdefault(reg(ov.left[h]), []).append(loop)

    XY = [(float(Fraction(p[0], QDEN)), float(Fraction(p[1], QDEN))) for p in P]
    parts = {}
    per = [_perimeter(r) for r in rings]
    stats = Counter()

    # walls: one per overlay edge with a height step, owned by the higher side
    walls = []
    for h in range(0, nh, 2):
        zl, zr = height(ov.left[h]), height(ov.left[h + 1])
        if zl == zr:
            continue
        hi_he = h if zl > zr else h + 1
        k = owner[ov.left[hi_he]]
        u, v = ov.org[hi_he], ov.dst(hi_he)
        refs = sorted(e for kk, e in origin_of.get((P[u], P[v]) if P[u] < P[v] else (P[v], P[u]), ()) if kk == k)
        (xu, yu), (xv, yv) = XY[u], XY[v]
        length = math.hypot(xv - xu, yv - yu)
        t = ((xv - xu) / length, (yv - yu) / length)
        w = dict(id=len(walls), u=u, v=v, lo=min(zl, zr), hi=max(zl, zr), k=k, edge=refs[0] if refs else None,
                 xy_u=XY[u], xy_v=XY[v], length=length, t=t, n=(-t[1], t[0]), rows=[], cols=[])
        if refs:
            w["s"] = _facade_s(rings[k], per[k][0], refs[0], P[u], P[v])
            w["edge_s"] = tuple(x - per[k][0][refs[0]] for x in w["s"])
            w["forward"] = w["edge_s"][1] >= w["edge_s"][0]
        else:
            w["s"], w["edge_s"], w["forward"] = (0.0, length), (0.0, length), True
            stats["walls_off_ring"] += 1
        walls.append(w)

    # facade layout, decided once for the drive and estimated before any mesh exists
    lod, near = _lods(fac, recs, walls, view, roads, origin, report)
    if fac is not None:
        grid = {}
        for w in walls:
            (xu, yu), (xv, yv), (nx_, ny_) = w["xy_u"], w["xy_v"], w["n"]
            d = 2 * fac["recess"] + 2 * max(fac["mullion"], EDGE_MARGIN)
            xs, ys = (xu, xv, xu + d * nx_, xv + d * nx_), (yu, yv, yu + d * ny_, yv + d * ny_)
            w["margin"] = max(fac["mullion"], EDGE_MARGIN)
            w["cells"] = {(gx, gy) for gx in range(int(min(xs) // 8), int(max(xs) // 8) + 1)
                          for gy in range(int(min(ys) // 8), int(max(ys) // 8) + 1)}
            for c in w["cells"]:
                grid.setdefault(c, []).append(w["id"])
        layout, rows_of = {}, {}
        for w in walls:
            k, e = w["k"], w["edge"]
            if lod[k] == "body" or e is None:
                continue
            ring = rings[k]
            if (k, e) not in layout:
                a, b = ring[e], ring[(e + 1) % len(ring)]
                layout[(k, e)] = _columns(math.hypot(b[0] - a[0], b[1] - a[1]) * Q, fac)
            if k not in rows_of:
                rows_of[k] = _rows(recs[k]["height"], fac)
            cols, w["pitch"] = layout[(k, e)]
            blocked = _blocked(w, walls, grid, fac["recess"]) if lod[k] == "relief" and fac["recess"] > 0 else []
            a0 = w["edge_s"][0]
            local = []
            for c0, c1 in cols:
                l0, l1 = (c0 - a0, c1 - a0) if w["forward"] else (a0 - c1, a0 - c0)
                if l0 >= w["margin"] and l1 <= w["length"] - w["margin"] and \
                        not any(b0 < l1 and l0 < b1 for b0, b1 in blocked):
                    local.append((l0, l1))
            w["cols"] = sorted(local)
            w["rows"] = [(z0, z1, kind) for z0, z1, kind in rows_of[k]
                         if z0 >= w["lo"] + EDGE_MARGIN and z1 <= w["hi"] - EDGE_MARGIN and (kind == "belt" or local)]
            stats["blocked_panes"] += len(cols) - len(local) if lod[k] == "relief" else 0
        estimate = Counter()
        for w in walls:
            if w["rows"]:
                estimate[w["k"]] += _estimate(w, lod[w["k"]])
        total = sum(estimate.values())
        for k in sorted((k for k in lod if lod[k] == "relief"), key=lambda k: -near.get(k, 0.0)):
            if total <= TRI_BUDGET:
                break
            cut = sum(_estimate(w, "relief") - _estimate(w, "bands") for w in walls if w["k"] == k and w["rows"])
            lod[k], total = "bands", total - cut
            report.append("facade: %s falls back to bands (triangle budget %d)" % (recs[k]["id"], TRI_BUDGET))
        stats["estimate"] = sum(_estimate(w, lod[w["k"]]) for w in walls if w["rows"])

    # photo cameras per wall; walls of measured structures get horizontal strips so that the
    # part a photo shows can be told from the part an occluder hides
    wall_grid = _wall_grid(walls)
    chosen = _choose_cameras(walls, recs, cams, wall_grid)

    # vertical stacks: every height that meets at a plan vertex, band and strip levels included
    stack = [set() for _ in P]
    for h in range(nh):
        stack[ov.org[h]].add(height(ov.left[h]))
    for w in walls:
        for z0, z1, _ in w["rows"]:
            stack[w["u"]].update((z0, z1))
            stack[w["v"]].update((z0, z1))
        if w["id"] in chosen:
            z = math.floor(max(w["lo"], 0.0) / SAMPLE_STEP + 1) * SAMPLE_STEP
            while z < w["hi"]:
                stack[w["u"]].add(z)
                stack[w["v"]].add(z)
                z += SAMPLE_STEP

    for r, lps in sorted(loops.items()):
        k = owner[r]
        cyc = [[ov.org[h] for h in lp] for lp in lps]
        area = [_area2([P[v] for v in c]) for c in cyc]
        outers = [c for c, a in zip(cyc, area) if a > 0]
        holes = [c for c, a in zip(cyc, area) if a < 0]
        groups = [(o, []) for o in outers]
        if len(outers) == 1:
            groups[0][1].extend(holes)
        else:
            for hole, lp in ((c, lp) for c, a, lp in zip(cyc, area, lps) if a < 0):
                px, py = ov.sample(ov.left[lp[0]])
                inside = [g for g in groups if _inside([P[v] for v in g[0]], px, py)]
                min(inside, key=lambda g: _area2([P[v] for v in g[0]]))[1].append(hole)
        part = parts.setdefault(k, _Part())
        part.current = -1
        z = recs[k]["height"]
        for o, hs in groups:
            for a, b, c in triangulate(P, o, hs):
                part.tri([((v, z), (XY[v][0], XY[v][1], z), XY[v]) for v in (a, b, c)], "roof", "roof")
                part.tri([((v, z_out), (XY[v][0], XY[v][1], z_out), XY[v]) for v in (a, c, b)], "bottom", "roof")
                stats["roof_tris"] += 1
        stats["regions"] += 1

    for w in walls:
        part = parts.setdefault(w["k"], _Part())
        part.current = w["id"]
        if w["rows"]:
            _detail_wall(part, w, fac, lod[w["k"]], stack, XY)
            stats["detailed_walls"] += 1
        else:
            _plain_wall(part, w, stack, XY)
        stats["walls"] += 1
    stats["lod"] = lod
    stats["near"] = near

    # photo projection: homogeneous (a, b, w) on the corners of every face a photo shows
    by_index = {c["index"]: c for c in cams if c is not None}
    known_walls = set()
    for part in parts.values():
        part.cam = []
        for face, wid in zip(part.faces, part.wall):
            c = chosen.get(wid, -1)
            if c >= 0 and not _face_known(by_index[c], [part.verts[i] for i in face], walls[wid], walls, wall_grid):
                c = -1
            part.cam.append(c)
            if c >= 0:
                known_walls.add(wid)
        part.uvw = None
        if any(c >= 0 for c in part.cam):
            part.uvw = []
            for face, c in zip(part.faces, part.cam):
                part.uvw.extend(project(by_index[c], part.verts[i]) if c >= 0 else (0.0, 0.0, 0.0) for i in face)
    stats["known_walls"] = len(known_walls)
    if cams and any(c is not None for c in cams):
        report.append("photo: %d walls of measured structures shown by %d cameras, %d with at least one known face"
                      % (len(chosen), len([c for c in cams if c is not None]), len(known_walls)))
    for key, value in noding.items():
        stats[key] = value
    return ov, owner, parts, stats


# ------------------------------------------------------------------ public: plain Python
def mesh_district(data, view=None, facade=None):
    """Meshes of every building of data, in metres relative to an integer origin.

    view (optional dict): "origin" [x, y] to fix the local zero; "path" [[x, y], ...] or "road" id
    of the camera drive (level of detail is chosen once for the whole drive); "focal_px" of the
    film frame (default: the contract lens on 1920 px); "image_px" [w, h] of the photos.
    facade (optional dict): explicit facade parameters (see FACADE); without it the plain body.

    Returns a dict:
      origin     (x, y) of the local zero in the input frame (integer metres)
      buildings  one entry per structure that keeps at least one face:
                 id, index (record), label, source, height, height_from, lod,
                 verts [(x, y, z)], faces [(i, j, k)] counter-clockwise seen from outside,
                 uv (three per face: facade metres (s, z) on walls, plan metres on roofs),
                 bay (three per face: pane units along the facade, height in the band; bands only),
                 role, slot and source_id per face (source_id: the structure that owns the face)
      absorbed   ids whose footprint lies wholly under higher structures (no own faces)
      skipped    ids of records that could not be used
      report     text lines; stats counts
    """
    report, skipped = [], []
    recs = _records(data, report, skipped)
    origin = _origin(recs, view)
    recs, rings = _rings(recs, origin, report, skipped)
    f = facade_params(facade, report)
    roads = data.get("roads") if isinstance(data, dict) else None
    below = BELOW
    out = dict(origin=origin, frame="city-local: x east, y north, z up, metres", buildings=[], absorbed=[],
               skipped=skipped, report=report, stats={}, facade=f)
    if not recs:
        report.append("no usable structures")
        return out
    cams = cameras(data, view, origin, report)
    out["cameras"] = [None if c is None else dict(c) for c in cams]
    args = dict(fac=f, view=view, roads=roads, origin=origin, cams=cams)
    try:
        ov, owner, parts, stats = _body(recs, rings, below, report, **args)
    except DistrictError as exc:                    # never seen in the fuzz runs; kept as a guard
        report.append("snap-rounded body failed (%s); exact overlay used" % exc)
        ov, owner, parts, stats = _body(recs, rings, below, report, exact=True, **args)
    triangles = 0
    for k, rec in enumerate(recs):
        part = parts.get(k)
        if part is None:
            out["absorbed"].append(rec["id"])
            continue
        triangles += len(part.faces)
        out["buildings"].append(dict(
            id=rec["id"], index=rec["index"], label=rec["label"], source=rec["source"], height=rec["height"],
            height_from=rec["height_from"], lod=stats["lod"][k], verts=part.verts, faces=part.faces, uv=part.uv,
            bay=part.bay if "band" in part.slot else None, role=part.role, slot=part.slot,
            source_id=[rec["id"]] * len(part.faces), near=stats["near"].get(k), cam=part.cam, uvw=part.uvw))
    if out["absorbed"]:
        report.append("%d structures lie wholly under higher ones: %s" % (len(out["absorbed"]), ", ".join(out["absorbed"])))
    out["stats"] = dict(structures=len(recs), buildings=len(out["buildings"]), triangles=triangles,
                        vertices=sum(len(b["verts"]) for b in out["buildings"]), overlay_vertices=len(ov.pts),
                        overlay_edges=len(ov.edges), faces=len(ov.faces), walls=stats["walls"],
                        detailed_walls=stats["detailed_walls"], blocked_panes=stats["blocked_panes"],
                        estimate=stats["estimate"], regions=stats["regions"], crossings=stats["crossings"],
                        noding=stats["mode"], rounded=stats["rounded"], walls_off_ring=stats["walls_off_ring"],
                        lod=dict(Counter(b["lod"] for b in out["buildings"])), known_walls=stats["known_walls"],
                        known_faces=sum(1 for b in out["buildings"] for c in b["cam"] if c >= 0),
                        slots=sorted({s for b in out["buildings"] for s in b["slot"]}))
    return out


# ------------------------------------------------------------------ public: Blender
def _flat(seq):
    return [c for item in seq for c in item]


def _new_material(bpy, name, colour):
    """(material, node tree) of a new material, or (existing material, None) to reuse it untouched."""
    mat = bpy.data.materials.get(name)
    if mat is not None:
        return mat, None
    mat = bpy.data.materials.new(name)
    try:
        mat.use_nodes = True           # deprecated no-op in recent versions
    except (AttributeError, TypeError):
        pass
    mat.diffuse_color = colour
    nt = mat.node_tree
    nt.nodes.clear()
    return mat, nt


def _plain(bpy, name, colour):
    mat, nt = _new_material(bpy, name, colour)
    if nt is not None:
        out = nt.nodes.new("ShaderNodeOutputMaterial")
        bsdf = nt.nodes.new("ShaderNodeBsdfDiffuse")
        bsdf.inputs["Color"].default_value = colour
        nt.links.new(bsdf.outputs[0], out.inputs["Surface"])
    return mat


def _glass_nodes(nt):
    """Opaque dark glass: Fresnel mix of a dark diffuse and a sharp gloss. Returns the shader output."""
    fresnel = nt.nodes.new("ShaderNodeFresnel")
    fresnel.inputs["IOR"].default_value = 1.45
    dark = nt.nodes.new("ShaderNodeBsdfDiffuse")
    dark.inputs["Color"].default_value = (0.012, 0.014, 0.018, 1.0)
    gloss = nt.nodes.new("ShaderNodeBsdfGlossy")
    gloss.inputs["Roughness"].default_value = 0.04
    mix = nt.nodes.new("ShaderNodeMixShader")
    nt.links.new(fresnel.outputs["Fac"], mix.inputs[0])
    nt.links.new(dark.outputs[0], mix.inputs[1])
    nt.links.new(gloss.outputs[0], mix.inputs[2])
    return mix.outputs[0]


def _glass(bpy):
    mat, nt = _new_material(bpy, "03_d_glass", (0.05, 0.06, 0.07, 1.0))
    if nt is not None:
        out = nt.nodes.new("ShaderNodeOutputMaterial")
        nt.links.new(_glass_nodes(nt), out.inputs["Surface"])
    return mat


def _band(bpy, ratio):
    """Flush glass ribbon: mullions drawn where frac(U of the 03_bay map) passes the glass ratio."""
    mat, nt = _new_material(bpy, "03_d_band", (0.06, 0.07, 0.08, 1.0))
    if nt is None:
        return mat
    out = nt.nodes.new("ShaderNodeOutputMaterial")
    uvmap = nt.nodes.new("ShaderNodeUVMap")
    uvmap.uv_map = "03_bay"
    split = nt.nodes.new("ShaderNodeSeparateXYZ")
    fract = nt.nodes.new("ShaderNodeMath")
    fract.operation = 'FRACT'
    pane = nt.nodes.new("ShaderNodeMath")
    pane.operation = 'LESS_THAN'
    pane.inputs[1].default_value = ratio
    frame = nt.nodes.new("ShaderNodeBsdfGlossy")
    frame.inputs["Color"].default_value = (0.35, 0.36, 0.38, 1.0)
    frame.inputs["Roughness"].default_value = 0.3
    mix = nt.nodes.new("ShaderNodeMixShader")
    nt.links.new(uvmap.outputs["UV"], split.inputs["Vector"])
    nt.links.new(split.outputs["X"], fract.inputs[0])
    nt.links.new(fract.outputs[0], pane.inputs[0])
    nt.links.new(pane.outputs[0], mix.inputs[0])
    nt.links.new(frame.outputs[0], mix.inputs[1])
    nt.links.new(_glass_nodes(nt), mix.inputs[2])
    nt.links.new(mix.outputs[0], out.inputs["Surface"])
    return mat


def _photo(bpy, cam, image):
    """The integrator's photo projected through 03_uvw: a/w, b/w per shading sample, normalised by
    the image size; behind the optical plane (w <= W_NEAR) or outside the frame (CLIP alpha) the
    neutral wall shows. The image is used as given, never loaded or changed."""
    mat, nt = _new_material(bpy, "03_d_photo_%d" % cam["index"], (0.2, 0.2, 0.21, 1.0))
    if nt is None:
        return mat
    size = getattr(image, "size", None)
    width, height = (float(size[0]), float(size[1])) if size and size[0] and size[1] else (cam["width"], cam["height"])
    out = nt.nodes.new("ShaderNodeOutputMaterial")
    attr = nt.nodes.new("ShaderNodeAttribute")
    attr.attribute_name = "03_uvw"
    if hasattr(attr, "attribute_type"):
        attr.attribute_type = 'GEOMETRY'
    split = nt.nodes.new("ShaderNodeSeparateXYZ")
    nt.links.new(attr.outputs["Vector"], split.inputs["Vector"])
    coords = []
    for axis, scale in (("X", 1.0 / width), ("Y", -1.0 / height)):
        div = nt.nodes.new("ShaderNodeMath")
        div.operation = 'DIVIDE'
        nt.links.new(split.outputs[axis], div.inputs[0])
        nt.links.new(split.outputs["Z"], div.inputs[1])
        fit = nt.nodes.new("ShaderNodeMath")
        fit.operation = 'MULTIPLY_ADD'
        nt.links.new(div.outputs[0], fit.inputs[0])
        fit.inputs[1].default_value = scale
        fit.inputs[2].default_value = 0.5
        coords.append(fit)
    join = nt.nodes.new("ShaderNodeCombineXYZ")
    nt.links.new(coords[0].outputs[0], join.inputs["X"])
    nt.links.new(coords[1].outputs[0], join.inputs["Y"])
    tex = nt.nodes.new("ShaderNodeTexImage")
    tex.image = image
    tex.extension = 'CLIP'
    nt.links.new(join.outputs["Vector"], tex.inputs["Vector"])
    front = nt.nodes.new("ShaderNodeMath")
    front.operation = 'GREATER_THAN'
    nt.links.new(split.outputs["Z"], front.inputs[0])
    front.inputs[1].default_value = W_NEAR
    mask = nt.nodes.new("ShaderNodeMath")
    mask.operation = 'MULTIPLY'
    nt.links.new(front.outputs[0], mask.inputs[0])
    nt.links.new(tex.outputs["Alpha"], mask.inputs[1])
    emit = nt.nodes.new("ShaderNodeEmission")
    nt.links.new(tex.outputs["Color"], emit.inputs["Color"])
    base = nt.nodes.new("ShaderNodeBsdfDiffuse")
    base.inputs["Color"].default_value = (0.2, 0.2, 0.21, 1.0)
    mix = nt.nodes.new("ShaderNodeMixShader")
    nt.links.new(mask.outputs[0], mix.inputs[0])
    nt.links.new(base.outputs[0], mix.inputs[1])
    nt.links.new(emit.outputs[0], mix.inputs[2])
    nt.links.new(mix.outputs[0], out.inputs["Surface"])
    return mat


def _images(bpy, view):
    """Camera index -> image given by the integrator in view["images"] (an image or the name of one
    already in the file). Nothing is read from disk here."""
    found = {}
    given = (view or {}).get("images") or {}
    library = getattr(getattr(bpy, "data", None), "images", None)
    for key, image in (given.items() if isinstance(given, dict) else enumerate(given)):
        if isinstance(image, str):
            image = library.get(image) if library is not None else None
        if image is not None and getattr(image, "size", None):
            found[int(key)] = image
    return found


def district_materials(bpy, library, slots, f=None):
    """One datablock per slot, shared by every building. The room library is reused for wall,
    roof, frame and belt and never edited; glass and the flush ribbon are this unit's own."""
    mats = {}
    for slot in slots:
        name = LIBRARY.get(slot)
        if name and library.get(name) is not None:
            mats[slot] = library[name]
        elif slot == "glass":
            mats[slot] = _glass(bpy)
        elif slot == "band":
            mats[slot] = _band(bpy, 1.0 - f["mullion"] / f["bay"] if f else 0.95)
        else:
            mats[slot] = _plain(bpy, "03_d_" + slot, (0.18, 0.18, 0.19, 1.0))
    return mats


def build_district(ctx, data, view=None, facade=None):
    """Create one object per building in ctx["collection"]; identical for every stage."""
    bpy, spec, coll = ctx["bpy"], ctx["spec"], ctx["collection"]
    if ctx["stage"] not in spec["panes"]["states"]:
        raise ValueError("unknown stage %r" % ctx["stage"])
    res = mesh_district(data, view, facade)
    mats = district_materials(bpy, ctx.get("materials") or {}, res["stats"].get("slots", []), res.get("facade"))
    images = _images(bpy, view)
    for cam in res.get("cameras") or ():
        if cam is not None and cam["index"] in images:
            mats["photo:%d" % cam["index"]] = _photo(bpy, cam, images[cam["index"]])
    root = bpy.data.objects.new("03_district", None)
    coll.objects.link(root)
    root["03_origin"] = [float(v) for v in res["origin"]]
    root["03_frame"] = res["frame"]
    objects, used = 1, set()
    for b in res["buildings"]:
        name = "03_d%04d" % b["index"]
        me = bpy.data.meshes.new(name)
        me.from_pydata(b["verts"], [], b["faces"])
        face_slots = [("photo:%d" % c) if c >= 0 and ("photo:%d" % c) in mats else slot
                      for slot, c in zip(b["slot"], b["cam"])]
        slots = sorted(set(face_slots))
        for s in slots:
            me.materials.append(mats[s])
            used.add(id(mats[s]))
        me.polygons.foreach_set("material_index", [slots.index(s) for s in face_slots])
        me.polygons.foreach_set("use_smooth", [False] * len(b["faces"]))
        uv = me.uv_layers.new(name="UVMap")
        uv.data.foreach_set("uv", _flat(b["uv"]))
        if b.get("bay"):
            bay = me.uv_layers.new(name="03_bay")
            bay.data.foreach_set("uv", _flat(b["bay"]))
        if b.get("uvw"):
            uvw = me.attributes.new("03_uvw", 'FLOAT_VECTOR', 'CORNER')
            uvw.data.foreach_set("vector", _flat(b["uvw"]))
            cam = me.attributes.new("03_cam", 'INT', 'FACE')
            cam.data.foreach_set("value", list(b["cam"]))
        me.update()
        ob = bpy.data.objects.new(name, me)
        coll.objects.link(ob)
        ob.parent = root
        ob["03_source_id"] = b["id"]
        ob["03_source"] = b["source"]
        ob["03_height"] = float(b["height"])
        ob["03_lod"] = b["lod"]
        objects += 1
    for line in res["report"]:
        print("03_district:", line)
    return dict(path="district", buildings=len(res["buildings"]), objects=objects, materials=len(used),
                triangles=res["stats"].get("triangles", 0), lod=res["stats"].get("lod", {}),
                known_walls=res["stats"].get("known_walls", 0), origin=res["origin"], report=list(res["report"]))
