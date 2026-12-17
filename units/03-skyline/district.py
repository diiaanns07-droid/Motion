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
0.5 mm merge. All rings are overlaid exactly (integer and rational arithmetic, no tolerance after
that) and every face of the overlay takes the highest structure covering it. Walls stand only
where the height changes, from the lower to the higher side, split at every height that meets at
their vertical edges; roofs are triangulated per owner region with holes; a bottom below grade
closes the body. No face is duplicated or hidden inside the body: no double roof, no coplanar
overlap, no T-junction. Heights are used as given; no floors are added to the body.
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
        self.key, self.verts, self.faces, self.uv, self.role, self.slot = {}, [], [], [], [], []

    def vert(self, key, pos):
        i = self.key.get(key)
        if i is None:
            i = self.key[key] = len(self.verts)
            self.verts.append(pos)
        return i

    def tri(self, corners, role, slot):
        """corners: three (key, position, uv)."""
        self.faces.append(tuple(self.vert(k, p) for k, p, _ in corners))
        self.uv.extend(uv for _, _, uv in corners)
        self.role.append(role)
        self.slot.append(slot)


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


def _body(recs, rings, below, report, exact=False):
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

    # vertical stacks: every height that meets at a plan vertex
    stack = [set() for _ in P]
    for h in range(nh):
        stack[ov.org[h]].add(height(ov.left[h]))

    XY = [(float(Fraction(p[0], QDEN)), float(Fraction(p[1], QDEN))) for p in P]
    parts = {}
    per = [_perimeter(r) for r in rings]
    stats = Counter()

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
        z = recs[k]["height"]
        for o, hs in groups:
            for a, b, c in triangulate(P, o, hs):
                part.tri([((v, z), (XY[v][0], XY[v][1], z), XY[v]) for v in (a, b, c)], "roof", "roof")
                part.tri([((v, z_out), (XY[v][0], XY[v][1], z_out), XY[v]) for v in (a, c, b)], "bottom", "roof")
                stats["roof_tris"] += 1
        stats["regions"] += 1

    for h in range(0, nh, 2):
        zl, zr = height(ov.left[h]), height(ov.left[h + 1])
        if zl == zr:
            continue
        hi_he = h if zl > zr else h + 1
        lo, hi = min(zl, zr), max(zl, zr)
        k = owner[ov.left[hi_he]]
        u, v = ov.org[hi_he], ov.dst(hi_he)
        refs = sorted(e for kk, e in origin_of.get((P[u], P[v]) if P[u] < P[v] else (P[v], P[u]), ()) if kk == k)
        if refs:
            su, sv = _facade_s(rings[k], per[k][0], refs[0], P[u], P[v])
        else:
            su, sv = 0.0, math.dist(XY[u], XY[v])
            stats["walls_off_ring"] += 1
        chain_u = [lo] + sorted(z for z in stack[u] if lo < z < hi) + [hi]
        chain_v = [lo] + sorted(z for z in stack[v] if lo < z < hi) + [hi]
        part = parts.setdefault(k, _Part())
        left = [(z, u, su) for z in chain_u]
        right = [(z, v, sv) for z in chain_v]
        for tri in _ladder(left, right):
            part.tri([((w, z), (XY[w][0], XY[w][1], z), (s, z)) for z, w, s in tri], "wall", "wall")
        stats["walls"] += 1
    for key, value in noding.items():
        stats[key] = value
    return ov, owner, parts, stats


# ------------------------------------------------------------------ public: plain Python
def mesh_district(data, view=None, facade=None):
    """Meshes of every building of data, in metres relative to an integer origin.

    Returns a dict:
      origin     (x, y) of the local zero in the input frame (integer metres)
      buildings  one entry per structure that keeps at least one face:
                 id, index (record), label, source, height, height_from,
                 verts [(x, y, z)], faces [(i, j, k)] counter-clockwise seen from outside,
                 uv (three per face: facade metres (s, z) on walls, plan metres on roofs),
                 role and slot per face, source_id per face (the owner of the face)
      absorbed   ids whose footprint lies wholly under higher structures (no own faces)
      skipped    ids of records that could not be used
      report     text lines; stats counts
    """
    report, skipped = [], []
    recs = _records(data, report, skipped)
    origin = _origin(recs, view)
    recs, rings = _rings(recs, origin, report, skipped)
    below = BELOW
    out = dict(origin=origin, frame="city-local: x east, y north, z up, metres", buildings=[], absorbed=[],
               skipped=skipped, report=report, stats={})
    if not recs:
        report.append("no usable structures")
        return out
    try:
        ov, owner, parts, stats = _body(recs, rings, below, report)
    except DistrictError as exc:                    # never seen in the fuzz runs; kept as a guard
        report.append("snap-rounded body failed (%s); exact overlay used" % exc)
        ov, owner, parts, stats = _body(recs, rings, below, report, exact=True)
    triangles = 0
    for k, rec in enumerate(recs):
        part = parts.get(k)
        if part is None:
            out["absorbed"].append(rec["id"])
            continue
        triangles += len(part.faces)
        out["buildings"].append(dict(
            id=rec["id"], index=rec["index"], label=rec["label"], source=rec["source"], height=rec["height"],
            height_from=rec["height_from"], verts=part.verts, faces=part.faces, uv=part.uv, role=part.role,
            slot=part.slot, source_id=[rec["id"]] * len(part.faces)))
    if out["absorbed"]:
        report.append("%d structures lie wholly under higher ones: %s" % (len(out["absorbed"]), ", ".join(out["absorbed"])))
    out["stats"] = dict(structures=len(recs), buildings=len(out["buildings"]), triangles=triangles,
                        vertices=sum(len(b["verts"]) for b in out["buildings"]), overlay_vertices=len(ov.pts),
                        overlay_edges=len(ov.edges), faces=len(ov.faces), walls=stats["walls"],
                        regions=stats["regions"], crossings=stats["crossings"], noding=stats["mode"],
                        rounded=stats["rounded"], walls_off_ring=stats["walls_off_ring"],
                        slots=sorted({s for b in out["buildings"] for s in b["slot"]}))
    return out


# ------------------------------------------------------------------ public: Blender
def _flat(seq):
    return [c for item in seq for c in item]


def _own_material(bpy, name, colour):
    mat = bpy.data.materials.get(name)
    if mat is not None:
        return mat
    mat = bpy.data.materials.new(name)
    try:
        mat.use_nodes = True
    except (AttributeError, TypeError):
        pass
    nt = mat.node_tree
    nt.nodes.clear()
    out = nt.nodes.new("ShaderNodeOutputMaterial")
    bsdf = nt.nodes.new("ShaderNodeBsdfDiffuse")
    bsdf.inputs["Color"].default_value = colour
    nt.links.new(bsdf.outputs[0], out.inputs["Surface"])
    mat.diffuse_color = colour
    return mat


def district_materials(bpy, library, slots):
    """One datablock per slot, shared by every building; the room library is reused, never edited."""
    mats = {}
    for slot in slots:
        name = LIBRARY.get(slot)
        if name and library.get(name) is not None:
            mats[slot] = library[name]
        else:
            mats[slot] = _own_material(bpy, "03_d_" + slot, (0.18, 0.18, 0.19, 1.0))
    return mats


def build_district(ctx, data, view=None, facade=None):
    """Create one object per building in ctx["collection"]; identical for every stage."""
    bpy, spec, coll = ctx["bpy"], ctx["spec"], ctx["collection"]
    if ctx["stage"] not in spec["panes"]["states"]:
        raise ValueError("unknown stage %r" % ctx["stage"])
    res = mesh_district(data, view, facade)
    mats = district_materials(bpy, ctx.get("materials") or {}, res["stats"].get("slots", []))
    root = bpy.data.objects.new("03_district", None)
    coll.objects.link(root)
    root["03_origin"] = [float(v) for v in res["origin"]]
    root["03_frame"] = res["frame"]
    objects = 1
    for b in res["buildings"]:
        name = "03_d%04d" % b["index"]
        me = bpy.data.meshes.new(name)
        me.from_pydata(b["verts"], [], b["faces"])
        slots = sorted(set(b["slot"]))
        for s in slots:
            me.materials.append(mats[s])
        me.polygons.foreach_set("material_index", [slots.index(s) for s in b["slot"]])
        me.polygons.foreach_set("use_smooth", [False] * len(b["faces"]))
        uv = me.uv_layers.new(name="UVMap")
        uv.data.foreach_set("uv", _flat(b["uv"]))
        me.update()
        ob = bpy.data.objects.new(name, me)
        coll.objects.link(ob)
        ob.parent = root
        ob["03_source_id"] = b["id"]
        ob["03_source"] = b["source"]
        ob["03_height"] = float(b["height"])
        objects += 1
    for line in res["report"]:
        print("03_district:", line)
    return dict(path="district", buildings=len(res["buildings"]), objects=objects,
                materials=len({id(m) for m in mats.values()}), triangles=res["stats"].get("triangles", 0),
                origin=res["origin"], report=list(res["report"]))
