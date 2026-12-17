"""Offline QA for unit 02 without Blender.

Mesh checks, contact distances, the contract camera, a small ray tracer with
refraction through closed panes and straight passage through optical planes,
an exact plan-section visibility analysis with mirror rays in plan,
Blender-style split normals, a
thin-plate model of the material 07 glass response, the round 3 close-up
camera with its near clip and the mirror ball, and a minimal bpy stand-in
for build(ctx). Standard library only. None of this is a substitute for a
render review.
"""
import importlib.util
import math
import sys
from collections import Counter
from pathlib import Path

sys.dont_write_bytecode = True
HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT / "core"))
import contract  # noqa: E402

SPEC = contract.SPEC
SENSOR, LENS = SPEC["camera"]["sensor"], SPEC["camera"]["lens"]
INF = float("inf")


def load_build():
    loader = importlib.util.spec_from_file_location("unit_02_build", HERE / "build.py")
    module = importlib.util.module_from_spec(loader)
    loader.loader.exec_module(module)
    return module


def sub(a, b):
    return (a[0] - b[0], a[1] - b[1], a[2] - b[2])


def dot(a, b):
    return a[0] * b[0] + a[1] * b[1] + a[2] * b[2]


def cross(a, b):
    return (a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0])


def unit(a):
    d = math.sqrt(dot(a, a))
    return (a[0] / d, a[1] / d, a[2] / d)


def newell(pts):
    n = [0.0, 0.0, 0.0]
    for (x0, y0, z0), (x1, y1, z1) in zip(pts, pts[1:] + pts[:1]):
        n[0] += (y0 - y1) * (z0 + z1)
        n[1] += (z0 - z1) * (x0 + x1)
        n[2] += (x0 - x1) * (y0 + y1)
    return tuple(n)


def _axes(n):
    k = max(range(3), key=lambda i: abs(n[i]))
    return ((1, 2), (2, 0), (0, 1))[k]


def triangulate(pts):
    """Ear clipping of a planar polygon; triangles keep the polygon orientation."""
    if len(pts) == 3:
        return [(0, 1, 2)]
    a, b = _axes(newell(pts))
    p2 = [(p[a], p[b]) for p in pts]
    area = sum(x0 * y1 - x1 * y0 for (x0, y0), (x1, y1) in zip(p2, p2[1:] + p2[:1]))
    s = 1.0 if area > 0 else -1.0

    def turn(i, j, k):
        (x0, y0), (x1, y1), (x2, y2) = p2[i], p2[j], p2[k]
        return s * ((x1 - x0) * (y2 - y0) - (y1 - y0) * (x2 - x0))

    idx, tris = list(range(len(pts))), []
    while len(idx) > 3:
        m = len(idx)
        for i in range(m):
            i0, i1, i2 = idx[i - 1], idx[i], idx[(i + 1) % m]
            if turn(i0, i1, i2) <= 1e-18:
                continue
            if any(turn(i0, i1, j) >= 0 and turn(i1, i2, j) >= 0 and turn(i2, i0, j) >= 0
                   for j in idx if j not in (i0, i1, i2)):
                continue
            tris.append((i0, i1, i2))
            idx.pop(i)
            break
        else:
            raise ValueError("ear clipping failed")
    tris.append(tuple(idx))
    return tris


def mesh_report(verts, faces):
    """Closed, consistently wound, outward, planar, no degenerate faces, no loose or doubled vertices."""
    directed = Counter((a, b) for f in faces for a, b in zip(f, f[1:] + f[:1]))
    bad = sum(1 for (a, b), c in directed.items() if c != 1 or directed.get((b, a)) != 1)
    used = {k for f in faces for k in f}
    volume, planarity, min_area = 0.0, 0.0, INF
    for f in faces:
        pts = [verts[k] for k in f]
        n = newell(pts)
        area = math.sqrt(dot(n, n)) / 2
        min_area = min(min_area, area)
        nu = unit(n)
        d = dot(nu, pts[0])
        planarity = max(planarity, max(abs(dot(nu, p) - d) for p in pts))
        for i, j, k in triangulate(pts):
            volume += dot(pts[i], cross(pts[j], pts[k])) / 6
    doubled = len(verts) - len({tuple(round(c, 9) for c in v) for v in verts})
    return {"bad_edges": bad, "loose": len(verts) - len(used), "volume": volume,
            "planarity": planarity, "min_area": min_area, "doubled": doubled,
            "tris": sum(len(f) - 2 for f in faces)}


class Solid:
    def __init__(self, part):
        self.part, self.name, self.role = part, part["name"], part["role"]
        v = part["verts"]
        self.verts = v
        self.lo = tuple(min(p[i] for p in v) for i in range(3))
        self.hi = tuple(max(p[i] for p in v) for i in range(3))
        self.faces, self.tris = [], []
        edges = set()
        for f in part["faces"]:
            pts = [v[k] for k in f]
            n = unit(newell(pts))
            tri = [(pts[i], pts[j], pts[k]) for i, j, k in triangulate(pts)]
            self.faces.append((n, dot(n, pts[0]), tri))
            for a, b, c in tri:
                self.tris.append((a, sub(b, a), sub(c, a), n))
            edges.update((min(a, b), max(a, b)) for a, b in zip(f, f[1:] + f[:1]))
        self.edges = [(v[a], v[b]) for a, b in sorted(edges)]


def boxes_near(a, b, gap):
    return all(a.lo[i] - gap <= b.hi[i] and b.lo[i] - gap <= a.hi[i] for i in range(3))


def _tri2d_overlap(t1, t2, eps=1e-12):
    for tri in (t1, t2):
        for k in range(3):
            (x0, y0), (x1, y1) = tri[k], tri[(k + 1) % 3]
            nx, ny = y0 - y1, x1 - x0
            p1 = [nx * x + ny * y for x, y in t1]
            p2 = [nx * x + ny * y for x, y in t2]
            if max(p1) <= min(p2) + eps or max(p2) <= min(p1) + eps:
                return False
    return True


def coincident_faces(A, B, tol=1e-7):
    """Coplanar faces of two solids that overlap with positive area."""
    found = 0
    for na, da, ta in A.faces:
        for nb, db, tb in B.faces:
            c = dot(na, nb)
            if abs(c) < 1 - 1e-9 or abs(da - (db if c > 0 else -db)) > tol:
                continue
            a, b = _axes(na)
            pa = [[(p[a], p[b]) for p in t] for t in ta]
            pb = [[(p[a], p[b]) for p in t] for t in tb]
            found += any(_tri2d_overlap(x, y) for x in pa for y in pb)
    return found


def _segment_hits(p, q, tri, eps=1e-12):
    a, e1, e2, _ = tri
    d = sub(q, p)
    h = cross(d, e2)
    det = dot(e1, h)
    if abs(det) < 1e-20:
        return False
    f = 1.0 / det
    s = sub(p, a)
    u = f * dot(s, h)
    if u <= eps or u >= 1 - eps:
        return False
    qv = cross(s, e1)
    v = f * dot(d, qv)
    if v <= eps or u + v >= 1 - eps:
        return False
    t = f * dot(e2, qv)
    return eps < t < 1 - eps


def inside(point, S):
    d = unit((0.2672612, 0.5345225, 0.8017837))
    far = (point[0] + 50 * d[0], point[1] + 50 * d[1], point[2] + 50 * d[2])
    return sum(_segment_hits(point, far, t) for t in S.tris) % 2 == 1


def intersecting(A, B):
    """Edge-through-face or containment between two closed solids."""
    for X, Y in ((A, B), (B, A)):
        for p, q in X.edges:
            if any(_segment_hits(p, q, t) for t in Y.tris):
                return True
    return inside(A.verts[0], B) or inside(B.verts[0], A)


def _point_tri(p, a, b, c):
    """Distance from p to triangle abc (Ericson, Real-Time Collision Detection 5.1.5)."""
    ab, ac, ap = sub(b, a), sub(c, a), sub(p, a)
    d1, d2 = dot(ab, ap), dot(ac, ap)
    if d1 <= 0 and d2 <= 0:
        return math.dist(p, a)
    bp = sub(p, b)
    d3, d4 = dot(ab, bp), dot(ac, bp)
    if d3 >= 0 and d4 <= d3:
        return math.dist(p, b)
    vc = d1 * d4 - d3 * d2
    if vc <= 0 and d1 >= 0 and d3 <= 0:
        v = d1 / (d1 - d3)
        return math.dist(p, (a[0] + v * ab[0], a[1] + v * ab[1], a[2] + v * ab[2]))
    cp = sub(p, c)
    d5, d6 = dot(ab, cp), dot(ac, cp)
    if d6 >= 0 and d5 <= d6:
        return math.dist(p, c)
    vb = d5 * d2 - d1 * d6
    if vb <= 0 and d2 >= 0 and d6 <= 0:
        w = d2 / (d2 - d6)
        return math.dist(p, (a[0] + w * ac[0], a[1] + w * ac[1], a[2] + w * ac[2]))
    va = d3 * d6 - d5 * d4
    if va <= 0 and (d4 - d3) >= 0 and (d5 - d6) >= 0:
        w = (d4 - d3) / ((d4 - d3) + (d5 - d6))
        return math.dist(p, (b[0] + w * (c[0] - b[0]), b[1] + w * (c[1] - b[1]), b[2] + w * (c[2] - b[2])))
    den = 1.0 / (va + vb + vc)
    v, w = vb * den, vc * den
    return math.dist(p, (a[0] + ab[0] * v + ac[0] * w, a[1] + ab[1] * v + ac[1] * w,
                         a[2] + ab[2] * v + ac[2] * w))


def _seg_seg(p1, q1, p2, q2):
    d1, d2, r = sub(q1, p1), sub(q2, p2), sub(p1, p2)
    a, e, f = dot(d1, d1), dot(d2, d2), dot(d2, r)
    c, b = dot(d1, r), dot(d1, d2)
    den = a * e - b * b
    s = min(1.0, max(0.0, (b * f - c * e) / den)) if den > 1e-24 else 0.0
    t = (b * s + f) / e
    if t < 0:
        t, s = 0.0, min(1.0, max(0.0, -c / a))
    elif t > 1:
        t, s = 1.0, min(1.0, max(0.0, (b - c) / a))
    x = (p1[0] + d1[0] * s, p1[1] + d1[1] * s, p1[2] + d1[2] * s)
    y = (p2[0] + d2[0] * t, p2[1] + d2[1] * t, p2[2] + d2[2] * t)
    return math.dist(x, y)


def clearance(A, B, near=0.002):
    """Exact gap between two disjoint solids, or `near` when it is at least that."""
    lo = tuple(max(A.lo[i], B.lo[i]) - near for i in range(3))
    hi = tuple(min(A.hi[i], B.hi[i]) + near for i in range(3))

    def keep(points):
        return all(min(p[i] for p in points) <= hi[i] and max(p[i] for p in points) >= lo[i]
                   for i in range(3))
    best = near
    for X, Y in ((A, B), (B, A)):
        tris = [(a, (a[0] + e1[0], a[1] + e1[1], a[2] + e1[2]), (a[0] + e2[0], a[1] + e2[1], a[2] + e2[2]))
                for a, e1, e2, _ in Y.tris]
        tris = [t for t in tris if keep(t)]
        for p in X.verts:
            if keep([p]):
                for t in tris:
                    best = min(best, _point_tri(p, *t))
    ea = [e for e in A.edges if keep(e)]
    eb = [e for e in B.edges if keep(e)]
    for p, q in ea:
        for r, s in eb:
            best = min(best, _seg_seg(p, q, r, s))
    return best


def project(frame, p, aspect):
    """Normalised image position (x right, y down) of a world point, and its depth."""
    x, y, z, shift = contract.pose(frame)
    depth = p[1] - y
    return (0.5 - shift + (p[0] - x) / depth * LENS / SENSOR,
            0.5 - (p[2] - z) / depth * LENS * aspect / SENSOR, depth)


def camera_ray(frame, sx, sy, aspect):
    x, y, z, shift = contract.pose(frame)
    return (x, y, z), unit(((sx - 0.5 + shift) * SENSOR / LENS, 1.0, (0.5 - sy) * SENSOR / (aspect * LENS)))


def fresnel(cos_i, n=1.52):
    """Unpolarised reflectance of a dielectric interface entered from air."""
    sin_t = math.sqrt(max(0.0, 1 - cos_i * cos_i)) / n
    cos_t = math.sqrt(1 - sin_t * sin_t)
    rs = ((cos_i - n * cos_t) / (cos_i + n * cos_t)) ** 2
    rp = ((n * cos_i - cos_t) / (n * cos_i + cos_t)) ** 2
    return (rs + rp) / 2


def plate(cos_i, n=1.52):
    """One surface as the 07 glass answers it: a whole pane, two interfaces, incoherent."""
    r = fresnel(cos_i, n)
    return 2 * r / (1 + r)


def stack(r, count):
    """Reflectance of `count` identical non-absorbing plates of reflectance r, incoherent."""
    return count * r / (1 + (count - 1) * r) if count else 0.0


class Scene:
    def __init__(self, solids):
        self.solids = solids

    def first(self, o, d, tmin=1e-9):
        inv = tuple(1.0 / c if c else INF for c in d)
        best = None
        for s in self.solids:
            t0, t1 = 0.0, INF
            for i in range(3):
                if d[i] == 0:
                    if not s.lo[i] <= o[i] <= s.hi[i]:
                        break
                    continue
                a, b = (s.lo[i] - o[i]) * inv[i], (s.hi[i] - o[i]) * inv[i]
                t0, t1 = max(t0, min(a, b)), min(t1, max(a, b))
                if t1 < t0:
                    break
            else:
                for a, e1, e2, n in s.tris:
                    h = cross(d, e2)
                    det = dot(e1, h)
                    if abs(det) < 1e-20:
                        continue
                    f = 1.0 / det
                    sv = sub(o, a)
                    u = f * dot(sv, h)
                    if u < 0 or u > 1:
                        continue
                    q = cross(sv, e1)
                    v = f * dot(d, q)
                    if v < 0 or u + v > 1:
                        continue
                    t = f * dot(e2, q)
                    if t > tmin and (best is None or t < best[0]):
                        best = (t, s, n)
        return best

    def trace(self, o, d, ior=1.52, limit=16):
        """Follow the ray through glass: refracted by closed panes, straight through open planes.

        Returns (end, events, final direction); an event is (name, entering, cos_i),
        entering is None for an optical plane."""
        events = []
        for _ in range(limit):
            hit = self.first(o, d)
            if hit is None:
                return "miss", events, d
            t, s, n = hit
            p = (o[0] + t * d[0], o[1] + t * d[1], o[2] + t * d[2])
            if s.role != "glass":
                return s.role, events, d
            if not s.part.get("closed", True):
                events.append((s.name, None, abs(dot(d, n))))
                o = (p[0] + 1e-7 * d[0], p[1] + 1e-7 * d[1], p[2] + 1e-7 * d[2])
                continue
            entering = dot(d, n) < 0
            eta = 1 / ior if entering else ior
            nn = n if entering else (-n[0], -n[1], -n[2])
            cos_i = -dot(d, nn)
            k = 1 - eta * eta * (1 - cos_i * cos_i)
            if k < 0:
                return "tir", events, d
            events.append((s.name, entering, cos_i))
            c = eta * cos_i - math.sqrt(k)
            d = unit((eta * d[0] + c * nn[0], eta * d[1] + c * nn[1], eta * d[2] + c * nn[2]))
            o = (p[0] + 1e-7 * d[0], p[1] + 1e-7 * d[1], p[2] + 1e-7 * d[2])
        return "limit", events, d


def open_edges(faces):
    """Directed edges without a reversed partner: the boundary of an open surface."""
    directed = {(a, b) for f in faces for a, b in zip(f, f[1:] + f[:1])}
    return sorted((a, b) for a, b in directed if (b, a) not in directed)


def crosses(A, B):
    """An edge of one solid or plane passes through a face of the other."""
    return any(_segment_hits(p, q, t) for X, Y in ((A, B), (B, A)) for p, q in X.edges for t in Y.tris)


def corner_normals(part):
    """Split normals as Blender computes them: a flat face keeps its own normal on every
    corner; a smooth corner averages, weighted by corner angle, the faces around the
    vertex that are reachable across smooth edges (an edge next to a flat face is sharp)."""
    v, faces, smooth = part["verts"], part["faces"], part["smooth"]
    fn = [unit(newell([v[k] for k in f])) for f in faces]
    edge_faces = {}
    for fi, f in enumerate(faces):
        for a, b in zip(f, f[1:] + f[:1]):
            edge_faces.setdefault((min(a, b), max(a, b)), []).append(fi)

    def angle(fi, vk):
        f = faces[fi]
        j = f.index(vk)
        a, b = sub(v[f[j - 1]], v[vk]), sub(v[f[(j + 1) % len(f)]], v[vk])
        return math.acos(max(-1.0, min(1.0, dot(unit(a), unit(b)))))

    out = []
    for fi, f in enumerate(faces):
        corners = []
        for vk in f:
            if not smooth[fi]:
                corners.append(fn[fi])
                continue
            fan, todo = {fi}, [fi]
            while todo:
                g = faces[todo.pop()]
                j = g.index(vk)
                for nb in (g[j - 1], g[(j + 1) % len(g)]):
                    shared = edge_faces[(min(vk, nb), max(vk, nb))]
                    if len(shared) == 2 and all(smooth[h] for h in shared):
                        for h in shared:
                            if h not in fan:
                                fan.add(h)
                                todo.append(h)
            acc = [0.0, 0.0, 0.0]
            for h in fan:
                w = angle(h, vk)
                acc = [acc[i] + w * fn[h][i] for i in range(3)]
            corners.append(unit(tuple(acc)))
        out.append(corners)
    return out


# Plan section: posts, gaskets, seals and optical planes are vertical in the
# picture, so one horizontal slice decides every row of a column exactly.

def slice_z(part, z):
    """Section of a part by the plane z: [((x0, y0), (x1, y1), face index)]."""
    out, v = [], part["verts"]
    for fi, f in enumerate(part["faces"]):
        pts = [v[k] for k in f]
        if any(abs(p[2] - z) < 1e-9 for p in pts):
            raise ValueError("slice height %.6f touches a vertex of %s" % (z, part["name"]))
        hits = []
        for p, q in zip(pts, pts[1:] + pts[:1]):
            if (p[2] - z) * (q[2] - z) < 0:
                t = (z - p[2]) / (q[2] - p[2])
                hits.append((p[0] + t * (q[0] - p[0]), p[1] + t * (q[1] - p[1])))
        hits.sort()
        out += [(a, b, fi) for a, b in zip(hits[::2], hits[1::2])]
    return out


class Plan:
    """Exact visibility from a camera position in plan, parameterised by the point
    xi where a ray crosses the glass line y=0."""
    def __init__(self, parts, z):
        self.segs = [(a, b, part, fi) for part in parts for a, b, fi in slice_z(part, z)]

    def signature(self):
        return sorted((part["name"], fi, round(a[0], 12), round(a[1], 12), round(b[0], 12), round(b[1], 12))
                      for a, b, part, fi in self.segs)

    def intervals(self, cam, lo, hi, extra=()):
        """Elementary intervals (xi0, xi1, hits) of [lo, hi]; hits are (t, point, segment)
        in ray order, so the ray of every xi inside meets exactly these segments.
        `extra` adds cuts, for example at a post axis."""
        cx, cy = cam

        def xi(p):
            return cx + (p[0] - cx) * -cy / (p[1] - cy)
        shadows, cuts = [], {lo, hi} | {c for c in extra if lo < c < hi}
        for seg in self.segs:
            a, b = sorted((xi(seg[0]), xi(seg[1])))
            if b > lo and a < hi:
                shadows.append((a, b, seg))
                cuts.update(c for c in (a, b) if lo < c < hi)
        cuts = sorted(cuts)
        out = []
        for x0, x1 in zip(cuts, cuts[1:]):
            if x1 - x0 < 1e-12:
                continue
            xm = (x0 + x1) / 2
            dx, dy = xm - cx, -cy
            hits = []
            for a, b, seg in shadows:
                if a < xm < b:
                    (px, py), (qx, qy) = seg[0], seg[1]
                    ex, ey = qx - px, qy - py
                    den = dx * ey - dy * ex
                    t = ((px - cx) * ey - (py - cy) * ex) / den
                    hits.append((t, (cx + t * dx, cy + t * dy), seg))
            hits.sort(key=lambda h: h[0])
            out.append((x0, x1, hits))
        return out

    def ray(self, o, d, skip=None):
        """First segment of the slice that the ray o + t d (t > 0) meets in plan: (t, segment) or
        None. `skip` is the (part, face index) the ray leaves, for example a mirror direction."""
        best = None
        for seg in self.segs:
            if skip is not None and seg[2] is skip[0] and seg[3] == skip[1]:
                continue
            (px, py), (qx, qy) = seg[0], seg[1]
            ex, ey = qx - px, qy - py
            den = d[0] * ey - d[1] * ex
            if den == 0:
                continue
            t = ((px - o[0]) * ey - (py - o[1]) * ex) / den
            s = ((px - o[0]) * d[1] - (py - o[1]) * d[0]) / den
            if t > 1e-9 and 0 <= s <= 1 and (best is None or t < best[0]):
                best = (t, seg)
        return best


def classify(hits):
    """(first role, optical planes before the end, end): end is 'room' or an opaque role."""
    planes = 0
    for _, _, seg in hits:
        part = seg[2]
        if part["role"] == "glass" and not part.get("closed", True):
            planes += 1
            continue
        return (hits[0][2][2]["role"], planes, part["role"])
    return (hits[0][2][2]["role"] if hits else "room", planes, "room")


def screen(frame, xi, width):
    """Pixel column position of the point (xi, 0) at image width `width`."""
    x, y, _, shift = contract.pose(frame)
    return width * (0.5 - shift + (xi - x) / -y * LENS / SENSOR)


# Round 3: the optional close-up 289..432 (home only). The camera comes from
# core/extension.py when the base has it, otherwise from the move as written in
# the round 3 brief with the same constants. Measurement only: build(ctx) never
# creates or moves a camera.

CLOSEUP_CLIP = 0.012    # core/proof.py --closeup; the main film keeps clip_start 0.04
BRIEF = {"marks": {"hold": 288, "closeup_last": 432},          # round 3 brief, for an older spec
         "closeup": {"end_xyz": (3.465, 1.842, 1.36), "end_lens_mm": 51, "arc_xz": (-0.30, 0.09)},
         "hero": {"center": (3.40, 2.38, 1.34), "radius": 0.085}}
CONT = {key: (SPEC.get("continuity") or {}).get(key, value) for key, value in BRIEF.items()}
HOLD, LAST = CONT["marks"]["hold"], CONT["marks"]["closeup_last"]
HERO, HERO_R = tuple(CONT["hero"]["center"]), CONT["hero"]["radius"]


def _extension():
    path = ROOT / "core" / "extension.py"
    if not path.exists() or "continuity" not in SPEC:
        return None
    loader = importlib.util.spec_from_file_location("core_extension_seen_by_02", path)
    module = importlib.util.module_from_spec(loader)
    loader.loader.exec_module(module)
    return module


EXTENSION = _extension()


def brief_camera(frame):
    """The close-up as the round 3 brief writes it: from pose(hold) to end_xyz along an arc,
    the distance to the ball shrinking geometrically, the axis turning to the ball, 32 -> 51 mm."""
    x, y, z, shift = contract.pose(HOLD)
    a = (x, y, z)
    if frame <= HOLD:
        return a, (0.0, 1.0, 0.0), shift, LENS
    b, (dx, dz) = tuple(CONT["closeup"]["end_xyz"]), CONT["closeup"]["arc_xz"]
    t = (frame - HOLD) / (LAST - HOLD)
    u = t * t * t * (10 - 15 * t + 6 * t * t)
    d0, d1 = math.dist(a, HERO), math.dist(b, HERO)
    p = (d0 - d0 * (d1 / d0) ** u) / (d0 - d1)
    bend = math.sin(math.pi * p) ** 2
    eye = (a[0] + (b[0] - a[0]) * p + dx * bend, a[1] + (b[1] - a[1]) * p, a[2] + (b[2] - a[2]) * p + dz * bend)
    k = 1 - (1 - u) ** 4
    h = unit(sub(HERO, eye))
    forward = unit((k * h[0], 1 - k + k * h[1], k * h[2]))
    return eye, forward, shift * (1 - k), LENS + (CONT["closeup"]["end_lens_mm"] - LENS) * u


def closeup_camera(frame):
    """Eye, unit axis, shift_x and lens of the close-up at a frame in [hold, last], fractions allowed."""
    if not HOLD <= frame <= LAST:
        raise ValueError("frame %r outside the close-up" % (frame,))
    if EXTENSION is None:
        return brief_camera(frame)
    eye, forward, shift, lens, _ = EXTENSION.camera_at(frame)
    return tuple(eye), tuple(forward), shift, lens


def closeup_basis(frame):
    eye, forward, shift, lens = closeup_camera(frame)
    right = unit(cross(forward, (0.0, 0.0, 1.0)))
    return eye, forward, right, cross(right, forward), shift, lens


def closeup_ray(frame, u, v, aspect=16 / 9):
    """Pixel ray at image fraction (u, v) from the top left. The direction has a unit component
    along the axis, so the ray parameter of a point is its depth, the quantity clip_start cuts."""
    eye, forward, right, up, shift, lens = closeup_basis(frame)
    s = SENSOR / lens
    a, b = (u - 0.5 + shift) * s, (0.5 - v) * s / aspect
    return eye, tuple(f + a * r + b * w for f, r, w in zip(forward, right, up))


def closeup_project(frame, p, aspect=16 / 9):
    """Image fraction (u, v) from the top left and depth of a world point; u, v as project_uv."""
    eye, forward, right, up, shift, lens = closeup_basis(frame)
    d = sub(p, eye)
    depth = dot(forward, d)
    scale = lens / (SENSOR * depth)
    return 0.5 - shift + dot(right, d) * scale, 0.5 - dot(up, d) * scale * aspect, depth


def sphere_hit(o, d, centre=HERO, radius=HERO_R):
    """First intersection of the ray o + t d with the ball, or None."""
    off = sub(o, centre)
    b, c = dot(d, off), dot(off, off) - radius * radius
    a = dot(d, d)
    disc = b * b - a * c
    if disc < 0:
        return None
    t = (-b - math.sqrt(disc)) / a
    return t if t > 0 else None


def mirror_ray(frame, u, v, aspect=16 / 9):
    """Ray leaving a perfect mirror ball for pixel (u, v): (point, unit direction) or None,
    the same geometry as reflection_ray of core/extension.py."""
    eye, d = closeup_ray(frame, u, v, aspect)
    d = unit(d)
    t = sphere_hit(eye, d)
    if t is None:
        return None
    hit = (eye[0] + t * d[0], eye[1] + t * d[1], eye[2] + t * d[2])
    n = unit(sub(hit, HERO))
    k = 2 * dot(d, n)
    return hit, (d[0] - k * n[0], d[1] - k * n[1], d[2] - k * n[2])


def silhouette(eye, centre=HERO, radius=HERO_R, count=8):
    """Points of the ball outline seen from the eye: where rays from the eye graze the sphere."""
    c = sub(centre, eye)
    dist2 = dot(c, c)
    axis = unit(c)
    side = unit(cross(axis, (0.0, 0.0, 1.0)))
    top = cross(side, axis)
    back = radius * radius / math.sqrt(dist2)              # from the centre towards the eye
    ring = radius * math.sqrt(1 - radius * radius / dist2)
    out = []
    for k in range(count):
        a = 2 * math.pi * k / count
        out.append(tuple(centre[i] - back * axis[i] + ring * (math.cos(a) * side[i] + math.sin(a) * top[i])
                         for i in range(3)))
    return out


def refract(d, n, eta):
    """Snell refraction of the unit direction d at a surface with unit normal n facing the ray,
    eta = n_from / n_to; None for total internal reflection."""
    c = -dot(d, n)
    k = 1 - eta * eta * (1 - c * c)
    if k < 0:
        return None
    m = eta * c - math.sqrt(k)
    return unit((eta * d[0] + m * n[0], eta * d[1] + m * n[1], eta * d[2] + m * n[2]))


def segment_gap(p, q, solid, best=INF):
    """Exact distance from segment pq to a solid (0 when it pierces a face), or `best` if that is smaller."""
    lo = [min(p[i], q[i]) for i in range(3)]
    hi = [max(p[i], q[i]) for i in range(3)]
    box = math.sqrt(sum(max(solid.lo[i] - hi[i], lo[i] - solid.hi[i], 0.0) ** 2 for i in range(3)))
    if box >= best:
        return best
    for a, e1, e2, _ in solid.tris:
        b, c = (a[0] + e1[0], a[1] + e1[1], a[2] + e1[2]), (a[0] + e2[0], a[1] + e2[1], a[2] + e2[2])
        if _segment_hits(p, q, (a, e1, e2, None), eps=0.0):
            return 0.0
        best = min(best, _point_tri(p, a, b, c), _point_tri(q, a, b, c),
                   _seg_seg(p, q, a, b), _seg_seg(p, q, b, c), _seg_seg(p, q, c, a))
    return best


def _seg_rect(a, b, w, h):
    """Distance in pixels from the image segment ab to the frame [0, w] x [0, h]; 0 if they meet."""
    def inside(p):
        return 0 <= p[0] <= w and 0 <= p[1] <= h

    def turn(o, a, b):
        return (a[0] - o[0]) * (b[1] - o[1]) - (a[1] - o[1]) * (b[0] - o[0])

    def to_segment(p):
        ab = (b[0] - a[0], b[1] - a[1])
        t = ((p[0] - a[0]) * ab[0] + (p[1] - a[1]) * ab[1]) / max(1e-300, ab[0] ** 2 + ab[1] ** 2)
        t = min(1.0, max(0.0, t))
        return math.hypot(a[0] + t * ab[0] - p[0], a[1] + t * ab[1] - p[1])
    if inside(a) or inside(b):
        return 0.0
    corners = [(0, 0), (w, 0), (w, h), (0, h)]
    for c, d in zip(corners, corners[1:] + corners[:1]):
        if turn(a, b, c) * turn(a, b, d) < 0 and turn(c, d, a) * turn(c, d, b) < 0:
            return 0.0
    gaps = [to_segment(c) for c in corners]
    gaps += [math.hypot(max(-p[0], 0.0, p[0] - w), max(-p[1], 0.0, p[1] - h)) for p in (a, b)]
    return min(gaps)


def frame_gap(frame, solid, width, clip=CLOSEUP_CLIP, aspect=16 / 9):
    """Pixels between the close-up frame and the projection of a solid in front of the near clip
    (edges clipped at that depth); 0 when any of it is in the frame, inf when all of it is clipped."""
    eye, forward, right, up, shift, lens = closeup_basis(frame)
    height = width / aspect
    best = INF
    for p, q in solid.edges:
        dp, dq = dot(forward, sub(p, eye)), dot(forward, sub(q, eye))
        if dp < clip and dq < clip:
            continue
        if dp < clip:
            p = tuple(p[i] + (q[i] - p[i]) * (clip - dp) / (dq - dp) for i in range(3))
        elif dq < clip:
            q = tuple(q[i] + (p[i] - q[i]) * (clip - dq) / (dp - dq) for i in range(3))
        a, b = (closeup_project(frame, x, aspect)[:2] for x in (p, q))
        best = min(best, _seg_rect((a[0] * width, a[1] * height), (b[0] * width, b[1] * height), width, height))
        if best == 0.0:
            break
    return best


# Minimal bpy stand-in: only bpy.data exists, so any bpy.ops or context use fails.

class _Socket:
    def __init__(self):
        self.default_value = None


class _Sockets(dict):
    def __missing__(self, key):
        self[key] = _Socket()
        return self[key]


class _Node:
    def __init__(self, kind):
        self.type, self.inputs, self.outputs = kind, _Sockets(), _Sockets()
        if kind == "BSDF_PRINCIPLED":
            for key in ("Base Color", "Roughness", "IOR"):
                self.inputs[key]


class _Nodes(list):
    def new(self, idname):
        node = _Node({"ShaderNodeBsdfPrincipled": "BSDF_PRINCIPLED",
                      "ShaderNodeOutputMaterial": "OUTPUT_MATERIAL"}[idname])
        self.append(node)
        return node


class _Links(list):
    def new(self, a, b):
        self.append((a, b))


class _Tree:
    def __init__(self, nodes):
        self.nodes, self.links = _Nodes(nodes), _Links()


class _Material:
    def __init__(self, name, default_tree):
        self.name, self.diffuse_color, self.roughness = name, None, None
        self.node_tree = None
        self._default = default_tree

    @property
    def use_nodes(self):
        return self.node_tree is not None

    @use_nodes.setter
    def use_nodes(self, value):
        if value and self.node_tree is None:
            self.node_tree = _Tree([] if self._default == "empty"
                                   else [_Node("BSDF_PRINCIPLED"), _Node("OUTPUT_MATERIAL")])


class _Polygons:
    def __init__(self, n):
        self.n, self.values = n, {}

    def __len__(self):
        return self.n

    def foreach_set(self, key, values):
        assert len(values) == self.n
        self.values[key] = list(values)


class _Flat:
    def __init__(self):
        self.values = None

    def foreach_set(self, key, values):
        self.values = (key, list(values))


class _UVLayer:
    def __init__(self, name):
        self.name, self.uv = name, _Flat()


class _UVLayers(list):
    def new(self, name):
        layer = _UVLayer(name)
        self.append(layer)
        return layer


class _Mesh:
    def __init__(self, name):
        self.name, self.materials, self.uv_layers, self.updated = name, [], _UVLayers(), False

    def from_pydata(self, verts, edges, faces):
        self.verts, self.faces = [tuple(v) for v in verts], [tuple(f) for f in faces]
        self.polygons = _Polygons(len(faces))

    def update(self):
        self.updated = True


class _Object(dict):
    def __init__(self, name, data):
        super().__init__()
        self.name, self.data, self.location = name, data, None


class _Store(dict):
    def __init__(self, factory):
        super().__init__()
        self.factory = factory

    def new(self, name, *args):
        item = self.factory(name, *args)
        self[name] = item
        return item


class _Data:
    def __init__(self, default_tree):
        self.meshes = _Store(_Mesh)
        self.objects = _Store(_Object)
        self.materials = _Store(lambda name: _Material(name, default_tree))


class FakeBpy:
    """bpy with only `data`; `default_tree` mimics an empty or a default node tree."""
    def __init__(self, default_tree="principled"):
        self.data = _Data(default_tree)


class FakeCollection:
    def __init__(self):
        self.objects = self

    def link(self, obj):
        self.linked = getattr(self, "linked", []) + [obj]


class Untouchable:
    """Stands in for ctx['scene']: any use raises."""
    def __getattr__(self, name):
        raise AssertionError("build(ctx) must not touch the scene: " + name)
