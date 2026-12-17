"""Checks of district.py (round 5) without Blender.

    python units/03-skyline/test_district.py            # unit tests
    python units/03-skyline/test_district.py --fuzz     # random footprints, overlaps and contacts

All footprints here are invented metric shapes around an arbitrary far origin; no map data.
The checkers below (seams, T-junctions, coplanar overlaps, hidden roofs, volume) are written
independently of the module and are first shown to fire on a naive per-footprint extrusion, so a
pass is not a formality. The fake bpy only knows the data API; it cannot show how Blender renders.
"""
import hashlib
import importlib.util
import math
import random
import struct
import sys
import time
import unittest
from collections import Counter
from pathlib import Path
from types import SimpleNamespace

sys.dont_write_bytecode = True
HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]


def _load(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


district = _load("district_03", HERE / "district.py")
contract = _load("contract_03d", ROOT / "core" / "contract.py")
SPEC = contract.SPEC
STATES = SPEC["panes"]["states"]
OFF = (512345.678, 6123456.789)      # far from zero, like projected map coordinates


def sq(x, y, w, h):
    return [[x, y], [x + w, y], [x + w, y + h], [x, y + h]]


def shift(structures, off=OFF):
    return [[s[0], [[x + off[0], y + off[1]] for x, y in s[1]]] + list(s[2:]) for s in structures]


# A pair of towers of different heights on one podium; T1 is flush with two podium edges.
TOWERS = [
    ["P", sq(0, 0, 60, 40), 15.0, "podium", "OSM"],
    ["T1", sq(0, 0, 20, 20), 92.0, "tower", "CTBUH"],
    ["T2", [[35, 12], [52, 15], [49, 32], [32, 29]], 61.0, "tower", "CTBUH"],
]
L_RING = [[0, 0], [25, 0], [25, 10], [10, 10], [10, 30], [0, 30]]
LSHAPE = [["L", L_RING, 27.0, "housing", "estimate"]]
INVERTED = [["L", L_RING[::-1], 27.0, "housing", "estimate"]]          # the same L, clockwise
OVERLAP = [                                                             # partly overlapping bases
    ["A", sq(0, 0, 10, 10), 20.0, "", "OSM"],
    ["B", sq(5, 5, 10, 10), 30.0, "", "OSM"],                           # higher
    ["C", sq(20, 0, 10, 10), 20.0, "", "OSM"],
    ["D", sq(25, 0, 10, 10), 20.0, "", "measured"],                     # equal height: coplanar roofs
]
SHARED = [                                                              # party walls and contacts
    ["R1", sq(0, 0, 10, 12), 12.0, "", "OSM"],
    ["R2", [[10.0003, 0.0], [20, 0], [20, 12], [10.0, 12.0002]], 18.0, "", "OSM"],   # 0.3 mm noise
    ["R3", sq(20, 0, 10, 12), 12.0, "", "OSM"],
    ["R4", sq(30, 12, 6, 6), 9.0, "", "OSM"],                           # touches R3 at one corner
    ["R5", sq(5, 12.0004, 5, 4), 6.0, "", "OSM"],                       # T-contact 0.4 mm off R1
    ["R6", sq(0, -8.002, 8, 8), 7.0, "", "OSM"],                        # 2 mm gap: stays a gap
]
ALL = [shift(TOWERS), shift(LSHAPE), shift(INVERTED), shift(OVERLAP), shift(SHARED)]


# ------------------------------------------------------------------ independent checkers
def triangles(res):
    """Every triangle of every building as three position tuples (district-local metres)."""
    out = []
    for b in res["buildings"]:
        V = b["verts"]
        out += [tuple(V[i] for i in f) for f in b["faces"]]
    return out


def unbalanced_edges(tris):
    """Directed edges that are not matched by the same number of opposite edges (open seams)."""
    cnt = Counter()
    for t in tris:
        for e in ((t[0], t[1]), (t[1], t[2]), (t[2], t[0])):
            cnt[e] += 1
    return [(a, b) for (a, b), k in cnt.items() if k != cnt.get((b, a), 0)]


def t_junctions(tris, eps=1e-7):
    """Vertices lying strictly inside an edge of another triangle (a crack in ray tracing)."""
    verts = {v for t in tris for v in t}
    grid = {}
    for v in verts:
        grid.setdefault((math.floor(v[0]), math.floor(v[1]), math.floor(v[2])), []).append(v)
    edges = {tuple(sorted(e)) for t in tris for e in ((t[0], t[1]), (t[1], t[2]), (t[2], t[0]))}
    found = []
    for a, b in edges:
        d = [b[i] - a[i] for i in range(3)]
        L2 = sum(c * c for c in d)
        lo = [math.floor(min(a[i], b[i]) - eps) for i in range(3)]
        hi = [math.floor(max(a[i], b[i]) + eps) for i in range(3)]
        for gx in range(lo[0], hi[0] + 1):
            for gy in range(lo[1], hi[1] + 1):
                for gz in range(lo[2], hi[2] + 1):
                    for p in grid.get((gx, gy, gz), ()):
                        if p == a or p == b:
                            continue
                        w = [p[i] - a[i] for i in range(3)]
                        t = sum(w[i] * d[i] for i in range(3)) / L2
                        if not 0 < t < 1:
                            continue
                        dist2 = sum((w[i] - t * d[i]) ** 2 for i in range(3))
                        if dist2 < eps * eps:
                            found.append((a, b, p))
    return found


def cross(u, v):
    return (u[1] * v[2] - u[2] * v[1], u[2] * v[0] - u[0] * v[2], u[0] * v[1] - u[1] * v[0])


def normal(t):
    u = [t[1][i] - t[0][i] for i in range(3)]
    v = [t[2][i] - t[0][i] for i in range(3)]
    n = cross(u, v)
    length = math.sqrt(sum(c * c for c in n))
    return tuple(c / length for c in n), length / 2


def volume(tris):
    return sum(a[0] * (b[1] * c[2] - b[2] * c[1]) - a[1] * (b[0] * c[2] - b[2] * c[0]) +
               a[2] * (b[0] * c[1] - b[1] * c[0]) for a, b, c in tris) / 6.0


def _clip2(poly, a, b):
    out = []
    side = lambda p: (b[0] - a[0]) * (p[1] - a[1]) - (b[1] - a[1]) * (p[0] - a[0])
    for i, p in enumerate(poly):
        q = poly[(i + 1) % len(poly)]
        sp, sq_ = side(p), side(q)
        if sp >= 0:
            out.append(p)
        if (sp >= 0) != (sq_ >= 0):
            t = sp / (sp - sq_)
            out.append((p[0] + t * (q[0] - p[0]), p[1] + t * (q[1] - p[1])))
    return out


def _area(poly):
    return 0.5 * sum(poly[i][0] * poly[(i + 1) % len(poly)][1] - poly[(i + 1) % len(poly)][0] * poly[i][1]
                     for i in range(len(poly)))


def coplanar_overlaps(tris, min_area=1e-6):
    """Pairs of triangles in one plane (either facing) whose interiors overlap: z-fighting."""
    planes = {}
    for t in tris:
        n, area = normal(t)
        if area < 1e-12:
            continue
        s = 1 if (n[0], n[1], n[2]) > (0, 0, 0) else -1
        key = tuple(round(s * c, 6) for c in n) + (round(s * sum(n[i] * t[0][i] for i in range(3)), 4),)
        planes.setdefault(key, []).append((t, n))
    hits = []
    for key, group in planes.items():
        n = key[:3]
        axis = max(range(3), key=lambda i: abs(n[i]))
        keep = [i for i in range(3) if i != axis]
        flat = []
        for t, tn in group:
            p = [(v[keep[0]], v[keep[1]]) for v in t]
            if _area(p) < 0:
                p = p[::-1]
            flat.append((p, t))
        for i in range(len(flat)):
            pi = flat[i][0]
            bi = (min(x for x, _ in pi), min(y for _, y in pi), max(x for x, _ in pi), max(y for _, y in pi))
            for j in range(i + 1, len(flat)):
                pj = flat[j][0]
                if max(x for x, _ in pj) <= bi[0] or min(x for x, _ in pj) >= bi[2] or \
                        max(y for _, y in pj) <= bi[1] or min(y for _, y in pj) >= bi[3]:
                    continue
                poly = pi
                for k in range(3):
                    poly = _clip2(poly, pj[k], pj[(k + 1) % 3])
                    if not poly:
                        break
                if poly and _area(poly) > min_area:
                    hits.append((flat[i][1], flat[j][1]))
    return hits


def _pip(ring, x, y):
    c = False
    for i in range(len(ring)):
        (x1, y1), (x2, y2) = ring[i], ring[(i + 1) % len(ring)]
        if (y1 > y) != (y2 > y) and x < x1 + (y - y1) * (x2 - x1) / (y2 - y1):
            c = not c
    return c


def _seg_dist(ring, x, y):
    """Distances from (x, y) to every edge of a ring."""
    out = []
    for i in range(len(ring)):
        (x1, y1), (x2, y2) = ring[i], ring[(i + 1) % len(ring)]
        dx, dy = x2 - x1, y2 - y1
        t = max(0.0, min(1.0, ((x - x1) * dx + (y - y1) * dy) / (dx * dx + dy * dy)))
        out.append(math.hypot(x1 + t * dx - x, y1 + t * dy - y))
    return out


def local_rings(res, structures):
    ox, oy = res["origin"]
    return [([(x - ox, y - oy) for x, y in s[1]], s[2] if s[2] else district.DEFAULT_HEIGHT) for s in structures]


def top(rings, x, y):
    """Height of the union body above a plan point (independent of the module)."""
    return max([h for ring, h in rings if _pip(ring, x, y)], default=None)


def hidden_roofs(tris, rings, eps=1e-6, near=1e-3):
    """Upward triangles that are not the top of the body above them (a double roof).

    A centroid closer than `near` to an input edge is skipped: snapping and rounding may move the
    body outline by up to 0.5 mm, so a point that close cannot be classified by the input rings."""
    out = []
    for t in tris:
        n, area = normal(t)
        if n[2] > 0.999:
            cx, cy, cz = (sum(v[i] for v in t) / 3 for i in range(3))
            if near and min(min(_seg_dist(r, cx, cy)) for r, _ in rings) < near:
                continue
            h = top(rings, cx, cy)
            if h is None or h > cz + eps:
                out.append(t)
    return out


def naive_extrusion(structures, below=district.BELOW):
    """What a direct import does: every footprint extruded on its own (the 'before' of round 5)."""
    res = dict(origin=None, buildings=[])
    xs = [x for s in structures for x, _ in s[1]]
    ys = [y for s in structures for _, y in s[1]]
    ox, oy = math.floor((min(xs) + max(xs)) / 2 + 0.5), math.floor((min(ys) + max(ys)) / 2 + 0.5)
    res["origin"] = (ox, oy)
    for s in structures:
        ring = [(x - ox, y - oy) for x, y in s[1]]
        if _area(ring) < 0:
            ring = ring[::-1]
        h = s[2]
        P = {k: (round(p[0] * district.QDEN), round(p[1] * district.QDEN)) for k, p in enumerate(ring)}
        roof = district.triangulate(P, list(range(len(ring))))
        verts, faces = [], []
        for x, y in ring:
            verts += [(x, y, -below), (x, y, h)]
        n = len(ring)
        for i in range(n):
            j = (i + 1) % n
            faces += [(2 * i, 2 * j, 2 * j + 1), (2 * i, 2 * j + 1, 2 * i + 1)]
        faces += [(2 * a + 1, 2 * b + 1, 2 * c + 1) for a, b, c in roof]
        faces += [(2 * a, 2 * c, 2 * b) for a, b, c in roof]
        res["buildings"].append(dict(id=s[0], verts=verts, faces=faces))
    return res


def f32(v):
    return struct.unpack("f", struct.pack("f", v))[0]


def canon(res):
    """Order-free fingerprint: sorted triangles (rotated to start at the least corner) per id."""
    out = {}
    for b in res["buildings"]:
        tris = []
        for f in b["faces"]:
            t = [tuple(round(c, 9) for c in b["verts"][i]) for i in f]
            k = t.index(min(t))
            tris.append(tuple(t[k:] + t[:k]))
        out[b["id"]] = sorted(tris)
    return out


# ------------------------------------------------------------------ fake bpy (data API only)
class Socket(SimpleNamespace):
    pass


class Sockets:
    def __init__(self, node, names):
        self.items = [Socket(name=n, node=node, default_value=None) for n in names]

    def __getitem__(self, key):
        if isinstance(key, int):
            return self.items[key]
        for item in self.items:
            if item.name == key:
                return item
        raise KeyError(key)


SOCKETS = {   # inputs, outputs as named in Blender 4.x / 5.x documentation
    "ShaderNodeOutputMaterial": (("Surface", "Volume", "Displacement", "Thickness"), ()),
    "ShaderNodeBsdfDiffuse": (("Color", "Roughness", "Normal", "Weight"), ("BSDF",)),
    # the procedural reflection city of rounds 1-4 (old path of build.py)
    "ShaderNodeAttribute": ((), ("Color", "Vector", "Fac", "Alpha")),
    "ShaderNodeEmission": (("Color", "Strength", "Weight"), ("Emission",)),
    "ShaderNodeAddShader": (("Shader", "Shader"), ("Shader",)),
    "ShaderNodeMixShader": (("Fac", "Shader", "Shader"), ("Shader",)),
    "ShaderNodeFresnel": (("IOR", "Normal"), ("Fac",)),
    "ShaderNodeBsdfTransparent": (("Color", "Weight"), ("BSDF",)),
    "ShaderNodeBsdfGlossy": (("Color", "Roughness", "Anisotropy", "Rotation", "Normal", "Tangent", "Weight"),
                             ("BSDF",)),
}


class Node:
    def __init__(self, kind):
        ins, outs = SOCKETS[kind]
        self.bl_idname = kind
        self.inputs, self.outputs = Sockets(self, ins), Sockets(self, outs)


class Nodes(list):
    def new(self, kind):
        self.append(Node(kind))
        return self[-1]


class Links(list):
    def __init__(self, tree):
        super().__init__()
        self.tree = tree

    def new(self, a, b):
        assert any(a in n.outputs.items for n in self.tree.nodes), "link from a foreign output"
        assert any(b in n.inputs.items for n in self.tree.nodes), "link to a foreign input"
        self.append((a, b))


class Tree:
    def __init__(self):
        self.nodes, self.links = Nodes(), None
        self.links = Links(self)


class Material:
    def __init__(self, name):
        self.name, self.use_nodes, self.node_tree = name, False, Tree()
        self.diffuse_color = (0.8, 0.8, 0.8, 1.0)
        self.edits = 0

    def __setattr__(self, key, value):
        if getattr(self, "frozen", False):
            raise AssertionError("library material %s edited (%s)" % (self.name, key))
        super().__setattr__(key, value)


class Layer:
    def __init__(self, name, kind, domain, width, count):
        self.name, self.kind, self.domain, self.width, self.count, self.values = name, kind, domain, width, count, None
        self.data = SimpleNamespace(foreach_set=self._set)

    def _set(self, prop, seq):
        assert prop in ("uv", "vector", "value", "color"), prop
        assert len(seq) == self.width * self.count, (self.name, len(seq), self.count)
        assert all(math.isfinite(v) for v in seq), self.name
        self.values = list(seq)


class Polygons:
    def __init__(self, mesh):
        self.mesh, self.values = mesh, {}

    def foreach_set(self, prop, seq):
        assert prop in ("material_index", "use_smooth"), prop
        assert len(seq) == len(self.mesh.faces)
        self.values[prop] = list(seq)


WIDTH = {"FLOAT": 1, "INT": 1, "BOOLEAN": 1, "FLOAT_VECTOR": 3, "FLOAT2": 2, "FLOAT_COLOR": 4}


class Mesh:
    def __init__(self, name):
        self.name, self.materials, self.layers = name, [], []
        self.verts = self.faces = None
        self.polygons = Polygons(self)
        self.uv_layers = SimpleNamespace(new=self._uv)
        self.attributes = SimpleNamespace(new=self._attr)

    def from_pydata(self, verts, edges, faces):
        assert self.verts is None and not edges
        assert all(len(v) == 3 and all(math.isfinite(c) for c in v) for v in verts)
        self.verts, self.faces = [tuple(v) for v in verts], [tuple(f) for f in faces]
        assert all(0 <= i < len(verts) for f in faces for i in f)

    def loops(self):
        return sum(len(f) for f in self.faces)

    def _uv(self, name):
        self.layers.append(Layer(name, "UV", "CORNER", 2, self.loops()))
        return self.layers[-1]

    def _attr(self, name, kind, domain):
        assert domain in ("CORNER", "FACE", "POINT"), domain
        count = {"CORNER": self.loops(), "FACE": len(self.faces), "POINT": len(self.verts)}[domain]
        self.layers.append(Layer(name, kind, domain, WIDTH[kind], count))
        return self.layers[-1]

    def update(self):
        assert self.faces is not None


class Object:
    def __init__(self, name, data):
        self.name, self.data, self.parent, self.props = name, data, None, {}
        self.location, self.rotation_euler, self.scale = (0.0, 0.0, 0.0), (0.0, 0.0, 0.0), (1.0, 1.0, 1.0)

    def __setitem__(self, key, value):
        self.props[key] = value


class IDs(dict):
    def __init__(self, factory):
        super().__init__()
        self.factory = factory

    def new(self, name, *args):
        base, i = name, 0
        while name in self:
            i += 1
            name = "%s.%03d" % (base, i)
        self[name] = self.factory(name, *args)
        return self[name]


def fake_bpy():
    return SimpleNamespace(data=SimpleNamespace(meshes=IDs(Mesh), objects=IDs(Object), materials=IDs(Material)))


def fake_ctx(stage="home", district_data=None, **extra):
    bpy = fake_bpy()
    lib = {}
    for name in SPEC["materials"]:
        m = bpy.data.materials.new("lib_" + name)
        m.frozen = True
        lib[name] = m
    coll = SimpleNamespace(name="03-skyline", objects=SimpleNamespace(linked=[]))
    coll.objects.link = coll.objects.linked.append
    ctx = dict(bpy=bpy, scene=SimpleNamespace(), collection=coll, stage=stage, spec=SPEC,
               materials=lib, lots=list(SPEC["example_lots"]), root=ROOT)
    if district_data is not None:
        ctx["district"] = district_data
    ctx.update(extra)
    return ctx


def scene_digest(ctx):
    bpy, h = ctx["bpy"], hashlib.sha256()
    for ob in sorted(ctx["collection"].objects.linked, key=lambda o: o.name):
        h.update(repr((ob.name, ob.data.name if ob.data else None, ob.location, ob.parent.name if ob.parent else None,
                       sorted(ob.props.items()))).encode())
    for me in sorted(bpy.data.meshes.values(), key=lambda m: m.name):
        h.update(repr((me.name, me.verts, me.faces, [m.name for m in me.materials], me.polygons.values,
                       [(lay.name, lay.values) for lay in me.layers])).encode())
    return h.hexdigest()


# ------------------------------------------------------------------ tests
class Defect(unittest.TestCase):
    """The reproducible defect: extruding each footprint on its own (flush tower on a podium,
    overlapping bases) leaves coplanar overlapping walls and roofs hidden inside the body."""

    def test_naive_extrusion_shows_the_defect_and_the_overlay_removes_it(self):
        for data in (shift(TOWERS), shift(OVERLAP)):
            naive = naive_extrusion(data)
            nt = triangles(naive)
            rings = local_rings(naive, data)
            self.assertGreater(len(coplanar_overlaps(nt)), 0, "the checker must see the flush or equal faces")
            self.assertGreater(len(hidden_roofs(nt, rings)), 0, "the checker must see the double roof")
            res = district.mesh_district({"structures": data})
            tris = triangles(res)
            self.assertEqual(coplanar_overlaps(tris), [])
            self.assertEqual(hidden_roofs(tris, local_rings(res, data)), [])
            self.assertEqual(unbalanced_edges(tris), [])

    def test_naive_tower_wall_overlaps_the_podium_wall(self):
        """The concrete defect pair: T1 and P walls on x=0 share 0..15 m in the naive mesh."""
        naive = naive_extrusion(shift(TOWERS))
        pairs = coplanar_overlaps(triangles(naive))
        on_west = [p for p in pairs if all(abs(v[0] - p[0][0][0]) < 1e-9 for t in p for v in t)]
        self.assertTrue(on_west)
        res = district.mesh_district({"structures": shift(TOWERS)})
        west = [t for t in triangles(res) if normal(t)[0][0] < -0.999 and abs(t[0][0] - on_west[0][0][0][0]) < 1e-9]
        self.assertTrue(west)
        self.assertEqual(coplanar_overlaps(west), [])


class Body(unittest.TestCase):
    def test_corners_within_1mm_in_float32(self):
        """Every input corner that no other footprint covers survives within 1 mm, also after float32
        storage of local metres, and every output vertex lies within 1 mm of an input edge.
        Stored in the input frame (6.1e6 m) float32 would miss by decimetres; checked too."""
        for data in ALL:
            res = district.mesh_district({"structures": data})
            ox, oy = res["origin"]
            self.assertEqual((ox, oy), (round(ox), round(oy)))
            pts = {(v[0], v[1]) for b in res["buildings"] for v in b["verts"]}
            worst = worst32 = 0.0
            for s in data:
                others = [o[1] for o in data if o is not s]
                for x, y in s[1]:
                    if any(_pip(o, x, y) and min(_seg_dist(o, x, y)) > 1e-2 for o in others):
                        continue                    # under another footprint: not a corner of the union
                    d = min(math.hypot(px + ox - x, py + oy - y) for px, py in pts)
                    d32 = min(math.hypot(f32(px) + ox - x, f32(py) + oy - y) for px, py in pts)
                    worst, worst32 = max(worst, d), max(worst32, d32)
            self.assertLessEqual(worst, 1e-3)
            self.assertLessEqual(worst32, 1e-3)
            for px, py in pts:
                self.assertLessEqual(min(min(_seg_dist(s[1], px + ox, py + oy)) for s in data), 1e-3)
        far = max(abs(f32(OFF[1] + 0.4321) - (OFF[1] + 0.4321)), abs(f32(OFF[0] + 0.4321) - (OFF[0] + 0.4321)))
        self.assertGreater(far, 1e-3, "global float32 would break the 1 mm rule; local frame is needed")

    def test_no_nan(self):
        for data in ALL:
            res = district.mesh_district({"structures": data})
            for b in res["buildings"]:
                for v in b["verts"]:
                    self.assertTrue(all(math.isfinite(c) for c in v))
                for uv in b["uv"]:
                    self.assertTrue(all(math.isfinite(c) for c in uv))
                self.assertEqual(len(b["uv"]), 3 * len(b["faces"]))

    def test_watertight_without_t_junctions(self):
        for data in ALL:
            tris = triangles(district.mesh_district({"structures": data}))
            self.assertEqual(unbalanced_edges(tris), [])
            self.assertEqual(t_junctions(tris), [])
            self.assertTrue(all(normal(t)[1] > 1e-9 for t in tris), "degenerate triangle")

    def test_volume_and_roof_area(self):
        """Closed volume and roof area against hand values of the union body."""
        b = district.BELOW
        t2 = 0.5 * abs(sum(x1 * y2 - x2 * y1 for (x1, y1), (x2, y2) in
                           zip(TOWERS[2][1], TOWERS[2][1][1:] + TOWERS[2][1][:1])))
        expect = {
            0: (2400 * (15 + b) + 400 * 77 + t2 * 46, 2400),
            1: (450 * (27 + b), 450),
            2: (450 * (27 + b), 450),
            3: (75 * (20 + b) + 100 * (30 + b) + 150 * (20 + b), 175 + 150),
        }
        for k, (vol, area) in expect.items():
            tris = triangles(district.mesh_district({"structures": ALL[k]}))
            self.assertAlmostEqual(volume(tris), vol, delta=1e-6 * vol)
            up = sum(normal(t)[1] for t in tris if normal(t)[0][2] > 0.999)
            down = sum(normal(t)[1] for t in tris if normal(t)[0][2] < -0.999)
            self.assertAlmostEqual(up, area, delta=1e-6 * area)
            self.assertAlmostEqual(down, area, delta=1e-6 * area)

    def test_roofs_at_their_heights_and_the_top(self):
        for data in ALL:
            res = district.mesh_district({"structures": data})
            rings = local_rings(res, data)
            heights = {s[0]: s[2] for s in data}
            for bld in res["buildings"]:
                for f, role in zip(bld["faces"], bld["role"]):
                    if role == "roof":
                        zs = {bld["verts"][i][2] for i in f}
                        self.assertEqual(zs, {heights[bld["id"]]})
            self.assertEqual(hidden_roofs(triangles(res), rings), [])

    def test_normals_point_out_of_the_body(self):
        """A millimetre along the normal is outside the union, a millimetre against it inside."""
        for data in ALL:
            res = district.mesh_district({"structures": data})
            rings = local_rings(res, data)

            def inside(p):
                h = top(rings, p[0], p[1])
                return h is not None and -district.BELOW < p[2] < h

            for t in triangles(res):
                n, area = normal(t)
                c = [sum(v[i] for v in t) / 3 for i in range(3)]
                self.assertFalse(inside([c[i] + 1e-3 * n[i] for i in range(3)]), t)
                self.assertTrue(inside([c[i] - 1e-3 * n[i] for i in range(3)]), t)

    def test_no_coplanar_overlap(self):
        for data in ALL:
            self.assertEqual(coplanar_overlaps(triangles(district.mesh_district({"structures": data}))), [])

    def test_inverted_ring_gives_the_same_body(self):
        a = district.mesh_district({"structures": shift(LSHAPE)})
        b = district.mesh_district({"structures": shift(INVERTED)})
        self.assertEqual(canon(a), canon(b))
        self.assertGreater(volume(triangles(b)), 0)

    def test_order_and_orientation_free(self):
        for data in ALL:
            base = canon(district.mesh_district({"structures": data}))
            mixed = [[s[0], s[1][::-1]] + list(s[2:]) for s in data[::-1]]
            self.assertEqual(canon(district.mesh_district({"structures": mixed})), base)

    def test_shared_corners_and_contacts(self):
        res = district.mesh_district({"structures": shift(SHARED)})
        ids = {b["id"]: b for b in res["buildings"]}
        self.assertEqual(set(ids), {"R1", "R2", "R3", "R4", "R5", "R6"})
        ox, oy = res["origin"]
        corner = (10 + OFF[0] - ox, 12 + OFF[1] - oy)     # R1 and R2 corner, 0.3 mm noise merged

        def near(b, p, r):
            return [v for v in ids[b]["verts"] if math.hypot(v[0] - p[0], v[1] - p[1]) < r]

        self.assertEqual({(v[0], v[1]) for v in near("R1", corner, 1e-3)} ^
                         {(v[0], v[1]) for v in near("R2", corner, 1e-3)}, set())
        gap = (0 + OFF[0] - ox, -0.002 + OFF[1] - oy)     # R6 keeps its 2 mm gap to R1
        self.assertTrue(near("R6", gap, 1e-4))
        walls = [t for t in triangles(res) if abs(normal(t)[0][2]) < 1e-9]
        short = [t for t in walls if min(math.dist(t[i], t[(i + 1) % 3]) for i in range(3)) < 1e-3]
        self.assertEqual(short, [], "a sub-millimetre sliver wall survived the snapping")
        self.assertTrue(any("T-contacts" in line for line in res["report"]))

    def test_degenerate_records(self):
        data = LSHAPE + [
            ["nan", [[0, 0], [float("nan"), 1], [1, 1]], 10, "", "OSM"],
            ["two", [[0, 0], [1, 1]], 10, "", "OSM"],
            ["spike", [[50, 0], [60, 0], [60, 10], [60, 20], [60, 10], [50, 10]], 8, "", "OSM"],
            ["closed", sq(70, 0, 5, 5) + [[70, 0]], None, "", None],
            ["flat", [[80, 0], [85, 0], [90, 0]], 10, "", "OSM"],
            "junk",
        ]
        res = district.mesh_district({"structures": data})
        self.assertEqual(sorted(res["skipped"]), sorted(["nan", "two", "flat", "#6"]))
        ids = {b["id"]: b for b in res["buildings"]}
        self.assertIn("spike", ids)
        self.assertEqual(max(v[2] for v in ids["closed"]["verts"]), district.DEFAULT_HEIGHT)
        self.assertEqual(unbalanced_edges(triangles(res)), [])
        for empty in (None, {}, {"structures": []}, {"structures": None}, [], "x"):
            out = district.mesh_district(empty)
            self.assertEqual(out["buildings"], [])

    def test_absorbed_structure(self):
        data = shift(TOWERS + [["inner", sq(2, 2, 5, 5), 40.0, "", "OSM"]])
        res = district.mesh_district({"structures": data})
        self.assertEqual(res["absorbed"], ["inner"])
        self.assertEqual(unbalanced_edges(triangles(res)), [])

    def test_source_ids(self):
        res = district.mesh_district({"structures": shift(TOWERS)})
        for b in res["buildings"]:
            self.assertEqual(set(b["source_id"]), {b["id"]})
            self.assertEqual(len(b["source_id"]), len(b["faces"]))
        roles = Counter(r for b in res["buildings"] for r in b["role"])
        self.assertEqual(set(roles), {"wall", "roof", "bottom"})


class Robust(unittest.TestCase):
    def test_hard_cases(self):
        """Forty fixed hard layouts (the fuzz mode runs nine hundred)."""
        rng = random.Random(11)
        for trial in range(40):
            data = hard_case(rng)
            found, res = problems(data)
            self.assertEqual(found, (0, 0, 0, 0), "trial %d" % trial)
            self.assertEqual(res["stats"]["noding"], "snap-rounded")

    def test_exact_fallback_gives_the_same_body(self):
        """If snap rounding is refused, the exact rational overlay builds the same body."""
        data = shift(TOWERS + OVERLAP[:2] + [["X", [[20, -5], [41, 18], [40, 19], [19, -4]], 33.0, "", "OSM"]])
        a = district.mesh_district({"structures": data})
        keep = district._snap_round

        def refuse(*args):
            raise district.DistrictError("test refusal")

        district._snap_round = refuse
        try:
            b = district.mesh_district({"structures": data})
        finally:
            district._snap_round = keep
        self.assertEqual((a["stats"]["noding"], b["stats"]["noding"]), ("snap-rounded", "exact"))
        self.assertGreater(a["stats"]["crossings"], 0)
        tb = triangles(b)
        self.assertEqual(unbalanced_edges(tb), [])
        wall_area = sum(normal(x)[1] for x in tb if abs(normal(x)[0][2]) < 1e-9)
        self.assertAlmostEqual(volume(triangles(a)), volume(tb), delta=wall_area * 0.71e-4)   # half-pixel diagonal

    def test_clearance_after_rounding(self):
        """No overlay vertex is closer than half a grid pixel (0.05 mm) to a wall it does not end."""
        rng = random.Random(3)
        for _ in range(12):
            res = district.mesh_district({"structures": hard_case(rng)})
            tris = triangles(res)
            walls = {tuple(sorted(((a[0], a[1]), (b[0], b[1]))))
                     for t in tris if abs(normal(t)[0][2]) < 1e-9
                     for a, b in ((t[0], t[1]), (t[1], t[2]), (t[2], t[0])) if (a[0], a[1]) != (b[0], b[1])}
            pts = {(v[0], v[1]) for t in tris for v in t}
            for a, b in walls:
                for p in pts:
                    if p in (a, b) or not (min(a[0], b[0]) - 1e-3 < p[0] < max(a[0], b[0]) + 1e-3 and
                                           min(a[1], b[1]) - 1e-3 < p[1] < max(a[1], b[1]) + 1e-3):
                        continue
                    self.assertGreater(min(_seg_dist([a, b], p[0], p[1])), 0.5 * district.Q - 1e-9)

    def test_collapsed_ring(self):
        """A ring thinner than the grid (0.04 mm x 300 m) collapses without breaking the build."""
        thin = [["thin", [[0, 0], [300, 0], [300, 0.00004], [0, 0.00004]], 20.0, "", "OSM"]]
        res = district.mesh_district({"structures": shift(LSHAPE + thin)})
        self.assertEqual(unbalanced_edges(triangles(res)), [])
        self.assertIn("L", {b["id"] for b in res["buildings"]})


class Blender(unittest.TestCase):
    def test_build_district_data_api(self):
        ctx = fake_ctx()
        out = district.build_district(ctx, {"structures": shift(TOWERS)})
        objs = ctx["collection"].objects.linked
        self.assertEqual(len(objs), 1 + 3)
        self.assertTrue(all(o.name.startswith("03_") for o in objs))
        root = [o for o in objs if o.data is None][0]
        self.assertTrue(all(o.parent is root for o in objs if o.data is not None))
        mats = {id(m) for o in objs if o.data is not None for m in o.data.materials}
        self.assertEqual(out["materials"], len(mats))
        self.assertLessEqual(len(mats), 2)
        self.assertTrue(all(o.data.materials[0] is ctx["materials"]["concrete"] for o in objs if o.data))

    def test_build_dispatch_and_old_path(self):
        build = _load("build_03d", HERE / "build.py")
        ctx = fake_ctx(district_data={"structures": shift(LSHAPE)})
        out = build.build(ctx)
        self.assertEqual(out["path"], "district")
        old = fake_ctx()
        res = build.build(old)
        self.assertNotIn("path", res)
        self.assertEqual(res["buildings"], len(SPEC["example_lots"]))
        empty = fake_ctx(district_data={})
        self.assertNotIn("path", build.build(empty))

    def test_same_scene_in_every_stage_and_repeat(self):
        data = {"structures": shift(TOWERS + [[s[0], [[x + 100, y] for x, y in s[1]]] + s[2:] for s in OVERLAP])}
        digests = set()
        for stage in STATES + STATES[::-1]:
            ctx = fake_ctx(stage)
            district.build_district(ctx, data)
            digests.add(scene_digest(ctx))
        self.assertEqual(len(digests), 1)
        with self.assertRaises(ValueError):
            district.build_district(fake_ctx("street"), data)


# ------------------------------------------------------------------ fuzz
def random_ring(rng, cx, cy):
    kind = rng.choice(("rect", "rot", "L", "star", "notch"))
    w, h = rng.uniform(4, 30), rng.uniform(4, 30)
    if kind == "rect":
        return sq(cx, cy, w, h)
    if kind == "rot":
        a = rng.uniform(0, math.pi)
        c, s = math.cos(a), math.sin(a)
        return [[cx + x * c - y * s, cy + x * s + y * c] for x, y in sq(-w / 2, -h / 2, w, h)]
    if kind == "L":
        return [[cx + x * w / 25, cy + y * h / 30] for x, y in L_RING]
    if kind == "notch":
        return [[cx, cy], [cx + w, cy], [cx + w, cy + h], [cx + w * 0.6, cy + h], [cx + w * 0.6, cy + h * 0.4],
                [cx + w * 0.4, cy + h * 0.4], [cx + w * 0.4, cy + h], [cx, cy + h]]
    n = rng.randint(5, 9)
    return [[cx + (w if k % 2 else w / 2.5) * math.cos(2 * math.pi * k / n),
             cy + (w if k % 2 else w / 2.5) * math.sin(2 * math.pi * k / n)] for k in range(n)]


def hard_case(rng):
    """Shared partial edges, pinched and bow-tie rings, sub-millimetre copies and nested squares."""
    data = []
    for k in range(rng.randint(3, 16)):
        cx, cy = rng.uniform(-20, 20), rng.uniform(-20, 20)
        r = random_ring(rng, cx, cy)
        u = rng.random()
        if u < 0.15 and data:                  # a strip on part of an earlier edge (shared wall)
            o = rng.choice(data)[1]
            i = rng.randrange(len(o))
            a, b = o[i], o[(i + 1) % len(o)]
            t0, t1 = sorted((rng.uniform(-0.3, 1.3), rng.uniform(-0.3, 1.3)))
            p = [a[0] + t0 * (b[0] - a[0]), a[1] + t0 * (b[1] - a[1])]
            q = [a[0] + t1 * (b[0] - a[0]), a[1] + t1 * (b[1] - a[1])]
            nx, ny = -(b[1] - a[1]), b[0] - a[0]
            length = math.hypot(nx, ny) or 1.0
            d = rng.choice((1, -1)) * rng.uniform(2, 12)
            r = [p, q, [q[0] + d * nx / length, q[1] + d * ny / length], [p[0] + d * nx / length, p[1] + d * ny / length]]
        elif u < 0.25:                         # bow-tie or pinched ring
            r = [[cx, cy], [cx + 10, cy + 10], [cx + 10, cy], [cx, cy + 10]] if rng.random() < 0.5 else \
                [[cx, cy], [cx + 10, cy], [cx + 10, cy + 10], [cx + 5, cy], [cx, cy + 10]]
        elif u < 0.35 and data:                # a copy shifted by less than a millimetre
            e = rng.uniform(-4e-4, 4e-4)
            r = [[x + e, y - e] for x, y in rng.choice(data)[1]]
        elif u < 0.45 and data:                # a small square nested in an earlier footprint
            o = rng.choice(data)[1]
            mx, my = sum(p[0] for p in o) / len(o), sum(p[1] for p in o) / len(o)
            r = sq(mx - 1, my - 1, 2, 2)
        h = rng.choice((6.0, 12.0, 12.0, 30.0, rng.uniform(3, 120), None))
        data.append(["S%d" % k, r, h, "", rng.choice(district.SOURCES)])
    return shift(data)


def problems(data):
    """(open seams, T-junctions, coplanar overlaps, hidden roofs) of the module's mesh for data."""
    res = district.mesh_district({"structures": data})
    tris = triangles(res)
    return (len(unbalanced_edges(tris)), len(t_junctions(tris)), len(coplanar_overlaps(tris)),
            len(hidden_roofs(tris, local_rings(res, data)))), res


def fuzz(trials=60, seed=5):
    rng = random.Random(seed)
    worst, t0, failures = 0, time.perf_counter(), 0
    for trial in range(trials):
        n = rng.randint(2, 9)
        data = []
        for k in range(n):
            cx, cy = rng.uniform(-30, 30), rng.uniform(-30, 30)
            ring = random_ring(rng, cx, cy)
            if rng.random() < 0.3 and data:             # reuse a corner of an earlier ring (shared corner)
                other = rng.choice(data)[1]
                p = rng.choice(other)
                ring[0] = [p[0] + rng.uniform(-3e-4, 3e-4), p[1] + rng.uniform(-3e-4, 3e-4)]
            if rng.random() < 0.3:
                ring = ring[::-1]
            data.append(["S%d" % k, ring, rng.choice((6.0, 12.0, 12.0, 30.0, rng.uniform(5, 90))), "", "OSM"])
        data = shift(data)
        try:
            res = district.mesh_district({"structures": data})
            tris = triangles(res)
            found = (len(unbalanced_edges(tris)), len(t_junctions(tris)), len(coplanar_overlaps(tris)),
                     len(hidden_roofs(tris, local_rings(res, data))))
        except district.DistrictError as exc:
            found = ("error", str(exc))
        if found != (0, 0, 0, 0):
            failures += 1
            print("trial %d: %s" % (trial, found))
        else:
            worst = max(worst, len(triangles(res)))
    print("fuzz: %d trials, %d with problems, largest %d triangles, %.1f s"
          % (trials, failures, worst, time.perf_counter() - t0))
    for seed in (1, 2, 3):
        rng, bad, t0, modes = random.Random(seed), 0, time.perf_counter(), Counter()
        for trial in range(300):
            found, res = problems(hard_case(rng))
            modes[res["stats"].get("noding")] += 1
            if found != (0, 0, 0, 0):
                bad += 1
                print("hard seed %d trial %d: %s" % (seed, trial, found))
        print("hard seed %d: 300 trials, %d with problems, overlay %s, %.1f s"
              % (seed, bad, dict(modes), time.perf_counter() - t0))
        failures += bad
    return failures


if __name__ == "__main__":
    if "--fuzz" in sys.argv:
        sys.exit(1 if fuzz() else 0)
    unittest.main(verbosity=2)
