"""Isolated checks for unit 03 without Blender.

    python units/03-skyline/test_skyline.py            # unit tests
    python units/03-skyline/test_skyline.py --preview  # schematic reflection into build/03-skyline/
    python units/03-skyline/test_skyline.py --fuzz     # 40 random layouts and seeds

The fake bpy below only knows the data API the module is allowed to use (no ops,
no context, no scene or world), so a stray call fails here. It cannot prove that
Blender accepts the calls or how the city looks; that stays a local Blender check.
"""
import hashlib
import importlib.util
import math
import statistics
import subprocess
import sys
import unittest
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


sky = _load("skyline_03", HERE / "build.py")
contract = _load("contract_03", ROOT / "core" / "contract.py")
SPEC = contract.SPEC
VIEW = sky.view_range(SPEC, ROOT)
STATES = SPEC["panes"]["states"]

# Ten abstract lots in two rows across the street, gaps between all facades.
TEN = [
    dict(id=1, x=-62, y=-74, width=24, depth=16, height=31),
    dict(id=2, x=-34, y=-80, width=20, depth=18, height=58),
    dict(id=3, x=-9, y=-72, width=16, depth=14, height=24),
    dict(id=4, x=13, y=-86, width=22, depth=20, height=96),
    dict(id=5, x=40, y=-76, width=26, depth=16, height=40),
    dict(id=6, x=66, y=-82, width=18, depth=14, height=27),
    dict(id=7, x=-48, y=-128, width=30, depth=22, height=72),
    dict(id=8, x=-8, y=-140, width=28, depth=18, height=44),
    dict(id=9, x=30, y=-132, width=20, depth=20, height=130),
    dict(id=10, x=70, y=-150, width=36, depth=24, height=21),
]


def wide_layout(seed=7):
    """About 70 lots in six rows at the scale described for unit 01: street wall at y=-58,
    cross streets, rows as wide as the reflected view, low front row and rare towers."""
    import random
    r = random.Random(seed)
    lots, front = [], -58.0
    for row in range(6):
        depth = r.choice((26, 30, 34))
        reach = 4 + 0.69 * (abs(front - depth) + 1.86) * 1.125 * 1.15 + 12
        x = -reach
        while x < reach:
            end = min(reach, x + r.choice((64, 72, 80, 88)))
            while x < end - 10 - 2 * row:
                w = min(r.uniform(10 + 2 * row, 26 + 4 * row), end - x)
                if w < 8:
                    break
                tall = r.random() < (0.0, 0.06, 0.1, 0.14, 0.16, 0.12)[row]
                h = r.uniform(62, 104) if tall else (15, 22, 30, 38, 46, 54)[row] * r.uniform(0.7, 1.3)
                d = depth * r.uniform(0.55, 1.0)
                lots.append(dict(id=10000 * (row + 1) + len(lots), x=round(x + w / 2, 1), y=front - d / 2,
                                 width=round(w), depth=round(d), height=round(h)))
                x += w + r.uniform(1, 3)
            x = end + r.choice((14, 16, 18))
        front -= depth + r.choice((16, 20, 24))
    return lots


# ------------------------------------------------------------------ fake bpy
SOCKETS = {  # inputs, outputs as named in Blender 4.x / 5.x
    "ShaderNodeOutputMaterial": (("Surface", "Volume", "Displacement", "Thickness"), ()),
    "ShaderNodeAttribute": ((), ("Color", "Vector", "Fac", "Alpha")),
    "ShaderNodeEmission": (("Color", "Strength", "Weight"), ("Emission",)),
    "ShaderNodeBsdfDiffuse": (("Color", "Roughness", "Normal", "Weight"), ("BSDF",)),
    "ShaderNodeAddShader": (("Shader", "Shader"), ("Shader",)),
    "ShaderNodeMixShader": (("Fac", "Shader", "Shader"), ("Shader",)),
    "ShaderNodeFresnel": (("IOR", "Normal"), ("Fac",)),
    "ShaderNodeBsdfTransparent": (("Color", "Weight"), ("BSDF",)),
    "ShaderNodeBsdfGlossy": (("Color", "Roughness", "Anisotropy", "Rotation", "Normal", "Tangent", "Weight"),
                             ("BSDF",)),
}


class Sockets:
    def __init__(self, node, names):
        self.items = [SimpleNamespace(name=n, node=node, default_value=None) for n in names]

    def __getitem__(self, key):
        if isinstance(key, int):
            return self.items[key]
        for item in self.items:
            if item.name == key:
                return item
        raise KeyError(key)


class Node:
    def __init__(self, kind):
        ins, outs = SOCKETS[kind]
        self.bl_idname = kind
        self.inputs, self.outputs = Sockets(self, ins), Sockets(self, outs)
        if kind == "ShaderNodeAttribute":
            self.attribute_name, self.attribute_type = "", 'GEOMETRY'


class Tree:
    def __init__(self):
        self.nodes = Nodes()
        self.links = Links(self)


class Nodes(list):
    def new(self, kind):
        node = Node(kind)
        self.append(node)
        return node


class Links(list):
    def __init__(self, tree):
        super().__init__()
        self.tree = tree

    def new(self, a, b):
        assert any(a in n.outputs.items for n in self.tree.nodes), "link from a foreign output"
        assert any(b in n.inputs.items for n in self.tree.nodes), "link to a foreign input"
        self.append((a, b))


class Material:
    def __init__(self, name):
        self.name, self.use_nodes, self.node_tree = name, False, Tree()
        self.diffuse_color = (0.8, 0.8, 0.8, 1.0)
        self.cycles = SimpleNamespace(emission_sampling='AUTO')


class Layer:
    def __init__(self, name, width, loops):
        self.name, self.width, self.loops, self.values = name, width, loops, None
        self.data = SimpleNamespace(foreach_set=self._set)

    def _set(self, prop, seq):
        assert prop == ("color" if self.width == 4 else "uv"), prop
        assert len(seq) == self.width * self.loops, (len(seq), self.loops)
        self.values = list(seq)


class Polygons:
    def __init__(self, mesh):
        self.mesh, self.values = mesh, {}

    def foreach_set(self, prop, seq):
        assert prop in ("material_index", "use_smooth"), prop
        assert len(seq) == len(self.mesh.faces)
        self.values[prop] = list(seq)


class Mesh:
    def __init__(self, name):
        self.name, self.materials, self.layers, self.flat = name, [], [], False
        self.verts = self.faces = None
        self.polygons = Polygons(self)
        self.color_attributes = SimpleNamespace(new=self._color)
        self.uv_layers = SimpleNamespace(new=self._uv)

    def from_pydata(self, verts, edges, faces):
        assert self.verts is None and not edges
        self.verts, self.faces = [tuple(v) for v in verts], [tuple(f) for f in faces]
        assert all(0 <= i < len(verts) for f in faces for i in f)

    def loops(self):
        return sum(len(f) for f in self.faces)

    def _color(self, name, kind, domain):
        assert (kind, domain) == ('FLOAT_COLOR', 'CORNER')
        self.layers.append(Layer(name, 4, self.loops()))
        return self.layers[-1]

    def _uv(self, name):
        self.layers.append(Layer(name, 2, self.loops()))
        return self.layers[-1]

    def shade_flat(self):
        self.flat = True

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


def library(bpy):
    return {name: bpy.data.materials.new("lib_" + name) for name in SPEC["materials"]}


def run_build(lots, stage="home"):
    bpy = fake_bpy()
    coll = SimpleNamespace(name="03-skyline", objects=SimpleNamespace(linked=[]))
    coll.objects.link = coll.objects.linked.append
    ctx = dict(bpy=bpy, scene=SimpleNamespace(), collection=coll, stage=stage, spec=SPEC,
               materials=library(bpy), lots=lots, root=ROOT)
    result = sky.build(ctx)
    return bpy, coll.objects.linked, result


def scene_digest(bpy, objects):
    h = hashlib.sha256()
    for ob in sorted(objects, key=lambda o: o.name):
        h.update(repr((ob.name, ob.data.name, ob.location, ob.rotation_euler,
                       ob.parent.name if ob.parent else None)).encode())
    for me in sorted(bpy.data.meshes.values(), key=lambda m: m.name):
        h.update(repr((me.name, me.verts, me.faces, [m.name for m in me.materials],
                       me.polygons.values, [(lay.name, lay.values) for lay in me.layers])).encode())
    return h.hexdigest()


# ------------------------------------------------------------------ helpers
def plan(lots, seed=SPEC["seed"]):
    return sky.plan_city(lots, seed, VIEW)


def building_digest(b):
    m = sky.building_mesh(b)
    return hashlib.sha256(repr((b.family, b.origin, m.verts, m.faces, m.mats, m.light, b.roof)).encode()).hexdigest()


def directed_edges(faces):
    out = {}
    for f in faces:
        for i in range(len(f)):
            e = (f[i], f[(i + 1) % len(f)])
            out[e] = out.get(e, 0) + 1
    return out


def signed_volume(verts, faces):
    vol = 0.0
    for f in faces:
        a = verts[f[0]]
        for i in range(1, len(f) - 1):
            b, c = verts[f[i]], verts[f[i + 1]]
            vol += (a[0] * (b[1] * c[2] - b[2] * c[1]) - a[1] * (b[0] * c[2] - b[2] * c[0])
                    + a[2] * (b[0] * c[1] - b[1] * c[0])) / 6.0
    return vol


def components(faces):
    parent = {}

    def find(x):
        while parent.setdefault(x, x) != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x
    for f in faces:
        for v in f[1:]:
            parent[find(v)] = find(f[0])
    groups = {}
    for f in faces:
        groups.setdefault(find(f[0]), []).append(f)
    return list(groups.values())


def room_box(v, w):
    fr = sky._frame(v, w.side)
    d = min(w.depth, sky.CURTAIN_DEPTH) if w.state == "curtain" else w.depth
    pts = [sky._pt(fr, s, z, dd) for s in (w.rs0, w.rs1) for z in (w.rz0, w.rz1)
           for dd in (w.reveal, w.reveal + d)]
    return tuple(min(p[i] for p in pts) for i in range(3)) + tuple(max(p[i] for p in pts) for i in range(3))


def overlaps(a, b, eps=1e-6):
    return all(a[i] < b[i + 3] - eps and b[i] < a[i + 3] - eps for i in range(3))


def first_overlap(boxes):
    """Sweep along x; returns an overlapping pair of boxes or None."""
    boxes = sorted(boxes)
    for i, a in enumerate(boxes):
        for c in boxes[i + 1:]:
            if c[0] >= a[3]:
                break
            if overlaps(a, c):
                return a, c
    return None


def floor_masks(b, colour=False):
    """Lit flags per regular floor in perimeter order (stair landings excluded).

    With colour=True a lit window reads 1 warm, 2 neutral or 3 cool, as it would on screen.
    """
    floors = {}
    for w in sorted(b.windows, key=lambda w: (w.floor, w.vol, sky.SIDE_RANK[w.side], w.s0)):
        if w.kind != "stair":
            lit = w.state != "dark"
            if colour and lit:
                lit = 1 if w.kelvin <= 3300 else 2 if w.kelvin < 4600 else 3
            floors.setdefault(w.floor, []).append(lit)
    return floors


def icc(groups):
    """One-way intra-class correlation of lit flags grouped by floor."""
    groups = [g for g in groups if g]
    n_total = sum(len(g) for g in groups)
    k = len(groups)
    if k < 2 or n_total <= k:
        return 0.0
    grand = sum(sum(g) for g in groups) / n_total
    ssb = sum(len(g) * (sum(g) / len(g) - grand) ** 2 for g in groups)
    ssw = sum((x - sum(g) / len(g)) ** 2 for g in groups for x in g)
    msb, msw = ssb / (k - 1), ssw / (n_total - k)
    n0 = (n_total - sum(len(g) ** 2 for g in groups) / n_total) / (k - 1)
    return (msb - msw) / (msb + (n0 - 1) * msw) if msb + (n0 - 1) * msw > 0 else 0.0


def runs(mask, value=True):
    out, n = [], 0
    for x in list(mask) + [not value]:
        if x == value:
            n += 1
        elif n:
            out.append(n)
            n = 0
    return out


CITY = plan(TEN)
MESHES = {b.tag: sky.building_mesh(b) for b in CITY.buildings}


# ------------------------------------------------------------------ tests
class Contract(unittest.TestCase):
    def test_view_range_covers_camera_and_room(self):
        xs = [contract.pose(f)[0] for f in range(1, SPEC["frames"] + 1)]
        self.assertLessEqual(VIEW[0], min(xs + SPEC["room"]["x"]) - sky.VIEW_MARGIN + 1e-9)
        self.assertGreaterEqual(VIEW[1], max(xs + SPEC["room"]["x"]) + sky.VIEW_MARGIN - 1e-9)

    def test_stage_independent_scene(self):
        digests = {scene_digest(*run_build(TEN, stage)[:2]) for stage in STATES}
        self.assertEqual(len(digests), 1)
        with self.assertRaises(ValueError):
            run_build(TEN, "night")

    def test_repeatable_and_order_free(self):
        a = [building_digest(b) for b in plan(TEN).buildings]
        b = [building_digest(b) for b in plan(list(reversed(TEN))).buildings]
        self.assertEqual(a, b)

    def test_stable_ids(self):
        full = {b.id: building_digest(b) for b in plan(TEN).buildings}
        part = {b.id: building_digest(b) for b in plan(TEN[::3]).buildings}
        self.assertTrue(part and all(full[i] == d for i, d in part.items()))
        other = {b.id: building_digest(b) for b in plan(TEN, seed=SPEC["seed"] + 1).buildings}
        self.assertTrue(any(full[i] != d for i, d in other.items()), "seed must matter")

    def test_example_lots_standalone(self):
        bpy, objs, result = run_build([])        # empty lots fall back to spec.example_lots
        self.assertEqual(result["buildings"], len(SPEC["example_lots"]))
        self.assertEqual(len({o.props.get("03_family") for o in objs if o.parent is None}), 2)


class Massing(unittest.TestCase):
    def test_three_families(self):
        self.assertEqual({b.family for b in CITY.buildings}, set(sky.FAMILIES))

    def test_footprint_street_and_height(self):
        lots = {lot["id"]: lot for lot in TEN}
        for b in CITY.buildings:
            lot = lots[b.id]
            ox, oy, oz = b.origin
            base = b.volumes[0]
            self.assertEqual((ox, oy), (lot["x"], lot["y"]))
            self.assertAlmostEqual(base.x1 - base.x0, lot["width"], places=9)
            self.assertAlmostEqual(base.y1 - base.y0, lot["depth"], places=9)
            self.assertAlmostEqual(b.volumes[-1].z1, lot["height"], places=6)
            for v in b.volumes:
                self.assertTrue(base.x0 <= v.x0 < v.x1 <= base.x1 and base.y0 <= v.y0 < v.y1 <= base.y1)
            pts = [(x + ox, y + oy, z + oz) for x, y, z in MESHES[b.tag].verts]
            for kind, x, y, z, q in b.roof:
                km, _ = sky.kit_mesh(kind)
                c, s = round(math.cos(q * math.pi / 2)), round(math.sin(q * math.pi / 2))
                pts += [(ox + x + c * px - s * py, oy + y + s * px + c * py, oz + z + pz) for px, py, pz in km.verts]
            self.assertLessEqual(max(p[1] for p in pts), sky.STREET_FAR_Y - sky.STREET_CLEAR + 1e-6)
            self.assertLessEqual(max(p[1] for p in pts), lot["y"] + lot["depth"] / 2 + 1e-6)
            self.assertGreaterEqual(min(p[0] for p in pts), lot["x"] - lot["width"] / 2 - 1e-6)
            self.assertLessEqual(max(p[0] for p in pts), lot["x"] + lot["width"] / 2 + 1e-6)
            self.assertGreaterEqual(min(p[1] for p in pts), lot["y"] - lot["depth"] / 2 - 1e-6)

    def test_front_clipped_to_street(self):
        report = []
        b = sky.plan_building(dict(id=77, x=0, y=-58, width=20, depth=12, height=30), 1729, VIEW, report)
        self.assertAlmostEqual(b.origin[1] + b.volumes[0].y1, sky.STREET_FAR_Y - sky.STREET_CLEAR)
        self.assertTrue(report and "clipped" in report[0])
        self.assertIsNone(sky.plan_building(dict(id=78, x=0, y=-40, width=20, depth=12, height=30), 1, VIEW, []))

    def test_closed_shells(self):
        for b in CITY.buildings:
            m = MESHES[b.tag]
            solid = [f for f, role in zip(m.faces, m.roles) if role != "glass"]
            edges = directed_edges(solid)
            self.assertTrue(all(n == 1 for n in edges.values()), "edge used twice in one direction")
            self.assertTrue(all((b_, a) in edges for a, b_ in edges), "open edge")
            for comp in components(solid):
                self.assertGreater(signed_volume(m.verts, comp), 0.0, "inward shell")
            glass = [f for f, role in zip(m.faces, m.roles) if role == "glass"]
            used = {i for f in solid for i in f}
            self.assertTrue(all(len(f) == 4 and not used.intersection(f) for f in glass))

    def test_faces_match_estimate(self):
        for b in CITY.buildings:
            self.assertEqual(len(MESHES[b.tag].faces), sky.estimate_faces(b))
        self.assertEqual(CITY.faces, sum(len(m.faces) for m in MESHES.values()))

    def test_budget_fallback(self):
        old = sky.FACE_BUDGET
        try:
            sky.FACE_BUDGET = int(CITY.faces * 0.8)
            small = plan(TEN)
        finally:
            sky.FACE_BUDGET = old
        lod1 = [b for b in small.buildings if b.lod == 1]
        self.assertTrue(lod1 and len(lod1) < len(small.buildings) and small.faces <= int(CITY.faces * 0.8))
        self.assertEqual(small.faces, sum(len(sky.building_mesh(b).faces) for b in small.buildings))
        far = max(abs(complex(*b.origin[:2])) for b in small.buildings if b.lod == 2)
        self.assertTrue(all(abs(complex(*b.origin[:2])) >= far for b in lod1))
        for b in lod1:
            m = sky.building_mesh(b)
            self.assertTrue(all(n == 1 for n in directed_edges(
                [f for f, r in zip(m.faces, m.roles) if r != "glass"]).values()))

    def test_layout_01_scale(self):
        lots = wide_layout()
        city = plan(lots)
        self.assertGreater(len(lots), 60)
        self.assertEqual(len(city.buildings), len(lots))
        self.assertEqual({b.family for b in city.buildings}, set(sky.FAMILIES))
        self.assertLessEqual(sum(1 + len(b.roof) for b in city.buildings), 20 * len(lots))
        self.assertLessEqual(city.faces, sky.FACE_BUDGET)
        front_row = [b for b in city.buildings if b.origin[1] + b.volumes[0].y1 > -59]
        self.assertTrue(front_row and all(b.roof for b in front_row))

    def test_hidden_sides_are_blank(self):
        for b in CITY.buildings:
            ox = b.origin[0]
            for w in b.windows:
                v = b.volumes[w.vol]
                self.assertNotEqual(w.side, "back")
                if w.side == "left":
                    self.assertGreater(ox + v.x0, VIEW[0])
                if w.side == "right":
                    self.assertLess(ox + v.x1, VIEW[1])


class Windows(unittest.TestCase):
    def test_one_window_scale_per_building(self):
        scales = set()
        for b in CITY.buildings:
            sizes = {(round(w.s1 - w.s0, 6), round(w.z1 - w.z0, 6)) for w in b.windows}
            self.assertEqual(sizes, {(round(b.win_w, 6), round(b.win_h, 6))})
            scales.add(sizes.pop())
        self.assertGreater(len(scales), 3)

    def test_floor_grid_and_symmetric_piers(self):
        for b in CITY.buildings:
            sill = {round((w.z0 - (w.floor + (0.5 if w.kind == "stair" else 0.0)) * b.floor_h), 6)
                    for w in b.windows}
            self.assertEqual(len(sill), 1)
            for (vi, side) in {(w.vol, w.side) for w in b.windows}:
                ws = [w for w in b.windows if (w.vol, w.side) == (vi, side) and w.floor == b.volumes[vi].k0
                      and w.kind != "stair"] or [w for w in b.windows if (w.vol, w.side) == (vi, side)]
                length = sky._frame(b.volumes[vi], side)[3]
                left = min(w.s0 for w in ws)
                right = length - max(w.s1 for w in ws)
                self.assertAlmostEqual(left, right, places=6)

    def test_rooms_disjoint_and_inside(self):
        deep = []
        for b in CITY.buildings:
            for vi, v in enumerate(b.volumes):
                boxes = [room_box(v, w) for w in b.windows if w.vol == vi]
                for box in boxes:
                    self.assertTrue(v.x0 < box[0] and box[3] < v.x1 and v.y0 < box[1] and box[4] < v.y1)
                    self.assertTrue(v.z0 < box[2] and box[5] < v.deck)
                self.assertIsNone(first_overlap(boxes), b.id)
            deep += [w.depth for w in b.windows if w.side == "front" and w.state == "open"]
        self.assertGreater(statistics.median(deep), 2.5)

    def test_rooms_wider_than_openings(self):
        for b in CITY.buildings:
            for w in b.windows:
                self.assertTrue(w.rs0 < w.s0 and w.s1 < w.rs1 and w.rz0 < w.z0 and w.z1 < w.rz1)


class Light(unittest.TestCase):
    def test_grouped_by_floor_not_uniform_noise(self):
        values = []
        for b in CITY.buildings:
            floors = floor_masks(b)
            if len(floors) < 5:
                continue
            groups = [[1 if x else 0 for x in g] for g in floors.values()]
            values.append(icc(groups))
            lit = [x for g in floors.values() for x in g]
            p = sum(lit) / len(lit)
            fr = [sum(g) / len(g) for g in groups if len(g) >= 6]
            dispersion = statistics.pvariance(fr) / (p * (1 - p) / statistics.mean(len(g) for g in groups))
            self.assertGreater(dispersion, 1.5, (b.id, dispersion))
            mean_run = statistics.mean(r for g in floors.values() for r in runs(g) or [0] if r)
            self.assertGreater(mean_run, 1.15 / (1 - p), (b.id, mean_run, p))
        self.assertGreater(min(values), 0.05)
        self.assertGreater(statistics.mean(values), 0.15)

    def test_no_repeated_pattern(self):
        """A tiled texture repeats one recognisable floor (3+ lit windows); chance pairs are allowed."""
        signatures = set()
        for b in CITY.buildings:
            masks = [tuple(g) for g in floor_masks(b, colour=True).values()
                     if len(g) >= 6 and 3 <= sum(map(bool, g)) < len(g)]
            if len(masks) >= 4:
                top = max(masks.count(m) for m in set(masks))
                self.assertLessEqual(top, max(2, 0.2 * len(masks)), b.id)
            signature = tuple(tuple(g) for g in floor_masks(b).values())
            self.assertNotIn(signature, signatures)
            signatures.add(signature)

    def test_dark_gaps(self):
        total = lit = 0
        for b in CITY.buildings:
            floors = floor_masks(b)
            flat = [x for g in floors.values() for x in g]
            total, lit = total + len(flat), lit + sum(flat)
            self.assertLess(sum(flat) / len(flat), 0.7, b.id)
            if b.floors >= 6:
                dark = [k for k, g in floors.items() if sum(g) <= 0.2 * len(g)]
                self.assertTrue(dark or set(range(b.floors)) - set(floors), b.id)
            with_gap = [g for g in floors.values() if len(g) >= 6 and any(r >= 3 for r in runs(g, False))]
            self.assertGreaterEqual(len(with_gap), 0.5 * len([g for g in floors.values() if len(g) >= 6]))
        self.assertTrue(0.2 < lit / total < 0.6, lit / total)

    def test_moderate_warm_and_cool(self):
        lit = [w for b in CITY.buildings for w in b.windows if w.state != "dark"]
        kelvin = [w.kelvin for w in lit]
        self.assertTrue(all(2300 <= k <= 7000 for k in kelvin))
        warm = sum(k <= 3300 for k in kelvin) / len(kelvin)
        cool = sum(k >= 4600 for k in kelvin) / len(kelvin)
        self.assertTrue(0.3 <= warm <= 0.75 and 0.1 <= cool <= 0.4, (warm, cool))
        self.assertTrue(all(0.1 <= w.power <= 2.7 for w in lit))
        for k in (2300, 2700, 4000, 6500, 7000):
            r, g, bl = sky.kelvin_rgb(k)
            self.assertAlmostEqual(0.2126 * r + 0.7152 * g + 0.0722 * bl, 1.0, places=6)
            self.assertTrue(min(r, g, bl) >= 0.0)
        self.assertGreater(sky.kelvin_rgb(2700)[0], sky.kelvin_rgb(6500)[0])
        self.assertGreater(sky.kelvin_rgb(6500)[2], sky.kelvin_rgb(2700)[2])

    def test_rooms_have_depth_cues(self):
        for b in CITY.buildings:
            m = MESHES[b.tag]
            for role in ("room",):
                lit = [f for f, r in zip(m.light, m.roles) if r == role and any(sum(c) > 0 for c in f)]
                self.assertTrue(lit)
                graded = [f for f in lit if max(sum(c) for c in f) > 1.05 * min(sum(c) for c in f)]
                self.assertGreater(len(graded), 0.3 * len(lit))


class Blender(unittest.TestCase):
    def test_objects_meshes_and_collection(self):
        bpy, objs, result = run_build(TEN)
        self.assertLessEqual(len(objs), 200)
        self.assertEqual(len(objs), result["objects"])
        self.assertEqual(len(objs), len(bpy.data.objects))
        self.assertTrue(all(o.name.startswith("03_") and o.data.name.startswith("03_") for o in objs))
        self.assertTrue(all(name.startswith(("03_", "lib_")) for name in bpy.data.materials))
        shells = [o for o in objs if o.parent is None]
        kits = [o for o in objs if o.parent is not None]
        self.assertEqual(len(shells), len(TEN))
        self.assertTrue(all(o.rotation_euler == (0.0, 0.0, 0.0) and o.scale == (1.0, 1.0, 1.0) for o in shells))
        users = {}
        for o in kits:
            users.setdefault(o.data.name, []).append(o)
            self.assertIn(o.parent, shells)
            q = o.rotation_euler[2] / (math.pi / 2)
            self.assertAlmostEqual(q, round(q), places=9)
            self.assertEqual(o.rotation_euler[:2], (0.0, 0.0))
        self.assertLessEqual(len(users), len(sky.ROOF_KIT))
        self.assertGreater(len(kits), 2 * len(users))
        self.assertTrue(all(len(v) >= 2 for v in users.values()))
        self.assertEqual(len(bpy.data.meshes), len(shells) + len(users))

    def test_mesh_payload(self):
        bpy, objs, _ = run_build(TEN)
        for o in objs:
            me = o.data
            self.assertEqual(len(me.polygons.values["material_index"]), len(me.faces))
            self.assertTrue(me.flat)
            self.assertLess(max(me.polygons.values["material_index"]), len(me.materials))
            self.assertTrue(all(mat is not None for mat in me.materials))
            names = [lay.name for lay in me.layers]
            self.assertIn("UVMap", names)
            if o.parent is None:
                self.assertIn(sky.LIGHT_ATTR, names)
                colors = next(lay.values for lay in me.layers if lay.name == sky.LIGHT_ATTR)
                self.assertTrue(all(v >= 0.0 for v in colors) and max(colors) > 0.5)

    def test_materials(self):
        bpy, objs, _ = run_build(TEN)
        interior = bpy.data.materials["03_interior"]
        attr = [n for n in interior.node_tree.nodes if n.bl_idname == "ShaderNodeAttribute"]
        self.assertEqual([a.attribute_name for a in attr], [sky.LIGHT_ATTR])
        self.assertEqual(interior.cycles.emission_sampling, 'NONE')
        emit = [n for n in interior.node_tree.nodes if n.bl_idname == "ShaderNodeEmission"][0]
        self.assertEqual(emit.inputs["Strength"].default_value, sky.WINDOW_RADIANCE)
        for name in ("03_interior", "03_glazing", "03_beacon"):
            tree = bpy.data.materials[name].node_tree
            out = [n for n in tree.nodes if n.bl_idname == "ShaderNodeOutputMaterial"][0]
            self.assertTrue(any(b is out.inputs["Surface"] for _, b in tree.links))


class Kit(unittest.TestCase):
    """Modular kit review after blender-environment-kits: pivot, grid, footprint, open edges, density."""

    def test_kit_pieces(self):
        for kind, (hx, hy) in sky.ROOF_KIT.items():
            m, slots = sky.kit_mesh(kind)
            xs, ys, zs = zip(*m.verts)
            self.assertAlmostEqual(min(zs), 0.0, places=9)
            self.assertLess(abs(min(xs) + max(xs)) + abs(min(ys) + max(ys)), 0.05, kind)
            self.assertTrue(max(xs) <= hx + 1e-9 and max(ys) <= hy + 1e-9, kind)
            self.assertLess(max(m.mats), len(slots))
            edges = directed_edges(m.faces)
            self.assertTrue(all(n == 1 and (e[1], e[0]) in edges for e, n in edges.items()), kind)

    def test_roof_layout(self):
        for b in CITY.buildings:
            v = b.volumes[-1]
            boxes = []
            for kind, x, y, z, q in b.roof:
                self.assertAlmostEqual(x / sky.ROOF_GRID, round(x / sky.ROOF_GRID), places=9)
                self.assertAlmostEqual(y / sky.ROOF_GRID, round(y / sky.ROOF_GRID), places=9)
                self.assertAlmostEqual(z, v.deck + 0.001, places=9)
                hx, hy = sky.ROOF_KIT[kind] if q % 2 == 0 else sky.ROOF_KIT[kind][::-1]
                box = (x - hx, y - hy, x + hx, y + hy)
                self.assertTrue(v.x0 + sky.PARAPET_T < box[0] and box[2] < v.x1 - sky.PARAPET_T)
                self.assertTrue(v.y0 + sky.PARAPET_T < box[1] and box[3] < v.y1 - sky.PARAPET_T)
                for o in boxes:
                    self.assertFalse(box[0] < o[2] and o[0] < box[2] and box[1] < o[3] and o[1] < box[3])
                boxes.append(box)
            self.assertGreaterEqual(len(b.roof), 2, b.id)
            self.assertLessEqual(1 + len(b.roof), 20)

    def test_density_warnings(self):
        """Window density per family within 25 % of the family median is only a warning."""
        warnings = []
        for fam in sky.FAMILIES:
            dens = {}
            for b in CITY.buildings:
                if b.family != fam:
                    continue
                area = sum(sky._frame(b.volumes[vi], side)[3] * (b.volumes[vi].z1 - max(0.0, b.volumes[vi].z0))
                           for vi, side in {(w.vol, w.side) for w in b.windows})
                dens[b.id] = len(b.windows) / area
            med = statistics.median(dens.values())
            warnings += ["%s lot %s window density %.3f vs median %.3f" % (fam, i, d, med)
                         for i, d in dens.items() if abs(d - med) > 0.25 * med]
        print("\nkit density warnings:", warnings or "none")
        self.assertIsInstance(warnings, list)


# ------------------------------------------------------------------ reflection preview
def reflection_extent(city, frames=(1, 145, 288)):
    """Visible height range of each front facade in the mirrored contract camera."""
    rows = []
    sensor_h = SPEC["camera"]["sensor"] * 9 / 16
    for b in city.buildings:
        front = b.origin[1] + b.volumes[0].y1
        for f in frames:
            x, y, z, shift = contract.pose(f)
            dist = -front - y            # mirrored camera at -y looks towards -Y
            ztop = z + 0.5 * sensor_h / SPEC["camera"]["lens"] * dist
            u = [0.5 - shift + (b.origin[0] + s - x) * SPEC["camera"]["lens"] / (dist * SPEC["camera"]["sensor"])
                 for s in (b.volumes[0].x0, b.volumes[0].x1)]
            rows.append((b.id, f, round(ztop, 1), round(max(0.0, min(u)), 3), round(min(1.0, max(u)), 3)))
    return rows


class Reflection(unittest.TestCase):
    def test_example_lots_reach_the_frame(self):
        city = plan(SPEC["example_lots"])
        rows = reflection_extent(city)
        for b in city.buildings:
            seen = [r for r in rows if r[0] == b.id and r[4] > r[3]]
            self.assertTrue(seen, b.id)
            self.assertTrue(any(w.state != "dark" and w.z0 < seen[0][2] for w in b.windows))


def _triangles(city):
    tris = []
    kits = {}
    for b in city.buildings:
        ox, oy, oz = b.origin
        albedo = {"concrete": 0.32, "aluminum": 0.45, "stone": 0.4}[b.facade]
        m = sky.building_mesh(b)
        items = [(m, (0.0, 0.0, 0.0, 0), [albedo, None, None, None])]
        for kind, x, y, z, q in b.roof:
            kits.setdefault(kind, sky.kit_mesh(kind))
            items.append((kits[kind][0], (x, y, z, q), [0.35, 0.35]))
        for mesh, (tx, ty, tz, q), alb in items:
            c, s = round(math.cos(q * math.pi / 2)), round(math.sin(q * math.pi / 2))
            for f, mat, role, light in zip(mesh.faces, mesh.mats, mesh.roles, mesh.light):
                if role == "glass":
                    continue
                pts = [mesh.verts[i] for i in f]
                pts = [(ox + tx + c * x - s * y, oy + ty + s * x + c * y, oz + tz + z) for x, y, z in pts]
                for i in range(1, len(pts) - 1):
                    a, b_, c_ = pts[0], pts[i], pts[i + 1]
                    e1 = [b_[k] - a[k] for k in range(3)]
                    e2 = [c_[k] - a[k] for k in range(3)]
                    n = (e1[1] * e2[2] - e1[2] * e2[1], e1[2] * e2[0] - e1[0] * e2[2], e1[0] * e2[1] - e1[1] * e2[0])
                    if sum(x * x for x in n) < 1e-12:
                        continue
                    if role in ("beacon",):
                        shade = ("emit", ((25.0, 0.75, 0.25),) * 3)
                    elif mesh is m and mat == sky.INTERIOR:
                        cl = [light[0], light[i], light[i + 1]]
                        shade = ("emit", tuple(tuple(v * sky.WINDOW_RADIANCE for v in col) for col in cl))
                    else:
                        shade = ("diffuse", (alb[min(mat, len(alb) - 1)] or 0.3, n))
                    tris.append((a, b_, c_, shade))
    return tris


def _bvh(tris):
    nodes = []
    order = []

    def bounds(ids):
        lo = [min(min(tris[i][k][a] for k in range(3)) for i in ids) for a in range(3)]
        hi = [max(max(tris[i][k][a] for k in range(3)) for i in ids) for a in range(3)]
        return lo, hi

    def make(ids):
        lo, hi = bounds(ids)
        node = [lo, hi, None, None, len(order), 0]
        nodes.append(node)
        if len(ids) <= 4:
            order.extend(ids)
            node[5] = len(ids)
            return node
        axis = max(range(3), key=lambda a: hi[a] - lo[a])
        ids.sort(key=lambda i: tris[i][0][axis] + tris[i][1][axis] + tris[i][2][axis])
        mid = len(ids) // 2
        node[2], node[3] = make(ids[:mid]), make(ids[mid:])
        return node
    sys.setrecursionlimit(10000)
    return make(list(range(len(tris)))), order


def _cast(root, order, tris, o, d):
    inv = tuple(1.0 / v if abs(v) > 1e-12 else 1e12 for v in d)
    best, hit = 1e30, None
    stack = [root]
    while stack:
        node = stack.pop()
        lo, hi = node[0], node[1]
        t0, t1 = 0.0, best
        for a in range(3):
            ta, tb = (lo[a] - o[a]) * inv[a], (hi[a] - o[a]) * inv[a]
            if ta > tb:
                ta, tb = tb, ta
            t0, t1 = max(t0, ta), min(t1, tb)
            if t0 > t1:
                break
        else:
            if node[5]:
                for i in order[node[4]:node[4] + node[5]]:
                    a, b, c, _ = tris[i]
                    e1 = (b[0] - a[0], b[1] - a[1], b[2] - a[2])
                    e2 = (c[0] - a[0], c[1] - a[1], c[2] - a[2])
                    p = (d[1] * e2[2] - d[2] * e2[1], d[2] * e2[0] - d[0] * e2[2], d[0] * e2[1] - d[1] * e2[0])
                    det = e1[0] * p[0] + e1[1] * p[1] + e1[2] * p[2]
                    if abs(det) < 1e-14:
                        continue
                    s = (o[0] - a[0], o[1] - a[1], o[2] - a[2])
                    u = (s[0] * p[0] + s[1] * p[1] + s[2] * p[2]) / det
                    if u < 0 or u > 1:
                        continue
                    q = (s[1] * e1[2] - s[2] * e1[1], s[2] * e1[0] - s[0] * e1[2], s[0] * e1[1] - s[1] * e1[0])
                    v = (d[0] * q[0] + d[1] * q[1] + d[2] * q[2]) / det
                    if v < 0 or u + v > 1:
                        continue
                    t = (e2[0] * q[0] + e2[1] * q[1] + e2[2] * q[2]) / det
                    if 1e-6 < t < best:
                        best, hit = t, (i, u, v)
            else:
                stack += [node[2], node[3]]
    return hit


def preview(frames=(1, 145, 288), width=320, lots=None, crop=(0.0, 0.0, 1.0, 1.0), gain=0.25, tag="reflection"):
    """Mirror the contract camera in the glass plane y=0 and trace emission only.

    crop = (u0, v0, u1, v1) of the frame; gain stands in for glass reflectance and exposure.
    """
    out_dir = ROOT / "build" / "03-skyline"
    out_dir.mkdir(parents=True, exist_ok=True)
    city = plan(lots or SPEC["example_lots"])
    tris = _triangles(city)
    root, order = _bvh(tris)
    height = width * 9 // 16
    cam = SPEC["camera"]
    stats = []
    for f in frames:
        x, y, z, shift = contract.pose(f)
        eye = (x, -y, z)
        pixels, lit, warm, cool, sky_top = bytearray(), 0, 0, 0, 0
        for j in range(height):
            for i in range(width):
                u = crop[0] + (crop[2] - crop[0]) * (i + 0.5) / width
                v = crop[3] - (crop[3] - crop[1]) * (j + 0.5) / height
                d = ((u - 0.5 + shift) * cam["sensor"] / cam["lens"], -1.0,
                     (v - 0.5) * cam["sensor"] * 9 / 16 / cam["lens"])
                hit = _cast(root, order, tris, eye, d)
                if hit is None:
                    col = (0.016, 0.024, 0.048) if d[2] < 0 else (0.048, 0.072, 0.16)
                    sky_top += v > 0.75
                else:
                    tri, bu, bv = hit
                    kind, data = tris[tri][3]
                    if kind == "emit":
                        col = tuple((1 - bu - bv) * data[0][k] + bu * data[1][k] + bv * data[2][k] for k in range(3))
                        if sum(col) > 0.3:
                            lit += 1
                            warm += col[0] > 4.0 * col[2]          # below about 3400 K
                            cool += col[0] < 2.0 * col[2]          # above about 4500 K
                    else:
                        albedo, n = data
                        ln = math.sqrt(sum(c * c for c in n))
                        up = max(0.0, n[2] / ln)
                        col = tuple(albedo * c * (0.25 + 0.75 * up) for c in (0.048, 0.064, 0.12))
                for c in col:
                    c *= gain
                    c = c / (1.0 + c)
                    c = 12.92 * c if c <= 0.0031308 else 1.055 * c ** (1 / 2.4) - 0.055
                    pixels.append(max(0, min(255, int(round(c * 255)))))
        ppm = out_dir / ("%s_f%03d.ppm" % (tag, f))
        ppm.write_bytes(b"P6 %d %d 255\n" % (width, height) + bytes(pixels))
        png = ppm.with_suffix(".png")
        try:
            subprocess.run(["ffmpeg", "-loglevel", "error", "-y", "-i", str(ppm), str(png)], check=True)
        except (OSError, subprocess.CalledProcessError):
            png = ppm
        stats.append(dict(frame=f, image=str(png.relative_to(ROOT)), lit=round(lit / (width * height), 4),
                          warm=round(warm / max(1, lit), 3), cool=round(cool / max(1, lit), 3),
                          sky_in_top_quarter=round(sky_top / (width * height / 4), 3)))
    return stats


def fuzz(trials=40):
    """Random layouts and seeds: hard invariants must always hold, soft statistics are counted."""
    import random
    hard, soft, buildings = {}, {}, 0

    def bump(table, key):
        table[key] = table.get(key, 0) + 1
    for trial in range(trials):
        r = random.Random(trial)
        lots, x = [], -90.0
        for i in range(10):
            w, d = r.uniform(4, 40), r.uniform(4, 30)
            h = r.choice([r.uniform(4, 30), r.uniform(20, 80), r.uniform(60, 220)])
            lots.append(dict(id=i + 1 + 100 * r.randrange(3), x=x + w / 2, y=-61 - d / 2 - r.uniform(0, 80),
                             width=w, depth=d, height=h))
            x += w + r.uniform(2, 12)
        city = sky.plan_city(lots, r.randrange(1, 10 ** 6), VIEW)
        for b in city.buildings:
            buildings += 1
            m = sky.building_mesh(b)
            solid = [f for f, role in zip(m.faces, m.roles) if role != "glass"]
            edges = directed_edges(solid)
            if any(n != 1 or (e[1], e[0]) not in edges for e, n in edges.items()):
                bump(hard, "open or doubled edge")
            if any(signed_volume(m.verts, c) <= 0 for c in components(solid)):
                bump(hard, "inward shell")
            if len(m.faces) != sky.estimate_faces(b):
                bump(hard, "estimate")
            if len({(round(w.s1 - w.s0, 6), round(w.z1 - w.z0, 6)) for w in b.windows}) > 1:
                bump(hard, "window scale")
            if abs(b.volumes[-1].z1 - b.height) > 1e-6 or 1 + len(b.roof) > 20:
                bump(hard, "height or objects")
            for vi, v in enumerate(b.volumes):
                boxes = sorted(room_box(v, w) for w in b.windows if w.vol == vi)
                if any(not (v.x0 < q[0] and q[3] < v.x1 and v.y0 < q[1] and q[4] < v.y1 and v.z0 < q[2]
                            and q[5] < v.deck) for q in boxes):
                    bump(hard, "room outside volume")
                if first_overlap(boxes):
                    bump(hard, "room overlap")
            floors = floor_masks(b)
            flat = [x for g in floors.values() for x in g]
            if b.floors < 5 or len(flat) <= 2 * len(floors) or not 0 < sum(flat) < len(flat):
                continue
            groups = [[1 if x else 0 for x in g] for g in floors.values()]
            if icc(groups) <= 0.05:
                bump(soft, "floor ICC <= 0.05")
            if b.floors >= 6 and not [g for g in floors.values() if sum(g) <= 0.2 * len(g)]:
                bump(soft, "no mostly dark floor")
            if sum(flat) / len(flat) >= 0.7:
                bump(soft, "lit share >= 0.7")
    return dict(trials=trials, buildings=buildings, hard=hard, soft=soft)


if __name__ == "__main__":
    if "--fuzz" in sys.argv:
        print(fuzz())
    elif "--preview" in sys.argv:
        which = TEN if "--ten" in sys.argv else None
        for row in reflection_extent(plan(which or SPEC["example_lots"])):
            print("extent", row)
        for row in preview(lots=which, tag="ten" if which else "reflection"):
            print("preview", row)
        if "--zoom" in sys.argv:
            for row in preview(frames=(145,), width=480, lots=which, crop=(0.2, 0.5, 0.45, 0.64), tag="zoom"):
                print("zoom", row)
    else:
        for row in sky.describe(CITY):
            print(row)
        unittest.main(argv=[sys.argv[0], "-v"])
