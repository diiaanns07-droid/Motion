"""Isolated checks for unit 03 without Blender.

    python units/03-skyline/test_skyline.py            # unit tests
    python units/03-skyline/test_skyline.py --preview  # schematic reflection into build/03-skyline/
    python units/03-skyline/test_skyline.py --fuzz     # 40 random layouts and seeds
    python units/03-skyline/measure.py                 # screen-space estimate, see measure.py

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
measure = _load("measure_03", HERE / "measure.py")
SPEC = contract.SPEC
VIEW = sky.view_range(SPEC, ROOT)
VIEWER = sky.make_viewer(SPEC, ROOT)
OPEN_ROLES = ("glass", "curtain", "partition")   # free quads inside an opening, not part of a shell
wide_layout = measure.wide_layout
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
    return sky.plan_city(lots, seed, VIEW, viewer=VIEWER)


def window_light(w):
    return (w.state, w.style, w.kelvin, w.tint, w.power, w.share, w.depth)


def building_digest(b):
    m = sky.building_mesh(b)
    return hashlib.sha256(repr((b.family, b.origin, m.verts, m.faces, m.mats, m.light, b.roof)).encode()).hexdigest()


def ray_reaches(eye, p, vols, own, frame, half_post):
    """Segment from the mirrored camera to p misses every other volume and every post."""
    u = (measure.project(frame, p, True)[0]) / measure.WIDTH
    k = SPEC["camera"]["lens"] / SPEC["camera"]["sensor"]
    post = half_post * k / eye[1]           # eye is the camera mirrored to y > 0
    if not 0.0 <= u <= 1.0 or any(abs(u - contract.screen_x(frame, e)) < post for e in SPEC["panes"]["edges"]):
        return False
    d = tuple(q - e for q, e in zip(p, eye))
    for b, vi, lo, hi in vols:
        if (b, vi) == own:
            continue
        t0, t1 = 0.0, 1.0 - 1e-6
        for i in range(3):
            if abs(d[i]) < 1e-12:
                if not lo[i] <= eye[i] <= hi[i]:
                    break
                continue
            ta, tb = sorted(((lo[i] - eye[i]) / d[i], (hi[i] - eye[i]) / d[i]))
            t0, t1 = max(t0, ta), min(t1, tb)
            if t0 > t1:
                break
        else:
            return False
    return True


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
            floors.setdefault(w.floor, []).extend([lit] * w.count)      # a merged cell: its run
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
        """A lot planned alone equals the same lot in the full city (base plan, ids and seed).

        Round 3: the camera passes read occlusion by other lots, so with the camera a window
        may differ only in light and only where a pass touched it; the geometry stays."""
        base = lambda lots, seed=SPEC["seed"]: sky.plan_city(lots, seed, VIEW)
        full = {b.id: building_digest(b) for b in base(TEN).buildings}
        part = {b.id: building_digest(b) for b in base(TEN[::3]).buildings}
        self.assertTrue(part and all(full[i] == d for i, d in part.items()))
        other = {b.id: building_digest(b) for b in base(TEN, seed=SPEC["seed"] + 1).buildings}
        self.assertTrue(any(full[i] != d for i, d in other.items()), "seed must matter")
        full = {b.id: b for b in plan(TEN).buildings}
        for b in plan(TEN[::3]).buildings:
            a = full[b.id]
            ma, mb = sky.building_mesh(a), sky.building_mesh(b)
            self.assertEqual((ma.verts, ma.faces, a.roof), (mb.verts, mb.faces, b.roof))
            for wa, wb in zip(a.windows, b.windows):
                if not (wa.rule or wb.rule):
                    self.assertEqual(window_light(wa), window_light(wb))

    def test_example_lots_standalone(self):
        bpy, objs, result = run_build([])        # empty lots fall back to spec.example_lots
        self.assertEqual(result["buildings"], len(SPEC["example_lots"]))
        self.assertEqual(len({o.props["03_family"] for o in objs if "03_family" in o.props}), 2)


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
            solid = [f for f, role in zip(m.faces, m.roles) if role not in OPEN_ROLES]
            edges = directed_edges(solid)
            self.assertTrue(all(n == 1 for n in edges.values()), "edge used twice in one direction")
            self.assertTrue(all((b_, a) in edges for a, b_ in edges), "open edge")
            for comp in components(solid):
                self.assertGreater(signed_volume(m.verts, comp), 0.0, "inward shell")
            glass = [f for f, role in zip(m.faces, m.roles) if role in OPEN_ROLES]
            used = {i for f in solid for i in f}
            self.assertTrue(all(len(f) == 4 and not used.intersection(f) for f in glass))

    def test_faces_match_estimate(self):
        for b in CITY.buildings:
            self.assertEqual(len(MESHES[b.tag].faces), sky.estimate_faces(b))
        self.assertEqual(CITY.faces, sum(len(m.faces) for m in MESHES.values()))

    def test_budget_fallback(self):
        screen = {b.id: b.lod for b in CITY.buildings}
        old = sky.FACE_BUDGET
        try:
            sky.FACE_BUDGET = int(CITY.faces * 0.8)
            small = plan(TEN)
        finally:
            sky.FACE_BUDGET = old
        lowered = [b for b in small.buildings if b.lod < screen[b.id]]
        kept = [b for b in small.buildings if b.lod == screen[b.id]]
        self.assertTrue(lowered and kept and small.faces <= int(CITY.faces * 0.8))
        self.assertEqual(small.faces, sum(len(sky.building_mesh(b).faces) for b in small.buildings))
        near = max(abs(complex(*b.origin[:2])) for b in kept)
        self.assertTrue(all(abs(complex(*b.origin[:2])) >= near for b in lowered))
        for b in lowered:
            m = sky.building_mesh(b)
            edges = directed_edges([f for f, r in zip(m.faces, m.roles) if r not in OPEN_ROLES])
            self.assertTrue(all(n == 1 and (e[1], e[0]) in edges for e, n in edges.items()))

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
        """Merged cells of round 3 stand for runs of windows and are checked in Round3."""
        scales = set()
        for b in CITY.buildings:
            sizes = {(round(w.s1 - w.s0, 6), round(w.z1 - w.z0, 6)) for w in b.windows if w.energy is None}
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
                if w.energy is not None:         # a merged flat cell has no room
                    continue
                self.assertTrue(w.rs0 < w.s0 and w.s1 < w.rs1 and w.rz0 < w.z0 and w.z1 < w.rz1)


class Light(unittest.TestCase):
    def test_grouped_by_floor_not_uniform_noise(self):
        """Floor grouping per building where the sample is large enough (100+ windows; with
        nine floors of seven windows the ICC error is about 0.1), and for the whole city."""
        values = []
        for b in CITY.buildings:
            floors = floor_masks(b)
            if len(floors) < 5:
                continue
            groups = [[1 if x else 0 for x in g] for g in floors.values()]
            values.append(icc(groups))
            lit = [x for g in floors.values() for x in g]
            p = sum(lit) / len(lit)
            mean_run = statistics.mean(r for g in floors.values() for r in runs(g) or [0] if r)
            self.assertGreater(mean_run, 1.15 / (1 - p), (b.id, mean_run, p))
            if len(lit) < 100:
                continue
            fr = [sum(g) / len(g) for g in groups if len(g) >= 6]
            dispersion = statistics.pvariance(fr) / (p * (1 - p) / statistics.mean(len(g) for g in groups))
            self.assertGreater(dispersion, 1.5, (b.id, dispersion))
            self.assertGreater(values[-1], 0.05, b.id)
        self.assertGreater(statistics.mean(values), 0.15)
        self.assertGreaterEqual(sum(v > 0.05 for v in values), 0.8 * len(values))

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
        self.assertTrue(all(1900 <= k <= 7000 for k in kelvin))
        warm = sum(k <= 3300 for k in kelvin) / len(kelvin)
        cool = sum(k >= 4600 for k in kelvin) / len(kelvin)
        self.assertTrue(0.3 <= warm <= 0.75 and 0.1 <= cool <= 0.4, (warm, cool))
        self.assertTrue(all(0.1 <= w.power <= 1.8 for w in lit if not w.rule and w.energy is None))
        for w in lit:                          # round 3: reduced groups keep a share of that range
            limit = {"hero": sky.CALM, "drawing": sky.QUIET}.get(w.rule, 1.0) * 1.8
            self.assertLessEqual(w.power, limit + 1e-9, w.rule)
        home = [w for w in lit if w.kind == "home"]
        self.assertLessEqual(sum(w.kelvin >= 4600 for w in home) / len(home), 0.12)    # rare cool kitchens
        for k in (2300, 2700, 4000, 6500, 7000):
            r, g, bl = sky.kelvin_rgb(k)
            self.assertAlmostEqual(0.2126 * r + 0.7152 * g + 0.0722 * bl, 1.0, places=6)
            self.assertTrue(min(r, g, bl) >= 0.0)
        self.assertGreater(sky.kelvin_rgb(2700)[0], sky.kelvin_rgb(6500)[0])
        self.assertGreater(sky.kelvin_rgb(6500)[2], sky.kelvin_rgb(2700)[2])

    def test_rooms_have_depth_cues(self):
        for b in CITY.buildings:
            if b.lod < 2:
                continue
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
        shells = [o for o in objs if o.parent is None and o.name != "03_ground"]
        kits = [o for o in objs if o.parent is not None]
        self.assertEqual(len(shells), len(TEN))
        self.assertEqual([o.name for o in objs if o.parent is None and o not in shells], ["03_ground"])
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
        self.assertEqual(len(bpy.data.meshes), len(shells) + len(users) + 1)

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
            if o.parent is None and o.name != "03_ground":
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
        for name in ("03_interior", "03_glazing", "03_beacon", "03_far_facade", "03_ground"):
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


class Round2(unittest.TestCase):
    """Second-round review: ground, hero background, far line, screen detail, light groups."""

    @classmethod
    def setUpClass(cls):
        cls.street = sky.street_params(SPEC)
        cls.ground_z = cls.street["road_z"] + cls.street["curb"]
        cls.ground = sky.ground_mesh(CITY, VIEWER, cls.street["street_end_y"], cls.ground_z)
        cls.bare = sky.plan_city(TEN, SPEC["seed"], VIEW)        # first-round call: no hero cut

    def test_ground_surface(self):
        m, street_end = self.ground, self.street["street_end_y"]
        ys = [v[1] for v in m.verts]
        self.assertAlmostEqual(max(ys), street_end, places=6)
        self.assertTrue(all(abs(v[2] - self.ground_z) < 1e-6 for v in m.verts))
        self.assertLessEqual(len(m.faces), 30)
        self.assertTrue(all(sky._newell([m.verts[i] for i in f])[2] > 0 for f in m.faces))
        edges = directed_edges(m.faces)
        self.assertTrue(all(n == 1 for n in edges.values()))
        half = min(max(abs(v[0]) for v in m.verts if abs(v[1] - y) < 1e-6) for y in set(ys))
        self.assertGreater(half, max(abs(b.origin[0]) + 0.5 * b.width for b in CITY.buildings))
        self.assertLess(min(ys), min(b.origin[1] + b.volumes[0].y0 for b in CITY.buildings) - 50)

    def test_nothing_on_the_street_of_04(self):
        limit = self.street["street_end_y"]
        for b in CITY.buildings:
            top = max(v[1] for v in MESHES[b.tag].verts) + b.origin[1]
            self.assertLessEqual(top, limit - sky.STREET_CLEAR + 1e-6, b.id)
            self.assertAlmostEqual(b.origin[2], self.ground_z)
            self.assertLess(b.volumes[0].z0, 0.0)            # the plinth reaches below the ground
        self.assertLessEqual(max(v[1] for v in self.ground.verts), limit + 1e-9)

    def test_hero_background_dark(self):
        """Independent check with the contract projection and an exact ray test.

        Round 3 changed the requirement (tasks/third-03-skyline.md): instead of darkening
        every opening projected into the disk, only openings really seen there (not behind a
        post or another volume) are reduced. Every lit opening inside the disk on an odd frame
        that a ray from the mirrored camera reaches carries the hero rule (CALM of its light)
        or the free-spot rule (dark)."""
        hero, radius = measure.HERO["center"], measure.HERO["radius"]
        half = 0.5 * SPEC["panes"]["post_width"]
        for city in (CITY, plan(SPEC["example_lots"]), plan(wide_layout())):
            vols = [(b, vi, tuple(o + c for o, c in zip(b.origin, (v.x0, v.y0, v.z0))),
                     tuple(o + c for o, c in zip(b.origin, (v.x1, v.y1, v.z1))))
                    for b in city.buildings for vi, v in enumerate(b.volumes)]
            openings = []
            for b in city.buildings:
                for w in b.windows:
                    if w.state == "dark":
                        continue
                    v = b.volumes[w.vol]
                    openings.append((b, w, [sky._world(b, v, w.side, s, z) for s, z in
                                            ((w.s0, w.z0), (w.s1, w.z0), (w.s1, w.z1), (w.s0, w.z1))]))
            for f in range(1, SPEC["frames"] + 1, 2):
                cx, cy = measure.project(f, hero)
                x, y, z, _ = contract.pose(f)
                depth = hero[1] - y
                r = sky.HERO_HALO * radius * SPEC["camera"]["lens"] / (depth * SPEC["camera"]["sensor"]) * measure.WIDTH
                if not -r < cx < measure.WIDTH + r:
                    continue
                for b, w, corners in openings:
                    pts = [measure.project(f, c, True) for c in corners]
                    dx = max(min(p[0] for p in pts) - cx, 0.0, cx - max(p[0] for p in pts))
                    dy = max(min(p[1] for p in pts) - cy, 0.0, cy - max(p[1] for p in pts))
                    if dx * dx + dy * dy > r * r:
                        continue
                    centre = tuple(sum(c[i] for c in corners) / 4 for i in range(3))
                    if not any(ray_reaches((x, -y, z), p, vols, (b, w.vol), f, half) for p in corners + [centre]):
                        continue
                    self.assertIn(w.rule, ("hero", "spot", "drawing"), (b.id, w.kind, w.floor, f))
                    self.assertLessEqual(w.power, sky.CALM * 1.8 + 1e-9)

    def test_far_line(self):
        wide = plan(wide_layout())
        rows = []
        for b in wide.buildings:
            for w in b.windows:
                if w.energy is not None:         # a merged cell carries fade and haze in its light
                    continue
                y = sky._world(b, b.volumes[w.vol], w.side, 0.5 * (w.s0 + w.s1), 0.5 * (w.z0 + w.z1))[1]
                rows.append((sky._depth(y), w.fade, w.desat))
        rows.sort()
        self.assertTrue(all(a[1] >= b_[1] - 1e-9 and a[2] <= b_[2] + 1e-9 for a, b_ in zip(rows, rows[1:])))
        self.assertTrue(rows[0][1] == 1.0 and rows[-1][1] < 0.6 and rows[-1][2] > 0.6)
        line = measure.far_line(sky, wide, sky.WINDOW_RADIANCE)
        near, far = line["<100 m"], line[">200 m"]
        self.assertGreater(near[2] - far[2], 0.3)            # saturation drops with distance
        self.assertGreater(near[1], far[1])                  # so does the window contrast
        for b in CITY.buildings:
            depth = sky._depth(b.origin[1] + b.volumes[0].y1)
            self.assertEqual(b.far, depth > sky.FAR_START)
            walls = [l for l, r in zip(MESHES[b.tag].light, MESHES[b.tag].roles) if r == "wall"]
            lifted = max(sum(c) for face in walls for c in face)
            self.assertTrue(lifted > 0 if b.far else lifted == 0, b.id)

    def test_screen_detail(self):
        for b in CITY.buildings:
            want = 2 if b.lod_px >= sky.LOD_PX[0] else 1 if b.lod_px >= sky.LOD_PX[1] else 0
            self.assertEqual(b.lod, want, b.id)
        far = plan([dict(id=3, x=0, y=-260, width=30, depth=20, height=40),
                    dict(id=4, x=60, y=-700, width=30, depth=20, height=40)])
        self.assertEqual(sorted(b.lod for b in far.buildings), [0, 1])
        for b in far.buildings:
            m = sky.building_mesh(b)
            self.assertEqual(len(m.faces), sky.estimate_faces(b))
            self.assertFalse({"glass", "frame", "curtain"} & set(m.roles))
            edges = directed_edges(m.faces)
            self.assertTrue(all(n == 1 and (e[1], e[0]) in edges for e, n in edges.items()))

    def test_light_groups(self):
        city = self.bare
        styles = {}
        for b in city.buildings:
            for w in b.windows:
                if w.state != "dark":
                    styles[w.style] = styles.get(w.style, 0) + 1
            rows = {}
            for w in sorted(b.windows, key=lambda w: (w.vol, sky.SIDE_RANK[w.side], w.s0)):
                rows.setdefault((w.floor, w.kind), []).append(w)
            for (floor, kind), ws in rows.items():
                if kind == "office":
                    flags = [w.state != "dark" for w in ws]
                    self.assertLessEqual(max(runs(flags) or [0]), sky.RUN_CAP, (b.id, floor))
                if kind == "shop":
                    units = [u for u in sky._runs(ws)]
                    opened = [all(w.style == "shop" for w in u) and u[0].state != "dark" for u in units]
                    self.assertFalse(any(a and c for a, c in zip(opened, opened[1:])), (b.id, floor))
            columns = {}
            for w in b.windows:
                if w.kind == "stair":
                    columns.setdefault((w.vol, w.side, w.col), []).append(w)
            for ws in columns.values():
                flags = [w.state != "dark" for w in sorted(ws, key=lambda w: w.floor)]
                timer = len(runs(flags)) <= 1 and sum(flags) <= 4
                self.assertTrue(timer or sum(flags) >= 0.6 * len(flags), b.id)
            homes = [w for w in b.windows if w.kind == "home" and w.state != "dark"]
            amber = [w for w in homes if w.kelvin <= 2300 and w.style == "lamp"]
            if len(homes) >= 5:
                self.assertTrue(1 <= len(amber) <= 3, (b.id, len(amber)))
        for style in ("strip", "partition", "curtain", "lamp", "ceiling", "shop"):
            self.assertGreater(styles.get(style, 0), 0, style)
        self.assertGreater(sum(1 for b in city.buildings for w in b.windows if w.share), 10)

    def test_emission_equal_across_states(self):
        light = {}
        for stage in STATES:
            bpy, objs, _ = run_build(TEN, stage)
            light[stage] = (bpy.data.materials["03_interior"].node_tree.nodes,
                            {me.name: next((lay.values for lay in me.layers if lay.name == sky.LIGHT_ATTR), None)
                             for me in bpy.data.meshes.values()})
        first = light[STATES[0]][1]
        self.assertTrue(any(v for v in first.values()))
        for stage in STATES[1:]:
            self.assertEqual(light[stage][1], first, stage)
        strengths = {stage: [n.inputs["Strength"].default_value for n in nodes if n.bl_idname == "ShaderNodeEmission"]
                     for stage, (nodes, _) in light.items()}
        self.assertEqual(len({tuple(v) for v in strengths.values()}), 1)
        self.assertEqual(strengths[STATES[0]], [sky.WINDOW_RADIANCE])

    def test_projection_matches_contract(self):
        """On the second-round base core.contract.project exists; the module's copy must agree."""
        project = getattr(contract, "project", None)
        if project is None:
            self.skipTest("first-round base: core.contract.project is absent")
        for f in (1, 81, 145, 208, 288):
            for point in ((-16.0, -76.0, 12.0), (30.0, -140.0, 0.4), tuple(VIEWER.hero)):
                mirror = point[1] < 0
                a, b_ = VIEWER.project(f, point, mirror), project(f, point, mirror=mirror)
                self.assertAlmostEqual(a[0], b_[0], places=9)
                self.assertAlmostEqual(a[1], b_[1], places=9)

    def test_first_round_base(self):
        """No spec.continuity and no contract module: compact fallbacks keep the build working."""
        import copy
        old = copy.deepcopy(SPEC)
        old.pop("continuity", None)
        self.assertEqual(sky.street_params(old), sky.STREET_FALLBACK)
        self.assertEqual(sky.make_viewer(old, ROOT).hero, tuple(sky.HERO_FALLBACK["center"]))
        bpy = fake_bpy()
        coll = SimpleNamespace(name="03-skyline", objects=SimpleNamespace(linked=[]))
        coll.objects.link = coll.objects.linked.append
        result = sky.build(dict(bpy=bpy, scene=SimpleNamespace(), collection=coll, stage="shell", spec=old,
                                materials=library(bpy), lots=[]))
        self.assertEqual(result["buildings"], len(old["example_lots"]))
        self.assertFalse(any("hero" in line for line in result["report"]))   # no contract, no cut
        ground = bpy.data.meshes["03_ground"]
        self.assertTrue(all(abs(v[2] - sky.GROUND_Z) < 1e-6 for v in ground.verts))

    def test_screen_estimate(self):
        """Estimate without glass or Blender (measure.py): centre calm, hero disk dark, top alive.

        Round 3: calmed groups may still glow faintly in the disk (lit pixels), none reads
        as a light rectangle (bright pixels); posts are blanked as in the glazing."""
        city = plan(wide_layout())
        for f in (115, 250, 279):
            row = measure.measure_frame(sky, city, f, sky.WINDOW_RADIANCE, posts=True)
            self.assertLessEqual(row["centre_band_share"], 0.07, row)
            self.assertLessEqual(row["bright_run_px"], 120, row)
            self.assertGreaterEqual(row["top15_lit_windows"], 60, row)
            if row["halo_bright_px"] is not None:
                self.assertEqual(row["halo_bright_px"], 0, row)


class Round3(unittest.TestCase):
    """Third round (tasks/third-03-skyline.md): two views of one city, selective reduction
    behind the ornament, a free spot at 432, staged apartments, energy merge, drawing guard."""

    @classmethod
    def setUpClass(cls):
        cls.wide = plan(wide_layout())
        cls.example = plan(SPEC["example_lots"])

    def test_closeup_camera_matches_the_brief(self):
        """Fallback formulas of round-three.md and the published centre of the ornament."""
        A, B, H = (3.98, -1.86, 1.43), (3.465, 1.842, 1.36), (3.40, 2.38, 1.34)
        unit = lambda v: tuple(c / math.sqrt(sum(x * x for x in v)) for c in v)
        for f in (289, 300, 342, 343, 352, 372, 408, 432):
            t = (f - 288) / 144
            u = t ** 3 * (10 - 15 * t + 6 * t * t)
            d0, d1 = math.dist(A, H), math.dist(B, H)
            p = (d0 - d0 * (d1 / d0) ** u) / (d0 - d1)
            bend = math.sin(math.pi * p) ** 2
            eye = tuple(a + (b - a) * p + c * bend for a, b, c in zip(A, B, (-0.30, 0.0, 0.09)))
            k = 1 - (1 - u) ** 4
            look = unit(tuple(h - e for h, e in zip(H, eye)))
            forward = unit(tuple(a + (b - a) * k for a, b in zip((0.0, 1.0, 0.0), look)))
            got = VIEWER.camera_at(f)
            for a, b in zip(got[0] + got[1], eye + forward):
                self.assertAlmostEqual(a, b, places=6)
            self.assertAlmostEqual(got[2], -0.18706 * (1 - k), places=5)
            self.assertAlmostEqual(got[3], 32 + 19 * u, places=9)
        self.assertLess(VIEWER.camera_at(342)[0][1], 0.0)          # the eye crosses the pane
        self.assertGreater(VIEWER.camera_at(343)[0][1], 0.0)        # between 342 and 343
        for f, ref in ((279, (0.57699, 0.53509)), (288, (0.56547, 0.53354))):
            for a, b in zip(VIEWER.project(f, H, mirror=False), ref):
                self.assertAlmostEqual(a, b, delta=5e-5)
        for f, ref in ((352, (0.52440, 0.51641)), (432, (0.5, 0.5))):
            for a, b in zip(sky._ball_uv(VIEWER, f, H), ref):
                self.assertAlmostEqual(a, b, delta=5e-5)

    def test_closeup_matches_core_extension(self):
        path = ROOT / "core" / "extension.py"
        if not path.exists():
            self.skipTest("first-round base: core/extension.py is absent (checked against the brief above)")
        sys.path.insert(0, str(path.parent))         # extension.py imports its sibling contract
        try:
            ext = _load("extension_03", path)
        finally:
            sys.path.remove(str(path.parent))
        for f in (289, 342, 343, 352, 372, 408, 432):
            mine, theirs = VIEWER.camera_at(f), ext.camera_at(f)
            for a, b in zip(mine[0] + mine[1] + (mine[2], mine[3]), theirs[0] + theirs[1] + (theirs[2], theirs[3])):
                self.assertAlmostEqual(a, b, places=9)
            for u, v in ((0.5, 0.5), (0.47, 0.47), (0.45, 0.55), (0.52, 0.49)):
                a, b = VIEWER.ray(f, u, v), ext.reflection_ray(f, u, v)
                self.assertEqual(a is None, b is None)
                if a:
                    for x, y in zip(a[0] + a[1], b[0] + b[1]):
                        self.assertAlmostEqual(x, y, places=9)

    def test_reflection_ray_is_a_mirror(self):
        ray = VIEWER.ray(432, 0.47, 0.47)
        hit, out = ray
        self.assertAlmostEqual(math.dist(hit, VIEWER.hero), VIEWER.hero_r, places=9)
        eye = VIEWER.camera_at(432)[0]
        n = tuple((h - c) / VIEWER.hero_r for h, c in zip(hit, VIEWER.hero))
        inc = tuple((h - e) / math.dist(hit, eye) for h, e in zip(hit, eye))
        self.assertAlmostEqual(-sum(a * b for a, b in zip(inc, n)), sum(a * b for a, b in zip(out, n)), places=9)
        for a, b in zip(hit + out, (3.4004, 2.2954, 1.3486, -0.1305, -0.9761, 0.1740)):
            self.assertAlmostEqual(a, b, delta=2e-4)
        self.assertTrue(VIEWER.through_glass(hit, out))
        self.assertIsNone(VIEWER.ray(432, 0.1, 0.1))                   # off the ornament

    def test_exact_occlusion_and_posts(self):
        """A window right behind a nearer block is hidden, one above its roof is seen, and a
        point behind an opaque post is hidden in the flat reflection."""
        lots = [dict(id=1, x=-3.0, y=-70.0, width=24, depth=12, height=15),
                dict(id=2, x=-3.0, y=-120.0, width=30, depth=14, height=60)]
        city = sky.plan_city(lots, SPEC["seed"], VIEW)
        boxes = sky._boxes(city.buildings)
        back = next(b for b in city.buildings if b.id == 2)
        frame = 145
        hidden = seen = 0
        for w in back.windows:
            if w.side != "front":
                continue
            c = sky._window_corners(back, w)[4]
            if not 0.0 < VIEWER.project(frame, c)[0] < 1.0:
                continue
            ok = sky._seen_flat(VIEWER, frame, c, boxes, (id(back), w.vol))
            eye = contract.pose(frame)
            z_roof = 15 - 0.3 + 0.0           # top of lot 1 above its ground, plus the ground
            top = eye[2] + (z_roof + back.origin[2] - eye[2]) * (-c[1] + eye[1]) / (64.0 + eye[1])
            if c[2] < top - 1.0:
                hidden += 1
                self.assertFalse(ok, (w.floor, c))
            elif c[2] > top + 1.0:
                seen += 1
        self.assertGreater(hidden, 10)
        self.assertGreater(seen, 10)
        front = next(b for b in city.buildings if b.id == 1)
        x, y, z, _ = contract.pose(frame)
        half = 0.5 * SPEC["panes"]["post_width"]
        for edge in SPEC["panes"]["edges"]:
            u = contract.screen_x(frame, edge)
            if not 0.02 < u < 0.98:
                continue
            depth = -front.origin[1] - front.volumes[0].y1 - y
            px = x + (u - 0.5 + contract.pose(frame)[3]) * depth * SPEC["camera"]["sensor"] / SPEC["camera"]["lens"]
            point = (px, front.origin[1] + front.volumes[0].y1, 6.0)
            self.assertFalse(sky._seen_flat(VIEWER, frame, point, boxes, None))
            post_px = 2 * half * SPEC["camera"]["lens"] / (-y * SPEC["camera"]["sensor"])    # post width / frame
            shifted = (px + 2.0 * post_px * depth * SPEC["camera"]["sensor"] / SPEC["camera"]["lens"], point[1], 6.0)
            self.assertTrue(sky._seen_flat(VIEWER, frame, shifted, boxes, None))

    def test_selective_reduction_behind_the_hero(self):
        """Far plane of the halo set keeps only cold stairs and rare warm kitchens; the rest of
        the set keeps CALM of its light instead of going black (round two: all dark)."""
        city = self.wide
        report = " ".join(city.report)
        self.assertIn("thinned to cold stairs and warm kitchens", report)
        far = [(b, w) for b in city.buildings for w in b.windows if w.rule == "far"]
        self.assertGreater(len(far), 100)
        lit = [(b, w) for b, w in far if w.state != "dark"]
        self.assertTrue(lit)
        units = {}
        for b, w in lit:
            if w.kind == "stair":
                self.assertTrue(4300 <= w.kelvin <= 5000 and w.tint == sky.FLUO_TINT)
            else:
                self.assertEqual(w.kind, "home")
                self.assertTrue(2700 <= w.kelvin <= 3100)
                units[(id(b), w.floor, w.unit)] = units.get((id(b), w.floor, w.unit), 0) + 1
        self.assertTrue(units and max(units.values()) == 1)              # one kitchen per apartment
        self.assertLess(len(lit), 0.2 * len(far))                        # rare
        hero = [w for b in city.buildings for w in b.windows if w.rule == "hero"]
        calm = [w for w in hero if w.state != "dark"]
        self.assertTrue(calm and all(w.power <= sky.CALM * 1.8 + 1e-9 for w in calm))
        self.assertTrue(all(w.kind in ("shop", "lobby") for w in hero if w.state == "dark"))
        halo = int(report.split("hero: ")[1].split()[0])
        dark = sum(w.state == "dark" for _, w in far) + len(hero) - len(calm)
        self.assertLess(dark + len(calm), 1.6 * halo)
        self.assertGreater(len(calm) + len(lit), 0.1 * halo)             # light stays in the set

    def test_free_spot_through_the_meshes(self):
        """Rays of the ornament around (0.47, 0.47) at 432, traced through the real meshes of
        this module (same tracer as --preview): the first lit thing they meet is never a window."""
        for city in (CITY, self.example):
            tris = _triangles(city)
            root, order = _bvh(tris)
            n, hits = 31, 0
            for i in range(n):
                for j in range(n):
                    du, dv = 2 * i / (n - 1) - 1, 2 * j / (n - 1) - 1
                    if du * du + dv * dv > 1:
                        continue
                    ray = VIEWER.ray(432, sky.SPOT_UV[0] + du * sky.SPOT_R, sky.SPOT_UV[1] + dv * sky.SPOT_R * 16 / 9)
                    if not ray or not VIEWER.through_glass(*ray):
                        continue
                    hit = _cast(root, order, tris, ray[0], ray[1])
                    if hit is None:
                        continue
                    hits += 1
                    kind, light = tris[hit[0]][3]
                    if kind == "emit" and city is not None:
                        lum = max(0.2126 * c[0] + 0.7152 * c[1] + 0.0722 * c[2] for c in light)
                        facade_haze = lum <= sky.HAZE_MAX * 1.01
                        self.assertTrue(facade_haze, (i, j, lum))
            self.assertGreater(hits, 50)

    def test_staged_apartments(self):
        """One drawn curtain, one side partition under a lit ceiling and two calm gradients,
        in near apartments above the eye line that both views show."""
        for city in (self.wide, self.example):
            staged = [line for line in city.report if line.startswith("stage:")]
            styles = [line.split()[3] for line in staged]
            self.assertEqual(sorted(styles), ["curtain", "gradient", "gradient", "side"], staged)
            flat = (115, 173, 250, 279)
            ball = (372, 408, 432)
            boxes = sky._boxes(city.buildings)
            for b in city.buildings:
                ws = [w for w in b.windows if w.rule == "stage"]
                for w in ws:
                    self.assertGreaterEqual(w.z0 + b.origin[2], sky.EYE_CLEAR)
                    self.assertEqual(b.lod, 2)
                    c = sky._window_corners(b, w)[4]
                    own = (id(b), w.vol)
                    if w.style in ("curtain", "side"):
                        self.assertTrue(any(sky._seen_flat(VIEWER, f, c, boxes, own) for f in flat))
                        self.assertTrue(any(sky._seen_ball(VIEWER, f, c, boxes, own) for f in ball))
                side = [w for w in ws if w.style == "side"]
                if side:
                    w = side[0]
                    self.assertTrue(0.3 <= abs(w.share) <= 0.5)
                    m = sky.building_mesh(b)
                    parts = [f for f, r in zip(m.faces, m.roles) if r == "partition"]
                    self.assertEqual(len(parts), 1)
                    self.assertEqual(len(m.faces), sky.estimate_faces(b))
                    light = [l for l, r in zip(m.light, m.roles) if r == "partition"][0]
                    self.assertTrue(all(sum(c) > 0 for c in light))
                curtains = [w for w in ws if w.style == "curtain"]
                for w in curtains:
                    self.assertEqual(w.state, "curtain")
                rows = {}
                for w in ws:
                    if w.style == "lamp":
                        rows.setdefault((w.floor, w.vol, w.side, w.unit), []).append(w)
                for row in rows.values():
                    row.sort(key=lambda w: w.s0)
                    top = max(range(len(row)), key=lambda i: row[i].power)
                    for i in range(len(row) - 1):           # a calm slope away from the main room
                        if i < top:
                            self.assertLessEqual(row[i].power, row[i + 1].power + 1e-12)
                        else:
                            self.assertGreaterEqual(row[i].power, row[i + 1].power - 1e-12)

    def test_energy_merge(self):
        """A facade that no film camera shows flat and that is below a pixel in the ornament
        merges runs of lit windows into one cell with the same emitted light."""
        lots = [dict(id=7, x=-420.0, y=-300.0, width=40, depth=20, height=36)]
        merged = sky.plan_city(lots, SPEC["seed"], VIEW, viewer=VIEWER)
        saved = sky.MERGE_PX
        try:
            sky.MERGE_PX = 0.0
            whole = sky.plan_city(lots, SPEC["seed"], VIEW, viewer=VIEWER)
        finally:
            sky.MERGE_PX = saved
        cells = [w for b in merged.buildings for w in b.windows if w.energy is not None]
        self.assertTrue(cells)
        self.assertTrue(any("merge:" in line for line in merged.report))

        def light(ws):
            total = [0.0, 0.0, 0.0]
            for w in ws:
                if w.state == "dark":
                    continue
                area = (w.s1 - w.s0) * (w.z1 - w.z0)
                g = 1.0 if w.energy is not None else sky._flat_mean(w.style)
                for i, c in enumerate(sky.window_rgb(w)):
                    total[i] += c * g * area
            return total
        for b0, b1 in zip(whole.buildings, merged.buildings):
            for a, c in zip(light(b0.windows), light(b1.windows)):
                self.assertAlmostEqual(a, c, delta=1e-9 * max(1.0, a))
            self.assertLess(len(b1.windows), len(b0.windows))
            m = sky.building_mesh(b1)
            self.assertEqual(len(m.faces), sky.estimate_faces(b1))
            shell = [f for f, r in zip(m.faces, m.roles) if r not in OPEN_ROLES]
            edges = directed_edges(shell)
            self.assertTrue(all(n == 1 and (e[1], e[0]) in edges for e, n in edges.items()))
        for w in cells:
            self.assertGreater(w.s1 - w.s0, merged.buildings[0].win_w)
        for b in self.wide.buildings:                   # in the film: only facades it never shows flat
            for w in b.windows:
                if w.energy is not None:
                    v = b.volumes[w.vol]
                    fr = sky._frame(v, w.side)
                    corners = [sky._world(b, v, w.side, s, z) for s in (0.0, fr[3]) for z in (v.z0, v.z1)]
                    self.assertFalse(sky._in_flat_view(VIEWER, corners))

    def test_drawing_guard(self):
        """While the drawing is read (110...122) every lit opening that the flat reflection
        shows on the island outline or the stone cheek inside the drawing pane is quieted,
        a group calmed behind the hero included (lot 10003 lobby, see NOTES)."""
        city = self.wide
        lines = sky.drawing_lines(VIEWER)
        half = 0.5 * SPEC["panes"]["post_width"]
        vols = [(b, vi, tuple(o + c for o, c in zip(b.origin, (v.x0, v.y0, v.z0))),
                 tuple(o + c for o, c in zip(b.origin, (v.x1, v.y1, v.z1))))
                for b in city.buildings for vi, v in enumerate(b.volumes)]
        quieted = 0
        for f in range(sky.DRAWING_READ[0], sky.DRAWING_READ[1] + 1):
            span = contract.spans(f).get("drawing")
            if not span:
                continue
            segs = [(VIEWER.project(f, p, False), VIEWER.project(f, q, False)) for p, q in lines]
            x, y, z, _ = contract.pose(f)
            for b in city.buildings:
                for w in b.windows:
                    if w.state == "dark":
                        continue
                    corners = sky._window_corners(b, w)
                    uv = [VIEWER.project(f, p) for p in corners[:4]]
                    box = (max(min(p[0] for p in uv) - 2 / 960, span[0]), min(p[1] for p in uv) - 2 / 540,
                           min(max(p[0] for p in uv) + 2 / 960, span[1]), max(p[1] for p in uv) + 2 / 540)
                    if box[0] >= box[2] or not any(sky._segment_box(p, q, box) for p, q in segs):
                        continue
                    if not any(ray_reaches((x, -y, z), p, vols, (b, w.vol), f, half) for p in corners):
                        continue
                    self.assertIn(w.rule, ("drawing", "spot"), (b.id, w.kind, w.floor, f))
                    quieted += w.rule == "drawing"
        self.assertGreater(quieted, 0)                  # the wide layout has a real conflict

    def test_objects_and_build_time(self):
        """Limit of 200 objects per ten buildings on the layout at 01 scale; build time."""
        import time
        t0 = time.perf_counter()
        bpy, objs, result = run_build(wide_layout())
        seconds = time.perf_counter() - t0
        self.assertLessEqual(len(objs), 20 * result["buildings"])
        self.assertLess(seconds, 60.0)
        print("\n  wide layout: %d buildings, %d objects, %d faces, build %.1f s (fake bpy)"
              % (result["buildings"], len(objs), result.get("faces", -1), seconds), file=sys.stderr)


class Round4(unittest.TestCase):
    """Fourth round (tasks/fourth-03-skyline.md): two depth groups that the ornament really
    shows, a warm near apartment and a cold, softer stairwell on the second plane."""

    @classmethod
    def setUpClass(cls):
        cls.lots = wide_layout()
        cls.city = plan(cls.lots)
        saved = sky._depth_cues
        sky._depth_cues = lambda *a, **k: []
        try:
            cls.base = plan(cls.lots)
        finally:
            sky._depth_cues = saved
        cls.groups = {}
        for b in cls.city.buildings:
            for w in b.windows:
                if w.rule == "cue":
                    cls.groups.setdefault("far" if w.kind == "stair" else "near", []).append((b, w))

    def test_two_groups_at_two_distances(self):
        lines = [line for line in self.city.report if line.startswith("cue:")]
        self.assertEqual([line.split()[1] for line in lines], ["near", "far"], lines)
        near, far = self.groups["near"], self.groups["far"]
        self.assertEqual(len(near), 2)
        self.assertEqual(len({(id(b), w.vol, w.side, w.floor, w.unit) for b, w in near}), 1)   # one apartment
        self.assertEqual(len({(id(b), w.vol, w.side, w.col) for b, w in far}), 1)              # one stairwell
        self.assertGreaterEqual(len(far), 2)
        dist = lambda group: math.dist(VIEWER.hero, tuple(sum(sky._window_corners(b, w)[4][i] for b, w in group)
                                                           / len(group) for i in range(3)))
        self.assertGreaterEqual(dist(far), sky.CUE_GAP * dist(near))
        curtain = [w for _, w in near if w.share]
        warm = [w for _, w in near if not w.share]
        self.assertEqual((len(curtain), len(warm)), (1, 1))
        self.assertEqual(curtain[0].cloth, sky.CUE_CLOTH)
        self.assertTrue(all(w.state == "open" and w.style == "lamp" and w.kelvin <= sky.CUE_NEAR_K[1] + 60
                            and w.power <= 1.8 for _, w in near))
        self.assertGreater(warm[0].power, curtain[0].power)
        b0 = near[0][0]
        for _, w in near:
            self.assertGreaterEqual(w.depth, min(w.room_max, sky.CUE_DEPTH) - 1e-9)
        m = sky.building_mesh(b0)
        self.assertEqual(len(m.faces), sky.estimate_faces(b0))
        cloth = [light for light, role in zip(m.light, m.roles) if role == "curtain"]
        self.assertTrue(cloth)                              # the existing curtain quad, darker cloth
        for _, w in far:
            old = next(o for bb in self.base.buildings if bb.id == far[0][0].id for o in bb.windows
                       if (o.vol, o.side, o.col, o.floor) == (w.vol, w.side, w.col, w.floor))
            self.assertEqual(w.state, "open")
            self.assertTrue(sky.CUE_FAR_K[0] <= w.kelvin <= sky.CUE_FAR_K[1] and w.tint == sky.FLUO_TINT)
            self.assertAlmostEqual(w.power, sky.CUE_FAR_POWER)
            if old.state != "dark":                       # colder and lower than before
                self.assertGreater(w.kelvin, old.kelvin)
                self.assertLessEqual(w.power, old.power + 1e-9)

    def test_groups_visible_by_forward_rays(self):
        """Independent of the inverse mirror point: pixel rays of the ornament around the
        predicted image position hit the opening itself, through the glazing, unblocked."""
        boxes = [(b, vi, tuple(o + c for o, c in zip(b.origin, (v.x0, v.y0, v.z0))),
                  tuple(o + c for o, c in zip(b.origin, (v.x1, v.y1, v.z1))))
                 for b in self.city.buildings for vi, v in enumerate(b.volumes)]
        for name, group in self.groups.items():
            for f in sky.CUE_FRAMES:
                seen = 0
                for b, w in group:
                    corners = sky._window_corners(b, w)
                    mirror = sky._ball_point(VIEWER, f, corners[4])
                    self.assertIsNotNone(mirror)
                    u0, v0 = mirror[2]
                    hit = False
                    for du in range(-4, 5):
                        for dv in range(-4, 5):
                            ray = VIEWER.ray(f, u0 + du * 0.5 / 960, v0 + dv * 0.5 / 540)
                            if not ray or not VIEWER.through_glass(*ray):
                                continue
                            if self._hits_opening(ray, b, w, corners, boxes):
                                hit = True
                                break
                        if hit:
                            break
                    seen += hit
                self.assertGreaterEqual(seen, 2, (name, f))

    @staticmethod
    def _hits_opening(ray, b, w, corners, boxes):
        o, d = ray
        p0, p1, p3 = corners[0], corners[1], corners[3]
        e1 = tuple(a - c for a, c in zip(p1, p0))
        e2 = tuple(a - c for a, c in zip(p3, p0))
        n = (e1[1] * e2[2] - e1[2] * e2[1], e1[2] * e2[0] - e1[0] * e2[2], e1[0] * e2[1] - e1[1] * e2[0])
        den = sum(a * c for a, c in zip(n, d))
        if abs(den) < 1e-12:
            return False
        t = sum(a * (c - e) for a, c, e in zip(n, p0, o)) / den
        if t <= 0:
            return False
        p = tuple(e + t * c for e, c in zip(o, d))
        rel = tuple(a - c for a, c in zip(p, p0))
        s1 = sum(a * c for a, c in zip(rel, e1)) / sum(a * a for a in e1)
        s2 = sum(a * c for a, c in zip(rel, e2)) / sum(a * a for a in e2)
        if not (0.0 <= s1 <= 1.0 and 0.0 <= s2 <= 1.0):
            return False
        for bb, vi, lo, hi in boxes:
            if (bb, vi) == (b, w.vol):
                continue
            t0, t1 = 0.0, t * (1.0 - 1e-6)
            for i in range(3):
                if abs(d[i]) < 1e-12:
                    if not lo[i] <= o[i] <= hi[i]:
                        break
                    continue
                ta, tb = sorted(((lo[i] - o[i]) / d[i], (hi[i] - o[i]) / d[i]))
                t0, t1 = max(t0, ta), min(t1, tb)
                if t0 > t1:
                    break
            else:
                return False
        return True

    def test_selection_ignores_ids(self):
        """Renumbered lots (as 01 may do) leave the choice of the two places unchanged when the
        geometry is the same: the selection reads visibility and world positions only."""
        import copy
        city = copy.deepcopy(self.base)
        for i, b in enumerate(city.buildings):
            b.id, b.key = "renamed-%d" % (len(city.buildings) - i), (b.key * 7919 + 13) % (1 << 31)
        city.buildings.reverse()
        cues = sky._depth_cues(city.buildings, VIEWER, SPEC["seed"])
        here = sorted((c["plane"], tuple(round(x, 6) for x in c["centre"]), round(c["kelvin"], 6)) for c in cues)
        mine = []
        for line in self.city.report:
            if line.startswith("cue:"):
                mine.append(line.split()[1])
        self.assertEqual(sorted(c["plane"] for c in cues), sorted(mine))
        again = sky._depth_cues(copy.deepcopy(self.base).buildings, VIEWER, SPEC["seed"])
        there = sorted((c["plane"], tuple(round(x, 6) for x in c["centre"]), round(c["kelvin"], 6)) for c in again)
        self.assertEqual(here, there)

    def test_clear_of_label_halo_and_spot(self):
        """No new opening on the 2600 label on 115, in the halo of the ornament on 279...288
        (independent contract projection), on a drawing line or near the free spot at 432."""
        hero, radius = measure.HERO["center"], measure.HERO["radius"]
        label = sky.label_box(VIEWER)
        for name, group in self.groups.items():
            for b, w in group:
                corners = sky._window_corners(b, w)
                self.assertFalse(sky._on_label(VIEWER, label, corners[:4]), (name, w.floor))
                for f in range(279, 289):
                    cx, cy = measure.project(f, hero)
                    depth = hero[1] - contract.pose(f)[1]
                    r = sky.HERO_HALO * radius * SPEC["camera"]["lens"] / (depth * SPEC["camera"]["sensor"]) * measure.WIDTH
                    pts = [measure.project(f, c, True) for c in corners[:4]]
                    dx = max(min(p[0] for p in pts) - cx, 0.0, cx - max(p[0] for p in pts))
                    dy = max(min(p[1] for p in pts) - cy, 0.0, cy - max(p[1] for p in pts))
                    self.assertGreater(dx * dx + dy * dy, r * r, (name, f))
                u, v = sky._ball_point(VIEWER, sky.CUE_FRAMES[-1], corners[4])[2]
                self.assertGreater(math.hypot(u - sky.SPOT_UV[0], (v - sky.SPOT_UV[1]) * 9 / 16),
                                   sky.CUE_SPOT_CLEAR * sky.SPOT_R)
                self.assertEqual(w.rule, "cue")                        # not quieted by the guard
        top = (label[1] + label[3]) / 2
        self.assertGreater(top, 0.5)                                    # the label lies under the eye line

    def test_rest_of_the_city_unchanged(self):
        """Light balance of the other houses: every other opening as without the pass; the
        cost is one curtain quad and deeper rooms, no object."""
        changed = 0
        for a, c in zip(self.base.buildings, self.city.buildings):
            self.assertEqual(a.id, c.id)
            for wa, wc in zip(a.windows, c.windows):
                if wc.rule == "cue":
                    changed += 1
                    continue
                self.assertEqual(window_light(wa), window_light(wc))
        self.assertEqual(changed, sum(len(g) for g in self.groups.values()))
        self.assertLessEqual(self.city.faces - self.base.faces, 1)
        objects = lambda city: sum(1 + len(b.roof) for b in city.buildings)
        self.assertEqual(objects(self.city), objects(self.base))

    def test_example_lots_boundary(self):
        """Two example lots stand 84...98 m away: a near group exists, a second plane does not.
        The full check needs a layout with depth (01, or the stand-in at 01 scale above)."""
        city = plan(SPEC["example_lots"])
        lines = [line for line in city.report if line.startswith("cue:")]
        self.assertEqual([line.split()[1] for line in lines], ["near"])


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
                        shade = ("emit", ((sky.BEACON_RADIANCE, 0.03 * sky.BEACON_RADIANCE, 0.0),) * 3)
                    elif mesh is m and mat == sky.INTERIOR:
                        cl = [light[0], light[i], light[i + 1]]
                        shade = ("emit", tuple(tuple(v * sky.WINDOW_RADIANCE for v in col) for col in cl))
                    elif mesh is m and b.far and mat == sky.FACADE:
                        shade = ("emit", (light[0], light[i], light[i + 1]))     # haze lift, strength 1
                    else:
                        shade = ("diffuse", (alb[min(mat, len(alb) - 1)] or 0.3, n))
                    tris.append((a, b_, c_, shade))
    street = sky.street_params(SPEC)
    ground = sky.ground_mesh(city, VIEWER, street["street_end_y"], street["road_z"] + street["curb"])
    for f in ground.faces:
        pts = [ground.verts[i] for i in f]
        for i in range(1, len(pts) - 1):
            tris.append((pts[0], pts[i], pts[i + 1], ("diffuse", (measure.SNOW, (0.0, 0.0, 1.0)))))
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


def preview(frames=(1, 145, 288), width=320, lots=None, crop=(0.0, 0.0, 1.0, 1.0), gain=1.0, tag="reflection"):
    """Mirror the contract camera in the glass plane y=0 and trace the city with its ground.

    Shown as the reflection of two glass layers over a dark interior at the shot exposure
    (the display model of measure.py). crop = (u0, v0, u1, v1); gain scales scene radiance.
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
                    col = measure.SKY
                    sky_top += v > 0.75
                    point = (eye[0] + 1e3 * d[0], eye[1] + 1e3 * d[1], eye[2] + 1e3 * d[2])
                else:
                    tri, bu, bv = hit
                    a, b_, c_, (kind, data) = tris[tri]
                    point = tuple(a[k] + bu * (b_[k] - a[k]) + bv * (c_[k] - a[k]) for k in range(3))
                    if kind == "emit":
                        col = tuple((1 - bu - bv) * data[0][k] + bu * data[1][k] + bv * data[2][k] for k in range(3))
                        if sum(col) > 0.03:
                            lit += 1
                            warm += col[0] > 4.0 * col[2]          # below about 3400 K
                            cool += col[0] < 2.0 * col[2]          # above about 4500 K
                    else:
                        albedo, n = data
                        ln = math.sqrt(sum(c * c for c in n))
                        col = tuple(albedo * c * (0.35 + 0.65 * max(0.0, n[2] / ln)) for c in measure.SKY)
                mirrored = (point[0], -point[1], point[2])
                pixels += measure.display(tuple(gain * c for c in col), measure.reflectance(f, point if
                                                                                              point[1] < 0 else mirrored))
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
        city = sky.plan_city(lots, r.randrange(1, 10 ** 6), VIEW, viewer=VIEWER)
        for b in city.buildings:
            buildings += 1
            m = sky.building_mesh(b)
            solid = [f for f, role in zip(m.faces, m.roles) if role not in OPEN_ROLES]
            edges = directed_edges(solid)
            if any(n != 1 or (e[1], e[0]) not in edges for e, n in edges.items()):
                bump(hard, "open or doubled edge")
            if any(signed_volume(m.verts, c) <= 0 for c in components(solid)):
                bump(hard, "inward shell")
            if len(m.faces) != sky.estimate_faces(b):
                bump(hard, "estimate")
            openings = [w for w in b.windows if w.energy is None]          # merged cells: no room
            if len({(round(w.s1 - w.s0, 6), round(w.z1 - w.z0, 6)) for w in openings}) > 1:
                bump(hard, "window scale")
            if abs(b.volumes[-1].z1 - b.height) > 1e-6 or 1 + len(b.roof) > 20:
                bump(hard, "height or objects")
            for vi, v in enumerate(b.volumes):
                boxes = sorted(room_box(v, w) for w in openings if w.vol == vi)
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
