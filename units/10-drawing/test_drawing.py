"""Isolated checks for unit 10 without Blender.

python units/10-drawing/test_drawing.py            unit tests
python units/10-drawing/test_drawing.py --report   projected framing evidence for a local render

A strict stand-in for the few bpy data calls the module uses records every datablock, so
the stage gate and the contents can be checked here. Visual quality still needs Blender.
"""
import ast
import importlib.util
import math
import sys
import types
import unittest
import zlib
from pathlib import Path

sys.dont_write_bytecode = True
HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT / "core"))
from contract import SPEC, pose, spans  # noqa: E402

_loader = importlib.util.spec_from_file_location("unit10_build", HERE / "build.py")
U = importlib.util.module_from_spec(_loader)
_loader.loader.exec_module(U)

W, H = 1920, 1080
FOCAL = W * SPEC["camera"]["lens"] / SPEC["camera"]["sensor"]
STATES = SPEC["panes"]["states"]


# ---------------------------------------------------------------- strict bpy stand-in

class IDProps:
    def __init__(self):
        self._props = {}

    def __setitem__(self, key, value):
        self._props[key] = value

    def __getitem__(self, key):
        return self._props[key]

    def get(self, key, default=None):
        return self._props.get(key, default)


class Socket:
    def __init__(self, name):
        self.name, self.default_value = name, None


class Sockets(list):
    def __getitem__(self, key):
        if isinstance(key, str):
            for socket in self:
                if socket.name == key:
                    return socket
            raise KeyError(key)
        return list.__getitem__(self, key)


SOCKETS = {
    "ShaderNodeOutputMaterial": (("Surface", "Volume", "Displacement", "Thickness"), ()),
    "ShaderNodeBsdfPrincipled": (("Base Color", "Roughness"), ("BSDF",)),
    "ShaderNodeBsdfDiffuse": (("Color", "Roughness", "Normal"), ("BSDF",)),
    "ShaderNodeEmission": (("Color", "Strength"), ("Emission",)),
    "ShaderNodeAddShader": (("Shader", "Shader"), ("Shader",)),
}


class Node:
    def __init__(self, kind):
        inputs, outputs = SOCKETS[kind]
        self.bl_idname, self.label, self.location = kind, "", (0, 0)
        self.inputs = Sockets(Socket(n) for n in inputs)
        self.outputs = Sockets(Socket(n) for n in outputs)


class Nodes(list):
    def new(self, kind):
        self.append(Node(kind))
        return self[-1]

    def remove(self, node):
        list.remove(self, node)


class Links(list):
    def new(self, a, b):
        assert isinstance(a, Socket) and isinstance(b, Socket)
        self.append((a, b))
        return self[-1]


class Material(IDProps):
    def __init__(self, name):
        super().__init__()
        self.name, self.node_tree, self.diffuse_color = name, None, None
        self.cycles = types.SimpleNamespace(emission_sampling="AUTO")

    @property
    def use_nodes(self):
        return self.node_tree is not None

    @use_nodes.setter
    def use_nodes(self, value):
        if value and self.node_tree is None:
            self.node_tree = types.SimpleNamespace(nodes=Nodes(), links=Links())
            self.node_tree.nodes.new("ShaderNodeBsdfPrincipled")
            self.node_tree.nodes.new("ShaderNodeOutputMaterial")


class Attribute:
    def __init__(self, size):
        self.values = None
        self.data = types.SimpleNamespace(foreach_set=self._set)
        self._size = size

    def _set(self, prop, values):
        assert prop == "value" and len(values) == self._size, (prop, len(values), self._size)
        self.values = list(values)


class Attributes(dict):
    def __init__(self, mesh):
        super().__init__()
        self._mesh = mesh

    def new(self, name, kind, domain):
        assert kind in ("INT", "FLOAT") and domain in ("POINT", "FACE") and name not in self
        size = len(self._mesh.faces if domain == "FACE" else self._mesh.verts)
        self[name] = Attribute(size)
        return self[name]


class Mesh(IDProps):
    def __init__(self, name):
        super().__init__()
        self.name, self.verts, self.faces, self.materials = name, [], [], []
        self.attributes = Attributes(self)
        self.validated = self.updated = False

    def from_pydata(self, verts, edges, faces):
        assert not self.verts and not edges
        self.verts, self.faces = [tuple(v) for v in verts], [tuple(f) for f in faces]
        assert all(len(set(f)) == len(f) >= 3 and max(f) < len(self.verts) for f in self.faces)

    @property
    def polygons(self):
        return self.faces

    def validate(self, verbose=False):
        self.validated = True
        return False

    def update(self):
        self.updated = True


class Object(IDProps):
    def __init__(self, name, data):
        super().__init__()
        self.name, self.data, self.parent = name, data, None
        for flag in ("camera", "diffuse", "glossy", "transmission", "volume_scatter", "shadow"):
            setattr(self, "visible_" + flag, True)


class Store(dict):
    def __init__(self, factory):
        super().__init__()
        self._factory = factory

    def new(self, name, *args):
        unique, i = name, 0
        while unique in self:
            i += 1
            unique = "%s.%03d" % (name, i)
        self[unique] = self._factory(unique, *args)
        return self[unique]


class Collection:
    def __init__(self, name):
        self.name = name
        self.objects = types.SimpleNamespace(link=self._link, items=[])

    def _link(self, obj):
        assert obj not in self.objects.items
        self.objects.items.append(obj)


class Untouchable:
    """Scene and other shared state: any access fails the test."""

    def __getattr__(self, name):
        raise AssertionError("unit 10 must not touch the scene: " + name)


def fake_bpy():
    data = types.SimpleNamespace(materials=Store(Material), meshes=Store(Mesh), objects=Store(Object))
    return types.SimpleNamespace(data=data)


def context(stage):
    bpy = fake_bpy()
    materials = {name: object() for name in SPEC["materials"]}
    return dict(bpy=bpy, scene=Untouchable(), stage=stage, spec=SPEC, materials=materials,
                collection=Collection("10-drawing"), lots=list(SPEC["example_lots"]), root=ROOT)


# ---------------------------------------------------------------- projection helpers

def project(frame, p):
    cx, cy, cz, shift = pose(frame)
    d = p[1] - cy
    return 0.5 - shift + (p[0] - cx) / d * FOCAL / W, 0.5 + (p[2] - cz) / d * FOCAL / H, d


def drawing_frames():
    return [f for f in range(1, SPEC["frames"] + 1) if "drawing" in spans(f)]


def inside(frame, uv):
    a, b = spans(frame)["drawing"]
    return a <= uv[0] <= b and 0.0 <= uv[1] <= 1.0


PLAN = U.drawing(SPEC)
ALL = [line for lines in PLAN.values() for line in lines]
FRAMES = drawing_frames()


# ---------------------------------------------------------------- tests

class StageGate(unittest.TestCase):
    def test_other_stages_create_nothing(self):
        for stage in STATES:
            if stage == "drawing":
                continue
            ctx = context(stage)
            self.assertEqual(U.build(ctx), [])
            data = ctx["bpy"].data
            self.assertEqual((len(data.materials), len(data.meshes), len(data.objects)), (0, 0, 0), stage)
            self.assertEqual(ctx["collection"].objects.items, [], stage)

    def test_drawing_objects(self):
        ctx = context("drawing")
        before = dict(ctx["materials"])
        objects = U.build(ctx)
        data = ctx["bpy"].data
        self.assertEqual(len(objects), len(U.GROUPS))
        self.assertEqual(ctx["collection"].objects.items, objects)
        self.assertEqual(set(data.objects.values()), set(objects))
        self.assertEqual(ctx["materials"], before)
        self.assertEqual(list(data.materials), ["10_ink"])
        for obj in objects:
            mesh = obj.data
            self.assertTrue(obj.name.startswith("10_") and mesh.name.startswith("10_"))
            self.assertEqual(mesh.materials, [data.materials["10_ink"]])
            self.assertTrue(mesh.validated and mesh.updated)
            for name in ("10_tier", "10_line"):
                self.assertEqual(len(mesh.attributes[name].values), len(mesh.faces))
            self.assertTrue(obj.visible_camera and obj.visible_transmission)
            self.assertFalse(obj.visible_diffuse or obj.visible_glossy or obj.visible_shadow)

    def test_material_is_warm_white_and_quiet(self):
        ctx = context("drawing")
        U.build(ctx)
        mat = ctx["bpy"].data.materials["10_ink"]
        self.assertEqual(sorted(n.bl_idname for n in mat.node_tree.nodes),
                         ["ShaderNodeAddShader", "ShaderNodeBsdfDiffuse", "ShaderNodeEmission",
                          "ShaderNodeOutputMaterial"])
        out = next(n for n in mat.node_tree.nodes if n.bl_idname == "ShaderNodeOutputMaterial")
        self.assertIn(out.inputs["Surface"], [b for _, b in mat.node_tree.links])
        glow = next(n for n in mat.node_tree.nodes if n.bl_idname == "ShaderNodeEmission")
        r, g, b, _ = glow.inputs["Color"].default_value
        self.assertTrue(r >= g >= b and r - b >= 0.2 and b >= 0.5, "warm white")
        self.assertGreater(glow.inputs["Strength"].default_value, 0)
        self.assertEqual(mat.cycles.emission_sampling, "NONE")
        self.assertEqual(len(mat.node_tree.links), 3)


class Plan(unittest.TestCase):
    def test_deterministic(self):
        def digest():
            h = zlib.crc32(b"")
            for lines in U.drawing(SPEC).values():
                v, f, t, i = U.mesh_arrays(lines)
                h = zlib.crc32(repr((v, f, t, i)).encode(), h)
            return h
        self.assertEqual(digest(), digest())

    def test_stable_ids_follow_names(self):
        for line in ALL:
            self.assertEqual(zlib.crc32(line["base"].encode()) & 0x7FFFFFFF,
                             U.mesh_arrays([line])[3][0])

    def test_inside_room_and_offsets(self):
        room = SPEC["room"]
        for line in ALL:
            verts, _ = U.tube(line["points"], line["radius"], line["closed"])
            for v in verts:
                for i, k in enumerate("xyz"):
                    self.assertTrue(room[k][0] + 0.001 <= v[i] <= room[k][1] - 0.001, (line["key"], v))
            if not line["lying"]:
                continue
            centre = min(min(p[i] - room[k][0], room[k][1] - p[i]) for p in line["points"]
                         for i, k in enumerate("xyz"))
            gap = min(min(v[i] - room[k][0], room[k][1] - v[i]) for v in verts for i, k in enumerate("xyz"))
            self.assertTrue(0.003 - 1e-9 <= centre <= 0.006 + 1e-9, (line["key"], centre))
            self.assertGreaterEqual(gap, 0.001, line["key"])

    def test_furniture_matches_task_06(self):
        def bounds(prefix, tiers=("contour",)):
            pts = [p for line in PLAN["furniture"] if line["key"].startswith(prefix) and line["tier"] in tiers
                   for p in line["points"]]
            return (min(p[0] for p in pts), max(p[0] for p in pts)), (min(p[1] for p in pts), max(p[1] for p in pts))
        self.assertEqual(bounds("island/"), ((-3.5, -0.9), (3.0, 4.3)))
        self.assertEqual(bounds("sofa/"), ((-0.6, 2.45), (3.0, 4.65)))
        (x0, x1), (y0, y1) = bounds("table/")
        self.assertAlmostEqual((x0 + x1) / 2, 1.2)
        self.assertAlmostEqual((y0 + y1) / 2, 2.0)
        for line in PLAN["furniture"] + PLAN["openings"]:
            self.assertTrue(all(p[0] < 2.7 for p in line["points"]), "tree strip x > 2.7 stays free")
        plans = [line for line in PLAN["furniture"] if line["key"].endswith("/plan")]
        self.assertEqual(len(plans), 3)
        self.assertEqual(len({round(p[2], 9) for line in plans for p in line["points"]}), 1, "one floor level")

    def test_axes_follow_facade_grid(self):
        xs = sorted({round(line["points"][0][0], 6) for line in PLAN["axes"]})
        self.assertEqual(xs, [x for x in SPEC["panes"]["edges"] if SPEC["room"]["x"][0] < x < SPEC["room"]["x"][1]])
        self.assertTrue(all(line["lying"] and line["tier"] == "axis" for line in PLAN["axes"]))

    def test_pen_hierarchy(self):
        def far_px(line):
            return 2 * line["radius"] * FOCAL / (max(p[1] for p in line["points"]) - SPEC["camera"]["y"])
        floor = {}
        for line in ALL:
            floor.setdefault(line["tier"], []).append(far_px(line))
        self.assertGreaterEqual(min(floor["axis"]), U.TIER_PX["axis"] - 1e-9)
        self.assertGreaterEqual(min(floor["detail"]), 0.85 * U.TIER_PX["detail"])  # capped on the far wall
        self.assertGreaterEqual(min(floor["contour"]), 0.75 * U.TIER_PX["contour"])
        for prefix in ("island/", "sofa/", "table/"):
            radii = {line["tier"]: line["radius"] for line in PLAN["furniture"]
                     if line["key"].startswith(prefix) and not line["lying"]}
            self.assertGreater(radii["contour"], radii.get("detail", 0.0), prefix)
        leaf = [l["radius"] for l in PLAN["openings"] if l["tier"] == "axis"]
        arcs = [l["radius"] for l in PLAN["openings"] if l["tier"] == "detail"]
        self.assertGreater(min(arcs), max(leaf))

    def test_text_is_minimal_digits(self):
        labels = {line["key"].split("/")[1].split(":")[1] for line in PLAN["labels"]}
        self.assertEqual(labels, {"2600", "300", "3050", "1300", "2400"})
        self.assertLessEqual(len({line["key"].rsplit("/", 1)[0] for line in PLAN["labels"]}), 6)
        self.assertTrue(set(U.GLYPHS) <= set("0123456789"))

    def test_budget(self):
        verts = sum(len(U.mesh_arrays(lines)[0]) for lines in PLAN.values())
        self.assertLess(verts, 30000)

    def test_tubes_are_closed(self):
        for line in ALL:
            verts, faces = U.tube(line["points"], line["radius"], line["closed"])
            edges = {}
            for f in faces:
                for a, b in zip(f, f[1:] + f[:1]):
                    edges[(min(a, b), max(a, b))] = edges.get((min(a, b), max(a, b)), 0) + 1
            self.assertTrue(all(n == 2 for n in edges.values()), line["key"])
            for f in faces:
                a, b, c = (verts[i] for i in f[:3])
                n = U._cross(U._sub(b, a), U._sub(c, a))
                self.assertGreater(U._dot(n, n), 1e-16, line["key"])

    def test_tube_normals_face_out(self):
        verts, faces = U.tube([(0, 3, 1), (1, 3, 1), (1, 4, 1)], 0.01)
        for f in faces[:8]:
            a, b, c = (verts[i] for i in f[:3])
            centre = U._mul(U._add(U._add(a, b), c), 1 / 3)
            n = U._cross(U._sub(b, a), U._sub(c, a))
            self.assertGreater(U._dot(n, U._sub(centre, (centre[0], 3, 1))), 0)

    def test_module_source(self):
        tree = ast.parse((HERE / "build.py").read_text(encoding="utf8"))
        imports = {a.name for n in ast.walk(tree) if isinstance(n, ast.Import) for a in n.names}
        self.assertEqual(imports, {"math", "zlib"})
        self.assertFalse(any(isinstance(n, ast.ImportFrom) for n in ast.walk(tree)))
        attrs = {n.attr for n in ast.walk(tree) if isinstance(n, ast.Attribute)}
        self.assertFalse(attrs & {"ops", "context", "scene", "world", "render", "view_settings"})


class Framing(unittest.TestCase):
    """Projected evidence along the contract trajectory, drawing pane only."""

    def test_no_point_behind_or_near_clip(self):
        nearest = min(p[1] - pose(f)[1] for line in ALL for p in line["points"] for f in (1, 144, 288))
        self.assertGreater(nearest, 1.0)

    def test_every_group_reaches_the_drawing_pane(self):
        for group, lines in PLAN.items():
            seen = {f for f in FRAMES[::2] for line in lines for p in line["points"] if inside(f, project(f, p))}
            self.assertGreaterEqual(len(seen), 20, group)

    def test_labels_fully_readable_somewhere(self):
        labels = {}
        for line in PLAN["labels"]:
            labels.setdefault(line["key"].rsplit("/", 1)[0], []).extend(line["points"])
        for key, pts in labels.items():
            frames = [f for f in FRAMES if all(inside(f, project(f, p)) for p in pts)]
            self.assertGreaterEqual(len(frames), 10, key)

    def test_thin_but_not_subpixel(self):
        worst = min(2 * line["radius"] * FOCAL / project(f, p)[2] for line in ALL for f in FRAMES[::4]
                    for p in line["points"] if inside(f, project(f, p)))
        self.assertGreaterEqual(worst, 1.5)

    def test_dashes_and_gaps_readable(self):
        dashes = {}
        for line in PLAN["axes"] + PLAN["services"] + PLAN["openings"]:
            if line["key"] != line["base"]:
                dashes.setdefault(line["base"], []).append(line["points"])
        worst = (math.inf, None)
        for base, pieces in dashes.items():
            pairs = [(p[0], p[-1]) for p in pieces] + [(a[-1], b[0]) for a, b in zip(pieces, pieces[1:])]
            for f in FRAMES[::3]:
                for a, b in pairs:
                    pa, pb = project(f, a), project(f, b)
                    if inside(f, pa) and inside(f, pb):
                        worst = min(worst, (math.hypot((pa[0] - pb[0]) * W, (pa[1] - pb[1]) * H), base, f))
        self.assertGreaterEqual(worst[0], 3.0, worst)


# ---------------------------------------------------------------- report

def report():
    """Framing evidence in the spirit of blender-camera-framing: bounds, tightest frames."""
    print("drawing pane frames", FRAMES[0], "...", FRAMES[-1], f"({len(FRAMES)})")
    full = [f for f in FRAMES if spans(f)["drawing"] == (0.0, 1.0)]
    print("drawing fills the frame", full[0], "...", full[-1])
    for group, lines in PLAN.items():
        v, fcs, _, _ = U.mesh_arrays(lines)
        seen, bounds, tight = [], [1, 1, 0, 0], [None] * 4
        for f in FRAMES:
            uv = [project(f, p) for line in lines for p in line["points"]]
            uv = [q for q in uv if inside(f, q)]
            if not uv:
                continue
            seen.append(f)
            l, b = min(q[0] for q in uv), min(q[1] for q in uv)
            r, t = max(q[0] for q in uv), max(q[1] for q in uv)
            for i, (val, better) in enumerate(((l, l < bounds[0]), (b, b < bounds[1]),
                                               (r, r > bounds[2]), (t, t > bounds[3]))):
                if better:
                    bounds[i], tight[i] = val, f
        px = [2 * line["radius"] * FOCAL / (max(p[1] for p in line["points"]) - SPEC["camera"]["y"]) for line in lines]
        print(f"{group:10s} lines {len(lines):4d} verts {len(v):5d} faces {len(fcs):5d} | frames {seen[0]}-{seen[-1]}"
              f" ({len(seen)}) | LBRT {[round(x, 3) for x in bounds]} tightest {tight}"
              f" | far px {min(px):.2f}-{max(px):.2f}")
    labels = {}
    for line in PLAN["labels"]:
        labels.setdefault(line["key"].rsplit("/", 1)[0], []).extend(line["points"])
    for key, pts in labels.items():
        frames = [f for f in FRAMES if all(inside(f, project(f, p)) for p in pts)]
        print(f"label {key:16s} fully inside the pane {frames[0]}-{frames[-1]} ({len(frames)} frames)")
    print("review frames", sorted({FRAMES[0], FRAMES[-1], 69, 115, 143}))


if __name__ == "__main__":
    if "--report" in sys.argv:
        report()
    else:
        unittest.main(verbosity=2)
