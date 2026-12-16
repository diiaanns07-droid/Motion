"""Offline checks for unit 06. Standard library only: python units/06-furniture/test_build.py"""
import hashlib
import importlib.util
import math
import sys
import unittest
from collections import Counter, defaultdict
from pathlib import Path

sys.dont_write_bytecode = True
HERE = Path(__file__).resolve().parent
_spec = importlib.util.spec_from_file_location("unit_06_under_test", HERE / "build.py")
U = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(U)

ROOM = dict(x=(-6.0, 6.0), y=(0.0, 5.6), z=(0.0, 3.1))
SPEC = dict(seed=1729, room=ROOM)
HOME = U.plan("home")
FINISH = U.plan("finish")
BY_NAME = {p["name"]: p for p in HOME}
EPS = 1e-9


def components(faces):
    parent = {}

    def find(a):
        while parent.setdefault(a, a) != a:
            parent[a] = parent[parent[a]]
            a = parent[a]
        return a

    for f in faces:
        for i in f[1:]:
            ra, rb = find(f[0]), find(i)
            if ra != rb:
                parent[ra] = rb
    groups = defaultdict(list)
    for f in faces:
        groups[find(f[0])].append(f)
    return list(groups.values())


def signed_volume(verts, faces):
    vol = 0.0
    for f in faces:
        a = verts[f[0]]
        for i in range(1, len(f) - 1):
            vol += U._dot(a, U._cross(verts[f[i]], verts[f[i + 1]])) / 6.0
    return vol


def face_normal(verts, f):
    n = (0.0, 0.0, 0.0)
    for i in range(len(f)):
        a, b = verts[f[i]], verts[f[(i + 1) % len(f)]]
        n = U._add(n, ((a[1] - b[1]) * (a[2] + b[2]), (a[2] - b[2]) * (a[0] + b[0]),
                       (a[0] - b[0]) * (a[1] + b[1])))
    return n


def digest(parts):
    h = hashlib.sha256()
    for p in parts:
        h.update(p["name"].encode())
        h.update(repr([tuple(round(c, 9) for c in v) for v in p["verts"]]).encode())
        h.update(repr(p["faces"]).encode())
    return h.hexdigest()


class Geometry(unittest.TestCase):
    def test_closed_oriented_manifolds(self):
        for p in HOME:
            v, f = p["verts"], p["faces"]
            directed = Counter()
            for face in f:
                self.assertGreaterEqual(len(face), 3, p["name"])
                for i in range(len(face)):
                    directed[(face[i], face[(i + 1) % len(face)])] += 1
            for (a, b), c in directed.items():
                self.assertEqual(c, 1, "%s repeats edge %s" % (p["name"], (a, b)))
                self.assertEqual(directed.get((b, a)), 1, "%s open or flipped at %s" % (p["name"], (a, b)))
            self.assertEqual(len(set(tuple(sorted(x)) for x in f)), len(f), p["name"] + " duplicate face")
            for face in f:
                n = face_normal(v, face)
                self.assertGreater(math.sqrt(U._dot(n, n)), 1e-12, p["name"] + " degenerate face")
            for comp in components(f):
                used = {i for face in comp for i in face}
                edges = {frozenset((face[i], face[(i + 1) % len(face)])) for face in comp
                         for i in range(len(face))}
                chi = len(used) - len(edges) + len(comp)
                self.assertGreater(signed_volume(v, comp), 0.0, p["name"] + " inward or open")
                self.assertEqual(chi, 0 if p["welt"] else 2, p["name"])

    def test_analytic_normals_agree_with_faces(self):
        for p in HOME:
            if p["normals"] is None or p["soft"]:
                continue
            v, n = p["verts"], p["normals"]
            self.assertEqual(len(v), len(n), p["name"])
            for vec in n:
                self.assertAlmostEqual(math.sqrt(U._dot(vec, vec)), 1.0, places=6)
            worst = 1.0
            for face in p["faces"]:
                fn = face_normal(v, face)
                fn = U._mul(fn, 1.0 / math.sqrt(U._dot(fn, fn)))
                if p["name"] == U.PREFIX + "mug" and len(face) > 4:
                    continue  # buried end caps of the handle tube
                worst = min(worst, min(U._dot(fn, n[i]) for i in face))
            self.assertGreater(worst, 0.5, p["name"])

    def test_tessellation_error_bound(self):
        f_px = U.DELIVERY_WIDTH * U.LENS / U.SENSOR / U.CLOSEUP
        for r in (0.0015, 0.004, 0.01, 0.03, 0.05, 0.24):
            seg = U.arc_segments(r, 0.5 * math.pi)
            err = r * f_px * (1 - math.cos(math.pi / (4 * seg)))
            self.assertLessEqual(err, U.MAX_ERROR + 1e-9, r)
            if seg > 1:
                coarser = r * f_px * (1 - math.cos(math.pi / (4 * (seg - 1))))
                self.assertGreater(coarser, U.MAX_ERROR, r)
        self.assertEqual(U.arc_segments(0.24, 0.5 * math.pi), 21)

    def test_fillet_clamp_refuses_overlap(self):
        with self.assertRaises(ValueError):
            U.fillet_profile([(0, 0), (0.01, 0), (0.01, 0.01), (0, 0.01)], [0, 0.008, 0.008, 0])


class Stages(unittest.TestCase):
    def test_shell_and_drawing_are_empty(self):
        for stage in ("shell", "drawing"):
            self.assertEqual(U.plan(stage), [])

    def test_unknown_stage_raises(self):
        with self.assertRaises(ValueError):
            U.plan("night")

    def test_finish_has_only_the_island(self):
        self.assertTrue(FINISH)
        self.assertEqual({p["group"] for p in FINISH}, {"island"})
        self.assertEqual({p["group"] for p in HOME}, {"island", "sofa", "table", "detail"})

    def test_island_identical_in_finish_and_home(self):
        island = [p for p in HOME if p["group"] == "island"]
        self.assertEqual(digest(island), digest(FINISH))

    def test_deterministic_and_seed_only_moves_details(self):
        self.assertEqual(digest(U.plan("home")), digest(HOME))
        other = U.plan("home", seed=99)
        for group in ("island", "sofa", "table"):
            self.assertEqual(digest([p for p in other if p["group"] == group]),
                             digest([p for p in HOME if p["group"] == group]), group)

    def test_three_asymmetric_details(self):
        details = {p["object"] for p in HOME if p["group"] == "detail"}
        kinds = {name.split("_")[1] for name in details}
        self.assertEqual(kinds, {"throw", "book", "mug", "pillow"})
        a, b = BY_NAME["06_pillow_A"], BY_NAME["06_pillow_B"]
        size = lambda p: [hi - lo for lo, hi in zip(*U.bounds(p["verts"]))]
        self.assertNotAlmostEqual(size(a)[2], size(b)[2], places=2)


class Placement(unittest.TestCase):
    def group_bounds(self, group, parts=HOME):
        return U.bounds([v for p in parts if p["group"] in group for v in p["verts"]])

    def assertWithin(self, lo, hi, zone, label):
        (x0, x1), (y0, y1) = zone
        self.assertGreaterEqual(lo[0], x0 - EPS, label)
        self.assertLessEqual(hi[0], x1 + EPS, label)
        self.assertGreaterEqual(lo[1], y0 - EPS, label)
        self.assertLessEqual(hi[1], y1 + EPS, label)

    def test_zones(self):
        self.assertWithin(*self.group_bounds({"island"}), U.ISLAND_ZONE, "island")
        sofa = [p for p in HOME if p["group"] == "sofa" or p["name"].startswith(("06_throw", "06_pillow"))]
        self.assertWithin(*U.bounds([v for p in sofa for v in p["verts"]]), U.SOFA_ZONE, "sofa")
        lo, hi = U.bounds(BY_NAME["06_table_top"]["verts"])
        centre = (0.5 * (lo[0] + hi[0]), 0.5 * (lo[1] + hi[1]))
        self.assertLess(math.dist(centre, U.TABLE_TARGET), 0.01)
        table = [v for p in HOME if p["group"] == "table" or p["name"].startswith(("06_book", "06_mug"))
                 for v in p["verts"]]
        tl, th = U.bounds(table)
        self.assertWithin(tl, th, ((lo[0], hi[0]), (lo[1], hi[1])), "table set")

    def test_tree_strip_and_walls(self):
        lo, hi = U.bounds([v for p in HOME for v in p["verts"]])
        self.assertLessEqual(hi[0], U.TREE_STRIP_X - 0.2)
        self.assertGreaterEqual(lo[0], ROOM["x"][0] + 0.5)
        self.assertLessEqual(hi[1], ROOM["y"][1] - 0.5)
        self.assertGreaterEqual(lo[1], 1.0)
        self.assertLessEqual(hi[2], 1.0)
        self.assertGreaterEqual(lo[2], -EPS)
        U._check_room(HOME, SPEC)
        with self.assertRaises(ValueError):
            U._check_room(HOME, dict(room=dict(x=(-6, 2.0), y=(0, 5.6), z=(0, 3.1))))

    def test_legs_and_bases_touch_the_floor(self):
        floor = [p for p in HOME if p["floor"]]
        names = {p["name"] for p in floor}
        self.assertTrue({"06_island_waterfall", "06_island_kick", "06_sofa_plinth"} <= names)
        for p in floor:
            self.assertAlmostEqual(U.bounds(p["verts"])[0][2], 0.0, delta=EPS, msg=p["name"])
        for i in range(1, 5):
            leg, foot = BY_NAME["06_table_leg_%d" % i], BY_NAME["06_table_foot_%d" % i]
            assembly = U.bounds(leg["verts"] + foot["verts"])
            self.assertAlmostEqual(assembly[0][2], 0.0, delta=EPS)
            self.assertEqual(leg["object"], foot["object"])
            # Leg enters the aluminium ferrule; the ferrule stays wider: a visible collar.
            self.assertLess(U.bounds(leg["verts"])[0][2], U.bounds(foot["verts"])[1][2])
            lw = U.bounds(leg["verts"])[1][0] - U.bounds(leg["verts"])[0][0]
            fw = U.bounds(foot["verts"])[1][0] - U.bounds(foot["verts"])[0][0]
            self.assertLess(lw, fw + 0.005)

    def test_supports_carry_their_parts(self):
        for p in HOME:
            sup = p["support"]
            if not sup:
                continue
            low = U.bounds(p["verts"])[0][2]
            for name in ([sup] if isinstance(sup, str) else sup):
                top = U.bounds(BY_NAME[name]["verts"])[1][2]
                tol = 0.02 if p["soft"] or BY_NAME[name]["soft"] else 0.0015
                self.assertLessEqual(low, top + EPS, "%s floats above %s" % (p["name"], name))
                self.assertGreaterEqual(low, top - tol, "%s sinks into %s" % (p["name"], name))

    def test_leaning_cushions_touch_without_deep_overlap(self):
        for p in HOME:
            if not p.get("leans"):
                continue
            depths = [max(U.inside(BY_NAME[t]["solid"], v) for v in p["verts"][::3]) for t in p["leans"]]
            self.assertTrue(any(d > 0 for d in depths), p["name"] + " does not touch")
            self.assertLess(max(depths), 0.045, p["name"])

    def test_mounted_parts_touch(self):
        for p in HOME:
            if not p.get("mount"):
                continue
            a, b = U.bounds(p["verts"]), U.bounds(BY_NAME[p["mount"]]["verts"])
            for k in range(3):
                self.assertLessEqual(max(a[0][k], b[0][k]), min(a[1][k], b[1][k]) + 1e-6, p["name"])

    def test_throw_stays_outside_seat_and_arm(self):
        throw = BY_NAME["06_throw"]
        for target in throw["drapes"]:
            solid = BY_NAME[target]["solid"]
            self.assertEqual(max(U.inside(solid, v) for v in throw["verts"]), 0.0, target)
        # The check is not vacuous: pushing the cloth 10 mm toward the arm is caught.
        arm = BY_NAME["06_sofa_arm_R"]["solid"]
        moved = [(v[0] + 0.010, v[1], v[2]) if v[0] > 2.3 else (v[0], v[1], v[2] - 0.010)
                 for v in throw["verts"]]
        self.assertGreater(max(U.inside(arm, v) for v in moved), 0.001)

    def test_control_dimensions(self):
        top = lambda n: U.bounds(BY_NAME[n]["verts"])[1][2]
        self.assertAlmostEqual(top("06_island_top"), 0.92, places=6)
        self.assertAlmostEqual(top("06_table_top"), 0.40, places=6)
        self.assertAlmostEqual(top("06_sofa_arm_R"), 0.52, places=6)
        self.assertTrue(0.36 < top("06_sofa_seat_R") < 0.38)
        self.assertTrue(0.69 < top("06_sofa_back_L") < 0.72)
        lo, hi = self.group_bounds({"sofa"})
        self.assertAlmostEqual(hi[0] - lo[0], 2.972, delta=0.01)
        stone = U.bounds(BY_NAME["06_island_top"]["verts"])
        self.assertAlmostEqual(stone[1][2] - stone[0][2], 0.06, places=6)
        fronts = U.bounds([v for p in HOME if p["object"] == "06_island_fronts" for v in p["verts"]])
        self.assertAlmostEqual(fronts[0][1] - U.ISLAND_ZONE[1][0], 0.30, places=6)


# ---------------------------------------------------------------- fake bpy for build(ctx)
PRINCIPLED = ("Base Color", "Metallic", "Roughness", "IOR", "Alpha", "Normal", "Weight",
              "Subsurface Weight", "Subsurface Radius", "Subsurface Scale", "Specular IOR Level",
              "Specular Tint", "Anisotropic", "Anisotropic Rotation", "Tangent",
              "Transmission Weight", "Coat Weight", "Coat Roughness", "Coat IOR", "Coat Tint",
              "Coat Normal", "Sheen Weight", "Sheen Roughness", "Sheen Tint", "Emission Color",
              "Emission Strength", "Thin Film Thickness", "Thin Film IOR")


class Socket:
    def __init__(self, name):
        self.name, self.default_value = name, None


class Sockets(dict):
    def __init__(self, names):
        super().__init__((n, Socket(n)) for n in names)


class Node:
    KINDS = {"ShaderNodeBsdfPrincipled": ("BSDF_PRINCIPLED", PRINCIPLED, ("BSDF",)),
             "ShaderNodeOutputMaterial": ("OUTPUT_MATERIAL", ("Surface", "Volume", "Displacement"), ()),
             "ShaderNodeObjectInfo": ("OBJECT_INFO", (), ("Location", "Color", "Alpha", "Object Index",
                                                         "Material Index", "Random"))}

    def __init__(self, kind):
        self.type, ins, outs = self.KINDS[kind]
        self.inputs, self.outputs, self.location = Sockets(ins), Sockets(outs), (0.0, 0.0)


class Nodes(list):
    def new(self, kind):
        node = Node(kind)
        self.append(node)
        return node


class Links(list):
    def new(self, a, b):
        assert isinstance(a, Socket) and isinstance(b, Socket)
        self.append((a, b))


class Tree:
    def __init__(self):
        self.nodes, self.links = Nodes(), Links()
        bsdf, out = self.nodes.new("ShaderNodeBsdfPrincipled"), self.nodes.new("ShaderNodeOutputMaterial")
        self.links.new(bsdf.outputs["BSDF"], out.inputs["Surface"])


class Material:
    def __init__(self, name):
        self.name, self.node_tree, self.diffuse_color, self._use_nodes = name, None, None, False

    @property
    def use_nodes(self):
        return self._use_nodes

    @use_nodes.setter
    def use_nodes(self, value):
        self._use_nodes = value
        if value and self.node_tree is None:
            self.node_tree = Tree()


class Seq(list):
    def __init__(self, n=0, attr=None):
        super().__init__([{} for _ in range(n)])
        self.attr = attr or {}

    def foreach_set(self, key, values):
        self.attr[key] = list(values)


class UVLayer:
    def __init__(self, name, loops):
        self.name, self.data = name, Seq(loops)


class UVLayers(list):
    def __init__(self, mesh):
        super().__init__()
        self.mesh = mesh

    def new(self, name):
        layer = UVLayer(name, sum(len(f) for f in self.mesh.faces))
        self.append(layer)
        return layer


class Mesh:
    def __init__(self, name):
        self.name, self.materials, self.custom_normals, self.smooth = name, [], None, False
        self.uv_layers = UVLayers(self)

    def from_pydata(self, verts, edges, faces):
        self.verts, self.faces = list(verts), list(faces)
        self.vertices, self.polygons = Seq(len(verts)), Seq(len(faces))

    def shade_smooth(self):
        self.smooth = True

    def validate(self, verbose=False):
        return False

    def normals_split_custom_set_from_vertices(self, normals):
        assert len(normals) == len(self.verts)
        self.custom_normals = list(normals)

    def update(self):
        pass


class Modifiers(list):
    def new(self, name, kind):
        mod = type("Modifier", (), {})()
        mod.name, mod.type = name, kind
        self.append(mod)
        return mod


class Object:
    def __init__(self, name, data):
        self.name, self.data, self.location, self.color = name, data, (0, 0, 0), (1, 1, 1, 1)
        self.modifiers = Modifiers()


class Registry(list):
    def __init__(self, factory):
        super().__init__()
        self.factory = factory

    def new(self, name, *args):
        item = self.factory(name, *args)
        self.append(item)
        return item

    def get(self, name):
        return next((i for i in self if i.name == name), None)


class Data:
    def __init__(self):
        self.meshes, self.objects, self.materials = Registry(Mesh), Registry(Object), Registry(Material)


class Bpy:
    def __init__(self):
        self.data = Data()


class Collection:
    def __init__(self, name):
        self.name = name
        self.objects = type("Objects", (list,), {"link": list.append})()


class Untouchable:
    def __getattr__(self, name):
        raise AssertionError("unit 06 must not read or change the scene: " + name)

    def __setattr__(self, name, value):
        raise AssertionError("unit 06 must not change the scene: " + name)


def context(stage, bpy=None):
    library = {k: Material("lib_" + k) for k in ("concrete", "oak", "stone", "parquet", "aluminum",
                                                 "textile", "glass")}
    bpy = bpy or Bpy()
    return dict(bpy=bpy, scene=Untouchable(), collection=Collection("06-furniture"), stage=stage,
                spec=SPEC, materials=library, lots=[], root=HERE.parents[1])


class BlenderAdapter(unittest.TestCase):
    def test_no_geometry_in_shell_and_drawing(self):
        for stage in ("shell", "drawing"):
            ctx = context(stage)
            self.assertEqual(U.build(ctx), [])
            data = ctx["bpy"].data
            self.assertEqual((len(data.meshes), len(data.objects), len(data.materials)), (0, 0, 0))
            self.assertEqual(len(ctx["collection"].objects), 0)

    def test_finish_builds_island_objects_only(self):
        ctx = context("finish")
        objects = U.build(ctx)
        self.assertEqual({o.name for o in objects}, {p["object"] for p in FINISH})
        self.assertEqual(len(ctx["bpy"].data.materials), 0)
        self.assertTrue(all(o.name.startswith("06_island") for o in objects))

    def test_home_objects_meshes_and_materials(self):
        ctx = context("home")
        objects = U.build(ctx)
        library = ctx["materials"]
        self.assertEqual([o.name for o in ctx["collection"].objects], [o.name for o in objects])
        self.assertEqual(len(objects), len({p["object"] for p in HOME}))
        for o in objects:
            self.assertTrue(o.name.startswith(U.PREFIX) and o.data.name == o.name)
            mesh = o.data
            self.assertTrue(mesh.smooth)
            loops = sum(len(f) for f in mesh.faces)
            self.assertEqual(len(mesh.uv_layers[0].data.attr["uv"]), 2 * loops)
            index = mesh.polygons.attr["material_index"]
            self.assertEqual(len(index), len(mesh.faces))
            self.assertLess(max(index), len(mesh.materials))
            self.assertAlmostEqual(min(v[2] for v in mesh.verts), 0.0, delta=EPS)
            for m in mesh.materials:
                self.assertTrue(m in library.values() or m.name.startswith(U.PREFIX), m.name)
        by = {o.name: o for o in objects}
        self.assertIs(by["06_island_top"].data.materials[0], library["stone"])
        self.assertIs(by["06_sofa_seat_L"].data.materials[0], library["textile"])
        self.assertEqual([m.name for m in by["06_table_legs"].data.materials], ["lib_aluminum", "lib_oak"])
        self.assertIsNotNone(by["06_table_top"].data.custom_normals)
        self.assertIsNone(by["06_sofa_seat_L"].data.custom_normals)
        self.assertNotEqual(by["06_throw"].color, (1, 1, 1, 1))
        accents = {m.name: m for m in ctx["bpy"].data.materials}
        self.assertEqual(set(accents), set(U.ACCENTS))
        glaze = next(n for n in accents["06_glaze"].node_tree.nodes if n.type == "BSDF_PRINCIPLED")
        self.assertEqual(glaze.inputs["Coat Weight"].default_value, 1.0)
        fabric = accents["06_fabric"].node_tree
        sheen = next(n for n in fabric.nodes if n.type == "BSDF_PRINCIPLED").inputs["Sheen Weight"]
        self.assertEqual(sheen.default_value, 0.55)
        self.assertTrue(any(a.name == "Color" and b.name == "Base Color" for a, b in fabric.links))

    def test_second_build_reuses_accents(self):
        bpy = Bpy()
        U.build(context("home", bpy))
        U.build(context("home", bpy))
        self.assertEqual(len(bpy.data.materials), len(U.ACCENTS))

    def test_source_uses_data_api_only(self):
        text = (HERE / "build.py").read_text(encoding="utf8")
        self.assertNotIn("bpy.ops", text)
        self.assertNotIn("import bpy", text)
        for word in ("render", "frame_current", "frame_set", "scene."):
            self.assertNotIn(word, text)


if __name__ == "__main__":
    unittest.main(verbosity=2)
