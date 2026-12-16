"""Unit 07 tests without Blender:  python units/07-materials/test_materials.py

Structural tests need only the standard library: they run make_materials()
against bpy_mock (strict socket, enum and link rules for Blender 3.6, 4.2 and
5.x layouts). Pattern tests need numpy and evaluate the node trees with
emulate.py; they are skipped without numpy. Neither replaces a Cycles render.
"""
import ast
import importlib.util
import io
import json
import math
import sys
import unittest
from contextlib import redirect_stdout
from pathlib import Path

sys.dont_write_bytecode = True
HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(HERE))
import bpy_mock  # noqa: E402

try:
    import numpy as np
    import emulate as E
except ImportError:            # pattern tests are optional
    np = E = None

SPEC = json.loads((ROOT / "spec" / "shot.json").read_text(encoding="utf8"))
KEYS = list(SPEC["materials"])
SOURCE = (HERE / "materials.py").read_text(encoding="utf8")


def load_library():
    loader = importlib.util.spec_from_file_location("unit07_materials_test", HERE / "materials.py")
    module = importlib.util.module_from_spec(loader)
    loader.loader.exec_module(module)
    return module


LIB = load_library()
TEXTURES = {"ShaderNodeTexNoise", "ShaderNodeTexVoronoi", "ShaderNodeTexWhiteNoise"}
ALLOWED = TEXTURES | {
    "ShaderNodeNewGeometry", "ShaderNodeMapping", "ShaderNodeSeparateXYZ", "ShaderNodeCombineXYZ",
    "ShaderNodeMath", "ShaderNodeVectorMath", "ShaderNodeMapRange", "ShaderNodeMix", "ShaderNodeValToRGB",
    "ShaderNodeLayerWeight", "ShaderNodeBump", "ShaderNodeBsdfPrincipled", "ShaderNodeBsdfGlossy",
    "ShaderNodeBsdfTransparent", "ShaderNodeMixShader", "ShaderNodeOutputMaterial"}
EXTERNAL = {"ShaderNodeTexImage", "ShaderNodeTexEnvironment", "ShaderNodeTexIES", "ShaderNodeScript",
            "ShaderNodeTexPointDensity", "ShaderNodeGroup", "ShaderNodeTexSky", "ShaderNodeUVMap",
            "ShaderNodeTexCoord", "ShaderNodeAttribute", "ShaderNodeObjectInfo", "ShaderNodeCameraData"}
# Plausible physical windows the declared roughness ranges must sit in.
PLAUSIBLE = {"concrete": (0.75, 1.0), "oak": (0.3, 0.6), "stone": (0.2, 0.45), "parquet": (0.38, 0.9),
             "aluminum": (0.3, 0.5), "textile": (0.8, 1.0), "glass": (0.0, 0.05)}


def build(profile="4.2", spec=SPEC):
    bpy = bpy_mock.Bpy(profile)
    return bpy, LIB.make_materials(bpy, spec)


def nodes_of(mat, kind):
    return [n for n in mat.node_tree.nodes if n.bl_idname == kind]


def upstream(node, seen=None):
    seen = set() if seen is None else seen
    for sock in node.inputs:
        for link in sock.links:
            if link.from_node.name not in seen:
                seen.add(link.from_node.name)
                upstream(link.from_node, seen)
    return seen


def signature(mat):
    """Canonical description of a node tree: types, properties, defaults, links."""
    rows = []
    for node in sorted(mat.node_tree.nodes, key=lambda n: n.name):
        ins = []
        for sock in node.inputs:
            if sock.links:
                link = sock.links[0]
                ins.append((sock.identifier, "<-", link.from_node.name, link.from_socket.identifier))
            elif sock.type != "SHADER":
                ins.append((sock.identifier, sock.default_value))
        ramp = None
        if node.bl_idname == "ShaderNodeValToRGB":
            ramp = [(e.position, e.color) for e in node.color_ramp.elements]
        rows.append((node.name, node.bl_idname, node.label, sorted(node._props.items()), ins, ramp))
    return rows


class Structure(unittest.TestCase):
    def setUp(self):
        self.bpy, self.mats = build()

    def test_every_spec_key_is_a_material(self):
        self.assertEqual(list(self.mats), KEYS)
        for key, mat in self.mats.items():
            self.assertIsInstance(mat, self.bpy.types.Material)
            self.assertEqual(mat.name, "07_" + key)
            self.assertEqual((mat["motion_unit"], mat["motion_key"], mat["motion_version"]), ("07", key, LIB.VERSION))
            self.assertTrue(mat.use_fake_user)
        self.assertEqual(len(self.bpy.data.materials), len(KEYS))

    def test_repeat_call_returns_the_same_materials(self):
        trees = {k: list(m.node_tree.nodes) for k, m in self.mats.items()}
        again = LIB.make_materials(self.bpy, SPEC)
        self.assertEqual(list(again), KEYS)
        for key in KEYS:
            self.assertIs(again[key], self.mats[key])
            self.assertEqual(list(again[key].node_tree.nodes), trees[key], key)
        self.assertEqual(len(self.bpy.data.materials), len(KEYS))

    def test_only_a_missing_material_is_recreated(self):
        self.bpy.data.materials.remove(self.mats["oak"])
        again = LIB.make_materials(self.bpy, SPEC)
        for key in KEYS:
            if key != "oak":
                self.assertIs(again[key], self.mats[key])
        self.assertEqual(again["oak"].name, "07_oak")
        self.assertEqual(len(self.bpy.data.materials), len(KEYS))

    def test_foreign_material_with_the_same_name_is_left_alone(self):
        bpy = bpy_mock.Bpy("4.2")
        foreign = bpy.data.materials.new("07_oak")
        mats = LIB.make_materials(bpy, SPEC)
        self.assertIsNot(mats["oak"], foreign)
        self.assertIsNone(foreign.node_tree)
        self.assertEqual(foreign.keys(), [])
        self.assertIs(LIB.make_materials(bpy, SPEC)["oak"], mats["oak"])

    def test_older_library_version_is_rebuilt_in_place(self):
        mat = self.mats["stone"]
        old_nodes = list(mat.node_tree.nodes)
        mat["motion_version"] = LIB.VERSION - 1
        again = LIB.make_materials(self.bpy, SPEC)
        self.assertIs(again["stone"], mat)
        self.assertEqual(mat["motion_version"], LIB.VERSION)
        self.assertFalse(set(map(id, mat.node_tree.nodes)) & set(map(id, old_nodes)))

    def test_single_active_output_driven_by_a_shader(self):
        for key, mat in self.mats.items():
            outs = nodes_of(mat, "ShaderNodeOutputMaterial")
            self.assertEqual(len(outs), 1, key)
            out = outs[0]
            self.assertTrue(out.is_active_output, key)
            self.assertEqual(out.target, "ALL", key)
            surface = out.inputs["Surface"]
            self.assertTrue(surface.is_linked, key)
            self.assertEqual(surface.links[0].from_socket.type, "SHADER", key)
            self.assertFalse(out.inputs["Volume"].is_linked or out.inputs["Displacement"].is_linked, key)

    def test_graph_is_valid_and_has_no_dead_nodes(self):
        for key, mat in self.mats.items():
            out = nodes_of(mat, "ShaderNodeOutputMaterial")[0]
            reached = upstream(out) | {out.name}
            names = {n.name for n in mat.node_tree.nodes}
            self.assertEqual(names - reached, set(), key)
            for link in mat.node_tree.links:
                self.assertTrue(link.from_socket.enabled and link.to_socket.enabled, (key, link.to_socket))
                self.assertTrue(link.is_valid and not link.is_muted, key)
            self.assertLess(len(names), 80, key)

    def test_roughness_is_declared_and_wired(self):
        for key, mat in self.mats.items():
            low, high = LIB.ROUGHNESS[key]
            self.assertTrue(PLAUSIBLE[key][0] <= low <= high <= PLAUSIBLE[key][1], key)
            self.assertEqual(list(mat["motion_roughness"]), [low, high], key)
            self.assertTrue(low <= mat.roughness <= high, key)
            bsdf = mat.node_tree.nodes.get("07_bsdf")
            rough = bsdf.inputs["Roughness"]
            if rough.is_linked:
                source = rough.links[0].from_node
                self.assertEqual(source.bl_idname, "ShaderNodeMapRange", key)
                self.assertEqual((source.data_type, source.interpolation_type, source.clamp),
                                 ("FLOAT", "LINEAR", True), key)
                to_min, to_max = source.inputs["To Min"], source.inputs["To Max"]
                self.assertFalse(to_min.is_linked or to_max.is_linked, key)
                self.assertEqual((to_min.default_value, to_max.default_value), (low, high), key)
            else:
                self.assertTrue(low <= rough.default_value <= high, key)

    def test_builtin_nodes_only_and_no_external_data(self):
        for key, mat in self.mats.items():
            kinds = {n.bl_idname for n in mat.node_tree.nodes}
            self.assertLessEqual(kinds, ALLOWED, key)
            self.assertFalse(kinds & EXTERNAL, key)
        self.assertEqual(len(self.bpy.data.images), 0)
        self.assertEqual(len(self.bpy.data.node_groups), 0)

    def test_source_touches_nothing_outside_its_materials(self):
        tree = ast.parse(SOURCE)
        imports = {a.name.split(".")[0] for n in ast.walk(tree) if isinstance(n, ast.Import) for a in n.names}
        imports |= {n.module.split(".")[0] for n in ast.walk(tree) if isinstance(n, ast.ImportFrom)}
        self.assertLessEqual(imports, {"math", "zlib", "collections"})
        names = {n.attr for n in ast.walk(tree) if isinstance(n, ast.Attribute)}
        names |= {n.id for n in ast.walk(tree) if isinstance(n, ast.Name)}
        banned = {"ops", "context", "scene", "scenes", "view_settings", "display_settings", "world", "worlds",
                  "lights", "objects", "collections", "images", "filepath", "load", "open", "render",
                  "exec", "eval", "__import__", "urlopen", "subprocess", "socket"}
        self.assertEqual(names & banned, set())
        for token in ("http:", "https:", "/" + "home/", "C:" + "\\", ".png", ".jpg", ".exr", ".hdr"):
            self.assertFalse(token in SOURCE, token)

    def test_textures_are_world_space_meters(self):
        for key, mat in self.mats.items():
            sizes = set(LIB.SIZES_M[key].values())
            for node in mat.node_tree.nodes:
                if node.bl_idname == "ShaderNodeNewGeometry":
                    used = {l.from_socket.identifier for s in node.outputs for l in s.links}
                    self.assertLessEqual(used, {"Position", "True Normal"}, key)
                if node.bl_idname == "ShaderNodeBump":
                    self.assertAlmostEqual(node.inputs["Distance"].default_value, LIB.SIZES_M[key]["relief"])
                if node.bl_idname not in ("ShaderNodeTexNoise", "ShaderNodeTexVoronoi"):
                    continue
                self.assertEqual(node.inputs["Scale"].default_value, 1.0, key)
                self.assertFalse(node.inputs["Scale"].is_linked, key)
                mapping = node.inputs["Vector"].links[0].from_node
                self.assertEqual((mapping.bl_idname, mapping.vector_type), ("ShaderNodeMapping", "POINT"))
                self.assertFalse(mapping.inputs["Scale"].is_linked)
                for factor in mapping.inputs["Scale"].default_value:
                    self.assertTrue(any(math.isclose(1.0 / factor, s, rel_tol=1e-9) for s in sizes),
                                    (key, node.label, 1.0 / factor))
                feeding = upstream(mapping)
                kinds = {mat.node_tree.nodes[n].bl_idname for n in feeding}
                self.assertIn("ShaderNodeNewGeometry", kinds, (key, node.label))

    def test_glass_is_thin_and_angle_dependent(self):
        mat = self.mats["glass"]
        kinds = sorted(n.bl_idname for n in mat.node_tree.nodes)
        self.assertNotIn("ShaderNodeBsdfPrincipled", kinds)
        mix = nodes_of(mat, "ShaderNodeMixShader")[0]
        self.assertEqual(mix.inputs[1].links[0].from_node.bl_idname, "ShaderNodeBsdfTransparent")
        self.assertEqual(mix.inputs[2].links[0].from_node.bl_idname, "ShaderNodeBsdfGlossy")
        facing = nodes_of(mat, "ShaderNodeLayerWeight")[0]
        self.assertEqual({l.from_socket.identifier for s in facing.outputs for l in s.links}, {"Facing"})
        self.assertEqual(facing.inputs["Blend"].default_value, 0.5)
        tint = nodes_of(mat, "ShaderNodeBsdfTransparent")[0].inputs["Color"].default_value
        self.assertGreater(min(tint[:3]), 0.95)

    def test_build_is_deterministic_and_seeded(self):
        _, other = build()
        for key in KEYS:
            self.assertEqual(signature(self.mats[key]), signature(other[key]), key)
        _, reseeded = build(spec=dict(SPEC, seed=SPEC["seed"] + 1))
        differs = 0
        for key in KEYS:
            for a, b in zip(signature(self.mats[key]), signature(reseeded[key])):
                if a != b:
                    self.assertEqual(a[1], "ShaderNodeMapping", key)
                    differs += 1
        self.assertGreater(differs, 10)

    def test_other_blender_layouts(self):
        for profile in ("3.6", "5.x"):
            bpy, mats = build(profile)
            self.assertEqual(list(mats), KEYS)
            for key, mat in mats.items():
                names = {n.name for n in mat.node_tree.nodes}
                self.assertNotIn("Principled BSDF", names, (profile, key))
                self.assertEqual(len(nodes_of(mat, "ShaderNodeOutputMaterial")), 1)
        _, legacy = build("3.6")
        self.assertFalse(legacy["parquet"].node_tree.nodes["07_bsdf"].inputs["Clearcoat"].is_linked)
        self.assertEqual(legacy["parquet"].node_tree.nodes["07_bsdf"].inputs["Clearcoat"].default_value, 0.25)
        self.assertEqual(legacy["textile"].node_tree.nodes["07_bsdf"].inputs["Sheen"].default_value, 0.85)
        self.assertEqual(legacy["glass"].blend_method, "HASHED")

    def test_unknown_key_gets_a_neutral_fallback(self):
        spec = dict(SPEC, materials=KEYS + ["brick", "oak"])
        bpy = bpy_mock.Bpy()
        log = io.StringIO()
        with redirect_stdout(log):
            mats = LIB.make_materials(bpy, spec)
        self.assertEqual(list(mats), KEYS + ["brick"])
        self.assertIn("brick", log.getvalue())
        self.assertEqual(mats["brick"]["motion_key"], "brick")
        self.assertEqual(mats["brick"].node_tree.nodes["07_bsdf"].inputs["Roughness"].default_value, 0.5)
        with self.assertRaises(ValueError):
            LIB.make_materials(bpy, dict(SPEC, materials=["oak", ""]))

    def test_contract_loader_accepts_the_library(self):
        sys.path.insert(0, str(ROOT / "core"))
        import contract
        bpy = bpy_mock.Bpy()
        self.assertEqual(contract.build_units(bpy, None, "shell", {}, only=[7]), [])
        self.assertEqual(sorted(m["motion_key"] for m in bpy.data.materials), sorted(KEYS))

    def test_unit_folder_is_public_safe(self):
        tokens = ["/" + "home/", "/" + "Users/", "C:" + "\\Users", "BEGIN " + "PRIVATE", "api" + "_key"]
        for path in HERE.iterdir():
            if path.is_file():
                self.assertIn(path.suffix, (".py", ".md"), path.name)
                text = path.read_text(encoding="utf8")
                for token in tokens + (["@"] if path.suffix == ".md" else []):
                    self.assertFalse(token in text, (path.name, token))


@unittest.skipIf(np is None, "numpy not installed: pattern statistics skipped")
class Patterns(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.bpy, cls.mats = build()

    def grid(self, origin, u, v, size, step, normal):
        res = (int(round(size[0] / step)), int(round(size[1] / step)))
        sample, shape = E.plane(origin, u, v, size, res, normal)
        return sample, (shape[0], shape[1])

    def test_bsdf_inputs_stay_physical(self):
        luminance = {"concrete": (0.15, 0.4), "oak": (0.2, 0.55), "parquet": (0.08, 0.45),
                     "stone": (0.25, 0.75), "textile": (0.12, 0.35), "aluminum": (0.6, 0.9)}
        faces = [((-0.3, 5.6, 1.0), (1, 0, 0), (0, 0, 1), (0, -1, 0)),
                 ((-6.0, 2.0, 1.0), (0, 1, 0), (0, 0, 1), (1, 0, 0)),
                 ((-0.3, 3.0, 0.0), (1, 0, 0), (0, 1, 0), (0, 0, 1))]
        for key, (lo, hi) in luminance.items():
            for origin, u, v, n in faces:
                sample, _ = self.grid(origin, u, v, (0.6, 0.6), 0.01, n)
                values = E.bsdf_values(self.mats[key], sample)
                rough, base = values["Roughness"], values["Base Color"]
                low, high = LIB.ROUGHNESS[key]
                self.assertTrue(np.isfinite(rough).all() and np.isfinite(base).all(), key)
                self.assertTrue((rough >= low - 1e-9).all() and (rough <= high + 1e-9).all(), key)
                self.assertTrue((base > 0.005).all() and (base < 0.95).all(), key)
                lum = E.luminance(base)
                self.assertTrue(lo <= np.percentile(lum, 1) and np.percentile(lum, 99) <= hi,
                                (key, n, np.percentile(lum, [1, 99])))
                self.assertTrue(np.all(values["Metallic"] == (1.0 if key == "aluminum" else 0.0)), key)

    def test_glass_keeps_the_interior_readable(self):
        curve = E.glass_curve(self.mats["glass"], angles=range(0, 90, 5))
        front = [r for _, back, r in curve if not back]
        back = [r for _, b, r in curve if b]
        self.assertEqual(front, back)                  # no total internal reflection on back faces
        self.assertAlmostEqual(front[0], 2 * 0.0426 / 1.0426, places=3)
        self.assertTrue(all(b >= a - 1e-12 for a, b in zip(front, front[1:])))
        sys.path.insert(0, str(ROOT / "core"))
        import contract
        c = SPEC["camera"]
        widest = 0.0
        for frame in range(1, SPEC["frames"] + 1):
            shift = contract.pose(frame)[3]
            tan_h = (0.5 + abs(shift)) * c["sensor"] / c["lens"]
            tan_v = 0.5 * c["sensor"] * 9 / 16 / c["lens"]
            widest = max(widest, math.degrees(math.atan(math.hypot(tan_h, tan_v))))
        inside = [r for deg, b, r in curve if not b and deg <= widest + 5]
        self.assertLess(max(inside), 0.09, widest)
        tint = nodes_of(self.mats["glass"], "ShaderNodeBsdfTransparent")[0].inputs["Color"].default_value
        two_panes = ((1 - front[0]) * min(tint[:3])) ** 2
        self.assertGreater(two_panes, 0.75)

    def test_stone_veins_are_rare_but_present(self):
        step, tile = 0.006, 0.5
        for origin, u, v, n in (((-3.0, 5.6, 0.0), (1, 0, 0), (0, 0, 1), (0, -1, 0)),
                                ((-6.0, 0.0, 0.0), (0, 1, 0), (0, 0, 1), (1, 0, 0))):
            sample, shape = self.grid(origin, u, v, (6.0, 3.0), step, n)
            vein = E.labelled(self.mats["stone"], sample, "vein").reshape(shape)
            halo = E.labelled(self.mats["stone"], sample, "vein halo")
            k = int(round(tile / step))
            rows, cols = shape[0] // k, shape[1] // k
            tiles = (vein[:rows * k, :cols * k] > 0.5).reshape(rows, k, cols, k).any(axis=(1, 3))
            cover = float((vein > 0.5).mean())
            self.assertTrue(3e-4 < cover < 4e-3, (n, cover))            # area share of veins
            self.assertTrue(0.05 < tiles.mean() < 0.5, (n, tiles.mean()))  # most 0.5 m tiles have none
            self.assertLess(float((halo > 0.5).mean()), 0.06)

    def test_concrete_pores_are_visible_and_fewer_on_floors(self):
        counts = {}
        for name, origin, u, v, n in (("wall", (0.0, 5.6, 1.0), (1, 0, 0), (0, 0, 1), (0, -1, 0)),
                                      ("floor", (0.0, 3.0, 0.0), (1, 0, 0), (0, 1, 0), (0, 0, 1))):
            sample, _ = self.grid(origin, u, v, (0.7, 0.7), 0.001, n)
            mat = self.mats["concrete"]
            ev = E.Evaluator(mat.node_tree, sample)
            mask = ev.out(E.find_node(mat.node_tree, "bug hole mask").outputs[0])
            cell = ev.out(E.find_node(mat.node_tree, "bug holes").outputs["Color"])
            pores = np.unique(np.round(cell[mask > 0.5], 6), axis=0)
            counts[name] = len(pores) / 0.49
        self.assertTrue(40 < counts["wall"] < 400, counts)
        self.assertLess(counts["floor"], 0.7 * counts["wall"], counts)

    def test_parquet_joints_follow_the_board_grid(self):
        xs = np.arange(-0.99, 0.99, 0.0005)
        face = None
        for y in (4.01, 4.53):        # two lines: an end joint never crosses both in one row
            line = E.Sample(np.stack([xs, np.full_like(xs, y), np.zeros_like(xs)], 1), (0, 0, 1))
            here = E.labelled(self.mats["parquet"], line, "board face")
            face = here if face is None else np.maximum(face, here)
        joints = xs[face < 0.5]
        centers = [float(np.mean(g)) for g in np.split(joints, np.where(np.diff(joints) > 0.01)[0] + 1)]
        self.assertEqual(len(centers), 9)
        for c in centers:
            self.assertLess(abs(c / 0.2 - round(c / 0.2)) * 0.2, 0.001, c)
        ends = []
        ys = np.arange(0.0, 6.0, 0.002)
        for row in range(-6, 6):
            x = (row + 0.5) * 0.2
            col = E.Sample(np.stack([np.full_like(ys, x), ys, np.zeros_like(ys)], 1), (0, 0, 1))
            face = E.labelled(self.mats["parquet"], col, "board face")
            yj = ys[face < 0.5]
            groups = [float(np.mean(g)) for g in np.split(yj, np.where(np.diff(yj) > 0.01)[0] + 1) if len(g)]
            self.assertTrue(all(abs(b - a - 2.0) < 0.005 for a, b in zip(groups, groups[1:])), (row, groups))
            ends.append(groups[0] % 2.0)
        for a, b in zip(ends, ends[1:]):
            gap = abs(a - b) % 2.0
            self.assertGreaterEqual(min(gap, 2.0 - gap), 0.2, ends)

    def test_oak_fibres_follow_the_face(self):
        cases = [("wall", (0.0, 5.6, 1.0), (1, 0, 0), (0, 0, 1), (0, -1, 0), 1),   # fibres along v (z)
                 ("side", (-6.0, 2.0, 1.0), (0, 1, 0), (0, 0, 1), (1, 0, 0), 1),
                 ("top", (0.5, 1.5, 0.45), (1, 0, 0), (0, 1, 0), (0, 0, 1), 0)]    # fibres along u (x)
        for name, origin, u, v, n, along in cases:
            sample, shape = self.grid(origin, u, v, (0.2, 0.2), 0.001, n)
            lum = E.luminance(E.bsdf_values(self.mats["oak"], sample)["Base Color"]).reshape(shape)
            du = np.abs(np.diff(lum, axis=1)).mean()
            dv = np.abs(np.diff(lum, axis=0)).mean()
            ratio = (dv / du) if along == 1 else (du / dv)
            self.assertLess(ratio, 0.35, (name, ratio))


if __name__ == "__main__":
    unittest.main(verbosity=2)
