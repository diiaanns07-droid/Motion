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
    "ShaderNodeBsdfTransparent", "ShaderNodeMixShader", "ShaderNodeOutputMaterial",
    "ShaderNodeAddShader", "ShaderNodeLightPath", "ShaderNodeAttribute",
    "ShaderNodeCameraData",   # glass only since round 4: the pane fades at the lens, no texture reads it
    "ShaderNodeValue"}        # round 5: one "filter: m per pixel" value per hero material
EXTERNAL = {"ShaderNodeTexImage", "ShaderNodeTexEnvironment", "ShaderNodeTexIES", "ShaderNodeScript",
            "ShaderNodeTexPointDensity", "ShaderNodeGroup", "ShaderNodeTexSky", "ShaderNodeUVMap",
            "ShaderNodeTexCoord", "ShaderNodeObjectInfo"}
PART_ATTRIBUTES = {"05_element", "05_rand", "UVMap"}      # written by unit 05, read only here
LEAF_FRAME = "07_leaf"                                    # round 5: optional veneer leaf frame (proposal)
# Plausible physical windows the declared roughness ranges must sit in. Round 3 asks
# for matte stone (glossier wood, matte stone, fabric) instead of round 1 honed stone.
# Round 5 asks for a dark stone slab: its albedo window moved down (test below).
PLAUSIBLE = {"concrete": (0.75, 1.0), "oak": (0.28, 0.6), "stone": (0.45, 0.75), "parquet": (0.38, 0.9),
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
        self.assertEqual(LIB.VERSION, 5)            # round 5 rebuilds round 1-4 materials in place
        self.assertEqual(list(self.mats), KEYS)
        for key, mat in self.mats.items():
            self.assertIsInstance(mat, self.bpy.types.Material)
            self.assertEqual(mat.name, "07_" + key)
            self.assertEqual((mat["motion_unit"], mat["motion_key"], mat["motion_version"]), ("07", key, LIB.VERSION))
            self.assertTrue(mat.use_fake_user)
        self.assertEqual(len(self.bpy.data.materials), len(KEYS))

    def test_repeat_call_returns_the_same_materials(self):
        trees = {k: list(m.node_tree.nodes) for k, m in self.mats.items()}
        shapes = {k: signature(m) for k, m in self.mats.items()}
        again = LIB.make_materials(self.bpy, SPEC)
        self.assertEqual(list(again), KEYS)
        for key in KEYS:
            self.assertIs(again[key], self.mats[key])
            self.assertEqual(list(again[key].node_tree.nodes), trees[key], key)
            self.assertEqual(signature(again[key]), shapes[key], key)      # outputs and links unchanged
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
            self.assertLess(len(names), 170, key)      # stone: 110 nodes in round 4, 153 in round 5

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
        # Every texture reads a Mapping (POINT, Scale = 1 / a size of SIZES_M) fed by the world
        # position. Round 5: in the stone that position first passes the one rigid cut frame
        # (TEXTURE Mapping, unit scale), and a 1D Voronoi (vein sheets) reads W, the dot
        # product of such a Mapping with a sheet normal.
        for key, mat in self.mats.items():
            sizes = set(LIB.SIZES_M[key].values())
            cut = [n for n in mat.node_tree.nodes if n.bl_idname == "ShaderNodeMapping" and n.vector_type == "TEXTURE"]
            self.assertEqual(len(cut), 1 if key == "stone" else 0, key)
            for node in cut:
                self.assertEqual(node.label, "stone cut frame")
                self.assertEqual(tuple(node.inputs["Scale"].default_value), (1.0, 1.0, 1.0))
                src_ = node.inputs["Vector"].links[0].from_socket
                self.assertEqual((src_.node.bl_idname, src_.identifier), ("ShaderNodeNewGeometry", "Position"))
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
                if getattr(node, "voronoi_dimensions", "3D") == "1D":
                    dot = node.inputs["W"].links[0].from_node
                    self.assertEqual((dot.bl_idname, dot.operation), ("ShaderNodeVectorMath", "DOT_PRODUCT"))
                    mapping = dot.inputs[0].links[0].from_node
                else:
                    mapping = node.inputs["Vector"].links[0].from_node
                self.assertEqual((mapping.bl_idname, mapping.vector_type), ("ShaderNodeMapping", "POINT"))
                self.assertFalse(mapping.inputs["Scale"].is_linked)
                for factor in mapping.inputs["Scale"].default_value:
                    self.assertTrue(any(math.isclose(1.0 / factor, s, rel_tol=1e-9) for s in sizes),
                                    (key, node.label, 1.0 / factor))
                if mapping.label == "anchor":           # the same field read at one fixed point
                    self.assertFalse(mapping.inputs["Vector"].is_linked)
                    continue
                feeding = upstream(mapping)
                kinds = {mat.node_tree.nodes[n].bl_idname for n in feeding}
                self.assertIn("ShaderNodeNewGeometry", kinds, (key, node.label))
                if key == "stone":                      # one volume: every stone texture passes the cut frame
                    self.assertIn(cut[0].name, feeding, node.label)

    def test_one_filter_value_per_hero_material(self):
        # Round 5: the band limit of stone and veneer is one value node; every octave count
        # and every kept share of a small detail reads it. The other materials keep the
        # round 4 baked limit.
        for key, mat in self.mats.items():
            values = nodes_of(mat, "ShaderNodeValue")
            if key not in LIB.FILTERED:
                self.assertEqual(values, [], key)
                continue
            self.assertEqual(len(values), 1, key)
            node = values[0]
            self.assertEqual(node.label, "filter: m per pixel")
            self.assertAlmostEqual(node.outputs[0].default_value, LIB.FILM_PIXEL * LIB.RIPPLE_DISTANCE[key])
            readers = [n for n in mat.node_tree.nodes if node.name in upstream(n)]
            details = [n for n in nodes_of(mat, "ShaderNodeTexNoise") if n.inputs["Detail"].is_linked]
            self.assertTrue(details, key)
            for n in details:
                self.assertIn(node.name, upstream(n), (key, n.label))
            self.assertIn(mat.node_tree.nodes["07_bsdf"], readers, key)

    def test_no_texture_reads_the_camera(self):
        # Round 4: textures depend on the surface position, face and 05 parts only. The
        # one Camera Data node is the glass near-fade (View Z Depth) asked for in round 3.
        for key, mat in self.mats.items():
            cams = nodes_of(mat, "ShaderNodeCameraData")
            if key != "glass":
                self.assertEqual(cams, [], key)
                continue
            self.assertEqual(len(cams), 1)
            used = {s_.name for s_ in cams[0].outputs if s_.links}
            self.assertEqual(used, {"View Z Depth"})
            textures = [n for n in mat.node_tree.nodes if n.bl_idname in TEXTURES]
            self.assertEqual(textures, [])
        self.assertNotIn("frame_current", SOURCE)

    def test_only_unit05_attributes_are_read(self):
        # Round 5: the veneer drops 05_rand (no random tone or slope per leaf) and reads the
        # optional 07_leaf frame; Cycles reads a missing attribute as 0, the safe default.
        for key, mat in self.mats.items():
            for node in nodes_of(mat, "ShaderNodeAttribute"):
                self.assertEqual(node.attribute_type, "GEOMETRY", key)
                self.assertIn(node.attribute_name, PART_ATTRIBUTES | {LEAF_FRAME}, key)
        self.assertEqual({n.attribute_name for n in nodes_of(self.mats["parquet"], "ShaderNodeAttribute")},
                         PART_ATTRIBUTES)
        self.assertEqual({n.attribute_name for n in nodes_of(self.mats["oak"], "ShaderNodeAttribute")},
                         {"05_element", LEAF_FRAME})
        self.assertEqual(nodes_of(self.mats["stone"], "ShaderNodeAttribute"), [])

    def test_glass_is_thin_and_angle_dependent(self):
        mat = self.mats["glass"]
        kinds = sorted(n.bl_idname for n in mat.node_tree.nodes)
        self.assertNotIn("ShaderNodeBsdfPrincipled", kinds)
        self.assertNotIn("ShaderNodeBsdfGlass", kinds)
        out = nodes_of(mat, "ShaderNodeOutputMaterial")[0]
        both = out.inputs["Surface"].links[0].from_node
        self.assertEqual(both.bl_idname, "ShaderNodeAddShader")
        self.assertEqual(sorted(s.links[0].from_node.bl_idname for s in both.inputs),
                         ["ShaderNodeBsdfGlossy", "ShaderNodeBsdfTransparent"])
        facing = nodes_of(mat, "ShaderNodeLayerWeight")[0]
        self.assertEqual({l.from_socket.identifier for s in facing.outputs for l in s.links}, {"Facing"})
        self.assertEqual(facing.inputs["Blend"].default_value, 0.5)
        path = nodes_of(mat, "ShaderNodeLightPath")[0]
        self.assertEqual({l.from_socket.identifier for s in path.outputs for l in s.links},
                         {"Is Camera Ray", "Is Glossy Ray"})
        self.assertTrue(nodes_of(mat, "ShaderNodeBsdfTransparent")[0].inputs["Color"].is_linked)
        self.assertGreater(min(LIB.PALETTE["glass_tint"][:3]), 0.95)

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
        self.assertEqual(legacy["textile"].node_tree.nodes["07_bsdf"].inputs["Sheen"].default_value, 1.0)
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
        # Round 5: dark stone slab (round 1-4: light honed stone, 0.25-0.75).
        luminance = {"concrete": (0.15, 0.4), "oak": (0.2, 0.55), "parquet": (0.08, 0.45),
                     "stone": (0.03, 0.45), "textile": (0.12, 0.35), "aluminum": (0.6, 0.9)}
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
        self.assertLess(max(inside), 0.10, widest)      # exact Fresnel: 0.082 at 0°, 0.097 at 45°
        two_panes = ((1 - front[0]) * min(LIB.PALETTE["glass_tint"][:3])) ** 2
        self.assertGreater(two_panes, 0.75)

    def test_stone_veins_are_rare_but_present(self):
        # Round 5: three families with their own thickness replace the periodic vein phases
        # of rounds 1-4. Mean line value (= area share, thin veins keep their area when they
        # widen to the filter) on the back and left walls; most 0.5 m squares hold no main vein.
        step, tile = 0.006, 0.5
        for origin, u, v, n in (((-6.0, 5.6, 0.0), (1, 0, 0), (0, 0, 1), (0, -1, 0)),
                                ((-6.0, 0.0, 0.0), (0, 1, 0), (0, 0, 1), (1, 0, 0))):
            sample, shape = self.grid(origin, u, v, (5.28, 3.0), step, n)
            share = {lab: float(E.labelled(self.mats["stone"], sample, lab).mean())
                     for lab in ("main vein", "secondary vein", "hairline")}
            self.assertTrue(4e-4 < share["main vein"] < 8e-3, (n, share))
            self.assertTrue(1e-4 < share["secondary vein"] < share["main vein"], (n, share))
            self.assertTrue(2e-5 < share["hairline"] < share["secondary vein"], (n, share))
            main = E.labelled(self.mats["stone"], sample, "main vein").reshape(shape)
            k = int(round(tile / step))
            rows, cols = shape[0] // k, shape[1] // k
            tiles = (main[:rows * k, :cols * k] > 0.3).reshape(rows, k, cols, k).any(axis=(1, 3))
            self.assertTrue(0.05 < tiles.mean() < 0.6, (n, tiles.mean()))

    def test_concrete_pores_are_visible_and_fewer_on_floors(self):
        # Round 4 leaves out a hole smaller than about a pixel at 5 m for every camera,
        # so the density is counted on the hole geometry ("hole shape"); the holes that
        # stay visible are the larger part of them.
        counts, visible = {}, {}
        for name, origin, u, v, n in (("wall", (0.0, 5.6, 1.0), (1, 0, 0), (0, 0, 1), (0, -1, 0)),
                                      ("floor", (0.0, 3.0, 0.0), (1, 0, 0), (0, 1, 0), (0, 0, 1))):
            sample, _ = self.grid(origin, u, v, (0.7, 0.7), 0.001, n)
            mat = self.mats["concrete"]
            ev = E.Evaluator(mat.node_tree, sample)
            shape = ev.out(E.find_node(mat.node_tree, "hole shape").outputs[0])
            mask = ev.out(E.find_node(mat.node_tree, "bug hole mask").outputs[0])
            cell = ev.out(E.find_node(mat.node_tree, "bug holes").outputs["Color"])
            counts[name] = len(np.unique(np.round(cell[shape > 0.5], 6), axis=0)) / 0.49
            visible[name] = len(np.unique(np.round(cell[mask > 0.5], 6), axis=0)) / 0.49
        self.assertTrue(40 < counts["wall"] < 400, counts)
        self.assertLess(counts["floor"], 0.7 * counts["wall"], counts)
        self.assertTrue(5 < visible["wall"] < counts["wall"], (visible, counts))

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

    # ----------------------------------------------------------- round 2
    def surface(self, degrees, ray, back=False):
        th = math.radians(degrees)
        s = E.Sample(np.zeros((1, 3)), (0.0, -1.0, 0.0), (0.0, -math.cos(th), math.sin(th)),
                     backfacing=back, ray=ray)
        w = E.closure_weights(self.mats["glass"], s)
        r = float(E.luminance(w["glossy"])[0]) if "glossy" in w else 0.0
        return r, float(E.luminance(w["transparent"])[0])

    def test_glass_gives_one_pane_response_per_surface(self):
        tint = float(E.luminance(np.array([LIB.PALETTE["glass_tint"][:3]]))[0])
        for deg, exact in ((0, 0.0817), (35, 0.0864), (65, 0.2029)):      # air-glass-air, n = 1.52
            r, t = self.surface(deg, "camera")
            self.assertAlmostEqual(r, exact, delta=5e-4, msg=deg)
            self.assertAlmostEqual(t, (1.0 - r) * tint, delta=1e-6, msg=deg)
            self.assertEqual((r, t), self.surface(deg, "camera", back=True))     # optically two-sided
            for ray in ("shadow", "diffuse"):                                     # no glints, same light
                r2, t2 = self.surface(deg, ray)
                self.assertEqual(r2, 0.0, (deg, ray))
                self.assertAlmostEqual(t2, t, delta=1e-9, msg=(deg, ray))
            self.assertAlmostEqual(self.surface(deg, "glossy")[0], r, delta=1e-12)

    def test_glass_stack_of_two_surfaces_keeps_the_room_readable(self):
        def stack(r, t, n):
            R, T = r, t
            for _ in range(n - 1):
                R, T = R + T * T * r / (1.0 - R * r), T * t / (1.0 - R * r)
            return R, T
        for deg in (0, 35):
            r, t = self.surface(deg, "camera")
            (R2, T2), (R4, T4) = stack(r, t, 2), stack(r, t, 4)
            self.assertTrue(0.14 < R2 < 0.17 and T2 > 0.79, (deg, R2, T2))   # double glazing
            self.assertGreater(R4 / R2, 1.6)                                  # old closed panes
            self.assertGreater((T2 / R2) / (T4 / R4), 1.9)

    def part_samples(self, P, normal, kind):
        sys.path.insert(0, str(HERE))
        import measure
        attrs = measure.floor_parts(P[:, 0], P[:, 1])[0] if kind == "floor" else measure.wall_parts(P[:, 0], P[:, 2])
        return E.Sample(P, normal, attrs=attrs)

    def test_unit05_parts_break_the_pattern_at_joints_only(self):
        ys = np.arange(2.7, 5.5, 0.004)
        spread = {}
        for name, offsets in (("joint", (0.1895, 0.1925)), ("inside", (0.090, 0.093))):
            values = []
            for row in range(-4, 4):
                x0 = row * 0.192
                pts = [np.stack([np.full_like(ys, x0 + o), ys, np.zeros_like(ys)], 1) for o in offsets]
                smp = [self.part_samples(q, (0, 0, 1), "floor") for q in pts]
                keep = (smp[0].attrs["05_element"] > 0) & (smp[1].attrs["05_element"] > 0)
                # Round 4 leaves the 5 mm rings out (below a pixel on the floor); the figure
                # streaks carry the restart: 1 - corr across the line.
                streak = [E.labelled(self.mats["parquet"], q, "figure streaks")[keep] for q in smp]
                values.append(1.0 - float(np.corrcoef(streak[0], streak[1])[0, 1]))
            spread[name] = float(np.mean(values))
        self.assertGreater(spread["joint"], 0.7, spread)
        self.assertLess(spread["inside"], 0.3, spread)
        for key in ("parquet", "oak"):
            self.assertNotIn("growth ring 0..1", {n.label for n in self.mats[key].node_tree.nodes}, key)
        xs = np.linspace(-1.0, 1.0, 4001)
        P = np.stack([xs, np.full_like(xs, 4.0), np.zeros_like(xs)], 1)
        with_parts = self.part_samples(P, (0, 0, 1), "floor")
        inside = with_parts.attrs["05_element"] > 0
        face = E.labelled(self.mats["parquet"], with_parts, "board face")
        self.assertTrue(np.all(face[inside] == 1.0))                       # no painted second grid
        bare = E.labelled(self.mats["parquet"], E.Sample(P, (0, 0, 1)), "board face")
        self.assertGreaterEqual(int(np.sum(np.diff((bare < 0.5).astype(int)) == 1)), 9)   # own grid kept
        foreign = E.Sample(P, (0, 0, 1), attrs={"UVMap": np.stack([xs * 0.3 % 1, xs * 0.7 % 1], 1)})
        self.assertTrue(np.allclose(E.bsdf_values(self.mats["parquet"], foreign)["Base Color"],
                                    E.bsdf_values(self.mats["parquet"], E.Sample(P, (0, 0, 1)))["Base Color"]))

    def test_veneer_leaves_alternate_and_restart(self):
        # Without the leaf frame (unit 05 today) the figure still restarts at every joint.
        # Round 5: no random tone per leaf; a turned leaf shows its loose side, 1.5 % darker
        # (round 4: 3.5 % plus a random +-2 % from 05_rand, and 0.04 rougher).
        zs = np.arange(0.6, 2.4, 0.004)
        joint, inside, tones = [], [], []
        for k in range(1, 7):
            xj = -0.72 + k * 0.604 - 0.002
            for target, offsets in ((joint, (-0.0025, 0.0025)), (inside, (-0.2, -0.195))):
                pts = [np.stack([np.full_like(zs, xj + o), np.full_like(zs, 5.6), zs], 1) for o in offsets]
                streak = [E.labelled(self.mats["oak"], self.part_samples(q, (0, -1, 0), "wall"), "figure streaks")
                          for q in pts]
                target.append(1.0 - float(np.corrcoef(streak[0], streak[1])[0, 1]))
            P = np.stack([np.full_like(zs, xj - 0.3), np.full_like(zs, 5.6), zs], 1)
            tone = E.labelled(self.mats["oak"], self.part_samples(P, (0, -1, 0), "wall"), "loose side of a turned leaf")
            self.assertEqual(float(np.ptp(tone)), 0.0)
            tones.append(float(tone[0]))
        self.assertGreater(np.mean(joint), 0.7)
        self.assertLess(np.mean(inside), 0.4)
        turned, face_up = tones[0::2], tones[1::2]   # panels 1, 3, 5 (odd ids) against 2, 4, 6
        self.assertEqual(set(turned), {1.0 - LIB.VENEER["loose_side"]})
        self.assertEqual(set(face_up), {1.0})
        P = np.stack([np.full_like(zs, 1.0), np.full_like(zs, 5.6), zs], 1)
        self.assertTrue(np.all(E.labelled(self.mats["oak"], E.Sample(P, (0, -1, 0)), "loose side of a turned leaf") == 1.0))

    def test_island_vein_runs_over_the_top_and_down_the_end_face(self):
        # One calm vein crosses the top/end edge of the island (round 3-4 direction); round
        # 5 draws it as a sheet of the same volume, so it also exists on the edge band.
        mat = self.mats["stone"]
        t = np.linspace(0.0, 1.0, 3001)
        top_end = np.stack([np.full_like(t, -0.9), 3.0 + 1.3 * t, np.full_like(t, 0.92)], 1)
        a = E.labelled(mat, E.Sample(top_end + (-0.0005, 0, 0), (0, 0, 1)), "island vein")
        b = E.labelled(mat, E.Sample(top_end + (0, 0, -0.0005), (1, 0, 0)), "island vein")
        self.assertGreaterEqual(int(np.sum(np.diff((a > 0.5).astype(int)) == 1)), 1)
        self.assertGreater(float(np.corrcoef(a, b)[0, 1]), 0.8)
        widths = []
        for z in (0.1, 0.3, 0.5, 0.7):                      # steady, steep band on the end face
            ys = np.linspace(3.0, 4.3, 2601)
            v = E.labelled(mat, E.Sample(np.stack([np.full_like(ys, -0.9), ys, np.full_like(ys, z)], 1), (1, 0, 0)),
                           "island vein")
            hit = ys[v > 0.5]
            self.assertGreater(len(hit), 0, z)
            widths.append(hit.max() - hit.min())
        self.assertTrue(all(0.008 < w < 0.05 for w in widths), widths)
        wall, _ = self.grid((-6.0, 5.6, 0.0), (1, 0, 0), (0, 0, 1), (5.28, 2.8), 0.01, (0, -1, 0))
        self.assertEqual(float(E.labelled(mat, wall, "island vein").max()), 0.0)

    def test_one_calm_vein_on_the_island(self):
        # Exactly one vein crosses lines along the edge on the top and on the end face; the
        # main family steps back around it (round 5: secondary veins and hairlines stay).
        mat = self.mats["stone"]
        ys = np.linspace(3.0, 4.3, 2601)
        for side, normal in (("top", (0, 0, 1)), ("end", (1, 0, 0))):
            for s_ in (0.05, 0.2, 0.4, 0.7):
                if side == "top":
                    P = np.stack([np.full_like(ys, -0.9 - s_), ys, np.full_like(ys, 0.92)], 1)
                else:
                    P = np.stack([np.full_like(ys, -0.9), ys, np.full_like(ys, 0.92 - s_)], 1)
                smp = E.Sample(P, normal)
                isle = E.labelled(mat, smp, "island vein")
                self.assertEqual(int(np.sum(np.diff((isle > 0.5).astype(int)) == 1)), 1, (side, s_))
                self.assertLess(float(E.labelled(mat, smp, "main vein").max()), 0.05, (side, s_))

    def edge(self):
        sys.path.insert(0, str(HERE))
        import edge_motion
        return edge_motion

    # ----------------------------------------------------------- round 4
    def test_island_vein_meets_the_edge_from_one_volume(self):
        # Round 4 folded the vein over the edge (mirror pairs exact by construction). Round 5:
        # one volume, so the traces meet at the edge and keep the angle, but pairs at equal
        # distance from the edge follow the volume's own meander.
        EM = self.edge()
        with redirect_stdout(io.StringIO()):
            fit = EM.edge_table(self.mats, "test")
        self.assertEqual(len(fit["rows"]), 5)
        for s_, top, end, d, w_top, w_end in fit["rows"]:     # pairs at 6..100 mm from the corner line
            self.assertIsNotNone(d, s_)
            self.assertLess(abs(d), 1.0 + 100.0 * s_, s_)     # mm: meet at the edge, part slowly (volume meander)
            self.assertAlmostEqual(w_top, w_end, delta=0.003)
        self.assertLess(max(fit["arc"]) - min(fit["arc"]), 0.002)      # over unit 06's 4 mm round
        self.assertLess(abs(fit["gap_mm"]), 1.0)
        self.assertAlmostEqual(fit["angles"]["top"], fit["angles"]["end"], delta=5.0)
        self.assertTrue(40.0 < fit["angles"]["top"] < 70.0, fit["angles"])

    def test_island_vein_changes_colour_more_than_gloss(self):
        EM = self.edge()
        with redirect_stdout(io.StringIO()):
            out = EM.gloss_table(self.mats, "test")
        self.assertEqual(len(out), 6)
        for key, (colour, rough) in out.items():
            self.assertLess(abs(rough), abs(colour), key)     # round 3: 34.5 % against 4.7 % (top, mirror)
            self.assertLess(abs(rough), 0.03, key)

    def test_textures_do_not_follow_the_camera(self):
        faces = (((0.0, 5.6, 1.0), (1, 0, 0), (0, 0, 1), (0, -1, 0)), ((-0.9, 3.2, 0.2), (0, 1, 0), (0, 0, 1), (1, 0, 0)),
                 ((0.0, 3.0, 0.0), (1, 0, 0), (0, 1, 0), (0, 0, 1)))
        for key in ("concrete", "oak", "parquet", "stone", "aluminum", "textile"):
            for origin, u, v, n in faces:
                patch, _ = self.grid(origin, u, v, (0.3, 0.3), 0.003, n)
                seen = []
                for eye in ((0.0, -1.8, 1.4), (np.asarray(origin) + 0.8 * np.asarray(n)).tolist()):
                    smp = E.Sample(patch.P, n, camera=(eye, (0.0, 1.0, 0.0)))
                    vals = E.bsdf_values(self.mats[key], smp)
                    h = E.height_values(self.mats[key], smp)
                    seen.append((vals["Base Color"], vals["Roughness"], h))
                for a, b in zip(*seen):
                    if a is not None:
                        self.assertTrue(np.array_equal(a, b), (key, n))

    def test_veneer_holds_still_in_motion(self):
        EM = self.edge()
        mat = self.mats["oak"]
        for f in (144, 154, 173, 188):                        # 960x540, unlit albedo
            img, _ = EM.veneer_image(mat, f, size=(64, 32), sub=3)
            self.assertLess(EM.ripple_share(img), 0.015, f)   # round 3: 0.025-0.038 at these settings
        track = EM.tracked(mat, [170, 172, 174, 176], sub=2)
        self.assertLess(float(track.std(0).mean() / track.mean(0).std()), 0.06)   # round 3: 0.112
        fine = EM.finest_pattern(mat)
        self.assertGreater(fine / EM.footprint(173)[0], 3.0)   # round 3: 15 mm = 1.8 px
        self.assertAlmostEqual(fine, EM.finest_pattern(mat, 1.5), places=6)

    def test_neighbouring_leaves_keep_their_own_fibre_direction(self):
        EM = self.edge()
        with redirect_stdout(io.StringIO()):
            rows = EM.panel_table(self.mats["oak"], "test", step=0.004)
        dirs = [r[3] for r in rows]
        for a, b in zip(dirs, dirs[1:]):
            self.assertLess(a * b, 0.0, dirs)                 # leaning the other way
            self.assertGreater(abs(a - b), 2.0, dirs)         # round 3: under 0.2 degrees
        # Round 4 asked for a tone step over 0.8 % between leaves; round 5 asks for a moderate
        # one without random colour per leaf: under 3 % (loose side 1.5 % plus the figure).
        tones = [r[2] for r in rows]
        self.assertTrue(all(abs(a - b) / a < 0.03 for a, b in zip(tones, tones[1:])), tones)

    def test_subpixel_relief_stays_out_of_the_normal(self):
        sys.path.insert(0, str(HERE))
        import measure
        with redirect_stdout(io.StringIO()):
            out = measure.subpixel_table(self.mats, "test")
        limits = {"oak": 2.5, "parquet": 1.5, "textile": 1.2, "concrete": 4.0}
        for key, limit in limits.items():
            self.assertLess(out[(key, 1920)][1], limit, key)
        self.assertLess(out[("textile", 1920)][1], 1.5 * out[("textile", 1920)][0])
    # ----------------------------------------------------------- round 3
    def frames(self):
        sys.path.insert(0, str(HERE))
        import frames
        return frames

    def test_glass_fades_only_for_a_camera_at_the_pane(self):
        far = self.surface(0, "camera")
        for depth, expect in ((0.6, "same"), (0.2, "partly"), (0.02, "gone")):
            eye, forward = (0.0, -depth, 0.0), (0.0, 1.0, 0.0)
            s = E.Sample(np.zeros((1, 3)), (0.0, -1.0, 0.0), (0.0, -1.0, 0.0), ray="camera", camera=(eye, forward))
            w = E.closure_weights(self.mats["glass"], s)
            r, t = float(E.luminance(w["glossy"])[0]), float(E.luminance(w["transparent"])[0])
            if expect == "same":
                self.assertAlmostEqual(r, far[0], places=9)
                self.assertAlmostEqual(t, far[1], places=9)
            elif expect == "partly":
                self.assertTrue(0.0 < r < far[0] and far[1] < t < 1.0, (r, t))
            else:
                self.assertAlmostEqual(r, 0.0, places=9)
                self.assertAlmostEqual(t, 1.0, places=6)
            for ray in ("glossy", "shadow", "diffuse"):       # reflections and shadows keep the pane
                s = E.Sample(np.zeros((1, 3)), (0.0, -1.0, 0.0), (0.0, -1.0, 0.0), ray=ray, camera=(eye, forward))
                w = E.closure_weights(self.mats["glass"], s)
                self.assertAlmostEqual(float(E.luminance(w["transparent"])[0]), far[1], places=9)
                if ray == "glossy":
                    self.assertAlmostEqual(float(E.luminance(w["glossy"])[0]), far[0], places=9)

    def test_crossing_the_panes_has_no_step(self):
        F = self.frames()
        with redirect_stdout(io.StringIO()):
            series, dT, dR = F.crossing_table(self.mats, "test")
        values = {f: (R, T) for f, R, T in series}
        self.assertLess(dT, 0.05)                                   # round 2: 0.105 at 341-342
        self.assertLess(dR, 0.04)                                   # round 2: 0.082
        self.assertAlmostEqual(values[330][1], 0.807, delta=0.003)   # two panes at full strength
        self.assertEqual(values[343], (0.0, 1.0))
        with redirect_stdout(io.StringIO()):
            ball = F.ball_table(self.mats, "test")
        for frame, (rays, window, t_city, r_room) in ball.items():   # ornament -> window -> city
            self.assertGreater(window, 0.05, frame)
            self.assertAlmostEqual(t_city, 0.80, delta=0.02)
            self.assertAlmostEqual(r_room, 0.15, delta=0.02)

    def test_gloss_order_wood_stone_fabric(self):
        F = self.frames()
        with redirect_stdout(io.StringIO()):
            peaks = F.gloss_table(self.mats, "test")
        self.assertLess(peaks["oak"][0], peaks["stone"][0])
        self.assertLess(peaks["stone"][0], peaks["textile"][0])
        self.assertGreater(peaks["oak"][1] / peaks["stone"][1], 4.0)      # round 2: 0.29 (stone glossier)

    def test_concrete_reads_large_and_holes_do_not_follow_the_camera(self):
        # Round 3 faded micro holes with the view distance (Camera Data). Round 4 asks
        # for textures that do not follow the camera: a hole is kept or left out once,
        # by its size at the ripple distance, the same seen from 1.2 m and from 7.46 m.
        F = self.frames()
        point, normal = (-1.4, 5.6, 1.3), (0, -1, 0)
        big = F.large_window(self.mats["concrete"], 114, point, normal, F.concrete_panels)
        small = F.window(self.mats["concrete"], 114, point, normal, F.concrete_panels)
        self.assertGreater(big["block_std"], 0.015)                # round 2: 0.0108
        self.assertLess(small["spread"], 0.002)                    # round 2: 0.0047
        bare = F.large_window(self.mats["concrete"], 114, point, normal, None)
        self.assertGreater(bare["block_std"], 0.015)               # works without unit 05 attributes too
        patch, _ = self.grid((-0.7, 5.6, 0.6), (1, 0, 0), (0, 0, 1), (1.4, 1.4), 0.002, (0, -1, 0))
        masks = []
        tree, cell = self.mats["concrete"].node_tree, LIB.SIZES_M["concrete"]["pore_cell"]
        for depth in (1.2, 7.46):
            smp = E.Sample(patch.P, (0, -1, 0), camera=((0.0, 5.6 - depth, 1.3), (0.0, 1.0, 0.0)))
            ev = E.Evaluator(tree, smp)
            shape = ev.out(E.find_node(tree, "hole shape").outputs[0])
            radius = ev.out(E.find_node(tree, "hole radius").outputs[0]) * cell
            masks.append(ev.out(E.find_node(tree, "bug hole mask").outputs[0]))
        self.assertTrue(np.array_equal(masks[0], masks[1]))
        micro, large = (shape > 0.5) & (radius < 0.002), (shape > 0.5) & (radius > 0.0053)
        self.assertGreater(int(micro.sum()), 0)
        self.assertGreater(int(large.sum()), 0)
        self.assertEqual(float(masks[0][micro].max()), 0.0)              # below a pixel: left out
        self.assertGreater(float((masks[0][large] > 0.5).mean()), 0.95)  # above two: kept

    def test_veneer_and_fabric_keep_detail_out_of_the_pixel(self):
        F = self.frames()
        oak = F.window(self.mats["oak"], 173, (1.5, 5.6, 1.0), (0, -1, 0),
                       lambda P: sys.modules["measure"].wall_parts(P[:, 0], P[:, 2]))
        self.assertLess(oak["spread"], 0.015)                      # round 2: 0.041
        # Figure contrast as the mean over five 160x90 px windows: a single window depends
        # on which part of the noise it sees (round 4 leans the leaves and moves it).
        # Round 2: 0.0139, round 3: 0.0197, round 4: 0.0194.
        blocks = [F.large_window(self.mats["oak"], f, pt, (0, -1, 0),
                                 lambda P: sys.modules["measure"].wall_parts(P[:, 0], P[:, 2]))["block_std"]
                  for f, pt in ((173, (1.5, 5.6, 1.0)), (173, (2.6, 5.6, 1.4)), (173, (0.4, 5.6, 0.7)),
                                (279, (5.0, 5.6, 1.2)), (173, (3.7, 5.6, 1.2)))]
        self.assertGreater(float(np.mean(blocks)), 0.018, blocks)
        # Dropping octaves must not make the coarse figure bolder: without the amplitude
        # correction of band_noise the same windows read 0.032.
        self.assertLess(float(np.mean(blocks)), 0.024, blocks)
        seat = F.window(self.mats["textile"], 279, (1.0, 3.10, 0.37), (0, 0, 1), None)
        self.assertLess(seat["spread"], 0.005)                     # round 2: 0.0095
        # Round 3 kept the 1.2 mm weave, 5 mm heather and 2 mm slubs for a close camera.
        # Round 4: they project below a pixel wherever the film shows the sofa, so they
        # are left out for every camera and only their average colour stays.
        labels = {n.label for n in self.mats["textile"].node_tree.nodes}
        self.assertFalse(labels & {"weave 0..1", "heathered yarn", "slubs"}, labels)
        self.assertIn("nubby relief", labels)

@unittest.skipIf(np is None, "numpy not installed: pattern statistics skipped")
class Round5(unittest.TestCase):
    """Round 5: dark stone cut from one block, book-matched veneer from one flitch."""

    @classmethod
    def setUpClass(cls):
        cls.bpy, cls.mats = build()
        sys.path.insert(0, str(HERE))
        import round5
        cls.R = round5

    def quiet(self, fn, *args, **kwargs):
        with redirect_stdout(io.StringIO()):
            return fn(*args, **kwargs)

    # -- the reproducible defect of round 4
    def test_adjacent_leaves_do_not_read_as_two_tiles(self):
        # Round 4 made every second unit-05 leaf 3.5 % darker (plus a random +-2 %) and 0.04
        # rougher: four leaves under one light read as two repeated tiles (4.7 % tone rhythm,
        # 3.9 % reflected-luminance rhythm, roughness step 0.040). Round 5 keeps the leaves'
        # order and lets the light tell them apart.
        plain = self.quiet(self.R.leaves_table, self.mats["oak"], "test")
        self.assertLess(plain["rough_step"], 0.01, plain)
        self.assertLess(plain["tone period 2"], 0.02, plain)
        self.assertLess(plain["symmetric (from above, in front) period 2"], 0.02, plain)
        framed = self.quiet(self.R.leaves_table, self.mats["oak"], "test", frame=True)
        self.assertLess(framed["rough_step"], 0.002, framed)
        # one flitch: only the loose side of a turned leaf is left, a moderate 1-2.5 % step
        self.assertTrue(0.01 < framed["tone period 2"] < 0.025, framed)

    def test_book_match_with_the_leaf_frame(self):
        # With 07_leaf the figure of a turned leaf mirrors its neighbour about the joint
        # (one slice deeper); without it each leaf keeps its own part of the flitch.
        framed = self.R.veneer_panels(self.mats["oak"], frame=True)
        for a, b in zip(framed, framed[1:]):
            self.assertGreater(self.R._corr(a, b[:, ::-1]), 0.9)
            self.assertLess(self.R._corr(a, b), self.R._corr(a, b[:, ::-1]))
        plain = self.R.veneer_panels(self.mats["oak"])
        for a, b in zip(plain, plain[1:]):
            self.assertLess(abs(self.R._corr(a, b)), 0.4)
            self.assertLess(abs(self.R._corr(a, b[:, ::-1])), 0.4)

    def test_directional_roughness_across_the_fibres(self):
        # The lobe is anisotropic with its tangent across the fibres: on a wall leaf it leans
        # with the fibres and turns with every leaf; on flat faces it is +Y (fibres along X).
        mat = self.mats["oak"]
        bsdf = mat.node_tree.nodes["07_bsdf"]
        self.assertEqual(bsdf.inputs["Anisotropic"].default_value, LIB.VENEER["anisotropic"])
        self.assertTrue(bsdf.inputs["Tangent"].is_linked)
        lean = math.tan(math.radians(LIB.VENEER["lean_deg"]))
        signs = []
        for left in self.R.VENEER_LEAVES:
            P = np.array([[left + 0.28, 5.6, 1.0]])
            smp = E.Sample(P, (0, -1, 0), attrs=self.R.leaf_attrs(P))
            t = E.Evaluator(mat.node_tree, smp).inp(bsdf, "Tangent")[0]
            self.assertAlmostEqual(abs(t[2] / t[0]), lean, places=6)
            self.assertAlmostEqual(t[1], 0.0, places=9)
            signs.append(math.copysign(1.0, t[2] * t[0]))
        for a, b in zip(signs, signs[1:]):
            self.assertEqual(a, -b)
        flat = E.Sample(np.array([[0.9, 1.7, 0.4]]), (0, 0, 1))
        t = E.Evaluator(mat.node_tree, flat).inp(bsdf, "Tangent")[0]
        self.assertEqual(tuple(np.round(t / np.linalg.norm(t), 9)), (0.0, 1.0, 0.0))

    # -- dark stone, one volume
    def test_stone_is_dark_with_light_veins(self):
        mat = self.mats["stone"]
        smp, _ = E.plane((-5.0, 5.6, 0.3), (1, 0, 0), (0, 0, 1), (3.0, 2.4), (300, 240), (0, -1, 0))
        lum = E.luminance(E.bsdf_values(mat, smp)["Base Color"])
        body = float(np.median(lum))
        self.assertTrue(0.05 < body < 0.11, body)                 # round 4: 0.41 (light honed stone)
        vein = E.labelled(mat, smp, "main vein")
        self.assertGreater(float(lum[vein > 0.6].mean()), 3.0 * body)
        ys = np.linspace(3.0, 4.3, 2601)
        P = np.stack([np.full_like(ys, -0.9), ys, np.full_like(ys, 0.6)], 1)
        isle = E.labelled(mat, E.Sample(P, (1, 0, 0)), "island vein")
        core = E.luminance(E.bsdf_values(mat, E.Sample(P[isle > 0.9], (1, 0, 0)))["Base Color"])
        self.assertGreater(float(core.mean()), 3.0 * body)

    def test_stone_is_one_volume_for_every_object_and_face(self):
        # Island top and waterfall end as two objects with their own origins, one of them
        # also turned and with an unapplied scale: the same world point gives the same
        # value. Read in object space the same points would restart.
        out = self.quiet(self.R.seams_table, self.mats, "test")
        for name, (lum, rough, height, objspace) in ((k, v) for k, v in out.items()
                                                      if k not in ("joint", "round", "within")):
            self.assertLess(lum, 1e-12, name)
            self.assertLess(rough, 1e-12, name)
            self.assertLess(height, 1e-12, name)
            if name != "top slab, origin at its bottom centre":
                self.assertGreater(objspace, 0.01, name)
        self.assertLess(out["round"], 0.7)                        # smooth over the round: no restart
        self.assertLess(out["joint"][1], 1.5 * out["within"] + 0.005)   # across the joint as inside a face
        planes = self.quiet(self.R.planes_table, self.mats, "test", step=0.01, size=0.6)
        for edge, diff in planes["edges"].items():
            self.assertLess(diff, 1e-12, edge)

    def test_cut_frame_moves_and_turns_the_whole_block(self):
        # STONE_CUT is the one place that places the block: shifting its origin shifts every
        # stone value by the same vector, turning its strike turns them about the origin
        # (far from the island, whose vein stays anchored to the island in world space).
        smp, _ = E.plane((-5.6, 5.6, 0.4), (1, 0, 0), (0, 0, 1), (1.2, 1.2), (120, 120), (0, -1, 0))
        base = E.bsdf_values(self.mats["stone"], smp)
        saved = dict(LIB.STONE_CUT)
        try:
            LIB.STONE_CUT["origin"] = (0.31, -0.17, 0.23)
            _, moved = build()
            shifted = E.Sample(smp.P + np.array(LIB.STONE_CUT["origin"]), (0, -1, 0))
            vals = E.bsdf_values(moved["stone"], shifted)
            for key in ("Base Color", "Roughness"):
                self.assertLess(float(np.abs(vals[key] - base[key]).max()), 1e-9, key)
            LIB.STONE_CUT["origin"] = (0.0, 0.0, 0.0)
            LIB.STONE_CUT["strike_deg"] = saved["strike_deg"] + 30.0
            _, turned = build()
            c, s_ = math.cos(math.radians(30.0)), math.sin(math.radians(30.0))
            rot = smp.P @ np.array([[c, s_, 0.0], [-s_, c, 0.0], [0.0, 0.0, 1.0]])
            vals = E.bsdf_values(turned["stone"], E.Sample(rot, (0, -1, 0)))
            self.assertLess(float(np.abs(vals["Base Color"] - base["Base Color"]).max()), 1e-9)
        finally:
            LIB.STONE_CUT.clear()
            LIB.STONE_CUT.update(saved)

    def test_bedding_is_anisotropic_along_the_cut_frame(self):
        # The layers lie in the block XY plane of STONE_CUT: on any face they run along the
        # line where that plane cuts the face, and they are thin across it.
        mat = self.mats["stone"]
        old = self.R.set_filter(mat, 0.0005)
        try:
            bed_normal = np.array(LIB.block_vector((0.0, 0.0, 1.0)))
            # block_vector maps world -> block; the bedding normal in world is R e_z
            rx, ry, rz = LIB._cut_rotation()
            bed_world = E._euler((rx, ry, rz)) @ np.array([0.0, 0.0, 1.0])
            self.assertAlmostEqual(float(np.dot(bed_normal, bed_normal)), 1.0, places=9)
            for origin, u, v, n in (((-5.0, 5.6, 0.4), (1, 0, 0), (0, 0, 1), (0, -1, 0)),
                                    ((-3.2, 3.05, 0.92), (1, 0, 0), (0, 1, 0), (0, 0, 1)),
                                    ((-0.9, 3.0, 0.0), (0, 1, 0), (0, 0, 1), (1, 0, 0))):
                smp, _ = E.plane(origin, u, v, (1.2, 0.9), (240, 180), n)
                bed = E.labelled(mat, smp, "bedding, kept").reshape(180, 240)
                gy, gx = np.gradient(bed)
                jxx, jyy, jxy = (gx * gx).mean(), (gy * gy).mean(), (gx * gy).mean()
                lam = np.linalg.eigvalsh([[jxx, jxy], [jxy, jyy]])
                coherence = (lam[1] - lam[0]) / (lam[1] + lam[0])
                self.assertGreater(coherence, 0.6, (n, coherence))
                trace = np.cross(bed_world, n)              # the bedding plane cut by the face
                expected = math.degrees(math.atan2(trace @ np.array(v), trace @ np.array(u))) % 180.0
                along = (math.degrees(0.5 * math.atan2(2 * jxy, jxx - jyy)) + 90.0) % 180.0
                diff = min(abs(along - expected), 180.0 - abs(along - expected))
                self.assertLess(diff, 12.0, (n, along, expected))
        finally:
            self.R.set_filter(mat, old)

    def thickness(self, label, filt=0.0001):
        """Widths (m) of the veins of one family across lines on a wall, with a filter far
        below their thickness so the drawn line is the vein itself."""
        mat = self.mats["stone"]
        old = self.R.set_filter(mat, filt)
        try:
            widths = []
            xs = np.arange(-6.0, -0.72, 0.00005)
            for z in np.linspace(0.2, 2.9, 10):
                P = np.stack([xs, np.full_like(xs, 5.6), np.full_like(xs, z)], 1)
                v = E.labelled(mat, E.Sample(P, (0, -1, 0)), label)
                on = v > 0.5 * max(float(v.max()), 1e-9)
                edges = np.flatnonzero(np.diff(on.astype(int)))
                for a, b in zip(edges[0::2], edges[1::2]):
                    if v[a + 1:b + 1].max() > 0.4:
                        widths.append((b - a) * 0.00005)
            return np.array(widths)
        finally:
            self.R.set_filter(mat, old)

    def test_vein_families_have_their_own_metric_thickness(self):
        # Seen without the band limit, each family keeps its own thickness in metres: the
        # line width across a vein (taper and crossing angle included) sits in its range.
        medians = {}
        for label, _n, _s, (t_min, t_max), *_ in LIB.VEIN_FAMILIES:
            w = self.thickness(label)
            self.assertGreater(len(w), 4, label)
            medians[label] = float(np.median(w))
            self.assertTrue(0.2 * t_min < medians[label] < 2.5 * t_max, (label, medians[label]))
        self.assertGreater(medians["main vein"], 1.6 * medians["secondary vein"], medians)
        self.assertGreater(medians["secondary vein"], 1.6 * medians["hairline"], medians)

    def test_break_up_mask_thins_veins_before_they_end(self):
        # Along the main veins the break-up mask leaves part of each sheet and thins the vein
        # where it closes: the drawn half width varies along a vein, and stretches are gone.
        mat = self.mats["stone"]
        smp, shape = E.plane((-6.0, 5.6, 0.0), (1, 0, 0), (0, 0, 1), (5.28, 3.0), (880, 500), (0, -1, 0))
        ev = E.Evaluator(mat.node_tree, smp)
        mask = ev.out(E.find_node(mat.node_tree, "main vein break-up").outputs[0])
        present = ev.out(E.find_node(mat.node_tree, "main vein present").outputs[0])
        dist = ev.out(E.find_node(mat.node_tree, "main vein distance, m").outputs[0])
        half = ev.out(E.find_node(mat.node_tree, "main vein half width, m").outputs[0])
        on_sheet = (present > 0.5) & (dist < 0.004)
        kept = float((mask[on_sheet] > 0.5).mean())
        self.assertTrue(0.4 < kept < 0.95, kept)
        thick = ev.out(E.find_node(mat.node_tree, "main vein thickness, m").outputs[0])
        ratio = half[on_sheet] / thick[on_sheet]
        self.assertLess(float(ratio.min()), 0.2)                  # thinned where the mask closes
        self.assertGreater(float(ratio.max()), 0.45)              # full width where it is open

    def test_stone_panels_do_not_repeat_and_continue_over_joints(self):
        panels = self.R.stone_panels(self.mats["stone"], step=0.02)
        for a, b in zip(panels, panels[1:]):                     # a repeat or a book match correlates
            self.assertLess(self.R._corr(a, b), 0.3)
            self.assertLess(self.R._corr(a, b[:, ::-1]), 0.3)
        for ratio in self.R.joint_flow(self.mats["stone"], step=0.004):
            self.assertLess(ratio, 1.6)                           # one volume: no restart at the 6 mm joints

    # -- band limit: one value, no temporal noise, no dither
    def test_band_limit_follows_the_one_filter_value(self):
        mat = self.mats["stone"]
        smp, _ = E.plane((-3.0, 5.6, 1.2), (1, 0, 0), (0, 0, 1), (0.3, 0.3), (600, 600), (0, -1, 0))
        film = E.labelled(mat, smp, "crystals, kept")
        self.assertLess(float(np.ptp(film)), 1e-9)                 # below the filter: only the mean
        self.assertAlmostEqual(float(film[0]), LIB.CRYSTAL_MEAN, places=9)
        raw = E.labelled(mat, smp, "crystals")
        self.assertAlmostEqual(float(raw.mean()), LIB.CRYSTAL_MEAN, delta=0.004)   # the mean is the mask's mean
        hair_film = float(E.labelled(mat, smp, "hairline").mean())
        old = self.R.set_filter(mat, 0.0002)
        try:
            near = E.labelled(mat, smp, "crystals, kept")
            self.assertGreater(float(near.max()), 0.9)               # a close shot sees the crystals
            hair_near = float(E.labelled(mat, smp, "hairline").mean())
        finally:
            self.R.set_filter(mat, old)
        self.assertAlmostEqual(hair_film, hair_near, delta=0.35 * hair_near)   # area kept when widened
        oak = self.mats["oak"]
        detail = lambda: E.Evaluator(oak.node_tree, E.Sample(np.zeros((1, 3)), (0, -1, 0))).inp(
            E.find_node(oak.node_tree, "figure bands"), "Detail")[0]
        far = detail()
        old = self.R.set_filter(oak, 0.5 * old if old else 0.004)
        try:
            self.assertGreater(detail(), far)                       # a 1920 px master keeps an octave more
        finally:
            self.R.set_filter(oak, old)

    def test_far_frames_hold_still_without_noise_or_dither(self):
        for key in ("stone", "oak"):
            kinds = {n.bl_idname for n in self.mats[key].node_tree.nodes}
            self.assertFalse(kinds & {"ShaderNodeLightPath", "ShaderNodeCameraData", "ShaderNodeBsdfTransparent",
                                      "ShaderNodeMixShader"}, key)
            self.assertFalse(self.mats[key].node_tree.nodes["07_bsdf"].inputs["Alpha"].is_linked)
        views = self.quiet(self.R.views_table, self.mats, "test")
        for (frame, name), (cos, fx, fy, mean, blocks, ripple, spread) in views.items():
            self.assertLess(ripple, 0.05 if "grazing" in name else 0.03, (frame, name))
        motion = self.quiet(self.R.motion_table, self.mats, "test")
        for name, (ratio, backward, repeat, flicker) in motion.items():
            self.assertEqual(backward, 0.0, name)
            self.assertEqual(repeat, 0.0, name)
            self.assertLess(ratio, 0.06, name)                    # round 4: 0.4 / 2.2 / 3.9 %
            self.assertLess(flicker, 0.0012, name)                # round 4 island top: 0.0013

    def test_peak_luminance_stays_bounded_under_three_lights(self):
        peaks = self.quiet(self.R.peaks_table, self.mats, "test", size=24)
        for (name, deg), (mean, p999, glint) in peaks.items():
            self.assertLess(p999, 3.0, (name, deg))                 # no bright pixels far above the patch
            self.assertLess(glint, 1.6, (name, deg))                # no sub-pixel glint above the brightest pixels


if __name__ == "__main__":
    unittest.main(verbosity=2)
