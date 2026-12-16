"""Isolated tests for unit 08 (standard library only, no Blender).

    python units/08-light/test_light.py

The fake bpy below only accepts the attributes build() is expected to write, so a
typo or an attempt to touch the camera, world or exposure fails loudly. It checks
the code paths, not Blender itself: the real API and the render stay local checks.
All light levels asserted here are calculated by lightcheck.py, not rendered.
"""
import ast
import copy
import importlib.util
import math
import subprocess
import sys
import unittest
from pathlib import Path

sys.dont_write_bytecode = True
UNIT = Path(__file__).resolve().parent
ROOT = UNIT.parents[1]


def _load(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


light = _load("light_08_test", UNIT / "build.py")
check = _load("lightcheck_08_test", UNIT / "lightcheck.py")
SPEC = check.SPEC
STATES = tuple(SPEC["panes"]["states"])
ROOM = SPEC["room"]
CONT = light.continuity(SPEC)
SOFFIT = CONT["soffit_z"]


# ---------------------------------------------------------------- fake bpy

class Strict:
    """Object that accepts only known attributes, like an RNA struct."""
    ALLOWED = {}

    def __init__(self, **values):
        object.__setattr__(self, "_values", dict(self.ALLOWED, **values))

    def __getattr__(self, key):
        try:
            return self.__dict__["_values"][key]
        except KeyError:
            raise AttributeError(f"{type(self).__name__} has no attribute {key!r}") from None

    def __setattr__(self, key, value):
        if key not in self._values:
            raise AttributeError(f"{type(self).__name__}.{key} is not writable here")
        self._values[key] = value


class Forbidden:
    """Stands for the camera, world and colour settings: any write fails."""
    def __init__(self, label):
        object.__setattr__(self, "label", label)

    def __setattr__(self, key, value):
        raise AssertionError(f"unit 08 must not change {self.label}.{key}")


class FakeScene:
    def __init__(self):
        for name in ("world", "camera", "view_settings", "render"):
            object.__setattr__(self, name, Forbidden(name))

    def __setattr__(self, key, value):
        raise AssertionError(f"unit 08 must not change scene.{key}")


class Socket:
    def __init__(self, value):
        self.default_value = value


class Node:
    def __init__(self, modern):
        names = ["Base Color", "Roughness", "Emission Strength", "Emission Color" if modern else "Emission"]
        self.inputs = {n: Socket(None) for n in names}


class Tree:
    def __init__(self, modern):
        self.nodes = {"Principled BSDF": Node(modern)}


def fake_bpy(modern=True):
    common = dict(energy=10.0, color=(1.0, 1.0, 1.0), use_shadow=True, name="", type="")
    kinds = {
        "AREA": dict(common, shape="SQUARE", size=0.25, size_y=0.25, **({"spread": math.pi} if modern else {})),
        "SPOT": dict(common, spot_size=math.radians(45), spot_blend=0.15, shadow_soft_size=0.25),
        "POINT": dict(common, shadow_soft_size=0.25),
    }
    obj_attrs = dict(name="", data=None, location=(0.0, 0.0, 0.0), rotation_mode="XYZ",
                     rotation_quaternion=(1.0, 0.0, 0.0, 0.0))
    if modern:
        obj_attrs.update(visible_camera=True, visible_transmission=True, visible_diffuse=True,
                         visible_glossy=True, visible_shadow=True, lightgroup="")

    class FakeObject(Strict):
        ALLOWED = obj_attrs

        def __setitem__(self, key, value):
            self._values.setdefault("props", {})[key] = value

        def __getitem__(self, key):
            return self._values["props"][key]

        def keyframe_insert(self, *args, **kwargs):
            raise AssertionError("lights are static; no keys expected")

    class Polygon:
        use_smooth = False

    class FakeMesh:
        def __init__(self, name):
            self.name = name
            self.materials = []
            self.polygons = []
            self.vertices = []
            self.faces = []
            self.updated = False

        def from_pydata(self, vertices, edges, faces):
            assert not edges
            self.vertices, self.faces = list(vertices), list(faces)
            self.polygons = [Polygon() for _ in faces]

        def update(self):
            self.updated = True

    class FakeMaterial(Strict):
        ALLOWED = dict(name="", diffuse_color=(0.8, 0.8, 0.8, 1.0), use_nodes=False, node_tree=None)

    class Store:
        def __init__(self, maker):
            self.made, self.maker = [], maker

        def new(self, name, *args):
            item = self.maker(name, *args)
            self.made.append(item)
            return item

        def get(self, name):
            return next((m for m in self.made if m.name == name), None)

    def make_light(name, kind):
        assert kind in kinds, kind
        cls = type("Fake%sLight" % kind.title(), (Strict,), {"ALLOWED": kinds[kind]})
        return cls(name=name, type=kind)

    class Data:
        lights = Store(make_light)
        objects = Store(lambda name, data: FakeObject(name=name, data=data))
        meshes = Store(FakeMesh)
        materials = Store(lambda name: FakeMaterial(name=name, node_tree=Tree(modern)))

    class Bpy:
        data = Data()

        @property
        def ops(self):
            raise AssertionError("unit 08 uses the data API only")
    return Bpy()


class FakeCollection:
    def __init__(self):
        self.linked = []
        outer = self

        class Objects:
            def link(self, obj):
                outer.linked.append(obj)
        self.objects = Objects()


def run_build(stage, modern=True, spec=SPEC, exposure=-1.05):
    bpy = fake_bpy(modern)
    collection = FakeCollection()
    ctx = dict(bpy=bpy, scene=FakeScene(), stage=stage, spec=spec, materials={},
               collection=collection, lots=SPEC["example_lots"], root=ROOT)
    if exposure is not None:
        ctx["exposure"] = exposure
    return light.build(ctx), bpy, collection


def old_spec():
    spec = copy.deepcopy(SPEC)
    spec.pop("continuity", None)
    return spec


# ---------------------------------------------------------------- helpers

def emitter_points(item):
    return check.source(item).samples()


def cone_directions(item, steps=24):
    axis = item["direction"]
    half = item["spread"] / 2 if item["type"] == "AREA" else item["spot_size"] / 2
    half = min(half, math.pi / 2 - 1e-6)
    ex, ey, _ = light.axes(axis, item["x_hint"])
    out = [axis]
    for k in range(1, 5):
        a = half * k / 4
        for j in range(steps):
            phi = 2 * math.pi * j / steps
            out.append(tuple(math.cos(a) * axis[i] + math.sin(a) * (math.cos(phi) * ex[i] + math.sin(phi) * ey[i])
                             for i in range(3)))
    return out


def lum(stage, point, normal, surface, palette="harness"):
    return check.probe(stage, point, normal, card=check.ALBEDO[palette][stage][surface], palette=palette)


# ---------------------------------------------------------------- plan

class PlanTests(unittest.TestCase):
    def test_deterministic_and_prefixed(self):
        for stage in STATES:
            a, b = light.plan(stage, SPEC), light.plan(stage, SPEC)
            self.assertEqual(a, b)
            names = [i["name"] for i in a] + [p["name"] for p in light.fixtures(stage, SPEC)]
            self.assertEqual(len(names), len(set(names)))
            self.assertTrue(all(n.startswith("08_") for n in names), names)
            self.assertTrue(all(i["type"] in ("AREA", "SPOT", "POINT") for i in a))

    def test_unknown_stage_is_rejected(self):
        for fn in (light.plan, light.fixtures):
            with self.assertRaises(ValueError):
                fn("dusk", SPEC)

    def test_stage_policy(self):
        by = {s: {i["name"]: i for i in light.plan(s, SPEC)} for s in STATES}
        fill = by["shell"]["08_fill_terrace"]
        for stage in STATES:
            self.assertEqual(by[stage]["08_fill_terrace"], fill, "one cold fill, identical in every stage")
        self.assertEqual(fill["kelvin"], light.FILL["kelvin"])
        self.assertGreaterEqual(fill["kelvin"], 6500)
        for stage in ("shell", "drawing"):
            self.assertEqual(sorted(by[stage]), ["08_fill_terrace", "08_site_pendant_a", "08_site_pendant_b"])
        self.assertEqual(light.fixtures("shell", SPEC), light.fixtures("drawing", SPEC))
        self.assertEqual(sorted(by["finish"]), ["08_console_glow", "08_cove_niche", "08_fill_terrace",
                                                "08_spot_veneer"])
        self.assertEqual(sorted(set(by["home"]) - set(by["finish"])),
                         ["08_lamp_glow", "08_relief_side", "08_spot_table", "08_tree_rim"])
        for name in ("08_cove_niche", "08_spot_veneer", "08_console_glow"):
            self.assertEqual(by["finish"][name], by["home"][name])
        lo, hi = light.WARM_KELVIN
        for stage in STATES:
            for item in by[stage].values():
                if item["name"] != "08_fill_terrace":
                    self.assertTrue(lo <= item["kelvin"] <= hi, item["name"])

    def test_review_start_probe(self):
        by = {i["name"]: i for i in light.plan("home", SPEC)}
        for name, energy in (("08_spot_veneer", 335.0), ("08_spot_table", 177.0)):
            item = by[name]
            self.assertAlmostEqual(item["location"][2], 2.735, places=6)
            self.assertAlmostEqual(item["location"][2] + item["radius"], SOFFIT - light.CLEARANCE, places=6)
            self.assertEqual(item["energy"], energy)
        top = max(p[2] for p in emitter_points(by["08_fill_terrace"]))
        self.assertLessEqual(top, 2.72)
        self.assertEqual(by["08_cove_niche"]["location"][1:], tuple(CONT["cove_yz"]))

    def test_continuity_drives_geometry_and_old_base_falls_back(self):
        for stage in STATES:
            self.assertEqual(light.plan(stage, old_spec()), light.plan(stage, SPEC))
            self.assertEqual(light.fixtures(stage, old_spec()), light.fixtures(stage, SPEC))
        lower = copy.deepcopy(SPEC)
        lower.setdefault("continuity", {})["soffit_z"] = 2.70
        spot = {i["name"]: i for i in light.plan("home", lower)}["08_spot_table"]
        self.assertAlmostEqual(spot["location"][2], 2.70 - light.CLEARANCE - spot["radius"])

    def test_lamps_stay_under_the_soffit_and_out_of_geometry(self):
        for row in check.path_report("r2"):
            self.assertTrue(row["under_soffit"], row)
            self.assertEqual(row["inside"], 0.0, row)
            self.assertEqual(row["blocked"], 0.0, row)
        for stage in light.BARE_STAGES:
            for part in light.fixtures(stage, SPEC):
                self.assertLess(max(v[2] for v in part["vertices"]), SOFFIT, part["name"])

    def test_old_erroneous_case_is_detected(self):
        rows = {(r["stage"], r["name"]): r for r in check.path_report("r1")}
        for key in (("finish", "08_spot_veneer"), ("home", "08_spot_veneer"), ("home", "08_spot_table")):
            self.assertEqual(rows[key]["inside"], 1.0, key)
            self.assertEqual(rows[key]["blocked"], 1.0, key)
        fill = rows[("shell", "08_fill_terrace")]
        self.assertFalse(fill["under_soffit"])
        self.assertGreater(fill["top"], SOFFIT)

    def test_console_and_lamp_hold_no_hidden_occlusion(self):
        rows = {(r["stage"], r["name"]): r for r in check.path_report("r2")}
        for stage in light.WARM_STAGES:
            row = rows[(stage, "08_console_glow")]
            self.assertEqual((row["inside"], row["blocked"], row["shaded"]), (0.0, 0.0, 0.0))
        lamp = {i["name"]: i for i in light.plan("home", SPEC)}["08_lamp_glow"]
        self.assertGreater(rows[("home", "08_lamp_glow")]["diffuser"], 0.99)
        self.assertFalse(lamp["use_shadow"], "a closed diffuser would trap a shadowing bulb")
        self.assertLess(lamp["radius"], check.DIFFUSER_RADIUS)

    def test_bulbs_do_not_shade_their_own_downlight(self):
        pendants = [i for i in light.plan("shell", SPEC) if i["name"].startswith("08_site_pendant")]
        bulbs = [p for p in light.fixtures("shell", SPEC) if "_bulb_" in p["name"]]
        self.assertEqual(len(bulbs), len(pendants), "one glowing bulb per pendant")
        for lamp, bulb in zip(pendants, bulbs):
            centre = [sum(v[i] for v in bulb["vertices"]) / len(bulb["vertices"]) for i in range(3)]
            self.assertLess(math.dist(centre, lamp["location"]), light.SITE["bulb_radius"])
            self.assertFalse(bulb["cast_shadow"], "the bulb encloses its own spot")
        for part in light.fixtures("shell", SPEC):
            if "_bulb_" not in part["name"]:
                self.assertTrue(part["cast_shadow"], part["name"])

    def test_every_source_points_into_the_room(self):
        for item in light.light_configs(SPEC):
            if item["type"] == "POINT":
                self.assertLess(check.glazing_share(item), 0.10)   # omnidirectional bulb in the diffuser
                continue
            self.assertGreaterEqual(item["direction"][1], 0.0, item["name"])
            self.assertNotEqual(check.first_boundary(item["location"], item["direction"]), "glazing")
            self.assertLess(check.glazing_share(item), 0.05, item["name"])
        for item in light.light_configs(SPEC):
            if item["name"] in ("08_cove_niche", "08_console_glow", "08_spot_veneer", "08_spot_table"):
                for p in emitter_points(item):          # concealed beams never reach the facade at all
                    for d in cone_directions(item):
                        self.assertNotEqual(check.first_boundary(p, d), "glazing", item["name"])


class ColourTests(unittest.TestCase):
    def test_illuminant_a_chromaticity(self):
        x, y, z = light.kelvin_xyz(2856)
        s = x + y + z
        self.assertAlmostEqual(x / s, 0.44757, delta=0.002)
        self.assertAlmostEqual(y / s, 0.40745, delta=0.002)

    def test_warm_and_cold_colours(self):
        for k in (2400, 2700, 3000):
            r, g, b = light.kelvin_rgb(k)
            self.assertEqual(r, 1.0)
            self.assertTrue(r > g > b > 0, k)
        r, g, b = light.kelvin_rgb(light.FILL["kelvin"])
        self.assertTrue(b == 1.0 and b > g > r > 0)


class OrientationTests(unittest.TestCase):
    def test_quaternion_aims_minus_z_and_keeps_the_area_axes(self):
        for item in light.light_configs(SPEC):
            q = item["quaternion"]
            self.assertAlmostEqual(sum(c * c for c in q), 1.0, places=6)
            for a, b in zip(light.rotate(q, (0.0, 0.0, -1.0)), item["direction"]):
                self.assertAlmostEqual(a, b, places=6)
            x_axis = light.axes(item["direction"], item["x_hint"])[0]
            for a, b in zip(light.rotate(q, (1.0, 0.0, 0.0)), x_axis):
                self.assertAlmostEqual(a, b, places=6)


# ---------------------------------------------------------------- what the camera sees

class EmitterTests(unittest.TestCase):
    def test_no_concealed_emitter_reaches_the_lens(self):
        for stage in STATES:
            for item in light.plan(stage, SPEC):
                vis = check.emitter_visibility(item, stage)
                self.assertEqual(vis["unobstructed"], 0, (stage, item["name"], vis))

    def test_niche_and_console_strips_are_hidden_by_geometry(self):
        for stage in light.WARM_STAGES:
            for name in ("08_cove_niche", "08_console_glow"):
                item = {i["name"]: i for i in light.plan(stage, SPEC)}[name]
                vis = check.emitter_visibility(item, stage)
                self.assertGreater(vis["in_frame"], 0)
                self.assertEqual(vis["in_sight"], 0, name)

    def test_visible_bulbs_are_small_and_keep_their_colour(self):
        for bulb in check.visible_emitters():
            self.assertLess(bulb["diameter_px_1920"], 25.0)
            self.assertLess(bulb["max_channel"], check.AGX_WHITE_LOW)

    def test_projection_matches_contract(self):
        for f in (1, 100, 200, 288):
            for edge in SPEC["panes"]["edges"]:
                u, _ = check.project(f, (edge, 0.0, 1.4))
                self.assertAlmostEqual(u, check.contract.screen_x(f, edge), places=9)


class HarnessTests(unittest.TestCase):
    def test_proof_scene_is_read_without_running_it(self):
        harness = check.read_harness()
        self.assertEqual(harness["source"], "core/proof.py")
        self.assertTrue(set(SPEC["materials"]) <= set(harness["palette"]))
        self.assertTrue(str(harness["look"]).startswith("AgX"))
        self.assertIn(harness["units_exposure"], ("continuity", "per stage"))

    def test_missing_proof_scene_falls_back(self):
        harness = check.read_harness(UNIT / "missing-proof.py")
        self.assertEqual(harness["source"], "fallback")
        self.assertTrue(set(SPEC["materials"]) <= set(harness["palette"]))

    def test_single_exposure(self):
        self.assertEqual(check.EXPOSURE, CONT["exposure_ev"])
        self.assertAlmostEqual(check.EXPOSURE, -1.05)


class ExposureTests(unittest.TestCase):
    def test_no_matte_channel_reaches_agx_white(self):
        for stage in STATES:
            for palette in ("harness", "light"):
                self.assertLessEqual(check.max_channel(stage, palette=palette), check.LIMIT_DESIGN, (stage, palette))
                self.assertLess(check.max_channel(stage, palette=palette, norm="physical"), check.AGX_WHITE_LOW)
            self.assertLess(check.max_channel(stage, palette="light", norm="physical", card=check.WHITE_CARD),
                            check.AGX_WHITE, stage)

    def test_stage_balance_and_temperature(self):
        for stage in STATES:
            st = check.stats(check.estimate(stage))
            self.assertTrue(0.015 <= st["mean"] <= 0.12, (stage, st))
        for stage in light.BARE_STAGES:
            self.assertLess(check.warm_share(stage), 0.15, "minimum of warm light in shell and drawing")
            self.assertLess(check.stats(check.estimate(stage))["red_blue"], 1.0, stage)
            light_rows = check.stats(check.estimate(stage, palette="light"))
            self.assertLess(light_rows["mean"], check.MIDDLE_GREY, "the bare room is not white")
            self.assertLess(light_rows["p95"], 0.5)
        for stage in light.WARM_STAGES:
            self.assertGreater(check.warm_share(stage), 0.5, stage)
            self.assertGreater(check.stats(check.estimate(stage))["red_blue"], 1.5, stage)

    def test_cove_wash_reads_from_the_niche_without_a_hot_line(self):
        n = (0.0, -1.0, 0.0)
        top = [lum("finish", (-2.0, 5.6, z), n, "far wall") for z in (2.82, 2.85, 2.88)]
        band = [lum("finish", (-2.0, 5.6, z), n, "far wall") for z in (2.70, 2.60, 2.50, 2.40)]
        mid = lum("finish", (-2.0, 5.6, 1.6), n, "far wall")
        self.assertLessEqual(max(top), 1.5 * max(band))
        self.assertGreater(max(band + top), 1.5 * mid)

    def test_accents_read_locally(self):
        n = (0.0, -1.0, 0.0)
        vx = light.VENEER["xy"][0]
        for palette in ("harness", "light"):
            spot = max(lum("finish", (vx, 5.6, z), n, "veneer", palette) for z in (1.5, 1.7, 1.9))
            beside = max(lum("finish", (vx + dx, 5.6, 1.7), n, "veneer", palette) for dx in (-0.9, 0.9))
            self.assertGreater(spot, 2 * beside, palette)
        (tx, ty), top = CONT["table"]["center_xy"], CONT["table"]["top_z"]
        pool = check.probe("home", (tx, ty, top), (0, 0, 1), card=check.GREY_CARD)
        beside = check.probe("home", (tx + 1.0, ty + 0.2, top), (0, 0, 1), card=check.GREY_CARD)
        self.assertGreater(pool, 2 * beside, "local pool on the coffee table")
        for x, _, z in light.SITE_PENDANTS:
            under = lum("shell", (x, light.SITE_PENDANTS[0][1], 0.0), (0, 0, 1), "floor")
            aside = lum("shell", (x + 1.2, light.SITE_PENDANTS[0][1], 0.0), (0, 0, 1), "floor")
            self.assertGreater(under, 1.8 * aside)

    def test_console_glow_owns_the_floor_under_the_console(self):
        k = light.CONSOLE
        p = (0.5 * sum(k["x"]), 0.5 * (k["y"][0] + k["y"][1]), 0.0)
        part = check.contributions("finish", p, (0.0, 0.0, 1.0), check.ALBEDO["harness"]["finish"]["floor"])
        self.assertGreater(part["08_console_glow"], 0.5 * sum(part.values()))

    def test_relief_is_shaped_from_the_side(self):
        r = light.RELIEF
        albedo = check.ALBEDO["harness"]["home"]["relief"]
        y = ROOM["y"][1] - 0.06
        left = check.contributions("home", (r["x"][0] + 0.05, y, 1.7), (0, -1, 0), albedo)
        centre = check.contributions("home", (sum(r["x"]) / 2, y, 1.7), (0, -1, 0), albedo)
        right = check.contributions("home", (r["x"][1] - 0.05, y, 1.7), (0, -1, 0), albedo)
        self.assertGreater(right["08_relief_side"], 3 * left["08_relief_side"])
        self.assertGreater(centre["08_relief_side"], 0.25 * sum(centre.values()))

    def test_branches_separate_from_the_wall_and_needles_stay_dark(self):
        t = CONT["tree"]
        (cx, cy, _), h, r = t["center"], t["height"], t["radius"]
        edge = check.probe("home", (cx + r * (1 - 1.2 / h), cy, 1.2), (1, 0, 0), card=(0.18,) * 3)
        wall = check.probe("home", (cx + 0.6, ROOM["y"][1], 1.2), (0, -1, 0), card=(0.18,) * 3)
        self.assertGreater(edge, 1.5 * wall)
        self.assertLess(check.stats(check.estimate("home"), "tree")["max"], 0.05)


class HighlightTests(unittest.TestCase):
    def test_single_bright_point_on_the_ball(self):
        points = [h["name"] for h in check.ball_highlights() if h["point"]]
        self.assertEqual(points, ["08_lamp_glow"])
        for h in check.ball_highlights():
            if h["name"] == "08_lamp_glow":
                self.assertTrue(h["frames"], "the highlight must face the camera in home frames")

    def test_glossy_planes_stay_soft(self):
        for h in check.plane_highlights():
            self.assertLess(h["peak"], 1.0, h)


class ComparisonTests(unittest.TestCase):
    def test_raking_fill_reads_texture(self):
        for stage in light.BARE_STAGES:
            v = check.fill_variants(stage)
            front, rake = v["F1 frontal"], v["F2 raking"]
            self.assertGreater(rake["rib_shadow"], 2 * front["rib_shadow"])
            self.assertGreater(rake["incidence"], 45.0)
            self.assertLess(abs(rake["mean"] / front["mean"] - 1), 0.3)

    def test_spot_variants_are_compared(self):
        v = check.spot_variants()
        for palette in ("harness", "light"):
            head = v[("veneer head (finish, 173)", palette)]
            beside = max(v[("veneer left of the cone (finish, 173)", palette)][0],
                         v[("veneer right of the cone (finish, 173)", palette)][0])
            self.assertGreater(head[1], head[0])
            self.assertGreater(head[0], 2 * beside, "335 W still reads as an accent")
            self.assertLess(head[1], check.LIMIT_DESIGN)

    def test_review_frames(self):
        rows = {(r["frame"], r["patch"]): r for r in check.frame_comparison()}
        self.assertEqual(rows[(115, "wall")]["stage"], "drawing")
        self.assertEqual(rows[(173, "wall")]["stage"], "finish")
        self.assertEqual(rows[(279, "table")]["stage"], "home")
        for f in (173, 250, 279):
            self.assertGreater(rows[(f, "wall")]["r2_grey"], rows[(f, "wall")]["r1_grey"], "veneer spot restored")


# ---------------------------------------------------------------- Blender interface

class BuildTests(unittest.TestCase):
    def test_build_creates_only_planned_objects(self):
        for stage in STATES:
            report, bpy, collection = run_build(stage)
            planned = light.plan(stage, SPEC)
            parts = light.fixtures(stage, SPEC)
            self.assertEqual(report["objects"], [i["name"] for i in planned] + [p["name"] for p in parts])
            self.assertEqual(report["skipped"], [])
            self.assertEqual(report["exposure"], -1.05)
            self.assertEqual(collection.linked, bpy.data.objects.made)
            for obj, item in zip(collection.linked, planned):
                data = obj.data
                self.assertEqual((data.type, data.energy, tuple(data.color)), (item["type"], item["energy"], item["color"]))
                self.assertEqual(data.use_shadow, item["use_shadow"])
                self.assertFalse(obj.visible_camera)
                self.assertEqual(obj.visible_transmission, item["visible_transmission"])
                self.assertEqual(obj.visible_glossy, item["visible_glossy"])
                self.assertTrue(obj.visible_diffuse)
                self.assertEqual((obj.rotation_mode, obj.rotation_quaternion, obj.location),
                                 ("QUATERNION", item["quaternion"], item["location"]))
                self.assertEqual(obj.lightgroup, item["group"])
                self.assertEqual(obj["08_kelvin"], item["kelvin"])
                if item["type"] == "AREA":
                    self.assertEqual((data.shape, data.size, data.size_y, data.spread),
                                     ("RECTANGLE", *item["size"], item["spread"]))
                else:
                    self.assertEqual(data.shadow_soft_size, item["radius"])
                    if item["type"] == "SPOT":
                        self.assertEqual((data.spot_size, data.spot_blend), (item["spot_size"], item["spot_blend"]))
            meshes = collection.linked[len(planned):]
            self.assertEqual([m.data.name for m in meshes], [p["name"] for p in parts])
            for obj, part in zip(meshes, parts):
                self.assertEqual(obj.data.vertices, part["vertices"])
                self.assertEqual(obj.data.faces, part["faces"])
                self.assertEqual(obj.visible_shadow, part["cast_shadow"])
                self.assertEqual(obj.data.materials[0].name, "08_" + part["material"])
                self.assertEqual(all(p.use_smooth for p in obj.data.polygons), part["smooth"])
            if parts:
                self.assertEqual(sorted(m.name for m in bpy.data.materials.made), ["08_site_black", "08_site_bulb"])
                bulb = bpy.data.materials.get("08_site_bulb").node_tree.nodes["Principled BSDF"]
                self.assertEqual(bulb.inputs["Emission Strength"].default_value, light.SITE["bulb_strength"])
                self.assertEqual(tuple(bulb.inputs["Emission Color"].default_value[:3]),
                                 light.kelvin_rgb(light.SITE["kelvin"]))

    def test_old_base_context_builds_the_same_objects(self):
        for stage in STATES:
            new, _, _ = run_build(stage)
            old, _, _ = run_build(stage, spec=old_spec(), exposure=None)
            self.assertEqual(old["objects"], new["objects"])
            self.assertIsNone(old["exposure"])

    def test_build_tolerates_missing_optional_api(self):
        report, _, collection = run_build("shell", modern=False)
        self.assertEqual(len(collection.linked), 3 + 8)
        for attr in ("spread", "visible_camera", "visible_transmission", "visible_glossy", "lightgroup",
                     "visible_shadow", "Emission Color/Emission"):
            if attr != "Emission Color/Emission":
                self.assertIn(attr, report["skipped"])
        self.assertNotIn("Emission Color/Emission", report["skipped"])
        report, _, _ = run_build("home", modern=False)
        self.assertIn("visible_glossy", report["skipped"])

    def test_build_rejects_unknown_stage(self):
        with self.assertRaises(ValueError):
            run_build("night")

    def test_source_never_writes_scene_settings(self):
        tree = ast.parse((UNIT / "build.py").read_text(encoding="utf8"))
        banned = {"world", "camera", "view_settings", "display_settings", "exposure", "render",
                  "cycles", "frame_current", "fps"}
        for node in ast.walk(tree):
            if isinstance(node, ast.Attribute) and isinstance(node.ctx, ast.Store):
                self.assertNotIn(node.attr, banned)
            if isinstance(node, ast.Attribute) and node.attr == "ops":
                self.fail("bpy.ops is not used by unit 08")
            if isinstance(node, (ast.Import, ast.ImportFrom)):
                names = [a.name for a in node.names] + [getattr(node, "module", "") or ""]
                self.assertFalse(any(n.split(".")[0] in ("bpy", "urllib", "requests", "socket", "subprocess")
                                     for n in names), names)


class ToolTests(unittest.TestCase):
    def test_check_tool_for_unit_8(self):
        done = subprocess.run([sys.executable, str(ROOT / "tools" / "check.py"), "--unit", "8"],
                              capture_output=True, text=True, cwd=ROOT)
        self.assertEqual(done.returncode, 0, done.stderr)
        self.assertIn("FOUND 08-light/build.py", done.stdout)


if __name__ == "__main__":
    unittest.main(verbosity=2)
