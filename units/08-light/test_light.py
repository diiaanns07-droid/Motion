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
                         visible_glossy=True, visible_shadow=True, visible_volume_scatter=True, lightgroup="")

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
        # Round 3 (review): the raking fill on the stone runs at 69 W in finish and home,
        # where the evening fill joins it; same lamp, place and colour in every stage.
        for stage in STATES:
            same = dict(by[stage]["08_fill_terrace"], energy=fill["energy"], stages=fill["stages"])
            self.assertEqual(same, fill, "one cold raking fill in every stage")
            want = light.FILL["energy"] if stage in light.BARE_STAGES else light.FILL["warm_energy"]
            self.assertEqual(by[stage]["08_fill_terrace"]["energy"], want)
        self.assertEqual((light.FILL["energy"], light.FILL["warm_energy"]), (125.0, 69.0))
        self.assertEqual(fill["kelvin"], light.FILL["kelvin"])
        self.assertGreaterEqual(fill["kelvin"], 6500)
        for stage in ("shell", "drawing"):
            self.assertEqual(sorted(by[stage]), ["08_fill_terrace", "08_site_pendant_a", "08_site_pendant_b"])
        self.assertEqual(light.fixtures("shell", SPEC), light.fixtures("drawing", SPEC))
        self.assertEqual(sorted(by["finish"]), ["08_console_glow", "08_cove_niche", "08_fill_evening",
                                                "08_fill_terrace", "08_spot_veneer", "08_warm_return"])
        # Round 5 adds the mirror-only strip for the close-up of the gold ball.
        self.assertEqual(sorted(set(by["home"]) - set(by["finish"])),
                         ["08_ball_rim", "08_fabric_soft", "08_lamp_glow", "08_relief_side", "08_spot_table",
                          "08_tree_key", "08_tree_rim"])
        for name in ("08_cove_niche", "08_spot_veneer", "08_console_glow", "08_fill_evening", "08_warm_return"):
            self.assertEqual(by["finish"][name], by["home"][name])
        evening = by["home"]["08_fill_evening"]
        self.assertEqual(evening["color"], light.EVENING["rgb"])
        self.assertGreater(evening["kelvin"], 10000, "the evening outside stays colder than the room")
        lo, hi = light.WARM_KELVIN
        for stage in STATES:
            for item in by[stage].values():
                if item["name"] not in ("08_fill_terrace", "08_fill_evening"):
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
        for plan in ("r2", check.CURRENT):
            for row in check.path_report(plan):
                self.assertTrue(row["under_soffit"], row)
                self.assertEqual(row["inside"], 0.0, row)
                self.assertEqual(row["blocked"], 0.0, row)
                if row["name"] in ("08_tree_key", "08_tree_rim", "08_fill_evening", "08_warm_return",
                                   "08_fabric_soft"):
                    self.assertGreater(row["pairs"], 0, row["name"])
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
        rows = {(r["stage"], r["name"]): r for r in check.path_report(check.CURRENT)}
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
            if not item["visible_diffuse"]:
                # Round 5: a mirror-only strip faces the ball from behind, so its axis runs
                # toward the facade. It lights nothing (diffuse, volume, camera and
                # transmission off), so the facade sees no new light; only mirrors see it.
                self.assertFalse(item["visible_transmission"])
                self.assertTrue(item["visible_glossy"])
                self.assertNotEqual(check.first_boundary(item["location"], item["direction"]), "glazing")
                continue
            if item["type"] == "POINT":
                self.assertLess(check.glazing_share(item), 0.10)   # omnidirectional bulb in the diffuser
                continue
            if item["name"] == "08_tree_rim":
                # Round 3: the review's back light stands behind the tree, so its axis runs
                # toward the facade; it must still land on the floor and spare the glazing.
                self.assertEqual(check.first_boundary(item["location"], item["direction"]), "floor")
            else:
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
        # Round 3: the crown key made the one point (also the response at 352); the lamp bulb
        # dropped to 12 W so the 06 diffuser does not clip, and the ball reflects that diffuser.
        points = [h["name"] for h in check.ball_highlights(plan="r3") if h["point"]]
        self.assertEqual(points, ["08_tree_key"])
        for h in check.ball_highlights(plan="r3"):
            if h["name"] == "08_tree_key":
                self.assertTrue(h["frames"], "the highlight must face the camera in home frames")
        # Round 5 changes the requirement: that point fell on the relief, so no lamp leaves a
        # point on the ball; its one accent is the narrow rim strip (Round5Tests).
        now = check.ball_highlights()
        self.assertEqual([h["name"] for h in now if h["point"]], [])
        self.assertEqual([h["name"] for h in now if h["seen"]], ["08_ball_rim"])
        for h in now:
            if h["name"] in ("08_lamp_glow", "08_tree_key"):
                self.assertFalse(h["glossy"])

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
            self.assertGreater(rows[(f, "wall")]["r3_grey"], rows[(f, "wall")]["r2_grey"])
        for f in (250, 279):
            for patch in ("seat", "table"):
                self.assertGreater(rows[(f, patch)]["r3_grey"], 1.5 * rows[(f, patch)]["r2_grey"], (f, patch))


# ---------------------------------------------------------------- round 3

def write_png(path, rows):
    """8-bit RGB PNG with the five row filters in turn (exercises the stdlib reader)."""
    import struct
    import zlib

    def paeth(a, b, c):
        p = a + b - c
        pa, pb, pc = abs(p - a), abs(p - b), abs(p - c)
        return a if pa <= pb and pa <= pc else b if pb <= pc else c

    raw, prev = bytearray(), bytearray(len(rows[0]) * 3)
    for y, row in enumerate(rows):
        line = bytearray(c for px in row for c in px)
        f = y % 5
        out = bytearray()
        for i, v in enumerate(line):
            a = line[i - 3] if i >= 3 else 0
            b = prev[i]
            c = prev[i - 3] if i >= 3 else 0
            pred = (0, a, b, (a + b) // 2, paeth(a, b, c))[f]
            out.append((v - pred) & 255)
        raw += bytes([f]) + out
        prev = line

    def chunk(kind, body):
        return struct.pack(">I", len(body)) + kind + body + struct.pack(">I", zlib.crc32(kind + body) & 0xFFFFFFFF)
    header = struct.pack(">IIBBBBB", len(rows[0]), len(rows), 8, 2, 0, 0, 0)
    Path(path).write_bytes(b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", header) + chunk(b"IDAT", zlib.compress(bytes(raw)))
                           + chunk(b"IEND", b""))


class Round3Tests(unittest.TestCase):
    """Calculated checks of the round-3 review (frame-279 regions, continuation, plafond)."""

    @classmethod
    def setUpClass(cls):
        cls.regions = {plan: check.region_proxies(plan, tree_step=8, ball_step=3) for plan in ("r2", "probe", "r3")}

    def test_probe_lamps_are_built_in_without_more_exposure(self):
        by = {i["name"]: i for i in light.plan("home", SPEC)}
        self.assertEqual(by["08_tree_key"]["location"], (2.08, 1.54, 2.57))
        self.assertEqual(by["08_tree_rim"]["location"], (4.61, 3.61, 2.53))
        evening = by["08_fill_evening"]
        self.assertEqual((evening["location"], evening["size"], evening["energy"]),
                         ((0.0, 0.37, 1.38), (8.72, 2.27), 228.0))
        self.assertFalse(evening["visible_glossy"], "no softbox reflection")
        # The probe's area lamps (core/proof.py lamp()) give 0.25 * P of on-axis intensity, a
        # Blender spot P / (4 * pi): the spots carry about pi times the probe's watts.
        for name, area_watts in (("08_tree_key", 83.0), ("08_tree_rim", 74.0)):
            ratio = by[name]["energy"] / area_watts
            self.assertTrue(math.pi * 0.95 <= ratio <= math.pi * 1.5, (name, ratio))
        self.assertEqual(check.EXPOSURE, -1.05)

    def test_frame_279_regions_open_up_and_keep_a_dark_side(self):
        r2, probe, r3 = (self.regions[k] for k in ("r2", "probe", "r3"))
        for key in ("tree_median", "sofa_median", "ball_median"):
            self.assertGreater(r3[key], 3.0 * r2[key], key)                       # more than 1.6 EV up
            self.assertLess(abs(math.log2(r3[key] / probe[key])), 0.5, key)       # close to the probe
        self.assertLessEqual(r3["tree_median"], probe["tree_median"], "the crown stays a little darker")
        self.assertGreaterEqual(r3["tree_deep"], probe["tree_deep"])
        self.assertLess(r3["tree_deep"], 0.5 * r2["tree_deep"])
        self.assertGreater(r2["tree_deep"], 0.6, "the model reproduces the dark round-2 crown")

    def test_two_soft_light_combinations(self):
        v = check.soft_light_variants(tree_step=8)
        s1, s2, both = (v[k] for k in ("S1 evening front + raking 69 W", "S2 raking 69 W + warm return",
                                       "S1+S2 (chosen)"))
        self.assertGreater(s1["ball_median"], 3 * s2["ball_median"], "only the evening light opens the ball")
        self.assertGreater(both["sofa_median"], max(s1["sofa_median"], s2["sofa_median"]))
        self.assertLess(both["tree_deep"], s2["tree_deep"])
        self.assertGreater(both["warm_finish"], 0.5)
        self.assertGreater(both["warm_home"], 0.5)
        self.assertGreater(both["stone_rake"], 0.5, "raking light still leads on the stone")

    def test_frames_keep_shadows_without_clipping_or_hidden_lamps(self):
        for row in check.frame_audit(plan=check.CURRENT, stride=4):
            self.assertGreater(row["n"], 20, row["frame"])
            self.assertEqual(row["clipped"], 0.0, row["frame"])
            self.assertLess(row["brightest"], check.LIMIT_DESIGN)
            self.assertEqual(row["facing_lens"], [], row["frame"])
            self.assertEqual(row["paths_cut"], {}, row["frame"])
            if row["frame"] > check.CLOSEUP["hold"]:
                self.assertEqual(row["stages"], ["home"])

    def test_continuation_reflection_shows_the_city_and_one_point(self):
        audit = {r["frame"]: r for r in check.closeup_audit(frames=(342, 352, 432))}
        for f, row in audit.items():
            # Round 5: the only lamp image allowed is the narrow rim strip, never a panel.
            self.assertLessEqual(set(row["lamps"]), {"08_ball_rim"}, f"no lamp panel in the ball at {f}")
            for lamp in row["lamps"].values():
                self.assertLess(lamp["px"], 0.03 * math.pi * row["disc_px"] ** 2, f)
            self.assertGreater(row["window"], 0.05, "the window (city) stays in the reflection")
            self.assertLess(row["brightest"], check.AGX_WHITE_LOW)
        hero = tuple(CONT["hero"]["center"])
        for f in (342, 352, 432):
            (name, u, v), = check.key_highlight(f, plan="r3")
            self.assertEqual(name, "08_tree_key")
            cx, cy = check.project_px(f, hero)
            self.assertLess(math.hypot(u * check.WIDTH - cx, v * check.HEIGHT - cy), audit[f]["disc_px"])
            self.assertEqual(check.key_highlight(f), [], "round 5: no point lamp on the ball")
        size = check.highlight_size(432, plan="r3")
        self.assertLess(size["08_tree_key"], 6.0, "one local highlight, not a panel")

    def test_continuation_camera(self):
        x, y, z, shift = check.contract.pose(288)
        eye, forward, s, lens = check.closeup_fallback(288)
        self.assertEqual((eye, forward, s, lens), ((x, y, z), (0.0, 1.0, 0.0), shift, 32.0))
        eye, forward, s, lens = check.closeup_fallback(432)
        for a, b in zip(eye, (3.465, 1.842, 1.36)):
            self.assertAlmostEqual(a, b, places=9)
        self.assertAlmostEqual(lens, 51.0)
        self.assertAlmostEqual(s, 0.0)
        u, v = check.project_px(432, tuple(CONT["hero"]["center"]))
        self.assertAlmostEqual(u, check.WIDTH / 2, places=6)
        self.assertAlmostEqual(v, check.HEIGHT / 2, places=6)
        if check.EXTENSION is not None:
            for f in (289, 320, 342, 343, 352, 400, 432):
                eye, forward, s, lens, _ = check.EXTENSION.camera_at(f)
                ref = check.closeup_fallback(f)
                for a, b in zip(eye + forward, ref[0] + ref[1]):
                    self.assertAlmostEqual(a, b, places=6)
                self.assertAlmostEqual(lens, ref[3], places=6)
                self.assertAlmostEqual(s, ref[2], places=6)

    def test_plafond_and_relief(self):
        self.assertLess(check.plafond_luminance(), 0.5 * check.AGX_WHITE_LOW, "the diffuser glows, unclipped")
        self.assertGreater(check.plafond_luminance(), 0.5)
        self.assertGreater(check.plafond_luminance(plan="r2"), check.AGX_WHITE_LOW, "round 2 clipped it")
        self.assertLess(check.relief_hotspot(), 0.8 * check.relief_hotspot("r2"))

    def test_png_score_matches_known_regions(self):
        import tempfile
        w, h = check.WIDTH, check.HEIGHT
        rows = [[(40, 40, 40)] * w for _ in range(h)]
        x0, x1, y0, y1 = check.REGIONS_279["tree"]
        for y in range(y0, y1 + 1):
            for x in range(x0, x1 + 1):
                rows[y][x] = (5, 5, 5) if (x + y) % 4 else (90, 90, 90)          # 75 % below 12
        cx, cy, r = check.REGIONS_279["ball"]
        for y in range(cy - r, cy + r + 1):
            for x in range(cx - r, cx + r + 1):
                if (x - cx) ** 2 + (y - cy) ** 2 <= r * r:
                    rows[y][x] = (200, 150, 60)
        x0, x1, y0, y1 = check.REGIONS_279["sofa"]
        for y in range(y0, y1 + 1):
            for x in range(x0, x1 + 1):
                rows[y][x] = (127, 127, 127)
        rows[0][0] = (255, 255, 255)
        x0, x1, y0, y1 = check.REGIONS_279["tree"]
        tree = [check.grey(rows[y][x]) for y in range(y0, y1 + 1) for x in range(x0, x1 + 1)]
        expected = sum(g < 12 for g in tree) / len(tree)
        self.assertTrue(0.7 < expected < 0.75, "the ball overlaps the tree region, as in the review")
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "0279.png"
            write_png(path, rows)
            width, height, back = check.read_png(path)
            self.assertEqual((width, height), (w, h))
            self.assertEqual(back[cy][cx], (200, 150, 60))
            score = check.score_frame(path)
            self.assertAlmostEqual(score["tree_below_12"], expected, places=12)
            self.assertEqual(score["ball_median"], check.grey((200, 150, 60)))
            self.assertEqual(score["sofa_median"], 127)
            self.assertEqual(score["ball_clipped"], 0.0)
            self.assertAlmostEqual(score["frame_clipped"], 1 / (w * h))
            done = subprocess.run([sys.executable, str(UNIT / "lightcheck.py"), "--score", str(path)],
                                  capture_output=True, text=True, cwd=ROOT)
            self.assertEqual(done.returncode, 0, done.stderr)
            self.assertIn("tree_below_12", done.stdout)
            small = Path(tmp) / "small.png"
            write_png(small, [[(0, 0, 0)] * 4 for _ in range(3)])
            with self.assertRaises(ValueError):
                check.score_frame(small)
        self.assertEqual(check.grey((255, 255, 255)), 255)
        self.assertEqual(sorted(check.frame_regions(432)), ["ball"])

    def test_render_commands_fix_seed_and_size(self):
        cmds = check.render_commands()
        self.assertTrue(any("--units 5 6 7 8 9" in c and "--width 960" in c and "--closeup" not in c for c in cmds))
        self.assertTrue(any("--closeup --frames 342 352 432" in c for c in cmds))
        self.assertTrue(all("seed = 1729" in c for c in cmds if c.startswith("blender") and ".blend " in c))
        self.assertEqual(SPEC.get("seed"), 1729)


# ---------------------------------------------------------------- round 5

glint = _load("glint_08_test", UNIT / "glint.py")


class Round5Tests(unittest.TestCase):
    """Close-up of the gold ball: lamp images by the law of reflection (glint.py)."""

    def test_round3_key_image_falls_on_the_relief(self):
        # The reproducible defect: in the round-3 plan the crown key is seen by mirror rays
        # and its image lies in the upper third of the body in every frame, inside the
        # central 55 % at 342-352.
        bad = {(n, f): (share, core, upper) for n, f, share, core, upper in
               glint.relief_violations(check.PLANS["r3"]("home", SPEC))}
        self.assertEqual({n for n, _ in bad}, {"08_tree_key"})
        self.assertEqual(sorted(f for _, f in bad), list(glint.FRAMES))
        for f in (342, 343, 352):
            self.assertGreater(bad[("08_tree_key", f)][1], 0.0, f"core of the disc at {f}")
        self.assertGreaterEqual(bad[("08_tree_key", 432)][0], 1.0)

    def test_no_lamp_image_in_the_relief_zone(self):
        items = light.plan("home", SPEC)
        self.assertEqual(glint.relief_violations(items), [])
        key = {i["name"]: i for i in items}["08_tree_key"]
        self.assertFalse(key["visible_glossy"], "the key lights the crown only")
        self.assertTrue(key["visible_diffuse"])
        # Turning the key's mirror rays back on brings the defect back: the check is live.
        again = [dict(i, visible_glossy=True) if i["name"] == "08_tree_key" else i for i in items]
        self.assertTrue(glint.relief_violations(again, frames=(432,)))

    def test_light_aimed_at_the_centre_is_detected(self):
        for xn, yn in ((0.0, 0.0), (0.0, 0.25), (-0.3, 0.1), (0.2, 0.45)):
            lamp = glint.aimed_lamp(xn, yn)
            found = glint.relief_violations([lamp], frames=(384, 432))
            self.assertEqual(len(found), 2, (xn, yn))
            for name, frame, share, core, upper in found:
                self.assertGreater(share, 0.9, (xn, yn, frame))
        # The same lamp on the rim band (below the upper third) passes.
        lamp = glint.aimed_lamp(-0.92, -0.2, size=0.02)
        self.assertEqual(glint.relief_violations([lamp], frames=(432,)), [])

    def test_rim_glint_runs_along_the_outer_rim(self):
        rim = {i["name"]: i for i in light.plan("home", SPEC)}["08_ball_rim"]
        for f in glint.FRAMES:
            fp = glint.footprint(f, rim)
            self.assertGreater(fp["lit"], 0.0, f)
            self.assertEqual(fp["protected"], 0.0, f)
            self.assertGreater(fp["in_band"], 0.95, f)
            self.assertEqual(fp["blocked"], 0.0, f)
            self.assertGreater(fp["centroid"][2], glint.BAND[0], f)
        full = glint.footprint(432, rim)
        self.assertTrue(45.0 <= full["arc_deg"] <= 80.0, full["arc_deg"])
        self.assertLessEqual(full["width_rho"], glint.TARGET_WIDTH)
        self.assertTrue(150.0 < full["centroid"][3] < 250.0, "left rim, away from the crown")
        disc = glint.Disc(432)
        self.assertLess(abs(full["centroid_px"][0] - disc.centre_px[0]) - 0.8 * disc.radius_px, 0.2 * disc.radius_px)

    def test_mirror_only_lamp_lights_nothing(self):
        rim = {i["name"]: i for i in light.plan("home", SPEC)}["08_ball_rim"]
        self.assertEqual((rim["visible_diffuse"], rim["visible_glossy"], rim["visible_transmission"]),
                         (False, True, False))
        self.assertNotIn("08_ball_rim", [i["name"] for i in check.matte_items(check.CURRENT, "home")])
        before = check.estimate("home", "r3")
        after = check.estimate("home", check.CURRENT)
        self.assertEqual([r[3] for r in before], [r[3] for r in after], "matte light unchanged by the strip")
        report, bpy, collection = run_build("home")
        obj = next(o for o in collection.linked if o.name == "08_ball_rim")
        self.assertFalse(obj.visible_camera or obj.visible_diffuse or obj.visible_volume_scatter or
                         obj.visible_transmission)
        self.assertTrue(obj.visible_glossy and obj.data.use_shadow)
        self.assertEqual(obj.lightgroup, "08_mirror")

    def test_three_candidates_one_error_function(self):
        ranked = glint.optimise()
        self.assertEqual([r["name"] for r in ranked][0], "A left rim")
        self.assertEqual(len(ranked), 3)
        self.assertLess(ranked[0]["error"], 0.1)
        self.assertGreater(ranked[1]["error"], 10 * ranked[0]["error"] + 0.5)
        crown = next(r for r in ranked if r["name"] == "C right rim")
        self.assertGreater(crown["parts"]["missing"] + crown["parts"]["blocked"], 10.0, "behind the crown")
        # The built strip is candidate A (rounded to the millimetre).
        rim = {i["name"]: i for i in light.plan("home", SPEC)}["08_ball_rim"]
        best = ranked[0]["item"]
        self.assertLess(math.dist(rim["location"], best["location"]), 0.002)
        self.assertLess(math.dist(rim["direction"], best["direction"]), 0.002)
        self.assertAlmostEqual(math.degrees(rim["spread"]), math.degrees(best["spread"]), delta=0.2)
        self.assertLess(glint.error(rim), 0.1)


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
                self.assertEqual(obj.visible_diffuse, item["visible_diffuse"])
                self.assertEqual(obj.visible_volume_scatter, item["visible_diffuse"])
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
