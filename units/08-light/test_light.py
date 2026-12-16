"""Isolated tests for unit 08 (standard library only, no Blender).

    python units/08-light/test_light.py

The fake bpy below only accepts the attributes build() is expected to write, so a
typo or an attempt to touch the camera, world or exposure fails loudly. It checks
the code paths, not Blender itself: the real API and the render stay local checks.
"""
import ast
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
        object.__setattr__(self, "world", Forbidden("world"))
        object.__setattr__(self, "camera", Forbidden("camera"))
        object.__setattr__(self, "view_settings", Forbidden("view_settings"))
        object.__setattr__(self, "render", Forbidden("render"))

    def __setattr__(self, key, value):
        raise AssertionError(f"unit 08 must not change scene.{key}")


def fake_bpy(modern=True):
    common = dict(energy=10.0, color=(1.0, 1.0, 1.0), use_shadow=True)
    kinds = {
        "AREA": dict(common, shape="SQUARE", size=0.25, size_y=0.25, **({"spread": math.pi} if modern else {})),
        "SPOT": dict(common, spot_size=math.radians(45), spot_blend=0.15, shadow_soft_size=0.25),
    }
    obj_attrs = dict(name="", location=(0.0, 0.0, 0.0), rotation_mode="XYZ",
                     rotation_quaternion=(1.0, 0.0, 0.0, 0.0))
    if modern:
        obj_attrs.update(visible_camera=True, visible_transmission=True, visible_diffuse=True,
                         visible_glossy=True, lightgroup="")

    class FakeLight(Strict):
        pass

    class FakeObject(Strict):
        ALLOWED = obj_attrs

        def __setitem__(self, key, value):
            self._values.setdefault("props", {})[key] = value

        def __getitem__(self, key):
            return self._values["props"][key]

        def keyframe_insert(self, *args, **kwargs):
            raise AssertionError("lights are static; no keys expected")

    class Lights:
        def __init__(self):
            self.made = []

        def new(self, name, type):
            assert type in kinds, type
            data = type_light(type)
            data._values["name"] = name
            self.made.append(data)
            return data

    def type_light(kind):
        cls = type("Fake%sLight" % kind.title(), (FakeLight,), {"ALLOWED": dict(kinds[kind], name="")})
        return cls(type=kind)

    class Objects:
        def __init__(self):
            self.made = []

        def new(self, name, data):
            obj = FakeObject(name=name, data=data)
            self.made.append(obj)
            return obj

    class Data:
        lights = Lights()
        objects = Objects()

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


def run_build(stage, modern=True):
    bpy = fake_bpy(modern)
    collection = FakeCollection()
    ctx = dict(bpy=bpy, scene=FakeScene(), stage=stage, spec=SPEC, materials={},
               collection=collection, lots=SPEC["example_lots"], root=ROOT)
    return light.build(ctx), bpy, collection


# ---------------------------------------------------------------- helpers

def emitter_points(item):
    if item["type"] == "SPOT":
        return [item["location"]]
    x, y, _ = light.axes(item["direction"])
    sx, sy = item["size"]
    c = item["location"]
    return [tuple(c[i] + u * sx / 2 * x[i] + v * sy / 2 * y[i] for i in range(3))
            for u in (-1, 0, 1) for v in (-1, 0, 1)]


def cone_directions(item, steps=24):
    """Directions on the edge and inside the emission cone of a light."""
    axis = item["direction"]
    half = item["spread"] / 2 if item["type"] == "AREA" else item["spot_size"] / 2
    half = min(half, math.pi / 2 - 1e-6)
    ex, ey, _ = light.axes(axis)
    out = [axis]
    for k in range(1, 5):
        a = half * k / 4
        for j in range(steps):
            phi = 2 * math.pi * j / steps
            out.append(tuple(math.cos(a) * axis[i] + math.sin(a) * (math.cos(phi) * ex[i] + math.sin(phi) * ey[i])
                             for i in range(3)))
    return out


def luminance_at(stage, p, n, albedo):
    rows = check.estimate(stage, samples=[("probe", p, n)], card=albedo)
    return light.luminance(rows[0][3])


# ---------------------------------------------------------------- tests

class PlanTests(unittest.TestCase):
    def test_deterministic_and_prefixed(self):
        for stage in STATES:
            a, b = light.plan(stage, SPEC), light.plan(stage, SPEC)
            self.assertEqual(a, b)
            names = [i["name"] for i in a]
            self.assertEqual(len(names), len(set(names)))
            self.assertTrue(all(n.startswith("08_") for n in names), names)
            self.assertTrue(all(i["type"] in ("AREA", "SPOT") for i in a))

    def test_unknown_stage_is_rejected(self):
        with self.assertRaises(ValueError):
            light.plan("dusk", SPEC)

    def test_stage_policy(self):
        by_stage = {s: {i["name"]: i for i in light.plan(s, SPEC)} for s in STATES}
        fill = by_stage["shell"]["08_fill_terrace"]
        for stage in STATES:
            self.assertEqual(by_stage[stage]["08_fill_terrace"], fill, "fill must not change between stages")
        for stage in ("shell", "drawing"):
            self.assertEqual(list(by_stage[stage]), ["08_fill_terrace"])
            self.assertTrue(all(i["kelvin"] >= 6500 for i in by_stage[stage].values()))
        lo, hi = light.WARM_KELVIN
        for stage in ("finish", "home"):
            warm = [i for i in by_stage[stage].values() if i["name"] != "08_fill_terrace"]
            self.assertTrue(warm)
            for item in warm:
                self.assertTrue(lo <= item["kelvin"] <= hi, item["name"])
        self.assertEqual(by_stage["finish"]["08_cove_niche"], by_stage["home"]["08_cove_niche"])
        self.assertEqual(by_stage["finish"]["08_spot_veneer"], by_stage["home"]["08_spot_veneer"])
        self.assertNotIn("08_spot_table", by_stage["finish"])
        self.assertIn("08_spot_table", by_stage["home"])

    def test_sources_inside_room_and_cove_inside_niche(self):
        ceil_y, ceil_z = light.CEILING_LINE
        for stage in STATES:
            for item in light.plan(stage, SPEC):
                for p in emitter_points(item):
                    for axis, (lo, hi) in zip(p, (ROOM["x"], ROOM["y"], ROOM["z"])):
                        self.assertTrue(lo < axis < hi, (item["name"], p))
                    if item["name"] == "08_cove_niche":
                        self.assertTrue(ceil_y + 0.005 < p[1] < ROOM["y"][1] - 0.05, p)
                        self.assertTrue(ceil_z < p[2] < ROOM["z"][1] - 0.05, p)
                    else:
                        self.assertLess(p[2], ceil_z, item["name"])
                self.assertGreaterEqual(min(item["energy"], *item["color"]), 0.0)

    def test_fill_spans_the_glazing_and_table_spot_matches_task_06(self):
        fill = light.plan("shell", SPEC)[0]
        edges = SPEC["panes"]["edges"]
        self.assertAlmostEqual(fill["size"][0], edges[-1] - edges[0] - 2 * light.FILL["inset"])
        table = {i["name"]: i for i in light.plan("home", SPEC)}["08_spot_table"]
        self.assertEqual(table["location"][:2], light.TABLE_XY)

    def test_every_source_points_into_the_room(self):
        for stage in STATES:
            for item in light.plan(stage, SPEC):
                self.assertGreaterEqual(item["direction"][1], 0.0, item["name"])
                origin = item["location"]
                for d in cone_directions(item):
                    if d[1] >= 0:
                        continue
                    t_glass = (origin[1] - 0.05) / -d[1]
                    z_glass = origin[2] + d[2] * t_glass
                    self.assertFalse(ROOM["z"][0] < z_glass < ROOM["z"][1],
                                     f"{item['name']} lights the glazing along {d}")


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
        lum = [light.luminance(light.kelvin_rgb(k)) for k in (2400, 2700, 3000, 4000)]
        self.assertEqual(lum, sorted(lum))


class OrientationTests(unittest.TestCase):
    def test_quaternion_aims_minus_z_and_keeps_x_along_the_facade(self):
        for stage in STATES:
            for item in light.plan(stage, SPEC):
                q = item["quaternion"]
                self.assertAlmostEqual(sum(c * c for c in q), 1.0, places=6)
                aim = light.rotate(q, (0.0, 0.0, -1.0))
                for a, b in zip(aim, item["direction"]):
                    self.assertAlmostEqual(a, b, places=6)
                if item["type"] == "AREA":
                    for a, b in zip(light.rotate(q, (1.0, 0.0, 0.0)), (1.0, 0.0, 0.0)):
                        self.assertAlmostEqual(a, b, places=6)


class EmitterTests(unittest.TestCase):
    def test_no_emitter_can_reach_the_lens(self):
        for stage in STATES:
            for item in light.plan(stage, SPEC):
                vis = check.emitter_visibility(item)
                self.assertEqual(vis["unobstructed"], 0, (item["name"], vis))
                self.assertEqual(vis["cover"], 0.0, item["name"])

    def test_cove_is_hidden_by_the_ceiling_line(self):
        cove = {i["name"]: i for i in light.plan("finish", SPEC)}["08_cove_niche"]
        vis = check.emitter_visibility(cove)
        self.assertEqual(vis["in_frame"], len(check.FRAMES))
        self.assertEqual(vis["in_sight"], 0)

    def test_projection_matches_contract(self):
        for f in (1, 100, 200, 288):
            for edge in SPEC["panes"]["edges"]:
                u, _ = check.project(f, (edge, 0.0, 1.4))
                self.assertAlmostEqual(u, check.contract.screen_x(f, edge), places=9)


class HarnessTests(unittest.TestCase):
    def test_proof_scene_is_read_without_running_it(self):
        harness = check.read_harness()
        self.assertEqual(harness["source"], "core/proof.py")
        self.assertEqual(set(harness["exposure"]), set(STATES))
        self.assertTrue(set(SPEC["materials"]) <= set(harness["palette"]))
        self.assertTrue(str(harness["look"]).startswith("AgX"))
        self.assertNotIn("proof", "".join(sys.modules), "proof.py must not be imported")

    def test_missing_proof_scene_falls_back(self):
        harness = check.read_harness(UNIT / "missing-proof.py")
        self.assertTrue(harness["source"].startswith("fallback"))
        self.assertEqual(set(harness["exposure"]), set(STATES))

    def test_mean_reflectance_is_plausible(self):
        for palette in ("harness", "light"):
            for stage in STATES:
                self.assertTrue(0.08 < check.rho_avg(stage, palette) < 0.6, (palette, stage))


class ExposureTests(unittest.TestCase):
    def test_no_channel_reaches_agx_white(self):
        for stage in STATES:
            exposure = check.EXPOSURE[stage]
            for palette in ("harness", "light"):
                self.assertLessEqual(check.max_channel(stage, exposure, palette=palette),
                                     check.LIMIT_DESIGN, (stage, palette))
                self.assertLess(check.max_channel(stage, exposure, norm="physical", palette=palette),
                                check.AGX_WHITE_LOW, (stage, palette))
            # A single exposure of 0 with light finishes keeps a stop below AgX white,
            # and even a white card does not reach it.
            self.assertLess(check.max_channel(stage, 0.0, norm="physical", palette="light"),
                            check.AGX_WHITE / 2, stage)
            self.assertLess(check.max_channel(stage, 0.0, norm="physical", card=check.WHITE_CARD,
                                              palette="light"), check.AGX_WHITE, stage)

    def test_stage_balance_and_temperature(self):
        for stage in STATES:
            st = check.stats(check.estimate(stage), exposure=check.EXPOSURE[stage])
            self.assertTrue(0.015 <= st["mean"] <= 0.12, (stage, st))
        for stage in ("shell", "drawing"):
            self.assertEqual(check.warm_share(stage), 0.0, stage)
            self.assertLess(check.stats(check.estimate(stage))["red_blue"], 1.0, stage)
        for stage in ("finish", "home"):
            self.assertGreater(check.warm_share(stage), 0.5, stage)
            self.assertGreater(check.stats(check.estimate(stage))["red_blue"], 1.5, stage)
            self.assertGreater(check.stats(check.estimate(stage, palette="light"), "far wall")["red_blue"],
                               1.0, stage)

    def test_cove_wash_reads_from_the_niche_without_a_hot_line(self):
        stone = check.ALBEDO["harness"]["finish"]["far wall"]
        n = (0.0, -1.0, 0.0)
        top = [luminance_at("finish", (-2.0, 5.6, z), n, stone) for z in (2.95, 2.96, 2.97)]
        band = [luminance_at("finish", (-2.0, 5.6, z), n, stone) for z in (2.92, 2.88, 2.85, 2.80, 2.70)]
        mid = luminance_at("finish", (-2.0, 5.6, 1.6), n, stone)
        self.assertLessEqual(max(top), max(band))
        self.assertGreater(max(band), 2 * mid)

    def test_veneer_spot_and_table_pool_read_locally(self):
        oak = check.ALBEDO["harness"]["finish"]["veneer"]
        n = (0.0, -1.0, 0.0)
        spot = max(luminance_at("finish", (1.5, 5.6, z), n, oak) for z in (1.4, 1.6, 1.8))
        aside = luminance_at("finish", (-0.4, 5.6, 1.6), n, oak)
        self.assertGreater(spot, 2 * aside)
        home = check.estimate("home")
        table = check.stats(home, "table")
        floor = check.stats(home, "floor")
        self.assertIsNotNone(table, "table top must be visible through the home pane")
        self.assertGreater(table["mean"], 2 * floor["mean"])


class BuildTests(unittest.TestCase):
    def test_build_creates_only_planned_lights(self):
        for stage in STATES:
            report, bpy, collection = run_build(stage)
            planned = light.plan(stage, SPEC)
            self.assertEqual(report["objects"], [i["name"] for i in planned])
            self.assertEqual(report["skipped"], [])
            self.assertEqual(len(bpy.data.objects.made), len(planned))
            self.assertEqual(collection.linked, bpy.data.objects.made)
            for obj, item in zip(collection.linked, planned):
                data = obj.data
                self.assertEqual(data.type, item["type"])
                self.assertEqual(data.energy, item["energy"])
                self.assertEqual(tuple(data.color), item["color"])
                self.assertFalse(obj.visible_camera)
                self.assertFalse(obj.visible_transmission)
                self.assertTrue(obj.visible_diffuse and obj.visible_glossy)
                self.assertEqual(obj.rotation_mode, "QUATERNION")
                self.assertEqual(obj.rotation_quaternion, item["quaternion"])
                self.assertEqual(obj.location, item["location"])
                self.assertEqual(obj.lightgroup, item["group"])
                self.assertEqual(obj["08_kelvin"], item["kelvin"])
                if item["type"] == "AREA":
                    self.assertEqual((data.shape, data.size, data.size_y, data.spread),
                                     ("RECTANGLE", *item["size"], item["spread"]))
                else:
                    self.assertEqual((data.spot_size, data.spot_blend, data.shadow_soft_size),
                                     (item["spot_size"], item["spot_blend"], item["radius"]))

    def test_build_tolerates_missing_optional_api(self):
        report, _, collection = run_build("home", modern=False)
        self.assertEqual(len(collection.linked), 4)
        for attr in ("spread", "visible_camera", "visible_transmission", "lightgroup"):
            self.assertIn(attr, report["skipped"])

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
