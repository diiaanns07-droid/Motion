"""Round 5 checks of unit 02 optics: python units/02-facade/test_optics.py (stdlib, no Blender).

Everything here is computed analytically or by tracing rays through the layers that
facade_parts() and build(ctx) produce; nothing is rendered.
"""
import copy
import math
import sys
import unittest
from pathlib import Path

sys.dont_write_bytecode = True
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import optics as O  # noqa: E402
import qa  # noqa: E402

BUILD = qa.load_build()
SPEC = qa.SPEC
ANGLES = (0, 35, 65, 80)
METRICS = {}


def bay_stack(parts, x=1.2, z=1.43):
    return O.layers(parts, x, z)


def refracting_glass(transmission=1.0, linked=False, kind="BSDF_PRINCIPLED"):
    """A glass material as core/proof.py makes it: Principled BSDF with transmission."""
    mat = qa.FakeBpy().data.materials.new("Glass")
    mat.use_nodes = True
    node = mat.node_tree.nodes[0]
    node.type = kind
    socket = node.inputs["Transmission Weight"]
    socket.default_value = transmission
    socket.is_linked = linked
    return mat


class Tagged(dict):
    """A material with custom properties only (unit 07 could tag its glass)."""
    name = "glass"


def built_parts(made):
    """Glass parts back from the built objects (mesh vertices plus object location)."""
    parts = []
    for obj in made:
        if obj["role"] != "glass":
            continue
        loc = obj.location
        verts = [tuple(a + b for a, b in zip(v, loc)) for v in obj.data.verts]
        parts.append({"name": obj.name, "role": "glass", "verts": verts, "faces": obj.data.faces,
                      "closed": len(obj.data.faces) > 1})
    return parts


def run_build(glass_material, stage="home", **kw):
    mats = {name: type("Material", (), {"name": name})() for name in SPEC["materials"]}
    mats["glass"] = glass_material
    ctx = dict(bpy=qa.FakeBpy(), scene=qa.Untouchable(), collection=qa.FakeCollection(), stage=stage,
               spec=SPEC, materials=mats, lots=SPEC.get("example_lots", []), root=qa.ROOT)
    return BUILD.build(ctx, **kw)


class Physics(unittest.TestCase):
    def test_normal_incidence_matches_the_ior(self):
        r = ((O.IOR - 1) / (O.IOR + 1)) ** 2
        self.assertAlmostEqual(O.reflectance(0.0), r, places=15)
        self.assertAlmostEqual(O.normal_reflectance(), 0.0425800, places=7)
        p = O.pane(0.0, tint=1.0)
        self.assertAlmostEqual(p["R"], 2 * r / (1 + r), places=14)
        unit = O.glazing(0.0, tint=1.0)
        rp = 2 * r / (1 + r)
        self.assertAlmostEqual(unit["R"], 2 * rp / (1 + rp), places=14)    # two equal panes: 2R/(1+R)
        self.assertAlmostEqual(unit["R"] + unit["T"], 1.0, places=14)
        for mode, model in (("optical", "panel"), ("film", "interface"), ("section", "interface")):
            got = O.trace_mean(0.0, bay_stack(BUILD.facade_parts(SPEC, mode)), model, tint=1.0)
            self.assertAlmostEqual(got["R"], unit["R"], places=12, msg=mode)
            self.assertAlmostEqual(got["T"], unit["T"], places=12, msg=mode)
        METRICS["normal incidence, n = %.2f" % O.IOR] = "interface %.5f, pane %.5f, unit %.5f (all modes agree to 1e-12)" % (
            r, rp, unit["R"])

    def test_snell_both_ways_and_total_reflection(self):
        for deg in ANGLES[1:]:
            t = deg * O.DEG
            tt = O.snell(t)
            self.assertAlmostEqual(math.sin(t), O.IOR * math.sin(tt), places=14)
            d = (math.sin(t), math.cos(t))
            v = O.refract(d, (0.0, -1.0), 1 / O.IOR)
            self.assertAlmostEqual(v[0], math.sin(tt), places=14)
            back = O.refract(v, (0.0, -1.0), O.IOR)
            self.assertAlmostEqual(back[0], d[0], places=14)
        crit = math.asin(1 / O.IOR)
        self.assertIsNotNone(O.snell(crit - 1e-6, O.IOR, 1.0))
        self.assertIsNone(O.snell(crit + 1e-6, O.IOR, 1.0))
        self.assertIsNone(O.refract((math.sin(crit + 0.01), math.cos(crit + 0.01)), (0.0, -1.0), O.IOR))
        self.assertEqual(O.fresnel(math.cos(crit + 0.01), O.IOR, 1.0), (1.0, 1.0))

    def test_fresnel_oblique_against_the_angle_forms(self):
        for deg in ANGLES[1:]:
            t = deg * O.DEG
            tt = O.snell(t)
            rs, rp = O.fresnel(math.cos(t))
            self.assertAlmostEqual(rs, math.sin(t - tt) ** 2 / math.sin(t + tt) ** 2, places=13)
            self.assertAlmostEqual(rp, math.tan(t - tt) ** 2 / math.tan(t + tt) ** 2, places=13)
        self.assertAlmostEqual(O.fresnel(math.cos(math.atan(O.IOR)))[1], 0.0, places=15)    # Brewster

    def test_energy_is_kept_and_absorption_counted_once(self):
        rows = []
        for mode in BUILD.GLASS_MODES:
            stack = bay_stack(BUILD.facade_parts(SPEC, mode))
            for model in O.MODELS:
                for deg in ANGLES:
                    for room in (False, True):
                        got = O.trace_mean(deg * O.DEG, stack, model, from_room=room)
                        total = got["R"] + got["T"] + got["A"] + got["lost"]
                        self.assertAlmostEqual(total, 1.0, places=12)
                        self.assertLess(got["lost"], 1e-12)
                        self.assertGreaterEqual(min(got["R"], got["T"], got["A"]), 0.0)
                        rows.append((mode, model, deg, room, got))
        for mode, model, deg, room, got in rows:
            exact = O.glazing(deg * O.DEG)
            matched = BUILD.GLASS_FOR[model] == mode or (mode == "section" and model == "interface")
            ratio = got["A"] / exact["A"]
            if matched and not room or matched and model == "panel":
                self.assertTrue(0.35 < ratio < 1.1, (mode, model, deg, ratio))     # one pass per pane
            if mode != "optical" and model == "panel":
                self.assertGreater(got["A"] / O.panel_glazing(deg * O.DEG)["A"], 1.85)    # counted twice
        a = {(m, k): g for m, k, d, r, g in rows if d == 0 and not r}
        METRICS["absorbed at 0 deg (reference %.4f)" % O.glazing(0)["A"]] = (
            "optical+panel %.4f, film+interface %.4f, film+panel %.4f (twice)" % (
                a["optical", "panel"]["A"], a["film", "interface"]["A"], a["film", "panel"]["A"]))

    def test_total_transmission_of_the_paired_interfaces(self):
        stack = bay_stack(BUILD.facade_parts(SPEC, "film"))
        for deg in ANGLES:
            t = deg * O.DEG
            ref = O.glazing(t, tint=1.0)
            got = O.trace_mean(t, stack, "interface", tint=1.0)
            self.assertAlmostEqual(got["T"], ref["T"], places=9)
            self.assertAlmostEqual(got["R"], ref["R"], places=9)
            self.assertAlmostEqual(got["angle"], t, places=10)
            ref, got = O.glazing(t), O.trace_mean(t, stack, "interface")
            self.assertLess(abs(got["T"] - ref["T"]), 0.016)
            self.assertLess(abs(got["R"] - ref["R"]), 0.021)

    def test_second_reflection_offsets_from_the_traced_exits(self):
        section = bay_stack(BUILD.facade_parts(SPEC, "section"))
        optical = bay_stack(BUILD.facade_parts(SPEC, "optical"))
        for deg in ANGLES[1:]:
            t = deg * O.DEG
            ref = O.ghosts(t)
            got = O.trace(t, section, "interface", pol="s", tint=O.TINT)["exits"]
            street = sorted((x for side, ang, x, w in got if side == "street"))
            offsets = [(x - street[0]) * math.cos(t) for x in street]
            self.assertEqual(len(offsets), 4)
            for (want, _), have in zip(ref, offsets):
                self.assertAlmostEqual(have, want, places=12)
            got = O.trace(t, optical, "panel")["exits"]
            street = sorted(x for side, ang, x, w in got if side == "street")
            self.assertAlmostEqual((street[1] - street[0]) * math.cos(t), O.panel_ghosts(t)[1][0], places=12)
        g = O.ghosts(35 * O.DEG)
        METRICS["second reflections at 35 deg, mm"] = "unit %s, planes %.1f" % (
            "/".join("%.1f" % (o * 1000) for o, s in g[1:]), O.panel_ghosts(35 * O.DEG)[1][0] * 1000)

    def test_the_round_4_planes_bend_and_trap_an_interface_shader(self):
        """The defect: an interface shader on two street-facing open planes."""
        stack = bay_stack(BUILD.facade_parts(SPEC, "optical"))
        t = 35 * O.DEG
        street = O.trace_mean(t, stack, "interface")
        room = O.trace_mean(t, stack, "interface", from_room=True)
        self.assertAlmostEqual(math.sin(street["angle"]), math.sin(t) / O.IOR ** 2, places=12)
        self.assertGreater(room["tir"], 0.95)
        self.assertLess(room["T"], 1e-9)
        crit = math.asin(1 / O.IOR ** 2)
        self.assertGreater(O.trace_mean(crit - 0.01, stack, "interface", from_room=True)["T"], 0.05)
        self.assertLess(O.trace_mean(crit + 0.001, stack, "interface", from_room=True)["T"], 1e-9)
        film = bay_stack(BUILD.facade_parts(SPEC, "film"))
        self.assertAlmostEqual(O.trace_mean(t, film, "interface")["angle"], t, places=10)
        self.assertEqual(O.trace_mean(t, film, "interface", from_room=True)["tir"], 0.0)
        METRICS["interface shader, 35 deg"] = (
            "round 4 planes: leaves at %.1f deg, from the room T %.3f (mirror beyond %.1f deg); film: 35.0 deg, T %.3f"
            % (street["angle"] / O.DEG, room["T"], crit / O.DEG,
               O.trace_mean(t, film, "interface", from_room=True)["T"]))


class Layers(unittest.TestCase):
    def test_every_mode_is_sound_for_its_shader(self):
        for mode, model in (("optical", "panel"), ("film", "interface"), ("section", "interface")):
            self.assertEqual(O.check_layers(BUILD.facade_parts(SPEC, mode), model), [], mode)

    def test_mismatched_shader_is_caught(self):
        a = O.check_layers(BUILD.facade_parts(SPEC, "optical"), "interface")
        self.assertTrue(a and all("without its pair" in p for p in a))
        b = O.check_layers(BUILD.facade_parts(SPEC, "film"), "panel")
        self.assertTrue(b and all("counted 2 times" in p for p in b))

    def test_injected_orientation_errors_are_caught(self):
        for mode in ("optical", "film"):
            parts = copy.deepcopy(BUILD.facade_parts(SPEC, mode))
            pane = next(p for p in parts if p["role"] == "glass")
            pane["faces"][0] = tuple(reversed(pane["faces"][0]))
            found = O.check_layers(parts)
            self.assertTrue(any("flipped normal" in p for p in found), (mode, found))
        parts = copy.deepcopy(BUILD.facade_parts(SPEC, "film"))
        pane = next(p for p in parts if p["role"] == "glass")
        pane["faces"] = [tuple(reversed(f)) for f in pane["faces"]]
        self.assertTrue(any("inward normals" in p for p in O.check_layers(parts)))

    def test_injected_third_layer_is_caught(self):
        for mode, y in (("optical", 0.0), ("optical", -0.012), ("film", 0.0)):
            parts = copy.deepcopy(BUILD.facade_parts(SPEC, mode))
            pane = next(p for p in parts if p["role"] == "glass")
            extra = copy.deepcopy(pane)
            extra["name"] = pane["name"].replace("_glass_out", "_glass_mid")
            dy = y - sum(v[1] for v in pane["verts"]) / len(pane["verts"])
            extra["verts"] = [(a, b + dy, c) for a, b, c in pane["verts"]]
            parts.append(extra)
            found = O.check_layers(parts, "panel" if mode == "optical" else "interface")
            self.assertTrue(any("expected out and in" in p for p in found), (mode, y, found))
            if y == -0.012:
                self.assertTrue(any("coincident" in p for p in found), found)

    def test_no_glass_face_is_shared(self):
        for mode in BUILD.GLASS_MODES:
            self.assertFalse([p for p in O.check_layers(BUILD.facade_parts(SPEC, mode)) if "coincident" in p])


class BuildFollowsTheShader(unittest.TestCase):
    def test_glass_model(self):
        self.assertEqual(BUILD.glass_model(type("Material", (), {"name": "glass"})()), "panel")
        self.assertEqual(BUILD.glass_model(refracting_glass()), "interface")
        self.assertEqual(BUILD.glass_model(refracting_glass(0.0)), "panel")
        self.assertEqual(BUILD.glass_model(refracting_glass(0.0, linked=True)), "interface")
        self.assertEqual(BUILD.glass_model(refracting_glass(0.0, kind="BSDF_GLASS")), "interface")
        self.assertEqual(BUILD.glass_model(refracting_glass(0.0, kind="BSDF_TRANSPARENT")), "panel")
        self.assertEqual(BUILD.glass_model(Tagged(motion_glass="interface")), "interface")
        self.assertEqual(BUILD.glass_model(Tagged(motion_glass="panel")), "panel")
        self.assertEqual(BUILD.glass_model(Tagged(motion_glass="other")), "panel")
        off = refracting_glass()
        off.node_tree, off._default = None, "empty"
        self.assertEqual(BUILD.glass_model(off), "panel")

    def test_refracting_glass_gets_paired_interfaces(self):
        """Fails without the round 5 fix: build(ctx) used to give every shader the open planes."""
        made = run_build(refracting_glass())
        parts = built_parts(made)
        self.assertTrue(parts and all(len(p["faces"]) == 6 for p in parts))
        self.assertEqual({o["glass"] for o in made if o["role"] == "glass"}, {"film"})
        self.assertEqual(O.check_layers(parts, "interface"), [])
        t = 35 * O.DEG
        street = O.trace_mean(t, bay_stack(parts), "interface")
        room = O.trace_mean(t, bay_stack(parts), "interface", from_room=True)
        self.assertAlmostEqual(street["angle"], t, places=10)
        self.assertEqual(room["tir"], 0.0)
        self.assertAlmostEqual(room["T"], street["T"], places=12)
        self.assertGreater(room["T"], 0.79)
        # The same material on the round 4 geometry shows the defect this test exists for.
        old = built_parts(run_build(refracting_glass(), glass="optical"))
        self.assertLess(O.trace_mean(t, bay_stack(old), "interface", from_room=True)["T"], 1e-9)

    def test_panel_glass_keeps_the_round_4_planes(self):
        made = run_build(type("Material", (), {"name": "glass"})())
        parts = built_parts(made)
        self.assertTrue(parts and all(len(p["faces"]) == 1 for p in parts))
        self.assertEqual(O.check_layers(parts, "panel"), [])
        ref = [p for p in BUILD.facade_parts(SPEC, "optical") if p["role"] == "glass"]
        for a, b in zip(sorted(parts, key=lambda p: p["name"]), sorted(ref, key=lambda p: p["name"])):
            self.assertTrue(all(math.dist(u, v) < 1e-12 for u, v in zip(a["verts"], b["verts"])))

    def test_same_layers_in_every_stage_and_on_repeat(self):
        first = None
        for stage in SPEC["panes"]["states"] + ["home"]:
            parts = built_parts(run_build(refracting_glass(), stage=stage))
            snap = sorted((p["name"], tuple(p["verts"]), tuple(p["faces"])) for p in parts)
            first = first or snap
            self.assertEqual(snap, first)


def clip_state(frame, parts, width=960, grid=9):
    """Glass surfaces in front of the close-up near clip, per part: 'all', 'none' or 'cut'."""
    eye, fw, right, up, shift, lens = qa.closeup_basis(frame)
    out = {}
    for part in parts:
        ys = sorted({round(v[1], 9) for v in part["verts"]})
        seen = []
        for y in ys:
            for i in range(grid):
                for j in range(grid):
                    u, v = i / (grid - 1), j / (grid - 1)
                    o, d = qa.closeup_ray(frame, u, v)
                    if abs(d[1]) < 1e-12:
                        continue
                    t = (y - o[1]) / d[1]
                    depth = t * sum(a * b for a, b in zip(d, fw))
                    if t > 0:
                        seen.append(depth > qa.CLOSEUP_CLIP)
        out[part["name"]] = "all" if seen and all(seen) else "none" if not any(seen) else "cut"
    return out


class CloseupClip(unittest.TestCase):
    """The close-up crosses the glass between 342 and 343 with a 12 mm clip (core/proof.py)."""
    BAY = "02_bay3"

    def panes(self, mode):
        return [p for p in BUILD.facade_parts(SPEC, mode) if p["role"] == "glass" and p["name"].startswith(self.BAY)]

    def test_no_pane_is_cut_on_a_rendered_frame(self):
        frames = range(qa.CONT["marks"]["hold"] + 1, qa.CONT["marks"]["closeup_last"] + 1)
        for mode in ("optical", "film"):
            panes = self.panes(mode)
            states = {f: clip_state(f, panes) for f in frames}
            self.assertFalse([(f, s) for f, s in states.items() if "cut" in s.values()], mode)
            self.assertEqual(set(states[341].values()), {"all"})
            self.assertEqual(states[342], {self.BAY + "_glass_out": "none", self.BAY + "_glass_in": "all"})
            self.assertEqual(set(states[343].values()), {"none"})
            # reverse scrub and a repeated frame give the same states
            back = {f: clip_state(f, panes) for f in reversed(frames)}
            self.assertEqual(back, states)
            self.assertEqual(clip_state(342, panes), states[342])
        cut = clip_state(342, self.panes("section"))
        self.assertEqual(cut[self.BAY + "_glass_out"], "cut")      # 8 mm pane: clip inside the glass at 342
        METRICS["close-up clip"] = "film/optical: no pane cut on 289-432; section: outer pane cut at 342"


def tearDownModule():
    print("\n--- unit 02 optics ---")
    for key, value in METRICS.items():
        print("%s: %s" % (key, value))


if __name__ == "__main__":
    unittest.main(verbosity=2)
