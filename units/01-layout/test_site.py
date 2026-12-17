"""Checks of site.py without Blender, standard library only.

    python units/01-layout/test_site.py -v
"""
import ast
import copy
import importlib.util
import json
import math
import random
import subprocess
import sys
import tempfile
import time
import unittest
from pathlib import Path
from unittest import mock

sys.dont_write_bytecode = True
HERE = Path(__file__).resolve().parent


def load(path, name):
    loader = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(loader)
    loader.loader.exec_module(module)
    return module


S = load(HERE / "site.py", "unit_01_site_under_test")
DATA = S.example_district()
DISTRICT = S.normalize_district(DATA)
BOULEVARD, TERRACE, COURTYARD, IN_TOWER, PODIUM_EAST = range(5)
SQUARE = [[0, 0], [10, 0], [10, 10], [0, 10]]


def report(camera, kind, support=None, eye=None, data=DISTRICT, target=None):
    return S.camera_report(data, camera, kind, support, eye=eye, target=target)


def sight(origin, target, data=DISTRICT):
    return S.line_of_sight(data, origin, target)


def with_structures(*records, data=DATA):
    out = copy.deepcopy(data)
    out["structures"] += [list(r) for r in records]
    return out


def codes(record):
    """Problem codes of a single structure record checked on its own."""
    d = S.normalize_district({"structures": [record], "roads": [], "cameras": []})
    return sorted({e["code"] for r in d["rejected"] for e in r["errors"]})


class FootpathCalledTerrace(unittest.TestCase):
    """The defect: an angle shot from the boulevard footpath is filed as the view from the terrace."""

    def test_footpath_angle_is_not_the_terrace(self):
        r = report(BOULEVARD, "terrace", "TR1", eye=1.6)
        self.assertEqual((r["verdict"], r["code"]), ("fail", "inside_support"))
        self.assertEqual((r["nearest_road"]["id"], r["nearest_road"]["type"]), ("R2", "footpath"))
        self.assertAlmostEqual(r["nearest_road"]["distance"], 0.0)
        self.assertEqual(report(BOULEVARD, "street")["verdict"], "pass")

    def test_stylobate_roof_beside_the_terrace_fails(self):
        r = report(PODIUM_EAST, "terrace", "TR1", eye=1.6)
        self.assertEqual((r["verdict"], r["code"]), ("fail", "inside_support"))

    def test_the_real_terrace_passes(self):
        r = report(TERRACE, "terrace", "TR1", eye=1.6)
        self.assertEqual(r["verdict"], "pass", r["reason"])
        self.assertAlmostEqual(r["eye_z"], 10.6)

    def test_a_beautiful_panorama_does_not_help(self):
        r = report(BOULEVARD, "terrace", "TR1", eye=1.6, target="T2")
        self.assertEqual(r["verdict"], "fail")
        self.assertEqual((r["sight"]["verdict"], r["sight"]["code"]), ("unknown", "no_eye_level"))
        street = sight([100, -8, 1.6], "T2")
        self.assertGreater(street["share"], 0.8)          # the view itself is good

    def test_without_the_support_check_the_defect_returns(self):
        """Mutation check: the tests above must fail when the support check is switched off."""
        kept = tuple(c for c in S.TERRACE_CHECKS if c is not S._terrace_inside_support)
        with mock.patch.object(S, "TERRACE_CHECKS", kept):
            self.assertEqual(report(PODIUM_EAST, "terrace", "TR1", eye=1.6)["verdict"], "pass")
            self.assertNotEqual(report(BOULEVARD, "terrace", "TR1", eye=1.6)["code"], "inside_support")
            with self.assertRaises(AssertionError):
                self.test_footpath_angle_is_not_the_terrace()
            with self.assertRaises(AssertionError):
                self.test_stylobate_roof_beside_the_terrace_fails()


class TerraceClaims(unittest.TestCase):
    def outcome(self, camera, support, eye=1.6, data=DISTRICT):
        r = report(camera, "terrace", support, eye=eye, data=data)
        return r["verdict"], r["code"]

    def test_support_and_eye_are_required(self):
        self.assertEqual(self.outcome(TERRACE, None), ("unknown", "support_given"))
        self.assertEqual(self.outcome(TERRACE, "TR1", eye=None), ("unknown", "eye_height"))
        self.assertEqual(self.outcome(TERRACE, "NOPE"), ("unknown", "support_found"))

    def test_a_plain_contour_or_an_unconfirmed_floor_stays_unknown(self):
        self.assertEqual(self.outcome(TERRACE, "P1"), ("unknown", "platform"))      # stylobate, no platform
        self.assertEqual(self.outcome(PODIUM_EAST, "TR2"), ("unknown", "confirmed"))  # estimated floor
        no_floor = with_structures(["TR9", [[60, 50], [70, 50], [70, 60], [60, 60]], None, "терраса", "measured"])
        no_floor["cameras"].append([65, 55, 0, 1500, 540, 0])
        self.assertEqual(self.outcome(5, "TR9", data=no_floor), ("unknown", "free_standing"))
        r = report(5, "terrace", "TR9", eye=1.6, data=no_floor)
        self.assertEqual([c["status"] for c in r["checks"] if c["check"] == "floor_level"], ["unknown"])

    def test_points_outside_or_occupied_fail(self):
        self.assertEqual(self.outcome(BOULEVARD, None), ("fail", "on_structure"))   # open ground
        self.assertEqual(self.outcome(IN_TOWER, "TR1"), ("fail", "free_standing"))  # inside tower T1
        self.assertEqual(self.outcome(TERRACE, "TR1", eye=10.6), ("fail", "eye_height"))
        self.assertEqual(self.outcome(TERRACE, "TR1", eye=0.0), ("fail", "eye_height"))

    def test_edges_within_the_uncertainty_stay_unknown(self):
        edge = report([70.05, 20, 0, 1500, 540, 0], "terrace", "TR1", eye=1.6)
        self.assertEqual((edge["verdict"], edge["code"]), ("unknown", "inside_support"))
        tower = report([75.5, 18, 0, 1500, 540, 0], "terrace", "TR1", eye=1.6)
        self.assertEqual((tower["verdict"], tower["code"]), ("unknown", "free_standing"))
        inside = report([70.2, 20, 0, 1500, 540, 0], "terrace", "TR1", eye=1.6)
        self.assertEqual(inside["verdict"], "pass")
        self.assertLess(inside["confidence"], 0.99)

    def test_rejected_support_is_not_confirmed(self):
        broken = with_structures(["TR9", [[60, 50], [70, 50], [70, 60], [60, 50]], 9.0, "терраса", "measured"])
        broken["cameras"].append([65, 52, 0, 1500, 540, 0])
        r = report(5, "terrace", "TR9", eye=1.6, data=broken)
        self.assertEqual(r["code"], "support_found")
        self.assertIn("repeated_first_vertex", r["reason"])
        self.assertNotEqual(r["verdict"], "pass")


class StreetClaims(unittest.TestCase):
    def test_street_names_the_nearest_path(self):
        r = report(COURTYARD, "street")
        self.assertEqual((r["verdict"], r["nearest_road"]["id"], r["nearest_road"]["type"]), ("pass", "R3", "footpath"))
        self.assertEqual(report(BOULEVARD, "street")["nearest_road"]["id"], "R2")

    def test_inside_a_building_or_far_from_paths(self):
        self.assertEqual(report(IN_TOWER, "street")["verdict"], "fail")
        far = report([-40, 80, 0, 1500, 540, 0], "street")
        self.assertEqual((far["verdict"], far["code"]), ("unknown", "mapped_path"))
        no_roads = dict(DATA, roads=None)
        r = report(COURTYARD, "street", data=no_roads)
        self.assertEqual((r["verdict"], r["code"], r["nearest_road"]), ("unknown", "mapped_path", None))

    def test_under_the_arch_is_still_the_street(self):
        r = report([25, 4, 180, 1500, 540, 0], "street")
        self.assertEqual(r["verdict"], "pass", r["reason"])
        self.assertIn("A4", r["checks"][0]["detail"])

    def test_street_eye_gives_a_line_of_sight(self):
        r = report(BOULEVARD, "street", eye=1.6, target="T2")
        self.assertEqual((r["sight"]["verdict"], r["sight"]["id"]), ("partial", "P1"))
        self.assertAlmostEqual(r["sight"]["off_axis"], r["sight"]["bearing"])        # azimuth 0, north
        self.assertEqual(report(BOULEVARD, "street", target="T2")["sight"]["code"], "no_eye_level")


class Rings(unittest.TestCase):
    """Every edge of the implicitly closed ring is checked, the closing edge included."""

    def test_valid_rings_in_both_orientations(self):
        for ring, orientation in ((SQUARE, "ccw"), (SQUARE[::-1], "cw")):
            d = S.normalize_district({"structures": [["S", ring, 10, "дом", "measured"]], "roads": [], "cameras": []})
            self.assertEqual(d["status"], "ok")
            self.assertEqual((d["structures"][0]["orientation"], d["structures"][0]["area"]), (orientation, 100.0))

    def test_repeated_first_vertex_and_zero_edges(self):
        self.assertEqual(codes(["S", SQUARE + [[0, 0]], 10, "", "measured"]), ["repeated_first_vertex"])
        self.assertEqual(codes(["S", [[0, 0], [10, 0], [10, 0], [10, 10], [0, 10]], 10, "", "measured"]), ["zero_edge"])
        self.assertEqual(codes(["S", [[0, 0], [0, 0], [0, 0]], 10, "", "measured"]), ["repeated_first_vertex", "zero_edge"])

    def test_crossing_only_through_the_closing_edge(self):
        bow = [[0, 0], [10, 0], [0, 10], [4, 12]]           # only the closing edge 3 crosses edge 1
        self.assertEqual(codes(["S", bow, 10, "", "measured"]), ["self_intersection"])
        edges = [(bow[i], bow[(i + 1) % 4]) for i in range(4)]
        self.assertGreater(S._gap(*edges[0], *edges[2]), 0)          # an open polyline check sees nothing
        self.assertEqual(S._gap(*edges[1], *edges[3]), 0.0)

    def test_touching_spike_and_collinear(self):
        keyhole = [[0, 0], [10, 0], [10, 10], [5, 0], [0, 10]]     # vertex 3 touches edge 0
        self.assertEqual(codes(["S", keyhole, 10, "", "measured"]), ["self_intersection"])
        spike = [[0, 0], [10, 0], [5, 0], [5, 10]]
        self.assertIn("spike", codes(["S", spike, 10, "", "measured"]))
        flat = [[0, 0], [5, 0], [10, 0]]
        self.assertIn("spike", codes(["S", flat, 10, "", "measured"]))
        straight = S.normalize_district({"structures": [["S", [[0, 0], [5, 0], [10, 0], [10, 10], [0, 10]], 10, "", "measured"]]})
        self.assertEqual(straight["status"], "ok")
        self.assertEqual([w["code"] for w in straight["warnings"] if w["kind"] == "structure"], ["collinear_vertex"])

    def test_holes_in_the_data_and_nan(self):
        nan, inf = float("nan"), float("inf")
        self.assertEqual(codes(["S", [[0, 0], [10, nan], [10, 10]], 10, "", "measured"]), ["nan"])
        self.assertEqual(codes(["S", [[0, 0], [10, None], [10, 10]], 10, "", "measured"]), ["missing_value"])
        self.assertEqual(codes(["S", [[0, 0], [10, inf], [10, 10]], 10, "", "measured"]), ["not_finite"])
        self.assertEqual(codes(["S", [[0, 0], [10, "5"], [10, 10]], 10, "", "measured"]), ["not_a_number"])
        self.assertEqual(codes(["S", [[0, 0], [10], [10, 10]], 10, "", "measured"]), ["vertex"])
        self.assertEqual(codes(["S", [[0, 0], [10, 0]], 10, "", "measured"]), ["too_few_vertices"])
        self.assertEqual(codes(["S", SQUARE, nan, "", "measured"]), ["nan"])
        self.assertEqual(codes(["S", SQUARE, 0, "", "measured"]), ["height"])
        self.assertEqual(codes(["S", SQUARE, True, "", "measured"]), ["not_a_number"])
        self.assertEqual(codes(["S", SQUARE, [5, 3], "", "measured"]), ["height"])
        self.assertEqual(codes(["S", SQUARE, 10, None, "measured"]), ["missing_value"])
        self.assertEqual(codes(["S", SQUARE, 10, "", "survey"]), ["source"])
        self.assertEqual(codes(["S", SQUARE, 10, ""]), ["record"])
        self.assertEqual(codes([None, SQUARE, 10, "", "measured"]), ["missing_value"])


class Records(unittest.TestCase):
    def test_height_label_and_source_are_kept(self):
        given = {r[0]: r for r in DATA["structures"]}
        for s in DISTRICT["structures"]:
            raw = given[s["id"]]
            self.assertEqual((s["ring"], s["height"], s["label"], s["source"]), (raw[1], raw[2], raw[3], raw[4]))
        z = {s["id"]: s["z"] for s in DISTRICT["structures"]}
        self.assertEqual((z["A1"], z["A4"], z["K1"]), ([0.0, 21.0], [4.5, 15.0], [0.0, None]))
        single = S.normalize_district({"structures": [["C", SQUARE, 6.0, "навес", "OSM"]]})
        self.assertEqual(single["structures"][0]["z"], [None, 6.0])      # lower edge not invented

    def test_duplicate_ids_reject_every_copy_in_any_order(self):
        data = with_structures(["A2", [[200, 0], [210, 0], [210, 10]], 5, "", "estimate"])
        for order in (lambda x: x, lambda x: x[::-1]):
            d = S.normalize_district(dict(data, structures=order(data["structures"])))
            self.assertNotIn("A2", [s["id"] for s in d["structures"]])
            self.assertEqual(sorted(r["id"] for r in d["rejected"]), ["A2", "A2"])

    def test_safe_without_input(self):
        for value in (None, {}, {"structures": None}):
            d = S.normalize_district(value)
            self.assertIn(d["status"], ("absent", "ok"))
            self.assertEqual(sight([0, 0, 1], [1, 1, 1], d)["code"], "no_structures")
            self.assertEqual(report([0, 0, 0, 1500, 540, 0], "street", data=d)["verdict"], "unknown")
        self.assertEqual(S.normalize_district(None)["status"], "absent")
        self.assertEqual(S.normalize_district([1, 2])["status"], "invalid")
        self.assertEqual(report(0, "street", data=None)["code"], "bad_camera")
        self.assertEqual(report(0, "balcony")["code"], "bad_kind")
        self.assertEqual(sight([0, 0], [1, 1, 1])["code"], "bad_point")

    def test_input_untouched_and_normalizing_is_idempotent(self):
        before = copy.deepcopy(DATA)
        d = S.normalize_district(DATA)
        S.camera_report(DATA, 1, "terrace", "TR1", eye=1.6, target="T2")
        S.line_of_sight(DATA, [0, -30, 2], "A1")
        self.assertEqual(DATA, before)
        self.assertIs(S.normalize_district(d), d)
        self.assertEqual(json.dumps(S.normalize_district(copy.deepcopy(DATA))), json.dumps(d))

    def test_cameras_and_roads(self):
        d = S.normalize_district({"roads": [["R", "street", [[0, 0], [0, 0], [5, 0]]], ["Q", "street", [[0, 0]]]],
                                  "cameras": [[0, 0, 0, 0, 540, 0], [0, 0, float("nan"), 1500, 540, 0], [1, 2, 3]]})
        found = [(r["kind"], r["index"], sorted(e["code"] for e in r["errors"])) for r in d["rejected"]]
        self.assertEqual(found, [("road", 0, ["zero_edge"]), ("road", 1, ["too_few_vertices"]),
                                 ("camera", 0, ["focus_px"]), ("camera", 1, ["nan"]), ("camera", 2, ["record"])])
        self.assertEqual(report(1, "street", data=d)["code"], "bad_camera")


class Sight(unittest.TestCase):
    def outcome(self, a, b, data=DISTRICT):
        r = sight(a, b, data)
        return r["verdict"], r["code"], r["id"], r["distance"]

    def test_concave_corpus_enters_twice(self):
        r = sight([-10, 20, 10], [60, 20, 10])
        self.assertEqual((r["verdict"], r["id"], r["distance"]), ("blocked", "A1", 10.0))
        self.assertEqual([(e["event"], e["distance"]) for e in r["events"]],
                         [("enter", 10.0), ("exit", 20.0), ("enter", 50.0), ("exit", 60.0)])

    def test_own_wing_counts_after_the_first_exit(self):
        r = sight([5, 20, 10], [60, 20, 10])
        self.assertEqual((r["verdict"], r["id"], r["distance"]), ("blocked", "A1", 35.0))
        self.assertEqual([e["event"] for e in r["events"]], ["leaves own", "enter", "exit"])

    def test_arch_lower_edge(self):
        self.assertEqual(self.outcome([25, 16, 4.0], [25, -8, 4.0])[:2], ("clear", "clear"))
        r = sight([25, 16, 4.5], [25, -8, 4.5])
        self.assertEqual((r["verdict"], r["code"], r["confidence"]), ("clear", "touch", 0.5))
        self.assertEqual([(e["event"], e["where"], e["distance"], e["until"]) for e in r["events"]],
                         [("graze", "underside", 8.0, 16.0)])
        self.assertEqual(self.outcome([25, 16, 4.75], [25, -8, 4.75]), ("blocked", "blocked", "A4", 8.0))

    def test_touching_an_edge_is_not_entering(self):
        corner = sight([100, 16, 30], [108, 8, 30])
        self.assertEqual((corner["verdict"], corner["code"], corner["confidence"]), ("clear", "touch", 0.5))
        self.assertEqual([(e["event"], e["id"], e["where"]) for e in corner["events"]], [("touch", "T2", "vertical edge")])
        roof = sight([16, -8, 11], [16, 8, 19])
        self.assertEqual([(e["event"], e["id"], e["where"]) for e in roof["events"]], [("touch", "A2", "roof edge")])
        self.assertEqual(self.outcome([16, -8, 10.9], [16, 8, 18.9])[:3], ("blocked", "blocked", "A2"))
        wall = sight([12, 0, 5], [20, 0, 5])
        self.assertEqual((wall["verdict"], wall["events"][0]["event"], wall["events"][0]["where"]), ("clear", "graze", "facade"))

    def test_narrow_slit_between_corpuses(self):
        through = sight([10.125, -8, 1.5], [10.125, 20, 1.5])
        self.assertEqual((through["verdict"], through["events"]), ("clear", []))
        self.assertAlmostEqual(through["near"]["sigmas"], 1.25)
        self.assertLess(through["confidence"], 0.9)
        off = sight([10.125, -8, 1.5], [10.375, 20, 1.5])
        self.assertEqual((off["verdict"], off["id"]), ("blocked", "A2"))
        self.assertAlmostEqual(off["distance"], 0.5 * math.hypot(0.25, 28))
        self.assertLess(off["confidence"], 0.6)

    def test_own_floor_is_no_obstacle(self):
        self.assertEqual(self.outcome([73, 4, 9.0], [73, 30, 30.0])[:2], ("clear", "clear"))
        along = sight([73, 4, 9.0], [73, 30, 9.0])
        self.assertEqual((along["verdict"], along["confidence"]), ("clear", 0.5))     # slides along the floor
        self.assertEqual(self.outcome([73, 4, 10.6], [73, -40, 0.0])[:2], ("clear", "clear"))

    def test_the_slab_edge_between_terrace_and_a_near_street_hides_it(self):
        down = sight([73, 4, 9.0], [73, -20, 0.0])
        self.assertEqual((down["verdict"], down["id"], down["distance"], down["events"][0]["where"]),
                         ("blocked", "P1", 0.0, "roof"))
        eye = sight([73, 4, 10.6], [73, -20, 0.0])
        self.assertEqual((eye["verdict"], eye["id"], eye["events"][0]["where"]), ("blocked", "P1", "roof"))
        self.assertAlmostEqual(eye["distance"], math.dist((73, 4, 10.6), (73, -20, 0)) * 1.6 / 10.6)

    def test_unknown_height_lower_edge_and_rejected_records(self):
        self.assertEqual(self.outcome([140, -8, 1.6], [160, 0, 1.6])[:3], ("unknown", "possible_obstacle", "K1"))
        data = with_structures(["C2", [[140, 10], [150, 10], [150, 20], [140, 20]], 6.0, "навес", "measured"],
                               ["X1", [[160, 10], [170, 10], [170, float("nan")], [160, 20]], 12.0, "дом", "OSM"])
        self.assertEqual(self.outcome([145, 0, 2], [145, 30, 2], data)[:3], ("unknown", "possible_obstacle", "C2"))
        self.assertEqual(self.outcome([145, 0, 7], [145, 30, 7], data)[:2], ("clear", "clear"))
        r = sight([165, 0, 2], [165, 30, 2], data)
        self.assertEqual((r["verdict"], r["code"], r["rejected"]), ("unknown", "rejected_nearby", ["X1"]))
        self.assertEqual(self.outcome([180, 0, 2], [180, 30, 2], data)[:2], ("clear", "clear"))
        behind = self.outcome([140, -8, 1.6], [180, 30, 30], with_structures(
            ["W", [[160, 5], [170, 5], [170, 15], [160, 15]], 40.0, "", "measured"]))
        self.assertEqual(behind[:2], ("blocked", "blocked"))

    def test_ends_inside_a_volume_stay_unknown(self):
        self.assertEqual(self.outcome([73, 4, 10.6], [86, 18, 30])[:3], ("unknown", "inside_structure", "T1"))
        r = sight([86, 18, 80], [86, 18, 50])                      # vertical, through the roof
        self.assertEqual((r["verdict"], r["distance"], r["events"][0]["where"]), ("unknown", 8.0, "roof"))
        self.assertEqual(self.outcome([60, -5, 0.5], [60, -5, 30])[:2], ("clear", "clear"))

    def test_reverse_direction_mirrors_the_events(self):
        pairs = [([-10, 20, 10], [60, 20, 10]), ([100, -8, 1.6], [110, 12, 20]), ([25, 16, 4.5], [25, -8, 4.5]),
                 ([100, 16, 30], [108, 8, 30]), ([10.125, -8, 1.5], [10.375, 20, 1.5]), ([140, -8, 1.6], [160, 0, 1.6])]
        flip = {"enter": "exit", "exit": "enter", "touch": "touch", "graze": "graze",
                "possible": "possible end", "possible end": "possible"}
        for a, b in pairs:
            fore, back = sight(a, b), sight(b, a)
            self.assertEqual(fore["verdict"], back["verdict"], (a, b))
            length = fore["length"]
            mirrored = sorted((flip[e["event"]], e["id"], round(length - e.get("until", e["distance"]), 6)) for e in fore["events"])
            self.assertEqual(mirrored, sorted((e["event"], e["id"], round(e["distance"], 6)) for e in back["events"]), (a, b))

    def test_repeat_gives_the_same_answer(self):
        first = [sight([100, -8, 1.6], "T2"), sight([73, 4, 10.6], [25, -8, 1.6]), report(TERRACE, "terrace", "TR1", 1.6)]
        again = [sight([100, -8, 1.6], "T2"), sight([73, 4, 10.6], [25, -8, 1.6]), report(TERRACE, "terrace", "TR1", 1.6)]
        self.assertEqual(json.dumps(first), json.dumps(again))


class PartialTarget(unittest.TestCase):
    """A structure as target: points on its faces that face the origin."""

    def test_tower_two_from_the_terrace_hides_behind_tower_one(self):
        r = sight([73, 4, 10.6], "T2")
        self.assertEqual((r["verdict"], r["id"], r["by"]), ("partial", "T1", {"T1": 15}))
        self.assertEqual(r["samples"], {"facing": 24, "embedded": 6, "self_hidden": 0, "clear": 3, "hidden": 15, "unknown": 0})
        self.assertAlmostEqual(r["share"], 3 / 18)
        via_camera = report(TERRACE, "terrace", "TR1", eye=1.6, target="T2")["sight"]
        self.assertEqual((via_camera["verdict"], via_camera["share"]), ("partial", r["share"]))
        self.assertGreater(abs(via_camera["off_axis"]), 90)          # the terrace camera looks away from T2

    def test_podium_hides_the_foot_of_the_towers_from_the_boulevard(self):
        r = sight([100, -8, 1.6], "T2")
        self.assertEqual((r["verdict"], r["id"]), ("partial", "P1"))
        buried = [p for p in r["points"] if p["status"] == "embedded"]
        self.assertTrue(buried and all(p["point"][2] < 9 and p["id"] == "P1" for p in buried))

    def test_full_and_none(self):
        self.assertEqual(sight([73, 4, 10.6], "T1")["verdict"], "clear")
        self.assertEqual(sight([25, 16, 1.6], "T2")["verdict"], "blocked")
        inner = sight([73, 4, 10.6], "A1")
        self.assertEqual((inner["verdict"], inner["samples"]["self_hidden"]), ("clear", 24))   # courtyard faces
        self.assertEqual(sight([73, 4, 10.6], "K1")["code"], "target_height")
        self.assertEqual(sight([73, 4, 10.6], "ZZ")["code"], "no_target")


def transform(data, plan, k=1.0, turn=lambda a: a):
    """The district under a plan map, heights times k, azimuths turned."""
    out = copy.deepcopy(data)
    scale = lambda h: None if h is None else [v * k for v in h] if isinstance(h, list) else h * k
    out["structures"] = [[i, [list(plan(x, y)) for x, y in ring], scale(h), label, src]
                         for i, ring, h, label, src in data["structures"]]
    out["roads"] = [[i, kind, [list(plan(x, y)) for x, y in line]] for i, kind, line in data["roads"]]
    out["cameras"] = [[*plan(e, n), turn(a), f, hz, tilt] for e, n, a, f, hz, tilt in data["cameras"]]
    return out


def shuffled(data, seed):
    """Structures and roads in another order, rings started elsewhere and some reversed."""
    rng = random.Random(seed)
    out = copy.deepcopy(data)
    for s in out["structures"]:
        start = rng.randrange(len(s[1]))
        s[1] = s[1][start:] + s[1][:start]
        if rng.random() < 0.5:
            s[1] = s[1][::-1]
    rng.shuffle(out["structures"])
    rng.shuffle(out["roads"])
    return out


QUERIES = [([73, 4, 10.6], "T2"), ([100, -8, 1.6], "T2"), ([100, -8, 1.6], [110, 12, 20]), ([-10, 20, 10], [60, 20, 10]),
           ([5, 20, 10], [60, 20, 10]), ([25, 16, 4.5], [25, -8, 4.5]), ([25, 16, 6], [25, -8, 6]),
           ([25, 16, 1.6], [25, -8, 1.6]), ([10.125, -8, 1.5], [10.125, 20, 1.5]), ([10.125, -8, 1.5], [10.375, 20, 1.5]),
           ([100, 16, 30], [108, 8, 30]), ([16, -8, 11], [16, 8, 19]), ([140, -8, 1.6], [160, 0, 1.6]),
           ([73, 4, 9], [73, 30, 9]), ([73, 4, 9], [73, -20, 0]), ([86, 18, 80], [86, 18, 50]), ([12, 0, 5], [20, 0, 5])]
CLAIMS = [(BOULEVARD, "terrace", "TR1"), (BOULEVARD, "street", None), (TERRACE, "terrace", "TR1"), (TERRACE, "terrace", "P1"),
          (COURTYARD, "street", None), (IN_TOWER, "terrace", "TR1"), (PODIUM_EAST, "terrace", "TR1"), (PODIUM_EAST, "terrace", "TR2")]


def answer(r, k=1.0):
    """The visibility answer: verdict, code, first obstacle and its distance, events, sample counts."""
    events = [(e["event"], e["id"], e["where"], e["distance"] / k) for e in r.get("events", [])]
    return (r["verdict"], r["code"], r["id"], None if r["distance"] is None else r["distance"] / k, events,
            r.get("samples"), r.get("share"))


class Invariance(unittest.TestCase):
    """The answer survives a permutation, a shift by 10^6 m, flipped axes and a scale of two."""

    def run_all(self, data, point, k=1.0):
        d = S.normalize_district(data)
        out = []
        for a, b in QUERIES:
            out.append(sight([*point(a[0], a[1]), a[2] * k], b if isinstance(b, str) else [*point(b[0], b[1]), b[2] * k], d))
        return out

    def assertSame(self, base, other, k=1.0, exact=True, confidence=True):
        for (a, b), r0, r1 in zip(QUERIES, base, other):
            x0, x1 = answer(r0), answer(r1, k)
            self.assertEqual(x0[:3] + x0[5:], x1[:3] + x1[5:], (a, b))
            self.assertEqual([e[:3] for e in x0[4]], [e[:3] for e in x1[4]], (a, b))
            if exact:
                self.assertEqual((x0[3], [e[3] for e in x0[4]]), (x1[3], [e[3] for e in x1[4]]), (a, b))
            else:
                for u, v in zip([x0[3]] + [e[3] for e in x0[4]], [x1[3]] + [e[3] for e in x1[4]]):
                    self.assertTrue(u is v is None or abs(u - v) <= 1e-6 * max(1.0, abs(u)), (a, b, u, v))
            if confidence and r0["confidence"] is not None:
                self.assertAlmostEqual(r0["confidence"], r1["confidence"], places=9, msg=(a, b))

    @classmethod
    def setUpClass(cls):
        cls.base = cls.run_all(cls, DATA, lambda x, y: (x, y))

    def test_permuted_buildings_and_rings(self):
        for seed in range(4):
            self.assertSame(self.base, self.run_all(shuffled(DATA, seed), lambda x, y: (x, y)), exact=False)

    def test_shift_by_a_million_metres(self):
        move = lambda x, y: (x + 1e6, y + 1e6)
        self.assertSame(self.base, self.run_all(transform(DATA, move), move))           # exact on this grid
        move = lambda x, y: (x - 1e6, y + 3e6)
        self.assertSame(self.base, self.run_all(transform(DATA, move), move))

    def test_flipped_and_turned_axes(self):
        for plan, turn in ((lambda x, y: (-x, y), lambda a: -a % 360), (lambda x, y: (x, -y), lambda a: (180 - a) % 360),
                           (lambda x, y: (y, x), lambda a: (90 - a) % 360), (lambda x, y: (-y, x), lambda a: (a - 90) % 360)):
            self.assertSame(self.base, self.run_all(transform(DATA, plan, turn=turn), plan))

    def test_scale_of_two(self):
        grow = lambda x, y: (2 * x, 2 * y)
        self.assertSame(self.base, self.run_all(transform(DATA, grow, k=2.0), grow, k=2.0), k=2.0, confidence=False)

    def test_decimal_grid_shifted(self):
        """Non-binary coordinates (x 1.1) shifted by 10^6 m keep every answer, distances within 1e-6."""
        tenth = lambda x, y: (1.1 * x, 1.1 * y)
        near = self.run_all(transform(DATA, tenth, k=1.1), tenth, k=1.1)
        far_plan = lambda x, y: (1.1 * x + 1e6, 1.1 * y - 1e6)
        far = self.run_all(transform(DATA, far_plan, k=1.1), far_plan, k=1.1)
        self.assertSame(near, far, exact=False, confidence=False)
        for r0, r1 in zip(self.base, near):
            self.assertEqual(answer(r0)[:3], answer(r1)[:3])

    def test_camera_claims_survive_shift_flip_and_order(self):
        def claims(data):
            d = S.normalize_district(data)
            out = []
            for cam, kind, support in CLAIMS:
                r = S.camera_report(d, cam, kind, support, eye=1.6)
                road = r["nearest_road"]
                out.append((r["verdict"], r["code"], road and (road["id"], round(road["distance"], 9))))
            return out
        base = claims(DATA)
        self.assertEqual(claims(transform(DATA, lambda x, y: (x + 1e6, y - 1e6))), base)
        self.assertEqual(claims(transform(DATA, lambda x, y: (-y, x), turn=lambda a: (a - 90) % 360)), base)
        for seed in range(3):
            self.assertEqual(claims(shuffled(DATA, seed)), base)


class CommandLine(unittest.TestCase):
    def run_cli(self, *args, cwd=None):
        return subprocess.run([sys.executable, "-B", str(HERE / "site.py"), *args], capture_output=True, text=True, cwd=cwd)

    def test_reads_only_the_named_file(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "district.json"
            path.write_text(json.dumps(DATA), encoding="utf8")
            out = self.run_cli(str(path), "--camera", "0", "--kind", "terrace", "--support", "TR1", "--eye", "1.6", cwd=folder)
            self.assertEqual(json.loads(out.stdout)["camera"]["verdict"], "fail")
            out = self.run_cli(str(path), "--origin", "73", "4", "10.6", "--target", "T2", cwd=folder)
            self.assertEqual(json.loads(out.stdout)["sight"]["verdict"], "partial")
            out = self.run_cli(str(path), "--camera", "1", "--kind", "terrace", "--support", "TR1", "--eye", "1.6",
                               "--target", "25", "-8", "1.6", "--svg", cwd=folder)
            self.assertTrue(out.stdout.startswith("<svg") and "pass" in out.stdout, out.stderr)
            self.assertEqual(sorted(p.name for p in Path(folder).iterdir()), ["district.json"])     # nothing written
        self.assertEqual(self.run_cli().returncode, 2)
        missing = self.run_cli("no-such-file.json")
        self.assertEqual((missing.returncode, "error" in json.loads(missing.stdout)), (1, True))

    def test_example_round_trip_and_strict_output(self):
        out = self.run_cli("--example")
        self.assertEqual(json.loads(out.stdout), DATA)
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "nan.json"
            path.write_text('{"structures": [["N", [[0, 0], [1, NaN], [1, 1]], 5, "", "OSM"]], "roads": [], "cameras": []}',
                            encoding="utf8")
            text = self.run_cli(str(path)).stdout
        refuse = lambda name: (_ for _ in ()).throw(ValueError(name))
        result = json.loads(text, parse_constant=refuse)                   # no NaN or Infinity in the output
        self.assertEqual(result["district"]["rejected"][0]["errors"][0]["code"], "nan")


class Module(unittest.TestCase):
    def test_loads_through_core_contract_with_an_optional_district(self):
        contract = load(HERE.parents[1] / "core" / "contract.py", "unit_01_contract_for_site")
        module = contract.load_unit(1, "site.py")
        ctx = {"stage": "home"}                                   # a build context without a district
        self.assertEqual(module.normalize_district(ctx.get("district"))["status"], "absent")
        ctx["district"] = copy.deepcopy(DATA)
        self.assertEqual(module.camera_report(module.normalize_district(ctx["district"]), 0, "terrace", "TR1",
                                              eye=1.6)["verdict"], "fail")

    def test_pure_python_without_network(self):
        tree = ast.parse((HERE / "site.py").read_text(encoding="utf8"))
        names = {a.name.split(".")[0] for n in ast.walk(tree) if isinstance(n, ast.Import) for a in n.names}
        names |= {n.module.split(".")[0] for n in ast.walk(tree) if isinstance(n, ast.ImportFrom)}
        self.assertLessEqual(names, {"argparse", "collections", "json", "math", "re", "sys", "pathlib"})

    def test_fast_enough(self):
        start = time.perf_counter()
        for a, b in QUERIES:
            sight(a, b)
        self.assertLess(time.perf_counter() - start, 2.0)


if __name__ == "__main__":
    unittest.main()
