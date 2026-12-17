"""Checks of site.py without Blender, standard library only.

    python units/01-layout/test_site.py -v
"""
import copy
import importlib.util
import json
import subprocess
import sys
import tempfile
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


def report(camera, kind, support=None, eye=None, data=DISTRICT):
    return S.camera_report(data, camera, kind, support, eye=eye)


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


class Sight(unittest.TestCase):
    def test_concave_corpus_enters_twice(self):
        r = S.line_of_sight(DISTRICT, [-10, 20, 10], [60, 20, 10])
        self.assertEqual((r["verdict"], r["id"], r["distance"]), ("blocked", "A1", 10.0))
        self.assertEqual([(e["event"], e["distance"]) for e in r["events"]],
                         [("enter", 10.0), ("exit", 20.0), ("enter", 50.0), ("exit", 60.0)])

    def test_under_the_arch_clear_through_it_blocked(self):
        under = S.line_of_sight(DISTRICT, [25, 16, 1.6], [25, -8, 1.6])
        self.assertEqual(under["verdict"], "clear")
        through = S.line_of_sight(DISTRICT, [25, 16, 6.0], [25, -8, 6.0])
        self.assertEqual((through["verdict"], through["id"], through["distance"]), ("blocked", "A4", 8.0))

    def test_own_floor_is_no_obstacle(self):
        r = S.line_of_sight(DISTRICT, [73, 4, 9.0], [73, 30, 9.0])
        self.assertEqual(r["verdict"], "clear", r["reason"])


class CommandLine(unittest.TestCase):
    def test_reads_only_the_named_file(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "district.json"
            path.write_text(json.dumps(DATA), encoding="utf8")
            out = subprocess.run([sys.executable, "-B", str(HERE / "site.py"), str(path), "--camera", "0",
                                  "--kind", "terrace", "--support", "TR1", "--eye", "1.6"],
                                 capture_output=True, text=True, check=True, cwd=folder)
        result = json.loads(out.stdout)
        self.assertEqual(result["camera"]["verdict"], "fail")
        missing = subprocess.run([sys.executable, "-B", str(HERE / "site.py")], capture_output=True, text=True)
        self.assertEqual(missing.returncode, 2)


if __name__ == "__main__":
    unittest.main()
