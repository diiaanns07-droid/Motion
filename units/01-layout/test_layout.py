"""Checks for 01 without Blender, standard library only.

    python units/01-layout/test_layout.py -v
"""
import copy
import importlib.util
import json
import math
import os
import statistics
import subprocess
import sys
import time
import unittest
from pathlib import Path

sys.dont_write_bytecode = True
HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
SPEC = json.loads((ROOT / "spec" / "shot.json").read_text(encoding="utf8"))


def load(path, name):
    loader = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(loader)
    loader.loader.exec_module(module)
    return module


V = load(HERE / "view.py", "unit_01_view_under_test")
L = V.L
CONTRACT = load(ROOT / "core" / "contract.py", "unit_01_contract_under_test")
PLAN = L.plan(SPEC)
ROUND1 = L.plan(SPEC, variant=1)
ROUND1_SHA256 = "fd545807d0b09d80abf130ccfd9bddba224d8affe4454389097e6b6586ec12e0"
ROUND2_SHA256 = "f68e3bb0e79c9fdfe3110187165a7c0897b5c73a01012152379d4c0125f9dc59"
ROUND3_SHA256 = "70889d6dbb2d026f195c6db0fcbeee69520aa1bb4fc0acd3e73b65e3e5c6bd6a"
LOTS = PLAN["lots"]
ROWS = PLAN["rows"]
OPEN = [row for row in ROWS if not row["closed"]]
CLOSED = [row for row in ROWS if row["closed"]]
PATH = [CONTRACT.pose(f) for f in range(1, SPEC["frames"] + 1)]
K = SPEC["camera"]["sensor"] / SPEC["camera"]["lens"]


def edges(lot):
    return (lot["x"] - lot["width"] / 2, lot["x"] + lot["width"] / 2,
            lot["y"] - lot["depth"] / 2, lot["y"] + lot["depth"] / 2)


def separation(a, b):
    """Clear distance between two footprints; zero when they touch, negative when they overlap."""
    ax0, ax1, ay0, ay1 = edges(a)
    bx0, bx1, by0, by1 = edges(b)
    return max(bx0 - ax1, ax0 - bx1, by0 - ay1, ay0 - by1)


def contract_errors(lots):
    """Rules for any city input, the 03 example included: format, ids, street, overlaps."""
    errors = []
    ids = [lot.get("id") for lot in lots]
    if len(ids) != len(set(ids)):
        errors.append("duplicate ids")
    for lot in lots:
        if set(lot) != set(L.KEYS):
            errors.append(f"{lot.get('id')}: keys {sorted(lot)}")
            continue
        if not isinstance(lot["id"], int) or isinstance(lot["id"], bool):
            errors.append(f"{lot['id']}: id is not an integer")
        values = [lot[key] for key in L.KEYS[1:]]
        if not all(isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(v)
                   for v in values):
            errors.append(f"{lot['id']}: non-numeric geometry")
            continue
        if min(lot["width"], lot["depth"], lot["height"]) <= 0:
            errors.append(f"{lot['id']}: empty size")
        if not lot["y"] < -60:
            errors.append(f"{lot['id']}: centre y={lot['y']} not behind y=-60")
        if lot["y"] + lot["depth"] / 2 > L.STREET_FAR:
            errors.append(f"{lot['id']}: enters the street domain")
    for i, a in enumerate(lots):
        for b in lots[i + 1:]:
            if separation(a, b) <= 0:
                errors.append(f"{a['id']} and {b['id']} touch or overlap")
    return errors


def row_of(lot):
    return ROWS[lot["id"] // 10000 - 1]


def block_of(lot):
    found = [b for b in PLAN["blocks"] if lot["id"] in b["lots"]]
    assert len(found) == 1
    return found[0]


BY_ROW = {row["row"]: [lot for lot in LOTS if row_of(lot) is row] for row in ROWS}


def screen_span(lot, pose):
    """Screen columns u in which the reflection in y=0 shows this footprint, exactly.

    The reflected view is the camera frustum mirrored in the glass: a column u with slope
    s = (u - 0.5 + shift) * sensor / lens meets depth y < 0 at x_cam + s * (-y - y_cam).
    The footprint is convex and wholly on one side of the mirrored camera, so the columns
    that meet it form one interval between the slopes of its corners.
    """
    x, y, _, shift = pose
    x0, x1, y0, y1 = edges(lot)
    slopes = [(px - x) / (-y - py) for px in (x0, x1) for py in (y0, y1)]
    return min(slopes) / K + 0.5 - shift, max(slopes) / K + 0.5 - shift


def holes(spans):
    """Parts of the frame [0, 1] that none of the spans cover."""
    found, reach = [], 0.0
    for a, b in sorted(spans):
        if a > reach:
            found.append((reach, min(a, 1.0)))
        reach = max(reach, b)
        if reach >= 1.0:
            break
    if reach < 1.0:
        found.append((reach, 1.0))
    return [(a, b) for a, b in found if b > a]


def openings(frame):
    """Holes in the street wall of row 0, with the x they reach at its build line."""
    pose = PATH[frame - 1]
    x, y, _, shift = pose
    result = []
    for a, b in holes([screen_span(lot, pose) for lot in BY_ROW[0]]):
        u = (a + b) / 2
        result.append((a, b, x + (u - 0.5 + shift) * K * (-ROWS[0]["front"] - y)))
    return result


VOIDS = {f: holes([screen_span(lot, PATH[f - 1]) for lot in LOTS]) for f in range(1, SPEC["frames"] + 1)}
OPENINGS = {f: openings(f) for f in range(1, SPEC["frames"] + 1)}


def in_cross_street(x):
    return any(c["x0"] < x < c["x1"] for c in PLAN["crossings"])


class Determinism(unittest.TestCase):
    def test_two_runs_identical(self):
        first, second = L.layout(SPEC), L.layout(copy.deepcopy(SPEC))
        self.assertEqual(first, second)
        self.assertEqual(json.dumps(first), json.dumps(second))

    def test_spec_not_mutated(self):
        before = copy.deepcopy(SPEC)
        L.layout(SPEC)
        self.assertEqual(SPEC, before)

    def test_fresh_interpreters_and_hash_seeds(self):
        code = ("import importlib.util, json, sys\n"
                "l = importlib.util.spec_from_file_location('u01', sys.argv[1])\n"
                "m = importlib.util.module_from_spec(l); l.loader.exec_module(m)\n"
                "print(json.dumps(m.layout(json.load(open(sys.argv[2], encoding='utf8')))))\n")
        outputs = set()
        for hash_seed in ("0", "4242"):
            env = dict(os.environ, PYTHONHASHSEED=hash_seed, PYTHONDONTWRITEBYTECODE="1")
            result = subprocess.run([sys.executable, "-B", "-c", code, str(HERE / "layout.py"),
                                     str(ROOT / "spec" / "shot.json")],
                                    capture_output=True, text=True, env=env, check=True)
            outputs.add(result.stdout.strip())
        self.assertEqual(outputs, {json.dumps(L.layout(SPEC))})

    def test_other_seeds_keep_the_rules(self):
        for seed in range(40):
            other = L.plan(dict(SPEC, seed=seed))
            self.assertNotEqual(other["lots"], LOTS)
            self.assertEqual(contract_errors(other["lots"]), [], seed)
            for block in other["blocks"]:
                members = [lot for lot in other["lots"] if lot["id"] in block["lots"]]
                area = (block["x1"] - block["x0"]) * (block["front"] - block["back"])
                built = sum(lot["width"] * lot["depth"] for lot in members) / area
                self.assertTrue(L.COVERAGE[0] <= built <= L.COVERAGE[1], (seed, block["row"], built))

    def test_fast_enough_for_every_build(self):
        start = time.perf_counter()
        L.layout(SPEC)
        self.assertLess(time.perf_counter() - start, 1.0)


class Contract(unittest.TestCase):
    def test_format_matches_example_lots(self):
        self.assertEqual(set(L.KEYS), set(SPEC["example_lots"][0]))
        self.assertIsInstance(LOTS, list)
        self.assertGreater(len(LOTS), len(SPEC["example_lots"]))
        for lot in LOTS:
            self.assertEqual(set(lot), set(L.KEYS))
            self.assertIs(type(lot["id"]), int)
            for key in L.KEYS[1:]:
                self.assertIs(type(lot[key]), float)

    def test_rules_hold_for_layout_and_for_example_lots(self):
        self.assertEqual(contract_errors(LOTS), [])
        self.assertEqual(contract_errors(SPEC["example_lots"]), [])

    def test_unique_ids_encode_grid_address(self):
        ids = [lot["id"] for lot in LOTS]
        self.assertEqual(len(ids), len(set(ids)))
        self.assertEqual(ids, sorted(ids))
        for block in PLAN["blocks"]:
            members = [lot for lot in LOTS if lot["id"] in block["lots"]]
            for slot, lot in enumerate(sorted(members, key=lambda lot: lot["x"]), 1):
                self.assertEqual(lot["id"], 10000 * (block["row"] + 1) + 100 * (block["column"] + 50) + slot)

    def test_loads_through_core_contract(self):
        module = CONTRACT.load_unit(1, "layout.py")
        self.assertEqual(module.layout(CONTRACT.SPEC), LOTS)


class Bounds(unittest.TestCase):
    def test_behind_camera_street_and_facade(self):
        camera_y = min(y for _, y, _, _ in PATH)
        self.assertLess(L.BUILD_LINE, L.STREET_FAR)
        for lot in LOTS:
            x0, x1, y0, y1 = edges(lot)
            self.assertLess(lot["y"], -60)
            self.assertLessEqual(y1, L.BUILD_LINE)
            self.assertLess(y1, camera_y)

    def test_inside_own_row_and_block(self):
        for lot in LOTS:
            x0, x1, y0, y1 = edges(lot)
            row, block = row_of(lot), block_of(lot)
            self.assertEqual((block["row"], block["front"], block["back"]), (row["row"], row["front"], row["back"]))
            self.assertTrue(row["back"] <= y0 < y1 <= row["front"], lot)
            self.assertTrue(block["x0"] <= x0 < x1 <= block["x1"], lot)

    def test_city_limits_and_sizes(self):
        limit = max(row["extent"] for row in ROWS) + max(L.BLOCK_LENGTHS)
        for lot in LOTS:
            x0, x1, y0, y1 = edges(lot)
            self.assertLessEqual(max(-x0, x1), limit)
            self.assertGreaterEqual(y0, -400)
            self.assertTrue(L.HEIGHTS[0] <= lot["height"] <= L.HEIGHTS[1])
            lo, hi = L.FRONTAGE[row_of(lot)["row"]]
            self.assertTrue(lo <= lot["width"] <= hi, lot)
            self.assertTrue(L.MIN_DEPTH <= lot["depth"] <= row_of(lot)["front"] - row_of(lot)["back"])

    def test_every_edge_on_the_metre_grid(self):
        values = [v for lot in LOTS for v in edges(lot) + (lot["height"],)]
        values += [v for c in PLAN["crossings"] for v in (c["x0"], c["x1"])]
        values += [v for b in PLAN["blocks"] for v in (b["x0"], b["x1"], b["front"], b["back"])]
        self.assertEqual([v for v in values if v != round(v)], [])

    def test_rows_reach_the_reflected_view(self):
        for row in ROWS:
            blocks = [b for b in PLAN["blocks"] if b["row"] == row["row"]]
            need = L.reach(SPEC, row["back"], PATH)
            self.assertLessEqual(min(b["x0"] for b in blocks), -need)
            self.assertGreaterEqual(max(b["x1"] for b in blocks), need)


class Intersections(unittest.TestCase):
    def test_footprints_keep_a_slit(self):
        gap = min(separation(a, b) for i, a in enumerate(LOTS) for b in LOTS[i + 1:])
        self.assertGreaterEqual(gap, L.SLITS[0])

    def test_corridors_between_rows_are_clear(self):
        for near, far in zip(ROWS, ROWS[1:]):
            self.assertGreaterEqual(near["back"] - far["front"], min(L.CORRIDORS))
            for lot in LOTS:
                x0, x1, y0, y1 = edges(lot)
                self.assertFalse(y0 < near["back"] and y1 > far["front"], lot)

    def test_cross_streets_clear_and_aligned_in_open_rows(self):
        for row in OPEN:
            blocks = sorted((b for b in PLAN["blocks"] if b["row"] == row["row"]), key=lambda b: b["x0"])
            for a, b in zip(blocks, blocks[1:]):
                street = [c for c in PLAN["crossings"] if c["x0"] == a["x1"] and c["x1"] == b["x0"]]
                self.assertEqual(len(street), 1, (a, b))
                self.assertIn(street[0]["x1"] - street[0]["x0"], L.CROSS_WIDTHS)
            for c in PLAN["crossings"]:
                for lot in BY_ROW[row["row"]]:
                    x0, x1, _, _ = edges(lot)
                    self.assertFalse(x0 < c["x1"] and x1 > c["x0"], (c, lot))

    def test_closed_row_ends_every_cross_street_with_one_building(self):
        row = CLOSED[0]
        for c in PLAN["crossings"]:
            if (c["x0"] + c["x1"]) / 2 > row["extent"] or (c["x0"] + c["x1"]) / 2 < -row["extent"]:
                continue
            ends = [lot for lot in BY_ROW[row["row"]] if edges(lot)[0] < c["x0"] and edges(lot)[1] > c["x1"]]
            self.assertEqual(len(ends), 1, c)

    def test_street_wall_and_flush_corners(self):
        openings = {(p["x0"], p["x1"]) for p in PLAN["passages"]}
        for block in PLAN["blocks"]:
            members = sorted((lot for lot in LOTS if lot["id"] in block["lots"]), key=lambda lot: lot["x"])
            for lot in members:
                self.assertEqual(edges(lot)[3], block["front"] - block["setbacks"].get(lot["id"], 0), lot)
            self.assertEqual(edges(members[0])[0], block["x0"])
            self.assertEqual(edges(members[-1])[1], block["x1"])
            for a, b in zip(members, members[1:]):
                gap = (edges(a)[1], edges(b)[0])
                self.assertTrue(L.SLITS[0] <= gap[1] - gap[0] <= L.SLITS[1] or gap in openings, gap)


class Density(unittest.TestCase):
    def test_block_coverage_within_25_percent_of_median(self):
        shares = []
        for block in PLAN["blocks"]:
            area = (block["x1"] - block["x0"]) * (block["front"] - block["back"])
            shares.append(sum(lot["width"] * lot["depth"] for lot in LOTS if lot["id"] in block["lots"]) / area)
        median = statistics.median(shares)
        self.assertLessEqual(max(abs(s - median) / median for s in shares), 0.25)

    def test_lots_per_frontage_within_25_percent_of_row_median(self):
        for row in ROWS:
            rates = [len(b["lots"]) / (b["x1"] - b["x0"]) * 100 for b in PLAN["blocks"] if b["row"] == row["row"]]
            median = statistics.median(rates)
            self.assertLessEqual(max(abs(r - median) / median for r in rates), 0.25, (row["row"], rates))


class Reflection(unittest.TestCase):
    def test_no_frame_sees_past_the_city(self):
        self.assertEqual({f: v for f, v in VOIDS.items() if v}, {})

    def test_an_intersection_is_open_in_every_frame(self):
        frames = {f for f, found in OPENINGS.items() if any(in_cross_street(x) for _, _, x in found)}
        self.assertEqual(frames, set(range(1, SPEC["frames"] + 1)))

    def test_deeper_rows_show_through_the_street_wall(self):
        share = statistics.mean(sum(b - a for a, b, _ in found) for found in OPENINGS.values())
        self.assertTrue(0.05 < share < 0.6, share)


def setback_lots(plan):
    return {ident: s for block in plan["blocks"] for ident, s in block["setbacks"].items()}


def review(plan, frame, glass_y=0.0):
    return V.metrics(SPEC, plan["lots"], frame, PATH, glass_y)


class Round2(unittest.TestCase):
    """Visible intervals of row 0: one passage beside the hero view and two setbacks."""

    def test_round_one_plan_is_preserved(self):
        import hashlib
        self.assertEqual(hashlib.sha256(json.dumps(ROUND1["lots"]).encode()).hexdigest(), ROUND1_SHA256)
        self.assertEqual(ROUND1["passages"], [])
        self.assertEqual(setback_lots(ROUND1), {})

    def test_six_fields_numeric_ids_and_only_row_0_changes(self):
        self.assertEqual([lot["id"] for lot in LOTS], [lot["id"] for lot in ROUND1["lots"]])
        changed = {a["id"] for a, b in zip(ROUND1["lots"], LOTS) if a != b}
        passage = PLAN["passages"][0]
        self.assertEqual(changed, {i for b in PLAN["blocks"] if (b["row"], b["column"]) == (0, passage["column"])
                                   for i in b["lots"]})
        for lot in LOTS:
            self.assertEqual(list(lot), list(L.KEYS))
            self.assertLess(lot["y"], -60)

    def test_one_passage_open_to_the_next_row(self):
        self.assertEqual(len(PLAN["passages"]), 1)
        p = PLAN["passages"][0]
        self.assertEqual((p["row"], p["x1"] - p["x0"]), (0, L.PASSAGE))
        self.assertEqual((p["x0"], p["x1"]), (round(p["x0"]), round(p["x1"])))
        for lot in LOTS:
            x0, x1, y0, y1 = edges(lot)
            self.assertFalse(x0 < p["x1"] and x1 > p["x0"] and y1 > ROWS[1]["front"], lot)
        behind = [lot for lot in BY_ROW[1] if edges(lot)[0] < p["x1"] and edges(lot)[1] > p["x0"]]
        self.assertTrue(behind)
        x, y, slope = L.hero_sight(SPEC, PATH)[L.HERO_FRAMES[0]]
        for g in L.continuity(SPEC)["glass_y"]:
            for edge in (p["front"], p["back"]):
                self.assertTrue(p["x0"] < x + slope * (2 * g - edge - y) < p["x1"])

    def test_two_different_setbacks_on_the_kept_build_line(self):
        front = L.continuity(SPEC)["first_front_y"]
        self.assertEqual(front, -58.0)
        pushed = setback_lots(PLAN)
        self.assertEqual(sorted(pushed.values()), sorted(s for s in L.SETBACKS if s))
        self.assertEqual(len(set(pushed.values())), 2)
        for lot in BY_ROW[0]:
            self.assertEqual(edges(lot)[3], front - pushed.get(lot["id"], 0.0))
        self.assertEqual(max(edges(lot)[3] for lot in LOTS), front)
        for ident, s in pushed.items():
            lot = next(l for l in LOTS if l["id"] == ident)
            x0, x1, _, _ = edges(lot)
            for other in LOTS:
                ox0, ox1, oy0, oy1 = edges(other)
                self.assertFalse(other is not lot and ox0 < x1 and ox1 > x0 and oy1 > front - s and oy0 < front)

    def test_traversal_order_does_not_matter(self):
        import random
        shuffled = lambda items: random.Random(7).sample(items, len(items))
        for order in (lambda items: items[::-1], shuffled):
            other = L.plan(SPEC, order=order)
            self.assertEqual(other["lots"], LOTS)
            self.assertEqual(other["blocks"], PLAN["blocks"])
            self.assertEqual(other["passages"], PLAN["passages"])

    def test_old_and_new_schema_give_the_same_city(self):
        old = {k: v for k, v in SPEC.items() if k != "continuity"}
        new = dict(old, continuity={"street": dict(L.FALLBACK["street"]), "glass_y": L.FALLBACK["glass_y"],
                                    "hero": L.FALLBACK["hero"]})
        self.assertEqual(L.continuity(old), L.continuity(new))
        self.assertEqual(L.layout(old), L.layout(new))
        self.assertEqual(L.layout(old), LOTS)

    def test_band_is_no_longer_one_strip_at_115_and_279(self):
        for frame in (115, 279):
            before, after = review(ROUND1, frame), review(PLAN, frame)
            self.assertGreater(before["row0"], 0.70)
            self.assertLess(after["row0"], before["row0"] - 0.20, frame)
            self.assertLess(after["one_scale"], 0.60, frame)
            self.assertGreater(len(after["steps"]), len(before["steps"]))
            self.assertGreater(statistics.mean(after["steps"]), 2 * statistics.mean(before["steps"]))

    def test_hero_sees_a_farther_second_plan(self):
        row1 = 2 * min(L.continuity(SPEC)["glass_y"]) - ROWS[1]["front"] - PATH[249][1]
        for frame in L.HERO_FRAMES:
            for g in L.continuity(SPEC)["glass_y"]:
                before, after = review(ROUND1, frame, g)["hero"], review(PLAN, frame, g)["hero"]
                self.assertLess(before["nearest"], 61)
                self.assertGreater(after["nearest"], 70, (frame, g))
        self.assertGreaterEqual(review(PLAN, 250)["hero"]["median"], row1 - 0.5)

    def test_start_keeps_near_and_far_scales(self):
        for frame in range(1, 82, 10):
            before, after = review(ROUND1, frame), review(PLAN, frame)
            self.assertGreaterEqual(after["contrast"], before["contrast"] - 1e-9, frame)
            build_line = -L.continuity(SPEC)["first_front_y"] - PATH[frame - 1][1]   # mirrored depth
            _, _, depths = V.band_share(V.View(SPEC, LOTS, PATH[frame - 1]))
            self.assertLess(abs(V.quantile(depths, 0.1) - build_line), 1.0, frame)
            self.assertGreater(V.quantile(depths, 0.9) / V.quantile(depths, 0.1), 1.6, frame)

    def test_glass_layers_agree(self):
        for frame in V.FRAMES:
            a, b = (review(PLAN, frame, g) for g in L.continuity(SPEC)["glass_y"])
            self.assertLess(abs(a["row0"] - b["row0"]), 0.01)
            if a["hero"]:
                self.assertLess(abs(a["hero"]["nearest"] - b["hero"]["nearest"]), 0.1)

    def test_view_model_matches_the_contract_camera(self):
        top_camera = max(z for _, _, z, _ in PATH)
        self.assertGreater(L.continuity(SPEC)["ground_z"] + min(lot["height"] for lot in LOTS), top_camera)
        for frame in (1, 115, 250, 288):
            view = V.View(SPEC, LOTS, PATH[frame - 1])
            x, y, z, shift = PATH[frame - 1]
            for edge in SPEC["panes"]["edges"]:
                self.assertAlmostEqual(view.u((edge - x) / (-y)), CONTRACT.screen_x(frame, edge), places=12)
            if hasattr(CONTRACT, "project"):
                for lot in LOTS[:20]:
                    x0, x1, y0, y1 = edges(lot)
                    corner = (x0, y1, view.ground + lot["height"])
                    u, v = CONTRACT.project(frame, corner, mirror=True)
                    self.assertAlmostEqual(view.u((x0 - x) / (-y1 - y)), u, places=12)
                    self.assertAlmostEqual(view.v(-y1 - y, corner[2]), v, places=12)


class Round3(unittest.TestCase):
    """The city in the hero ball during the close-up 289...432, traced through the sphere."""

    @classmethod
    def setUpClass(cls):
        cls.round2 = L.plan(SPEC, setbacks=L.ROUND2_SETBACKS)
        cls.now = {f: V.sphere_summary(SPEC, PLAN, f, PATH) for f in V.CLOSEUP}
        cls.before = V.sphere_summary(SPEC, cls.round2, 432, PATH)
        cls.first = V.sphere_summary(SPEC, ROUND1, 432, PATH)

    def test_control_ray_of_the_brief(self):
        hit, d = V.sphere_ray(SPEC, V.closeup_camera(SPEC, 432, PATH), 0.47, 0.50)
        t = (-58 - hit[1]) / d[1]
        self.assertAlmostEqual(hit[0] + d[0] * t, -4.47, delta=0.01)
        self.assertAlmostEqual(hit[2] + d[2] * t, 3.52, delta=0.01)

    def test_close_up_camera_follows_the_shared_move(self):
        hero = L.continuity(SPEC)["hero"]["center"]
        eye, forward, shift, lens = V.closeup_camera(SPEC, 288, PATH)
        self.assertEqual((eye, forward, shift, lens), (PATH[287][:3], (0.0, 1.0, 0.0), PATH[287][3], 32))
        eye, forward, shift, lens = V.closeup_camera(SPEC, 432, PATH)
        self.assertLess(math.dist(eye, (3.465, 1.842, 1.36)), 1e-12)
        self.assertEqual((round(shift, 12), lens), (0.0, 51))
        aim = [h - e for h, e in zip(hero, eye)]
        self.assertLess(math.dist(forward, [c / math.hypot(*aim) for c in aim]), 1e-12)
        last = (math.inf, 0)
        for f in range(289, 433):
            eye, _, _, lens = V.closeup_camera(SPEC, f, PATH)
            self.assertLess(math.dist(eye, hero), last[0])
            self.assertGreaterEqual(lens, last[1])
            last = (math.dist(eye, hero), lens)
        inside = [f for f in range(289, 433) if V.closeup_camera(SPEC, f, PATH)[0][1] > max(L.continuity(SPEC)["glass_y"])]
        self.assertEqual(inside[0], 343)

    @unittest.skipUnless((ROOT / "core" / "extension.py").exists(), "core/extension.py only exists on the round-3 base")
    def test_matches_core_extension(self):
        sys.path.insert(0, str(ROOT / "core"))
        try:
            import extension
        finally:
            sys.path.pop(0)
        for f in range(1, 433):
            mine = V.closeup_camera(SPEC, f, PATH)
            ref = extension.camera_at(f)
            self.assertLess(max(math.dist(mine[0], ref[0]), math.dist(mine[1], ref[1]),
                                abs(mine[2] - ref[2]), abs(mine[3] - ref[3])), 1e-12)
        for f in V.CLOSEUP:
            camera = V.closeup_camera(SPEC, f, PATH)
            for u in (0.43, 0.47, 0.53):
                for v in (0.42, 0.47, 0.53):
                    mine, ref = V.sphere_ray(SPEC, camera, u, v), extension.reflection_ray(f, u, v)
                    self.assertLess(math.dist(mine[0], ref[0]) + math.dist(mine[1], ref[1]), 1e-12)

    def test_reflection_regression_at_432(self):
        m = self.now[432]
        expected = {"row0": 0.257, "row1": 0.187, "deeper": 0.289, "sky": 0.108, "street": 0.146, "void": 0.0}
        for kind, share in expected.items():
            self.assertAlmostEqual(m["share"].get(kind, 0.0), share, delta=0.015, msg=kind)
        self.assertEqual([i for i, _, _ in m["nearest"]], [15002, 14904, 15003])
        for (_, d, _), want in zip(m["nearest"], (60.4, 67.8, 70.8)):
            self.assertAlmostEqual(d, want, delta=0.3)
        self.assertLess(m["share"]["row0"], self.first["share"]["row0"] - 0.05)

    def test_accent_is_free_on_the_second_plan(self):
        a = self.now[432]["accent"]
        self.assertEqual((a["kind"], a["id"]), ("row1", 25001))
        self.assertGreater(a["free"], self.before["accent"]["free"] + 0.5)
        self.assertGreater(self.before["accent"]["free"], self.first["accent"]["free"])
        self.assertGreaterEqual(a["free"], 5.5)
        self.assertGreaterEqual(a["pixels"], 40)
        self.assertGreaterEqual(a["angle"], 20.0)

    def test_second_plan_and_a_receding_street_stay_visible(self):
        for f in (384, 408, 432):
            m = self.now[f]
            self.assertGreaterEqual(m["share"]["row1"], 0.10, f)
            self.assertGreaterEqual(sum(m["receding"].values()), 5 if f == 384 else 10, f)
        self.assertEqual(self.first["receding"], {})
        self.assertGreater(sum(self.now[432]["receding"].values()), sum(self.before["receding"].values()))

    def test_no_void_in_the_ball(self):
        for f in (384, 408, 432):
            self.assertEqual(self.now[f]["share"].get("void", 0.0), 0.0, f)
        self.assertLessEqual(self.now[372]["share"].get("void", 0.0), 0.02)

    def test_external_constraints_are_counted(self):
        self.assertGreater(self.now[432]["external"]["frame"], 0)
        self.assertGreater(self.now[372]["external"]["interior"], 0)
        self.assertTrue(self.now[432]["external"]["not modelled"])

    def test_first_line_opening_against_the_main_scene(self):
        self.assertGreater(self.now[432]["opening"], 2 * self.first["opening"])
        open_main = statistics.mean(sum(b - a for a, b, _ in found) for found in OPENINGS.values())
        self.assertGreaterEqual(open_main, 0.265)

    def test_round_two_plan_rebuilt_and_only_two_lots_change(self):
        import hashlib
        self.assertEqual(hashlib.sha256(json.dumps(self.round2["lots"]).encode()).hexdigest(), ROUND2_SHA256)
        changed = {a["id"] for a, b in zip(self.round2["lots"], LOTS) if a != b}
        self.assertEqual(changed, {15001, 15002})
        self.assertEqual(len(LOTS), 88)
        for a, b in zip(self.round2["lots"], LOTS):
            self.assertEqual(a["id"], b["id"])
        corner = next(l for l in LOTS if l["id"] == 15001)
        self.assertEqual(edges(corner)[3], -58 - 16)

    def test_reverse_pass_gives_the_same_views(self):
        backward = {f: V.sphere_summary(SPEC, PLAN, f, PATH) for f in reversed(V.CLOSEUP)}
        for f in V.CLOSEUP:
            self.assertEqual(backward[f]["counts"], self.now[f]["counts"])
            self.assertEqual(backward[f]["nearest"], self.now[f]["nearest"])
        frames = range(288, 0, -16)
        back = [V.metrics(SPEC, LOTS, f, PATH, n=96) for f in frames]
        fore = [V.metrics(SPEC, LOTS, f, PATH, n=96) for f in reversed(list(frames))]
        self.assertEqual(back, fore[::-1])


class Round4(unittest.TestCase):
    """Far plane in the ball, band u 0.41-0.55, v 0.39-0.58, frames 372, 384, 408, 420, 432.

    The candidate correction raises two second-row houses; it is measured here and not applied,
    because it narrows the far plane of the direct view. These tests keep that check.
    """

    @classmethod
    def setUpClass(cls):
        cls.kept = [V.screening_summary(SPEC, PLAN, f, PATH) for f in V.SCREENING]
        cls.candidate_plan = L.plan(SPEC, lift=L.SECOND_ROW_CANDIDATE)
        cls.candidate = [V.screening_summary(SPEC, cls.candidate_plan, f, PATH) for f in V.SCREENING]

    def test_geometry_kept_from_round_three(self):
        import hashlib
        self.assertEqual(hashlib.sha256(json.dumps(LOTS).encode()).hexdigest(), ROUND3_SHA256)
        self.assertEqual(len(LOTS), 88)
        corner, near = (next(l for l in LOTS if l["id"] == i) for i in (15001, 15002))
        self.assertEqual((edges(corner)[3], corner["depth"], edges(near)[3], near["depth"]), (-74.0, 10.0, -58.0, 25.0))

    def test_found_spot_second_row_line_over_the_near_facade(self):
        for m in self.kept[:2]:                     # 372 and 384: a one- or two-pixel line
            low, _, tall, seen = m["clearance"]
            self.assertLessEqual(low, 2, m["frame"])
            self.assertLess(tall, seen / 2, m["frame"])
        for m in self.kept[2:]:
            self.assertGreaterEqual(m["clearance"][0], 3, m["frame"])

    def test_candidate_fixes_the_ball_but_costs_the_direct_view(self):
        self.assertLessEqual(len(L.SECOND_ROW_CANDIDATE), 2)
        changed = {(a["id"], key) for a, b in zip(LOTS, self.candidate_plan["lots"]) for key in L.KEYS if a[key] != b[key]}
        self.assertEqual(changed, {(i, "height") for i in L.SECOND_ROW_CANDIDATE})
        for m in self.candidate:
            low, _, tall, seen = m["clearance"]
            self.assertGreaterEqual(low, 4, m["frame"])
            self.assertEqual(tall, seen, m["frame"])
        kept_steps = {f: min(V.metrics(SPEC, LOTS, f, PATH)["steps"]) for f in (1, 81)}
        cand_steps = {f: min(V.metrics(SPEC, self.candidate_plan["lots"], f, PATH)["steps"]) for f in (1, 81)}
        for f in (1, 81):                            # second-row roofs merge in the opening of the film
            self.assertLess(cand_steps[f], kept_steps[f] / 2, f)
        for f in (173, 250, 279):                    # the far plane of the direct view narrows
            before = V.far_plane(SPEC, LOTS, f, PATH)
            after = V.far_plane(SPEC, self.candidate_plan["lots"], f, PATH)
            self.assertLess(after, before * 0.9, f)

    def test_stable_gap_and_planes_on_five_frames(self):
        passage = [m["openings"]["passage"] for m in self.kept]
        self.assertEqual(passage, [6, 8, 12, 13, 13])
        self.assertEqual(min(passage), 6)
        for m in self.kept:
            rows = {}
            for ident, n in m["front"] + m["far"]:
                rows[ident // 10000 - 1] = rows.get(ident // 10000 - 1, 0) + n
            self.assertEqual(sum(1 for n in rows.values() if n >= 20) + (m["sky"] >= 20), 6, m["frame"])
        for m, want in zip(self.kept, (1.49, 2.14, 2.93, 3.04, 3.01)):
            self.assertAlmostEqual(m["planes"], want, delta=0.01)

    def test_quiet_place_around_the_accent_at_432(self):
        last = self.kept[-1]
        a = last["accent"]
        self.assertEqual((a["kind"], a["id"], a["pixels"]), ("row1", 25001, 48))
        self.assertAlmostEqual(a["free"], 5.7, delta=0.1)
        self.assertEqual(last["quiet"], [(34903, 25001)])

    def test_front_and_far_groups_at_432(self):
        last = self.kept[-1]
        self.assertEqual([i for i, _ in last["front"][:5]], [15002, 14904, 15003, 15001, 14903])
        self.assertEqual([i for i, _ in last["far"][:3]], [34901, 25001, 24903])
        self.assertTrue(all(i // 10000 >= 2 for i, _ in last["far"]))
        self.assertGreater(last["sky"], 2000)

    def test_direct_view_kept_at_115_and_173(self):
        for f, row0, one in ((115, 0.683, 0.388), (173, 0.450, 0.369)):
            m = V.metrics(SPEC, LOTS, f, PATH)
            self.assertAlmostEqual(m["row0"], row0, delta=0.005, msg=f)
            self.assertAlmostEqual(m["one_scale"], one, delta=0.005, msg=f)

    def test_reverse_pass_on_five_frames(self):
        backward = [V.screening_summary(SPEC, PLAN, f, PATH) for f in reversed(V.SCREENING)][::-1]
        for a, b in zip(self.kept, backward):
            for key in ("front", "far", "sky", "planes", "clearance", "openings", "slits"):
                self.assertEqual(a[key], b[key], (a["frame"], key))


def summary():
    shares = [sum(l["width"] * l["depth"] for l in LOTS if l["id"] in b["lots"])
              / ((b["x1"] - b["x0"]) * (b["front"] - b["back"])) for b in PLAN["blocks"]]
    median = statistics.median(shares)
    gap = min(separation(a, b) for i, a in enumerate(LOTS) for b in LOTS[i + 1:])
    share = statistics.mean(sum(b - a for a, b, _ in found) for found in OPENINGS.values())
    widest = min(max((b - a for a, b, x in found if in_cross_street(x)), default=0) for found in OPENINGS.values())
    return (f"{len(LOTS)} lots, {len(PLAN['blocks'])} blocks, {len(ROWS)} rows; "
            f"heights {min(l['height'] for l in LOTS):.0f}-{max(l['height'] for l in LOTS):.0f} m; "
            f"min slit {gap:.0f} m; coverage median {median:.3f}, worst {max(abs(s - median) / median for s in shares):.1%}; "
            f"{len(PATH)} frames: {sum(1 for v in VOIDS.values() if v)} with holes past the city, "
            f"street wall open {share:.1%} of the width on average, "
            f"narrowest cross-street opening {widest:.1%}")


if __name__ == "__main__":
    print(summary())
    unittest.main()
