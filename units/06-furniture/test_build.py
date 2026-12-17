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
_mspec = importlib.util.spec_from_file_location("unit_06_measure", HERE / "measure.py")
M = importlib.util.module_from_spec(_mspec)
_mspec.loader.exec_module(M)

ROOM = dict(x=(-6.0, 6.0), y=(0.0, 5.6), z=(0.0, 3.1))
SPEC = dict(seed=1729, room=ROOM)
# spec.continuity from the round 2 base; the old base has none and must still build.
CONTINUITY = {
    "island": {"x": [-3.5, -0.9], "y": [3.0, 4.3], "top_z": 0.92},
    "sofa": {"x": [-0.58, 2.38], "y": [3.02, 4.40], "seat_z": 0.37, "back_z": 0.70},
    "table": {"center_xy": [1.2, 2.0], "size_xy": [1.16, 0.68], "top_z": 0.40, "corner_radius": 0.24},
    "tree": {"center": [3.65, 2.75, 0], "height": 2.36, "radius": 0.82},
    "hero": {"center": [3.40, 2.38, 1.34], "radius": 0.085},
}
SPEC_R2 = dict(SPEC, continuity=CONTINUITY)
GOLD = (0.82, 0.52, 0.18)  # polished gold of the pilot hero ball, for the darker-accent check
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
                self.assertEqual(chi, 0 if p["welt"] or p.get("ring") else 2, p["name"])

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

    def test_finish_has_island_and_console_only(self):
        self.assertTrue(FINISH)
        self.assertEqual({p["group"] for p in FINISH}, {"island", "console"})
        self.assertEqual({p["group"] for p in HOME},
                         {"island", "console", "sofa", "table", "detail", "relief", "lamp"})

    def test_island_and_console_identical_in_finish_and_home(self):
        for group in ("island", "console"):
            self.assertEqual(digest([p for p in HOME if p["group"] == group]),
                             digest([p for p in FINISH if p["group"] == group]), group)

    def test_deterministic_and_seed_only_moves_details(self):
        self.assertEqual(digest(U.plan("home")), digest(HOME))
        other = U.plan("home", seed=99)
        for group in ("island", "sofa", "table"):
            self.assertEqual(digest([p for p in other if p["group"] == group]),
                             digest([p for p in HOME if p["group"] == group]), group)

    def test_three_asymmetric_details(self):
        details = {p["object"] for p in HOME if p["group"] == "detail"}
        kinds = {name.split("_")[1] for name in details}
        self.assertEqual(kinds, {"throw", "book", "bookmark", "mug", "pillow"})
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
        everything = [v for p in HOME for v in p["verts"]]
        # The strip x > 2.7 stays free wherever y < 4.9; only the wall console passes behind.
        self.assertFalse([v for v in everything if v[0] > U.TREE_STRIP_X and v[1] < 4.9])
        lo, hi = U.bounds(everything)
        self.assertGreaterEqual(lo[0], ROOM["x"][0] + 0.5)
        self.assertLessEqual(hi[1], ROOM["y"][1] + EPS)
        self.assertGreaterEqual(lo[1], 1.0)
        self.assertLessEqual(hi[2], 2.47 + EPS)
        self.assertGreaterEqual(lo[2], -EPS)
        tree = CONTINUITY["tree"]
        r2 = (tree["radius"] + 0.05) ** 2
        self.assertFalse([v for v in everything
                          if (v[0] - tree["center"][0]) ** 2 + (v[1] - tree["center"][1]) ** 2 < r2])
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


def tris(parts):
    return sum(len(f) - 2 for p in parts for f in p["faces"])


class Round2(unittest.TestCase):
    def test_console_box_groove_and_milled_edge(self):
        c, box = BY_NAME["06_console"], U.CONSOLE
        lo, hi = U.bounds(c["verts"])
        for k, axis in enumerate("xyz"):
            self.assertAlmostEqual(lo[k], box[axis][0], places=6)
            self.assertAlmostEqual(hi[k], box[axis][1], places=6)
        front, gz = lo[1], box["z"][1] - box["groove"][0]
        # Deepest point of the groove band on the room side: its inner face, gd behind the front.
        x0, x1 = box["x"][0] + box["plan_r"] - 1e-6, box["x"][1] - box["plan_r"] + 1e-6
        groove = [v for v in c["verts"] if abs(v[2] - gz) <= 0.5 * box["groove"][1] and v[1] < 5.3
                  and x0 <= v[0] <= x1]
        self.assertAlmostEqual(max(v[1] for v in groove) - front, box["groove"][2], delta=0.0005)
        bottom = [v for v in c["verts"] if abs(v[2] - box["z"][0]) < 1e-9 and v[1] < 5.3]
        self.assertAlmostEqual(min(v[1] for v in bottom) - front, box["chamfer"], delta=0.0015)
        self.assertAlmostEqual(U.WALL_Y - hi[1], 0.02, places=6)
        self.assertGreater(lo[1], 4.9)

    def test_relief_layers_and_air_above_sofa(self):
        relief = [p for p in HOME if p["group"] == "relief"]
        pts = [v for p in relief for v in p["verts"]]
        lo, hi = U.bounds(pts)
        self.assertGreaterEqual(lo[0], 0.40 - EPS)
        self.assertLessEqual(hi[0], 2.25 + EPS)
        self.assertGreaterEqual(lo[2], 0.98 - EPS)
        self.assertLessEqual(hi[2], 2.47 + EPS)
        self.assertLessEqual(hi[1], U.WALL_Y)
        self.assertGreater(hi[1], U.WALL_Y - 0.0005)
        self.assertGreater(lo[1], U.WALL_Y - 0.08)
        planes = [p for p in relief if p["material"] == "06_matte" and "pins" not in p["name"]]
        self.assertTrue(3 <= len(planes) <= 5)
        fronts = {round(min(v[1] for v in p["verts"]), 4) for p in planes + [BY_NAME["06_relief_disc"]]}
        self.assertGreaterEqual(len(fronts), 4)
        soft = [v for p in HOME if p["name"].startswith(("06_sofa_back", "06_pillow")) for v in p["verts"][::5]]
        for f in (250, 279, 288):
            bottom = max(M.project(f, v)[1] for v in pts[::5])
            top = min(M.project(f, v)[1] for v in soft)
            self.assertGreater((top - bottom) * M.HEIGHT, 25.0, f)

    def test_relief_accent_darker_than_hero_ball(self):
        lum = lambda c: 0.2126 * c[0] + 0.7152 * c[1] + 0.0722 * c[2]
        bronze = U.ACCENTS["06_bronze"]
        self.assertLess(lum(bronze["base"]), 0.5 * lum(GOLD))
        self.assertGreater(bronze["roughness"], 0.3)
        self.assertGreaterEqual(U.ACCENTS["06_matte"]["roughness"], 0.85)

    def test_lamp_body_only(self):
        diff = BY_NAME["06_lamp_diffuser"]
        lo, hi = U.bounds(diff["verts"])
        centre = tuple(0.5 * (a + b) for a, b in zip(lo, hi))
        self.assertLess(math.dist(centre, (2.64, 4.40, 1.63)), 0.02)
        lamp = [v for p in HOME if p["group"] == "lamp" for v in p["verts"]]
        self.assertLessEqual(max(v[0] for v in lamp), U.TREE_STRIP_X)
        self.assertAlmostEqual(U.bounds(BY_NAME["06_lamp_base"]["verts"])[0][2], 0.0, delta=EPS)
        self.assertTrue(diff["ring"])
        self.assertNotIn("emission", U.ACCENTS["06_opal"])

    def test_sofa_uneven_fill_sag_and_seams(self):
        spread_l, top_l, _ = M.top_line(BY_NAME["06_sofa_back_L"])
        spread_r, top_r, _ = M.top_line(BY_NAME["06_sofa_back_R"])
        self.assertGreater(spread_r - spread_l, 5.0)
        self.assertGreater(top_l - top_r, 0.003)
        self.assertLess(abs(top_l - CONTINUITY["sofa"]["back_z"]), 0.012)
        seat_l = U.bounds(BY_NAME["06_sofa_seat_L"]["verts"])[1][2]
        seat_r = U.bounds(BY_NAME["06_sofa_seat_R"]["verts"])[1][2]
        self.assertGreater(seat_r - seat_l, 0.003)
        self.assertLess(abs(seat_r - CONTINUITY["sofa"]["seat_z"]), 0.005)
        # Seam tension: the top welt is pulled in and out along the seam instead of running
        # as a ruled offset of the cushion outline.
        seat = BY_NAME["06_sofa_seat_R"]["solid"]
        cord = BY_NAME["06_sofa_seat_R_welt"]["verts"]
        offsets = []
        for i in range(0, len(cord), 10):
            c = [sum(cord[i + j][k] for j in range(10)) / 10 for k in range(3)]
            local = U._apply(U._transpose(seat["rot"]), U._sub(c, seat["loc"]))
            if local[2] > 0.1:
                dx, dy = abs(local[0]) - seat["spine"][0], abs(local[1]) - seat["spine"][1]
                offsets.append(math.hypot(max(dx, 0.0), max(dy, 0.0)))
        self.assertGreater(max(offsets) - min(offsets), 0.0015)

    def test_pillows_round_and_irregular(self):
        for name in ("pillow_A", "pillow_B"):
            m = M.pillow_softness(BY_NAME["06_" + name], BY_NAME["06_%s_welt" % name])
            self.assertGreater(m["concavity"], 0.03, name)
            self.assertGreater(m["corner_spread"], 0.005, name)
            self.assertLess(m["flat_share_8deg"], 0.16, name)
        rng = lambda: U._rng(1, "x")
        plain = U.pillow_shape(0.2, 0.13, rng(), "stuffed")((0.0, 0.2, 0.0))
        chopped = U.pillow_shape(0.2, 0.13, rng(), "stuffed", chop=0.12)((0.0, 0.2, 0.0))
        self.assertGreater(plain[1] - chopped[1], 0.02)

    def test_throw_rolls_over_cord_into_uneven_folds(self):
        f = M.folds(BY_NAME["06_throw"])
        self.assertIn(f["folds"], (2, 3))
        self.assertGreater(max(f["widths_m"]) / min(f["widths_m"]), 1.5)
        # Round 3 asks for two short folds instead of three long ones: the hem keeps its
        # 70 mm slant and must lift where each fold takes up cloth (was: total rise > 75 mm).
        self.assertGreater(f["hem_rise_mm"], 65.0)
        self.assertTrue(f["hem_lift_mm"] and min(f["hem_lift_mm"]) > 8.0, f)
        gaps = M.throw_gaps(U, BY_NAME["06_throw"], BY_NAME)
        for zone in ("arm top", "outer face"):
            self.assertGreaterEqual(gaps[zone]["min_mm"], 1.0, zone)
            self.assertLessEqual(gaps[zone]["min_mm"], 3.0, zone)
        self.assertLessEqual(gaps["outer face"]["median_mm"], 8.0)

    def test_bookmark_and_mug_handle(self):
        r = BY_NAME["06_bookmark"]
        lo = U.bounds(r["verts"])[0]
        self.assertGreaterEqual(lo[2], U.TABLE["top"] - EPS)
        self.assertLess(lo[2], U.TABLE["top"] + 0.0005)
        self.assertEqual(max(U.inside(BY_NAME["06_table_top"]["solid"], v) for v in r["verts"]), 0.0)
        mug = BY_NAME["06_mug"]["solid"]["rot"]
        loop_normal = U._apply(mug, (0.0, 1.0, 0.0))
        self.assertGreater(abs(loop_normal[1]), math.cos(math.radians(15.0)))

    def test_continuity_guard_old_and_new_base(self):
        U._check_continuity(SPEC)
        U._check_continuity(SPEC_R2)
        moved = dict(CONTINUITY, sofa=dict(CONTINUITY["sofa"], x=[-0.50, 2.38]))
        with self.assertRaises(ValueError):
            U._check_continuity(dict(SPEC, continuity=moved))
        ctx = context("finish")
        ctx.update(spec=SPEC_R2, exposure=-1.05)
        self.assertTrue(U.build(ctx))

    def test_compared_variants_still_build_closed(self):
        for attr, value, name in (("PILLOW_STYLE", "dome", "06_pillow_B"), ("THROW_STYLE", "waves", "06_throw"),
                                  ("TABLE_EDGE_STYLE", "A", "06_table_top")):
            old = getattr(U, attr)
            setattr(U, attr, value)
            try:
                part = next(p for p in U.plan("home") if p["name"] == name)
            finally:
                setattr(U, attr, old)
            edges = Counter((f[i], f[(i + 1) % len(f)]) for f in part["faces"] for i in range(len(f)))
            self.assertTrue(all(edges.get((b, a)) == 1 for (a, b) in edges), name)

    def test_triangle_budget(self):
        self.assertLess(tris(HOME), 200000)
        hidden = [p for p in HOME if p["name"].startswith(("06_table_leg", "06_table_foot"))]
        self.assertLess(tris(hidden), 2720)


def _nearest(points, cell=0.01):
    grid = defaultdict(list)
    for p in points:
        grid[tuple(int(math.floor(c / cell)) for c in p)].append(p)

    def query(q, reach=1):
        key = tuple(int(math.floor(c / cell)) for c in q)
        best = float("inf")
        for dx in range(-reach, reach + 1):
            for dy in range(-reach, reach + 1):
                for dz in range(-reach, reach + 1):
                    for p in grid.get((key[0] + dx, key[1] + dy, key[2] + dz), ()):
                        best = min(best, math.dist(p, q))
        return best
    return query


class Round3(unittest.TestCase):
    """Round 3: contact, load print, pillow face, two-layer throw, lamp fixing, relief."""

    def local_seat(self, v):
        seat = BY_NAME["06_sofa_seat_R"]["solid"]
        return U._apply(U._transpose(seat["rot"]), U._sub(v, seat["loc"]))

    def test_near_seat_load_print_is_asymmetric_and_within_allowance(self):
        seat = BY_NAME["06_sofa_seat_R"]
        local = [self.local_seat(v) for v in seat["verts"]]
        top = max(p[2] for p in local)
        cx, cy = U.IMPRINT["centre"]
        region = [p for p in local if math.hypot(p[0] - cx, p[1] - cy) < 0.25 and p[2] > 0.12]
        deepest = min(region, key=lambda p: p[2])
        depth = top - deepest[2]
        self.assertGreater(depth, 0.015)
        self.assertLess(depth, 0.025)  # allowance: one seventh of the 175 mm cushion
        # Asymmetric: the deepest point sits off the nominal centre along the long axis.
        self.assertGreater(math.hypot(deepest[0] - cx, deepest[1] - cy), 0.025)
        # The front roll dips in front of the print: the top welt is lower there.
        cord = BY_NAME["06_sofa_seat_R_welt"]["verts"]
        front = [self.local_seat([sum(cord[i + j][k] for j in range(10)) / 10 for k in range(3)])
                 for i in range(0, len(cord), 10)]
        front = [c for c in front if c[2] > 0.1 and c[1] < -0.5]
        near = min(c[2] for c in front if abs(c[0] - cx) < 0.06)
        far = max(c[2] for c in front if c[0] > 0.4)
        self.assertGreater(far - near, 0.003)
        self.assertAlmostEqual(min(p[2] for p in local), 0.0, places=6)

    def test_pillow_face_bulges_creases_and_uneven_corners(self):
        f = U.PILLOW_FACE
        half, thick = 0.20, 0.13
        warp = U.pillow_shape(half, thick, U._rng(7, "x"), "stuffed", face=f)
        front, back = warp((0.0, 0.0, 1e-3))[2], -warp((0.0, 0.0, -1e-3))[2]
        self.assertGreater(front / back, 1.3)
        cx, cy = f["corner"][0] * half, f["corner"][1] * half

        def height(angle, dist):
            a = math.radians(angle)
            return warp((cx + dist * math.cos(a), cy + dist * math.sin(a), 1e-3))[2]

        between = 0.5 * (f["creases"][0] + f["creases"][1])
        for crease in f["creases"]:
            self.assertGreater(height(between, 0.06) - height(crease, 0.06), 0.002)
        tips = [warp((sx * half, sy * half, 0.0))[1] - sy * half
                for sx, sy in ((1, 1), (-1, 1), (1, -1), (-1, -1))]
        self.assertGreater(max(tips) - min(tips), 0.006)

    def test_seams_follow_their_cushions(self):
        """No flying welts: every cord centre stays within 6 mm of its cushion surface."""
        for p in HOME:
            if not p["welt"]:
                continue
            body = BY_NAME[p["mount"]]
            near = _nearest(body["verts"])
            v = p["verts"]
            worst = max(near([sum(v[i + j][k] for j in range(10)) / 10 for k in range(3)])
                        for i in range(0, len(v), 10))
            self.assertLess(worst, 0.006, p["name"])

    def test_throw_two_layers_double_edge_and_taut_bend(self):
        throw = BY_NAME["06_throw"]
        comps = sorted(components(throw["faces"]), key=lambda c: min(min(f) for f in c))
        self.assertEqual(len(comps), 3)  # lower layer, upper layer, rounded fold
        layer = lambda c: [throw["verts"][i] for f in c for i in f]
        under, over = layer(comps[0]), layer(comps[1])
        stagger = min(v[1] for v in over) - min(v[1] for v in under)
        self.assertGreater(stagger, 0.005)
        self.assertLess(stagger, 0.012)
        # Wide taut break over the outer cord: no folds yet, so every row of the upper layer's
        # outer face runs straight across the width there (rows of 33 face points per ring).
        cols, ring = 33, 2 * 33 + 2 * 3
        count = len({i for f in comps[0] for i in f})
        rows = (count - 2) // ring
        spreads = []
        # Round 4 lays one edge wave over the front band (THROW_WAVE["reach"] of the width) that
        # still fades through the bend; the taut-break check now covers the rest of the cloth.
        band = U.THROW_WAVE["reach"] if U.THROW_WAVE else 0.0
        first = max(2, int(math.ceil(band * (cols - 1))) + 1)
        for height in (0.44, 0.46, 0.48):
            across = []
            for j in range(first, cols - 2):
                col = [throw["verts"][count + i * ring + j] for i in range(rows)]
                for a, b in zip(col, col[1:]):
                    if a[0] > 2.385 and b[0] > 2.385 and (a[2] - height) * (b[2] - height) <= 0 and a[2] != b[2]:
                        across.append(a[0] + (b[0] - a[0]) * (height - a[2]) / (b[2] - a[2]))
                        break
            spreads.append(max(across) - min(across))
        self.assertLess(max(spreads), 0.003, spreads)
        gaps = M.throw_gaps(U, throw, BY_NAME)
        self.assertLessEqual(gaps["seat"]["min_mm"], 3.0)
        self.assertGreaterEqual(gaps["seat"]["min_mm"], 1.0)

    def test_lamp_tube_stands_in_its_cup_and_clears_the_ball(self):
        co, ci, c0, floor, c1 = U.LAMP["cup"]
        tube = BY_NAME["06_lamp_diffuser"]
        lo, hi = U.bounds(tube["verts"])
        self.assertAlmostEqual(lo[2], floor - U.OVERLAP, places=6)
        radius = 0.5 * (hi[0] - lo[0])
        self.assertLess(radius, ci)
        self.assertGreater(radius, ci - 0.001)
        self.assertLess(c1 - lo[2], 0.03)  # the cup hides only the lowest 2 cm of the tube
        gaps = M.lamp_and_ball(HOME)
        self.assertGreater(min(gaps.values()), 30.0)

    def test_relief_elements_are_pinned_and_close_to_their_support(self):
        layers = [(c, sz, back, thick) for _, _, c, sz, _, thick, back, _ in U.RELIEF_PLANES]
        d = U.RELIEF_DISC
        layers.append((d["centre"], (2 * d["radius"],) * 2, d["back"], d["thick"]))
        for centre, size, back, thick in layers:
            pins = [pin for pin in U.RELIEF_PINS if abs(pin[0] - centre[0]) < 0.5 * size[0]
                    and abs(pin[1] - centre[1]) < 0.5 * size[1] and abs(pin[2] - back) < 1e-9]
            self.assertGreaterEqual(len(pins), 2 if size[0] > 0.3 and size[1] > 0.3 else 1, centre)
            self.assertLessEqual(back, 0.040)
        # Layers never cut into the one behind them where they overlap.
        for a in layers:
            for b in layers:
                ox = abs(a[0][0] - b[0][0]) < 0.5 * (a[1][0] + b[1][0])
                oz = abs(a[0][1] - b[0][1]) < 0.5 * (a[1][1] + b[1][1])
                if a is not b and ox and oz and a[2] > b[2]:
                    self.assertGreater(a[2] - (b[2] + b[3]), 0.0015)

    def test_closeup_camera_matches_shared_reference(self):
        # Ornament UV printed by tools/check_extension.py on the round 3 base.
        for frame, uv in ((279, (0.57699, 0.53509)), (320, (0.55813, 0.53342)),
                          (352, (0.52440, 0.51641)), (372, (0.50141, 0.50142)), (432, (0.5, 0.5))):
            u, v, _, _ = M.view(frame, M.HERO)
            self.assertAlmostEqual(u, uv[0], places=4)
            self.assertAlmostEqual(v, uv[1], places=4)

    def test_acceptance_frames_and_nearest_seam(self):
        seam = M.nearest_seam(HOME)
        self.assertEqual(sorted(seam), list(M.KEY3))
        for f, info in seam.items():
            self.assertAlmostEqual(info["px_1920"], 2 * info["px_960"], delta=0.02)
            self.assertGreater(info["px_960"], 1.0, f)
        widths = M.widths3(HOME)
        for group in ("sofa", "throw", "pillow"):
            self.assertIn(320, widths[group])

    def test_round3_triangle_budget(self):
        self.assertLess(tris(HOME), 200000)
        self.assertLess(tris(FINISH), 3000)


def round3_home():
    """The same module with the round 4 switches off reproduces commit 0dcf162 exactly."""
    wave, face = U.THROW_WAVE, U.PILLOW_FACE
    U.THROW_WAVE, U.PILLOW_FACE = None, U.PILLOW_FACE_R3
    try:
        return {p["name"]: p for p in U.plan("home")}
    finally:
        U.THROW_WAVE, U.PILLOW_FACE = wave, face


OLD = round3_home()
VIEW4 = (250, 279, 288, 320)


class Round4(unittest.TestCase):
    """Round 4: heavy contact fold on the light pillow, one edge wave on the throw."""

    def test_choice_of_pillow_and_edge_by_projection(self):
        for f in VIEW4:
            dist = {}
            for n in ("06_pillow_A", "06_pillow_B"):
                v = BY_NAME[n]["verts"]
                c = [sum(p[k] for p in v) / len(v) for k in range(3)]
                u, w, _, _ = M.view(f, c)
                dist[n] = math.hypot(u - 0.5, w - 0.5)
            self.assertLess(dist["06_pillow_B"], dist["06_pillow_A"], f)  # B is the light one
        lum = lambda c: 0.2126 * c[0] + 0.7152 * c[1] + 0.0722 * c[2]
        self.assertGreater(lum(BY_NAME["06_pillow_B"]["color"]), 3 * lum(BY_NAME["06_pillow_A"]["color"]))

    def test_pillow_heavy_fold_asymmetric_top_pressed_back(self):
        half, thick = 0.20, 0.13
        warp = U.pillow_shape(half, thick, U._rng(7, "x"), "stuffed", chop=0.12, face=U.PILLOW_FACE)
        plain = U.pillow_shape(half, thick, U._rng(7, "x"), "stuffed", chop=0.12, face=U.PILLOW_FACE_R3)
        front = lambda f, u, w: f((u * half, w * half, 1e-3))[2]
        at = U.PILLOW_FACE["fold"]["at"]
        # A valley low on the front panel, deepest on the contact side (+x)...
        dip_contact = front(plain, 0.6, at) - front(warp, 0.6, at)
        dip_far = front(plain, -0.6, at) - front(warp, -0.6, at)
        self.assertGreater(dip_contact, 0.005)
        self.assertGreater(dip_contact, 2.0 * dip_far)
        # ...with the fill sagging out below it and the lower edge hanging lower.
        self.assertGreater(front(warp, 0.6, at - 0.22), front(plain, 0.6, at - 0.22) + 0.003)
        self.assertLess(warp((0.6 * half, -half, 0.0))[1], plain((0.6 * half, -half, 0.0))[1] - 0.004)
        # Asymmetric top: the chop sits left of centre and the two top tips differ by >= 15 mm.
        tops = [(u, warp((u * half, half, 0.0))[1]) for u in [i / 20 - 1 for i in range(41)]]
        low = min(tops[5:-5], key=lambda t: t[1])
        self.assertLess(low[0], -0.1)
        self.assertGreater(abs(warp((half, half, 0.0))[1] - warp((-half, half, 0.0))[1]), 0.015)
        # Back panel pressed flatter where it leans on the back cushion.
        # (u = 0.5 stays clear of both the old central chop and the new left one.)
        back = lambda f, w: -f((0.5 * half, w * half, -1e-3))[2]
        self.assertLess(back(warp, 0.6) / back(plain, 0.6), 0.85)
        self.assertAlmostEqual(back(warp, -0.6), back(plain, -0.6), delta=0.002)

    def test_seams_stay_on_the_fabric(self):
        for n in ("pillow_A", "pillow_B"):
            sunk, total = M.seam_inside(BY_NAME["06_" + n], BY_NAME["06_%s_welt" % n])
            self.assertEqual(sunk, 0, n)
            self.assertGreater(total, 50)

    def test_throw_one_edge_wave_over_the_seat_edge(self):
        new, old = BY_NAME["06_throw"], OLD["06_throw"]
        self.assertEqual(len(new["verts"]), len(old["verts"]))
        crest = new["wave"]["crest"]
        cols, ring = 33, 72
        rows = (len({i for f in components(new["faces"])[0] for i in f}) - 2) // ring
        # Lower layer, front column (j = 0): offset from round 3 along the cloth.
        lift = [math.dist(new["verts"][i * ring], old["verts"][i * ring]) for i in range(rows)]
        s = [old["uv"][i * ring][1] if old.get("uv") else new["uv"][i * ring][1] for i in range(rows)]
        peak = max(range(rows), key=lambda i: lift[i])
        self.assertGreater(lift[peak], 0.030)
        self.assertLess(abs(s[peak] - crest), 0.10)
        maxima = [i for i in range(1, rows - 1) if lift[i] > lift[i - 1] and lift[i] >= lift[i + 1]
                  and lift[i] > 0.3 * lift[peak]]
        self.assertEqual(len(maxima), 1)  # one large wave, no grid noise
        self.assertLess(max(lift[-5:]), 0.15 * lift[peak])  # dies out down the hanging part
        # Back half of the width untouched, both layers moved together (thickness kept).
        for i in range(0, rows, 7):
            self.assertLess(math.dist(new["verts"][i * ring + cols - 1], old["verts"][i * ring + cols - 1]), 5e-4)
        # Layer thickness at the front edge: top face point j=0 against its bottom twin.
        twin = 2 * cols + 4 - 2
        for i in range(0, rows, 5):
            a = math.dist(new["verts"][i * ring], new["verts"][i * ring + twin])
            b = math.dist(old["verts"][i * ring], old["verts"][i * ring + twin])
            self.assertAlmostEqual(a, b, delta=2e-4)
        # Fibre direction: the same UVs with or without the wave, v grows along the cloth.
        self.assertEqual(new["uv"], old["uv"] if old.get("uv") else new["uv"])
        column = [new["uv"][i * ring][1] for i in range(rows)]
        self.assertTrue(all(b > a for a, b in zip(column, column[1:])))

    def test_support_contact_kept(self):
        gaps = M.throw_gaps(U, BY_NAME["06_throw"], BY_NAME)
        for zone, g in gaps.items():
            self.assertGreaterEqual(g["min_mm"], 1.0, zone)
            self.assertLessEqual(g["min_mm"], 3.0, zone)
        p = BY_NAME["06_pillow_B"]
        depths = [max(U.inside(BY_NAME[t]["solid"], v) for v in p["verts"][::2]) for t in p["leans"]]
        self.assertTrue(all(0.0 < d < 0.010 for d in depths), depths)

    def test_contour_change_in_px_at_279_and_320(self):
        for keys in (("06_pillow_B", "06_pillow_B_welt"), ("06_throw",)):
            for f in (279, 320):
                c = M.contour_change([OLD[k] for k in keys], [BY_NAME[k] for k in keys], f)
                self.assertGreaterEqual(c["max_px"], 2.5, (keys, f, c))
                self.assertLess(c["max_px"], 12.0, (keys, f, c))
        self.assertEqual(tris(HOME), tris(OLD.values()))  # displacement only, no new triangles

    def test_ornament_not_covered_and_static_reversible(self):
        self.assertEqual(M.ornament_cover(HOME, frames=range(250, 433, 9)), 0)
        self.assertEqual(digest(U.plan("home")), digest(HOME))
        forward = [M.view(f, M.HERO) for f in range(289, 433, 11)]
        backward = [M.view(f, M.HERO) for f in range(432, 288, -11)][::-1]
        self.assertEqual([M.view(f, M.HERO) for f in range(289, 433, 11)], forward)
        self.assertTrue(backward)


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
        self.order = [Socket(n) for n in names]
        super().__init__((s.name, s) for s in reversed(self.order))

    def __getitem__(self, key):
        return self.order[key] if isinstance(key, int) else super().__getitem__(key)


class Node:
    KINDS = {"ShaderNodeBsdfPrincipled": ("BSDF_PRINCIPLED", PRINCIPLED, ("BSDF",)),
             "ShaderNodeOutputMaterial": ("OUTPUT_MATERIAL", ("Surface", "Volume", "Displacement"), ()),
             "ShaderNodeObjectInfo": ("OBJECT_INFO", (), ("Location", "Color", "Alpha", "Object Index",
                                                         "Material Index", "Random")),
             "ShaderNodeBsdfTranslucent": ("BSDF_TRANSLUCENT", ("Color", "Normal", "Weight"), ("BSDF",)),
             "ShaderNodeMixShader": ("MIX_SHADER", ("Fac", "Shader", "Shader"), ("Shader",))}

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

    def test_finish_builds_island_and_console_only(self):
        ctx = context("finish")
        objects = U.build(ctx)
        self.assertEqual({o.name for o in objects}, {p["object"] for p in FINISH})
        self.assertEqual(len(ctx["bpy"].data.materials), 0)
        self.assertTrue(all(o.name.startswith(("06_island", "06_console")) for o in objects))
        console = next(o for o in objects if o.name == "06_console")
        self.assertIs(console.data.materials[0], ctx["materials"]["oak"])
        self.assertIsNotNone(console.data.custom_normals)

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
        opal = accents["06_opal"].node_tree
        self.assertTrue(any(n.type == "BSDF_TRANSLUCENT" for n in opal.nodes))
        self.assertTrue(any(a.name == "Shader" and b.name == "Surface" for a, b in opal.links))
        self.assertIs(by["06_console"].data.materials[0], library["oak"])
        self.assertEqual([m.name for m in by["06_lamp_body"].data.materials], ["lib_aluminum"])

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
