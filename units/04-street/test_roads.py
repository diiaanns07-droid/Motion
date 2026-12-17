"""Unit 04 round 5 checks without Blender: district roads from centerlines.

Synthetic, metric test districts only, placed around an arbitrary zero; no real geodata. The
strict bpy mock of test_street.py builds the layers. Run `python units/04-street/test_roads.py`.
"""
import hashlib
import importlib.util
import json
import math
import sys
import unittest
from pathlib import Path

sys.dont_write_bytecode = True
HERE = Path(__file__).resolve().parent


def _load(name, filename):
    loader = importlib.util.spec_from_file_location(name, HERE / filename)
    module = importlib.util.module_from_spec(loader)
    loader.loader.exec_module(module)
    return module


R = _load("unit04_roads", "roads.py")
TS = _load("unit04_test_street", "test_street.py")   # strict bpy mock and the round 1-4 build
U = TS.U
SPEC = TS.SPEC
X0, Y0 = 731.4, -215.8                                 # arbitrary zero of the synthetic district
# dump() of every stage built by round 4 (256b994) without a district: the old film must not move
OLD_FILM_SHA256 = "aee1f5c7bf91b374d622ca3f4ee997086d6d86dfd7a4e9f6557dfebedcc135ef"


def at(x, y, *z):
    return [X0 + x, Y0 + y, *z]


def street(cw, curb=(0.3, "estimate"), snow=(1.2, "estimate"), source="measured"):
    out = {"carriageway": [cw, source]}
    if curb is not None:
        out["curb"] = list(curb)
    if snow is not None:
        out["snow"] = list(snow)
    return out


def district(*roads, structures=()):
    return {"roads": [list(r) for r in roads], "structures": [list(s) for s in structures], "cameras": []}


def pieces_of(result, layer=None, road=None):
    return [p for p in result["pieces"] if (layer is None or p[0] == layer) and (road is None or p[1] == road)]


def area(pieces):
    return sum(R._area(p[2]) for p in pieces)


def clipped_area(pieces, nx, ny, c):
    """Area of the pieces where nx*x + ny*y >= c."""
    total = 0.0
    for p in pieces:
        part = R._tidy(R._clip(p[2], nx, ny, c))
        if part:
            total += R._area(part)
    return total


def inside(poly, x, y, eps=1e-9):
    n = len(poly)
    return all((poly[(i + 1) % n][0] - poly[i][0]) * (y - poly[i][1])
               - (poly[(i + 1) % n][1] - poly[i][1]) * (x - poly[i][0]) >= -eps for i in range(n))


def cover(result, x, y, layers=None):
    return [p[:2] for p in result["pieces"] if (layers is None or p[0] in layers) and inside(p[2], x, y)]


def mesh_signature(result):
    """Order-free text of all layer meshes: faces as sorted vertex tuples rounded to 1e-6 m."""
    out = []
    for layer, part in sorted(result["layers"].items()):
        faces = []
        for face, rid in zip(part["faces"], part["face_road"]):
            pts = [tuple(round(c, 6) for c in part["verts"][k]) for k in face]
            k = pts.index(min(pts))
            faces.append((rid, tuple(pts[k:] + pts[:k])))
        out.append((layer, sorted(faces)))
    return out


def run(ctx_extra=None, stage="home", spec=SPEC):
    """build(ctx) of the unit on the strict mock, with optional district inputs."""
    saved = {k: sys.modules.get(k) for k in ("bpy_extras", "bpy_extras.anim_utils")}
    sys.modules.update(TS.channelbag_module())
    try:
        bpy = TS.MockBpy(True, True)
        ctx = dict(bpy=bpy, scene=TS.Scene(60), stage=stage, spec=spec, collection=TS.Collection("04-street"),
                   materials={k: TS.LibraryMaterial(k) for k in SPEC["materials"]}, lots=SPEC["example_lots"],
                   root=TS.ROOT, **(ctx_extra or {}))
        ctx["result"] = U.build(ctx)
    finally:
        for key, module in saved.items():
            if module is None:
                sys.modules.pop(key, None)
            else:
                sys.modules[key] = module
    return ctx


# ---------------------------------------------------------------- synthetic districts

MAIN = ("main", "residential", [at(-40, 0), at(40, 0)])
TOWN = district(
    MAIN,
    ("side", "service", [at(0, 0), at(0, 30)]),
    ("lane", "residential", [at(40, 0), at(30, -20)]),
    ("walk", "footway", [at(-25, -12), at(-15, -2), at(-15, 9)]),
)
TOWN_W = {"main": street(7.0), "side": street(5.5, source="OSM"),
          "lane": street(5.0, snow=None),
          "walk": {"path": [1.4, "measured"], "snow": [0.5, "estimate"], "carriageway": [3.0, "estimate"]}}


class Widths(unittest.TestCase):
    def test_sources_kept_and_missing_widths_stay_unknown(self):
        result = R.road_mesh(TOWN, TOWN_W)
        rep = result["report"]
        self.assertEqual(rep["widths"]["main"]["carriageway"], {"m": 7.0, "source": "measured", "state": "used"})
        self.assertEqual(rep["widths"]["side"]["carriageway"]["source"], "OSM")
        self.assertEqual(rep["widths"]["lane"]["snow"], {"m": None, "source": None, "state": "unknown"})
        self.assertIn(("lane", "snow", "unknown"), rep["unknown"])
        self.assertEqual(pieces_of(result, "snow", "lane"), [])
        self.assertGreater(area(pieces_of(result, "curb", "lane")), 0.0)

    def test_inner_unknown_leaves_outer_band_unplaced(self):
        data = district(MAIN)
        result = R.road_mesh(data, {"main": {"carriageway": [7.0, "measured"], "snow": [1.2, "estimate"]}})
        self.assertEqual(result["report"]["widths"]["main"]["snow"]["state"], "unplaced")
        self.assertEqual(result["report"]["widths"]["main"]["curb"]["state"], "unknown")
        self.assertEqual([p[0] for p in result["pieces"]], ["carriageway"])
        self.assertAlmostEqual(area(result["pieces"]), 7.0 * 80.0, places=6)

    def test_zero_width_means_known_absent(self):
        result = R.road_mesh(district(MAIN), {"main": street(7.0, curb=(0.0, "measured"))})
        self.assertEqual(pieces_of(result, "curb"), [])
        self.assertAlmostEqual(area(pieces_of(result, "snow")), 2 * 1.2 * 80.0, places=6)
        self.assertEqual(cover(result, X0, Y0 + 3.6), [("snow", "main")])

    def test_no_widths_no_geometry(self):
        for widths in (None, {}):
            result = R.road_mesh(TOWN, widths)
            self.assertEqual(result["pieces"], [])
            self.assertEqual(sorted(r for r, band, _ in result["report"]["unknown"] if band in ("carriageway", "path")),
                             ["lane", "main", "side", "walk"])
        empty = R.road_mesh(None, None)
        self.assertEqual((empty["pieces"], empty["report"]["widths"]), ([], {}))

    def test_bare_number_is_unspecified_and_bad_values_fail(self):
        rep = R.road_mesh(district(MAIN), {"main": {"carriageway": 6.5}})["report"]
        self.assertEqual(rep["widths"]["main"]["carriageway"]["source"], "unspecified")
        for bad in ({"carriageway": [-1, "measured"]}, {"carriageway": [float("nan"), "x"]}, {"kerb": [0.2, "x"]}):
            with self.assertRaises(ValueError):
                R.road_mesh(district(MAIN), {"main": bad})

    def test_foot_types_refuse_a_carriageway(self):
        data = district(MAIN, ("walk", "footway", [at(-5, -20), at(-5, 20)]),
                        ("plaza", "pedestrian", [at(15, -20), at(15, 20)]))
        widths = {"main": street(7.0),
                  "walk": {"carriageway": [4.0, "estimate"], "path": [1.5, "measured"]},
                  "plaza": {"carriageway": [6.0, "OSM"]}}
        result = R.road_mesh(data, widths)
        rep = result["report"]
        self.assertEqual({(r, b) for r, b, _ in rep["refused"]}, {("walk", "carriageway"), ("plaza", "carriageway")})
        self.assertEqual({p[1] for p in pieces_of(result, "carriageway")}, {"main"})
        self.assertEqual(pieces_of(result, road="plaza"), [])
        self.assertGreater(area(pieces_of(result, "path", "walk")), 0.0)
        # the trodden path stops at the curb: it never lies on the carriageway or the curb
        self.assertEqual(clipped_area(pieces_of(result, "path"), 0, 1, Y0 - 3.8) -
                         clipped_area(pieces_of(result, "path"), 0, 1, Y0 + 3.8), 0.0)


class Strokes(unittest.TestCase):
    def test_zero_length_segment_does_not_break_the_band(self):
        bent = [at(-30, 0), at(0, 0), at(20, 15)]
        doubled = [at(-30, 0), at(0, 0), at(0, 0), at(0.004, 0.0), at(20, 15)]
        a = R.road_mesh(district(("r", "residential", bent)), {"r": street(6.0)})
        b = R.road_mesh(district(("r", "residential", doubled)), {"r": street(6.0)})
        self.assertEqual(mesh_signature(a), mesh_signature(b))
        self.assertEqual(b["report"]["lengths"]["r"]["zero_segments"], 2)
        for result in (a, b):
            for _, _, poly, _ in result["pieces"]:
                self.assertTrue(all(math.isfinite(c) for p in poly for c in p))

    def test_reversed_vertex_order_gives_the_same_mesh(self):
        flipped = district(*[(rid, kind, list(reversed(pts))) for rid, kind, pts in TOWN["roads"]])
        self.assertEqual(mesh_signature(R.road_mesh(TOWN, TOWN_W)), mesh_signature(R.road_mesh(flipped, TOWN_W)))

    def test_miter_keeps_width_times_length(self):
        """Clipped nowhere, a mitered band covers exactly width x centerline length."""
        pts = [at(0, 0), at(30, 0), at(45, 20), at(70, 18)]
        result = R.road_mesh(district(("r", "residential", pts)), {"r": street(6.0, curb=None, snow=None)})
        length = sum(math.dist(a, b) for a, b in zip(pts, pts[1:]))
        self.assertAlmostEqual(area(result["pieces"]), 6.0 * length, places=6)
        self.assertAlmostEqual(result["report"]["lengths"]["r"]["owned_m"], length, places=6)
        self.assertEqual(R.overlap_area(result["pieces"]), 0.0)

    def test_narrow_angle_limits_the_miter(self):
        """A 160 degree turn: the outer corner is cut at MITER_LIMIT half-widths, the inner side
        does not overlap and the bands still nest."""
        turn = math.radians(160)
        pts = [at(-40, 0), at(0, 0), at(40 * math.cos(turn), 40 * math.sin(turn))]
        result = R.road_mesh(district(("r", "residential", pts)), {"r": street(6.0)})
        self.assertEqual(R.overlap_area(result["pieces"]), 0.0)
        half = (math.pi - turn) / 2                       # half the angle between the two arms
        mx, my = math.cos(-half), math.sin(-half)         # outward bisector, away from both arms
        for layer, outer in (("carriageway", 3.0), ("curb", 3.3), ("snow", 4.5)):
            reach = max(mx * (p[0] - X0) + my * (p[1] - Y0) for _, _, poly, _ in pieces_of(result, layer)
                        for p in poly)
            self.assertAlmostEqual(reach, R.MITER_LIMIT * outer, places=9, msg=layer)
        h = 3.0
        miter = h / math.sin(half)                        # unclipped outer corner, 5.8 half-widths out
        lost = (miter - R.MITER_LIMIT * h) ** 2 * math.tan(half)
        self.assertAlmostEqual(area(pieces_of(result, "carriageway")), 6.0 * 80.0 - lost, places=6)

    def test_t_junction_trims_the_stem_at_the_through_road(self):
        result = R.road_mesh(TOWN, TOWN_W)
        self.assertEqual(R.overlap_area(result["pieces"]), 0.0)
        # the side road owns 30 m of axis minus the half-width of the main road it ends in
        self.assertAlmostEqual(result["report"]["lengths"]["side"]["owned_m"], 30.0 - 3.5, places=6)
        # the main road's north curb opens over exactly the side road's carriageway
        opening = [x / 20 for x in range(-80, 81) if not cover(result, X0 + x / 20 + 1e-4, Y0 + 3.65, {"curb"})]
        self.assertAlmostEqual(min(opening), -2.75, delta=0.05)
        self.assertAlmostEqual(max(opening), 2.75, delta=0.05)
        for x in (-3.0, 3.0):
            self.assertEqual(cover(result, X0 + x, Y0 + 3.65), [("curb", "main")])
        self.assertEqual(cover(result, X0 + 0.013, Y0 + 3.65), [("carriageway", "side")])

    def test_crossing_footway_cuts_snow_not_curb(self):
        result = R.road_mesh(TOWN, TOWN_W)
        on_snow = cover(result, X0 - 15 + 0.013, Y0 + 4.5)
        self.assertEqual(on_snow, [("path", "walk")])
        self.assertEqual(cover(result, X0 - 15 + 0.013, Y0 + 3.65), [("curb", "main")])

    def test_oblique_stem_stays_on_its_side(self):
        """Defect of step 1 (expected failure there): a wide stem meeting the main road at 30
        degrees ended in a square cap, crossed the main centerline by 25.37 m2 and showed 0.796 m2
        of carriageway through the far curb and snow. Now it is cut at the centerline."""
        stem = ("side", "service", [at(0, 0), at(40 * math.cos(math.radians(30)), 20)])
        result = R.road_mesh(district(MAIN, stem), {"main": street(7.0), "side": street(10.0)})
        far = clipped_area(pieces_of(result, road="side"), 0, -1, -Y0)
        through_curb = clipped_area(pieces_of(result, "carriageway"), 0, -1, -(Y0 - 3.5))
        self.assertEqual((round(far, 6), round(through_curb, 6)), (0.0, 0.0),
                         f"side road reaches {far:.3f} m2 past the main centerline, "
                         f"{through_curb:.3f} m2 of carriageway past the main road's far edge")

    def test_oblique_corners_keep_the_curb_continuous(self):
        """Both corners of the oblique junction turn the main road's curb into the stem's curb:
        three curb outlines (two corners and the far side), no snow gap at the obtuse corner."""
        stem = ("side", "service", [at(0, 0), at(40 * math.cos(math.radians(30)), 20)])
        result = R.road_mesh(district(MAIN, stem), {"main": street(7.0), "side": street(10.0)})
        self.assertEqual(len(loops(result, {"curb"})), 3)
        self.assertEqual(len(loops(result)), 1)
        # the stem's left carriageway edge, -0.5 x + 0.866 y = 5, meets the main road's north
        # edge y = 3.5 at x = -3.94: carriageway right of it, the curb turning the corner left of it
        edge_x = lambda y: (y * math.cos(math.radians(30)) - 5.0) / math.sin(math.radians(30))
        self.assertAlmostEqual(edge_x(3.5), -3.938, places=3)
        for y in (3.55, 3.75, 4.5):
            self.assertEqual([c[0] for c in cover(result, X0 + edge_x(y) + 0.05, Y0 + y)], ["carriageway"], y)
            self.assertEqual([c[0] for c in cover(result, X0 + edge_x(y) - 0.10, Y0 + y)], ["curb"], y)

    def test_translation_moves_everything_together(self):
        shifted = district(*[(rid, kind, [[x + 12345.6, y - 6543.2] for x, y in pts]) for rid, kind, pts in TOWN["roads"]])
        a, b = R.road_mesh(TOWN, TOWN_W), R.road_mesh(shifted, TOWN_W)
        sig_a = [(layer, [(rid, tuple((x + 12345.6, y - 6543.2, z) for x, y, z in face)) for rid, face in faces])
                 for layer, faces in mesh_signature(a)]
        for (la, fa), (lb, fb) in zip(sig_a, mesh_signature(b)):
            self.assertEqual(la, lb)
            self.assertEqual(len(fa), len(fb))
            for (ra, pa), (rb, pb) in zip(sorted(fa), fb):
                self.assertEqual(ra, rb)
                self.assertLess(max(math.dist(p, q) for p, q in zip(pa, pb)), 1e-6)


def loops(result, layers=None):
    """Signed areas of the closed outlines of the union of the pieces (outer loops positive,
    holes negative), chained from roads.boundary()."""
    polys = [p[2] for p in result["pieces"] if layers is None or p[0] in layers]
    segs = R.boundary(polys)
    key = lambda p: (round(p[0], 5), round(p[1], 5))
    outgoing = {}
    for n, (p, q, _) in enumerate(segs):
        outgoing.setdefault(key(p), []).append(n)
    used, areas = set(), []
    for start in range(len(segs)):
        if start in used:
            continue
        pts, n = [], start
        while n not in used:
            used.add(n)
            p, q, _ = segs[n]
            pts.append(p)
            n = next((m for m in outgoing.get(key(q), ()) if m not in used), start)
        areas.append(R._area(pts) if len(pts) > 2 else 0.0)
    return sorted(areas, reverse=True)


def walls(result, layer):
    part = result["layers"][layer]
    out = []
    for face in part["faces"]:
        pts = [part["verts"][k] for k in face]
        if len({(round(x, 9), round(y, 9)) for x, y, _ in pts}) == 2:
            out.append(pts)
    return out


class Junctions(unittest.TestCase):
    def assert_clean(self, result, outlines=1):
        self.assertEqual(R.overlap_area(result["pieces"]), 0.0)
        areas = loops(result)
        self.assertEqual(len(areas), outlines, areas)
        self.assertTrue(all(a > 0 for a in areas), areas)
        for rid, entry in result["report"]["lengths"].items():
            if entry["owned_m"] is not None:
                self.assertAlmostEqual(entry["axis_gap_m"], 0.0, places=9, msg=rid)

    def test_town_has_one_outline_and_axis_lengths_add_up(self):
        result = R.road_mesh(TOWN, TOWN_W)
        self.assert_clean(result)
        lengths = result["report"]["lengths"]
        for rid in ("main", "side", "lane", "walk"):
            e = lengths[rid]
            self.assertAlmostEqual(e["axis_own_m"] + e["axis_other_m"] + e["axis_gap_m"], e["input_m"], places=9)
        self.assertAlmostEqual(lengths["side"]["axis_other_m"], 3.5, places=9)
        self.assertAlmostEqual(lengths["main"]["axis_own_m"], 80.0, places=9)

    def test_crossing_roads_open_each_other(self):
        for angle in (90.0, 55.0):
            a = math.radians(angle)
            cross = ("cross", "residential", [at(-25 * math.cos(a), -25 * math.sin(a)), at(25 * math.cos(a), 25 * math.sin(a))])
            result = R.road_mesh(district(MAIN, cross), {"main": street(7.0), "cross": street(6.0)})
            self.assert_clean(result)
            self.assertEqual(result["report"]["junctions"]["inserted_vertices"], 2)
            self.assertEqual(result["report"]["junctions"]["stems"], 0)
            # where the crossing road's axis meets the main road's curb line, there is carriageway
            for side in (1, -1):
                t = side * 3.65 / math.sin(a)
                self.assertEqual([c[0] for c in cover(result, X0 + t * math.cos(a) + 1e-3, Y0 + t * math.sin(a))],
                                 ["carriageway"], (angle, side))
            lengths = result["report"]["lengths"]
            self.assertAlmostEqual(lengths["main"]["axis_own_m"], 80.0, places=9)
            self.assertAlmostEqual(lengths["cross"]["axis_other_m"], 7.0 / math.sin(a), places=6)

    def test_y_junction_needs_no_cut(self):
        arms = [("y%d" % k, "residential", [at(0, 0), at(30 * math.cos(math.radians(90 + 120 * k)),
                                                          30 * math.sin(math.radians(90 + 120 * k)))])
                for k in range(3)]
        result = R.road_mesh(district(*arms), {rid: street(6.0) for rid, _, _ in arms})
        self.assert_clean(result)
        self.assertEqual(result["report"]["junctions"]["stems"], 0)

    def test_joint_of_different_widths(self):
        """A 7 m street continues as a 10 m one: a step, no gap, no overlap. The step is reported;
        at the step the narrow street's curb and snow face the wide carriageway (y 3.5..5.0) and
        the wide street's curb and snow end facing back (y 5.0..6.5), on both sides."""
        data = district(("narrow", "residential", [at(-30, 0), at(0, 0)]),
                        ("wide", "residential", [at(0, 0), at(30, 0)]))
        result = R.road_mesh(data, {"narrow": street(7.0), "wide": street(10.0)})
        self.assert_clean(result)
        steps = result["report"]["junctions"]["width_steps"]
        self.assertEqual([(s[1], s[2], s[3], s[4]) for s in steps], [("narrow", "wide", 7.0, 10.0)])
        risers = {}
        for w in walls(result, "curb") + walls(result, "snow"):
            if all(abs(x - X0) < 1e-9 for x, _, _ in w):
                facing = "east" if w[1][1] > w[0][1] else "west"     # outward is right of the base edge
                ys = sorted(abs(p[1] - Y0) for p in w)
                risers.setdefault(facing, []).append((round(ys[0], 9), round(ys[-1], 9)))
        self.assertEqual(sorted(set(risers["east"])), [(3.5, 3.8), (3.8, 5.0)])
        self.assertEqual(sorted(set(risers["west"])), [(5.0, 5.3), (5.3, 6.5)])

    def test_sharp_joint_of_different_widths(self):
        data = district(("a", "residential", [at(-30, 0), at(0, 0)]),
                        ("b", "residential", [at(0, 0), at(-28, -12)]))
        result = R.road_mesh(data, {"a": street(7.0), "b": street(5.0)})
        self.assert_clean(result)
        ua, ub = math.pi, math.atan2(-12, -28)                     # ends leaving the joint
        bisector = ub + ((ua - ub) % (2 * math.pi)) / 2            # middle of the outer gap
        mx, my = math.cos(bisector), math.sin(bisector)
        for layer, outer in (("carriageway", 3.5), ("curb", 3.8), ("snow", 5.0)):
            reach = max(mx * (p[0] - X0) + my * (p[1] - Y0) for _, _, poly, _ in pieces_of(result, layer) for p in poly)
            self.assertAlmostEqual(reach, R.MITER_LIMIT * outer, places=9, msg=layer)

    def test_dangling_end_is_reported_not_bridged(self):
        short = ("short", "service", [at(10, 30), at(10, 3.5 + 1.5)])
        result = R.road_mesh(district(MAIN, short), {"main": street(7.0), "short": street(5.0)})
        self.assertEqual(R.overlap_area(result["pieces"]), 0.0)
        gaps = result["report"]["junctions"]["dangling"]
        self.assertEqual([(g[0], g[1]) for g in gaps], [("short", "main")])
        self.assertAlmostEqual(gaps[0][3], 1.5, places=9)
        self.assertEqual(result["report"]["junctions"]["stems"], 0)
        self.assertEqual(cover(result, X0 + 10, Y0 + 4.5), [("snow", "main")])

    def test_walls_close_the_raised_bands(self):
        result = R.road_mesh(district(MAIN), {"main": street(7.0)})
        height = result["report"]["curb_height_m"]
        total = 0.0
        for layer in ("curb", "snow"):
            for w in walls(result, layer):
                zs = sorted(p[2] for p in w)
                self.assertAlmostEqual(zs[-1] - zs[0], height, places=9)
                (x0, y0, _), (x1, y1, _) = w[0], w[1]
                total += math.hypot(x1 - x0, y1 - y0)
                nx, ny = y1 - y0, -(x1 - x0)              # outward: right of the base edge
                length = math.hypot(nx, ny)
                mx, my = (x0 + x1) / 2, (y0 + y1) / 2
                out = (mx + 0.01 * nx / length, my + 0.01 * ny / length)
                inn = (mx - 0.01 * nx / length, my - 0.01 * ny / length)
                self.assertFalse(cover(result, *out, {"curb", "snow"}), layer)
                self.assertTrue(cover(result, *inn, {"curb", "snow"}), layer)
        # each side: the curb face, the snow's outer edge and two ends, nothing between curb and snow
        self.assertAlmostEqual(total, 2 * (2 * 80.0 + 2 * 1.5), places=9)

    def test_bounds_cut_exactly(self):
        box = (X0 - 12.0, Y0 - 6.0, X0 + 9.0, Y0 + 20.0)
        full, cut = R.road_mesh(TOWN, TOWN_W), R.road_mesh(TOWN, TOWN_W, bounds=box)
        planes = ((1, 0, box[0]), (-1, 0, -box[2]), (0, 1, box[1]), (0, -1, -box[3]))
        expected = sum(R._area(part) for _, _, poly, _ in full["pieces"]
                       for part in [R._intersect(poly, planes)] if part)
        self.assertAlmostEqual(area(cut["pieces"]), expected, places=6)
        for _, _, poly, _ in cut["pieces"]:
            for x, y in poly:
                self.assertTrue(box[0] - 1e-9 <= x <= box[2] + 1e-9 and box[1] - 1e-9 <= y <= box[3] + 1e-9)
        lengths = cut["report"]["lengths"]
        self.assertAlmostEqual(lengths["main"]["bounds_m"], 21.0, places=9)
        self.assertAlmostEqual(lengths["side"]["bounds_m"], 20.0, places=9)
        self.assertAlmostEqual(lengths["side"]["axis_gap_m"], 0.0, places=9)
        self.assertEqual(R.overlap_area(cut["pieces"]), 0.0)

    def test_random_network_never_overlaps(self):
        import random
        rng = random.Random(1729)
        roads, widths = [], {}
        for n in range(40):
            pts = [at(rng.uniform(-60, 60), rng.uniform(-60, 60))]
            for _ in range(rng.randint(1, 4)):
                a = rng.uniform(0, 2 * math.pi)
                pts.append([pts[-1][0] + 18 * math.cos(a), pts[-1][1] + 18 * math.sin(a)])
            kind = rng.choice(["residential", "service", "footway"])
            roads.append((f"r{n}", kind, pts))
            widths[f"r{n}"] = ({"path": [rng.uniform(1, 2.5), "estimate"], "snow": [0.5, "estimate"]}
                               if kind == "footway" else street(rng.uniform(4, 9)))
        result = R.road_mesh(district(*roads), widths)
        self.assertLess(R.overlap_area(result["pieces"]), 1e-7)
        for rid, entry in result["report"]["lengths"].items():
            self.assertAlmostEqual(entry["axis_gap_m"], 0.0, places=6, msg=rid)
            self.assertAlmostEqual(entry["axis_own_m"] + entry["axis_other_m"], entry["input_m"], places=6)
        for layer in R.LAYERS:
            for x, y, z in result["layers"][layer]["verts"]:
                self.assertTrue(math.isfinite(x) and math.isfinite(y) and math.isfinite(z))


class Build(unittest.TestCase):
    def test_without_district_the_old_film_is_unchanged(self):
        for stage in TS.STATES:
            for extra in ({}, {"district": None}):
                ctx = run(extra, stage)
                self.assertEqual(hashlib.sha256(TS.dump(ctx).encode()).hexdigest(), OLD_FILM_SHA256, (stage, extra))
        obs = TS.objects(ctx)
        self.assertEqual([n for n in obs if n == "04_car"], ["04_car"])
        self.assertEqual(obs["04_car"]["04_speed_kmh"], TS.CONTINUITY["street"]["speed_kmh"])

    def test_district_builds_separate_layers(self):
        ctx = run({"district": TOWN, "road_widths": TOWN_W})
        names = sorted(o.name for o in ctx["collection"].objects)
        self.assertEqual(names, ["04_district_carriageway", "04_district_curb", "04_district_path",
                                 "04_district_snow"])
        obs = TS.objects(ctx)
        sources = json.loads(obs["04_district_carriageway"]["04_width_sources"])
        self.assertEqual(sources["side"]["carriageway"], [5.5, "OSM"])
        self.assertIn(["lane", "snow", "unknown"], json.loads(obs["04_district_snow"]["04_unknown_widths"]))
        self.assertIs(obs["04_district_curb"].data.materials[0], ctx["materials"]["concrete"])
        for o in ctx["collection"].objects:
            self.assertTrue(o.name.startswith("04_"))
            self.assertIsNone(o.animation_data)
        for mat in ctx["bpy"].data.materials:   # world-anchored: every texture reads the world position
            for node in mat.node_tree.nodes:
                if node.bl_idname == "ShaderNodeTexNoise":
                    src = [a.node.bl_idname for a, b in mat.node_tree.links if b is node.inputs["Vector"]]
                    self.assertEqual(src, ["ShaderNodeNewGeometry"], mat.name)

    def test_sources_stay_local_and_use_no_operators(self):
        """build.py and roads.py import nothing that reaches the network, the shell or other units;
        importlib only loads a sibling .py of this folder by its file name."""
        allowed = {"build.py": {"math", "bpy_extras", "importlib", "pathlib"},
                   "roads.py": {"json", "math", "importlib", "pathlib"}}
        for name, modules in allowed.items():
            tree = TS.ast.parse((HERE / name).read_text(encoding="utf8"))
            imports, attrs, calls, loads = set(), set(), set(), []
            for node in TS.ast.walk(tree):
                if isinstance(node, TS.ast.Import):
                    imports |= {a.name.split(".")[0] for a in node.names}
                elif isinstance(node, TS.ast.ImportFrom):
                    imports.add(node.module.split(".")[0])
                elif isinstance(node, TS.ast.Attribute):
                    attrs.add(node.attr)
                    if node.attr == "spec_from_file_location":
                        loads.append(node)
                elif isinstance(node, TS.ast.Call) and isinstance(node.func, TS.ast.Name):
                    calls.add(node.func.id)
            self.assertLessEqual(imports, modules, name)
            self.assertFalse(attrs & {"ops", "context", "frame_set", "frame_current", "world", "handlers", "camera",
                                      "view_settings", "urlopen", "system", "Popen"}, name)
            self.assertFalse(calls & {"open", "exec", "eval", "compile", "__import__", "input"}, name)
            sources = TS.ast.unparse(tree)
            self.assertEqual(sources.count("spec_from_file_location("), len(loads), name)
            siblings = {m for m in ("build.py", "roads.py") if f"Path(__file__).with_name('{m}')" in sources}
            self.assertEqual(sources.count("Path(__file__).with_name("), len(siblings), name)

    def test_district_without_inputs_is_safe(self):
        for extra in ({"district": TOWN}, {"district": {}}, {"district": TOWN, "road_widths": {}}):
            ctx = run(extra)
            self.assertEqual(list(ctx["collection"].objects), [], extra)
            self.assertEqual(len(ctx["bpy"].data.materials), 0)


if __name__ == "__main__":
    unittest.main(verbosity=2)
