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
        # axis cover counts a centerline lying on a shared edge as covered: 1 micrometre tolerance
        self.assertAlmostEqual(lengths["side"]["axis_other_m"], 3.5, delta=1e-5)
        self.assertAlmostEqual(lengths["main"]["axis_own_m"], 80.0, delta=1e-5)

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
            self.assertAlmostEqual(lengths["main"]["axis_own_m"], 80.0, delta=1e-5)
            self.assertAlmostEqual(lengths["cross"]["axis_other_m"], 7.0 / math.sin(a), delta=1e-5)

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

    def test_stem_cut_stays_on_its_own_segment(self):
        """A path that ends on a wide street (a stem there) and crosses the same street 10 m
        further on keeps its crossing: the stem's cut belongs to the segment that ends at the T,
        not to every piece of the path near it (regression found by the 1000-polyline profile)."""
        loop = ("loop", "footway", [at(0, 0), at(0, 15), at(10, 15), at(10, -15)])
        data = district(MAIN, loop)
        result = R.road_mesh(data, {"main": street(12.0), "loop": {"path": [1.5, "measured"], "snow": [0.4, "estimate"]}})
        self.assertEqual(R.overlap_area(result["pieces"]), 0.0)
        self.assertEqual(result["report"]["junctions"]["stems"], 1)
        self.assertAlmostEqual(result["report"]["lengths"]["loop"]["axis_gap_m"], 0.0, places=9)
        self.assertEqual(cover(result, X0 + 10.013, Y0 - 11.0), [("path", "loop")])
        self.assertEqual(cover(result, X0 + 0.013, Y0 + 11.0), [("path", "loop")])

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


STREET = street(7.0)
HILL = district(
    ("approach", "residential", [at(-50, 0, 0.0), at(0, 0, 0.0)]),
    ("hill", "residential", [at(0, 0, 0.0), at(10, 0, 0.0), at(20, 5, 0.0), at(40, 15, 2.0), at(50, 20, 2.0),
                             at(70, 20, 2.0)]),
    ("walk", "footway", [at(-20, -12), at(-20, 12)]),
    structures=[("b1", [at(-40, 7), at(-25, 7), at(-25, 15), at(-40, 15)], 12.0, "block", "estimate")])
HILL_W = {"approach": STREET, "hill": STREET, "walk": {"path": [1.5, "measured"], "snow": [0.4, "estimate"]}}
ROUTE = {"roads": ["approach", "hill"], "start_m": 40.0}
SPEC432 = dict(TS.SPEC2, continuity=dict(TS.CONTINUITY, marks={"hold": 288, "closeup_last": 432}))
SLOPE = (20.0, 40.0)                                   # x range of the sloped segment, rising 2.0 m


def to_polyline(p, pts):
    best = math.inf
    for a, b in zip(pts, pts[1:]):
        d = [b[i] - a[i] for i in range(3)]
        l2 = sum(c * c for c in d)
        t = max(0.0, min(1.0, sum((p[i] - a[i]) * d[i] for i in range(3)) / l2))
        best = min(best, math.dist(p, [a[i] + t * d[i] for i in range(3)]))
    return best


def s_of(frame, start=40.0, kmh=20.0):
    return start + kmh / 3.6 * (frame - 1) / 60


class Route(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.path = R.route_path(HILL, HILL_W, ROUTE)
        cls.car = R.car_shape()

    def on_slope(self, s):
        pose = R.car_pose(self.path, s)
        return all(SLOPE[0] + 0.01 < p[0] - X0 < SLOPE[1] - 0.01 for p in (pose["rear"], pose["front"]))

    def test_axles_ride_the_given_centerline(self):
        """No fitted arc: both axle midpoints stay on the input polylines and the route keeps
        exactly the input vertices."""
        given = [tuple(p) for p in HILL["roads"][0][2] + HILL["roads"][1][2]]
        for p in self.path.pts:
            self.assertIn(tuple(p), given)
        end = R.room(self.path)
        for k in range(200):
            pose = R.car_pose(self.path, end * k / 199)
            for p in (pose["rear"], pose["front"]):
                self.assertLess(to_polyline(p, self.path.pts), 1e-9)
            self.assertAlmostEqual(math.dist(pose["rear"], pose["front"]), self.car["wheelbase"], places=9)

    def test_reversed_vertices_drive_the_same_route(self):
        flipped = district(*[(rid, kind, list(reversed(pts))) for rid, kind, pts in HILL["roads"]])
        path = R.route_path(flipped, HILL_W, ROUTE)
        self.assertEqual(path.pts, self.path.pts)
        back = R.route_path(HILL, HILL_W, {"roads": ["hill", "approach"]})
        self.assertEqual(back.pts, self.path.pts[::-1])
        self.assertAlmostEqual(back.length, self.path.length, places=9)

    def test_route_break_is_refused(self):
        gap = district(MAIN, ("beyond", "residential", [at(43, 0), at(80, 0)]))
        widths = {"main": STREET, "beyond": STREET}
        with self.assertRaisesRegex(ValueError, r"route break between main and beyond: 3\.00 m apart"):
            R.route_path(gap, widths, ["main", "beyond"])
        with self.assertRaisesRegex(ValueError, "route break"):
            run({"district": gap, "road_widths": widths, "car_route": ["main", "beyond"]})

    def test_route_refuses_foot_unknown_and_narrow_roads(self):
        for road, widths, message in (
                (("w", "footway", [at(0, 0), at(0, 30)]), {"w": {"path": [2.0, "measured"]}}, "no carriageway on a footway"),
                (("p", "pedestrian", [at(0, 0), at(0, 30)]), {"p": STREET}, "no carriageway on a pedestrian"),
                (("u", "service", [at(0, 0), at(0, 30)]), {}, "carriageway width unknown"),
                (("n", "service", [at(0, 0), at(0, 30)]), {"n": street(2.0)}, "the car needs 2.30 m")):
            with self.assertRaisesRegex(ValueError, message):
                R.route_path(district(MAIN, road), dict(widths, main=STREET), ["main", road[0]])

    def test_wheels_roll_the_distance_along_the_slope(self):
        a, b = 75.0, 82.0
        self.assertTrue(self.on_slope(a) and self.on_slope(b))
        rolled = R.wheel_travel(self.path, a, b)
        grade = 2.0 / math.hypot(20, 10)
        for tag, metres in rolled.items():
            self.assertAlmostEqual(metres, b - a, places=9, msg=tag)             # 3D arc length
            self.assertGreater(abs(metres - (b - a) / math.sqrt(1 + grade * grade)), 0.019, tag)

    def test_contact_patch_sits_on_the_tilted_road(self):
        pose = R.car_pose(self.path, 75.0)
        self.assertTrue(self.on_slope(75.0))
        grade = 2.0 / math.hypot(20, 10)
        self.assertAlmostEqual(pose["pitch"], math.atan(grade), places=12)
        for tag, contact in pose["contacts"].items():
            wheel = pose["wheels"][tag]
            road_z = (2 * (contact[0] - X0 - 20) + (contact[1] - Y0 - 5)) / 25     # the slope's plane
            self.assertAlmostEqual(contact[2], road_z, places=9, msg=tag)
            self.assertAlmostEqual(math.dist(wheel, contact), self.car["radius"], places=9)
            drift = math.hypot(wheel[0] - contact[0], wheel[1] - contact[1])   # not straight down
            self.assertAlmostEqual(drift, self.car["radius"] * math.sin(math.atan(grade)), places=9)

    def test_headlamp_glint_uses_the_tilted_road(self):
        pose = R.car_pose(self.path, 75.0)
        lamp = pose["lamps"][0]
        eye = (X0 + 37.667, Y0 + 7.126, 3.098)               # someone 6 m beside the slope, 1.6 m up
        glint = R.road_glint(self.path, lamp, eye, 3.5)
        self.assertIsNotNone(glint)
        grade = 2.0 / math.hypot(20, 10)
        n = R._rotation(math.atan2(10, 20), math.atan(grade))
        normal = (n[0][2], n[1][2], n[2][2])                 # body up on the slope = road normal
        to_lamp = [lamp[i] - glint[i] for i in range(3)]
        to_eye = [eye[i] - glint[i] for i in range(3)]
        cos_in = sum(a * b for a, b in zip(to_lamp, normal)) / math.dist(lamp, glint)
        cos_out = sum(a * b for a, b in zip(to_eye, normal)) / math.dist(eye, glint)
        self.assertAlmostEqual(cos_in, cos_out, places=9)
        mirror = [to_lamp[i] / math.dist(lamp, glint) + to_eye[i] / math.dist(eye, glint) for i in range(3)]
        self.assertAlmostEqual(abs(sum(m * c for m, c in zip(mirror, normal))) / math.hypot(*mirror), 1.0, places=9)
        level = R.Route([(lamp[0] - 30, lamp[1], glint[2]), (lamp[0] + 30, lamp[1], glint[2])], ["flat"], ["flat"])
        flat = R.road_glint(level, lamp, eye, 30.0)
        self.assertGreater(math.dist(glint, flat), 0.05)

    def test_narrow_angle_route_is_flagged_not_smoothed(self):
        """A 150 degree turn on the polyline as given: the chord between the axles swings the body
        round on the spot. That needs more steering than a car has, so the stretch is reported as
        impassable; the path itself is not rounded off."""
        turn = math.radians(150)
        bend = ("bend", "residential", [at(-40, 0), at(0, 0), at(40 * math.cos(turn), 40 * math.sin(turn))])
        result = R.road_mesh(district(bend), {"bend": STREET}, route={"roads": ["bend"], "start_m": 20.0},
                             spec=SPEC432)
        report = result["report"]["route"]
        self.assertGreater(report["max_steer_deg"], R.MAX_STEER_DEG)
        (lo, hi), = report["steer_beyond_lock_m"]
        self.assertTrue(40.0 - 2.7 - 0.5 < lo < hi < 40.0 + 0.5, (lo, hi))
        with self.assertRaisesRegex(ValueError, "reverses on itself"):
            R.route_path(district(("u", "residential", [at(0, 0), at(30, 0), at(0, 0.01)])), {"u": STREET}, ["u"])
        gentle = R.road_mesh(HILL, HILL_W, route=ROUTE, spec=SPEC432)["report"]["route"]
        self.assertEqual(gentle["steer_beyond_lock_m"], [])
        self.assertLess(gentle["max_steer_deg"], R.MAX_STEER_DEG)
        self.assertLess(gentle["front_axle_off_route_m"], 1e-9)
        self.assertEqual(R.overlap_area(result["pieces"]), 0.0)
        self.assertGreater(report["front_axle_off_route_m"], 0.5)          # it cuts wide, it is not hidden
        frames, rows, _ = R.drive(result["route"], SPEC432, 20.0, {"start_m": 20.0})
        self.assertAlmostEqual(rows[-1]["yaw"] - rows[0]["yaw"], turn, places=6)
        for r in rows:
            self.assertLess(to_polyline(r["pose"]["rear"], result["route"].pts), 1e-9)
        # no jump: the heading changes at a bounded rate however finely the bend is sampled
        path, prev, rate = result["route"], None, 0.0
        for k in range(6001):
            yaw = R.car_pose(path, 35.0 + k * 1e-3)["yaw"]
            if prev is not None:
                rate = max(rate, abs((yaw - prev + math.pi) % (2 * math.pi) - math.pi) / 1e-3)
            prev = yaw
        self.assertLess(rate, 3.0)                                            # rad per metre driven
        self.assertLess(max(abs(b["yaw"] - a["yaw"]) for a, b in zip(rows, rows[1:])), 0.3)

    def test_tracks_are_cut_into_the_carriageway(self):
        plain = R.road_mesh(HILL, HILL_W)
        tracked = R.road_mesh(HILL, HILL_W, route=ROUTE)
        tracks = pieces_of(tracked, "tracks")
        self.assertTrue(tracks)
        self.assertLess(R.overlap_area(tracked["pieces"]), 1e-9)
        self.assertAlmostEqual(area(pieces_of(tracked, "carriageway")) + area(tracks),
                               area(pieces_of(plain, "carriageway")), places=6)
        self.assertAlmostEqual(tracked["report"]["junctions"]["surface_step_m"], 0.0, places=9)
        for s in (5.0, 41.3, 61.0, 72.0, 95.0, 118.0):
            for tag, c in R.car_pose(tracked["route"], s)["contacts"].items():
                self.assertTrue(cover(tracked, c[0], c[1], {"tracks"}), (s, tag))

    def test_structure_clearance_and_blocked_carriageway(self):
        report = R.road_mesh(HILL, HILL_W)["report"]
        self.assertAlmostEqual(report["structure_clearance_m"]["approach"], 2.0, places=9)
        self.assertEqual(report["structure_contacts"], [])
        blocked = dict(HILL, structures=HILL["structures"] + [["b2", [at(60, 18), at(64, 18), at(64, 30), at(60, 30)],
                                                                 None, "kiosk", "measured"]])
        report = R.road_mesh(blocked, HILL_W)["report"]
        self.assertIn(("hill", "carriageway runs into b2"), report["impassable"])
        self.assertEqual(report["structure_clearance_m"]["hill"], 0.0)

    def test_flat_footway_over_a_sloped_road_is_reported(self):
        cross = dict(HILL, roads=HILL["roads"] + [["step", "footway", [at(30, -5), at(30, 30)]]])
        widths = dict(HILL_W, step={"path": [1.5, "measured"], "snow": [0.4, "estimate"]})
        self.assertGreater(R.road_mesh(cross, widths)["report"]["junctions"]["surface_step_m"], 0.1)

    def test_frames_in_any_order_and_a_repeat_agree(self):
        """Built keys evaluated at 1, 144, 287, 73, 144 against the stateless pose and wheel
        travel at s = start + v (f - 1) / 60 with the spec's own speed; the repeated 144 is equal."""
        ctx = run({"district": HILL, "road_widths": HILL_W, "car_route": ROUTE}, spec=SPEC432)
        obs = TS.objects(ctx)
        self.assertEqual([n for n in obs if n == "04_car"], ["04_car"])
        car, kmh = obs["04_car"], TS.CONTINUITY["street"]["speed_kmh"]
        self.assertEqual(car["04_speed_kmh"], kmh)
        animated = sorted(n for n, o in obs.items() if TS.all_fcurves(o))
        self.assertEqual(animated, ["04_car"] + [f"04_wheel_{w}" for w in U.WHEEL_NAMES])

        def state(f):
            loc = tuple(TS.channel(car, "location", i, f) for i in range(3))
            rot = tuple(TS.channel(car, "rotation_euler", i, f) for i in range(3))
            return loc, rot, tuple(TS.channel(obs[f"04_wheel_{w}"], "rotation_euler", 1, f) for w in U.WHEEL_NAMES)

        seen = [(f, state(f)) for f in (1, 144, 287, 73, 144)]
        self.assertEqual(seen[1][1], seen[4][1])
        for f, (loc, rot, wheels) in seen:
            pose = R.car_pose(self.path, s_of(f, kmh=kmh))
            self.assertLess(math.dist(loc, pose["origin"]), 1e-9, f)
            self.assertAlmostEqual(math.cos(rot[2]), math.cos(pose["yaw"]), places=12)
            self.assertAlmostEqual(math.sin(rot[2]), math.sin(pose["yaw"]), places=12)
            self.assertAlmostEqual(-rot[1], pose["pitch"], places=12)
            rolled = R.wheel_travel(self.path, 40.0, s_of(f, kmh=kmh))
            for w, angle in zip(U.WHEEL_NAMES, wheels):
                self.assertEqual(angle, rolled[w] / self.car["radius"], (f, w))
        forward = [state(f) for f in range(1, 433)]
        backward = [state(f) for f in range(432, 0, -1)][::-1]
        self.assertEqual(forward, backward)
        half = state(100.5)
        self.assertLess(math.dist(half[0], [(a + b) / 2 for a, b in zip(state(100)[0], state(101)[0])]), 1e-12)
        self.assertEqual(ctx["result"]["route"]["frames"], [1, 432])

    def test_keys_match_the_pose_on_the_slope_and_across_south(self):
        """The keyed root and wheels, read back through Blender's own Euler XYZ order, put every
        wheel centre and headlamp where the stateless pose does: up the slope (pitch sign) and on a
        westbound bend whose heading crosses +-180 degrees (unwrapped keys, also between frames)."""
        west = district(("west", "residential", [at(60, 0), at(0, 0), at(-30, -6), at(-70, -10)]))
        cases = ((HILL, HILL_W, ROUTE, (340, 350.5, 380, 431.25, 432)),
                 (west, {"west": STREET}, {"roads": ["west"], "start_m": 50.0}, (60, 90, 100.5, 101, 120, 150)))
        for data, widths, route, frames in cases:
            ctx = run({"district": data, "road_widths": widths, "car_route": route}, spec=SPEC432)
            obs = TS.objects(ctx)
            path = R.route_path(data, widths, route)
            yaw = [TS.channel(obs["04_car"], "rotation_euler", 2, f) for f in range(1, 433)]
            self.assertLess(max(abs(b - a) for a, b in zip(yaw, yaw[1:])), 0.05)
            for f in frames:
                pose = R.car_pose(path, s_of(f, start=route["start_m"]))
                for tag in U.WHEEL_NAMES:
                    where = TS.apply(TS.world_matrix(obs[f"04_wheel_{tag}"], f), (0.0, 0.0, 0.0))
                    tol = 1e-9 if f == int(f) else 2e-3          # between keys: linear, not the arc
                    self.assertLess(math.dist(where, pose["wheels"][tag]), tol, (f, tag))
                for side, lamp in zip("LR", pose["lamps"]):
                    where = TS.apply(TS.world_matrix(obs[f"04_headlamp_{side}"], f), (0.0, 0.0, 0.0))
                    self.assertLess(math.dist(where, lamp), 1e-9 if f == int(f) else 2e-3, (f, side))
        self.assertGreater(abs(yaw[-1] - yaw[0]), 0.1)        # the west case did cross south of 180

    def test_report_compares_lengths_and_sections(self):
        report = R.road_mesh(HILL, HILL_W, route=ROUTE, spec=SPEC432)["report"]
        route = report["route"]
        plan = 50 + 10 + math.hypot(10, 5) + math.hypot(20, 10) + math.hypot(10, 5) + 20
        self.assertAlmostEqual(route["plan_length_m"], plan, places=9)
        self.assertAlmostEqual(route["length_m"] - plan, math.hypot(math.hypot(20, 10), 2.0) - math.hypot(20, 10),
                               places=9)
        self.assertEqual(route["body_off_carriageway_m"], [])
        self.assertAlmostEqual(route["max_grade"], 2.0 / math.hypot(20, 10), places=12)
        self.assertAlmostEqual(route["driven_to_m"], 40.0 + 20 / 3.6 * 431 / 60, places=9)
        self.assertIsNone(route["holds_from_frame"])
        # a rigid car across a change of grade: one axle's wheels sink R (1 - cos 5.1 deg) = 1.3 mm
        grade = math.atan(2.0 / math.hypot(20, 10))
        self.assertLessEqual(route["max_contact_gap_m"], 0.32 * (1 - math.cos(grade)) + 1e-9)
        self.assertEqual(sorted(report["impassable"]), [("walk", "no carriageway on a footway")])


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
                   "roads.py": {"bisect", "json", "math", "importlib", "pathlib"}}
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


# ------------------------------------------------------------------ report and profile

def synthetic_city(count=1000, seed=1729):
    """count synthetic polylines around the arbitrary zero: a jittered street grid cut into one
    way per block (T, X and L nodes everywhere, OSM style), trodden paths across the blocks, and
    one block footprint per block 3 m behind the street's outer edge. Nothing here is real."""
    import random
    rng = random.Random(seed)
    lines, spacing, roads, widths, structures = 15, 60.0, [], {}, []
    jitter = {(i, j): (rng.uniform(-3, 3), rng.uniform(-3, 3)) for i in range(lines) for j in range(lines)}
    grid = lambda i, j: (i * spacing + jitter[i, j][0], j * spacing + jitter[i, j][1])
    for axis in (0, 1):
        for i in range(lines):
            w = rng.choice((6.0, 7.0, 8.0, 10.0, 12.0))
            for j in range(lines - 1):
                a, b = (grid(i, j), grid(i, j + 1)) if axis else (grid(j, i), grid(j + 1, i))
                mid = ((a[0] + b[0]) / 2 + rng.uniform(-1, 1), (a[1] + b[1]) / 2 + rng.uniform(-1, 1))
                rid = f"s{axis}{i:02d}{j:02d}"
                roads.append((rid, rng.choice(("residential", "tertiary", "service")), [at(*a), at(*mid), at(*b)]))
                widths[rid] = street(w, snow=(rng.uniform(0.8, 1.6), "estimate"))
    n = 0
    while len(roads) < count:                 # paths round the blocks, to the street, across the yards
        i, j = rng.randrange(lines - 1), rng.randrange(lines - 1)
        x0, y0 = grid(i, j)
        ring = [(x0 + 12.5, y0 + 12.5), (x0 + 47.5, y0 + 12.5), (x0 + 47.5, y0 + 47.5), (x0 + 12.5, y0 + 47.5)]
        kind = rng.random()
        if kind < 0.5:
            k = rng.randrange(4)
            pts = [ring[(k + m) % 4] for m in range(rng.randint(2, 4))]
        elif kind < 0.8:
            x = x0 + rng.uniform(16, 44)
            pts = [(x, y0 + 12.5), (x + rng.uniform(-2, 2), y0)] if rng.random() < 0.5 else [(x, y0 + 47.5), (x, y0 + 60)]
        else:
            pts = [(x0 + rng.uniform(12.5, 20), y0 + rng.uniform(32, 36)), (x0 + rng.uniform(26, 34), y0 + rng.uniform(38, 44)),
                   (x0 + rng.uniform(40, 47.5), y0 + rng.uniform(32, 36))]
        rid = f"f{n:03d}"
        roads.append((rid, rng.choice(("footway", "path", "pedestrian")), [at(*p) for p in pts]))
        widths[rid] = {"path": [rng.uniform(1.0, 2.0), "estimate"], "snow": [0.4, "estimate"]}
        n += 1
    for i in range(lines - 1):
        for j in range(lines - 1):
            x0, y0 = grid(i, j)
            structures.append((f"b{i:02d}{j:02d}", [at(x0 + 14, y0 + 14), at(x0 + 46, y0 + 14), at(x0 + 46, y0 + 30),
                                                    at(x0 + 14, y0 + 30)], 18.0, "block", "estimate"))
    return district(*roads[:count], structures=structures), widths


def profile(count=1000):
    import cProfile
    import pstats
    import time
    data, widths = synthetic_city(count)
    started = time.perf_counter()
    prof = cProfile.Profile()
    prof.enable()
    result = R.road_mesh(data, widths)
    prof.disable()
    total = time.perf_counter() - started
    plain = time.perf_counter()
    R.road_mesh(data, widths)
    plain = time.perf_counter() - plain
    check = time.perf_counter()
    overlap = R.overlap_area(result["pieces"])
    check = time.perf_counter() - check
    rep = result["report"]
    print(f"{count} polylines, {sum(len(r[2]) for r in data['roads'])} vertices, {len(data['structures'])} structures")
    print(f"road_mesh {plain:.2f} s without the profiler ({total:.2f} s with it); overlap check {check:.2f} s, "
          f"overlap {overlap:.2e} m2")
    print("pieces", rep["pieces"], "walls", {k: v["walls"] for k, v in result["layers"].items() if v["walls"]})
    print("faces", {k: len(v["faces"]) for k, v in result["layers"].items()},
          "vertices", sum(len(v["verts"]) for v in result["layers"].values()))
    print("junctions", {k: (v if not isinstance(v, list) else len(v)) for k, v in rep["junctions"].items()})
    gaps = sum(e["axis_gap_m"] for e in rep["lengths"].values() if e["owned_m"] is not None)
    print(f"axis: input {sum(e['input_m'] for e in rep['lengths'].values()):.1f} m, own "
          f"{sum(e.get('axis_own_m', 0) for e in rep['lengths'].values()):.1f} m, under another road "
          f"{sum(e.get('axis_other_m', 0) for e in rep['lengths'].values()):.1f} m, uncovered {gaps:.2e} m")
    near = [d for d in rep["structure_clearance_m"].values()]
    print(f"structures: {len(near)} roads within {R.CLEAR_REACH:.0f} m, min clearance {min(near):.2f} m, "
          f"contacts {len(rep['structure_contacts'])}, impassable {len(rep['impassable'])}")
    stats = pstats.Stats(prof)
    stats.sort_stats("cumulative")
    width = max(len(f"{f[2]} ({Path(f[0]).name}:{f[1]})") for f in stats.stats)
    print("cumulative s  own s    calls  function")
    rows = sorted(stats.stats.items(), key=lambda kv: -kv[1][3])
    for (filename, line, name), (cc, nc, tt, ct, _) in rows[:14]:
        if Path(filename).name in ("roads.py", "test_roads.py"):
            print(f"{ct:12.2f} {tt:6.2f} {nc:8d}  {name} ({Path(filename).name}:{line})")


def report():
    """Tables quoted in NOTES.md: axis lengths, gaps and overlaps before and after the junction
    step, impassable stretches, clearance to structures, the route and its frames."""
    print("AXIS LENGTHS, town (m): input / own band / under another road / uncovered / owned area / width")
    town = R.road_mesh(TOWN, TOWN_W)
    for rid, e in town["report"]["lengths"].items():
        print(f"  {rid:6s} {e['input_m']:7.3f} {e['axis_own_m']:7.3f} {e['axis_other_m']:7.3f} {e['axis_gap_m']:8.1e}"
              f" {e['owned_m']:8.3f}")
    print(f"  overlap {R.overlap_area(town['pieces']):.1e} m2, outlines {len(loops(town))}, "
          f"surface step {town['report']['junctions']['surface_step_m']:.1e} m")
    print("JUNCTIONS before (step 1: no T/X vertex, square stem caps) and after, same data")
    original = (R.Network._insert_junction_points, R.Network._topology)

    def naive(enabled):
        if enabled:
            R.Network._insert_junction_points = lambda self: 0

            def topology(self):
                original[1](self)
                self.stems, self.stem_ends = {}, {}
            R.Network._topology = topology
        else:
            R.Network._insert_junction_points, R.Network._topology = original

    stem = ("side", "service", [at(0, 0), at(40 * math.cos(math.radians(30)), 20)])
    cases = (("oblique T 10 m into 7 m at 30 deg", district(MAIN, stem), {"main": street(7.0), "side": street(10.0)}),
             ("T 5.5 m into 7 m at 90 deg", district(MAIN, ("side", "service", [at(0, 0), at(0, 30)])),
              {"main": street(7.0), "side": street(5.5)}),
             ("X 6 m over 7 m at 55 deg", district(MAIN, ("cross", "residential",
                                                         [at(-25 * math.cos(0.96), -25 * math.sin(0.96)),
                                                          at(25 * math.cos(0.96), 25 * math.sin(0.96))])),
              {"main": street(7.0), "cross": street(6.0)}))
    print("  case                              version  past centre m2  cw past far edge m2  overlap m2  outlines  curb outlines")
    for label, data, widths in cases:
        for version in ("before", "after"):
            naive(version == "before")
            try:
                res = R.road_mesh(data, widths)
            finally:
                naive(False)
            other = [r for r in widths if r != "main"][0]
            past = clipped_area(pieces_of(res, road=other), 0, -1, -Y0) if other == "side" else 0.0
            far = clipped_area(pieces_of(res, "carriageway"), 0, -1, -(Y0 - 3.5)) if other == "side" else 0.0
            print(f"  {label:33s} {version:7s} {past:14.3f} {far:20.3f} {R.overlap_area(res['pieces']):11.1e}"
                  f" {len(loops(res)):9d} {len(loops(res, {'curb'})):14d}")
    print("IMPASSABLE AND CLEARANCE, hill district")
    blocked = dict(HILL, structures=HILL["structures"] + [["b2", [at(60, 18), at(64, 18), at(64, 30), at(60, 30)],
                                                             None, "kiosk", "measured"]])
    for label, data in (("as built", HILL), ("with a kiosk on the hill road", blocked)):
        rep = R.road_mesh(data, HILL_W)["report"]
        print(f"  {label}: impassable {rep['impassable']}")
        print(f"    clearance to structures within {R.CLEAR_REACH:.0f} m: "
              f"{ {k: round(v, 3) for k, v in rep['structure_clearance_m'].items()} }, contacts {rep['structure_contacts']}")
    print("ROUTE approach -> hill, start 40 m, spec speed, frames 1..432")
    route = R.road_mesh(HILL, HILL_W, route=ROUTE, spec=SPEC432)["report"]["route"]
    for key, value in route.items():
        print(f"  {key}: {value}")
    ctx = run({"district": HILL, "road_widths": HILL_W, "car_route": ROUTE}, spec=SPEC432)
    obs = TS.objects(ctx)
    print("  frame  s m      x        y        z      yaw deg  pitch deg  wheel FL rad  wheel FR rad")
    for f in (1, 144, 287, 73, 144, 340, 432):
        loc = [TS.channel(obs["04_car"], "location", i, f) - (X0, Y0, 0)[i] for i in range(3)]
        rot = [TS.channel(obs["04_car"], "rotation_euler", i, f) for i in range(3)]
        fl, fr = (TS.channel(obs[f"04_wheel_{w}"], "rotation_euler", 1, f) for w in ("FL", "FR"))
        print(f"  {f:5d} {s_of(f):7.3f} {loc[0]:8.3f} {loc[1]:8.3f} {loc[2]:6.3f} {math.degrees(rot[2]):8.3f}"
              f" {math.degrees(-rot[1]):9.3f} {fl:13.6f} {fr:13.6f}")
    bend = ("bend", "residential", [at(-40, 0), at(0, 0), at(40 * math.cos(math.radians(150)),
                                                              40 * math.sin(math.radians(150)))])
    sharp = R.road_mesh(district(bend), {"bend": STREET}, route={"roads": ["bend"], "start_m": 20.0},
                        spec=SPEC432)["report"]["route"]
    print(f"  150 deg bend: max steer {sharp['max_steer_deg']:.1f} deg, beyond lock {sharp['steer_beyond_lock_m']},"
          f" front axle off route {sharp['front_axle_off_route_m']:.3f} m")


if __name__ == "__main__":
    if "--profile" in sys.argv:
        profile()
    elif "--report" in sys.argv:
        report()
    else:
        unittest.main(verbosity=2)
