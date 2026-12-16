"""Offline tests for unit 02. Run: python units/02-facade/test_facade.py

Closed solids (section mode, 8 | 16 | 8 mm panes) and the open optical planes
of the rendering mode are tested separately. The camera tests check the
rounded mask edge at 960 and 1920 px in all 288 frames, cast control rays
through every open bay, measure the cap edge, groove and gasket in pixels and
compare the satin edge with the flat chamfer it replaced. These are
measurements of the geometry and the contract camera, not a render.
"""
import ast
import copy
import itertools
import math
import sys
import unittest
from collections import Counter
from pathlib import Path

sys.dont_write_bytecode = True
sys.path.insert(0, str(Path(__file__).resolve().parent))
import qa  # noqa: E402
from contract import screen_x, spans  # noqa: E402

SPEC = qa.SPEC
EDGES = SPEC["panes"]["edges"]
STATES = SPEC["panes"]["states"]
FRAMES = range(1, SPEC["frames"] + 1)
WIDTHS = (960, 1920)
ASPECT = 16 / 9
CROSSINGS = ((81, 82), (144, 145), (207, 208))
OPAQUE = {"core", "cap", "gasket", "seal"}
BUILD = qa.load_build()
SECTION = BUILD.section(SPEC)
PARTS = BUILD.facade_parts(SPEC)                      # optical planes: what build(ctx) renders
SECTION_PARTS = BUILD.facade_parts(SPEC, "section")   # every part a closed solid
PLANES = [p for p in PARTS if not p["closed"]]
SOLIDS = [qa.Solid(p) for p in PARTS]
SECTION_SOLIDS = [qa.Solid(p) for p in SECTION_PARTS]
Z_SLICE = 1.4321                                      # no vertex at this height
PLAN = qa.Plan(PARTS, Z_SLICE)
STREET = (SPEC.get("continuity") or {}).get("street") or {   # values of main 2d59ba5 for an older spec
    "car_x_frame1": -15.5, "speed_kmh": 20.0, "direction": 1, "lane_y": -24.25, "road_z": -0.45}
METRICS = {}


def by_role(parts, *roles):
    return [p for p in parts if p["role"] in roles]


def post_parts(parts, i):
    return [p for p in parts if p["object"].startswith("02_post%d_" % i)]


def slice_loop(loop, y):
    """Intervals of a closed 2D loop (u, y) on the line y = const."""
    xs = []
    for (u0, y0), (u1, y1) in zip(loop, loop[1:] + loop[:1]):
        if (y0 - y) * (y1 - y) < 0:
            xs.append(u0 + (y - y0) * (u1 - u0) / (y1 - y0))
    xs.sort()
    return list(zip(xs[::2], xs[1::2]))


def scene_near(solids, x0, x1):
    return qa.Scene([s for s in solids if s.lo[0] <= x1 and s.hi[0] >= x0])


def px_per_metre(width):
    """Pixels per metre on the glass plane at the farthest camera distance."""
    return LENS / (-min(qa.contract.pose(f)[1] for f in FRAMES) * SENSOR) * width


LENS, SENSOR = SPEC["camera"]["lens"], SPEC["camera"]["sensor"]


def car(frame):
    dt = (frame - 1) / SPEC["fps"]
    return (STREET["car_x_frame1"] + STREET["direction"] * STREET["speed_kmh"] * dt / 3.6, STREET["lane_y"])


def label(hits):
    """What a column shows first: a cap element, a gasket, or glass and what lies behind it."""
    _, _, seg = hits[0]
    part, fi = seg[2], seg[3]
    if part["role"] == "cap":
        return "cap " + part["labels"][fi]
    if part["role"] == "glass":
        behind = [h[2][2]["role"] for h in hits if h[2][2]["role"] != "glass"]
        return "glass>" + (behind[0] if behind else "room")
    return part["role"]


def visible(frame, e, plan=PLAN, half=0.1):
    """Visible share of the image width of every element around post e, by side of the axis."""
    x, y, _, _ = qa.contract.pose(frame)
    out = {}
    for x0, x1, hits in plan.intervals((x, y), e - half, e + half, extra=(e,)):
        a, b = max(0.0, qa.screen(frame, x0, 1)), min(1.0, qa.screen(frame, x1, 1))
        if b > a and hits:
            key = ("L" if x1 <= e else "R", label(hits))
            out[key] = out.get(key, 0.0) + b - a
    return out


def opaque_runs(frame, e, plan=PLAN):
    """Extent in xi around the axis where the first hit is opaque, and where the path ends on it."""
    x, y, _, _ = qa.contract.pose(frame)
    iv = plan.intervals((x, y), e - 0.15, e + 0.15, extra=(e,))
    k = next(i for i, (x0, _, _) in enumerate(iv) if x0 == e)
    runs = []
    for test in (lambda h: bool(h) and qa.classify(h)[0] in OPAQUE,
                 lambda h: bool(h) and qa.classify(h)[2] in OPAQUE):
        assert test(iv[k - 1][2]) and test(iv[k][2]), (frame, e)
        lo, hi = k - 1, k
        while lo > 0 and test(iv[lo - 1][2]):
            lo -= 1
        while hi < len(iv) - 1 and test(iv[hi + 1][2]):
            hi += 1
        assert 0 < lo and hi < len(iv) - 1, "opaque run reaches the analysis window"
        runs.append((iv[lo][0], iv[hi][1]))
    return runs


LOBE = math.radians(1.5)   # half-vector tolerance of a 3 degree reflected lobe; GGX at roughness 0.29 ~ 3 deg


def shading_normal(cap, normals, fi, P):
    """Shading normal in plan at point P of side face fi, interpolated between its corners."""
    face = cap["faces"][fi]
    A, B = cap["verts"][face[0]], cap["verts"][face[1]]
    u = math.dist(A[:2], P) / math.dist(A[:2], B[:2])
    na, nb = normals[fi][0], normals[fi][1]
    return qa.unit(((1 - u) * na[0] + u * nb[0], (1 - u) * na[1] + u * nb[1], 0.0))


def mirror_point(frame, cap, normals, fi, cam, target, iv):
    """Where side face fi mirrors `target` into the camera: (tag, side, column at 1920) if that
    point is the first visible surface. Smooth faces are solved exactly, flat ones within LOBE."""
    face = cap["faces"][fi]
    A, B = cap["verts"][face[0]], cap["verts"][face[1]]
    mid = ((A[0] + B[0]) / 2, (A[1] + B[1]) / 2)
    d = qa.unit((mid[0] - cam[0], mid[1] - cam[1], 0.0))
    t = qa.unit((target[0] - mid[0], target[1] - mid[1], 0.0))
    need = qa.unit((t[0] - d[0], t[1] - d[1], 0.0))
    na, nb = normals[fi][0], normals[fi][1]
    if cap["smooth"][fi]:
        def cross(a, b):
            return a[0] * b[1] - a[1] * b[0]
        den = cross(need, na) - cross(need, nb)
        s = cross(need, na) / den if abs(den) > 1e-15 else -1.0
        n = ((1 - s) * na[0] + s * nb[0], (1 - s) * na[1] + s * nb[1])
        if not 0 <= s <= 1 or n[0] * need[0] + n[1] * need[1] <= 0:
            return None
    elif math.acos(max(-1.0, min(1.0, qa.dot(na, need)))) > LOBE:
        return None
    else:
        s = 0.5
    P = (A[0] + s * (B[0] - A[0]), A[1] + s * (B[1] - A[1]))
    xi = cam[0] + (P[0] - cam[0]) * -cam[1] / (P[1] - cam[1])
    if not 0 <= qa.screen(frame, xi, 1) <= 1:
        return None
    hits = next((h for x0, x1, h in iv if x0 <= xi <= x1), None)
    if hits and hits[0][2][2] is cap and hits[0][2][3] == fi:
        return cap["labels"][fi], "L" if P[0] < cap["pivot"][0] else "R", qa.screen(frame, xi, 1920)
    return None


def edge_study(edge):
    """Car glints on the street face of every cap, and the directions its visible edge reflects."""
    parts = PARTS if edge == "satin" else BUILD.facade_parts(SPEC, edge=edge)
    plan = PLAN if edge == "satin" else qa.Plan(parts, Z_SLICE)
    glints, fans, cosines = {}, [], []
    for cap in by_role(parts, "cap"):
        e, normals = cap["pivot"][0], qa.corner_normals(cap)
        for f in FRAMES:
            cam = qa.contract.pose(f)[:2]
            if qa.screen(f, e + 0.06, 1) < 0 or qa.screen(f, e - 0.06, 1) > 1:
                continue
            iv = plan.intervals(cam, e - 0.1, e + 0.1)
            sides = {}
            for x0, x1, hits in iv:
                if hits and 0 <= qa.screen(f, (x0 + x1) / 2, 1) <= 1:
                    _, P, seg = hits[0]
                    if seg[2] is cap and cap["labels"][seg[3]] == "edge":
                        n = shading_normal(cap, normals, seg[3], P)
                        d = qa.unit((P[0] - cam[0], P[1] - cam[1], 0.0))
                        dn = qa.dot(d, n)
                        r = (d[0] - 2 * dn * n[0], d[1] - 2 * dn * n[1])
                        sides.setdefault(P[0] < e, []).append((math.degrees(math.atan2(r[0], -r[1])), -dn))
            for vals in sides.values():
                fans.append(max(v[0] for v in vals) - min(v[0] for v in vals))
                cosines.append(min(v[1] for v in vals))
            for fi, tag in enumerate(cap["labels"]):
                if tag in ("edge", "rib", "face"):
                    hit = mirror_point(f, cap, normals, fi, cam, car(f), iv)
                    if hit:
                        glints.setdefault((e, f), set()).add(hit)
    return glints, fans, cosines


class ClosedParts(unittest.TestCase):
    """Section mode: every part, the 8 | 16 | 8 mm panes included, is a closed solid."""

    def test_posts_on_axes(self):
        widths = []
        for i, e in enumerate(EDGES):
            parts = post_parts(SECTION_PARTS, i)
            self.assertEqual(sorted(p["role"] for p in parts), ["cap", "core"] + ["gasket"] * 4)
            for p in parts:
                self.assertEqual(p["pivot"], (e, 0.0, 0.0))
                if p["role"] != "gasket":
                    xs = [v[0] for v in p["verts"]]
                    self.assertAlmostEqual((min(xs) + max(xs)) / 2, e, delta=1e-12)
            xs = [v[0] for p in parts for v in p["verts"]]
            self.assertAlmostEqual(min(xs) + max(xs), 2 * e, delta=1e-12)
            core = next(p for p in parts if p["role"] == "core")
            zs = [v[2] for v in core["verts"]]
            self.assertLess(min(zs), SECTION["floor"])
            self.assertGreater(max(zs), SECTION["soffit"])
            cap = next(p for p in parts if p["role"] == "cap")
            widths.append(max(v[0] for v in cap["verts"]) - min(v[0] for v in cap["verts"]))
        self.assertTrue(all(abs(w - SPEC["panes"]["post_width"]) < 1e-12 for w in widths))
        cut = slice_loop(BUILD.mullion_profile(SECTION), 0.0)
        self.assertEqual(len(cut), 1)
        self.assertAlmostEqual(cut[0][0], -0.0325, delta=1e-12)
        self.assertAlmostEqual(cut[0][1], 0.0325, delta=1e-12)
        METRICS["core at y=0"] = "%.1f mm" % ((cut[0][1] - cut[0][0]) * 1000)
        METRICS["post outline"] = "cap %.1f mm, gasket lips to %.1f mm" % (
            widths[0] * 1000, 2 * SECTION["lip_end"] * 1000)

    def test_panes_8_16_8_around_glass_y(self):
        glass = by_role(SECTION_PARTS, "glass")
        self.assertEqual(len(glass), 2 * (len(EDGES) - 1))
        for i, (a, b) in enumerate(zip(EDGES, EDGES[1:])):
            pair = sorted((p for p in glass if p["object"].startswith("02_bay%d_" % i)),
                          key=lambda p: p["verts"][0][1])
            self.assertEqual(len(pair), 2)
            for p, centre in zip(pair, SECTION["glass_y"]):
                ys = [v[1] for v in p["verts"]]
                self.assertAlmostEqual(max(ys) - min(ys), 0.008, delta=1e-12)
                self.assertAlmostEqual((max(ys) + min(ys)) / 2, centre, delta=1e-12)
                xs = [v[0] for v in p["verts"]]
                self.assertGreater(min(xs), a + SECTION["core"])
                self.assertLess(max(xs), b - SECTION["core"])
                for f in p["faces"]:
                    n = qa.unit(qa.newell([p["verts"][k] for k in f]))
                    self.assertAlmostEqual(max(abs(c) for c in n), 1.0, delta=1e-12)
            out, inn = ([v[1] for v in p["verts"]] for p in pair)
            self.assertAlmostEqual(min(inn) - max(out), 0.016, delta=1e-12)
        METRICS["section glass"] = "2 x 8 mm around y = %+.3f / %+.3f, cavity 16 mm" % SECTION["glass_y"]

    def test_meshes_closed_outward_planar(self):
        tris = 0
        self.assertTrue(all(p["closed"] for p in SECTION_PARTS))
        for p in SECTION_PARTS:
            r = qa.mesh_report(p["verts"], p["faces"])
            tris += r["tris"]
            self.assertEqual((r["bad_edges"], r["loose"], r["doubled"]), (0, 0, 0), p["name"])
            self.assertGreater(r["volume"], 0, p["name"])
            self.assertLess(r["planarity"], 1e-9, p["name"])
            self.assertGreater(r["min_area"], 1e-10, p["name"])
        METRICS["section parts / objects / triangles"] = "%d / %d / %d" % (
            len(SECTION_PARTS), len({p["object"] for p in SECTION_PARTS}), tris)

    def test_parts_separate_without_coincident_faces(self):
        near = [(A, B) for A, B in itertools.combinations(SECTION_SOLIDS, 2) if qa.boxes_near(A, B, 0.002)]
        self.assertEqual([(A.name, B.name) for A, B in near if qa.coincident_faces(A, B)], [])
        self.assertEqual([(A.name, B.name) for A, B in near if qa.intersecting(A, B)], [])
        gaps = {}
        for A, B in near:
            key = tuple(sorted((A.role, B.role)))
            gaps[key] = min(gaps.get(key, 1.0), qa.clearance(A, B))
        smallest = min(gaps.values())
        self.assertGreaterEqual(smallest, 0.0002 - 1e-9)
        METRICS["section pairs checked"] = len(near)
        METRICS["section min gap"] = "%.2f mm, glass to core %.2f mm" % (
            smallest * 1000, gaps[("core", "glass")] * 1000)

    def test_limits_snow_and_room(self):
        for parts in (PARTS, SECTION_PARTS):
            xs, ys, zs = ([v[i] for p in parts for v in p["verts"]] for i in range(3))
            self.assertGreater(min(ys), -0.12)
            self.assertLess(max(ys), SPEC["room"]["y"][1])
            self.assertGreater(min(xs), SPEC["room"]["x"][0])
            self.assertLess(max(xs), SPEC["room"]["x"][1])
        METRICS["extent"] = "x %.4f..%.4f, y %.4f..%.4f, z %.3f..%.3f m" % (
            min(xs), max(xs), min(ys), max(ys), min(zs), max(zs))

    def test_deterministic(self):
        self.assertEqual(BUILD.facade_parts(SPEC), PARTS)
        self.assertEqual(BUILD.facade_parts(SPEC, "section"), SECTION_PARTS)

    def test_section_no_path_around_the_panes(self):
        """Exact plan analysis of the closed panes, every post and frame: a ray reaches the room
        only through the four wide faces of one unit, never past or through a pane edge."""
        plan, paths, intervals = qa.Plan(SECTION_PARTS, Z_SLICE), Counter(), 0
        for f in FRAMES:
            x, y, _, _ = qa.contract.pose(f)
            for e in EDGES:
                if qa.screen(f, e + 0.1, 1) < 0 or qa.screen(f, e - 0.1, 1) > 1:
                    continue
                for x0, x1, hits in plan.intervals((x, y), e - 0.1, e + 0.1):
                    faces = []
                    for _, _, (a, b, part, fi) in hits:
                        if part["role"] != "glass":
                            break
                        faces.append((part["name"], "wide" if abs(a[1] - b[1]) < 1e-12 else "edge"))
                    else:
                        self.assertEqual([k for _, k in faces], ["wide"] * 4, (f, e, x0, x1))
                        names = [n for n, _ in faces]
                        self.assertEqual((names[0], names[2]), (names[1], names[3]))
                        self.assertEqual(names[0].replace("_out", "_in"), names[2])
                    paths["room" if len(faces) == len(hits) else "profile"] += 1
                    intervals += 1
        self.assertGreater(paths["room"], 0)
        METRICS["section paths"] = "%d elementary intervals: %d to the room, all through 4 wide faces, " \
                                   "0 past or through a pane edge" % (intervals, paths["room"])

    def test_section_refraction_without_double_darkening(self):
        """Closed panes with real refraction: four interfaces, parallel exit, no dark doubling."""
        counts, t_min, deviation = Counter(), 1.0, 0.0
        for f in range(1, SPEC["frames"] + 1, 24):
            for i, j in itertools.product(range(16), range(9)):
                o, d = qa.camera_ray(f, (i + 0.5) / 16, (j + 0.5) / 9, ASPECT)
                xs = [o[0] + (y - o[1]) / d[1] * d[0] for y in (-0.12, 0.2)]
                end, events, out = scene_near(SECTION_SOLIDS, min(xs) - 0.05, max(xs) + 0.05).trace(o, d)
                counts[len(events)] += 1
                self.assertLessEqual(len(events), 4)
                if len(events) == 4:
                    self.assertEqual([ev[1] for ev in events], [True, False, True, False])
                    names = [ev[0] for ev in events]
                    self.assertEqual((names[0], names[2]), (names[1], names[3]))
                    self.assertEqual(names[0].replace("_out", "_in"), names[2])
                    t_min = min(t_min, (1 - qa.fresnel(events[0][2])) ** 4)
                    deviation = max(deviation, math.acos(min(1.0, qa.dot(d, out))))
        self.assertGreater(counts[4], 0)
        self.assertGreaterEqual(t_min, 0.80)
        self.assertLess(deviation, 1e-7)
        METRICS["section rays by interface count"] = dict(sorted(counts.items()))
        METRICS["section 4-interface transmittance"] = ">= %.3f, direction change %.1e rad" % (t_min, deviation)


class OpticalPlanes(unittest.TestCase):
    """Rendering mode: one intentionally open face per pane on continuity.glass_y."""

    def test_two_open_planes_per_bay(self):
        self.assertEqual(len(PLANES), 2 * (len(EDGES) - 1))
        self.assertEqual(by_role(PARTS, "glass"), PLANES)
        glass_faces = 0
        for i, (a, b) in enumerate(zip(EDGES, EDGES[1:])):
            pair = [p for p in PLANES if p["object"].startswith("02_bay%d_" % i)]
            self.assertEqual([p["name"][-3:] for p in pair], ["out", "_in"])
            for p, y in zip(pair, SECTION["glass_y"]):
                glass_faces += len(p["faces"])
                self.assertEqual((len(p["verts"]), len(p["faces"])), (4, 1))
                self.assertEqual(len(qa.open_edges(p["faces"])), 4)
                pts = [p["verts"][k] for k in p["faces"][0]]
                self.assertEqual(qa.unit(qa.newell(pts)), (0.0, -1.0, 0.0))
                self.assertEqual({v[1] for v in p["verts"]}, {y})
                xs, zs = [v[0] for v in p["verts"]], [v[2] for v in p["verts"]]
                self.assertAlmostEqual(min(xs), a + SECTION["glass_edge"], delta=1e-12)
                self.assertAlmostEqual(max(xs), b - SECTION["glass_edge"], delta=1e-12)
                self.assertAlmostEqual(min(zs), SECTION["glass_bottom"], delta=1e-12)
                self.assertAlmostEqual(max(zs), SECTION["mirror"] - SECTION["glass_bottom"], delta=1e-12)
        self.assertEqual(glass_faces, len(PLANES))
        rest = [p for p in PARTS if p["role"] != "glass"]
        self.assertEqual(rest, [p for p in SECTION_PARTS if p["role"] != "glass"])
        self.assertTrue(all(p["closed"] for p in rest))
        METRICS["optical glass"] = "%d single quads at y = %+.3f / %+.3f, normal -Y, 0 other glass faces" % (
            len(PLANES), *SECTION["glass_y"])

    def test_planes_clear_of_closed_parts(self):
        gaps = {}
        for P in (s for s in SOLIDS if not s.part["closed"]):
            for S in SOLIDS:
                if S.part["closed"] and qa.boxes_near(P, S, 0.002):
                    self.assertFalse(qa.crosses(P, S), (P.name, S.name))
                    self.assertFalse(any(qa.inside(v, S) for v in P.verts), (P.name, S.name))
                    gaps[S.role] = min(gaps.get(S.role, 1.0), qa.clearance(P, S))
        self.assertGreaterEqual(min(gaps.values()), 0.0002 - 1e-9)
        METRICS["plane clearance"] = ", ".join("%s %s%.2f mm" % (k, ">= " if v >= 0.002 - 1e-12 else "", v * 1000)
                                               for k, v in sorted(gaps.items()))

    def test_uv_and_split_normals_of_the_planes(self):
        for p in PLANES:
            face = p["faces"][0]
            uv = BUILD._box_uv([p["verts"][k] for k in face])
            self.assertEqual(uv, [(p["verts"][k][0], p["verts"][k][2]) for k in face])
            self.assertEqual(qa.corner_normals(p), [[(0.0, -1.0, 0.0)] * 4])
        METRICS["plane UV / split normals"] = "UV = (x, z) in metres; 4 corners (0, -1, 0)"

    def test_reproduce_double_response(self):
        """Round 1 issue: closed panes give 4 glass faces per ray, 07 answers each as a pane."""
        rows = []
        for f in (115, 279):
            for parts in (SECTION_SOLIDS, SOLIDS):
                faces, room, refl = Counter(), 0, []
                for i, j in itertools.product(range(32), range(18)):
                    o, d = qa.camera_ray(f, (i + 0.5) / 32, (j + 0.5) / 18, ASPECT)
                    xs = [o[0] + (y - o[1]) / d[1] * d[0] for y in (-0.12, 0.2)]
                    scene = scene_near(parts, min(xs) - 0.05, max(xs) + 0.05)
                    hits, p = [], o
                    while True:
                        h = scene.first(p, d)
                        if h is None or h[1].role != "glass":
                            break
                        hits.append(abs(qa.dot(d, h[2])))
                        p = tuple(p[k] + (h[0] + 1e-7) * d[k] for k in range(3))
                    if h is None:
                        room += 1
                        faces[len(hits)] += 1
                        refl.append(qa.stack(qa.plate(hits[0]), len(hits)))
                self.assertEqual(len(faces), 1)
                count = next(iter(faces))
                self.assertEqual(count, 4 if parts is SECTION_SOLIDS else 2)
                r = sum(refl) / len(refl)
                rows.append("%d %s: %d room rays x %d faces, R %.3f, R/T %.3f" % (
                    f, "closed" if count == 4 else "planes", room, count, r, r / (1 - r)))
        METRICS["07 response per room ray (thin-plate model, n=1.52)"] = "; ".join(rows)

    def test_build_has_no_duplicate_wide_faces(self):
        """Every glass face lies on glass_y: nothing parallel at +-4 mm to render or reflect twice."""
        planes = Counter()
        for p in PARTS:
            if p["role"] == "glass":
                for f in p["faces"]:
                    planes[round(p["verts"][f[0]][1], 9)] += 1
        self.assertEqual(sorted(planes), sorted(SECTION["glass_y"]))


class Camera(unittest.TestCase):
    def test_mask_axes_match_post_centres(self):
        worst, seen = 0.0, Counter()
        for f in FRAMES:
            cam_z = qa.contract.pose(f)[2]
            cuts = sorted(a for a, _ in spans(f).values())[1:]
            inside = [screen_x(f, e) for e in EDGES[1:-1] if 0 < screen_x(f, e) < 1]
            self.assertEqual(cuts, sorted(inside))
            for e in EDGES:
                axis = screen_x(f, e)
                for z in (cam_z, 0.84, 2.0):
                    self.assertLess(abs(qa.project(f, (e, 0.0, z), ASPECT)[0] - axis) * 3840, 1e-6)
                if e in (EDGES[0], EDGES[-1]):
                    self.assertFalse(0 <= axis <= 1)
                    continue
                if 0 < axis < 1:
                    for W in WIDTHS:
                        worst = max(worst, abs(round(W * axis) - W * axis))
                        seen[W] += 1
        self.assertLessEqual(worst, 0.5)
        METRICS["mask edges round(W*screen_x)"] = "%s axis-frames; |edge - axis| <= %.3f px" % (
            dict(seen), worst)

    def test_mask_edge_on_opaque_profile(self):
        """Exact plan visibility, all 288 frames: opaque columns on both sides of the rounded edge."""
        for z in (0.75, 2.15):
            self.assertEqual(qa.Plan(PARTS, z).signature(), PLAN.signature())
        least, pairs = {}, {}
        for f in FRAMES:
            for e in EDGES[1:-1]:
                axis = screen_x(f, e)
                if not 0 < axis < 1:
                    continue
                runs = opaque_runs(f, e)
                for W in WIDTHS:
                    edge = round(W * axis)
                    for tag, (lo, hi) in zip(("first hit opaque", "path ends on profile"), runs):
                        m = min(edge - qa.screen(f, lo, W), qa.screen(f, hi, W) - edge)
                        key = (W, tag)
                        least[key] = min(least.get(key, (math.inf,)), (m, f, e))
                        for pair in CROSSINGS:
                            if f in pair:
                                pairs[key + (pair,)] = min(pairs.get(key + (pair,), math.inf), m)
        for (W, tag), (m, f, e) in sorted(least.items()):
            core_px = SECTION["core"] * px_per_metre(W)
            self.assertGreaterEqual(m, core_px, (W, tag, f, e))
            METRICS["margin %d px, %s" % (W, tag)] = "min %.1f px (frame %d, post %+.1f); %s" % (
                m, f, e, ", ".join("%d-%d: %.1f" % (pair + (pairs[(W, tag, pair)],)) for pair in CROSSINGS))

    def test_mask_edge_3d_spot_check(self):
        """Full 3D rays at pixel centres of the crossing frames agree with the plan analysis."""
        checked = 0
        for pair in CROSSINGS:
            for f in pair:
                e = min(EDGES[1:-1], key=lambda x: abs(screen_x(f, x) - 0.5))
                scene = scene_near(SOLIDS, e - 0.3, e + 0.3)
                first = opaque_runs(f, e)[0]
                for W in WIDTHS:
                    H = W * 9 // 16
                    lo, hi = qa.screen(f, first[0], W), qa.screen(f, first[1], W)
                    for sy in (0.5 / H, 0.5, 1 - 0.5 / H):
                        run = []
                        for c in range(math.floor(lo) - 2, math.ceil(hi) + 2):
                            o, d = qa.camera_ray(f, (c + 0.5) / W, sy, ASPECT)
                            hit = scene.first(o, d)
                            if hit and hit[1].role in OPAQUE:
                                run.append(c)
                            checked += 1
                        self.assertEqual(run, list(range(run[0], run[-1] + 1)))
                        self.assertLessEqual(abs(run[0] - lo), 1.0)
                        self.assertLessEqual(abs(run[-1] + 1 - hi), 1.0)
        METRICS["3D spot check of the mask margin"] = "%d pixel rays, frames %s, 3 rows" % (
            checked, ", ".join("%d-%d" % p for p in CROSSINGS))

    def test_control_rays_through_open_bays(self):
        """Rays from the camera poses through the centre and the daylight edges of every bay."""
        stats, rays = Counter(), 0
        lip = SECTION["lip_end"]
        scenes = {i: scene_near(SOLIDS, a - 0.2, b + 0.2) for i, (a, b) in enumerate(zip(EDGES, EDGES[1:]))}
        for f in FRAMES:
            x, y, z, _ = qa.contract.pose(f)
            for i, (a, b) in enumerate(zip(EDGES, EDGES[1:])):
                targets = {"centre": (a + b) / 2, "edge": a + lip + 0.001, "edge ": b - lip - 0.001,
                           "lip": a + lip - 0.001, "lip ": b - lip + 0.001}
                for name, xt in targets.items():
                    for sy in (0.05, 0.5, 0.95):
                        zt = z + (0.5 - sy) * SENSOR / (ASPECT * LENS) * -y
                        sx = qa.project(f, (xt, 0.0, zt), ASPECT)[0]
                        if not 0 <= sx <= 1:
                            continue
                        o = (x, y, z)
                        d = qa.unit(qa.sub((xt, 0.0, zt), o))
                        end, events, _ = scenes[i].trace(o, d)
                        planes = [ev[0] for ev in events]
                        self.assertTrue(all(ev[1] is None for ev in events))
                        if end == "miss":
                            self.assertEqual(planes, ["02_bay%d_glass_out" % i, "02_bay%d_glass_in" % i])
                        else:
                            self.assertIn(end, OPAQUE)
                            self.assertLessEqual(len(planes), 2)
                        if name == "centre":
                            self.assertEqual(end, "miss")
                        stats["%s %s %d" % (name.strip(), "room" if end == "miss" else end, len(planes))] += 1
                        rays += 1
        gaps = 0
        for f in FRAMES:
            x, y, _, _ = qa.contract.pose(f)
            for e in EDGES:
                if qa.screen(f, e + 0.1, 1) < 0 or qa.screen(f, e - 0.1, 1) > 1:
                    continue
                for x0, x1, hits in PLAN.intervals((x, y), e - 0.1, e + 0.1):
                    first, planes, end = qa.classify(hits) if hits else ("room", 0, "room")
                    gaps += end == "room" and planes != 2
        self.assertEqual(gaps, 0)
        METRICS["control rays"] = "%d rays: %s" % (rays, dict(sorted(stats.items())))
        METRICS["transparent gaps through the profile"] = "0 (exact plan analysis, every post, 288 frames)"

    def test_no_horizontal_band_in_view(self):
        W, H = 1920, 1080
        closest = math.inf
        for f in FRAMES:
            for p in by_role(PARTS, "sill", "sill_cap", "head", "head_cap", "block", "flashing", "gasket"):
                if p["orient"] != "h":
                    continue
                sy = [qa.project(f, v, ASPECT)[1] for v in p["verts"]]
                below, above = min(sy) > 1, max(sy) < 0
                self.assertTrue(below or above, (f, p["name"]))
                closest = min(closest, (min(sy) - 1) * H if below else -max(sy) * H)
        METRICS["horizontal members outside the frame"] = "all frames, nearest %.0f px from the edge at %dx%d" % (
            closest, W, H)

    def test_review_frames(self):
        review, lines = {1, SPEC["frames"]}, []
        for i, e in enumerate(EDGES):
            pts = [v for p in post_parts(PARTS, i) for v in p["verts"]]
            seen = [f for f in FRAMES
                    if min(qa.project(f, v, ASPECT)[0] for v in pts) < 1 and max(qa.project(f, v, ASPECT)[0] for v in pts) > 0]
            axis = [f for f in FRAMES if 0 <= screen_x(f, e) <= 1]
            if seen:
                review.update((seen[0], seen[-1]))
                lines.append("x=%+.1f profile %d-%d, axis %s" % (
                    e, seen[0], seen[-1], "%d-%d" % (axis[0], axis[-1]) if axis else "never"))
            else:
                lines.append("x=%+.1f never in frame" % e)
        depth = min(qa.project(f, v, ASPECT)[2] for f in FRAMES for p in PARTS for v in p["verts"])
        self.assertGreater(depth, 0.1)
        METRICS["nearest depth from camera"] = "%.3f m" % depth
        METRICS["posts in frame"] = "; ".join(lines)
        METRICS["review frames"] = sorted(review)


class CapEdge(unittest.TestCase):
    """The street face of the cap: satin edge, V groove, gasket; 85 mm cap, 65 mm core."""

    def test_widths_kept(self):
        loop, labels = BUILD._cap(SECTION)
        us = [u for u, _ in loop]
        self.assertAlmostEqual(max(us) - min(us), 0.085, delta=1e-12)
        self.assertEqual(len(loop), len(labels))
        core = slice_loop(BUILD.mullion_profile(SECTION), 0.0)
        self.assertEqual(core, [(-0.0325, 0.0325)])
        groove = [loop[k] for k, t in enumerate(labels) if t == "groove"]
        self.assertTrue(all(abs(u) > SECTION["core"] - 0.003 for u, _ in groove))
        METRICS["cap street face"] = ("85 mm: face %.0f, V groove %.0f x %.1f deep, rib %.0f, satin R%.0f, "
                                      "gasket %.0f beyond the cap (mm)") % (
            2 * min(abs(u) for u, _ in groove) * 1000, BUILD.CAP_GROOVE * 1000, BUILD.CAP_GROOVE * 500,
            BUILD.CAP_RIB * 1000, BUILD.CAP_EDGE * 1000, BUILD.GASKET_REVEAL * 1000)

    def test_satin_edge_split_normals(self):
        """Blender corner normals: flat street face and rib split from the smooth round."""
        cap = next(p for p in PARTS if p["role"] == "cap")
        e = cap["pivot"][0]
        normals = qa.corner_normals(cap)
        edge = [k for k, t in enumerate(cap["labels"]) if t == "edge"]
        self.assertEqual([k for k, s in enumerate(cap["smooth"]) if s], edge)
        angles = BUILD.EDGE_ANGLES
        self.assertEqual(len(edge), 2 * (len(angles) - 1))
        mids = [(a + b) / 2 for a, b in zip(angles, angles[1:])]
        expect = [mids[0]] + [(a + b) / 2 for a, b in zip(mids, mids[1:])] + [mids[-1]]
        worst, steps = 0.0, []
        for fi, (face, tag) in enumerate(zip(cap["faces"], cap["labels"])):
            fn = qa.unit(qa.newell([cap["verts"][k] for k in face]))
            for vk, n in zip(face, normals[fi]):
                if tag != "edge":
                    self.assertEqual(n, fn)
                    continue
                u, y = cap["verts"][vk][0] - e, cap["verts"][vk][1]
                cu = math.copysign(SECTION["post"] - BUILD.CAP_EDGE, u)
                a = math.degrees(math.atan2(abs(u - cu), SECTION["cap_face"] + BUILD.CAP_EDGE - y))
                j = min(range(len(angles)), key=lambda i: abs(angles[i] - a))
                self.assertAlmostEqual(a, angles[j], delta=1e-9)
                shade = math.degrees(math.atan2(abs(n[0]), -n[1]))
                worst = max(worst, abs(shade - expect[j]))
                if j in (0, len(angles) - 1):
                    steps.append(abs(shade - angles[j]))
        self.assertLess(worst, 1e-6)
        self.assertLessEqual(max(steps), 1.5 + 1e-9)
        self.assertEqual(expect, sorted(expect))
        front = [n for fi, t in enumerate(cap["labels"]) if t in ("face", "rib") for n in normals[fi]]
        self.assertTrue(all(n == (0.0, -1.0, 0.0) for n in front))
        METRICS["cap split normals"] = ("face and rib corners (0, -1, 0); round of %d smooth strips per side, "
                                        "shading %s deg, step to the flat neighbours %.1f deg") % (
            len(angles) - 1, "/".join("%g" % round(x, 2) for x in expect), max(steps))

    def test_edge_groove_gasket_at_960(self):
        rows, least = [], {}
        for pair in CROSSINGS:
            for f in pair:
                e = min(EDGES[1:-1], key=lambda x: abs(screen_x(f, x) - 0.5))
                near = "L" if qa.contract.pose(f)[0] < e else "R"
                seen = visible(f, e)
                for side in ("L", "R"):
                    w = {k: seen.get((side, k), 0.0) * 960 for k in ("cap edge", "cap groove", "cap rib", "gasket")}
                    role = "near" if side == near else "far"
                    for k, v in w.items():
                        least[(role, k)] = min(least.get((role, k), math.inf), v)
                    if f in (81, 144):
                        rows.append("%d %s: edge %.1f, groove %.1f, gasket %.1f" % (
                            f, role, w["cap edge"], w["cap groove"], w["gasket"]))
        for role in ("near", "far"):
            self.assertGreaterEqual(least[(role, "cap edge")], 2.0)
            self.assertGreaterEqual(least[(role, "cap groove")], 2.0)
        self.assertGreaterEqual(least[("near", "gasket")], 2.0)
        far_frontal = min(visible(f, 0)[(side, "gasket")] for f in (144, 145) for side in "LR") * 960
        self.assertGreaterEqual(far_frontal, 2.0)
        METRICS["px at 960, crossing frames"] = "; ".join(rows) + (
            "; minimum near/far: edge %.1f/%.1f, groove %.1f/%.1f, gasket %.1f/%.1f, rib %.1f" % (
                least[("near", "cap edge")], least[("far", "cap edge")], least[("near", "cap groove")],
                least[("far", "cap groove")], least[("near", "gasket")], least[("far", "gasket")],
                least[("near", "cap rib")]))

    def test_satin_against_flat_chamfer(self):
        """Same frames, camera and source: where the cap mirrors the passing car to the camera,
        and how wide a fan of directions the visible edge reflects."""
        counts = {}
        for edge in BUILD.EDGE_MODES:
            glints, fans, cosines = edge_study(edge)
            counts[edge] = sum(1 for hits in glints.values() if any(h[0] == "edge" for h in hits))
            runs, slide = [], 0.0
            for e in EDGES:
                frames = sorted(f for ee, f in glints if ee == e)
                if not frames:
                    continue
                if edge == "satin":
                    self.assertLessEqual(max(b - a for a, b in zip(frames, frames[1:] + frames[-1:])), 2)
                tags = []
                for f in frames:
                    on_edge = sorted(h for h in glints[(e, f)] if h[0] == "edge")
                    tags.append((f, ("round " if edge == "satin" else "chamfer ") + on_edge[0][1] if on_edge else "face"))
                    for h in on_edge:
                        for g in glints.get((e, f - 1), ()):
                            if g[:2] == h[:2]:
                                axis = 1920 * (screen_x(f, e) - screen_x(f - 1, e))
                                slide = max(slide, abs(h[2] - g[2] - axis))
                groups = [list(g) for _, g in itertools.groupby(tags, key=lambda x: x[1])]
                runs.append("post %+.1f: %s" % (e, ", ".join("%s %d-%d" % (g[0][1], g[0][0], g[-1][0]) for g in groups)))
            fan, cos_i = sorted(fans)[len(fans) // 2], sorted(cosines)[len(cosines) // 2]
            text = "car glint on the edge in %d post-frames; fan of reflected directions median %.0f deg, " \
                   "min cos_i median %.2f" % (counts[edge], fan, cos_i)
            if edge == "satin":
                self.assertLess(slide, 3.0)
                self.assertGreater(fan, 90.0)
                text += "; slides <= %.1f px/frame against the post at 1920" % slide
            METRICS["edge variant %s" % edge] = text + "; " + "; ".join(runs)
        self.assertGreater(counts["satin"], 150)
        self.assertGreater(counts["satin"], counts["chamfer"])

    def test_no_painted_stripe(self):
        for p in by_role(PARTS, "cap", "core"):
            self.assertEqual(p["material"], "aluminum")
        self.assertEqual({p["material"] for p in PARTS}, {"aluminum", "glass", "rubber"})


class Interfaces(unittest.TestCase):
    """Joints with unit 05: floor z=0, soffit continuity.soffit_z (old spec: room top)."""

    def test_head_at_the_soffit(self):
        soffit = (SPEC.get("continuity") or {}).get("soffit_z", SPEC["room"]["z"][1])
        self.assertEqual(SECTION["soffit"], soffit)
        heads = by_role(PARTS, "head")
        self.assertAlmostEqual(min(v[2] for p in heads for v in p["verts"]), soffit + 0.003, delta=1e-12)
        glass_top = max(v[2] for p in PLANES for v in p["verts"])
        self.assertAlmostEqual(glass_top, soffit + 0.025, delta=1e-12)
        for z in (SECTION["floor"], soffit):
            for p in PARTS:
                for f in p["faces"]:
                    self.assertFalse(all(abs(p["verts"][k][2] - z) < 1e-9 for k in f), (p["name"], z))
        top, bottom, reach = -math.inf, math.inf, math.inf
        for f in FRAMES:
            x, y, z, _ = qa.contract.pose(f)
            slope = SENSOR / (2 * ASPECT * LENS)
            for yy in (-0.07, 0.0, 0.14):
                top = max(top, z + slope * (yy - y))
                bottom = min(bottom, z - slope * (yy - y))
            reach = min(reach, y + (soffit - z) / slope)
        self.assertLess(top, soffit - 0.5)
        self.assertGreater(bottom, SECTION["floor"] + 0.5)
        above = [v for p in PARTS for v in p["verts"] if v[2] > soffit]
        box = [(min(v[i] for v in above), max(v[i] for v in above)) for i in range(3)]
        METRICS["05 joint"] = ("soffit %.2f: daylight to %.3f, glass to %.3f; frame at the facade z %.2f..%.2f; "
                               "soffit seen through the glass from y >= %.2f m; 02 above the soffit: "
                               "x %.3f..%.3f, y %.3f..%.3f, z %.3f..%.3f") % (
            soffit, soffit + 0.003, glass_top, bottom, top, reach, *box[0], *box[1], *box[2])

    def test_visible_unit_edges(self):
        worst = Counter()
        for f in FRAMES:
            for e in EDGES[1:-1]:
                for (side, tag), share in visible(f, e).items():
                    if tag.startswith("glass>") and tag != "glass>room":
                        for W in WIDTHS:
                            worst[(tag, W)] = max(worst[(tag, W)], share * W)
        self.assertGreater(worst[("glass>seal", 960)], 0.0)
        METRICS["seen through the outer plane (max px 960/1920)"] = ", ".join(
            "%s %.1f/%.1f" % (tag[6:], worst[(tag, 960)], worst[(tag, 1920)])
            for tag in sorted({t for t, _ in worst}))


class Build(unittest.TestCase):
    def run_build(self, stage, bpy=None, extra=None, spec=SPEC, **kw):
        bpy = bpy or qa.FakeBpy()
        mats = {name: type("Material", (), {"name": name})() for name in spec["materials"]}
        mats.update(extra or {})
        coll = qa.FakeCollection()
        ctx = dict(bpy=bpy, scene=qa.Untouchable(), collection=coll, stage=stage, spec=spec,
                   materials=mats, lots=spec["example_lots"], root=qa.ROOT, exposure=-1.05)
        made = BUILD.build(ctx, **kw)
        return bpy, coll, made, mats

    def check(self, parts, coll, made, mats, bpy):
        groups = {}
        for p in parts:
            groups.setdefault(p["object"], []).append(p)
        self.assertEqual(coll.linked, made)
        self.assertEqual(len(made), len(groups))
        snap = []
        for obj in made:
            group = groups[obj.name]
            mesh = obj.data
            self.assertTrue(obj.name.startswith("02_") and mesh.name == obj.name)
            self.assertEqual(obj.location, group[0]["pivot"])
            self.assertEqual((obj["unit"], obj["role"]), ("02", group[0]["role"]))
            world = [tuple(a + b for a, b in zip(v, obj.location)) for v in mesh.verts]
            expect = [v for p in group for v in p["verts"]]
            self.assertEqual(len(world), len(expect))
            self.assertTrue(all(math.dist(a, b) < 1e-12 for a, b in zip(world, expect)))
            self.assertEqual(mesh.polygons.values["use_smooth"], [s for p in group for s in p["smooth"]])
            self.assertEqual(mesh.uv_layers[0].uv.values[0], "vector")
            self.assertEqual(len(mesh.uv_layers[0].uv.values[1]), 2 * sum(len(f) for f in mesh.faces))
            expected = {"glass": mats["glass"], "aluminum": mats["aluminum"]}.get(
                group[0]["material"], bpy.data.materials.get("02_epdm"))
            self.assertIs(mesh.materials[0], expected)
            self.assertTrue(mesh.updated)
            snap.append((obj.name, mesh.verts, mesh.faces, obj.location))
        return snap

    def test_build_with_stub_every_stage(self):
        snapshots = []
        for stage in STATES:
            bpy, coll, made, mats = self.run_build(stage)
            snapshots.append(self.check(PARTS, coll, made, mats, bpy))
            self.assertEqual(list(bpy.data.materials), ["02_epdm"])
            planes = [o for o in made if o["role"] == "glass"]
            self.assertTrue(planes and all(len(o.data.faces) == 1 for o in planes))
        self.assertTrue(all(s == snapshots[0] for s in snapshots))
        bpy, coll, made, mats = self.run_build("home", glass="section")
        self.check(SECTION_PARTS, coll, made, mats, bpy)
        self.assertTrue(all(len(o.data.faces) == 6 for o in made if o["role"] == "glass"))
        epdm = bpy.data.materials["02_epdm"]
        self.assertEqual(epdm.node_tree.nodes[0].inputs["Roughness"].default_value, 0.55)
        METRICS["build(ctx) with bpy stand-in"] = "%d objects per stage, identical in %s; glass='section' builds" % (
            len(made), ", ".join(STATES))

    def test_material_reuse_and_fallbacks(self):
        bpy = self.run_build("shell")[0]
        self.run_build("home", bpy=bpy)
        self.assertEqual(list(bpy.data.materials), ["02_epdm"])
        rubber = type("Material", (), {"name": "rubber"})()
        bpy, _, made, _ = self.run_build("finish", extra={"rubber": rubber})
        self.assertEqual(list(bpy.data.materials), [])
        self.assertIn(rubber, [o.data.materials[0] for o in made])
        bpy = self.run_build("drawing", bpy=qa.FakeBpy("empty"))[0]
        tree = bpy.data.materials["02_epdm"].node_tree
        self.assertEqual(sorted(n.type for n in tree.nodes), ["BSDF_PRINCIPLED", "OUTPUT_MATERIAL"])
        self.assertEqual(len(tree.links), 1)
        with self.assertRaises(ValueError):
            self.run_build("night")
        with self.assertRaises(ValueError):
            self.run_build("home", glass="both")

    def test_old_and_new_spec(self):
        """An older spec without continuity builds as in round 1; the round 2 values move the head."""
        old = copy.deepcopy(SPEC)
        old.pop("continuity", None)
        s = BUILD.section(old)
        self.assertEqual((s["glass_y"], s["mirror"]), ((-0.012, 0.012), old["room"]["z"][1]))
        bpy, coll, made, mats = self.run_build("shell", spec=old)
        self.assertEqual(len(made), len({p["object"] for p in PARTS}))
        new = copy.deepcopy(old)
        new["continuity"] = {"glass_y": [-0.012, 0.012], "soffit_z": 2.8}
        s = BUILD.section(new)
        self.assertEqual((s["glass_y"], s["mirror"]), ((-0.012, 0.012), 2.8))
        bad = copy.deepcopy(new)
        bad["continuity"]["glass_y"] = [-0.004, 0.004]
        with self.assertRaises(ValueError):
            BUILD.section(bad)

    def test_source_rules(self):
        src = (qa.HERE / "build.py").read_text(encoding="utf8")
        tree = ast.parse(src)
        imports = {a.name for n in ast.walk(tree) if isinstance(n, (ast.Import, ast.ImportFrom)) for a in n.names}
        attrs = {n.attr for n in ast.walk(tree) if isinstance(n, ast.Attribute)}
        names = {n.id for n in ast.walk(tree) if isinstance(n, ast.Name)}
        keys = {n.slice.value for n in ast.walk(tree)
                if isinstance(n, ast.Subscript) and isinstance(n.slice, ast.Constant)}
        self.assertEqual(imports, {"math"})
        self.assertFalse(attrs & {"ops", "context", "render", "world", "frame_set", "scene", "view_layer",
                                  "collections", "unlink", "remove", "view_settings"})
        self.assertFalse(names & {"open", "exec", "eval", "__import__", "random"})
        self.assertFalse(keys & {"scene", "exposure"})
        self.assertIn('ctx["collection"].objects.link', src)


def tearDownModule():
    print("\n--- unit 02 metrics ---")
    for key, value in METRICS.items():
        print("%s: %s" % (key, value))


if __name__ == "__main__":
    unittest.main(verbosity=2)
