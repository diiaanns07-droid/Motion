"""Offline tests for unit 02. Run: python units/02-facade/test_facade.py

Geometry, contacts, mask axes at two resolutions, ray-traced coverage of the
stage boundary, glass interfaces and the build(ctx) path through a bpy stand-in.
These are measurements of the geometry and the contract camera, not a render.
"""
import ast
import itertools
import math
import sys
import unittest
from pathlib import Path

sys.dont_write_bytecode = True
sys.path.insert(0, str(Path(__file__).resolve().parent))
import qa  # noqa: E402
from contract import screen_x, spans  # noqa: E402

SPEC = qa.SPEC
EDGES = SPEC["panes"]["edges"]
STATES = SPEC["panes"]["states"]
FRAMES = range(1, SPEC["frames"] + 1)
RESOLUTIONS = ((1920, 1080), (3840, 2160))
OPAQUE = {"core", "cap", "gasket", "seal"}
BUILD = qa.load_build()
PARTS = BUILD.facade_parts(SPEC)
SOLIDS = [qa.Solid(p) for p in PARTS]
SECTION = BUILD.section(SPEC)
METRICS = {}


def by_role(*roles):
    return [p for p in PARTS if p["role"] in roles]


def post_parts(i):
    return [p for p in PARTS if p["object"].startswith("02_post%d_" % i)]


def slice_loop(loop, y):
    """Intervals of a closed 2D loop (u, y) on the line y = const."""
    xs = []
    for (u0, y0), (u1, y1) in zip(loop, loop[1:] + loop[:1]):
        if (y0 - y) * (y1 - y) < 0:
            xs.append(u0 + (y - y0) * (u1 - u0) / (y1 - y0))
    xs.sort()
    return list(zip(xs[::2], xs[1::2]))


def scene_near(x0, x1):
    return qa.Scene([s for s in SOLIDS if s.lo[0] <= x1 and s.hi[0] >= x0])


class Geometry(unittest.TestCase):
    def test_posts_on_axes(self):
        widths = []
        for i, e in enumerate(EDGES):
            parts = post_parts(i)
            self.assertEqual(sorted(p["role"] for p in parts), ["cap", "core"] + ["gasket"] * 4)
            for p in parts:
                self.assertEqual(p["pivot"], (e, 0.0, 0.0))
                xs = [v[0] for v in p["verts"]] if p["role"] != "gasket" else []
                if xs:
                    self.assertAlmostEqual((min(xs) + max(xs)) / 2, e, delta=1e-12)
            xs = [v[0] for p in parts for v in p["verts"]]
            self.assertAlmostEqual(min(xs) + max(xs), 2 * e, delta=1e-12)
            core = next(p for p in parts if p["role"] == "core")
            zs = [v[2] for v in core["verts"]]
            self.assertLess(min(zs), SPEC["room"]["z"][0])
            self.assertGreater(max(zs), SPEC["room"]["z"][1])
            cap = next(p for p in parts if p["role"] == "cap")
            widths.append(max(v[0] for v in cap["verts"]) - min(v[0] for v in cap["verts"]))
        self.assertTrue(all(abs(w - SPEC["panes"]["post_width"]) < 1e-12 for w in widths))
        cut = slice_loop(BUILD.mullion_profile(SECTION), 0.0)
        self.assertEqual(len(cut), 1)
        self.assertAlmostEqual(cut[0][0], -0.0325, delta=1e-12)
        self.assertAlmostEqual(cut[0][1], 0.0325, delta=1e-12)
        METRICS["core at y=0"] = "%.1f mm" % ((cut[0][1] - cut[0][0]) * 1000)
        METRICS["post outline"] = "%.1f mm cap/stop, gasket lips to %.1f mm" % (
            widths[0] * 1000, 2 * (SECTION["post"] + SECTION["lip"]) * 1000)

    def test_glass_between_posts_at_y0(self):
        glass = by_role("glass")
        self.assertEqual(len(glass), 2 * (len(EDGES) - 1))
        for i, (a, b) in enumerate(zip(EDGES, EDGES[1:])):
            pair = sorted((p for p in glass if p["object"].startswith("02_bay%d_" % i)),
                          key=lambda p: p["verts"][0][1])
            self.assertEqual(len(pair), 2)
            out, inn = ([v[1] for v in p["verts"]] for p in pair)
            self.assertAlmostEqual(min(inn) - max(out), SECTION["cavity"], delta=1e-12)
            for p in pair:
                xs, ys = [v[0] for v in p["verts"]], [v[1] for v in p["verts"]]
                self.assertGreater(min(xs), a + SECTION["core"])
                self.assertLess(max(xs), b - SECTION["core"])
                self.assertLessEqual(max(abs(y) for y in ys), 0.016 + 1e-12)
                for f in p["faces"]:
                    n = qa.unit(qa.newell([p["verts"][k] for k in f]))
                    self.assertAlmostEqual(max(abs(c) for c in n), 1.0, delta=1e-12)
        METRICS["glass"] = "2 x 8 mm, cavity 16 mm, |y| <= 16 mm, edges 1.5 mm from the core"

    def test_meshes_closed_outward_planar(self):
        tris = 0
        for p in PARTS:
            r = qa.mesh_report(p["verts"], p["faces"])
            tris += r["tris"]
            self.assertEqual((r["bad_edges"], r["loose"], r["doubled"]), (0, 0, 0), p["name"])
            self.assertGreater(r["volume"], 0, p["name"])
            self.assertLess(r["planarity"], 1e-9, p["name"])
            self.assertGreater(r["min_area"], 1e-10, p["name"])
        METRICS["parts / objects / triangles"] = "%d / %d / %d" % (
            len(PARTS), len({p["object"] for p in PARTS}), tris)

    def test_parts_separate_without_coincident_faces(self):
        near = [(A, B) for A, B in itertools.combinations(SOLIDS, 2) if qa.boxes_near(A, B, 0.002)]
        self.assertEqual([(A.name, B.name) for A, B in near if qa.coincident_faces(A, B)], [])
        self.assertEqual([(A.name, B.name) for A, B in near if qa.intersecting(A, B)], [])
        gaps = {}
        for A, B in near:
            key = tuple(sorted((A.role, B.role)))
            gaps[key] = min(gaps.get(key, 1.0), qa.clearance(A, B))
        smallest = min(gaps.values())
        self.assertGreaterEqual(smallest, 0.0002 - 1e-9)
        METRICS["pairs checked"] = len(near)
        METRICS["min gap"] = "%.2f mm (gasket/glass/frame, seal/glass, block/glass)" % (smallest * 1000)
        METRICS["glass to core"] = "%.2f mm" % (gaps[("core", "glass")] * 1000)

    def test_limits_snow_and_room(self):
        ys = [v[1] for p in PARTS for v in p["verts"]]
        xs = [v[0] for p in PARTS for v in p["verts"]]
        self.assertGreater(min(ys), -0.12)
        self.assertLess(max(ys), SPEC["room"]["y"][1])
        self.assertGreater(min(xs), SPEC["room"]["x"][0])
        self.assertLess(max(xs), SPEC["room"]["x"][1])
        zs = [v[2] for p in PARTS for v in p["verts"]]
        METRICS["extent"] = "x %.4f..%.4f, y %.4f..%.4f, z %.3f..%.3f m" % (
            min(xs), max(xs), min(ys), max(ys), min(zs), max(zs))

    def test_deterministic(self):
        self.assertEqual(BUILD.facade_parts(SPEC), PARTS)


class Camera(unittest.TestCase):
    def test_mask_axes_match_post_centres(self):
        for W, H in RESOLUTIONS:
            aspect, core_px = W / H, math.inf
            for f in FRAMES:
                cam_z = qa.contract.pose(f)[2]
                for e in EDGES:
                    axis = screen_x(f, e)
                    for z in (cam_z, 0.84, 2.0):
                        sx = qa.project(f, (e, 0.0, z), aspect)[0]
                        self.assertLess(abs(sx - axis) * W, 1e-6)
                    left = qa.project(f, (e - SECTION["core"], 0.0, cam_z), aspect)[0]
                    right = qa.project(f, (e + SECTION["core"], 0.0, cam_z), aspect)[0]
                    self.assertAlmostEqual(axis - left, right - axis, delta=1e-12)
                    if 0 <= axis <= 1:
                        core_px = min(core_px, (right - axis) * W)
            METRICS["core half width at y=0, %dx%d" % (W, H)] = "%.1f px" % core_px
            self.assertGreater(core_px, 29.0 * W / 1920)

    def test_boundary_falls_on_opaque_profile(self):
        """Scan pixels from each mask axis: first hit, and the end of the refracted path."""
        scenes = {e: scene_near(e - 0.4, e + 0.4) for e in EDGES[1:-1]}
        frames = set(range(1, SPEC["frames"] + 1, 4))
        for e in EDGES[1:-1]:
            seen = [f for f in FRAMES if 0 <= screen_x(f, e) <= 1]
            frames.update((seen[0], seen[-1]))
        for W, H in RESOLUTIONS:
            aspect, first_min, end_min, rays = W / H, math.inf, math.inf, 0
            for f in sorted(frames):
                for e in EDGES[1:-1]:
                    axis = screen_x(f, e)
                    if not 0 <= axis <= 1:
                        continue
                    for sy, side in itertools.product((0.5 / H, 0.5, 1 - 0.5 / H), (-1, 1)):
                        k, first_fail = 0, None
                        while 0 <= axis + side * k / W <= 1:
                            o, d = qa.camera_ray(f, axis + side * k / W, sy, aspect)
                            rays += 1
                            hit = scenes[e].first(o, d)
                            if first_fail is None and not (hit and hit[1].role in OPAQUE):
                                first_fail = k
                            if scenes[e].trace(o, d)[0] not in OPAQUE:
                                end_min = min(end_min, k - 1)
                                break
                            k += 1
                        if first_fail is not None:
                            first_min = min(first_min, first_fail - 1)
            core_px = SECTION["core"] * px_per_metre(W)
            METRICS["boundary margin, %dx%d" % (W, H)] = (
                "first hit opaque >= %d px, refracted path ends on the profile >= %d px (%d rays)"
                % (first_min, end_min, rays))
            self.assertGreaterEqual(end_min, math.floor(core_px) - 1)
            self.assertGreaterEqual(first_min, 0.8 * core_px)

    def test_two_glass_planes_without_double_darkening(self):
        counts, ends, t_min, t_max, r_lo, r_hi, deviation = {}, {}, 1.0, 0.0, 1.0, 0.0, 0.0
        W, H = RESOLUTIONS[0]
        for f in range(1, SPEC["frames"] + 1, 12):
            for i, j in itertools.product(range(16), range(9)):
                o, d = qa.camera_ray(f, (i + 0.5) / 16, (j + 0.5) / 9, W / H)
                xs = [o[0] + (y - o[1]) / d[1] * d[0] for y in (-0.12, 0.2)]
                end, events, out = scene_near(min(xs) - 0.05, max(xs) + 0.05).trace(o, d)
                counts[len(events)] = counts.get(len(events), 0) + 1
                self.assertLessEqual(len(events), 4)
                if len(events) == 4:
                    self.assertEqual([ev[1] for ev in events], [True, False, True, False])
                    names = [ev[0] for ev in events]
                    self.assertEqual(names[0], names[1])
                    self.assertEqual(names[2], names[3])
                    self.assertEqual(names[0].replace("_out", "_in"), names[2])
                    self.assertAlmostEqual(events[0][2], events[2][2], delta=1e-12)
                    r = qa.fresnel(events[0][2])
                    t = (1 - r) ** 4
                    r_lo, r_hi, t_min, t_max = min(r_lo, r), max(r_hi, r), min(t_min, t), max(t_max, t)
                    deviation = max(deviation, math.acos(min(1.0, qa.dot(d, out))))
                    ends[end] = ends.get(end, 0) + 1
        self.assertGreater(counts.get(4, 0), 0)
        self.assertGreaterEqual(t_min, 0.80)
        self.assertLess(deviation, 1e-7)
        METRICS["glass rays by interface count"] = dict(sorted(counts.items()))
        METRICS["after both panes"] = "%s, max direction change %.1e rad" % (dict(sorted(ends.items())), deviation)
        METRICS["first-surface reflectance (n=1.52)"] = "%.1f..%.1f %%" % (100 * r_lo, 100 * r_hi)
        METRICS["4-surface transmittance, no absorption"] = "%.3f..%.3f" % (t_min, t_max)

    def test_no_horizontal_band_in_view(self):
        W, H = RESOLUTIONS[0]
        closest = math.inf
        for f in FRAMES:
            for p in by_role("sill", "sill_cap", "head", "head_cap", "block", "flashing", "gasket"):
                if p["orient"] != "h":
                    continue
                sy = [qa.project(f, v, W / H)[1] for v in p["verts"]]
                below, above = min(sy) > 1, max(sy) < 0
                self.assertTrue(below or above, (f, p["name"]))
                closest = min(closest, (min(sy) - 1) * H if below else -max(sy) * H)
        METRICS["horizontal members outside the frame"] = "all frames, nearest %.0f px from the edge at %dx%d" % (
            closest, W, H)

    def test_review_frames(self):
        aspect = 16 / 9
        review = {1, SPEC["frames"]}
        lines = []
        for i, e in enumerate(EDGES):
            pts = [v for p in post_parts(i) for v in p["verts"]]
            seen = []
            for f in FRAMES:
                sx = [qa.project(f, v, aspect)[0] for v in pts]
                if min(sx) < 1 and max(sx) > 0:
                    seen.append(f)
            axis = [f for f in FRAMES if 0 <= screen_x(f, e) <= 1]
            if i in (0, len(EDGES) - 1):
                self.assertEqual(axis, [])
            if seen:
                review.update((seen[0], seen[-1]))
                lines.append("x=%+.1f profile %d-%d, axis %s" % (
                    e, seen[0], seen[-1], "%d-%d" % (axis[0], axis[-1]) if axis else "never"))
            else:
                lines.append("x=%+.1f never in frame" % e)
        split = [f for f in FRAMES if len(spans(f)) == 2]
        depth = min(qa.project(f, v, aspect)[2] for f in FRAMES for p in PARTS for v in p["verts"])
        self.assertGreater(depth, 0.1)
        METRICS["nearest depth from camera"] = "%.3f m (no near-clip or behind-camera points)" % depth
        METRICS["posts in frame"] = "; ".join(lines)
        METRICS["split frames"] = "%d (%d-%d)" % (len(split), split[0], split[-1])
        METRICS["review frames"] = sorted(review)


def px_per_metre(width):
    """Pixels per metre on the glass plane at the farthest camera distance."""
    return SPEC["camera"]["lens"] / (-min(qa.contract.pose(f)[1] for f in FRAMES) * SPEC["camera"]["sensor"]) * width


class Build(unittest.TestCase):
    def run_build(self, stage, bpy=None, extra=None):
        bpy = bpy or qa.FakeBpy()
        mats = {name: type("Material", (), {"name": name})() for name in SPEC["materials"]}
        mats.update(extra or {})
        coll = qa.FakeCollection()
        ctx = dict(bpy=bpy, scene=qa.Untouchable(), collection=coll, stage=stage, spec=SPEC,
                   materials=mats, lots=SPEC["example_lots"], root=qa.ROOT)
        made = BUILD.build(ctx)
        return bpy, coll, made, mats

    def test_build_with_stub_every_stage(self):
        groups = {}
        for p in PARTS:
            groups.setdefault(p["object"], []).append(p)
        snapshots = []
        for stage in STATES:
            bpy, coll, made, mats = self.run_build(stage)
            self.assertEqual(coll.linked, made)
            self.assertEqual(len(made), len(groups))
            snap = []
            for obj in made:
                parts = groups[obj.name]
                mesh = obj.data
                self.assertTrue(obj.name.startswith("02_") and mesh.name == obj.name)
                self.assertEqual(obj.location, parts[0]["pivot"])
                self.assertEqual((obj["unit"], obj["role"]), ("02", parts[0]["role"]))
                world = [tuple(a + b for a, b in zip(v, obj.location)) for v in mesh.verts]
                expect = [v for p in parts for v in p["verts"]]
                self.assertTrue(all(math.dist(a, b) < 1e-12 for a, b in zip(world, expect)))
                self.assertEqual(len(world), len(expect))
                loops = sum(len(f) for f in mesh.faces)
                self.assertEqual(mesh.polygons.values["use_smooth"], [False] * len(mesh.faces))
                self.assertEqual(mesh.uv_layers[0].uv.values[0], "vector")
                self.assertEqual(len(mesh.uv_layers[0].uv.values[1]), 2 * loops)
                material = mesh.materials[0]
                expected = {"glass": mats["glass"], "aluminum": mats["aluminum"]}.get(
                    parts[0]["material"], bpy.data.materials.get("02_epdm"))
                self.assertIs(material, expected)
                self.assertTrue(mesh.updated)
                snap.append((obj.name, mesh.verts, mesh.faces, obj.location))
            self.assertEqual(list(bpy.data.materials), ["02_epdm"])
            snapshots.append(snap)
        self.assertTrue(all(s == snapshots[0] for s in snapshots))
        epdm = bpy.data.materials["02_epdm"]
        bsdf = epdm.node_tree.nodes[0]
        self.assertEqual(bsdf.inputs["Roughness"].default_value, 0.55)
        METRICS["build(ctx) with bpy stand-in"] = "%d objects per stage, identical in %s" % (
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

    def test_source_rules(self):
        src = (qa.HERE / "build.py").read_text(encoding="utf8")
        tree = ast.parse(src)
        imports = {a.name for n in ast.walk(tree) if isinstance(n, (ast.Import, ast.ImportFrom))
                   for a in n.names}
        attrs = {n.attr for n in ast.walk(tree) if isinstance(n, ast.Attribute)}
        names = {n.id for n in ast.walk(tree) if isinstance(n, ast.Name)}
        keys = {n.slice.value for n in ast.walk(tree)
                if isinstance(n, ast.Subscript) and isinstance(n.slice, ast.Constant)}
        self.assertEqual(imports, {"math"})
        self.assertFalse(attrs & {"ops", "context", "render", "world", "frame_set", "scene", "view_layer",
                                  "collections", "unlink", "remove"})
        self.assertFalse(names & {"open", "exec", "eval", "__import__"})
        self.assertNotIn("scene", keys)
        self.assertIn('ctx["collection"].objects.link', src)


def tearDownModule():
    print("\n--- unit 02 metrics ---")
    for key, value in METRICS.items():
        print("%s: %s" % (key, value))


if __name__ == "__main__":
    unittest.main(verbosity=2)
