"""Isolated tests for unit 05 without Blender.

Run from the repository root: python units/05-shell/test_shell.py
A strict stand-in for bpy accepts only the data API used by build.py and fails
on any access to the scene, operators or context. The corner probes reuse the
ray caster of measure.py, so the calculation script is exercised as well.
"""
import sys

sys.dont_write_bytecode = True

import hashlib  # noqa: E402
import importlib.util  # noqa: E402
import math  # noqa: E402
import unittest  # noqa: E402
from pathlib import Path  # noqa: E402
from types import SimpleNamespace  # noqa: E402

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT / "core"))
from contract import SPEC, pose, spans  # noqa: E402


def _load(name, path):
    loader = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(loader)
    loader.loader.exec_module(module)
    return module


B = _load("unit05_build", HERE / "build.py")
M = _load("unit05_measure", HERE / "measure.py")
L = B.layout(SPEC)
(X0, X1), (Y0, Y1), (Z0, Z1) = L["room"]["x"], L["room"]["y"], L["room"]["z"]
CEIL, NICHE_Y = L["ceiling"], L["niche"]["y"][0]
EPS = 1e-6
MAIN_CONTINUITY = {"soffit_z": 2.8, "cove_start_y": 5.2, "cove_yz": [5.4, 2.94],
                   "stone_x": [-6.0, -0.72], "glass_y": [-0.012, 0.012]}


class Strict:
    """Any attribute access fails: the module must not touch this object."""

    def __init__(self, label):
        object.__setattr__(self, "_label", label)

    def __getattr__(self, name):
        raise AttributeError(f"{self._label}.{name} is outside the unit contract")

    def __setattr__(self, name, value):
        raise AttributeError(f"{self._label}.{name} must not be changed")


class Values:
    def __init__(self, count, key):
        self.count, self.key, self.values = count, key, None

    def foreach_set(self, key, seq):
        seq = list(seq)
        assert key == self.key and len(seq) == self.count, (key, len(seq), self.count)
        self.values = seq


class Mesh:
    def __init__(self, name):
        self.name, self.verts, self.faces, self.materials = name, [], [], []
        self.attrs, self.uv, self.updated, self.validated = {}, {}, False, False
        self.attributes = SimpleNamespace(new=self._new_attribute)
        self.uv_layers = SimpleNamespace(new=self._new_uv)

    def from_pydata(self, verts, edges, faces, shade_flat=True):
        assert not edges and not self.faces
        self.verts = [tuple(map(float, v)) for v in verts]
        self.faces = [list(f) for f in faces]

    def validate(self, verbose=False):
        n = len(self.verts)
        for f in self.faces:
            assert len(f) >= 3 and len(set(f)) == len(f) and all(0 <= i < n for i in f)
        self.validated = True
        return False

    @property
    def polygons(self):
        return self.faces

    def _new_attribute(self, name, type, domain):
        assert domain == "FACE" and type in ("INT", "FLOAT") and name not in self.attrs
        self.attrs[name] = SimpleNamespace(type=type, data=Values(len(self.faces), "value"))
        return self.attrs[name]

    def _new_uv(self, name):
        loops = sum(len(f) for f in self.faces)
        self.uv[name] = SimpleNamespace(uv=Values(2 * loops, "vector"))
        return self.uv[name]

    def update(self):
        self.updated = True


class Registry:
    def __init__(self, factory):
        self.items, self.factory = [], factory

    def new(self, *args):
        item = self.factory(*args)
        self.items.append(item)
        return item


def make_object(name, data):
    return SimpleNamespace(name=name, data=data, location=(0.0, 0.0, 0.0),
                           scale=(1.0, 1.0, 1.0), rotation_euler=(0.0, 0.0, 0.0))


class FakeBpy(Strict):
    def __init__(self):
        super().__init__("bpy")
        object.__setattr__(self, "data", SimpleNamespace(
            meshes=Registry(Mesh), objects=Registry(make_object)))


def run_build(stage):
    bpy = FakeBpy()
    linked = []
    collection = SimpleNamespace(name="05-shell", objects=SimpleNamespace(link=linked.append))
    materials = {k: SimpleNamespace(name=k) for k in SPEC["materials"]}
    ctx = dict(bpy=bpy, scene=Strict("scene"), stage=stage, spec=SPEC, materials=materials,
               collection=collection, lots=SPEC["example_lots"], root=ROOT, exposure=-1.05)
    B.build(ctx)
    return bpy, linked


def faces_of(b):
    """(points, normal unit vector, area, centroid) for every polygon of a Builder."""
    out = []
    for ids in b.faces:
        pts = [b.verts[i] for i in ids]
        n = B._newell(pts)
        area = 0.5 * math.sqrt(sum(c * c for c in n))
        unit = tuple(c / (2 * area) for c in n)
        centroid = tuple(sum(p[k] for p in pts) / len(pts) for k in range(3))
        out.append((pts, unit, area, centroid))
    return out


def all_faces(stage):
    return {name: (key, b, faces_of(b)) for name, key, b in B.geometry(SPEC, stage)}


def digest(b):
    h = hashlib.sha256()
    h.update(repr((b.verts, b.faces, b.uvs, b.element, b.rand)).encode())
    return h.hexdigest()


def inside_clean(p):
    """Strictly inside the clear room: main volume or the niche."""
    x, y, z = p
    if not (X0 + EPS < x < X1 - EPS):
        return False
    main = Y0 + EPS < y < Y1 - EPS and Z0 + EPS < z < CEIL - EPS
    niche = NICHE_Y + EPS < y < Y1 - EPS and CEIL - EPS < z < Z1 - EPS
    return main or niche


def in_box(p, lo, hi, eps=EPS):
    return all(lo[k] + eps < p[k] < hi[k] - eps for k in range(3))


def probe_points(faces):
    """Vertices, centroids and edge midpoints of polygons."""
    for pts, _, _, c in faces:
        yield from pts
        yield c
        for p, q in zip(pts, pts[1:] + pts[:1]):
            yield tuple((a + b) / 2 for a, b in zip(p, q))


def plane_area(faces, axis, value, sign, lo, hi):
    """Area of faces on a plane, facing sign along axis, clipped to the box lo..hi.

    Axis-aligned rectangles are clipped exactly; other polygons count by centroid.
    A result above the nominal area reveals coplanar duplicates.
    """
    total = 0.0
    a, b = [k for k in range(3) if k != axis]
    for pts, n, area, c in faces:
        if abs(c[axis] - value) > 1e-6 or n[axis] * sign < 0.999:
            continue
        ua, ub = [p[a] for p in pts], [p[b] for p in pts]
        rect = (max(ua) - min(ua)) * (max(ub) - min(ub))
        if abs(rect - area) > 1e-7 * max(1.0, area):
            if all(lo[k] - EPS <= c[k] <= hi[k] + EPS for k in range(3)):
                total += area
            continue
        w = min(max(ua), hi[a]) - max(min(ua), lo[a])
        h = min(max(ub), hi[b]) - max(min(ub), lo[b])
        if w > 0 and h > 0:
            total += w * h
    return total


def neighbours():
    """Boxes of unit 06 from spec.continuity (main values when the spec has none)."""
    isl, sofa, table, tree = (M.cont(k) for k in ("island", "sofa", "table", "tree"))
    (cx, cy), (sx, sy) = table["center_xy"], table["size_xy"]
    c, r = tree["center"], tree["radius"]
    return {
        "island": ((isl["x"][0], isl["y"][0], 0.0), (isl["x"][1], isl["y"][1], isl["top_z"])),
        "console": M.CONSOLE,
        "sofa": ((sofa["x"][0], sofa["y"][0], 0.0), (sofa["x"][1], sofa["y"][1], sofa["back_z"])),
        "table": ((cx - sx / 2, cy - sy / 2, 0.0), (cx + sx / 2, cy + sy / 2, table["top_z"])),
        "tree": ((c[0] - r, c[1] - r, 0.0), (c[0] + r, c[1] + r, tree["height"])),
    }


def allowances():
    """Parts that stand in the room by design: the site group in shell and drawing, ribs in finish."""
    site, rel, (zc0, zc1) = L["site"], L["relief"], L["cladding"]["z"]
    (gx0, gy0), (gx1, _) = site["stack"]
    sm = site["sample"]
    return {
        "05_stack": ((gx0, gy0, Z0 - B.EMBED), (gx1, Y1 + B.EMBED, site["sheet"]["top"])),
        "05_sample": ((sm["x"][0], gy0, Z0), (sm["x"][1], Y1 + B.EMBED, sm["top"])),
        "05_relief": ((rel["ribs"][0][0], rel["face_y"], zc0), (rel["ribs"][-1][1], Y1, zc1)),
    }


def bbox(points):
    points = list(points)
    return ([min(p[k] for p in points) for k in range(3)], [max(p[k] for p in points) for k in range(3)])


def local(fr, p):
    """Coordinates of p in an orthonormal Frame of build.py."""
    d = [a - b for a, b in zip(p, fr.o)]
    return tuple(sum(x * y for x, y in zip(d, axis)) for axis in (fr.u, fr.v, fr.w))


GEOM = {stage: all_faces(stage) for stage in B.STATES}
SITE = L["site"]
COMMON = ("05_slab_floor", "05_slab_ceiling", "05_walls", "05_soffit")
EXPECTED = {   # no aluminium: the shadow gaps end in a concrete light trap
    "shell": {"concrete", "oak", "stone"}, "drawing": {"concrete", "oak", "stone"},
    "finish": {"concrete", "parquet", "oak", "stone"},
    "home": {"concrete", "parquet", "oak", "stone"},
}


class ContractTests(unittest.TestCase):
    def test_build_uses_only_data_api(self):
        for stage in B.STATES:
            bpy, linked = run_build(stage)
            meshes, objects = bpy.data.meshes.items, bpy.data.objects.items
            self.assertEqual(linked, objects, stage)
            self.assertEqual(len(meshes), len(objects))
            used = set()
            for obj in objects:
                me = obj.data
                self.assertTrue(obj.name.startswith("05_") and me.name == obj.name)
                self.assertTrue(me.validated and me.updated)
                self.assertEqual(len(me.materials), 1)
                used.add(me.materials[0].name)
                self.assertEqual(set(me.attrs), {"05_element", "05_rand"})
                self.assertTrue(all(a.data.values is not None for a in me.attrs.values()))
                self.assertIsNotNone(me.uv["UVMap"].uv.values)
                self.assertEqual((obj.location, obj.scale, obj.rotation_euler),
                                 ((0, 0, 0), (1, 1, 1), (0, 0, 0)))
            self.assertEqual(used, EXPECTED[stage], stage)

    def test_unknown_stage_is_rejected(self):
        with self.assertRaises(ValueError):
            B.geometry(SPEC, "night")

    def test_states_are_deterministic(self):
        d = {s: {n: digest(b) for n, _, b in B.geometry(SPEC, s)} for s in B.STATES}
        self.assertEqual(d["shell"], {n: digest(b) for n, _, b in B.geometry(SPEC, "shell")})
        self.assertEqual(d["shell"], d["drawing"])
        self.assertEqual(d["finish"], d["home"])
        for name in COMMON:
            self.assertEqual(len({d[s][name] for s in B.STATES}), 1, name)

    def test_static_source(self):
        src = (HERE / "build.py").read_text(encoding="utf8")
        for word in ("bpy.ops", "bpy.context", "import os", "subprocess", "socket", "urllib",
                     "open(", "frame_current", "import random", "time.", "scene"):
            self.assertNotIn(word, src, word)

    def test_spec_without_continuity_builds_the_same_room(self):
        old = {k: v for k, v in SPEC.items() if k != "continuity"}
        new = dict(old, continuity=dict(MAIN_CONTINUITY, island=M.CONT["island"]))
        for stage in B.STATES:
            self.assertEqual([digest(b) for _, _, b in B.geometry(old, stage)],
                             [digest(b) for _, _, b in B.geometry(new, stage)], stage)

    def test_layout_follows_continuity(self):
        moved = dict(SPEC, continuity={"soffit_z": 2.75, "cove_start_y": 5.15, "cove_yz": [5.35, 2.9],
                                       "stone_x": [-6.0, -0.8], "glass_y": [-0.010, 0.014]})
        m = B.layout(moved)
        self.assertEqual(m["ceiling"], 2.75)
        self.assertEqual(m["niche"]["y"], (5.15, Y1))
        self.assertEqual(m["light_line"], {"y": 5.35, "z": 2.9})
        self.assertEqual((m["cladding"]["split_x"], m["relief"]["x"][0]), (-0.8, -0.8))
        self.assertAlmostEqual(sum(m["head_pocket"]["y"]) / 2, 0.002)
        for stage in B.STATES:
            self.assertTrue(B.geometry(moved, stage))


class RoomTests(unittest.TestCase):
    def test_nothing_enters_the_clear_room(self):
        allowed = allowances()
        for stage, objects in GEOM.items():
            for name, (_, b, faces) in objects.items():
                box = allowed.get(name)
                bad = [p for p in probe_points(faces)
                       if inside_clean(p) and not (box and in_box(p, *box, eps=-EPS))]
                self.assertEqual(bad[:3], [], f"{stage} {name}")

    def test_same_room_bounds_in_all_states(self):
        rel = L["relief"]
        (zc0, zc1), (r0, r1) = L["cladding"]["z"], (rel["x"][0], rel["block"][0])
        report = {}
        for stage, objects in GEOM.items():
            faces = [f for _, _, fs in objects.values() for f in fs]
            back = [((X0, Y1, Z0), (X1, Y1, Z1))]
            planes = {
                "floor z=0": (2, Z0, 1, [((X0, Y0, Z0), (X1, Y1, Z0))]),
                "soffit z=2.80": (2, CEIL, -1, [((X0, Y0, CEIL), (X1, NICHE_Y, CEIL))]),
                "niche top z=3.10": (2, Z1, -1, [((X0, NICHE_Y, Z1), (X1, Y1, Z1))]),
                "niche lip y=5.20": (1, NICHE_Y, 1, [((X0, NICHE_Y, CEIL), (X1, NICHE_Y, Z1))]),
                "left x=-6": (0, X0, 1, [((X0, Y0, Z0), (X0, Y1, CEIL))]),
                "right x=+6": (0, X1, -1, [((X1, Y0, Z0), (X1, Y1, CEIL))]),
            }
            if stage in B.RAW:
                planes["back y=5.60"] = (1, Y1, -1, back)
            else:   # the relief stands on its own backing, recessed behind the wall plane
                planes["back y=5.60"] = (1, Y1, -1, [((X0, Y1, Z0), (r0, Y1, Z1)), ((r1, Y1, Z0), (X1, Y1, Z1))])
                by = rel["backing_y"]
                planes["relief backing"] = (1, by, -1, [((r0, by, zc0), (r1, by, zc1))])
            for label, (axis, value, sign, boxes) in planes.items():
                nominal = sum(math.prod(hi[k] - lo[k] for k in range(3) if k != axis) for lo, hi in boxes)
                cover = sum(plane_area(faces, axis, value, sign, lo, hi) for lo, hi in boxes) / nominal
                report[(stage, label)] = cover
                self.assertGreater(cover, 0.95, f"{stage} {label} {cover:.3f}")
                self.assertLessEqual(cover, 1 + 1e-6, f"{stage} {label} duplicated faces")
        self.__class__.coverage = report

    def test_normals_scale_and_manifold(self):
        for stage, objects in GEOM.items():
            for name, (_, b, faces) in objects.items():
                directed = set()
                for ids in b.faces:
                    for e in zip(ids, ids[1:] + ids[:1]):
                        self.assertNotIn(e, directed, f"{stage} {name} winding")
                        directed.add(e)
                parts = {}
                for (pts, n, area, c), part in zip(faces, b.element):
                    self.assertGreater(area, 1e-9)
                    vol = sum(p[0] * (q[1] * r[2] - q[2] * r[1]) - p[1] * (q[0] * r[2] - q[2] * r[0])
                              + p[2] * (q[0] * r[1] - q[1] * r[0])
                              for p, q, r in ((pts[0], pts[i], pts[i + 1]) for i in range(1, len(pts) - 1)))
                    parts.setdefault(part, []).append(vol / 6)
                    on_room = (abs(c[2] - Z0) < EPS and X0 < c[0] < X1 and Y0 < c[1] < Y1 and abs(n[2]) > 0.999)
                    if on_room:
                        self.assertGreater(n[2], 0, f"{stage} {name} floor normal")
                    if abs(c[1] - Y1) < EPS and X0 < c[0] < X1 and abs(n[1]) > 0.999:
                        self.assertLess(n[1], 0, f"{stage} {name} back normal")
                    if abs(abs(c[0]) - X1) < EPS and Y0 < c[1] < Y1 and abs(n[0]) > 0.999:
                        self.assertLess(n[0] * c[0], 0, f"{stage} {name} side normal")
                    if abs(c[2] - CEIL) < EPS and X0 < c[0] < X1 and Y0 < c[1] < NICHE_Y and abs(n[2]) > 0.999:
                        self.assertLess(n[2], 0, f"{stage} {name} soffit normal")
                undirected = {}
                for ids, part in zip(b.faces, b.element):
                    for e in zip(ids, ids[1:] + ids[:1]):
                        key = (part,) + tuple(sorted(e))
                        undirected[key] = undirected.get(key, 0) + 1
                self.assertEqual([k for k, v in undirected.items() if v > 2], [], f"{stage} {name}")
                # closed parts (boxes, cladding with backs) enclose positive volume
                closed = {k[0] for k in undirected} - {k[0] for k, v in undirected.items() if v != 2}
                for part in closed:
                    self.assertGreater(sum(parts[part]), 0, f"{stage} {name} part {part}")
                # open parts (panels, ribs) are open only where they sit on a surface
                opening = {}
                for k, v in undirected.items():
                    if v == 1:
                        opening.setdefault(k[0], []).extend(b.verts[i] for i in k[1:])
                for part, pts in opening.items():
                    self.assertTrue(any(max(p[a] for p in pts) - min(p[a] for p in pts) < 1e-6
                                        for a in range(3)), f"{stage} {name} part {part} opening")
                lo = [min(v[k] for v in b.verts) for k in range(3)]
                hi = [max(v[k] for v in b.verts) for k in range(3)]
                self.assertTrue(-7 < lo[0] and hi[0] < 7 and -1 < lo[1] and hi[1] < 7
                                and -1 < lo[2] and hi[2] < 4, f"{name} not in metres: {lo} {hi}")

    def test_floor_is_continuous(self):
        isl, step = M.cont("island"), 0.1
        report = {}
        for stage, name in (("shell", "05_floor_concrete"), ("finish", "05_floor_parquet")):
            cells = {}
            for pts, n, _, c in GEOM[stage][name][2]:
                if abs(c[2] - Z0) < EPS and n[2] > 0.999:
                    r = (min(p[0] for p in pts), max(p[0] for p in pts), min(p[1] for p in pts),
                         max(p[1] for p in pts))
                    for i in range(int(r[0] // 0.5), int(r[1] // 0.5) + 1):
                        for j in range(int(r[2] // 0.5), int(r[3] // 0.5) + 1):
                            cells.setdefault((i, j), []).append(r)
            top = total = under = under_top = 0
            for i in range(int((X1 - X0) / step)):
                for j in range(int((Y1 - Y0) / step)):
                    x, y = X0 + (i + 0.37) * step, Y0 + (j + 0.61) * step
                    near = cells.get((int(x // 0.5), int(y // 0.5)), [])
                    hit = any(a <= x <= b and c <= y <= d for a, b, c, d in near)
                    # a point off the flat top lies in a joint no wider than 2 x 6 mm
                    self.assertTrue(hit or any(a - 0.006 <= x <= b + 0.006 and c - 0.006 <= y <= d + 0.006
                                               for a, b, c, d in near), (stage, x, y))
                    total, top = total + 1, top + hit
                    if isl["x"][0] < x < isl["x"][1] and isl["y"][0] < y < isl["y"][1]:
                        under, under_top = under + 1, under_top + hit
            self.assertGreater(top / total, 0.98, stage)
            self.assertGreater(under_top / under, 0.98, stage)
            report[stage] = (top / total, under_top, under)
        self.__class__.floor = report


class NicheTests(unittest.TestCase):
    def test_clearance_box_is_free(self):
        box = L["light_clearance"]
        lo, hi = [box[k][0] for k in "xyz"], [box[k][1] for k in "xyz"]
        for stage, objects in GEOM.items():
            for name, (_, _, faces) in objects.items():
                for pts, _, _, _ in faces:
                    a = [min(p[k] for p in pts) for k in range(3)]
                    c = [max(p[k] for p in pts) for k in range(3)]
                    self.assertFalse(all(a[k] < hi[k] and c[k] > lo[k] for k in range(3)),
                                     f"{stage} {name}")

    def test_light_line_hidden_from_every_camera_pose(self):
        roof = GEOM["shell"]["05_slab_ceiling"][2]
        lowered = [f for f in roof if abs(f[3][2] - (CEIL + B.SKIN)) < EPS and f[1][2] < -0.999]
        self.assertEqual(len(lowered), 4)    # split around the glazing pocket of the head
        ys = [p[1] for f in lowered for p in f[0]]
        lip = max(ys)
        self.assertAlmostEqual(lip, NICHE_Y)
        ly, lz = L["light_line"]["y"], L["light_line"]["z"]
        worst = 9.0
        for frame in range(1, SPEC["frames"] + 1):
            cx, cy, cz, _ = pose(frame)
            for k in range(119):
                lx = X0 + 0.1 + k * 0.1
                s = (CEIL - cz) / (lz - cz)   # the ray enters the soffit face before the lip
                y, x = cy + s * (ly - cy), cx + s * (lx - cx)
                self.assertTrue(L["head_pocket"]["y"][1] < y < lip - 0.05 and X0 - B.SKIN < x < X1 + B.SKIN,
                                (frame, lx, y))
                slope = (lz - cz) / (ly - cy)
                worst = min(worst, lz - (CEIL + slope * (ly - NICHE_Y)))
        self.assertGreater(worst, 0.05)
        self.__class__.clearance = worst
        box, corner = L["light_clearance"], 9.0   # the whole fixture zone stays hidden
        for frame in range(1, SPEC["frames"] + 1):
            cx, cy, cz, _ = pose(frame)
            for y in box["y"]:
                for z in box["z"]:
                    corner = min(corner, lip - (cy + (CEIL - cz) / (z - cz) * (y - cy)))
        self.assertGreater(corner, 0.03)
        self.__class__.corner = corner

    def test_soffit_joints_stop_at_the_unjointed_nosing(self):
        """A ray grazing along a joint must not reach the niche."""
        b = GEOM["shell"]["05_soffit"][1]
        n0, n1 = L["formwork"]["nosing_y"]
        parts = {}
        for ids, part in zip(b.faces, b.element):
            for i in ids:
                parts.setdefault(part, []).append(b.verts[i])
        spans = [(min(p[0] for p in v), max(p[0] for p in v), min(p[1] for p in v),
                  max(p[1] for p in v)) for v in parts.values()]
        nosing = [s for s in spans if s[3] > n0 + 0.01]
        self.assertEqual(len(nosing), 1)
        self.assertEqual((round(nosing[0][0], 6), round(nosing[0][1], 6), round(nosing[0][3], 6)),
                         (X0 - B.SKIN, X1 + B.SKIN, NICHE_Y))
        self.assertTrue(all(s[3] <= n0 + EPS for s in spans if s is not nosing[0]))

    def test_soffit_is_level_and_the_head_keeps_a_glazing_pocket(self):
        hp = L["head_pocket"]
        (j0, j1), (h0, h1), (_, pz) = hp["x"], hp["y"], hp["z"]
        self.assertEqual((j0, j1), L["reveals"]["jambs"])
        self.assertAlmostEqual(sum(hp["y"]) / 2, sum(MAIN_CONTINUITY["glass_y"]) / 2)
        report = {}
        for stage, objects in GEOM.items():
            faces = [f for _, _, fs in objects.values() for f in fs]
            level = plane_area(faces, 2, CEIL, -1, (X0, h1, CEIL), (X1, NICHE_Y, CEIL))
            report[stage] = level / ((X1 - X0) * (NICHE_Y - h1))
            self.assertGreater(report[stage], 0.985, stage)
            beside = sum(plane_area(faces, 2, CEIL, -1, lo, hi) for lo, hi in
                         (((X0, Y0, CEIL), (j0, h1, CEIL)), ((j1, Y0, CEIL), (X1, h1, CEIL))))
            self.assertGreater(beside / ((X1 - j1 + j0 - X0) * (h1 - Y0)), 0.9, stage)
            top = plane_area(faces, 2, pz, -1, (j0, h0, pz), (j1, h1, pz))
            self.assertAlmostEqual(top / ((j1 - j0) * (h1 - h0)), 1.0, places=6)
            for name, (_, _, fs) in objects.items():
                bad = [p for p in probe_points(fs) if in_box(p, (j0, h0, CEIL), (j1, h1, pz))]
                self.assertEqual(bad[:3], [], f"{stage} {name}")
        self.__class__.level = min(report.values())

    def test_right_corners_are_closed(self):
        """Rays from points inside the gaps never leave the envelope; no lit concrete in the niche."""
        faces = M.Faces(B.geometry(SPEC, "finish"))
        probes = (
            (((4.6, 4.2, -0.6), (6.7, 6.3, 3.7)),
             [(5.95, 5.61, 0.012), (5.95, 5.66, -0.01), (6.012, 5.598, 0.9), (6.012, 5.1, 2.79),
              (6.0245, 5.4, 2.94)]),
            (((4.6, -0.6, -0.6), (6.7, 1.5, 3.7)), [(6.012, 0.05, 0.012), (6.010, 0.0015, 0.9)]),
        )
        for box, points in probes:
            items = faces.near(*box)
            for p in points:
                self.assertEqual(M.probe(items, L, p, box, n=160)["escape"], 0, p)
        behind = faces.near((4.6, 4.2, -0.6), (6.7, 6.3, 3.7))
        self.assertEqual(M.strip_reach(behind, L, (6.0245, 5.4, 2.94)), 0.0)
        left = faces.near((-6.7, 4.2, -0.6), (-4.6, 6.3, 3.7))
        self.assertEqual(M.strip_reach(left, L, (-6.0245, 5.4, 2.94), x_range=(-5.9, -4.9)), 0.0)


class LayoutTests(unittest.TestCase):
    def intervals(self, stage, name, axis, value, sign, along, lo=None, hi=None):
        out = []
        for pts, n, _, c in GEOM[stage][name][2]:
            if abs(c[axis] - value) < EPS and n[axis] * sign > 0.999 and \
                    (lo is None or lo < c[along] < hi):
                out.append((round(min(p[along] for p in pts), 6), round(max(p[along] for p in pts), 6)))
        return sorted(set(out))

    def test_veneer_and_stone_pitch(self):
        cl, rel, cb = L["cladding"], L["relief"], B.CLAD_BEVEL
        self.assertEqual(cl["split_x"], -0.72)
        self.assertEqual(cl["stone_size"], (1.32, 1.02))
        veneer = self.intervals("finish", "05_veneer", 1, Y1, -1, 0)
        self.assertEqual(len(veneer), 11)          # the deep block and ten panels
        self.assertEqual(veneer[0], (round(rel["block"][0] + rel["chamfer"], 6),
                                     round(rel["block"][1] - B.VENEER_JOINT / 2 - cb, 6)))
        for (_, b), (c, _) in zip(veneer, veneer[1:]):
            self.assertAlmostEqual(c - b, cl["veneer_visible"], places=6)
        for a, b in veneer[1:-1]:
            self.assertAlmostEqual(b - a, B.VENEER_PITCH - cl["veneer_visible"], places=6)
        self.assertAlmostEqual(veneer[-1][1], X1 + B.SKIN - B.AIR - cb, places=6)
        side = self.intervals("finish", "05_veneer", 0, X1, -1, 1)
        self.assertEqual(len(side), 11)            # ten panels and the niche end
        stone = self.intervals("finish", "05_stone", 1, Y1, -1, 0)
        self.assertEqual(len(stone), 4)
        for (_, b), (c, _) in zip(stone, stone[1:]):
            self.assertAlmostEqual(c - b, cl["stone_visible"], places=6)
        for a, b in stone[1:-1]:
            self.assertAlmostEqual(b - a, 1.32 - cl["stone_visible"], places=6)
        self.assertAlmostEqual(stone[-1][1], cl["split_x"] - rel["round"], places=6)
        rows = self.intervals("finish", "05_stone", 1, Y1, -1, 2)
        self.assertAlmostEqual(rows[0][0], B.SHADOW + cb, places=6)
        self.assertAlmostEqual(rows[-1][1], Z1 - B.SHADOW - cb, places=6)
        gap = self.intervals("finish", "05_veneer", 0, X1, -1, 2)
        self.assertEqual(gap, [(B.SHADOW, round(CEIL - B.SHADOW, 6)), (CEIL, round(Z1 - B.SHADOW, 6))])

    def test_one_construction_joint_and_mixed_ties(self):
        fw, sc = L["formwork"], L["saw_cuts"]
        self.assertEqual(fw["back_x"], [-6, -4.8, -2.4, 0, 2.4, 4.8, 6])
        self.assertEqual((fw["main_axis"], sc["main"]), (-2.4, -2.4))
        self.assertEqual(fw["ceiling_x"][1:-1], [round(-4.8 + 1.2 * k, 6) for k in range(9)])

        def joints(faces, elements, axis, value, sign, keep):
            spans = {}
            for (pts, n, _, c), part in zip(faces, elements):
                if abs(c[axis] - value) < EPS and n[axis] * sign > 0.999 and keep(c):
                    lo, hi = spans.get(part, (9.0, -9.0))
                    spans[part] = (min(lo, *(p[0] for p in pts)), max(hi, *(p[0] for p in pts)))
            s = sorted(set((round(a, 6), round(b, 6)) for a, b in spans.values()))
            return {round((a[1] + b[0]) / 2, 2): round(b[0] - a[1], 6) for a, b in zip(s, s[1:])
                    if b[0] > a[1]}

        ordinary, main = fw["joint"], fw["main_joint"]
        expect = {x: (main if x == -2.4 else ordinary) for x in (-4.8, -2.4, 0.0, 2.4, 4.8)}
        _, form, ff = GEOM["shell"]["05_formwork"]
        self.assertEqual(joints(ff, form.element, 1, Y1, -1, lambda c: c[2] < 1.4), expect)
        _, soffit, sf = GEOM["shell"]["05_soffit"]
        ceiling = joints(sf, soffit.element, 2, CEIL, -1, lambda c: 1.0 < c[1] < 4.0)
        self.assertEqual({k: v for k, v in ceiling.items() if k in expect}, expect)
        self.assertTrue(all(v == ordinary for k, v in ceiling.items() if k != -2.4))
        _, floor, fl = GEOM["shell"]["05_floor_concrete"]
        cuts = joints(fl, floor.element, 2, Z0, 1, lambda c: c[1] > 3.0)
        self.assertEqual(cuts, {x: (B.MAIN_SAW if x == -2.4 else B.SAW) for x in expect})

        bottoms = [c for pts, n, _, c in ff if len(pts) == 8]   # octagonal floors of the cones
        back = [c for c in bottoms if Y1 < c[1] <= Y1 + B.TIE_DEPTH + EPS]
        self.assertEqual(len(back), 80)
        self.assertEqual(sorted({round(c[0], 6) for c in back}), [round(-5.7 + 0.6 * k, 6) for k in range(20)])
        self.assertEqual(sorted({round(c[2], 6) for c in back}), [0.395, 1.065, 1.75, 2.45])
        sides = [c for c in bottoms if X1 < abs(c[0]) <= X1 + B.TIE_DEPTH + EPS]
        self.assertEqual(len(sides), 64)
        # round 3: one tie of the back wall is a removed one, a shallow dish instead of a cone
        trace = [c for c in back if abs(c[1] - Y1 - fw["trace"]["depth"]) < EPS]
        self.assertEqual([(round(c[0], 6), round(c[2], 6)) for c in trace],
                         [(fw["trace"]["x"], fw["trace"]["z"])])
        self.assertEqual(fw["tie_counts"]["trace"], 1)
        back = [c for c in back if c not in trace]
        depth = [round(c[1] - Y1, 6) for c in back] + [round(abs(c[0]) - X1, 6) for c in sides]
        opened = [d for d in depth if abs(d - B.TIE_DEPTH) < EPS]
        self.assertEqual(len(opened), fw["tie_counts"]["open"])
        self.assertEqual(len(depth) - len(opened), fw["tie_counts"]["plugged"])
        self.assertTrue(0.2 < len(opened) / len(depth) < 0.4)
        self.assertTrue(all(B.PLUG_DEPTH[0] - EPS <= d <= B.PLUG_DEPTH[1] + EPS
                            for d in depth if abs(d - B.TIE_DEPTH) > EPS))
        # open cones do not line up: no row of the back wall is all open or all plugged
        rows = {}
        for c in back:
            rows.setdefault(round(c[2], 3), []).append(abs(c[1] - Y1 - B.TIE_DEPTH) < EPS)
        self.assertTrue(all(0 < sum(r) < len(r) for r in rows.values()), rows.keys())
        self.__class__.ties = (len(opened), len(depth) - len(opened))

    def test_parquet(self):
        boards = {}
        for (pts, n, _, c), part in zip(GEOM["finish"]["05_floor_parquet"][2],
                                         GEOM["finish"]["05_floor_parquet"][1].element):
            if abs(c[2]) < EPS and n[2] > 0.999:
                boards.setdefault(part, []).append(pts)
        spans = []
        for faces in boards.values():
            xs = [p[0] for f in faces for p in f]
            ys = [p[1] for f in faces for p in f]
            spans.append((round(min(xs) - B.BOARD_BEVEL, 6), round(max(ys) + B.BOARD_BEVEL, 6),
                          round(min(ys) - B.BOARD_BEVEL, 6), round(max(xs) + B.BOARD_BEVEL, 6)))
        rows = {}
        for x0, y1, y0, x1 in spans:
            rows.setdefault(x0, []).append((y0, y1, x1 - x0))
        widths = sorted({round(w, 4) for r in rows.values() for _, _, w in r})
        self.assertIn(round(B.BOARD - B.BOARD_GAP, 4), widths)
        lengths = [b - a for r in rows.values() for a, b, _ in r]
        self.assertGreaterEqual(min(lengths), B.BOARD_MIN - B.BOARD_GAP - EPS)
        self.assertLessEqual(max(lengths), B.BOARD_HI + EPS)
        ordered = [sorted(rows[k]) for k in sorted(rows)]
        stagger = min(abs(a[1] - b[1]) for r, s in zip(ordered, ordered[1:])
                      for a in r[:-1] for b in s[:-1])
        self.assertGreaterEqual(stagger, B.STAGGER - B.BOARD_GAP)
        verts = GEOM["finish"]["05_floor_parquet"][1].verts   # stops short of the trap
        self.assertAlmostEqual(max(v[1] for v in verts), L["base"]["parquet_end"])
        self.assertAlmostEqual(min(v[0] for v in verts), X0 + B.PARQUET_GAP)
        self.assertAlmostEqual(max(v[0] for v in verts), X1 - B.PARQUET_GAP)
        self.__class__.summary = (len(spans), len(rows), min(lengths), max(lengths), stagger)

    def test_reveals_and_opening(self):
        j0, j1 = L["reveals"]["jambs"]
        half = SPEC["panes"]["post_width"] / 2
        self.assertAlmostEqual(j1 - SPEC["panes"]["edges"][-1], half - B.POST_EMBED)
        faces = [f for _, _, fs in GEOM["home"].values() for f in fs]
        for x, sign in ((j0, 1), (j1, -1)):   # both reveals face the opening
            jamb = plane_area(faces, 0, x, sign, (x, -B.REVEAL, Z0), (x, Y0, CEIL))
            self.assertAlmostEqual(jamb, B.REVEAL * (CEIL - Z0), places=6)
        for stage, objects in GEOM.items():
            for name, (_, b, _) in objects.items():
                for x, y, z in b.verts:
                    self.assertFalse(j0 + EPS < x < j1 - EPS and -B.REVEAL + EPS < y < -EPS
                                     and Z0 + EPS < z < CEIL - EPS, (stage, name))


class ReliefTests(unittest.TestCase):
    def test_rib_rhythm_profile_and_deep_reveal(self):
        rel, (zc0, zc1) = L["relief"], L["cladding"]["z"]
        self.assertEqual(rel["x"], (-0.72, 0.03))
        self.assertEqual([r[0] for r in rel["ribs"]], [round(-0.62 + 0.13 * k, 6) for k in range(5)])
        self.assertTrue(all(abs(b - a - B.RIB_W) < EPS for a, b in rel["ribs"]))
        self.assertGreaterEqual(rel["ribs"][0][0], -0.62 - EPS)
        self.assertLessEqual(rel["ribs"][-1][1], 0.03 + EPS)
        self.assertLessEqual(rel["depth"], 0.09 + EPS)
        self.assertAlmostEqual(rel["backing_y"] - rel["face_y"], rel["depth"])
        _, relief, faces = GEOM["finish"]["05_relief"]
        c, (gw, gd) = rel["chamfer"], rel["groove"]
        face = sorted((round(min(p[0] for p in pts), 6), round(max(p[0] for p in pts), 6))
                      for pts, n, _, cc in faces if abs(cc[1] - rel["face_y"]) < EPS and n[1] < -0.999)
        expect = []
        for a, b in rel["ribs"]:
            m = (a + b) / 2
            expect += [(round(a + c, 6), round(m - gw / 2, 6)), (round(m + gw / 2, 6), round(b - c, 6))]
        self.assertEqual(face, expect)
        grooves = [cc for pts, n, _, cc in faces if abs(cc[1] - (rel["face_y"] + gd)) < EPS and n[1] < -0.999]
        self.assertEqual(len(grooves), len(rel["ribs"]))
        s = math.sqrt(0.5)
        chamfers = [n for _, n, _, _ in faces if abs(abs(n[0]) - s) < 1e-6 and abs(n[1] + s) < 1e-6]
        self.assertEqual(len(chamfers), 2 * len(rel["ribs"]))
        sides = [cc for pts, n, _, cc in faces if abs(abs(n[0]) - 1) < 1e-9
                 and abs(min(p[1] for p in pts) - (rel["face_y"] + c)) < EPS
                 and abs(max(p[1] for p in pts) - rel["backing_y"]) < EPS]
        self.assertEqual(len(sides), 2 * len(rel["ribs"]))      # sides run back to the backing
        by = rel["backing_y"]
        backing = plane_area(faces, 1, by, -1, (rel["x"][0], by, zc0), (rel["block"][0], by, zc1))
        self.assertGreater(backing / ((rel["block"][0] - rel["x"][0]) * (zc1 - zc0)), 0.99)
        stone = GEOM["finish"]["05_stone"][2]   # 84 mm return behind a rounded arris at x=-0.72
        ret = [pts for pts, n, _, cc in stone if abs(cc[0] - rel["x"][0]) < EPS and n[0] > 0.999]
        self.assertEqual(len(ret), 3)
        for pts in ret:
            ys = [p[1] for p in pts]
            self.assertAlmostEqual(min(ys), Y1 + rel["round"])
            self.assertAlmostEqual(max(ys), Y1 + rel["pocket_depth"] - B.AIR)
        arcs = [n for _, n, _, cc in stone if rel["x"][0] - rel["round"] < cc[0] < rel["x"][0]
                and 0.1 < n[0] < 0.99 and n[1] < -0.1 and abs(n[2]) < 1e-9]
        self.assertEqual(len(arcs), 4 * 3)
        veneer = GEOM["finish"]["05_veneer"][2]   # the deep block returns at x=0.03 behind a chamfer
        block = [pts for pts, n, _, cc in veneer if abs(cc[0] - rel["block"][0]) < EPS and n[0] < -0.999]
        self.assertEqual(len(block), 1)
        self.assertAlmostEqual(max(p[1] for p in block[0]), Y1 + rel["pocket_depth"] - B.AIR)

    def test_neighbour_zones_stay_clear(self):
        for stage, objects in GEOM.items():
            for name, (_, _, faces) in objects.items():
                for label, (lo, hi) in neighbours().items():
                    bad = [p for p in probe_points(faces) if in_box(p, lo, hi)]
                    self.assertEqual(bad[:3], [], f"{stage} {name} enters the {label}")
        for stage in ("finish", "home"):    # the wall for the relief of 06 stays a flat plane
            parts = B.geometry(SPEC, stage)
            self.assertEqual(M.protrusion(parts, M.RELIEF06, Y1), 0.0, stage)
            (x0, _, z0), (x1, _, z1) = M.RELIEF06
            faces = [f for _, _, fs in GEOM[stage].values() for f in fs]
            flat = plane_area(faces, 1, Y1, -1, (x0, Y1, z0), (x1, Y1, z1)) / ((x1 - x0) * (z1 - z0))
            self.assertGreater(flat, 0.95, stage)


class BaseTests(unittest.TestCase):
    def test_kicker_and_isolation_gap(self):
        base = L["base"]
        _, kicker, faces = GEOM["shell"]["05_kicker"]
        ks, top = base["kicker_set"], Z0 + base["kicker"] - B.FORM_GAP / 2
        fronts = [pts for pts, n, _, c in faces if abs(c[1] - (Y1 + ks)) < EPS and n[1] < -0.999]
        self.assertEqual(len(fronts), 1)
        zs = [p[2] for p in fronts[0]]
        self.assertAlmostEqual(min(zs), base["trap_floor"])
        self.assertAlmostEqual(max(zs), top)
        for x, sign in ((X0 - ks, 1), (X1 + ks, -1)):
            self.assertEqual(len([c for _, n, _, c in faces if abs(c[0] - x) < EPS and n[0] * sign > 0.999]), 1)
        bays = GEOM["shell"]["05_floor_concrete"][1].verts
        self.assertAlmostEqual(max(v[1] for v in bays), Y1 + ks - base["isolation"])
        self.assertAlmostEqual(min(v[0] for v in bays), X0 - ks + base["isolation"])
        self.assertAlmostEqual(max(v[0] for v in bays), X1 + ks - base["isolation"])
        form = GEOM["shell"]["05_formwork"][1].verts
        self.assertAlmostEqual(min(v[2] for v in form), Z0 + base["kicker"] + B.FORM_GAP / 2)

    def test_trap_behind_every_shadow_gap(self):
        base = L["base"]
        tb, tf, top = base["trap_back"], base["trap_floor"], base["kicker_top"]
        xl, xr = X0 - B.SKIN - B.TRAP, X1 + B.SKIN + B.TRAP
        walls = GEOM["finish"]["05_walls"][2]
        back = plane_area(walls, 1, tb, -1, (X0, tb, tf), (X1, tb, top))
        self.assertAlmostEqual(back / ((X1 - X0) * (top - tf)), 1.0, places=6)
        for x, sign in ((xl, 1), (xr, -1)):
            side = plane_area(walls, 0, x, sign, (x, Y0, tf), (x, Y1, top))
            self.assertAlmostEqual(side / ((Y1 - Y0) * (top - tf)), 1.0, places=6)
        clad, (p0, p1) = B.CLAD_T + EPS, L["relief"]["pocket"]   # deep pieces fill the pocket
        empty = [((xl, Y1 + clad, tf), (p0, tb, top)), ((p1, Y1 + clad, tf), (xr, tb, top)),
                 ((p0, Y1, tf), (p1, tb, L["cladding"]["z"][0])),
                 ((xl, Y0, tf), (X0 - clad, tb, top)), ((X1 + clad, Y0, tf), (xr, tb, top))]
        for stage in ("finish", "home"):
            for name, (_, _, faces) in GEOM[stage].items():
                bad = [p for p in probe_points(faces) if any(in_box(p, lo, hi) for lo, hi in empty)]
                self.assertEqual(bad[:3], [], f"{stage} {name} fills the trap")


class SiteTests(unittest.TestCase):
    """Round 4: one group left of the joint replaces the sheets by the left wall and the lone sample."""

    def test_group_stands_left_of_the_joint_behind_the_island(self):
        """Was: sheets by the left wall, a sample 1.20 m behind the island (rounds 1-3, see NOTES)."""
        isl, main = M.cont("island"), L["formwork"]["main_axis"]
        lo, hi = bbox(v for name in M.GROUP for v in GEOM["shell"][name][1].verts)
        (gx0, gy0), (gx1, _) = SITE["stack"]
        self.assertAlmostEqual(lo[0], gx0)
        self.assertAlmostEqual(hi[0], gx1)
        self.assertAlmostEqual(lo[1], gy0)
        self.assertAlmostEqual(hi[1], Y1 + B.EMBED)                    # heads bite into the formwork
        self.assertGreaterEqual(main - B.MAIN_BEVEL - hi[0], 0.05)     # the joint and its chamfer stay clear
        self.assertGreaterEqual(lo[1] - isl["y"][1], 1.0)              # 1.04 m behind the island
        self.assertTrue(isl["x"][0] - 0.10 < lo[0] and hi[0] < isl["x"][1])
        self.assertGreaterEqual(lo[0] - X0, 2.0)                       # the left wall stays free
        self.assertLess(Y1 - lo[1], 0.30)
        self.assertEqual(len(set(GEOM["shell"]["05_stack"][1].element)), 4)   # two pads, two sheets

    def test_sample_leans_on_the_back_wall_by_the_joint(self):
        """Round 3 moved the sample to the joint; round 4 sets it on the base sheet (changed: base
        instead of the floor bay, 8-15° instead of 4-10°, 1.0 m instead of 1.20 m behind the
        island, 0.15 m instead of 0.10 m deep; see NOTES)."""
        isl, sm, main = M.cont("island"), SITE["sample"], L["formwork"]["main_axis"]
        verts = GEOM["shell"]["05_sample"][1].verts
        lo, hi = bbox(verts)
        self.assertEqual((round(lo[0], 6), round(hi[0], 6)), sm["x"])
        self.assertAlmostEqual(lo[2], SITE["base"]["z"][1] - sm["embed"])   # stands on the base
        self.assertAlmostEqual(hi[1], Y1 + sm["embed"])           # its head bites into the formwork
        foot = hi[1] - max(v[1] for v in verts if v[2] < lo[2] + 0.001)
        self.assertTrue(8 < math.degrees(math.atan2(foot, hi[2] - lo[2])) < 15)
        self.assertGreaterEqual(main - B.MAIN_BEVEL - hi[0], 0.05)   # the joint and its chamfer stay clear
        self.assertGreaterEqual(lo[1] - isl["y"][1], 1.0)             # clear of the island assembly
        self.assertTrue(isl["x"][0] < lo[0] and hi[0] < isl["x"][1])  # behind the island, off the passage
        self.assertLess(Y1 - lo[1], 0.15)

    def test_parts_rest_on_their_supports(self):
        """Pads on the floor bays, base on the pads, leaning parts on the base and the formwork."""
        S = M.site_parts(B)
        self.assertEqual(sorted(S), ["base", "pad L", "pad R", "sample", "sheet"])
        rests = {("pad L", "base"), ("pad R", "base"), ("sheet", "base"), ("sample", "base")}
        for a in S:
            self.assertTrue(M.convex(S[a]), a)
            for b in S:
                if a == b or (b, a) in rests:
                    continue
                depth = M.penetration(S[a], S[b])
                if (a, b) in rests:
                    self.assertAlmostEqual(depth, B.EMBED, places=9, msg=(a, b))
                else:
                    self.assertLess(depth, -0.002, (a, b))              # no other contact
        self.assertGreater(M.clearance(S["sample"], S["sheet"]), 0.005)
        pads, base = SITE["pads"], SITE["base"]
        bays = max(v[1] for v in GEOM["shell"]["05_floor_concrete"][1].verts)
        for name in ("pad L", "pad R"):
            lo, hi = bbox(p for f in S[name] for p in f)
            self.assertAlmostEqual(lo[2], Z0 - B.EMBED)                 # bites into the floor bay
            self.assertLess(hi[1], bays)
            self.assertTrue(base["x"][0] + 0.10 < lo[0] and hi[0] < base["x"][1] - 0.10, name)
        self.assertLess(base["y"][1], Y1 - 0.010)                       # the base stays off the formwork
        for name in ("sheet", "sample"):
            part = SITE[name]
            lo, hi = bbox(p for f in S[name] for p in f)
            self.assertAlmostEqual(hi[1], Y1 + B.EMBED)                 # head on the formwork
            self.assertAlmostEqual(lo[2], base["z"][1] - B.EMBED)       # back lower arris on the base
            foot = [part["foot"][0], part["front_foot"][0]]
            self.assertTrue(all(base["y"][0] < y < base["y"][1] for y in foot), name)
            over = min(part["x"][1], base["x"][1]) - max(part["x"][0], base["x"][0])
            self.assertGreaterEqual(over / part["size"][0], 0.90, name)
        sm = SITE["sample"]
        self.assertTrue(8.0 <= sm["lean"] <= 15.0)                      # was 4-10° on the floor
        self.assertTrue(pads["x"][0][1] < sum(sm["x"]) / 2 < pads["x"][1][0])   # its weight between the pads

    def test_heads_rest_on_the_formwork_face(self):
        """The back upper arris meets the flat panel face along most of its width and at both ends."""
        faces = M.Faces([p for p in B.geometry(SPEC, "shell") if p[0] == "05_formwork"])
        for name in ("sheet", "sample"):
            (x0, x1), (_, z) = SITE[name]["x"], SITE[name]["back_top"]
            items = faces.near((x0 - 0.01, Y1 - 0.01, z - 0.01), (x1 + 0.01, Y1 + 0.05, z + 0.01))
            on = [abs(M.first_hit(items, (x0 + (x1 - x0) * (k + 0.5) / 100, Y1 - 0.5, z),
                                  (0.0, 1.0, 0.0), 1.0)[0] - 0.5) < 1e-9 for k in range(100)]
            self.assertGreaterEqual(sum(on), 95, name)
            self.assertTrue(on[0] and on[-1], name)

    def test_thicknesses_and_the_open_slot(self):
        S, pads, base = M.site_parts(B), SITE["pads"], SITE["base"]
        for name, t in (("sample", 0.030), ("sheet", 0.018), ("base", 0.018)):
            faces = sorted(S[name], key=lambda f: -math.sqrt(sum(c * c for c in M._newell(f))))
            n = M._unit(M._newell(faces[0]))
            self.assertAlmostEqual(abs(sum(a * (p - q) for a, p, q in zip(n, faces[1][0], faces[0][0]))), t,
                                   places=9, msg=name)
        for name in ("pad L", "pad R"):
            lo, hi = bbox(p for f in S[name] for p in f)
            self.assertAlmostEqual(hi[0] - lo[0], 0.045)
            self.assertAlmostEqual(hi[2] - Z0, 0.045)                   # 45 mm above the floor bay
        slot = ((pads["x"][0][1], base["y"][0] - 0.10, Z0), (pads["x"][1][0], base["y"][1], base["z"][0]))
        self.assertGreaterEqual(slot[1][2] - Z0, 0.040)                 # dark slot under the open edge
        self.assertGreaterEqual(slot[1][0] - slot[0][0], 0.60)
        for stage in B.RAW:
            for name, (_, _, faces) in GEOM[stage].items():
                bad = [p for p in probe_points(faces) if in_box(p, *slot)]
                self.assertEqual(bad[:3], [], f"{stage} {name} closes the slot")

    def test_first_frame_shows_more_than_one_end_face(self):
        """390x844 cover, 43 %: on frame 1 more than one narrow face reads (round 3: none)."""
        r = M.first_frames(B, (1,))[1]
        reads = M.distinct(r["ends"])
        kinds = {(e["part"], M._face_kind(e)) for e in reads}
        self.assertGreater(len(reads), 1)
        self.assertLessEqual({("base", "front edge"), ("pad L", "end grain"), ("pad R", "end grain"),
                              ("sample", "bevel")}, kinds)
        self.assertGreaterEqual(r["area"] / (390 * 844), 0.04)          # round 3: 2.70 %
        self.assertGreater(r["width"], 150)                             # CSS px; round 3: 109

    def test_heights_step_and_the_bevel_runs_with_the_island_edge(self):
        isl, main, sm, sh = M.cont("island"), L["formwork"]["main_axis"], SITE["sample"], SITE["sheet"]
        tops = {n: max(v[2] for v in GEOM["shell"][n][1].verts) for n in M.GROUP}
        self.assertAlmostEqual(tops["05_stack"], sh["top"])
        self.assertAlmostEqual(tops["05_sample"], sm["top"])
        self.assertGreaterEqual(sm["top"] - sh["top"], 0.10)            # plates of different height
        self.assertGreaterEqual(sh["top"] - SITE["base"]["z"][1], 0.20)
        a, b = M.bevel_line(L)
        self.assertEqual((a[1], a[2]), (b[1], b[2]))                    # the bevel runs along x
        bevel = [pts for pts, n, _, _ in GEOM["shell"]["05_sample"][2]
                 if n[1] < -0.3 and n[2] > 0.3 and max(p[0] for p in pts) - min(p[0] for p in pts) > 0.5]
        self.assertEqual(len(bevel), 1)
        self.assertEqual(len({(round(p[1], 9), round(p[2], 9)) for p in bevel[0]}), 2)   # two level arrises
        for frame in (1, 66, 81, 95, 110, 115, 122):
            (ua, va), (ub, vb) = M.project(frame, a), M.project(frame, b)
            edge = M.project(frame, (main, isl["y"][0], isl["top_z"]))[1]
            self.assertAlmostEqual(va, vb, places=12)                   # horizontal like the island edge
            self.assertGreater(va - edge, 10 / 540, frame)              # and below it
            self.assertLess((M.project(frame, (main, Y1, a[2]))[0] - ub) * 960, 15, frame)   # ends at the joint
        self.assertTrue(L["handoff"]["chip_z"][0] < a[2] < L["handoff"]["chip_z"][1])

    def test_chip_is_on_the_free_corner_only(self):
        """The chip widens the bevel at the free top left corner; the carrying arrises stay whole."""
        sm = SITE["sample"]
        (x0, x1), (_, length, thick), c = sm["x"], sm["size"], sm["bevel"]
        pts = [local(B._slab_frame(sm), v) for v in GEOM["shell"]["05_sample"][1].verts]

        def run(v, w):
            us = [p[0] for p in pts if abs(p[1] - v) < 1e-9 and abs(p[2] - w) < 1e-9]
            return min(us), max(us)

        for v, w in ((0.0, 0.0), (length, 0.0), (0.0, thick)):          # on the base, on the formwork, front foot
            self.assertAlmostEqual(run(v, w)[0], x0)
            self.assertAlmostEqual(run(v, w)[1], x1)
        front = {}
        for u, v, w in pts:
            if abs(w - thick) < 1e-9:
                front[round(u, 6)] = max(front.get(round(u, 6), -1.0), v)
        zone = max(dx for dx, _ in sm["chip"])
        self.assertLessEqual(zone, 0.05)
        for u, top in front.items():
            if u > x0 + zone + 1e-9:
                self.assertAlmostEqual(top, length - c, msg=u)          # the regular bevel
        self.assertGreater(length - c - front[round(x0, 6)], 0.005)     # the chip at the corner
        self.assertEqual(sm["chip"][-1][1], 0.0)                        # it runs out into the bevel
        self.assertLess(c + max(e for _, e in sm["chip"]), thick - 0.003)   # a top end face remains

    def test_sample_is_inside_the_portrait_crop(self):
        """390x844 cover, object-position-x 43 %: the sample is whole on frames 1 and 81 (by its
        vertices since round 4), the whole group on frame 1."""
        (left, right), _, _ = M.crop_portrait(0.43)
        for frame, names in ((1, M.GROUP), (1, ("05_sample",)), (81, ("05_sample",))):
            us = [M.project(frame, v)[0] for n in names for v in GEOM["shell"][n][1].verts]
            self.assertTrue(left < min(us) and max(us) < right, (frame, min(us), max(us), left, right))

    def test_sample_stays_below_the_island_line_on_115(self):
        """In drawing the island is only lines: the sample, and since round 4 the whole group, keeps
        10 px below its front top edge."""
        isl = M.cont("island")
        verts = [v for n in M.GROUP for v in GEOM["drawing"][n][1].verts]
        for frame in (110, 115, 122):
            edge = M.project(frame, (sum(isl["x"]) / 2, isl["y"][0], isl["top_z"]))[1]
            top = min(M.project(frame, v)[1] for v in verts)
            self.assertGreater(top - edge, 10 / 540, frame)   # at least 10 px at 960x540

    def test_group_only_in_shell_and_drawing_and_never_cut_in_the_portrait(self):
        """Finish and home have no group; where finish meets it, the portrait crop has lost it."""
        for stage in B.STATES:
            have = {n for n in GEOM[stage] if n in M.GROUP}
            self.assertEqual(have, set(M.GROUP) if stage in B.RAW else set(), stage)
        verts = [v for n in M.GROUP for v in GEOM["shell"][n][1].verts]
        (left, _), _, _ = M.crop_portrait(0.43)
        met = []
        for f in range(1, 289):
            us = [M.project(f, v)[0] for v in verts]
            for state, (p, q) in spans(f).items():
                if state not in B.RAW and p < max(us) and q > min(us):
                    met.append(f)
                    self.assertLess(max(us), left, f)
        self.assertTrue(met)


class TraceTests(unittest.TestCase):
    def test_joint_chip_and_trace_are_identical_in_shell_and_drawing(self):
        for name in ("05_formwork", "05_stack", "05_sample"):
            self.assertEqual(digest(GEOM["shell"][name][1]), digest(GEOM["drawing"][name][1]))

    def test_main_joint_is_a_closed_v(self):
        """The main joint reads by its 10 mm chamfers; the slot under them is 0.5 mm."""
        fw = L["formwork"]
        self.assertAlmostEqual(fw["main_joint"], 2 * B.MAIN_BEVEL + B.MAIN_GAP)
        self.assertLessEqual(B.MAIN_GAP, 0.0005)
        self.assertLessEqual(B.MAIN_GAP / B.MAIN_BEVEL, 0.05)

    def test_chip_widens_the_right_arris_only(self):
        fw, main = L["formwork"], L["formwork"]["main_axis"]
        chip = fw["chip"]
        faces = M.Faces([p for p in B.geometry(SPEC, "shell") if p[0] == "05_formwork"])
        items = faces.near((main - 0.05, Y1 - 0.01, chip["z"][0] - 0.1), (main + 0.05, Y1 + 0.03, chip["z"][1] + 0.1))

        def depth(x, z):
            t, _ = M.first_hit(items, (x, Y1 - 0.5, z), (0.0, 1.0, 0.0), 1.0)
            return t - 0.5

        for z, width in chip["knots"]:
            g = B.MAIN_GAP / 2
            self.assertAlmostEqual(depth(main + g + 0.0002, z), width - 0.0002, places=6)
            self.assertAlmostEqual(depth(main + g + width + 0.0005, z), 0.0, places=6)
            self.assertAlmostEqual(depth(main - g - 0.0002, z), B.MAIN_BEVEL - 0.0002, places=6)
        self.assertLess(chip["width"], B.SKIN - 0.002)             # the panel side keeps a body

    def test_trace_is_shallow_and_wide(self):
        tr = L["formwork"]["trace"]
        self.assertGreater(tr["open"], 2 * B.TIE_OPEN)
        slope = math.degrees(math.atan(tr["depth"] / ((tr["open"] - tr["bottom"]) / 2 * math.cos(math.pi / 8))))
        self.assertLess(slope, 12.0)
        self.assertLess(tr["depth"], B.TIE_DEPTH / 2)
        dark, _ = M.pocket_dark(("octagon", tr["open"] / 2, tr["bottom"] / 2, tr["depth"]), 15)
        self.assertEqual(dark, 0.0)                               # no dark core at 15° light

    def test_handoff_point_for_drawing_10(self):
        h, isl, fw = L["handoff"], M.cont("island"), L["formwork"]
        self.assertEqual(h["axis_x"], fw["main_axis"])
        self.assertEqual(h["island_top"], (fw["main_axis"], isl["y"][0], isl["top_z"]))
        self.assertEqual(h["island_floor"][:2], h["island_top"][:2])
        self.assertTrue(isl["x"][0] < h["axis_x"] < isl["x"][1])
        # the floor saw cut of the joint runs under the island foot at the same x
        self.assertEqual(L["saw_cuts"]["main"], h["axis_x"])


class GlassTests(unittest.TestCase):
    def test_floors_meet_the_inner_pane(self):
        th, gy = L["threshold"], L["threshold"]["glass_y"]
        self.assertEqual(tuple(gy), tuple(MAIN_CONTINUITY["glass_y"]))
        self.assertAlmostEqual(th["y"][1], max(gy) - B.AIR)
        self.assertAlmostEqual(th["floor_from"], max(gy) + B.AIR)
        for stage, name in (("shell", "05_floor_concrete"), ("finish", "05_floor_parquet")):
            ys = [v[1] for v in GEOM[stage][name][1].verts]
            self.assertAlmostEqual(min(ys), max(gy) + B.AIR, msg=stage)
        sill = [v for v in GEOM["home"]["05_slab_floor"][1].verts if v[2] > -B.FLOOR_SKIN + EPS]
        self.assertAlmostEqual(max(v[1] for v in sill), max(gy) - B.AIR)
        self.assertLessEqual(min(v[1] for v in sill), min(gy) - 0.05)   # under both panes
        for stage in B.STATES:          # nothing crosses either glass plane inside the opening
            j0, j1 = L["reveals"]["jambs"]
            for name, (_, b, faces) in GEOM[stage].items():
                for pts, _, _, _ in faces:
                    xs, ys, zs = zip(*pts)
                    for g in gy:
                        if min(ys) < g - EPS < g + EPS < max(ys) and max(xs) > j0 and min(xs) < j1 \
                                and max(zs) > Z0 + EPS and min(zs) < CEIL:
                            self.fail(f"{stage} {name} crosses the pane y={g}")


if __name__ == "__main__":
    result = unittest.main(exit=False, verbosity=2).result
    if result.wasSuccessful():
        for stage in B.STATES:
            parts = B.geometry(SPEC, stage)
            print(stage, sum(len(b.verts) for _, _, b in parts), "verts",
                  sum(len(b.faces) for _, _, b in parts), "faces")
        print("light line clearance above the camera sight line: %.3f m" % NicheTests.clearance)
        print("fixture zone corners: rays meet the soffit >= %.3f m before the lip" % NicheTests.corner)
        print("soffit z=%.2f covers >= %.4f of the plan up to the niche" % (CEIL, NicheTests.level))
        print("parquet boards %d, rows %d, length %.3f..%.3f m, min stagger %.3f m" % LayoutTests.summary)
        print("tie cones open %d, plugged %d (and one removed tie)" % LayoutTests.ties)
        for stage, (share, a, b) in RoomTests.floor.items():
            print("floor %s: flat top %.4f, under the island %d/%d" % (stage, share, a, b))
        low = min(RoomTests.coverage.values())
        print("lowest room-plane coverage %.3f" % low)
    sys.exit(0 if result.wasSuccessful() else 1)
