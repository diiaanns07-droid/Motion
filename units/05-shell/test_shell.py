"""Isolated tests for unit 05 without Blender.

Run from the repository root: python units/05-shell/test_shell.py
A strict stand-in for bpy accepts only the data API used by build.py and fails
on any access to the scene, operators or context.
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
from contract import SPEC, pose  # noqa: E402

_loader = importlib.util.spec_from_file_location("unit05_build", HERE / "build.py")
B = importlib.util.module_from_spec(_loader)
_loader.loader.exec_module(B)
L = B.layout(SPEC)
(X0, X1), (Y0, Y1), (Z0, Z1) = L["room"]["x"], L["room"]["y"], L["room"]["z"]
CEIL, NICHE_Y = L["ceiling"], L["niche"]["y"][0]
EPS = 1e-6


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
               collection=collection, lots=SPEC["example_lots"], root=ROOT)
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


GEOM = {stage: all_faces(stage) for stage in B.STATES}
COMMON = ("05_slab_floor", "05_slab_ceiling", "05_walls", "05_soffit")
EXPECTED = {
    "shell": {"concrete"}, "drawing": {"concrete"},
    "finish": {"concrete", "parquet", "oak", "stone", "aluminum"},
    "home": {"concrete", "parquet", "oak", "stone", "aluminum"},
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


class RoomTests(unittest.TestCase):
    def test_nothing_enters_the_clear_room(self):
        for stage, objects in GEOM.items():
            for name, (_, b, faces) in objects.items():
                bad = [p for p in b.verts if inside_clean(p)]
                bad += [c for _, _, _, c in faces if inside_clean(c)]
                for pts, _, _, _ in faces:
                    bad += [tuple((a + c) / 2 for a, c in zip(p, q))
                            for p, q in zip(pts, pts[1:] + pts[:1])
                            if inside_clean(tuple((a + c) / 2 for a, c in zip(p, q)))]
                self.assertEqual(bad[:3], [], f"{stage} {name}")

    def test_same_room_bounds_in_all_states(self):
        planes = {
            "floor z=0": (2, Z0, 1, (X0, Y0, Z0), (X1, Y1, Z0), (X1 - X0) * (Y1 - Y0)),
            "soffit z=2.80": (2, CEIL, -1, (X0, Y0, CEIL), (X1, NICHE_Y, CEIL), (X1 - X0) * (NICHE_Y - Y0)),
            "niche top z=3.10": (2, Z1, -1, (X0, NICHE_Y, Z1), (X1, Y1, Z1), (X1 - X0) * (Y1 - NICHE_Y)),
            "niche lip y=5.20": (1, NICHE_Y, 1, (X0, NICHE_Y, CEIL), (X1, NICHE_Y, Z1), (X1 - X0) * (Z1 - CEIL)),
            "back y=5.60": (1, Y1, -1, (X0, Y1, Z0), (X1, Y1, Z1), (X1 - X0) * (Z1 - Z0)),
            "left x=-6": (0, X0, 1, (X0, Y0, Z0), (X0, Y1, CEIL), (Y1 - Y0) * (CEIL - Z0)),
            "right x=+6": (0, X1, -1, (X1, Y0, Z0), (X1, Y1, CEIL), (Y1 - Y0) * (CEIL - Z0)),
        }
        report = {}
        for stage, objects in GEOM.items():
            faces = [f for _, _, fs in objects.values() for f in fs]
            for label, (axis, value, sign, lo, hi, nominal) in planes.items():
                cover = plane_area(faces, axis, value, sign, lo, hi) / nominal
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
                # closed parts (boxes, cladding with backs) must enclose positive volume
                undirected = {}
                for ids, part in zip(b.faces, b.element):
                    for e in zip(ids, ids[1:] + ids[:1]):
                        undirected[(part,) + tuple(sorted(e))] = undirected.get((part,) + tuple(sorted(e)), 0) + 1
                closed = {k[0] for k in undirected} - {k[0] for k, v in undirected.items() if v != 2}
                for part in closed:
                    self.assertGreater(sum(parts[part]), 0, f"{stage} {name} part {part}")
                lo = [min(v[k] for v in b.verts) for k in range(3)]
                hi = [max(v[k] for v in b.verts) for k in range(3)]
                self.assertTrue(-7 < lo[0] and hi[0] < 7 and -1 < lo[1] and hi[1] < 7
                                and -1 < lo[2] and hi[2] < 4, f"{name} not in metres: {lo} {hi}")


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
        self.assertEqual(len(lowered), 1)
        ys = [p[1] for p in lowered[0][0]]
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
                self.assertTrue(min(ys) < y < lip - 0.05 and X0 - B.SKIN < x < X1 + B.SKIN,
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
        """A ray grazing along a 1 mm joint must not reach the niche."""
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


class LayoutTests(unittest.TestCase):
    def intervals(self, stage, name, axis, value, sign, along, lo=None, hi=None):
        out = []
        for pts, n, _, c in GEOM[stage][name][2]:
            if abs(c[axis] - value) < EPS and n[axis] * sign > 0.999 and \
                    (lo is None or lo < c[along] < hi):
                out.append((round(min(p[along] for p in pts), 6), round(max(p[along] for p in pts), 6)))
        return sorted(set(out))

    def test_veneer_and_stone_pitch(self):
        cl = L["cladding"]
        self.assertEqual(cl["split_x"], -0.72)
        self.assertEqual(cl["stone_size"], (1.32, 1.02))
        veneer = self.intervals("finish", "05_veneer", 1, Y1, -1, 0)
        self.assertEqual(len(veneer), 12)
        for (a, b), (c, _) in zip(veneer, veneer[1:]):
            self.assertAlmostEqual(b - a, B.VENEER_PITCH - B.VENEER_JOINT, places=6)
            self.assertAlmostEqual(c - b, B.VENEER_JOINT, places=6)
        self.assertAlmostEqual(veneer[-1][1], X1 - B.VENEER_JOINT / 2, places=6)
        side = self.intervals("finish", "05_veneer", 0, X1, -1, 1)
        self.assertEqual(len(side), 10)
        stone = self.intervals("finish", "05_stone", 1, Y1, -1, 0)
        self.assertEqual(len(stone), 4)
        for (a, b), (c, _) in zip(stone, stone[1:]):
            self.assertAlmostEqual(b - a, 1.32 - B.STONE_JOINT, places=6)
            self.assertAlmostEqual(c - b, B.STONE_JOINT, places=6)
        rows = self.intervals("finish", "05_stone", 1, Y1, -1, 2)
        self.assertEqual(rows[0][0], B.SHADOW)
        self.assertAlmostEqual(rows[-1][1], Z1 - B.SHADOW, places=6)
        gap = self.intervals("finish", "05_veneer", 0, X1, -1, 2)
        self.assertEqual(gap, [(B.SHADOW, round(CEIL - B.SHADOW, 6))])

    def test_formwork_follows_mullions(self):
        fw = L["formwork"]
        self.assertEqual(fw["back_x"], [-6, -4.8, -2.4, 0, 2.4, 4.8, 6])
        self.assertEqual(fw["ceiling_x"][1:-1], [round(-4.8 + 1.2 * k, 6) for k in range(9)])
        pockets = [c for _, n, _, c in GEOM["shell"]["05_formwork"][2]
                   if abs(c[1] - (Y1 + B.TIE_DEPTH)) < EPS and n[1] < -0.999]
        self.assertEqual(len(pockets), 80)
        xs = sorted({round(c[0], 6) for c in pockets})
        zs = sorted({round(c[2], 6) for c in pockets})
        self.assertEqual(xs, [round(-5.7 + 0.6 * k, 6) for k in range(20)])
        self.assertEqual(zs, [0.35, 1.05, 1.75, 2.45])
        sides = [c for _, n, _, c in GEOM["shell"]["05_formwork"][2]
                 if abs(abs(c[0]) - (X1 + B.TIE_DEPTH)) < EPS and abs(n[0]) > 0.999]
        self.assertEqual(len(sides), 64)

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


if __name__ == "__main__":
    result = unittest.main(exit=False, verbosity=2).result
    if result.wasSuccessful():
        for stage in B.STATES:
            parts = B.geometry(SPEC, stage)
            print(stage, sum(len(b.verts) for _, _, b in parts), "verts",
                  sum(len(b.faces) for _, _, b in parts), "faces")
        print("light line clearance above the camera sight line: %.3f m"
              % NicheTests.clearance)
        print("fixture zone corners: rays meet the soffit >= %.3f m before the lip"
              % NicheTests.corner)
        print("parquet boards %d, rows %d, length %.3f..%.3f m, min stagger %.3f m"
              % LayoutTests.summary)
        low = min(RoomTests.coverage.values())
        print("lowest room-plane coverage %.3f" % low)
    sys.exit(0 if result.wasSuccessful() else 1)
