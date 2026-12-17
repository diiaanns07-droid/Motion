"""Isolated checks for unit 10 without Blender.

python units/10-drawing/test_drawing.py            unit tests
python units/10-drawing/test_drawing.py --report   projected evidence for a local render
python units/10-drawing/test_drawing.py --report --compare OLD/build.py   the same evidence for
                                                   an older module's pen (pen_position)

A strict stand-in for the bpy data calls the module uses records every datablock. Like
Blender, it hands out a new Python wrapper for a node on every access, so code that keeps
nodes by identity fails here as it did on Blender 5.2.5. Round 5 draws with curves: the
stand-in keeps splines, points (x, y, z, w), radii, bevel settings and keyframes, and
evaluates F-curves at any frame. The projection follows core.contract.pose; the post
silhouette is the round-1 profile of unit 02. Visual quality still needs Blender.
"""
import ast
import copy
import functools
import importlib.util
import math
import sys
import types
import unittest
from pathlib import Path

sys.dont_write_bytecode = True
HERE = Path(__file__).absolute().parent  # not resolve(): a linked copy tests against its own base
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT / "core"))
import contract  # noqa: E402
from contract import SPEC, pose, spans  # noqa: E402

_loader = importlib.util.spec_from_file_location("unit10_build", HERE / "build.py")
U = importlib.util.module_from_spec(_loader)
_loader.loader.exec_module(U)

W, H = 1920, 1080
FOCAL = W * SPEC["camera"]["lens"] / SPEC["camera"]["sensor"]
STATES = SPEC["panes"]["states"]
C = U.continuity(SPEC)
ISL = C["island"]
(X0, X1), (Y0, Y1), TOP = ISL["x"], ISL["y"], ISL["top_z"]
FLOOR = SPEC["room"]["z"][0]
JUNCTION = (X1, Y0, TOP)
# Post silhouette of unit 02, round 1: (half width, y from, y to) of cap, core, stop and tube.
POST_PROFILE = ((0.0425, -0.070, -0.0204), (0.0325, -0.018, 0.0204), (0.0425, 0.0204, 0.0304),
                (0.0325, 0.0304, 0.140))


# ---------------------------------------------------------------- strict bpy stand-in

class IDProps:
    def __init__(self):
        self._props = {}

    def __setitem__(self, key, value):
        self._props[key] = value

    def __getitem__(self, key):
        return self._props[key]

    def get(self, key, default=None):
        return self._props.get(key, default)


class Socket:
    def __init__(self, node, name, is_output):
        self.node, self.name, self.is_output = node, name, is_output
        self.default_value, self.links = None, []

    @property
    def is_linked(self):
        return bool(self.links)


class Sockets(list):
    def __getitem__(self, key):
        if isinstance(key, str):
            for socket in self:
                if socket.name == key:
                    return socket
            raise KeyError(key)
        return list.__getitem__(self, key)


SOCKETS = {
    "ShaderNodeOutputMaterial": (("Surface", "Volume", "Displacement", "Thickness"), ()),
    "ShaderNodeBsdfPrincipled": (("Base Color", "Roughness"), ("BSDF",)),
    "ShaderNodeBsdfDiffuse": (("Color", "Roughness", "Normal"), ("BSDF",)),
    "ShaderNodeEmission": (("Color", "Strength"), ("Emission",)),
    "ShaderNodeAddShader": (("Shader", "Shader"), ("Shader",)),
}
NODE_PROPS = {"label", "location"}


class NodeData:
    """The C struct behind a node."""

    def __init__(self, tree, kind):
        inputs, outputs = SOCKETS[kind]
        self.tree, self.kind, self.alive = tree, kind, True
        self.inputs = Sockets(Socket(self, n, False) for n in inputs)
        self.outputs = Sockets(Socket(self, n, True) for n in outputs)
        self.props = {"label": "", "location": (0, 0)}


class Node:
    """bpy_struct-like wrapper: a new object on every access, equal by pointer, not identical."""

    def __init__(self, data):
        object.__setattr__(self, "_d", data)

    def __eq__(self, other):
        return isinstance(other, Node) and other._d is self._d

    def __hash__(self):
        return id(self._d)

    @property
    def bl_idname(self):
        return self._d.kind

    @property
    def inputs(self):
        return self._d.inputs if self._d.alive else Sockets()  # a removed node has no sockets

    @property
    def outputs(self):
        return self._d.outputs if self._d.alive else Sockets()

    def __getattr__(self, name):
        try:
            return self._d.props[name]
        except KeyError:
            raise AttributeError(name) from None

    def __setattr__(self, name, value):
        if name not in NODE_PROPS:
            raise AttributeError(name)
        self._d.props[name] = value


class Nodes:
    def __init__(self, tree):
        self._tree, self._items = tree, []

    def __iter__(self):
        return iter([Node(d) for d in self._items])

    def __len__(self):
        return len(self._items)

    def new(self, kind):
        data = NodeData(self._tree, kind)
        self._items.append(data)
        return Node(data)

    def remove(self, node):
        self._items.remove(node._d)
        node._d.alive = False
        self._tree.links.drop(node._d)

    def clear(self):
        for data in self._items:
            data.alive = False
            self._tree.links.drop(data)
        self._items.clear()


class Link:
    def __init__(self, a, b):
        self.from_socket, self.to_socket = a, b


class Links:
    def __init__(self):
        self._items = []

    def __iter__(self):
        return iter(list(self._items))

    def __len__(self):
        return len(self._items)

    def new(self, a, b):
        assert isinstance(a, Socket) and isinstance(b, Socket) and a.is_output and not b.is_output
        assert a.node.alive and b.node.alive and a.node.tree is b.node.tree
        for old in [link for link in self._items if link.to_socket is b]:
            self._unlink(old)
        link = Link(a, b)
        a.links.append(link)
        b.links.append(link)
        self._items.append(link)
        return link

    def _unlink(self, link):
        self._items.remove(link)
        link.from_socket.links.remove(link)
        link.to_socket.links.remove(link)

    def drop(self, data):
        for link in [k for k in self._items if data in (k.from_socket.node, k.to_socket.node)]:
            self._unlink(link)


class NodeTree:
    def __init__(self):
        self.links = Links()
        self.nodes = Nodes(self)
        bsdf, out = self.nodes.new("ShaderNodeBsdfPrincipled"), self.nodes.new("ShaderNodeOutputMaterial")
        self.links.new(bsdf.outputs[0], out.inputs["Surface"])


class Material(IDProps):
    modern = False  # True: node tree from the start and no use_nodes, as later Blender versions

    def __init__(self, name):
        super().__init__()
        self.name, self.diffuse_color, self.removed = name, None, False
        self.node_tree = NodeTree() if self.modern else None
        self.cycles = types.SimpleNamespace(emission_sampling="AUTO")

    @property
    def use_nodes(self):
        return self.node_tree is not None

    @use_nodes.setter
    def use_nodes(self, value):
        if self.modern:
            raise AttributeError("use_nodes")
        if value and self.node_tree is None:
            self.node_tree = NodeTree()


class ModernMaterial(Material):
    modern = True


class FCurves:
    """Keyframes of one ID by data path; evaluated like a sampled F-curve at any frame."""

    def __init__(self):
        self.keys = {}

    def insert(self, path, frame, value):
        assert frame is not None
        self.keys.setdefault(path, {})[float(frame)] = value

    def evaluate(self, path, frame, current):
        keys = self.keys.get(path)
        if not keys:
            return current
        frames = sorted(keys)
        if frame <= frames[0]:
            return keys[frames[0]]
        if frame >= frames[-1]:
            return keys[frames[-1]]
        lo = max(f for f in frames if f <= frame)
        hi = min(f for f in frames if f >= frame)
        if hi == lo or isinstance(keys[lo], bool):
            return keys[lo]  # booleans hold their value (constant interpolation)
        return keys[lo] + (keys[hi] - keys[lo]) * (frame - lo) / (hi - lo)


class SplinePoints:
    def __init__(self):
        self.count, self.co, self.radius = 1, None, None

    def __len__(self):
        return self.count

    def add(self, count):
        assert self.co is None and count >= 0
        self.count += count

    def foreach_set(self, prop, values):
        values = list(values)
        if prop == "co":
            assert len(values) == 4 * self.count, (len(values), self.count)
            self.co = [tuple(values[i:i + 4]) for i in range(0, len(values), 4)]
            assert all(c[3] == 1.0 for c in self.co)
        elif prop == "radius":
            assert len(values) == self.count and all(0.0 < v <= 1.0 + 1e-12 for v in values)
            self.radius = values
        else:
            raise AttributeError(prop)


class Spline:
    def __init__(self, kind):
        assert kind == "POLY"
        self.type, self.points, self.use_cyclic_u = kind, SplinePoints(), False


class Splines(list):
    def new(self, kind):
        spline = Spline(kind)
        self.append(spline)
        return spline


CURVE_ENUMS = {"dimensions": {"2D", "3D"},
               "bevel_factor_mapping_start": {"RESOLUTION", "SEGMENTS", "SPLINE"},
               "bevel_factor_mapping_end": {"RESOLUTION", "SEGMENTS", "SPLINE"}}
CURVE_PROPS = {"bevel_depth", "bevel_resolution", "use_fill_caps", "bevel_factor_start", "bevel_factor_end", *CURVE_ENUMS}


class Curve(IDProps):
    def __init__(self, name, kind):
        assert kind == "CURVE"
        d = self.__dict__
        d.update(_props={}, name=name, splines=Splines(), materials=[], fcurves=FCurves(), dimensions="2D", bevel_depth=0.0,
                 bevel_resolution=4, use_fill_caps=False, bevel_factor_start=0.0, bevel_factor_end=1.0,
                 bevel_factor_mapping_start="RESOLUTION", bevel_factor_mapping_end="RESOLUTION")

    def __setattr__(self, name, value):
        if name not in CURVE_PROPS:
            raise AttributeError(name)  # like bpy: no new attributes on a struct
        if name in CURVE_ENUMS:
            assert value in CURVE_ENUMS[name], (name, value)
        self.__dict__[name] = value

    def keyframe_insert(self, data_path, index=-1, frame=None, **_):
        assert data_path in ("bevel_factor_end", "bevel_factor_start"), data_path
        self.fcurves.insert(data_path, frame, float(getattr(self, data_path)))
        return True

    def evaluated(self, path, frame):
        return self.fcurves.evaluate(path, frame, getattr(self, path))


class Object(IDProps):
    def __init__(self, name, data):
        super().__init__()
        self.name, self.data, self.parent = name, data, None
        self.hide_render = False
        self.fcurves = FCurves()
        for flag in ("camera", "diffuse", "glossy", "transmission", "volume_scatter", "shadow"):
            setattr(self, "visible_" + flag, True)

    def keyframe_insert(self, data_path, index=-1, frame=None, **_):
        assert data_path == "hide_render", data_path
        self.fcurves.insert(data_path, frame, bool(self.hide_render))
        return True

    def evaluated(self, path, frame):
        return self.fcurves.evaluate(path, frame, getattr(self, path))


class Store:
    """bpy.data collection: iterates its items, unique names, remove()."""

    def __init__(self, factory):
        self._items, self._factory = {}, factory

    def __iter__(self):
        return iter(list(self._items.values()))

    def __len__(self):
        return len(self._items)

    def __getitem__(self, name):
        return self._items[name]

    def get(self, name, default=None):
        return self._items.get(name, default)

    def names(self):
        return sorted(self._items)

    def new(self, name, *args):
        unique, i = name, 0
        while unique in self._items:
            i += 1
            unique = "%s.%03d" % (name, i)
        self._items[unique] = self._factory(unique, *args)
        return self._items[unique]

    def remove(self, item):
        assert self._items.get(item.name) is item
        del self._items[item.name]
        item.removed = True


class Collection:
    def __init__(self, name):
        self.name = name
        self.objects = types.SimpleNamespace(link=self._link, items=[])

    def _link(self, obj):
        assert obj not in self.objects.items
        self.objects.items.append(obj)


class Untouchable:
    """Scene and other shared state: any access fails the test."""

    def __getattr__(self, name):
        raise AssertionError("unit 10 must not touch the scene: " + name)


def fake_bpy(modern=False):
    data = types.SimpleNamespace(materials=Store(ModernMaterial if modern else Material),
                                 curves=Store(Curve), meshes=Store(lambda name: None), objects=Store(Object))
    return types.SimpleNamespace(data=data)


def context(stage, bpy=None, exposure="absent"):
    ctx = dict(bpy=bpy or fake_bpy(), scene=Untouchable(), stage=stage, spec=SPEC,
               materials={name: object() for name in SPEC["materials"]},
               collection=Collection("10-drawing"), lots=list(SPEC["example_lots"]), root=ROOT)
    if exposure != "absent":
        ctx["exposure"] = exposure
    return ctx


def output_of(mat):
    outs = [n for n in mat.node_tree.nodes if n.bl_idname == "ShaderNodeOutputMaterial"]
    assert len(outs) == 1, len(outs)
    return outs[0]


# ---------------------------------------------------------------- projection helpers

def project(frame, p):
    """Pixel position from the top left at 1920x1080 and depth, as core.contract.project."""
    cx, cy, cz, shift = pose(frame)
    d = p[1] - cy
    s = SPEC["camera"]["lens"] / (d * SPEC["camera"]["sensor"])
    return (0.5 - shift + (p[0] - cx) * s) * W, (0.5 - (p[2] - cz) * s * W / H) * H, d


@functools.lru_cache(maxsize=None)
def post_bands(frame):
    bands = []
    for edge in SPEC["panes"]["edges"]:
        us = [project(frame, (edge + sx * hw, y, 1.0))[0] for hw, y0, y1 in POST_PROFILE for y in (y0, y1)
              for sx in (-1, 1)]
        bands.append((edge, min(us), max(us)))
    return tuple(bands)


def status(frame, p, state="drawing"):
    """'visible' in the pane of `state`, or why not: out of frame, behind a post, another pane."""
    u, v, d = project(frame, p)
    if d <= 0:
        return "behind camera"
    if not (0 <= u < W and 0 <= v < H):
        return "out of frame"
    for edge, lo, hi in post_bands(frame):
        if lo <= u <= hi:
            return "post %+.1f" % edge
    for name, (a, b) in spans(frame).items():
        if a * W <= u < b * W:
            return "visible" if name == state else "in " + name
    return "out of frame"


def phone_window(frame, viewport=(390, 844)):
    """Image-width fractions in a 16:9 cover crop: a copy of unit 11's cropPositionAt and
    fitFrame (round 4, branch e714232), written here independently of the module.
    object-position x: 0.43 at frame 1, smootherstep to the ornament's centre at 288."""
    w, h = viewport
    fh = max(w / (W / H), h)
    fw = fh * W / H
    hero = SPEC.get("continuity", {}).get("hero", {}).get("center", (3.40, 2.38, 1.34))
    end = (project(288, hero)[0] / W * fw - w / 2) / (fw - w)
    t = min(1.0, max(0.0, (frame - 1) / 287))
    p = 0.43 + (end - 0.43) * t * t * t * (t * (6 * t - 15) + 10)
    left = (w - fw) * p
    return -left / fw, (w - left) / fw


def in_phone(frame, p):
    lo, hi = phone_window(frame)
    return status(frame, p) == "visible" and lo <= project(frame, p)[0] / W <= hi


def pen_stop(module):
    """Last source frame at which the pen tip still moves, from the module's pure pen_position."""
    pos = {f: module.pen_position(SPEC, f) for f in range(1, SPEC["frames"] + 1)}
    return max(f for f in range(2, SPEC["frames"] + 1) if math.dist(pos[f], pos[f - 1]) > 1e-6), pos


def gesture_end(module, frames=8):
    """Where and how visibly a module's pen comes to rest: the stop frame, the final position and,
    for each of the last `frames` frames, the 16:9 state and whether the 390x844 crop shows it."""
    stop, pos = pen_stop(module)
    return stop, pos[stop], [(f, status(f, pos[f]), in_phone(f, pos[f])) for f in range(stop - frames, stop + 1)]


PLAN = U.plan(SPEC)
ROUTE = PLAN["route"]
GROUPS = PLAN["groups"]

REPORT_FRAMES = (60, 81, 95, 115, 136, 156)
PHONE_CSS = 844 / H  # CSS px per source px at 1920x1080 in a 390x844 cover crop
SAMPLES = 2000
# Site objects of unit 05, round 2 (its report and constants): the stone sample leaning 7°
# on the left wall and two sheets on bearers, as boxes (x, y, z ranges).
SITE_05 = {"sample": ((-6.0, -5.868), (4.60, 5.05), (0.0, 0.896)),
           "sheets": ((-5.83, -5.198), (4.277, 5.473), (0.0, 0.081))}
# The future slab as unit 06 builds it (round 4, read from its branch, not imported): the top
# from the free end to the 2 mm joint, the stone end from the floor, every edge rounded 4 mm.
SLAB_ARRIS = 0.004
STONE_END = 0.06


@functools.lru_cache(maxsize=None)
def route_samples(n=SAMPLES):
    """(s, point, radius) at the middle of n equal stretches of the walk."""
    cum, radii = ROUTE["cum"], ROUTE["radii"]
    out = []
    for i in range(n):
        s = ROUTE["length"] * (i + 0.5) / n
        j = min(max(k for k in range(len(cum)) if cum[k] <= s), len(cum) - 2)
        t = (s - cum[j]) / max(cum[j + 1] - cum[j], 1e-12)
        out.append((s, U.route_at(ROUTE, s)[0], radii[j] + (radii[j + 1] - radii[j]) * t))
    return tuple(out)


def width_px(frame, p, radius):
    return 2 * radius * FOCAL / project(frame, p)[2]


def walk_seen(frame):
    """Drawn share of the walk, share shown in 16:9 and in the 390x844 crop, and the line width
    range in px at 1920 and in CSS px in the crop, over what is shown."""
    drawn = U.progress(PLAN["samples"], frame)
    step = ROUTE["length"] / SAMPLES
    seen = phone = 0.0
    widths, css = [], []
    for s, p, r in route_samples():
        if s > drawn:
            break
        if status(frame, p) == "visible":
            seen += step
            widths.append(width_px(frame, p, r))
            if in_phone(frame, p):
                phone += step
                css.append(widths[-1] * PHONE_CSS)
    total = ROUTE["length"]
    return {"drawn": drawn / total, "seen": seen / total, "phone": phone / total,
            "px": (min(widths), max(widths)) if widths else None, "css": (min(css), max(css)) if css else None}


def built(stage="drawing", exposure=-1.05):
    ctx = context(stage, exposure=exposure)
    return {o["10_group"]: o for o in U.build(ctx)}


def snapshot(objects, frame):
    """Everything the drawing shows at a frame that can change: every keyed factor and flag."""
    return tuple((g, o.data.evaluated("bevel_factor_end", frame), o.evaluated("hide_render", frame))
                 for g, o in sorted(objects.items()))


def value_strokes():
    return [(line["char"], line["points"]) for line in GROUPS["value"]["splines"]]


def keyed(keys, frame):
    """Value of a key list [(integer frame, value)] at an integer frame, held before and after."""
    table = dict(keys)
    return table.get(frame, keys[0][1] if frame < keys[0][0] else keys[-1][1])


def value_written(frame):
    return keyed(GROUPS["value"]["keys"], frame) >= 1.0


def dimension_points():
    """Points of the dimension: its terminations on the floor and at the surface, and the value."""
    line = next(ln for ln in GROUPS["dimension"]["splines"] if ln["key"] == "dim/line")
    ends = [line["points"][-1], (line["points"][0][0], Y0, TOP)]
    return ends, [p for _, pts in value_strokes() for p in pts]


def dimension_readable(frame, phone=False):
    """The value is written and, with both terminations, wholly shown (and inside the crop)."""
    ends, value = dimension_points()
    check = in_phone if phone else (lambda f, p: status(f, p) == "visible")
    return value_written(frame) and all(check(frame, p) for p in ends + value)


def runs(frames):
    """Lengths of the runs of consecutive frames."""
    out, run = [], 0
    for a, b in zip(frames, frames[1:] + [None]):
        run += 1
        if b != a + 1:
            out.append(run)
            run = 0
    return out


def slab_corner(corner, normal_a, normal_b, r=SLAB_ARRIS):
    """Midpoint of the 4 mm round of a sharp slab corner between two faces with outward normals."""
    k = r * (1 - 1 / math.sqrt(2))
    return tuple(c - k * (na + nb) for c, na, nb in zip(corner, normal_a, normal_b))


def fillet_mid(point):
    """Middle point of the walk's fillet that rounds the corner `point`."""
    pts = ROUTE["points"]
    near = [p for p in pts if math.dist(p, point) < 0.006]
    return min(near, key=lambda p: abs(math.dist(p, point) - SLAB_ARRIS * (math.sqrt(2) - 1)))


# ---------------------------------------------------------------- material

class MaterialTests(unittest.TestCase):
    def test_stub_reproduces_round1_keyerror(self):
        """The round-1 routine kept the output node by identity; this stand-in fails it like Blender."""
        mat = fake_bpy().data.materials.new("probe")
        mat.use_nodes = True
        nodes = mat.node_tree.nodes
        out = next(n for n in nodes if n.bl_idname == "ShaderNodeOutputMaterial")
        for node in [n for n in nodes if n is not out]:
            nodes.remove(node)
        out = out or nodes.new("ShaderNodeOutputMaterial")
        with self.assertRaises(KeyError):
            out.inputs["Surface"]

    def test_materials_complete_with_fresh_wrappers(self):
        for modern in (False, True):
            ctx = context("drawing", fake_bpy(modern), exposure=-1.05)
            U.build(ctx)
            mats = ctx["bpy"].data.materials
            self.assertEqual(mats.names(), ["10_ink_w1", "10_ink_w2", "10_ink_w3"])
            for mat in mats:
                kinds = sorted(n.bl_idname for n in mat.node_tree.nodes)
                # Round 5: the pen is the curve's bevel factor, so no transparency gate is left.
                self.assertEqual(kinds, ["ShaderNodeAddShader", "ShaderNodeBsdfDiffuse", "ShaderNodeEmission",
                                         "ShaderNodeOutputMaterial"], mat.name)
                self.assertTrue(output_of(mat).inputs["Surface"].is_linked)
                self.assertEqual(mat.cycles.emission_sampling, "NONE")
                glow = next(n for n in mat.node_tree.nodes if n.bl_idname == "ShaderNodeEmission")
                r, g, b, _ = glow.inputs["Color"].default_value
                self.assertTrue(r >= g >= b and r - b >= 0.2 and b >= 0.5, "warm white")
                self.assertEqual(mat.get("10_role"), "ink-" + mat.name[-2:])

    def test_repeated_call_reuses_material_and_follows_exposure(self):
        bpy = fake_bpy()
        U.build(context("drawing", bpy))
        first = {m.name: m for m in bpy.data.materials}
        U.build(context("drawing", bpy, exposure=-1.05))
        self.assertEqual({m.name: m for m in bpy.data.materials}, first)
        for weight in U.TIER_PX:
            glow = next(n for n in first["10_ink_" + weight].node_tree.nodes if n.bl_idname == "ShaderNodeEmission")
            self.assertAlmostEqual(glow.inputs["Strength"].default_value, U.ink_strength(weight, -1.05))

    def test_failed_material_is_never_reused(self):
        bpy = fake_bpy()
        broken = {"armed": True}
        original = Nodes.new

        def flaky(self, kind):
            if kind == "ShaderNodeAddShader" and broken.pop("armed", False):
                raise RuntimeError("node type unavailable")
            return original(self, kind)

        Nodes.new = flaky
        try:
            with self.assertRaises(RuntimeError):
                U.ink_material(bpy, "w1", -1.05)
        finally:
            Nodes.new = original
        self.assertEqual(len(bpy.data.materials), 0, "half-built material removed")
        mat = U.ink_material(bpy, "w1", -1.05)
        self.assertEqual(mat.name, "10_ink_w1")
        self.assertTrue(output_of(mat).inputs["Surface"].is_linked)
        self.assertIs(U.ink_material(bpy, "w1", -1.05), mat)

    def test_exposure_balance(self):
        for exposure in (-2.45, -1.05, 0.0):
            for weight, k in U.INK_WEIGHT.items():
                strength = U.ink_strength(weight, exposure)
                self.assertAlmostEqual(strength, 5.5 * 2 ** (-2.45 - exposure) * k)
                self.assertAlmostEqual(strength * 2 ** exposure, 5.5 * 2 ** -2.45 * k)  # same radiance on screen
        self.assertAlmostEqual(U.ink_strength("w1", -1.05), 2.084, places=3)
        ink = U.INK_WEIGHT
        self.assertTrue(ink["w1"] > 2 * ink["w2"] and ink["w2"] > 1.5 * ink["w3"] > 0)
        for exposure, expected in (("absent", -2.45), (None, -2.45), (-1.05, -1.05)):
            ctx = context("drawing", exposure=exposure)
            U.build(ctx)
            glow = next(n for n in ctx["bpy"].data.materials["10_ink_w1"].node_tree.nodes
                        if n.bl_idname == "ShaderNodeEmission")
            self.assertAlmostEqual(glow.inputs["Strength"].default_value, U.ink_strength("w1", expected))


# ---------------------------------------------------------------- stage gate

class StageGate(unittest.TestCase):
    def test_other_stages_create_nothing(self):
        for stage in STATES:
            if stage == "drawing":
                continue
            ctx = context(stage)
            self.assertEqual(U.build(ctx), [])
            data = ctx["bpy"].data
            self.assertEqual((len(data.materials), len(data.curves), len(data.objects)), (0, 0, 0), stage)
            self.assertEqual(ctx["collection"].objects.items, [], stage)

    def test_drawing_objects_are_curves_in_metres(self):
        ctx = context("drawing", exposure=-1.05)
        before = dict(ctx["materials"])
        objects = U.build(ctx)
        data = ctx["bpy"].data
        self.assertEqual([o["10_group"] for o in objects], list(U.GROUPS))
        self.assertEqual(ctx["collection"].objects.items, objects)
        self.assertEqual(set(data.objects), set(objects))
        self.assertEqual(len(data.meshes), 0, "no meshes: lines and digits are curves")
        self.assertEqual(ctx["materials"], before)
        for obj in objects:
            curve, group = obj.data, obj["10_group"]
            self.assertTrue(obj.name.startswith("10_") and curve.name.startswith("10_"))
            self.assertEqual(curve.materials, [data.materials["10_ink_" + U.GROUP_INK[group]]])
            self.assertEqual((curve.dimensions, curve.use_fill_caps), ("3D", True))
            self.assertGreater(curve.bevel_depth, 0.0)
            plan = GROUPS[group]["splines"]
            self.assertEqual(len(curve.splines), len(plan))
            for spline, line in zip(curve.splines, plan):
                self.assertEqual([c[:3] for c in spline.points.co], [tuple(p) for p in line["points"]])
                widths = [r * curve.bevel_depth for r in spline.points.radius]
                for got, want in zip(widths, line["radii"]):
                    self.assertAlmostEqual(got, want, places=12)
            keyed = group in ("gesture", "dimension", "ticks", "value")
            self.assertEqual(bool(curve.fcurves.keys), keyed, group)
            if keyed:
                self.assertEqual(curve.bevel_factor_mapping_end, "SPLINE", "the pen runs along the length")
            self.assertTrue(obj.visible_camera and obj.visible_transmission)
            self.assertFalse(obj.visible_diffuse or obj.visible_glossy or obj.visible_shadow, "no shadow on concrete")

    def test_no_graphics_in_home_hold_and_closeup(self):
        """288 and the close-up 289...432 are home only; the drawing ends with its first pass."""
        closeup = SPEC.get("continuity", {}).get("closeup", {"stage": "home"})
        self.assertEqual(closeup["stage"], "home")
        for frame in (288, 289, 342, 343, 352, 432):
            ctx = context("home", exposure=-1.05)
            ctx["frame"] = frame  # whatever a caller passes, the module never reads a frame
            self.assertEqual(U.build(ctx), [])
            data = ctx["bpy"].data
            self.assertEqual((len(data.materials), len(data.curves), len(data.objects)), (0, 0, 0), frame)
        self.assertNotIn("drawing", spans(288))
        last = max(f for g in GROUPS.values() if g["keys"] for f, _ in g["keys"])
        self.assertLess(last, 140, "every key of the drawing lies inside its first pass")


# ---------------------------------------------------------------- the gesture

class Gesture(unittest.TestCase):
    def test_gesture_ends_in_view_at_the_main_junction(self):
        """Defect of round 4, reproduced: its pen came to rest on the free end (-3.5) at 109,
        behind post -2.4 for the whole stop (101-109), so the gesture ended out of sight. The
        walk now ends on the main junction, shown in 16:9 and in the 390x844 crop while it stops."""
        stop, final, frames = gesture_end(U)
        self.assertLess(math.dist(final, JUNCTION), 1e-6, final)
        for f, state, phone in frames:
            self.assertEqual(state, "visible", f)
            self.assertTrue(phone, f)

    def test_walk_is_an_euler_trail_from_the_floor(self):
        nodes, edges, end = U.island_graph(SPEC)
        walk = PLAN["choice"]["route"]["walk"]
        drawn = sorted(tuple(sorted((a, b))) for a, b, _ in walk)
        self.assertEqual(drawn, sorted(tuple(sorted((a, b))) for a, b, _ in edges), "each edge exactly once")
        self.assertEqual(PLAN["choice"]["doubled"], 0.0, "no return over a drawn edge")
        self.assertEqual(nodes[walk[0][0]][2], FLOOR, "starts on the floor")
        self.assertEqual(walk[-1][1], end)
        self.assertEqual(walk[0][0], "foot-back")
        self.assertEqual([k for _, _, k in walk][:2], ["foot", "rise"], "the floor line, then the end rises")

    def test_start_is_chosen_by_visibility(self):
        """The start appears where the camera shows it; the other floor node needs a return."""
        first = ROUTE["points"][0]
        t0 = PLAN["choice"]["t0"]
        self.assertEqual(status(math.ceil(t0), first), "visible")
        self.assertNotEqual(status(t0 - 2, first), "visible", "it appears as the post uncovers it")
        others = [row for row in PLAN["table"] if row["start"] != PLAN["choice"]["start"]]
        self.assertTrue(others and all(row["doubled"] > 1.0 for row in others))
        self.assertEqual(U.progress(PLAN["samples"], t0), 0.0)
        loops = [row for row in PLAN["table"] if row["doubled"] == 0.0]
        self.assertEqual(len(loops), 2, "both directions round the countertop")
        self.assertEqual(PLAN["choice"]["shown"] + PLAN["choice"]["phone"], max(r["shown"] + r["phone"] for r in loops))

    def test_start_moves_when_the_camera_cannot_show_it(self):
        """Hide the back foot from the camera: the walk starts on the front foot instead and pays
        for it with the one return the graph then needs (the foot line twice)."""
        back = U.island_graph(SPEC)[0]["foot-back"]

        class Blind(U.View):
            def margin(self, f, p, state=U.STAGE):
                if abs(p[0] - back[0]) < 1e-6 and abs(p[1] - back[1]) < 1e-6 and p[2] < 0.05:
                    return -math.inf
                return super().margin(f, p, state)
        plan = U._plan(SPEC, Blind(SPEC, contract))
        self.assertEqual(plan["choice"]["start"], "foot-front")
        self.assertAlmostEqual(plan["choice"]["doubled"], Y1 - Y0)
        self.assertLess(plan["choice"]["t0"], PLAN["choice"]["t0"])

    def test_pen_runs_by_length(self):
        keys = GROUPS["gesture"]["keys"]
        frames = [f for f, _ in keys]
        self.assertEqual(frames, list(range(frames[0], frames[-1] + 1)), "a key on every source frame")
        values = [v for _, v in keys]
        self.assertEqual(values[0], 0.0)
        self.assertEqual(values[-1], 1.0)
        self.assertTrue(all(a <= b for a, b in zip(values, values[1:])))
        for f, v in keys:  # the factor is the drawn share of the spline's length
            self.assertAlmostEqual(v * ROUTE["length"], U.progress(PLAN["samples"], f), places=9)
        length = sum(math.dist(a, b) for a, b in zip(ROUTE["points"], ROUTE["points"][1:]))
        self.assertAlmostEqual(length, ROUTE["length"], places=9)

    def test_shown_pen_keeps_its_pace(self):
        """Shown, the tip moves at the solved pace with no spike at a corner or out of a post."""
        pace = PLAN["choice"]["pace"]
        self.assertLess(pace, 100.0)
        samples = PLAN["samples"]
        for (fa, sa), (fb, sb) in zip(samples[::8], samples[8::8]):
            p, q = U.route_at(ROUTE, sb)[0], U.route_at(ROUTE, sa)[0]
            if status(fb, p) == "visible" and status(fb, q) == "visible":
                (ua, va, _), (ub, vb, _) = project(fb, q), project(fb, p)
                self.assertLess(math.hypot(ub - ua, vb - va) / (fb - fa), 1.15 * pace, fb)

    def test_speed_is_continuous_and_stops_smoothly(self):
        samples = PLAN["samples"]
        speed = [(b[1] - a[1]) / (b[0] - a[0]) for a, b in zip(samples, samples[1:])]
        jumps = [abs(b - a) for a, b in zip(speed, speed[1:])]
        self.assertLess(max(jumps), 0.02, "metres per frame between steps of 1/8 frame")
        self.assertLess(speed[0], 0.01)
        self.assertLess(speed[-1], 1e-3, "at rest on the junction")
        tail = speed[-int(U.STOP_FRAMES / U.STEP):]
        self.assertTrue(all(a >= b - 1e-9 for a, b in zip(tail, tail[1:])), "the stop only slows down")


# ---------------------------------------------------------------- source

class Source(unittest.TestCase):
    def test_module_source(self):
        tree = ast.parse((HERE / "build.py").read_text(encoding="utf8"))
        imports = {a.name for n in ast.walk(tree) if isinstance(n, ast.Import) for a in n.names}
        # Round 5 reads the camera of core.contract (importlib, os, sys) and caches plans (json).
        self.assertEqual(imports, {"importlib.util", "json", "math", "os", "sys", "zlib"})
        self.assertFalse(any(isinstance(n, ast.ImportFrom) for n in ast.walk(tree)))
        attrs = {n.attr for n in ast.walk(tree) if isinstance(n, ast.Attribute)}
        self.assertFalse(attrs & {"ops", "context", "scene", "world", "render", "view_settings", "frame_current"})
        compares = [n for n in ast.walk(tree) if isinstance(n, ast.Compare)]
        self.assertFalse(any(isinstance(op, (ast.Is, ast.IsNot)) and not (isinstance(n.comparators[0], ast.Constant))
                             for n in compares for op in n.ops), "no identity tests on bpy wrappers")


# ---------------------------------------------------------------- edge cases of the interface

class Interface(unittest.TestCase):
    def test_ctx_as_object_or_mapping(self):
        """The stage comes from ctx.stage or ctx["stage"], never from a frame number."""
        ns = types.SimpleNamespace(**context("drawing", exposure=-1.05))
        self.assertEqual([o["10_group"] for o in U.build(ns)], list(U.GROUPS))
        ns = types.SimpleNamespace(**context("finish"))
        self.assertEqual(U.build(ns), [])
        self.assertEqual(len(ns.bpy.data.objects), 0)

    def test_missing_inputs_build_nothing(self):
        for missing in ("stage", "bpy", "spec", "collection"):
            ctx = context("drawing")
            del ctx[missing]
            self.assertEqual(U.build(ctx), [], missing)
        self.assertEqual(U.build({}), [])
        ctx = context("drawing")
        U.build(ctx)  # absent exposure: the reference exposure
        glow = next(n for n in ctx["bpy"].data.materials["10_ink_w1"].node_tree.nodes if n.bl_idname == "ShaderNodeEmission")
        self.assertAlmostEqual(glow.inputs["Strength"].default_value, U.ink_strength("w1", U.EXPOSURE_REF))

    def test_camera_free_fallback(self):
        """Without core.contract the walk is the same graph walk with a timing that needs no camera."""
        plan = U._plan(SPEC, None)
        self.assertFalse(plan["camera"])
        self.assertEqual(plan["choice"]["doubled"], 0.0)
        self.assertEqual(plan["choice"]["start"], "foot-back", "still an Euler trail from the floor")
        self.assertEqual(plan["route"]["points"][0], ROUTE["points"][0])
        keys = plan["groups"]["gesture"]["keys"]
        self.assertEqual((keys[0][1], keys[-1][1]), (0.0, 1.0))
        self.assertEqual(plan["closed"], U.T_CLOSE)
        self.assertEqual(U._plan(SPEC, None)["groups"], plan["groups"], "deterministic")

    def test_camera_that_never_shows_the_floor(self):
        """A camera that shows no floor node in time leaves the camera-free timing, no exception."""
        class Blind(U.View):
            def margin(self, f, p, state=U.STAGE):
                return -math.inf if p[2] < 0.05 else super().margin(f, p, state)
        plan = U._plan(SPEC, Blind(SPEC, contract))
        self.assertFalse(plan["camera"])
        self.assertEqual(plan["groups"]["gesture"]["keys"][-1][1], 1.0)
        self.assertEqual(plan["closed"], U.T_CLOSE)

    def test_old_spec_draws_the_same(self):
        old = {k: v for k, v in SPEC.items() if k != "continuity"}
        new = copy.deepcopy(old)
        new["continuity"] = copy.deepcopy(SPEC.get("continuity", U.CONTINUITY))
        self.assertEqual(U.drawing(old), U.drawing(new))
        self.assertEqual(U.drawing(old), U.drawing(SPEC))

    def test_numbers_follow_continuity(self):
        spec = copy.deepcopy(SPEC)
        spec["continuity"] = copy.deepcopy(C)
        spec["continuity"]["island"]["top_z"] = 0.95
        spec["continuity"]["island"]["x"] = [-3.40, -0.90]
        plan = U.plan(spec)
        self.assertEqual(plan["groups"]["value"]["text"], "950")
        pts = plan["route"]["points"]
        self.assertAlmostEqual(max(p[2] for p in pts), 0.95)
        self.assertAlmostEqual(min(p[0] for p in pts), -3.40)
        self.assertEqual(GROUPS["value"]["text"], "%d" % round((TOP - FLOOR) * 1000))

    def test_deterministic_and_stable_ids(self):
        self.assertEqual(U._plan(SPEC, U.View(SPEC, contract))["groups"], GROUPS)
        objects = built()
        for group, obj in objects.items():
            self.assertEqual(obj["10_splines"], [U.stable_id(line["key"]) for line in GROUPS[group]["splines"]])
            self.assertEqual(len(set(obj["10_splines"])), len(obj["10_splines"]), group)


# ---------------------------------------------------------------- the frame: image, posts, crop

class Frame(unittest.TestCase):
    def test_projection_matches_contract(self):
        if not hasattr(contract, "project"):
            self.skipTest("round-1 contract without project()")
        for f in (1, 81, 115, 144, 288):
            for p in ((-3.5, 3.0, 0.92), (2.38, 4.4, 0.7), (0.0, 5.6, 2.84)):
                u, v = contract.project(f, p)
                pu, pv, _ = project(f, p)
                self.assertAlmostEqual(pu, u * W, places=6)
                self.assertAlmostEqual(pv, v * H, places=6)

    def test_clear_of_the_window_frame(self):
        """No curve reaches the facade frame (posts, glass, sill) or leaves the room."""
        room, back = SPEC["room"], POST_PROFILE[-1][2]
        for group, part in GROUPS.items():
            for line in part["splines"]:
                for p, r in zip(line["points"], line["radii"]):
                    self.assertGreater(p[1] - r, back + 1.0, (group, line["key"]))
                    for i, k in enumerate("xyz"):
                        self.assertTrue(room[k][0] + 0.001 <= p[i] - r and p[i] + r <= room[k][1] - 0.001,
                                        (group, line["key"], p))

    def test_posts_hide_exactly_what_they_cover(self):
        """Where a post crosses the walk, the drawing is hidden there and nowhere else: every
        drawn sample the module calls hidden is behind a post, in another pane or out of frame."""
        view = U.View(SPEC, contract)
        crossed = 0
        for f in range(72, 168):
            drawn = U.progress(PLAN["samples"], f)
            for s, p, _ in route_samples(400):
                if s > drawn:
                    break
                st = status(f, p)
                crossed += st.startswith("post")
                if st == "visible":
                    self.assertGreaterEqual(view.margin(f, p), -1e-6, (f, s))
                else:
                    self.assertLess(view.margin(f, p), 1e-6, (f, s, st))
        self.assertGreater(crossed, 50, "posts -2.4 and 0 both pass over the walk")

    def test_value_and_junction_never_cut_by_the_image_frame(self):
        ends, value = dimension_points()
        for f in (f for f in range(1, SPEC["frames"] + 1) if "drawing" in spans(f)):
            inside = [0 <= project(f, p)[0] < W and 0 <= project(f, p)[1] < H for p in value]
            self.assertTrue(all(inside) or not any(inside), f)
        for f in range(int(PLAN["closed"]), 151):
            u, v, _ = project(f, JUNCTION)
            self.assertTrue(40 < u < W - 40 and 40 < v < H - 40, f)

    def test_start_point_inside_the_frame_bottom(self):
        """The barely visible point lies on the floor, above the bottom edge of the frame."""
        p, t0 = ROUTE["points"][0], PLAN["choice"]["t0"]
        self.assertTrue(0 < p[2] - FLOOR <= U.OFFSET[1] + 1e-12)
        for f in range(math.ceil(t0), math.ceil(t0) + 10):
            self.assertLess(project(f, p)[1], H - 60, f)

    def test_crop_model_matches_the_player_formula(self):
        """The module's crop and the test's independent copy of unit 11's formula agree."""
        view = U.View(SPEC, contract)
        for f in (1, 60, 81, 95, 115, 136, 156, 288):
            for a, b in zip(view.crop(f), phone_window(f)):
                self.assertAlmostEqual(a, b, places=9)
        self.assertAlmostEqual(view.crop(1)[0] / (1 - 390 / (844 * 16 / 9)), 0.43, places=9)


# ---------------------------------------------------------------- disappearance behind post 0

class Disappearance(unittest.TestCase):
    def test_layer_leaves_behind_post_0_without_fading(self):
        objects = built()
        closed = math.ceil(PLAN["closed"])
        last = max(f for g in GROUPS.values() if g["keys"] for f, _ in g["keys"])
        for f in range(last, 200):
            for g, factor, hidden in snapshot(objects, f):
                self.assertEqual((factor, hidden), (1.0, False), (g, f))
        shares = [walk_seen(f)["seen"] for f in range(closed, 168)]
        self.assertTrue(all(b <= a + 1e-9 for a, b in zip(shares, shares[1:])), "nothing comes back")
        self.assertAlmostEqual(shares[0], 1.0, places=9)
        self.assertLess(shares[-1], 0.2)
        for f in range(closed, 168):
            for s, p, _ in route_samples(300):
                st = status(f, p)
                self.assertTrue(st == "visible" or st.startswith(("post", "in ", "out")), (f, st))

    def test_drawn_edge_continues_into_the_stone_across_post_0(self):
        """Left of post 0 the drawn front edge, right of it the stone of finish: one screen line."""
        front = [p for s, p, _ in route_samples() if abs(p[1] - Y0) < 1e-9 and abs(p[2] - TOP) < 1e-9]
        stone = [(X1 + (X0 - X1) * i / 200, Y0, TOP) for i in range(201)]
        seam = []
        for f in range(140, 170):
            drawn = [p for p in front if status(f, p) == "visible"]
            real = [p for p in stone if status(f, p, "finish") == "visible"]
            if drawn and real:
                seam.append(f)
                (ua, va, _), (ub, vb, _) = project(f, stone[0]), project(f, stone[-1])
                n = math.hypot(vb - va, ub - ua)
                for p in drawn + real:
                    u, v, _ = project(f, p)
                    self.assertLess(abs((u - ua) * (vb - va) - (v - va) * (ub - ua)) / n, 0.01, (f, p))
        self.assertTrue(seam and seam[0] >= 150, seam)


# ---------------------------------------------------------------- the future slab

class Slab(unittest.TestCase):
    CORNERS = {  # sharp corner, outward normals of its two faces, frames that show it
        "junction (stone end meets front edge)": ((X1, Y0, TOP), (1, 0, 0), (0, 0, 1)),
        "free end, front": ((X0, Y0, TOP), (-1, 0, 0), (0, -1, 0)),
        "free end, back": ((X0, Y1, TOP), (-1, 0, 0), (0, 1, 0)),
        "stone end, back": ((X1, Y1, TOP), (1, 0, 0), (0, 1, 0)),
    }

    def test_corners_lie_on_the_rounded_slab(self):
        """Each rounded corner of the walk is the 4 mm round of the slab corner it draws."""
        for name, (corner, na, nb) in self.CORNERS.items():
            if name.startswith("junction"):
                na, nb = (1, 0, 0), (0, -1, 0)  # in plan, the side edge meets the front edge
                mid_plan = slab_corner(corner, na, nb)
                na, nb = (1, 0, 0), (0, 0, 1)  # in the front plane, the stone end meets the top
                mid_front = slab_corner(corner, na, nb)
                got = min(math.dist(fillet_mid(corner), m) for m in (mid_plan, mid_front))
            else:
                got = math.dist(fillet_mid(corner), slab_corner(corner, na, nb))
            self.assertLess(got, 1e-9, name)
        end = ROUTE["points"][-1]
        self.assertEqual(end, JUNCTION, "the walk stops on the corner itself")

    def test_corner_error_in_pixels(self):
        """Against the sharp corners of continuity: no more than the 4 mm round puts between them
        (1.66 mm, about 0.6 px), the floor corner off by the 6 mm lift and the round only."""
        for f in REPORT_FRAMES + (105, 110, 120, 129, 145, 150):
            for name, (c, na, nb) in self.CORNERS.items():
                if status(f, c) != "visible":
                    continue
                (u, v, _), (du, dv, _) = project(f, c), project(f, fillet_mid(c))  # the junction: front plane
                su, sv, _ = project(f, slab_corner(c, na, nb))
                bound = math.hypot(u - su, v - sv)  # what the 4 mm round of the slab itself moves
                self.assertLessEqual(math.hypot(u - du, v - dv), bound + 1e-6, (f, name))
                self.assertLess(bound, 0.7, (f, name))
            foot = (X1, Y0, FLOOR)
            if status(f, foot) == "visible":
                drawn = min(ROUTE["points"], key=lambda p: math.dist(p, foot))
                (u, v, d), (du, dv, _) = project(f, foot), project(f, drawn)
                allowed = (ROUTE["points"][0][2] - FLOOR + SLAB_ARRIS) * FOCAL / d  # the lift and the round
                self.assertLess(math.hypot(u - du, v - dv), allowed, f)

    def test_edges_run_along_the_slab_edges(self):
        """Screen direction of every straight stretch of the walk against the slab edge it draws."""
        edges = {"front": ((X1, Y0, TOP), (X0, Y0, TOP)), "back": ((X0, Y1, TOP), (X1, Y1, TOP)),
                 "free-end": ((X0, Y0, TOP), (X0, Y1, TOP)), "side": ((X1, Y1, TOP), (X1, Y0, TOP)),
                 "rise": ((X1, Y0, FLOOR), (X1, Y0, TOP))}
        pts = ROUTE["points"]
        for f in (95, 115, 136):
            for name, (a, b) in edges.items():
                stretch = [p for p in pts if _on_segment(p, a, b)]
                if len(stretch) < 2:
                    continue
                (ua, va, _), (ub, vb, _) = project(f, a), project(f, b)
                (pa, qa, _), (pb, qb, _) = project(f, stretch[0]), project(f, stretch[-1])
                angle = math.degrees(abs(math.atan2(vb - va, ub - ua) - math.atan2(qb - qa, pb - pa)))
                self.assertLess(min(angle, abs(angle - 360)), 0.01, (f, name))

    def test_floor_line_on_the_real_floor(self):
        floor_pts = [p for p in ROUTE["points"] if p[2] < 0.05]
        self.assertTrue(floor_pts)
        for p in floor_pts:
            if abs(p[1] - Y0) > 0.01:  # the straight foot line, away from its round
                self.assertAlmostEqual(p[0], X1)
                self.assertTrue(U.OFFSET[0] <= p[2] - FLOOR <= U.OFFSET[1] + 1e-12)
        r = [rr for p, rr, lying in zip(ROUTE["points"], ROUTE["radii"], ROUTE["lying"]) if lying]
        self.assertTrue(r and max(r) <= U.R_LYING + 1e-12, "3-6 mm off the floor, 1.5 mm clear")


def _on_segment(p, a, b, tol=1e-7):
    ab = [b[i] - a[i] for i in range(3)]
    t = sum((p[i] - a[i]) * ab[i] for i in range(3)) / sum(x * x for x in ab)
    return 0.01 < t < 0.99 and math.dist(p, [a[i] + ab[i] * t for i in range(3)]) < tol


# ---------------------------------------------------------------- the one dimension

class Dimension(unittest.TestCase):
    def test_value_measures_the_rise_in_millimetres(self):
        self.assertEqual(GROUPS["value"]["text"], "%d" % round((TOP - FLOOR) * 1000))
        self.assertEqual(GROUPS["value"]["text"], "920")
        self.assertEqual({line["key"].split("/")[1] for line in GROUPS["value"]["splines"]}, {"920"}, "one value")
        self.assertTrue(set(U.GLYPHS) <= set("0123456789"), "digits only, no font, no text")
        ends, _ = dimension_points()
        self.assertAlmostEqual(ends[1][2] - FLOOR, TOP - FLOOR)
        self.assertTrue(0 < ends[0][2] - FLOOR <= U.OFFSET[1])

    def test_digits_read_upward_and_are_not_mirrored(self):
        """GOST 2.307 for a vertical dimension line: the value left of the line, reading upward."""
        strokes = value_strokes()
        line_x = next(ln for ln in GROUPS["dimension"]["splines"] if ln["key"] == "dim/line")["points"][0][0]
        self.assertTrue(all(p[0] < line_x and abs(p[1] - Y0) < 1e-12 for _, pts in strokes for p in pts))
        centres = {}
        for ch, pts in strokes:
            centres.setdefault(ch, []).extend(pts)
        order = sorted(centres, key=lambda ch: sum(p[2] for p in centres[ch]) / len(centres[ch]))
        self.assertEqual("".join(order), "920", "first digit lowest")
        base = (line_x - U.LABEL_GAP, Y0, 0.5 * (FLOOR + TOP))
        for f in (115, 120, 129, 136, 145):
            (u0, v0, _), (u1, v1, _), (u2, v2, _) = (project(f, base), project(f, (base[0], Y0, base[2] + 0.1)),
                                                     project(f, (base[0] - 0.1, Y0, base[2])))
            reading, up = (u1 - u0, v1 - v0), (u2 - u0, v2 - v0)
            self.assertLess(reading[1], 0, "reads upward")
            self.assertLess(up[0], 0, "glyph tops to the left")
            self.assertLess(reading[0] * up[1] - reading[1] * up[0], 0, "not mirrored")
            self.assertGreater(Y0 - pose(f)[1], 0, "the text faces the camera")

    def test_stroke_size(self):
        """Digits: GOST type B stroke, cap height 28 px and stroke 3 px at 1920 (14 and 1.5 at
        960), 2.3 CSS px in the 390x844 crop. Lines of the walk 2.5-3.5 px, nothing under 1.5 px."""
        r_text = GROUPS["value"]["splines"][0]["radii"][0]
        self.assertGreaterEqual(2 * r_text, U.TEXT_STROKE * U.TEXT_H - 1e-12)
        _, value = dimension_points()
        for f in range(116, 141):
            z0, z1 = min(p[0] for p in value), max(p[0] for p in value)  # glyph height runs along -x
            depth = project(f, value[0])[2]
            cap = (z1 - z0) * FOCAL / depth
            self.assertGreaterEqual(cap, 28.0, f)
            self.assertGreaterEqual(2 * r_text * FOCAL / depth, 3.0, f)
            self.assertGreaterEqual(2 * r_text * FOCAL / depth * PHONE_CSS, 2.3, f)
        for f in (81, 95, 115, 136):
            px = walk_seen(f)["px"]
            self.assertTrue(px and 2.5 <= px[0] and px[1] <= 3.5, (f, px))
        for group, part in GROUPS.items():
            for line in part["splines"]:
                for p, r in zip(line["points"][::4], line["radii"][::4]):
                    if any(status(f, p) == "visible" for f in (81, 115, 136)):
                        worst = min(width_px(f, p, r) for f in (81, 115, 136))
                        self.assertGreaterEqual(worst, 1.5, (group, line["key"]))

    def test_readable_in_both_formats_after_the_walk(self):
        """Value and both terminations: 16:9 at least 30 frames, the 390x844 crop at least 20."""
        wide = [f for f in range(100, 200) if dimension_readable(f)]
        tall = [f for f in range(100, 200) if dimension_readable(f, phone=True)]
        self.assertGreaterEqual(max(runs(wide)), 30, wide)
        self.assertGreaterEqual(max(runs(tall)), 20, tall)
        self.assertEqual(tall[0], wide[0], "the crop shows it as soon as it is written")
        self.assertLessEqual(wide[0], 112)

    def test_dimension_clear_of_the_context_lines(self):
        """While the dimension can be read, no sofa or table line comes within 6 px of its
        line or its value on screen (right of the stone end the sofa's left end did on 110-118)."""
        ends, value = dimension_points()
        line = next(ln for ln in GROUPS["dimension"]["splines"] if ln["key"] == "dim/line")["points"]
        ours = value + line
        context = [p for ln in GROUPS["furniture"]["splines"] for a, b in zip(ln["points"], ln["points"][1:])
                   for p in (a, b, tuple((a[k] + b[k]) / 2 for k in range(3)))]
        for f in [f for f in range(100, 200) if dimension_readable(f)]:
            us = [project(f, p) for p in ours]
            box = (min(u for u, _, _ in us) - 6, max(u for u, _, _ in us) + 6,
                   min(v for _, v, _ in us) - 6, max(v for _, v, _ in us) + 6)
            for p in context:
                if status(f, p) != "visible":
                    continue
                u, v, _ = project(f, p)
                self.assertFalse(box[0] <= u <= box[1] and box[2] <= v <= box[3], (f, p))

    def test_round4_dimension_could_not_be_checked_on_a_phone(self):
        """Why this dimension: the round-4 length 2600 never shows its free end in the crop, and in
        16:9 both its ends only on 110-120. The height beside the junction shows both all along."""
        free_end = (X0, Y0, 0.70)
        self.assertFalse(any(in_phone(f, free_end) for f in range(1, 289)))
        both = [f for f in range(1, 289) if status(f, free_end) == "visible" and status(f, (X1, Y0, 0.70)) == "visible"]
        self.assertLess(len(both), 15)


# ---------------------------------------------------------------- time: replay, reverse, repeat

class Time(unittest.TestCase):
    def test_state_115_83_129_115(self):
        objects = built()
        first = snapshot(objects, 115)
        middle = snapshot(objects, 83)
        late = snapshot(objects, 129)
        again = snapshot(objects, 115)
        self.assertEqual(first, again)
        self.assertNotEqual(first, middle)
        self.assertEqual(first, late, "nothing moves after the value is written")
        self.assertEqual(U.pen_position(SPEC, 115), JUNCTION)
        self.assertNotEqual(U.pen_position(SPEC, 83), JUNCTION)

    def test_reverse_and_repeated_frames(self):
        objects = built()
        forward = [snapshot(objects, f) for f in range(55, 170)]
        backward = [snapshot(objects, f) for f in range(169, 54, -1)][::-1]
        self.assertEqual(forward, backward)
        for f in (60, 81, 95, 110, 115):
            self.assertEqual(snapshot(objects, f), snapshot(objects, f))
            self.assertEqual(U.pen_position(SPEC, f), U.pen_position(SPEC, f))
        for g, o in objects.items():
            if g in ("gesture", "dimension", "ticks", "value"):
                values = [o.data.evaluated("bevel_factor_end", f) for f in range(1, 289)]
                self.assertTrue(all(a <= b + 1e-12 for a, b in zip(values, values[1:])), g)

    def test_keys_are_the_plan_at_every_frame(self):
        objects = built()
        gesture = objects["gesture"]
        for f in range(60, 120):
            want = U.progress(PLAN["samples"], f) / ROUTE["length"]
            self.assertAlmostEqual(gesture.data.evaluated("bevel_factor_end", f), want, places=12)
            self.assertEqual(gesture.evaluated("hide_render", f), want <= 0.0)

    def test_a_significant_fragment_reads_during_the_pass(self):
        """At least a third of the contour, with the junction, shown for 30 frames in 16:9 and
        for 20 frames in the 390x844 crop, at no less than 2.5 px (2 CSS px)."""
        wide, tall = [], []
        for f in range(100, 170):
            seen = walk_seen(f)
            ok_j = status(f, JUNCTION) == "visible"
            if seen["seen"] >= 1 / 3 and ok_j and seen["px"][0] >= 2.5:
                wide.append(f)
            if seen["phone"] >= 1 / 3 and in_phone(f, JUNCTION) and seen["css"][0] >= 1.9:
                tall.append(f)
        self.assertGreaterEqual(max(runs(wide)), 30, wide)
        self.assertGreaterEqual(max(runs(tall)), 20, tall)


# ---------------------------------------------------------------- context lines (kept from rounds 1-4)

class Context(unittest.TestCase):
    def test_sofa_and_table_bound_to_continuity(self):
        sofa, table = C["sofa"], C["table"]
        lines = GROUPS["furniture"]["splines"]
        pts = [p for line in lines if line["key"].startswith("sofa/") for p in line["points"]]
        self.assertEqual((min(p[0] for p in pts), max(p[0] for p in pts)), tuple(sofa["x"]))
        self.assertEqual((min(p[1] for p in pts), max(p[1] for p in pts)), tuple(sofa["y"]))
        self.assertEqual(max(p[2] for p in pts), sofa["back_z"])
        seat = next(line for line in lines if line["key"] == "sofa/seat")
        self.assertEqual({p[2] for p in seat["points"]}, {sofa["seat_z"]})
        top = next(line for line in lines if line["key"] == "table/top")
        (cx, cy), (w, d) = table["center_xy"], table["size_xy"]
        self.assertAlmostEqual(max(p[0] for p in top["points"]) - min(p[0] for p in top["points"]), w)
        self.assertAlmostEqual(max(p[1] for p in top["points"]) - min(p[1] for p in top["points"]), d)
        self.assertTrue(top["closed"])

    def test_inside_room_and_offsets(self):
        room = SPEC["room"]
        for group, part in GROUPS.items():
            for line in part["splines"]:
                for p, r, lying in zip(line["points"], line["radii"], line["lying"]):
                    if not lying:
                        continue
                    gap = min(min(p[i] - room[k][0], room[k][1] - p[i]) for i, k in enumerate("xyz"))
                    self.assertTrue(0.003 - 1e-9 <= gap <= 0.006 + 1e-9, (group, line["key"], gap))
                    self.assertGreaterEqual(gap - r, 0.0015 - 1e-9, (group, line["key"]))

    def test_pen_hierarchy(self):
        for group, part in GROUPS.items():
            tier = U.GROUP_PEN[group]
            for line in part["splines"]:
                p = max(line["points"], key=lambda q: q[1])
                r = max(line["radii"])
                want = U.TIER_PX[tier] * (U.R_LYING / U.pen_radius(SPEC, tier, p) if any(line["lying"]) else 1.0)
                got = 2 * r * FOCAL / (p[1] - SPEC["camera"]["y"])
                self.assertGreaterEqual(got, min(want, U.TIER_PX[tier]) - 1e-6, (group, line["key"]))
        self.assertTrue(U.TIER_PX["w1"] > U.TIER_PX["w2"] > U.TIER_PX["w3"] >= 1.5)
        self.assertTrue(U.INK_WEIGHT["w1"] > U.INK_WEIGHT["w2"] > U.INK_WEIGHT["w3"])

    def test_dashes_and_gaps_readable(self):
        dashes = {}
        for line in GROUPS["axes"]["splines"] + GROUPS["services"]["splines"]:
            dashes.setdefault(line["key"].rsplit("/", 1)[0], []).append(line["points"])
        worst = (math.inf, None)
        for base, pieces in dashes.items():
            pairs = [(p[0], p[-1]) for p in pieces] + [(a[-1], b[0]) for a, b in zip(pieces, pieces[1:])]
            for f in range(21, 168, 3):
                for a, b in pairs:
                    if status(f, a) == "visible" and status(f, b) == "visible":
                        (ua, va, _), (ub, vb, _) = project(f, a), project(f, b)
                        worst = min(worst, (math.hypot(ua - ub, va - vb), base, f))
        self.assertGreaterEqual(worst[0], 3.0, worst)

    def test_niche_line_seen_under_soffit(self):
        soffit, lip = C["soffit_z"], C["cove_start_y"]

        def height_at_lip(f, p):
            cx, cy, cz, _ = pose(f)
            return cz + (p[2] - cz) * (lip - cy) / (p[1] - cy)
        margin = min(soffit - height_at_lip(f, p) - ln["radii"][0] for f in range(1, 289)
                     for ln in GROUPS["services"]["splines"] for p in ln["points"])
        self.assertGreater(margin, 0.02)

    def test_lines_clear_of_05_site(self):
        for group, part in GROUPS.items():
            for line in part["splines"]:
                for a, b in zip(line["points"], line["points"][1:]):
                    for i in range(21):
                        p = [a[k] + (b[k] - a[k]) * i / 20 for k in range(3)]
                        for name, box in SITE_05.items():
                            self.assertFalse(all(lo - 0.05 <= p[k] <= hi + 0.05 for k, (lo, hi) in enumerate(box)),
                                             (group, line["key"], name))

    def test_no_point_behind_or_near_clip(self):
        pts = [p for part in GROUPS.values() for line in part["splines"] for p in line["points"]]
        self.assertGreater(min(p[1] - pose(f)[1] for p in pts for f in range(1, 289, 7)), 1.0)

    def test_every_group_reaches_the_drawing_pane(self):
        for group, part in GROUPS.items():
            pts = [p for line in part["splines"] for p in line["points"][:: max(1, len(line["points"]) // 6)]]
            seen = {f for f in range(21, 168, 3) for p in pts if status(f, p) == "visible"}
            self.assertGreaterEqual(len(seen), 8, group)

    def test_budget(self):
        """Blender evaluates each poly point into a ring of the bevel profile: bounded here."""
        sides = 4 * (U.BEVEL_RESOLUTION + 1)
        verts = sum(len(line["points"]) * sides for part in GROUPS.values() for line in part["splines"])
        self.assertLess(verts, 12000)


# ---------------------------------------------------------------- report

def linear_window(frame, viewport=(390, 844)):
    """Estimate, not the player: object-position x linear from 43 % at 1 to 58.8 % at 288."""
    w, h = viewport
    fw = max(w / (W / H), h) * W / H
    p = 0.43 + (0.588 - 0.43) * (frame - 1) / 287
    left = (w - fw) * p
    return -left / fw, (w - left) / fw


def pen_metrics(module, crop=phone_window):
    """Run of a module's pen through its pure pen_position: frames drawn, shown, in the crop,
    behind a post; fastest shown tip against the scene; where and how visibly it comes to rest."""
    stop, pos = pen_stop(module)
    first = min(f for f in range(2, stop + 1) if math.dist(pos[f], pos[f - 1]) > 1e-6) - 1
    shown = phone = hidden = 0
    peak = 0.0
    for f in range(first + 1, stop + 1):
        st = status(f, pos[f])
        lo, hi = crop(f)
        shown += st == "visible"
        hidden += st.startswith("post")
        phone += st == "visible" and lo <= project(f, pos[f])[0] / W <= hi
        if st == "visible":
            a, b = project(f, pos[f - 1]), project(f, pos[f])
            peak = max(peak, math.hypot(a[0] - b[0], a[1] - b[1]))
    n = stop - first
    end = [status(f, pos[f]) for f in range(stop - 8, stop + 1)]
    return {"first": first, "stop": stop, "frames": n, "shown": shown, "phone": phone, "post": hidden,
            "peak": peak, "final": pos[stop], "end shown": sum(s == "visible" for s in end)}


def report(compare=None):
    """Evidence for the local render: the walk, the pen in time, the six frames, both formats."""
    print("unit 10, round 5: projections of the contract camera at 1920x1080 and in a 390x844 cover")
    print("crop; numbers are computed, not measured on rendered pixels.\n")
    print("graph walk candidates (start, edges, doubled m, first frame, pace px/f, closing frame,")
    print("share of the run shown in 16:9 / in the crop, fastest shown tip px/f):")
    for row in PLAN["table"]:
        mark = "->" if row is PLAN["choice"] else "  "
        print(f" {mark} {row['start']:10s} {'-'.join(row['walk']):38s} {row['doubled']:4.2f} m  t0 {row['t0']:7.3f}"
              f"  pace {row['pace']:6.1f}  close {row['samples'][-1][0]:6.2f}  shown {row['shown']:5.1%}"
              f" / {row['phone']:5.1%}  peak {row['peak_px']:5.1f}")
    frames = [f for f in range(1, SPEC["frames"] + 1) if "drawing" in spans(f)]
    print(f"\ndrawing pane frames {frames[0]}-{frames[-1]}; keyed frames:"
          + ", ".join(f" {g} {part['keys'][0][0]}-{part['keys'][-1][0]}" for g, part in GROUPS.items() if part["keys"]))
    bounds, tight = [W, H, 0, 0], [None] * 4
    for f in frames:
        drawn = U.progress(PLAN["samples"], f)
        uv = [project(f, p) for s, p, _ in route_samples(500) if s <= drawn and status(f, p) == "visible"]
        if not uv:
            continue
        edge = (min(u for u, _, _ in uv), min(v for _, v, _ in uv), max(u for u, _, _ in uv), max(v for _, v, _ in uv))
        for i, better in enumerate((edge[0] < bounds[0], edge[1] < bounds[1], edge[2] > bounds[2], edge[3] > bounds[3])):
            if better:
                bounds[i], tight[i] = edge[i], f
    print(f"shown walk, bounds L/T/R/B px @1920 {[round(x) for x in bounds]}, tightest frames {tight}")
    corners = ROUTE["corners"]
    passes = []
    for c in corners:
        f = next((ff for ff, s in PLAN["samples"] if s >= c - 1e-9), PLAN["samples"][-1][0])
        passes.append(f)
    names = ROUTE["names"]
    print("\npen passes the nodes: " + ", ".join(f"{n} {f:.2f}" for n, f in zip(names, passes)))
    m = pen_metrics(U)
    print(f"pen frames {m['first']}-{m['stop']}: shown in 16:9 {m['shown']}/{m['frames']}, in the crop {m['phone']},"
          f" behind a post {m['post']}; fastest shown tip {m['peak']:.1f} px/frame; rests on"
          f" {tuple(round(c, 3) for c in m['final'])}, shown on {m['end shown']}/9 frames of the stop")
    speed = [(b[1] - a[1]) / (b[0] - a[0]) for a, b in zip(PLAN["samples"], PLAN["samples"][1:])]
    jumps = max(abs(b - a) for a, b in zip(speed, speed[1:]))
    print(f"speed along the length: max {max(speed):.3f} m/frame, largest change between 1/8-frame steps"
          f" {jumps:.4f} m/frame, final {speed[-1]:.2e} m/frame")
    print("\nthe six frames: drawn share of the walk; 16:9 shown share and line width px @1920 (/2 @960);")
    print("390x844 cover from positionX .43 (player formula copy): crop window, shown share, CSS px;")
    print("the linear crop estimate for comparison; the dimension")
    for f in REPORT_FRAMES:
        seen = walk_seen(f)
        lo, hi = phone_window(f)
        llo, lhi = linear_window(f)
        lin = sum(1 for s, p, _ in route_samples() if s <= U.progress(PLAN["samples"], f) and status(f, p) == "visible"
                  and llo <= project(f, p)[0] / W <= lhi) / SAMPLES
        px = "-" if seen["px"] is None else f"{seen['px'][0]:.2f}-{seen['px'][1]:.2f}"
        css = "-" if seen["css"] is None else f"{seen['css'][0]:.2f}-{seen['css'][1]:.2f}"
        dim = ("written" if value_written(f) else ("writing" if keyed(GROUPS["value"]["keys"], f) > 0 else "-"))
        print(f"  {f:3d}: drawn {seen['drawn']:6.1%} | 16:9 {seen['seen']:6.1%} {px:9s} px | crop x {lo:.3f}-{hi:.3f}"
              f" {seen['phone']:6.1%} {css:9s} css | linear {lin:6.1%} | 920 {dim}, readable 16:9"
              f" {'yes' if dimension_readable(f) else 'no'}, crop {'yes' if dimension_readable(f, True) else 'no'}")
    wide = [f for f in range(100, 200) if dimension_readable(f)]
    tall = [f for f in range(100, 200) if dimension_readable(f, phone=True)]
    print(f"\ndimension 920 (value and both terminations): 16:9 frames {wide[0]}-{wide[-1]} ({len(wide)}),"
          f" crop {tall[0]}-{tall[-1]} ({len(tall)})")
    frag_w, frag_t = [], []
    for f in range(100, 170):
        seen = walk_seen(f)
        if seen["seen"] >= 1 / 3 and status(f, JUNCTION) == "visible":
            frag_w.append(f)
        if seen["phone"] >= 1 / 3 and in_phone(f, JUNCTION):
            frag_t.append(f)
    print(f"a third of the contour with the junction: 16:9 frames {frag_w[0]}-{frag_w[-1]} ({len(frag_w)}),"
          f" crop {frag_t[0]}-{frag_t[-1]} ({len(frag_t)})")
    print("\ncorners against the sharp corners of continuity / the 4 mm round of the 06 slab, px @1920:")
    for f in (81, 95, 115, 136):
        row = []
        for name, (c, na, nb) in Slab.CORNERS.items():
            if status(f, c) != "visible":
                row.append(f"{name.split(' (')[0]} -")
                continue
            (u, v, _), (du, dv, _) = project(f, c), project(f, fillet_mid(c))
            su, sv, _ = project(f, slab_corner(c, na, nb))
            row.append(f"{name.split(' (')[0]} {math.hypot(u - du, v - dv):.3f}/{math.hypot(su - du, sv - dv):.3f}")
        print(f"  {f:3d}: " + " | ".join(row))
    objects = built()
    a, b, c, d = (snapshot(objects, f) for f in (115, 83, 129, 115))
    forward = [snapshot(objects, f) for f in range(55, 170)]
    backward = [snapshot(objects, f) for f in range(169, 54, -1)][::-1]
    print(f"\n115 -> 83 -> 129 -> 115: 115 restored {a == d}, 83 differs {a != b}, 129 equals 115 {a == c};"
          f" 55..169 forward equals backward {forward == backward}")
    homes = 0
    for f in (288, 289, 342, 343, 352, 432):
        ctx = context("home")
        homes += len(U.build(ctx)) + len(ctx["bpy"].data.curves) + len(ctx["bpy"].data.materials)
    print(f"home at 288 and in 289-432: datablocks created {homes}")
    sides = 4 * (U.BEVEL_RESOLUTION + 1)
    pts = sum(len(line["points"]) for part in GROUPS.values() for line in part["splines"])
    print(f"curves: {sum(len(p['splines']) for p in GROUPS.values())} splines, {pts} points,"
          f" about {pts * sides} evaluated vertices")
    if compare:
        loader = importlib.util.spec_from_file_location("unit10_before", compare)
        before = importlib.util.module_from_spec(loader)
        loader.loader.exec_module(before)
        print(f"\nsame camera, frames and crop: pen of {compare} -> this module")
        for label, mod in (("before", before), ("after", U)):
            for name, crop in (("player formula", phone_window), ("linear estimate", linear_window)):
                m = pen_metrics(mod, crop)
                print(f"  {label:6s} crop {name:15s}: frames {m['first']}-{m['stop']} ({m['frames']}), shown"
                      f" {m['shown']}, crop {m['phone']}, behind a post {m['post']}, peak {m['peak']:.1f} px/f, rests on"
                      f" {tuple(round(x, 2) for x in m['final'])} shown {m['end shown']}/9")


if __name__ == "__main__":
    if "--report" in sys.argv:
        args = sys.argv[1:]
        report(args[args.index("--compare") + 1] if "--compare" in args else None)
    else:
        unittest.main(verbosity=2)
