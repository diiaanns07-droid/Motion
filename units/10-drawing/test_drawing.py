"""Isolated checks for unit 10 without Blender.

python units/10-drawing/test_drawing.py            unit tests
python units/10-drawing/test_drawing.py --report   projected evidence for a local render

A strict stand-in for the bpy data calls the module uses records every datablock. Like
Blender, it hands out a new Python wrapper for a node on every access, so code that keeps
nodes by identity fails here as it did on Blender 5.2.5. Round 5 draws with curves: the
stand-in keeps splines, points (x, y, z, w), radii, bevel settings and keyframes, and
evaluates F-curves at any frame. The projection follows core.contract.pose; the post
silhouette is the round-1 profile of unit 02. Visual quality still needs Blender.
"""
import ast
import copy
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


def post_bands(frame):
    bands = []
    for edge in SPEC["panes"]["edges"]:
        us = [project(frame, (edge + sx * hw, y, 1.0))[0] for hw, y0, y1 in POST_PROFILE for y in (y0, y1)
              for sx in (-1, 1)]
        bands.append((edge, min(us), max(us)))
    return bands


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


if __name__ == "__main__":
    unittest.main(verbosity=2)
