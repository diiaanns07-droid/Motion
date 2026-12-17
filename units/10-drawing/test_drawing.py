"""Isolated checks for unit 10 without Blender.

python units/10-drawing/test_drawing.py            unit tests
python units/10-drawing/test_drawing.py --report   projected evidence for a local render

A strict stand-in for the bpy data calls the module uses records every datablock. Like
Blender, it hands out a new Python wrapper for a node on every access, so code that keeps
nodes by identity fails here as it did on Blender 5.2.5. The projection follows
core.contract.pose; the post silhouette is the round-1 profile of unit 02, the site objects
of unit 05 are its round-2 sample and sheets. Round 3 adds the readable label, the one-pen
timing, 110 -> 81 -> 110 and the home check. Visual quality still needs Blender.
"""
import ast
import copy
import functools
import importlib.util
import math
import sys
import types
import unittest
import zlib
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
# Post silhouette of unit 02, round 1: (half width, y from, y to) of cap, core, stop and tube.
POST_PROFILE = ((0.0425, -0.070, -0.0204), (0.0325, -0.018, 0.0204), (0.0425, 0.0204, 0.0304),
                (0.0325, 0.0304, 0.140))
CHECK_FRAMES = (81, 92, 108, 110, 115, 122, 144, 145, 156)
LABEL_FRAMES = (81, 92, 110, 115, 122, 144, 145, 156)
# Site objects of unit 05, round 2 (its report and constants): the stone sample leaning 7°
# on the left wall and two sheets on bearers, as boxes (x, y, z ranges).
SITE_05 = {"sample": ((-6.0, -5.868), (4.60, 5.05), (0.0, 0.896)),
           "sheets": ((-5.83, -5.198), (4.277, 5.473), (0.0, 0.081))}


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
    "ShaderNodeMixShader": (("Fac", "Shader", "Shader"), ("Shader",)),
    "ShaderNodeBsdfTransparent": (("Color",), ("BSDF",)),
    "ShaderNodeAttribute": ((), ("Color", "Vector", "Fac", "Alpha")),
    "ShaderNodeObjectInfo": ((), ("Location", "Color", "Alpha", "Object Index", "Material Index", "Random")),
    "ShaderNodeMath": (("Value", "Value", "Value"), ("Value",)),
}
MATH_OPS = {"ADD", "SUBTRACT", "MULTIPLY", "DIVIDE", "MULTIPLY_ADD"}
NODE_PROPS = {"label", "location", "attribute_name", "attribute_type", "operation", "use_clamp"}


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
        if name == "operation":
            assert self._d.kind == "ShaderNodeMath" and value in MATH_OPS, value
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
        self.from_node, self.to_node = Node(a.node), Node(b.node)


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


class Attribute:
    def __init__(self, size, kind):
        self.values, self._size, self._kind = None, size, kind
        self.data = types.SimpleNamespace(foreach_set=self._set)

    def _set(self, prop, values):
        assert prop == "value" and len(values) == self._size, (prop, len(values), self._size)
        assert all(isinstance(v, int) for v in values) if self._kind == "INT" else True
        self.values = list(values)


class Attributes(dict):
    def __init__(self, mesh):
        super().__init__()
        self._mesh = mesh

    def new(self, name, kind, domain):
        assert kind in ("INT", "FLOAT") and domain in ("POINT", "FACE") and name not in self
        size = len(self._mesh.faces if domain == "FACE" else self._mesh.verts)
        self[name] = Attribute(size, kind)
        self[name].domain = domain
        return self[name]


class Mesh(IDProps):
    def __init__(self, name):
        super().__init__()
        self.name, self.verts, self.faces, self.materials = name, [], [], []
        self.attributes = Attributes(self)
        self.validated = self.updated = False

    def from_pydata(self, verts, edges, faces):
        assert not self.verts and not edges
        self.verts, self.faces = [tuple(v) for v in verts], [tuple(f) for f in faces]
        assert all(len(set(f)) == len(f) >= 3 and max(f) < len(self.verts) for f in self.faces)

    @property
    def polygons(self):
        return self.faces

    @property
    def vertices(self):
        return self.verts

    def validate(self, verbose=False):
        self.validated = True
        return False

    def update(self):
        self.updated = True


class Object(IDProps):
    def __init__(self, name, data):
        super().__init__()
        self.name, self.data, self.parent = name, data, None
        self.color = (1.0, 1.0, 1.0, 1.0)
        self.keys = {}
        for flag in ("camera", "diffuse", "glossy", "transmission", "volume_scatter", "shadow"):
            setattr(self, "visible_" + flag, True)

    def keyframe_insert(self, data_path, index=-1, frame=None, **_):
        assert data_path == "color" and frame is not None
        for i in (range(4) if index == -1 else [index]):
            self.keys.setdefault(i, {})[float(frame)] = float(self.color[i])
        return True

    def evaluated(self, channel, frame):
        """F-curve value at an integer frame: keyed value or constant extrapolation."""
        keys = self.keys.get(channel)
        if not keys:
            return self.color[channel]
        frames = sorted(keys)
        if frame <= frames[0]:
            return keys[frames[0]]
        if frame >= frames[-1]:
            return keys[frames[-1]]
        lo = max(f for f in frames if f <= frame)
        hi = min(f for f in frames if f >= frame)
        return keys[lo] if hi == lo else keys[lo] + (keys[hi] - keys[lo]) * (frame - lo) / (hi - lo)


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
                                 meshes=Store(Mesh), objects=Store(Object))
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


def evaluate_gate(mat, alpha, attr):
    """Coverage factor reaching the material output, evaluated like Cycles from the node links."""
    link = output_of(mat).inputs["Surface"].links[0]
    node = link.from_socket.node
    if node.kind != "ShaderNodeMixShader":
        return 1.0
    assert node.inputs[1].links[0].from_socket.node.kind == "ShaderNodeBsdfTransparent"
    assert node.inputs[2].links[0].from_socket.node.kind == "ShaderNodeAddShader"

    def value(socket):
        if not socket.links:
            return socket.default_value
        src = socket.links[0].from_socket
        kind = src.node.kind
        if kind == "ShaderNodeObjectInfo":
            assert src.name in ("Alpha", "Color")
            return alpha
        if kind == "ShaderNodeAttribute":
            assert src.node.props["attribute_name"] == U.REVEAL_ATTR and src.name == "Fac"
            return attr
        assert kind == "ShaderNodeMath", kind
        a, b, c = (value(s) for s in src.node.inputs)
        op = src.node.props["operation"]
        r = {"ADD": lambda: a + b, "SUBTRACT": lambda: a - b, "MULTIPLY": lambda: a * b,
             "DIVIDE": lambda: a / b, "MULTIPLY_ADD": lambda: a * b + c}[op]()
        return min(1.0, max(0.0, r)) if src.node.props.get("use_clamp") else r

    return value(node.inputs[0])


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


def drawing_frames():
    return [f for f in range(1, SPEC["frames"] + 1) if "drawing" in spans(f)]


def inside(frame, p):
    return status(frame, p) == "visible"


def far_px(line):
    return 2 * line["radius"] * FOCAL / (max(p[1] for p in line["points"]) - SPEC["camera"]["y"])


def samples(points, step=0.02):
    out = []
    for a, b in zip(points, points[1:]):
        n = max(1, math.ceil(math.dist(a, b) / step))
        out += [tuple(a[k] + (b[k] - a[k]) * i / n for k in range(3)) for i in range(n)]
    return out + [points[-1]]


def edge_samples():
    """Points of the stone edge with the frame the pen passes them, as the shader interpolates."""
    out = []
    for line in PLAN["edge"]:
        pts, vals = line["points"], line["reveal"]
        for a, b, va, vb in zip(pts, pts[1:], vals, vals[1:]):
            n = max(1, math.ceil(math.dist(a, b) / 0.02))
            for i in range(n + 1):
                t = i / n
                out.append((tuple(a[k] + (b[k] - a[k]) * t for k in range(3)), va + (vb - va) * t))
    return out


def corners():
    """Control corners from continuity before line thickness and offset, and the plan points that draw them."""
    isl, sofa = C["island"], C["sofa"]
    (x0, x1), (y0, y1), top = isl["x"], isl["y"], isl["top_z"]
    (sx0, sx1), (sy0, sy1) = sofa["x"], sofa["y"]
    ref = {
        "island top front left": (x0, y0, top), "island top front right": (x1, y0, top),
        "island top back right": (x1, y1, top), "island top back left": (x0, y1, top),
        "waterfall foot front": (x1, y0, 0.0),
        "sofa seat front left": (sx0, sy0, sofa["seat_z"]), "sofa seat front right": (sx1, sy0, sofa["seat_z"]),
        "sofa back rear left": (sx0, sy1, sofa["back_z"]),
    }
    pts = [p for lines in PLAN.values() for line in lines for p in line["points"]]
    drawn = {name: min(pts, key=lambda p: math.dist(p, q)) for name, q in ref.items()}
    return ref, drawn


def six_points():
    """Six reference points of continuity and the plan points drawn on them, before offsets."""
    ref, drawn = corners()
    names = ("island top front left", "island top front right", "island top back right",
             "island top back left", "waterfall foot front", "sofa seat front left")
    return {n: ref[n] for n in names}, {n: drawn[n] for n in names}


def label_points(with_values=False):
    """All stroke points of each dimension value, keyed by the value; optionally with reveal values."""
    out = {}
    for line in PLAN["labels"]:
        values = line.get("reveal", [0.0] * len(line["points"]))
        items = list(zip(line["points"], values)) if with_values else line["points"]
        out.setdefault(line["key"].split("/")[1].split(":")[1], []).extend(items)
    return out


def label_drawn(frame, value):
    return U.revealed(U.reveal_alpha(frame), value) == 1.0


def label_state(frame, pairs):
    """State of one value from its (point, reveal value) pairs: 'full', 'part', 'none' in the
    drawing pane or 'not yet' written; cap height and stroke width in px at 1920."""
    drawn = [label_drawn(frame, v) for _, v in pairs]
    seen = [d and inside(frame, p) for (p, _), d in zip(pairs, drawn)]
    state = "not yet" if not any(drawn) else ("full" if all(seen) else ("part" if any(seen) else "none"))
    pts = [p for p, _ in pairs]
    z0, z1 = min(p[2] for p in pts), max(p[2] for p in pts)
    cx, y = sum(p[0] for p in pts) / len(pts), pts[0][1]
    height = abs(project(frame, (cx, y, z1))[1] - project(frame, (cx, y, z0))[1])
    radius = next(line["radius"] for line in PLAN["labels"])
    return state, height, 2 * radius * FOCAL / project(frame, (cx, y, z0))[2]


def pen_tips(frame):
    """Separate pen tips at a frame: samples half drawn, clustered within 0.3 m."""
    tips = []
    for p, v in edge_samples():
        if 0.0 < U.revealed(U.reveal_alpha(frame), v) < 1.0 and all(math.dist(p, q) > 0.3 for q in tips):
            tips.append(p)
    return tips


def snapshot(frame):
    """Everything the drawing shows at a frame that can change: keyed pen, drawn edge and digits."""
    alpha = U.reveal_alpha(frame)
    digits = tuple(U.revealed(alpha, v) for _, v in label_points(True)["2600"])
    built = tuple(U.revealed(alpha, v) for _, v, _ in construction())
    return alpha, tuple(U.revealed(alpha, v) for _, v in edge_samples()), U.pen_position(SPEC, frame), digits, built


def segment_hits_box(a, b, box, margin):
    for i in range(41):
        p = tuple(a[k] + (b[k] - a[k]) * i / 40 for k in range(3))
        if all(lo - margin <= p[k] <= hi + margin for k, (lo, hi) in enumerate(box)):
            return True
    return False


@functools.lru_cache(maxsize=None)
def construction():
    """Samples of the island's construction and dimension: (point, reveal value, pen frame)."""
    out = []
    for group in ("furniture", "openings", "dimensions"):
        for line in PLAN[group]:
            if not line["key"].startswith(("island/", "arc/", "main/")):
                continue
            pts = line["points"] + (line["points"][:1] if line["closed"] else [])
            vals = line["reveal"] + (line["reveal"][:1] if line["closed"] else [])
            for a, b, va, vb in zip(pts, pts[1:], vals, vals[1:]):
                n = max(1, math.ceil(math.dist(a, b) / 0.02))
                for i in range(n + 1):
                    q = tuple(a[k] + (b[k] - a[k]) * i / n for k in range(3))
                    out.append((q, va + (vb - va) * i / n, U.pen_time_for(SPEC, q)))
    return tuple(out)


def stone_edge():
    """The front edge of the stone as the agreed sizes give it (continuity and the 06 build-up)."""
    isl = C["island"]
    (x0, x1), y0, top = isl["x"], isl["y"][0], isl["top_z"]
    return [(x1 + (x0 - x1) * i / 260, y0, top) for i in range(261)]


def edge_deviation(frame):
    """Largest screen distance in px of the drawn, visible front edge from the agreed stone edge line."""
    a, b = stone_edge()[0], stone_edge()[-1]
    (ua, va, _), (ub, vb, _) = project(frame, a), project(frame, b)
    nx, ny = -(vb - va), ub - ua
    norm = math.hypot(nx, ny)
    top = C["island"]["top_z"]
    devs = [abs((project(frame, p)[0] - ua) * nx + (project(frame, p)[1] - va) * ny) / norm
            for p, v in edge_samples() if p[2] == top and U.revealed(U.reveal_alpha(frame), v) == 1.0 and inside(frame, p)]
    return max(devs) if devs else None


def along_length(points, values, n=400):
    """n samples spaced evenly by length along a polyline, with linearly interpolated values."""
    lengths = [math.dist(a, b) for a, b in zip(points, points[1:])]
    total, out, seg, start = sum(lengths), [], 0, 0.0
    for i in range(n):
        s = total * (i + 0.5) / n
        while start + lengths[seg] < s:
            start += lengths[seg]
            seg += 1
        t = (s - start) / lengths[seg]
        a, b = points[seg], points[seg + 1]
        out.append((tuple(a[k] + (b[k] - a[k]) * t for k in range(3)), values[seg] + (values[seg + 1] - values[seg]) * t))
    return out


def dimension_share(frame):
    """Share of the dimension line's length drawn and seen in the drawing pane."""
    line = next(ln for ln in PLAN["dimensions"] if ln["key"] == "main/line")
    samples_ = along_length(line["points"], line["reveal"])
    alpha = U.reveal_alpha(frame)
    return sum(U.revealed(alpha, v) == 1.0 and inside(frame, q) for q, v in samples_) / len(samples_)


def phone_window(frame, model):
    """Image share seen in a 390x844 cover crop: object-position x glides from 43 % (1) to 58.8 % (288)."""
    t = (frame - 1) / (SPEC["frames"] - 1)
    p = 0.43 + 0.158 * (t if model == "linear" else t * t * (3 - 2 * t))
    return 0.74 * p, 0.74 * p + 0.26


PLAN = U.drawing(SPEC)
ALL = [line for lines in PLAN.values() for line in lines]
FRAMES = drawing_frames()
ACCEPT_FRAMES = (105, 115, 128, 140, 144, 145, 150)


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
                base = ["ShaderNodeAddShader", "ShaderNodeBsdfDiffuse", "ShaderNodeEmission", "ShaderNodeOutputMaterial"]
                gate = ["ShaderNodeAttribute", "ShaderNodeBsdfTransparent", "ShaderNodeMath", "ShaderNodeMath",
                        "ShaderNodeMixShader", "ShaderNodeObjectInfo"]
                self.assertEqual(kinds, sorted(base + gate), mat.name)  # round 4: construction follows the pen too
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
            if kind == "ShaderNodeMixShader" and broken.pop("armed", False):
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
            self.assertEqual((len(data.materials), len(data.meshes), len(data.objects)), (0, 0, 0), stage)
            self.assertEqual(ctx["collection"].objects.items, [], stage)

    def test_drawing_objects(self):
        ctx = context("drawing", exposure=-1.05)
        before = dict(ctx["materials"])
        objects = U.build(ctx)
        data = ctx["bpy"].data
        self.assertEqual([o["10_group"] for o in objects], list(U.GROUPS))
        self.assertEqual(ctx["collection"].objects.items, objects)
        self.assertEqual(set(data.objects), set(objects))
        self.assertEqual(ctx["materials"], before)
        for obj in objects:
            mesh, group = obj.data, obj["10_group"]
            self.assertTrue(obj.name.startswith("10_") and mesh.name.startswith("10_"))
            self.assertEqual(mesh.materials, [data.materials["10_ink_" + U.GROUP_INK[group]]])
            self.assertTrue(mesh.validated and mesh.updated)
            for name in ("10_tier", "10_line"):
                self.assertEqual(len(mesh.attributes[name].values), len(mesh.faces))
            revealed = group in ("edge", "labels", "furniture", "dimensions", "openings")  # round 4: construction
            self.assertEqual(U.REVEAL_ATTR in mesh.attributes, revealed)
            self.assertEqual(bool(obj.keys), revealed)
            self.assertTrue(obj.visible_camera and obj.visible_transmission)
            self.assertFalse(obj.visible_diffuse or obj.visible_glossy or obj.visible_shadow, "no shadow on concrete")
        edge = objects[0].data.attributes[U.REVEAL_ATTR]
        self.assertEqual(edge.domain, "POINT")
        self.assertTrue(0.0 <= min(edge.values) and max(edge.values) <= 1.0)

    def test_no_graphics_in_home_hold_and_closeup(self):
        """288 and the close-up 289...432 are home only; the drawing ends with its first pass."""
        closeup = SPEC.get("continuity", {}).get("closeup", {"stage": "home"})
        self.assertEqual(closeup["stage"], "home")
        for frame in (288, 289, 342, 343, 352, 432):
            ctx = context("home", exposure=-1.05)
            ctx["frame"] = frame  # whatever a caller passes, the module never reads a frame
            self.assertEqual(U.build(ctx), [])
            data = ctx["bpy"].data
            self.assertEqual((len(data.materials), len(data.meshes), len(data.objects)), (0, 0, 0), frame)
        self.assertNotIn("drawing", spans(288))
        edge = next(o for o in U.build(context("drawing")) if o["10_group"] == "edge")
        self.assertEqual(max(max(k) for k in edge.keys.values()), U.REVEAL[1])  # nothing keyed after 110
        self.assertEqual({edge.evaluated(3, f) for f in (110, 122, 288, 289, 432)}, {1.0})


# ---------------------------------------------------------------- plan

class Plan(unittest.TestCase):
    def test_deterministic(self):
        def digest():
            h = zlib.crc32(b"")
            for lines in U.drawing(SPEC).values():
                h = zlib.crc32(repr(U.mesh_arrays(lines)).encode(), h)
            return h
        self.assertEqual(digest(), digest())

    def test_old_spec_draws_the_same(self):
        old = {k: v for k, v in SPEC.items() if k != "continuity"}
        new = copy.deepcopy(old)
        new["continuity"] = copy.deepcopy(SPEC.get("continuity", U.CONTINUITY))
        self.assertEqual(U.drawing(old), U.drawing(new))
        self.assertEqual(U.drawing(old), PLAN)

    def test_numbers_follow_continuity(self):
        # Round 3 keeps one dimension, so the computed value is checked on the island alone.
        spec = copy.deepcopy(SPEC)
        spec["continuity"] = copy.deepcopy(C)
        spec["continuity"]["island"]["x"] = [-3.40, -0.90]
        spec["continuity"]["island"]["top_z"] = 0.95
        plan = U.drawing(spec)
        self.assertEqual({line["key"].split("/")[1] for line in plan["labels"]}, {"0:2500"})
        self.assertAlmostEqual(max(p[2] for line in plan["edge"] for p in line["points"]), 0.95)

    def test_island_bound_to_continuity_and_real_fronts(self):
        isl = C["island"]
        (x0, x1), (y0, y1), top = isl["x"], isl["y"], isl["top_z"]
        # Round 3: one pen draws one stroke in the plane of the front, up the stone cheek and
        # along the front edge; the rest of the outline is a second-weight construction line.
        edge = PLAN["edge"]
        self.assertEqual([line["key"] for line in edge], ["island/stone-edge"])
        pts = edge[0]["points"]
        self.assertEqual({p[1] for p in pts}, {y0})
        self.assertEqual(pts[0][:2], (x1, y0))
        self.assertTrue(0.003 <= pts[0][2] <= 0.006)
        self.assertIn((x1, y0, top), pts)
        self.assertEqual(pts[-1], (x0, y0, top))
        corner = pts.index((x1, y0, top))
        self.assertTrue(all(p[0] == x1 for p in pts[:corner + 1]) and all(p[2] == top for p in pts[corner:]))
        outline = next(line for line in PLAN["furniture"] if line["key"] == "island/outline")
        corners = [(x1, y0, top), (x1, y1, top), (x0, y1, top), (x0, y0, top)]
        self.assertEqual([p for p in outline["points"] if p in corners], corners)  # round 4: pen samples between
        self.assertTrue(all(p[2] == top and (p[0] in (x0, x1) or p[1] in (y0, y1)) for p in outline["points"]))
        self.assertTrue(outline["closed"])
        frame = U.island_frame(C)
        widths = [b - a for a, b in frame["fronts"]]
        self.assertEqual(len(widths), 4)
        self.assertTrue(all(abs(w - 0.624) < 1e-9 for w in widths), widths)
        self.assertAlmostEqual(frame["front_y"] - y0, 0.30)  # fronts under the seating overhang
        self.assertAlmostEqual(frame["fronts"][-1][1], x1 - 0.06 - 0.002)  # against the stone waterfall
        self.assertAlmostEqual(frame["fronts"][0][0], x0 + 0.03)
        fz0, fz1 = frame["front_z"]
        self.assertTrue(0.10 < fz0 < fz1 < top - 0.06)
        face = next(line for line in PLAN["furniture"] if line["key"] == "island/fronts")
        self.assertEqual({p[1] for p in face["points"]}, {frame["front_y"]})
        joints = sorted(line["points"][0][0] for line in PLAN["openings"] if "joint" in line["key"])
        gaps = [0.5 * (a[1] + b[0]) for a, b in zip(frame["fronts"], frame["fronts"][1:])]
        self.assertEqual(len(joints), 3)
        for j, g in zip(joints, gaps):
            self.assertAlmostEqual(j, g)
        tops = {max(p[2] for p in line["points"]) for line in PLAN["openings"] if "joint" in line["key"]}
        self.assertEqual(tops, {U.DIM_Z - U.JOINT_CLEAR}, "joints break under the dimension")
        arcs = [line for line in PLAN["openings"] if line["key"].startswith("arc")]
        self.assertEqual(len(arcs), 1, "one arc")
        left, hinge = frame["fronts"][U.OPEN_FRONT]
        pts = arcs[0]["points"]
        for p in pts:
            self.assertAlmostEqual(math.dist(p[:2], (hinge, frame["front_y"])), hinge - left, places=9)
            self.assertTrue(fz0 < p[2] < fz1)
        self.assertAlmostEqual(pts[0][0], left)  # closed: free edge of the real front
        self.assertAlmostEqual(pts[-1][1], frame["front_y"] - (hinge - left))  # open toward the glass

    def test_sofa_and_table_bound_to_continuity(self):
        sofa, table = C["sofa"], C["table"]
        pts = [p for line in PLAN["furniture"] if line["key"].startswith("sofa/") for p in line["points"]]
        self.assertEqual((min(p[0] for p in pts), max(p[0] for p in pts)), tuple(sofa["x"]))
        self.assertEqual((min(p[1] for p in pts), max(p[1] for p in pts)), tuple(sofa["y"]))
        self.assertEqual(max(p[2] for p in pts), sofa["back_z"])
        seat = next(line for line in PLAN["furniture"] if line["key"] == "sofa/seat")
        self.assertEqual({p[2] for p in seat["points"]}, {sofa["seat_z"]})
        top = next(line for line in PLAN["furniture"] if line["key"] == "table/top")["points"]
        (cx, cy), (w, d) = table["center_xy"], table["size_xy"]
        self.assertAlmostEqual(max(p[0] for p in top) - min(p[0] for p in top), w)
        self.assertAlmostEqual(max(p[1] for p in top) - min(p[1] for p in top), d)
        self.assertEqual({p[2] for p in top}, {table["top_z"]})
        r = table["corner_radius"]
        corner = (cx + w / 2 - r, cy + d / 2 - r)
        near = [p for p in top if p[0] > corner[0] and p[1] > corner[1]]
        self.assertTrue(near and all(abs(math.dist(p[:2], corner) - r) < 1e-9 for p in near))
        for line in ALL:
            self.assertTrue(all(p[0] < 2.7 for p in line["points"]) or line["key"].startswith(("axis", "light")),
                            "tree strip x > 2.7 stays free")

    def test_one_focus_three_weights(self):
        # Round 3: the value reads at the weight of the edge, the sofa dimension is gone.
        self.assertEqual([g for g, w in U.GROUP_INK.items() if w == "w1"], ["edge", "labels"])
        self.assertTrue(all(line["tier"] == "w1" for line in PLAN["edge"] + PLAN["labels"]))
        dims = {line["key"].split("/")[0] for line in PLAN["dimensions"]}
        self.assertEqual(dims, {"main"})
        tiers = {line["key"]: line["tier"] for line in PLAN["dimensions"]}
        self.assertEqual((tiers["main/tick0"], tiers["main/line"]), ("w1", "w3"))
        ink = U.GROUP_INK
        tick = (U.TIER_PX["w1"], U.INK_WEIGHT[ink["dimensions"]])
        line = (U.TIER_PX["w3"], U.INK_WEIGHT[ink["dimensions"]])
        bow = (U.TIER_PX["w3"], U.INK_WEIGHT[ink["openings"]])
        self.assertEqual(len({tick, line, bow}), 3, "ticks, dimension line and the arc differ in pen or ink")
        self.assertTrue(tick[0] > line[0] and line[1] > bow[1])

    def test_inside_room_and_offsets(self):
        room = SPEC["room"]
        for line in ALL:
            verts, _ = U.tube(line["points"], line["radius"], line["closed"])
            for v in verts:
                for i, k in enumerate("xyz"):
                    self.assertTrue(room[k][0] + 0.001 <= v[i] <= room[k][1] - 0.001, (line["key"], v))
            if not line["lying"]:
                continue
            centre = min(min(p[i] - room[k][0], room[k][1] - p[i]) for p in line["points"]
                         for i, k in enumerate("xyz"))
            gap = min(min(v[i] - room[k][0], room[k][1] - v[i]) for v in verts for i, k in enumerate("xyz"))
            self.assertTrue(0.003 - 1e-9 <= centre <= 0.006 + 1e-9, (line["key"], centre))
            self.assertGreaterEqual(gap, 0.001, line["key"])

    def test_pen_hierarchy(self):
        for line in ALL:
            want = U.TIER_PX[line["tier"]]
            self.assertGreaterEqual(far_px(line), want * (0.95 if line["lying"] else 1.0) - 1e-9, line["key"])
        self.assertTrue(U.TIER_PX["w1"] > U.TIER_PX["w2"] > U.TIER_PX["w3"] >= 1.5)
        r = {g: max(line["radius"] for line in PLAN[g]) for g in ("edge", "furniture")}
        self.assertGreater(r["edge"], r["furniture"])

    def test_text_is_minimal_digits(self):
        # Round 3: one value only; a half-cut secondary 2960 is worse than none.
        labels = {line["key"].split("/")[1].split(":")[1] for line in PLAN["labels"]}
        isl = C["island"]
        self.assertEqual(labels, {"%d" % round((isl["x"][1] - isl["x"][0]) * 1000)})
        self.assertEqual(labels, {"2600"})
        self.assertTrue(set(U.GLYPHS) <= set("0123456789"))

    def test_value_fixed_in_the_plane_of_the_front(self):
        isl, frame = C["island"], U.island_frame(C)
        (x0, x1), y0 = isl["x"], isl["y"][0]
        pts = label_points()["2600"]
        self.assertEqual({p[1] for p in pts}, {y0})
        top = max(p[2] for p in pts)
        bottom = min(p[2] for p in pts)
        self.assertTrue(U.DIM_Z < bottom and top < frame["under"] - 0.03, (bottom, top))
        self.assertAlmostEqual(top - bottom, U.TEXT_H, places=3)  # round glyph tops within 1 mm
        self.assertTrue(x0 + 0.3 < min(p[0] for p in pts) and max(p[0] for p in pts) < frame["stone_in"] - 0.2)
        line = next(ln for ln in PLAN["dimensions"] if ln["key"] == "main/line")
        self.assertEqual({p[1] for p in line["points"]} | {p[2] for p in line["points"]}, {y0, U.DIM_Z})
        tick = next(ln for ln in PLAN["dimensions"] if ln["key"] == "main/tick1")
        centre = tuple(0.5 * (a + b) for a, b in zip(tick["points"][0], tick["points"][-1]))
        self.assertAlmostEqual(math.dist(centre, (x1, y0, U.DIM_Z)), 0.0, places=9)  # on the stone cheek
        self.assertGreaterEqual(2 * PLAN["labels"][0]["radius"], U.TEXT_STROKE * U.TEXT_H - 1e-12)

    def test_budget(self):
        verts = sum(len(U.mesh_arrays(lines)[0]) for lines in PLAN.values())
        self.assertLess(verts, 8000)

    def test_tubes_are_closed(self):
        for line in ALL:
            verts, faces = U.tube(line["points"], line["radius"], line["closed"])
            edges = {}
            for f in faces:
                for a, b in zip(f, f[1:] + f[:1]):
                    edges[(min(a, b), max(a, b))] = edges.get((min(a, b), max(a, b)), 0) + 1
            self.assertTrue(all(n == 2 for n in edges.values()), line["key"])
            for f in faces:
                a, b, c = (verts[i] for i in f[:3])
                n = U._cross(U._sub(b, a), U._sub(c, a))
                self.assertGreater(U._dot(n, n), 1e-16, line["key"])

    def test_tube_normals_face_out(self):
        verts, faces = U.tube([(0, 3, 1), (1, 3, 1), (1, 4, 1)], 0.01)
        for f in faces[:8]:
            a, b, c = (verts[i] for i in f[:3])
            centre = U._mul(U._add(U._add(a, b), c), 1 / 3)
            n = U._cross(U._sub(b, a), U._sub(c, a))
            self.assertGreater(U._dot(n, U._sub(centre, (centre[0], 3, 1))), 0)

    def test_stable_ids_follow_names(self):
        for line in ALL:
            self.assertEqual(zlib.crc32(line["base"].encode()) & 0x7FFFFFFF, U.mesh_arrays([line])[3][0])

    def test_module_source(self):
        tree = ast.parse((HERE / "build.py").read_text(encoding="utf8"))
        imports = {a.name for n in ast.walk(tree) if isinstance(n, ast.Import) for a in n.names}
        self.assertEqual(imports, {"math", "zlib"})
        self.assertFalse(any(isinstance(n, ast.ImportFrom) for n in ast.walk(tree)))
        attrs = {n.attr for n in ast.walk(tree) if isinstance(n, ast.Attribute)}
        self.assertFalse(attrs & {"ops", "context", "scene", "world", "render", "view_settings", "frame_current"})
        compares = [n for n in ast.walk(tree) if isinstance(n, ast.Compare)]
        self.assertFalse(any(isinstance(op, (ast.Is, ast.IsNot)) and not (isinstance(n.comparators[0], ast.Constant))
                             for n in compares for op in n.ops), "no identity tests on bpy wrappers")


# ---------------------------------------------------------------- reveal

class Reveal(unittest.TestCase):
    def setUp(self):
        self.ctx = context("drawing", exposure=-1.05)
        self.objects = {o["10_group"]: o for o in U.build(self.ctx)}

    def test_keys_on_every_frame_and_reversible(self):
        edge = self.objects["edge"]
        f0, f1 = U.REVEAL
        self.assertEqual(sorted(edge.keys[3]), [float(f) for f in range(f0 - 1, f1 + 1)])
        forward = [edge.evaluated(3, f) for f in range(1, SPEC["frames"] + 1)]
        backward = [edge.evaluated(3, f) for f in range(SPEC["frames"], 0, -1)][::-1]
        self.assertEqual(forward, backward)
        self.assertEqual(forward, [U.reveal_alpha(f) for f in range(1, SPEC["frames"] + 1)])
        self.assertTrue(all(a <= b for a, b in zip(forward, forward[1:])))
        self.assertTrue(66 <= f0 and f1 <= 110)

    def test_schedule_nothing_before_complete_after(self):
        pts = edge_samples()
        drawn = lambda f: [U.revealed(U.reveal_alpha(f), v) for _, v in pts]  # noqa: E731
        self.assertEqual(max(drawn(66)), 0.0)
        self.assertEqual(min(drawn(110)), 1.0)
        self.assertEqual(min(drawn(115)), 1.0)
        share = [sum(drawn(f)) / len(pts) for f in range(66, 111)]
        self.assertTrue(all(a <= b + 1e-12 for a, b in zip(share, share[1:])))
        self.assertTrue(0.15 < share[81 - 66] < 0.5, share[81 - 66])

    def test_shader_gate_matches_schedule(self):
        mats = self.ctx["bpy"].data.materials
        edge = self.objects["edge"]
        for f in (60, 66, 70, 81, 95, 109, 110, 140):
            alpha = edge.evaluated(3, f)
            for value in (0.0, 0.1, 0.3, 0.5, 0.75, 1.0 - 1 / 44, (f - 66) / 44):
                self.assertAlmostEqual(evaluate_gate(mats["10_ink_w1"], alpha, value), U.revealed(alpha, value))
        axes = self.objects["axes"]
        self.assertEqual(evaluate_gate(mats["10_ink_w3"], axes.color[3], 0.0), 1.0)  # no attribute, no keys
        for name in ("10_ink_w1", "10_ink_w2", "10_ink_w3"):  # static lines inside a keyed object
            self.assertEqual(evaluate_gate(mats[name], 0.0, U.STATIC_REVEAL), 1.0)

    def test_one_pen_one_edge_at_a_time(self):
        """Replaces the round-2 check of two parallel pens seen 95 % of the time: round 3 asks
        for one pen the eye can follow. It may pass behind post -2.4 once, and only there."""
        seen, hidden = [], []
        for f in range(U.PEN["foot"], U.PEN["end"] + 1):
            tips = pen_tips(f)
            self.assertLessEqual(len(tips), 1, (f, tips))
            states = {status(f, p) for p in tips}
            seen.append("visible" in states)
            if tips and "visible" not in states:
                self.assertEqual(states, {"post -2.4"}, f)
                hidden.append(f)
        self.assertGreaterEqual(sum(seen), 28)
        self.assertEqual(hidden, list(range(hidden[0], hidden[-1] + 1)), "behind the post once")

    def test_eased_strokes_stop_at_the_corner(self):
        def speed(f, df=0.25):  # px per source frame at 1920, from the pure pen position
            a, b = U.pen_position(SPEC, f - df), U.pen_position(SPEC, f + df)
            (ua, va, _), (ub, vb, _) = project(f - df, a), project(f + df, b)
            pa, pb = project(f - df, b), project(f + df, b)  # camera motion alone, removed
            return math.hypot(ub - ua - (pb[0] - pa[0]), vb - va - (pb[1] - pa[1])) / (2 * df)
        foot, corner, end = U.PEN["foot"], U.PEN["corner"], U.PEN["end"]
        for f in (foot, corner, end):
            self.assertLess(speed(f, 0.05), 0.5, f)  # at rest at both ends of each stroke
        self.assertLess(speed(foot + 0.5) / max(speed(foot + 2), 1e-9), 0.1)  # acceleration starts softly
        slow = [f / 4 for f in range(4 * (corner - 4), 4 * (corner + 4)) if speed(f / 4) < 10]
        self.assertGreaterEqual(len(slow) / 4, 3.0, "a stop at the corner")
        frame = U.island_frame(C)
        joint = frame["x"][1] - U.WATERFALL - U.JOINT / 2
        t = next(f / 8 for f in range(8 * corner, 8 * end) if U.pen_position(SPEC, f / 8)[0] <= joint)
        self.assertLess(speed(t), 15.0, "short slowdown at the stone joint")
        peak = max(speed(f / 4) for f in range(4 * foot, 4 * end))
        self.assertLess(peak, 70.0)

    def test_reading_moment_110_to_122(self):
        first = snapshot(110)
        self.assertEqual(first[0], 1.0)
        self.assertEqual(min(first[1]), 1.0, "contour complete by 110")
        for f in range(110, 123):
            self.assertEqual(snapshot(f)[:2], first[:2], f)
        pairs = label_points(True)["2600"]
        for f in range(110, 123):
            self.assertEqual(label_state(f, pairs)[0], "full", f)

    def test_110_81_110(self):
        edge = self.objects["edge"]
        a = snapshot(110)
        b = snapshot(81)
        c = snapshot(110)
        self.assertEqual(a, c)
        self.assertNotEqual(a, b)
        self.assertEqual([edge.evaluated(3, f) for f in (110, 81, 110)], [1.0, U.reveal_alpha(81), 1.0])
        self.assertEqual(snapshot(81), b)

    def test_cheek_inked_before_the_seam_moment(self):
        """At 81-82 the cheek is inked and the pen is slow near the corner, off the seam and the car."""
        isl = C["island"]
        x1, y0 = isl["x"][1], isl["y"][0]
        cheek = [(p, v) for p, v in edge_samples() if p[0] == x1 and p[1] == y0]
        for f in (81, 82):
            self.assertTrue(all(U.revealed(U.reveal_alpha(f), v) == 1.0 and inside(f, p) for p, v in cheek), f)
            self.assertGreater(U.pen_position(SPEC, f)[0], x1 - 0.25, f)

    def test_construction_follows_the_pen(self):
        """Round 4: the island's construction and its dimension never show before the pen has
        passed their place; round 3 showed up to 2540 px of it ahead of the pen (frame 80)."""
        for f in range(60, 112):
            alpha = U.reveal_alpha(f)
            ahead = [q for q, v, t in construction() if t > f and U.revealed(alpha, v) > 0.0]
            self.assertEqual(ahead, [], f)
        for q, v, t in construction()[::25]:
            appear = U.REVEAL[0] + v * (U.REVEAL[1] - U.REVEAL[0])
            self.assertAlmostEqual(appear, min(t + U.SECONDARY_DELAY, U.REVEAL[1] - U.REVEAL_SOFT), delta=0.6)
        self.assertEqual(min(U.revealed(1.0, v) for _, v, _ in construction()), 1.0, "all built by 110")

    def test_95_to_155_both_ways(self):
        forward = [snapshot(f) for f in range(95, 156)]
        backward = [snapshot(f) for f in range(155, 94, -1)][::-1]
        self.assertEqual(forward, backward)
        self.assertEqual(len({s[:2] for s in forward[15:]}), 1, "nothing moves after 110")


# ---------------------------------------------------------------- framing

class Framing(unittest.TestCase):
    def test_projection_matches_contract(self):
        if not hasattr(contract, "project"):
            self.skipTest("round-1 contract without project()")
        for f in (1, 81, 115, 144, 288):
            for p in ((-3.5, 3.0, 0.92), (2.38, 4.4, 0.7), (0.0, 5.6, 2.84)):
                u, v = contract.project(f, p)
                pu, pv, _ = project(f, p)
                self.assertAlmostEqual(pu, u * W, places=6)
                self.assertAlmostEqual(pv, v * H, places=6)

    def test_no_point_behind_or_near_clip(self):
        nearest = min(p[1] - pose(f)[1] for line in ALL for p in line["points"] for f in range(1, 289, 7))
        self.assertGreater(nearest, 1.0)

    def test_every_group_reaches_the_drawing_pane(self):
        for group, lines in PLAN.items():
            seen = {f for f in FRAMES[::3] for line in lines for p in line["points"][:: max(1, len(line["points"]) // 6)]
                    if inside(f, p)}
            self.assertGreaterEqual(len(seen), 12, group)

    def test_labels_fully_readable_somewhere(self):
        labels = {}
        for line in PLAN["labels"]:
            labels.setdefault(line["key"].rsplit("/", 1)[0], []).extend(line["points"])
        for key, pts in labels.items():
            frames = [f for f in FRAMES if all(inside(f, p) for p in pts)]
            self.assertGreaterEqual(len(frames), 30, key)

    def test_thin_but_not_subpixel(self):
        worst = min(2 * line["radius"] * FOCAL / project(f, p)[2] for line in ALL for f in FRAMES[::4]
                    for p in line["points"] if inside(f, p))
        self.assertGreaterEqual(worst, 1.5)

    def test_dashes_and_gaps_readable(self):
        dashes = {}
        for line in PLAN["axes"] + PLAN["services"]:
            if line["key"] != line["base"]:
                dashes.setdefault(line["base"], []).append(line["points"])
        worst = (math.inf, None)
        for base, pieces in dashes.items():
            pairs = [(p[0], p[-1]) for p in pieces] + [(a[-1], b[0]) for a, b in zip(pieces, pieces[1:])]
            for f in FRAMES[::3]:
                for a, b in pairs:
                    if inside(f, a) and inside(f, b):
                        (ua, va, _), (ub, vb, _) = project(f, a), project(f, b)
                        worst = min(worst, (math.hypot(ua - ub, va - vb), base, f))
        self.assertGreaterEqual(worst[0], 3.0, worst)

    def test_niche_line_seen_under_soffit(self):
        soffit, lip = C["soffit_z"], C["cove_start_y"]
        line = [p for ln in PLAN["services"] for p in ln["points"]]
        cove = (0.0, *C["cove_yz"])

        def height_at_lip(f, p):
            cx, cy, cz, _ = pose(f)
            return cz + (p[2] - cz) * (lip - cy) / (p[1] - cy)

        margin = min(soffit - height_at_lip(f, p) - ln["radius"] for f in range(1, 289)
                     for ln in PLAN["services"] for p in ln["points"][::4])
        self.assertGreater(margin, 0.02)
        self.assertTrue(all(p[2] > soffit and p[1] > lip for p in line), "inside the niche")
        self.assertTrue(all(height_at_lip(f, cove) > soffit for f in range(1, 289)), "the cove line itself is hidden")

    def test_corners_match_continuity(self):
        ref, drawn = corners()
        self.assertGreaterEqual(len(ref), 6)
        for f in CHECK_FRAMES:
            for name, q in ref.items():
                (u, v, _), (du, dv, _) = project(f, q), project(f, drawn[name])
                error = math.hypot(u - du, v - dv)
                self.assertLess(error, 0.01 if name != "waterfall foot front" else 2.5, (f, name, error))
        self.assertEqual(status(156, ref["island top front right"]), "post +0.0")
        self.assertEqual(status(115, ref["island top front left"]), "visible")

    def test_six_reference_points(self):
        ref, drawn = six_points()
        worst = {}
        for f in LABEL_FRAMES:
            for name, q in ref.items():
                (u, v, _), (du, dv, _) = project(f, q), project(f, drawn[name])
                worst[name] = max(worst.get(name, 0.0), math.hypot(u - du, v - dv))
        lifted = "waterfall foot front"
        self.assertLess(max(e for n, e in worst.items() if n != lifted), 1e-6)
        self.assertAlmostEqual(drawn[lifted][:2], ref[lifted][:2])
        self.assertTrue(0.003 <= drawn[lifted][2] <= 0.006)  # the only offset: off the floor
        self.assertLess(worst[lifted], 2.0)

    def test_edges_project_onto_continuity(self):
        """Front and side edge, stone cheek and the shadow joint under the slab for a 0.92 top."""
        isl, frame = C["island"], U.island_frame(C)
        (x0, x1), (y0, y1), top = isl["x"], isl["y"], isl["top_z"]
        self.assertEqual(top, 0.92)
        path = PLAN["edge"][0]["points"]
        front = [p for p in path if p[2] == top]
        self.assertEqual((min(p[0] for p in front), max(p[0] for p in front)), (x0, x1))
        side = next(ln for ln in PLAN["furniture"] if ln["key"] == "island/outline")["points"][:2]
        self.assertEqual(side, [(x1, y0, top), (x1, y1, top)])
        cheek = [p for p in path if p[0] == x1]
        self.assertEqual(max(p[2] for p in cheek), top)
        inner = next(ln for ln in PLAN["furniture"] if ln["key"] == "island/waterfall-inner")["points"]
        self.assertEqual({p[:2] for p in inner}, {(x1 - U.WATERFALL, y0)})
        slab = next(ln for ln in PLAN["furniture"] if ln["key"] == "island/slab")["points"]
        levels = {p[2] for p in slab}
        self.assertEqual(len(levels), 1)
        self.assertAlmostEqual(levels.pop(), top - U.SLAB, places=12)
        fronts = next(ln for ln in PLAN["furniture"] if ln["key"] == "island/fronts")["points"]
        shadow = top - U.SLAB - max(p[2] for p in fronts)
        self.assertAlmostEqual(shadow, U.FRONT_REVEAL)  # the 3 mm shadow joint under the stone
        for f in LABEL_FRAMES:
            for p in (path[0], path[-1], side[1]):
                self.assertTrue(math.isfinite(project(f, p)[0]))

    def test_value_readable_in_motion(self):
        pairs = label_points(True)["2600"]
        pts = [p for p, _ in pairs]
        self.assertEqual(label_state(81, pairs)[0], "not yet")  # 81 belongs to the seam and the car
        for f in LABEL_FRAMES[1:]:
            state, height, stroke = label_state(f, pairs)
            self.assertEqual(state, "full", f)
            self.assertGreaterEqual(height / 2, 14.0, (f, height))  # survives 960 px
            self.assertGreaterEqual(stroke / 2, 1.4, (f, stroke))
        for p, v in pairs:  # written right behind the pen as it passes over each digit
            appear = U.REVEAL[0] + v * (U.REVEAL[1] - U.REVEAL[0])
            self.assertAlmostEqual(appear - U.pen_time_at_x(SPEC, p[0]), U.LABEL_DELAY, places=6)
        for f in FRAMES:
            uv = [project(f, p) for p in pts]
            if any(inside(f, p) for p in pts):
                self.assertTrue(all(0 <= u < W and 0 <= v < H for u, v, _ in uv), f"value cut by the frame at {f}")

    def test_front_edge_meets_the_stone_face(self):
        """Against the agreed sizes only: the furniture mesh of unit 06 is not part of this branch."""
        for f in ACCEPT_FRAMES:
            self.assertLess(edge_deviation(f), 1e-6, f)
        seam = [f for f in range(120, 170) if edge_deviation(f) is not None
                and any(status(f, p, "finish") == "visible" for p in stone_edge())]
        self.assertTrue(seam and seam[0] >= 150, seam)  # the drawn edge runs into the stone across post 0
        for f in seam:
            self.assertLess(edge_deviation(f), 1e-6, f)

    def test_acceptance_dimension_and_value(self):
        shares = [dimension_share(f) for f in ACCEPT_FRAMES]
        self.assertEqual(shares[1], 1.0)  # 115
        self.assertTrue(all(a >= b - 1e-9 for a, b in zip(shares[1:], shares[2:])), shares)  # post 0 takes it
        self.assertTrue(min(shares) > 0.55, shares)
        pairs = label_points(True)["2600"]
        for f in ACCEPT_FRAMES:
            state, height, stroke = label_state(f, pairs)
            self.assertEqual(state, "full", f)
            self.assertGreaterEqual(height, 28.0, f)

    def test_value_whole_in_the_phone_crop(self):
        pts = label_points()["2600"]
        for model in ("linear", "smooth"):
            for f in range(110, 123):
                lo, hi = phone_window(f, model)
                self.assertTrue(all(lo <= project(f, p)[0] / W <= hi for p in pts), (model, f))
        at115 = [project(115, p)[0] for p in pts]
        self.assertTrue(780 < min(at115) and max(at115) < 920, at115)  # where round 3 had it, within 30 px

    def test_strokes_over_the_value_are_muted(self):
        frame, isl = U.island_frame(C), C["island"]
        pts = label_points()["2600"]
        lx0, lx1 = min(p[0] for p in pts), max(p[0] for p in pts)
        z0, z1, y0, fy = U.DIM_Z, frame["under"] + 0.01, isl["y"][0], frame["front_y"]
        for line in PLAN["furniture"] + PLAN["dimensions"]:
            if line["key"] == "main/line":
                continue
            for p in line["points"]:
                over = lx0 - U.LABEL_CLEAR < p[0] < lx1 + U.LABEL_CLEAR and z0 < p[2] < z1 and y0 <= p[1] <= fy
                self.assertFalse(over, (line["key"], p))
        muted = [ln for ln in PLAN["openings"] if ln["key"].endswith("-muted")]
        self.assertEqual(len(muted), 2)
        self.assertTrue(all(ln["tier"] == "w3" for ln in muted) and U.GROUP_INK["openings"] == "w3")

    def test_lines_clear_of_05_site(self):
        for line in ALL:
            pts = line["points"] + (line["points"][:1] if line["closed"] else [])
            for a, b in zip(pts, pts[1:]):
                for name, box in SITE_05.items():
                    self.assertFalse(segment_hits_box(a, b, box, 0.05), (line["key"], name))


# ---------------------------------------------------------------- report

def report():
    """Evidence for the local render: framing, corners, reveal and weights."""
    print("drawing pane frames", FRAMES[0], "...", FRAMES[-1], f"({len(FRAMES)})")
    full = [f for f in FRAMES if spans(f)["drawing"] == (0.0, 1.0)]
    print("drawing fills the frame", full[0], "...", full[-1])
    for group, lines in PLAN.items():
        v, fcs, _, _, _ = U.mesh_arrays(lines)
        seen, bounds, tight = [], [W, H, 0, 0], [None] * 4
        for f in FRAMES:
            uv = [project(f, p) for line in lines for p in line["points"] if inside(f, p)]
            if not uv:
                continue
            seen.append(f)
            l, t = min(q[0] for q in uv), min(q[1] for q in uv)
            r, b = max(q[0] for q in uv), max(q[1] for q in uv)
            for i, (val, better) in enumerate(((l, l < bounds[0]), (t, t < bounds[1]), (r, r > bounds[2]), (b, b > bounds[3]))):
                if better:
                    bounds[i], tight[i] = val, f
        px = [far_px(line) for line in lines]
        print(f"{group:10s} ink {U.GROUP_INK[group]} lines {len(lines):3d} verts {len(v):5d} | frames {seen[0]}-{seen[-1]}"
              f" ({len(seen)}) | LTRB px {[round(x) for x in bounds]} tightest {tight} | far px {min(px):.2f}-{max(px):.2f}")
    for value, pairs in label_points(True).items():
        frames = [f for f in FRAMES if label_state(f, pairs)[0] == "full"]
        print(f"value {value} written and fully inside the pane {frames[0]}-{frames[-1]} ({len(frames)} frames)")
    print("\nweights: pen px at the far end @1920 / @960, ink after exposure, energy per length @960")
    for w in U.TIER_PX:
        k = U.INK_WEIGHT[w]
        print(f"  {w}: {U.TIER_PX[w]:.1f} / {U.TIER_PX[w] / 2:.2f} px, ink {k:.2f}"
              f" (strength {U.ink_strength(w, -1.05):.3f} at -1.05 EV), energy {U.TIER_PX[w] / 2 * k:.2f}")
    print("\ncorners from continuity, px @1920 from the top left; error of the drawn point; state")
    ref, drawn = corners()
    for f in CHECK_FRAMES:
        print(f"  frame {f}: " + "+".join(spans(f)))
        for name, q in ref.items():
            (u, v, _), (du, dv, _) = project(f, q), project(f, drawn[name])
            print(f"    {name:24s} ({u:7.1f}, {v:6.1f})  error {math.hypot(u - du, v - dv):5.2f}  {status(f, q)}")
    print("\nvisible digits: state in the drawing pane, cap height and stroke in px @1920 / @960")
    for value, pairs in label_points(True).items():
        for f in LABEL_FRAMES:
            state, height, stroke = label_state(f, pairs)
            print(f"  {f:3d}: {value} {state:7s} height {height:5.1f} / {height / 2:4.1f}  stroke {stroke:4.2f} / {stroke / 2:4.2f}"
                  f"  ({'+'.join(spans(f))})")
    ref, drawn = six_points()
    worst = max(math.hypot(project(f, q)[0] - project(f, drawn[n])[0], project(f, q)[1] - project(f, drawn[n])[1])
                for f in LABEL_FRAMES for n, q in ref.items())
    nominal = max(math.hypot(project(f, q)[0] - project(f, drawn[n])[0], project(f, q)[1] - project(f, drawn[n])[1])
                  for f in LABEL_FRAMES for n, q in ref.items() if n != "waterfall foot front")
    print(f"\nsix reference points vs continuity: max error {nominal:.2f} px before the line offset, "
          f"{worst:.2f} px with the 6 mm lift of the waterfall foot ({', '.join(ref)})")
    a, b, c = snapshot(110), snapshot(81), snapshot(110)
    print(f"110 -> 81 -> 110: state at 110 identical after visiting 81: {a == c}; 81 differs: {a != b}")
    homes = []
    for f in (288, 289, 342, 343, 352, 432):
        ctx = context("home")
        homes.append(len(U.build(ctx)) + len(ctx["bpy"].data.materials) + len(ctx["bpy"].data.meshes))
    print(f"home at 288 and in the close-up 289-432: datablocks created {sum(homes)}; reveal keys end at {U.REVEAL[1]}")
    print("\npen: position, state of the tip, share of the stone edge drawn")
    pts = edge_samples()
    for f in (60, 66, 67, 70, 73, 76, 78, 81, 82, 86, 90, 92, 94, 96, 100, 104, 108, 109, 110, 115, 122):
        share = sum(U.revealed(U.reveal_alpha(f), v) for _, v in pts) / len(pts)
        tips = pen_tips(f)
        p = U.pen_position(SPEC, f)
        state = status(f, tips[0]) if tips else "-"
        print(f"  {f:3d}: pen ({p[0]:+.3f}, {p[2]:.3f})  tip {state:10s} drawn {share:6.1%}")
    print("\nedges for the 0.92 top: px @1920 from the top left and state")
    isl, frame = C["island"], U.island_frame(C)
    (x0, x1), (y0, y1), top = isl["x"], isl["y"], isl["top_z"]
    marks = {"front edge, free end": (x0, y0, top), "front edge at the cheek": (x1, y0, top),
             "side edge, back end": (x1, y1, top), "stone cheek, foot": (x1, y0, 0.0),
             "cheek inner face, under slab": (x1 - U.WATERFALL, y0, frame["under"]),
             "shadow joint, fronts top": (frame["fronts"][-1][1], frame["front_y"], frame["front_z"][1])}
    for f in LABEL_FRAMES:
        row = []
        for name, q in marks.items():
            u, v, _ = project(f, q)
            row.append(f"{name} ({u:.0f},{v:.0f}) {status(f, q)}")
        print(f"  {f:3d}: " + " | ".join(row))
    gap = min(max(max(lo - p[k], p[k] - hi, 0.0) for k, (lo, hi) in enumerate(box)) or 0.0
              for line in ALL for p in samples(line["points"]) for box in SITE_05.values())
    print(f"\nclosest line to the 05 sample and sheets (round-2 position): {gap:.2f} m")
    soffit, lip = C["soffit_z"], C["cove_start_y"]
    margin = min(soffit - (pose(f)[2] + (p[2] - pose(f)[2]) * (lip - pose(f)[1]) / (p[1] - pose(f)[1]))
                 for f in range(1, 289) for ln in PLAN["services"] for p in ln["points"][::4])
    print(f"light line on the far wall at z={U.continuity(SPEC)['soffit_z'] + U.NICHE_RISE:.2f}: "
          f"lowest clearance under the soffit edge {margin * 1000:.0f} mm over 288 frames")
    print("\nround 4 acceptance (agreed sizes only, no furniture mesh): dimension line seen, value, edge vs stone face")
    pairs = label_points(True)["2600"]
    for f in ACCEPT_FRAMES:
        state, height, _ = label_state(f, pairs)
        print(f"  {f:3d}: dimension line {dimension_share(f):6.1%} | value {state} {height:4.1f} / {height / 2:4.1f} px"
              f" | front edge off the stone face {edge_deviation(f):.3f} px | {'+'.join(spans(f))}")
    seam = [f for f in range(120, 170) if edge_deviation(f) is not None
            and any(status(f, p, "finish") == "visible" for p in stone_edge())]
    print(f"  drawn edge and stone edge on both sides of post 0: frames {seam[0]}-{seam[-1]}, worst deviation "
          f"{max(edge_deviation(f) for f in seam):.3f} px")
    busy = [f for f in range(60, 112) if any(t > f and U.revealed(U.reveal_alpha(f), v) > 0 for _, v, t in construction())]
    print(f"  frames with construction seen before the pen: {len(busy)}")
    pts = label_points()["2600"]
    for model in ("linear", "smooth"):
        whole = [f for f in range(95, 141) if all(phone_window(f, model)[0] <= project(f, q)[0] / W <= phone_window(f, model)[1] for q in pts)]
        print(f"  390x844 crop, object-position {model} 43 % -> 58.8 %: value whole on frames {whole[0]}-{whole[-1]}")
    verts = sum(len(U.mesh_arrays(lines)[0]) for lines in PLAN.values())
    print(f"  mesh: {verts} vertices")
    print("review frames", sorted({FRAMES[0], FRAMES[-1], *CHECK_FRAMES, *ACCEPT_FRAMES, 66, 76, 110, 160}))


if __name__ == "__main__":
    if "--report" in sys.argv:
        report()
    else:
        unittest.main(verbosity=2)
