"""Unit 04 checks without Blender.

A strict bpy mock runs build(ctx) for every stage, then the keyed drive is evaluated and
the headlamps are mirrored in the glass plane y=0 and projected through the contract
camera. Round 2 adds a visibility measure on the built emitters (facing, car body,
posts, both glass layers, image in the wet road), the road shader evaluated against
road_fields(), the continuity binding and a forward / reverse / shuffled order check.
Run `python units/04-street/test_street.py` for the tests or add `--report` for the
tables quoted in NOTES.md. Calculation only: no pixels are rendered, nothing is written.
"""
import ast
import importlib.util
import math
import random
import sys
import types
import unittest
from pathlib import Path

sys.dont_write_bytecode = True
HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT / "core"))
import contract  # noqa: E402

SPEC = contract.SPEC
STATES = SPEC["panes"]["states"]
FRAMES = range(1, SPEC["frames"] + 1)
LENS, SENSOR = SPEC["camera"]["lens"], SPEC["camera"]["sensor"]
SENSOR_H = SENSOR * 9 / 16  # 16:9 frame (README), horizontal sensor fit, no vertical shift


def _load_unit():
    loader = importlib.util.spec_from_file_location("unit04_build", HERE / "build.py")
    module = importlib.util.module_from_spec(loader)
    loader.loader.exec_module(module)
    return module


U = _load_unit()


# ------------------------------------------------------------------ strict bpy mock
# Only attributes and sockets that exist in Blender 4.2-5.x are accepted, so a typo or
# an attempt to touch camera, world, render settings or shared materials fails loudly.

class Strict:
    WRITABLE = frozenset()

    def __setattr__(self, key, value):
        if key.startswith("_") or key in self.WRITABLE:
            object.__setattr__(self, key, value)
        else:
            raise AttributeError(f"mock {type(self).__name__}: {key!r} is not writable")


class Forbidden:
    def __init__(self, kind):
        self._kind = kind

    def new(self, *args, **kwargs):
        raise AssertionError(f"unit 04 must not create {self._kind}")


class IDCollection:
    def __init__(self, factory):
        self._factory, self._items = factory, []

    def new(self, name, *args, **kwargs):
        taken, unique, n = {i.name for i in self._items}, name, 0
        while unique in taken:
            n += 1
            unique = f"{name}.{n:03d}"
        item = self._factory(unique, *args, **kwargs)
        self._items.append(item)
        return item

    def __iter__(self):
        return iter(self._items)

    def __len__(self):
        return len(self._items)


class Socket(Strict):
    WRITABLE = frozenset({"default_value"})

    def __init__(self, node, name, kind, is_output):
        for key, value in (("node", node), ("name", name), ("kind", kind), ("is_output", is_output)):
            object.__setattr__(self, key, value)
        object.__setattr__(self, "default_value", {"RGBA": (0.8, 0.8, 0.8, 1.0), "VECTOR": (0.0, 0.0, 0.0),
                                                   "VALUE": 0.0, "SHADER": None}[kind])

    def __setattr__(self, key, value):
        if key == "default_value":
            if self.kind == "SHADER" or self.is_output:
                raise TypeError(f"{self.name}: no default value to set")
            if self.kind in ("RGBA", "VECTOR"):
                value = tuple(float(v) for v in value)
                if len(value) != (4 if self.kind == "RGBA" else 3):
                    raise ValueError(f"{self.name}: wrong item count {len(value)}")
            else:
                value = float(value)
        super().__setattr__(key, value)


class Sockets:
    def __init__(self, items):
        self._items = items

    def __getitem__(self, key):
        if isinstance(key, int):
            return self._items[key]
        for socket in self._items:
            if socket.name == key:
                return socket
        raise KeyError(key)

    def get(self, key, default=None):
        try:
            return self[key]
        except KeyError:
            return default

    def __iter__(self):
        return iter(self._items)


NODE_TYPES = {
    "ShaderNodeOutputMaterial": ([("Surface", "SHADER"), ("Volume", "SHADER"), ("Displacement", "VECTOR"),
                                  ("Thickness", "VALUE")], [], {"target", "is_active_output"}),
    "ShaderNodeBsdfPrincipled": ([(n, k) for n, k in (
        ("Base Color", "RGBA"), ("Metallic", "VALUE"), ("Roughness", "VALUE"), ("IOR", "VALUE"),
        ("Alpha", "VALUE"), ("Normal", "VECTOR"), ("Weight", "VALUE"), ("Subsurface Weight", "VALUE"),
        ("Subsurface Radius", "VECTOR"), ("Subsurface Scale", "VALUE"), ("Subsurface IOR", "VALUE"),
        ("Subsurface Anisotropy", "VALUE"), ("Specular IOR Level", "VALUE"), ("Specular Tint", "RGBA"),
        ("Anisotropic", "VALUE"), ("Anisotropic Rotation", "VALUE"), ("Tangent", "VECTOR"),
        ("Transmission Weight", "VALUE"), ("Coat Weight", "VALUE"), ("Coat Roughness", "VALUE"),
        ("Coat IOR", "VALUE"), ("Coat Tint", "RGBA"), ("Coat Normal", "VECTOR"), ("Sheen Weight", "VALUE"),
        ("Sheen Roughness", "VALUE"), ("Sheen Tint", "RGBA"), ("Emission Color", "RGBA"),
        ("Emission Strength", "VALUE"), ("Thin Film Thickness", "VALUE"), ("Thin Film IOR", "VALUE"))],
        [("BSDF", "SHADER")], {"distribution", "subsurface_method"}),
    "ShaderNodeEmission": ([("Color", "RGBA"), ("Strength", "VALUE"), ("Weight", "VALUE")],
                           [("Emission", "SHADER")], set()),
    "ShaderNodeTexCoord": ([], [(n, "VECTOR") for n in ("Generated", "Normal", "UV", "Object", "Camera",
                                                         "Window", "Reflection")], {"object", "from_instancer"}),
    "ShaderNodeTexNoise": ([("Vector", "VECTOR")] + [(n, "VALUE") for n in (
        "W", "Scale", "Detail", "Roughness", "Lacunarity", "Offset", "Gain", "Distortion")],
        [("Fac", "VALUE"), ("Color", "RGBA")], {"noise_dimensions", "noise_type", "normalize"}),
    "ShaderNodeValToRGB": ([("Fac", "VALUE")], [("Color", "RGBA"), ("Alpha", "VALUE")], set()),
    "ShaderNodeBump": ([("Strength", "VALUE"), ("Distance", "VALUE"), ("Filter Width", "VALUE"),
                        ("Height", "VALUE"), ("Normal", "VECTOR")], [("Normal", "VECTOR")], {"invert"}),
    "ShaderNodeNewGeometry": ([], [("Position", "VECTOR"), ("Normal", "VECTOR"), ("Tangent", "VECTOR"),
                                   ("True Normal", "VECTOR"), ("Incoming", "VECTOR"), ("Parametric", "VECTOR"),
                                   ("Backfacing", "VALUE"), ("Pointiness", "VALUE"),
                                   ("Random Per Island", "VALUE")], set()),
    "ShaderNodeSeparateXYZ": ([("Vector", "VECTOR")], [("X", "VALUE"), ("Y", "VALUE"), ("Z", "VALUE")], set()),
    "ShaderNodeMath": ([("Value", "VALUE")] * 3, [("Value", "VALUE")], {"operation", "use_clamp"}),
}
MATH_OPERATIONS = {"ADD", "SUBTRACT", "MULTIPLY", "DIVIDE", "MULTIPLY_ADD", "POWER", "LOGARITHM", "SQRT",
                   "INVERSE_SQRT", "ABSOLUTE", "EXPONENT", "MINIMUM", "MAXIMUM", "LESS_THAN", "GREATER_THAN",
                   "SIGN", "COMPARE", "SMOOTH_MIN", "SMOOTH_MAX", "ROUND", "FLOOR", "CEIL", "TRUNC", "FRACT",
                   "MODULO", "FLOORED_MODULO", "WRAP", "SNAP", "PINGPONG", "SINE", "COSINE", "TANGENT", "ARCSINE",
                   "ARCCOSINE", "ARCTANGENT", "ARCTAN2", "SINH", "COSH", "TANH", "RADIANS", "DEGREES"}
RAMP_INTERPOLATIONS = {"EASE", "CARDINAL", "LINEAR", "B_SPLINE", "CONSTANT"}


class ColorRamp(Strict):
    WRITABLE = frozenset({"interpolation", "color_mode", "hue_interpolation"})

    def __init__(self):
        object.__setattr__(self, "interpolation", "LINEAR")
        object.__setattr__(self, "elements", [RampElement(0.0, (0.0, 0.0, 0.0, 1.0)),
                                              RampElement(1.0, (1.0, 1.0, 1.0, 1.0))])

    def __setattr__(self, key, value):
        if key == "interpolation" and value not in RAMP_INTERPOLATIONS:
            raise ValueError(value)
        super().__setattr__(key, value)


class RampElement(Strict):
    WRITABLE = frozenset({"position", "alpha"})

    def __init__(self, position, color):
        object.__setattr__(self, "position", position)
        object.__setattr__(self, "color", color)

    def __setattr__(self, key, value):
        if key == "color":
            value = tuple(float(v) for v in value)
            if len(value) != 4:
                raise ValueError("ramp colour needs RGBA")
            object.__setattr__(self, key, value)
            return
        if key == "position" and not 0.0 <= value <= 1.0:
            raise ValueError("ramp position outside 0..1")
        super().__setattr__(key, value)


class Node(Strict):
    WRITABLE = frozenset({"location", "label", "name", "width", "hide"})

    def __init__(self, tree, bl_idname):
        if bl_idname not in NODE_TYPES:
            raise RuntimeError(f"mock: node type {bl_idname} not modelled")
        ins, outs, extra = NODE_TYPES[bl_idname]
        object.__setattr__(self, "bl_idname", bl_idname)
        object.__setattr__(self, "tree", tree)
        object.__setattr__(self, "_extra", extra)
        object.__setattr__(self, "inputs", Sockets([Socket(self, n, k, False) for n, k in ins]))
        object.__setattr__(self, "outputs", Sockets([Socket(self, n, k, True) for n, k in outs]))
        if bl_idname == "ShaderNodeValToRGB":
            object.__setattr__(self, "color_ramp", ColorRamp())
        if bl_idname == "ShaderNodeMath":
            object.__setattr__(self, "operation", "ADD")
            object.__setattr__(self, "use_clamp", False)

    def __setattr__(self, key, value):
        if key == "operation" and value not in MATH_OPERATIONS:
            raise ValueError(f"math operation {value!r}")
        if key in self._extra:
            object.__setattr__(self, key, value)
        else:
            super().__setattr__(key, value)


class Nodes(list):
    def __init__(self, tree):
        super().__init__()
        self._tree = tree

    def new(self, bl_idname):
        node = Node(self._tree, bl_idname)
        self.append(node)
        return node

    def remove(self, node):
        list.remove(self, node)
        self._tree.links[:] = [l for l in self._tree.links if node not in (l[0].node, l[1].node)]


class Links(list):
    """(from_socket, to_socket) pairs; a new link into an input replaces the old one."""

    def __init__(self, tree):
        super().__init__()
        self._tree = tree

    def new(self, a, b, verify_limits=True):
        if not a.is_output or b.is_output:
            raise ValueError("link must go from an output to an input")
        if a.node not in self._tree.nodes or b.node not in self._tree.nodes:
            raise ValueError("link between foreign nodes")
        self[:] = [l for l in self if l[1] is not b] + [(a, b)]
        return a, b


class NodeTree:
    def __init__(self, with_defaults):
        self.nodes = Nodes(self)
        self.links = Links(self)
        if with_defaults:  # what Blender puts into a fresh node material
            out = self.nodes.new("ShaderNodeOutputMaterial")
            bsdf = self.nodes.new("ShaderNodeBsdfPrincipled")
            self.links.new(bsdf.outputs["BSDF"], out.inputs["Surface"])


class Material(Strict):
    WRITABLE = frozenset({"diffuse_color", "roughness", "metallic"})

    def __init__(self, name, nodes_by_default=False):
        object.__setattr__(self, "name", name)
        object.__setattr__(self, "node_tree", NodeTree(True) if nodes_by_default else None)
        object.__setattr__(self, "_use_nodes", nodes_by_default)

    @property
    def use_nodes(self):
        return self._use_nodes

    def __setattr__(self, key, value):
        if key == "use_nodes":
            if value and self.node_tree is None:
                object.__setattr__(self, "node_tree", NodeTree(True))
            object.__setattr__(self, "_use_nodes", bool(value))
            return
        if key == "diffuse_color" and len(value) != 4:
            raise ValueError("diffuse_color needs RGBA")
        super().__setattr__(key, value)


class LibraryMaterial(Strict):
    """Shared material from unit 07: read-only for unit 04."""

    def __init__(self, name):
        object.__setattr__(self, "name", name)


class Polygons:
    def __init__(self, mesh):
        self._mesh, self.attrs = mesh, {}

    def __len__(self):
        return len(self._mesh.faces)

    def foreach_set(self, attr, seq):
        if attr not in ("material_index", "use_smooth"):
            raise AttributeError(attr)
        seq = list(seq)
        if len(seq) != len(self):
            raise RuntimeError(f"foreach_set {attr}: {len(seq)} values for {len(self)} polygons")
        self.attrs[attr] = seq


class Mesh(Strict):
    def __init__(self, name):
        object.__setattr__(self, "name", name)
        object.__setattr__(self, "vertices", [])
        object.__setattr__(self, "faces", [])
        object.__setattr__(self, "materials", [])
        object.__setattr__(self, "polygons", Polygons(self))

    def from_pydata(self, vertices, edges, faces):
        if self.vertices:
            raise RuntimeError("from_pydata on a filled mesh")
        verts = [tuple(float(c) for c in v) for v in vertices]
        polys = [tuple(int(i) for i in f) for f in faces]
        if edges or any(len(v) != 3 for v in verts):
            raise ValueError("expected xyz vertices and no loose edges")
        for f in polys:
            if len(f) < 3 or len(set(f)) != len(f) or not all(0 <= i < len(verts) for i in f):
                raise ValueError(f"bad face {f}")
        self.vertices.extend(verts)
        self.faces.extend(polys)

    def update(self, calc_edges=False, calc_edges_loose=False):
        return None


class Light(Strict):
    BASE = frozenset({"energy", "color", "shadow_soft_size", "use_shadow", "use_soft_falloff"})

    def __init__(self, name, type):
        if type not in ("POINT", "SUN", "SPOT", "AREA"):
            raise ValueError(type)
        object.__setattr__(self, "name", name)
        object.__setattr__(self, "type", type)
        object.__setattr__(self, "WRITABLE", self.BASE | ({"spot_size", "spot_blend", "show_cone"}
                                                          if type == "SPOT" else set()))

    def __setattr__(self, key, value):
        checks = {"energy": lambda v: v >= 0, "shadow_soft_size": lambda v: v >= 0,
                  "color": lambda v: len(v) == 3 and all(0 <= c <= 1 for c in v),
                  "spot_size": lambda v: math.radians(1) <= v <= math.pi, "spot_blend": lambda v: 0 <= v <= 1}
        if key in checks and not checks[key](value):
            raise ValueError(f"light {key}={value!r} out of range")
        super().__setattr__(key, value)


class Keyframe(Strict):
    WRITABLE = frozenset({"interpolation", "handle_left_type", "handle_right_type"})

    def __init__(self, frame, value):
        object.__setattr__(self, "co", (float(frame), float(value)))
        object.__setattr__(self, "interpolation", "BEZIER")

    def __setattr__(self, key, value):
        if key == "interpolation" and value not in ("CONSTANT", "LINEAR", "BEZIER"):
            raise ValueError(value)
        super().__setattr__(key, value)


class FCurve(Strict):
    WRITABLE = frozenset({"extrapolation"})

    def __init__(self, data_path, index):
        object.__setattr__(self, "data_path", data_path)
        object.__setattr__(self, "array_index", index)
        object.__setattr__(self, "keyframe_points", [])
        object.__setattr__(self, "extrapolation", "CONSTANT")

    def __setattr__(self, key, value):
        if key == "extrapolation" and value not in ("CONSTANT", "LINEAR"):
            raise ValueError(value)
        super().__setattr__(key, value)

    def insert(self, frame, value):
        self.keyframe_points[:] = [k for k in self.keyframe_points if k.co[0] != frame]
        self.keyframe_points.append(Keyframe(frame, value))
        self.update()

    def update(self):
        self.keyframe_points.sort(key=lambda k: k.co[0])

    def evaluate(self, frame):
        pts = self.keyframe_points
        (f0, v0), (fn, vn) = pts[0].co, pts[-1].co
        if frame <= f0 or frame >= fn:
            end, near = (pts[0], pts[1]) if frame <= f0 else (pts[-1], pts[-2])
            segment = min(end, near, key=lambda k: k.co[0])  # the key that starts the end segment
            if self.extrapolation == "LINEAR" and len(pts) > 1 and segment.interpolation == "LINEAR":
                slope = (end.co[1] - near.co[1]) / (end.co[0] - near.co[0])
                return end.co[1] + slope * (frame - end.co[0])
            return end.co[1]  # constant, or Bezier ends with auto-clamped (flat) handles
        for a, b in zip(pts, pts[1:]):
            if a.co[0] <= frame <= b.co[0]:
                u = (frame - a.co[0]) / (b.co[0] - a.co[0])
                if a.interpolation == "CONSTANT":
                    return a.co[1]
                if a.interpolation == "BEZIER":
                    u = u * u * (3 - 2 * u)  # flat auto-clamped handles of a two-key curve
                return a.co[1] + (b.co[1] - a.co[1]) * u
        raise AssertionError("unreachable")


class FCurves(list):
    def find(self, data_path, index=0):
        return next((c for c in self if c.data_path == data_path and c.array_index == index), None)


class LegacyAction:
    def __init__(self, name):
        self.name, self.fcurves = name, FCurves()


class LayeredAction:
    """4.4+/5.x action: curves live in a channelbag per slot, no action.fcurves."""

    def __init__(self, name):
        self.name, self.bags = name, {}


class AnimData(Strict):
    WRITABLE = frozenset({"action"})


class LayeredAnimData(Strict):
    WRITABLE = frozenset({"action", "action_slot"})


ANIM_PATHS = ("location", "rotation_euler", "scale")
VISIBILITY = {"visible_camera", "visible_diffuse", "visible_glossy", "visible_transmission",
              "visible_volume_scatter", "visible_shadow"}


class Obj(Strict):
    WRITABLE = frozenset({"parent", "empty_display_type", "empty_display_size", "hide_render",
                          "hide_viewport", *ANIM_PATHS, *VISIBILITY})

    def __init__(self, name, data, layered):
        for key, value in (("name", name), ("data", data), ("animation_data", None), ("parent", None),
                           ("_props", {}), ("_layered", layered), ("location", [0.0] * 3),
                           ("rotation_euler", [0.0] * 3), ("scale", [1.0] * 3)):
            object.__setattr__(self, key, value)
        for key in VISIBILITY:
            object.__setattr__(self, key, True)

    def __setattr__(self, key, value):
        if key in ANIM_PATHS:
            value = [float(v) for v in value]
            if len(value) != 3:
                raise ValueError(key)
        if key.startswith("empty_") and self.data is not None:
            raise AttributeError("empty display settings on a non-empty object")
        if key == "empty_display_type" and value not in ("PLAIN_AXES", "ARROWS", "SINGLE_ARROW", "CIRCLE",
                                                          "CUBE", "SPHERE", "CONE", "IMAGE"):
            raise ValueError(value)
        if key == "parent" and value is not None and not isinstance(value, Obj):
            raise TypeError("parent must be an object")
        super().__setattr__(key, value)

    def __setitem__(self, key, value):
        self._props[key] = value

    def __getitem__(self, key):
        return self._props[key]

    def keyframe_insert(self, data_path, index=-1, frame=None, group="", options=frozenset(), keytype="KEYFRAME"):
        if data_path not in ANIM_PATHS or frame is None:
            raise AssertionError("explicit frame and a transform path are expected")
        if self.animation_data is None:
            if self._layered:
                anim = LayeredAnimData()
                action, slot = LayeredAction(self.name + "Action"), ("OB", self.name)
                action.bags[slot] = types.SimpleNamespace(fcurves=FCurves())
                object.__setattr__(anim, "action", action)
                object.__setattr__(anim, "action_slot", slot)
            else:
                anim = AnimData()
                object.__setattr__(anim, "action", LegacyAction(self.name + "Action"))
            object.__setattr__(self, "animation_data", anim)
        curves = all_fcurves(self)
        for i in (range(3) if index == -1 else [index]):
            curve = curves.find(data_path, i)
            if curve is None:
                curve = FCurve(data_path, i)
                curves.append(curve)
            curve.insert(frame, getattr(self, data_path)[i])
        return True


def all_fcurves(obj):
    anim = obj.animation_data
    if anim is None:
        return FCurves()
    action = anim.action
    return action.bags[anim.action_slot].fcurves if isinstance(action, LayeredAction) else action.fcurves


class ObjectLinks(list):
    def link(self, obj):
        if obj in self:
            raise RuntimeError(f"{obj.name} already linked")
        self.append(obj)


class Collection(Strict):
    def __init__(self, name):
        object.__setattr__(self, "name", name)
        object.__setattr__(self, "objects", ObjectLinks())


class Render(Strict):
    def __init__(self, fps=60, fps_base=1.0):
        object.__setattr__(self, "fps", fps)
        object.__setattr__(self, "fps_base", fps_base)


class Scene(Strict):
    def __init__(self, fps=60):
        object.__setattr__(self, "render", Render(fps))
        object.__setattr__(self, "frame_start", 1)
        object.__setattr__(self, "frame_end", SPEC["frames"])


class MockBpy:
    def __init__(self, layered=True, nodes_by_default=True):
        self.data = types.SimpleNamespace(
            meshes=IDCollection(Mesh),
            objects=IDCollection(lambda name, data: Obj(name, data, layered)),
            lights=IDCollection(Light),
            materials=IDCollection(lambda name: Material(name, nodes_by_default)),
            **{kind: Forbidden(kind) for kind in ("cameras", "worlds", "curves", "texts", "images", "collections",
                                                  "node_groups", "actions", "scenes", "fonts")})


def channelbag_module():
    bpy_extras = types.ModuleType("bpy_extras")
    anim_utils = types.ModuleType("bpy_extras.anim_utils")
    anim_utils.action_get_channelbag_for_slot = lambda action, slot: action.bags.get(slot)
    bpy_extras.anim_utils = anim_utils
    return {"bpy_extras": bpy_extras, "bpy_extras.anim_utils": anim_utils}


def run_build(stage, layered=True, nodes_by_default=True, overrides=None, fps=60, spec=SPEC):
    saved = {k: sys.modules.get(k) for k in ("bpy_extras", "bpy_extras.anim_utils")}
    sys.modules.update(channelbag_module() if layered else {k: None for k in saved})
    try:
        bpy = MockBpy(layered, nodes_by_default)
        ctx = dict(bpy=bpy, scene=Scene(fps), stage=stage, spec=spec, collection=Collection("04-street"),
                   materials={k: LibraryMaterial(k) for k in SPEC["materials"]}, lots=SPEC["example_lots"],
                   root=ROOT)
        U.build(ctx, overrides)
        ctx["overrides"] = overrides  # for the measuring helpers, after build() has run
    finally:
        for key, module in saved.items():
            if module is None:
                sys.modules.pop(key, None)
            else:
                sys.modules[key] = module
    return ctx


def dump(ctx):
    """Canonical text of everything the unit created, for stage-to-stage comparison."""
    bpy, lines = ctx["bpy"], []
    for o in ctx["collection"].objects:
        keys = [(c.data_path, c.array_index, c.extrapolation, [(k.co, k.interpolation) for k in c.keyframe_points])
                for c in all_fcurves(o)]
        lines.append(repr((o.name, getattr(o.data, "name", None), getattr(o.parent, "name", None), o.location,
                           o.rotation_euler, o.scale, sorted((k, getattr(o, k)) for k in VISIBILITY),
                           sorted(o._props.items()), keys)))
    for m in bpy.data.meshes:
        lines.append(repr((m.name, m.vertices, m.faces, sorted(m.polygons.attrs.items()),
                           [x.name for x in m.materials])))
    for light in bpy.data.lights:
        lines.append(repr(sorted((k, v) for k, v in vars(light).items() if k != "WRITABLE")))
    for mat in bpy.data.materials:
        tree = mat.node_tree
        nodes = [(n.bl_idname, [(s.name, s.default_value) for s in n.inputs],
                  [(e.position, e.color) for e in getattr(getattr(n, "color_ramp", None), "elements", [])])
                 for n in tree.nodes]
        links = [(a.node.bl_idname, a.name, b.node.bl_idname, b.name) for a, b in tree.links]
        lines.append(repr((mat.name, mat.diffuse_color, nodes, links)))
    return "\n".join(lines)


# --------------------------------------------------------------- evaluation helpers

def channel(obj, path, index, frame):
    curve = all_fcurves(obj).find(path, index)
    return curve.evaluate(frame) if curve else getattr(obj, path)[index]


def matmul(a, b):
    return [[sum(a[i][k] * b[k][j] for k in range(4)) for j in range(4)] for i in range(4)]


def local_matrix(obj, frame):
    (x, y, z), (rx, ry, rz), (sx, sy, sz) = ([channel(obj, p, i, frame) for i in range(3)] for p in ANIM_PATHS)
    cx, sx_, cy, sy_, cz, sz_ = math.cos(rx), math.sin(rx), math.cos(ry), math.sin(ry), math.cos(rz), math.sin(rz)
    r = [[cz * cy, cz * sy_ * sx_ - sz_ * cx, cz * sy_ * cx + sz_ * sx_],   # Rz . Ry . Rx (Euler XYZ)
         [sz_ * cy, sz_ * sy_ * sx_ + cz * cx, sz_ * sy_ * cx - cz * sx_],
         [-sy_, cy * sx_, cy * cx]]
    return [[r[0][0] * sx, r[0][1] * sy, r[0][2] * sz, x], [r[1][0] * sx, r[1][1] * sy, r[1][2] * sz, y],
            [r[2][0] * sx, r[2][1] * sy, r[2][2] * sz, z], [0.0, 0.0, 0.0, 1.0]]


def world_matrix(obj, frame):
    m = local_matrix(obj, frame)
    return matmul(world_matrix(obj.parent, frame), m) if obj.parent else m


def apply(m, p, w=1.0):
    return tuple(m[i][0] * p[0] + m[i][1] * p[1] + m[i][2] * p[2] + m[i][3] * w for i in range(3))


def objects(ctx):
    return {o.name: o for o in ctx["collection"].objects}


def world_vertices(obj, frame):
    m = world_matrix(obj, frame)
    return [apply(m, v) for v in obj.data.vertices]


def project(frame, point):
    """Normalised screen position (x right, y up) of a world point seen by the contract camera."""
    cx, cy, cz, shift = contract.pose(frame)
    x, y, z = point
    depth = y - cy
    return 0.5 - shift + (x - cx) * LENS / (depth * SENSOR), 0.5 + (z - cz) * LENS / (depth * SENSOR_H)


def mirror(point):
    return point[0], -point[1], point[2]


def reflection(frame, point):
    """Screen position of the image of a street point in the glass plane y=0."""
    return project(frame, mirror(point))


def glass_hit(frame, point):
    cx, cy, cz, _ = contract.pose(frame)
    mx, my, mz = mirror(point)
    s = -cy / (my - cy)
    return cx + s * (mx - cx), cz + s * (mz - cz)


def state_at(frame, sx):
    for state, (a, b) in contract.spans(frame).items():
        if a <= sx < b or (b == 1.0 and sx == 1.0):
            return state
    return None


def post_hidden(frame, sx):
    half = SPEC["panes"]["post_width"] / 2 * LENS / (-contract.pose(frame)[1] * SENSOR)
    return any(abs(sx - contract.screen_x(frame, e)) < half for e in SPEC["panes"]["edges"][1:-1])


def front_offset(p):
    """Distance from the headlamp reference point to its front face, along the drive."""
    if p["headlamp_style"] == "box":
        return U.HEADLAMP_HALF[0]
    return max(x for x, _ in U.DIFFUSER_PLAN) - U.GLINT_LOCAL[0][0]


def on_screen(s):
    return 0.0 <= s[0] <= 1.0 and 0.0 <= s[1] <= 1.0


def track(ctx, frames=FRAMES):
    """Per frame: world centres of both headlamp lenses and their reflections."""
    obs = objects(ctx)
    rows = []
    for f in frames:
        lamps = [apply(world_matrix(obs[f"04_headlamp_{side}"], f), (0, 0, 0)) for side in "LR"]
        rows.append(dict(frame=f, world=lamps, screen=[reflection(f, p) for p in lamps]))
    return rows


def events(rows):
    """Frames where the visible stage set changes, or where the near reflection changes stage."""
    out, prev_state = [], None
    for row in rows:
        f, s = row["frame"], row["screen"][0]
        state = state_at(f, s[0]) if on_screen(s) else None
        kinds = []
        if f > 1 and set(contract.spans(f)) != set(contract.spans(f - 1)):
            kinds.append("panes " + "+".join(x[0] for x in contract.spans(f)))
        if state and prev_state and state != prev_state:
            kinds.append(f"reflection {prev_state}>{state}")
        if kinds:
            out.append((f, kinds, state))
        prev_state = state or prev_state
    return out


# ----------------------------------------------------------------------- mesh checks

def manifold_errors(verts, faces):
    """Each directed edge once and its reverse once: closed and consistently wound."""
    count = {}
    for f in faces:
        for a, b in zip(f, f[1:] + f[:1]):
            count[(a, b)] = count.get((a, b), 0) + 1
    bad = [e for e, n in count.items() if n != 1 or count.get((e[1], e[0])) != 1]
    return bad


def signed_volume(verts, faces):
    vol = 0.0
    for f in faces:
        a = verts[f[0]]
        for b, c in zip((verts[i] for i in f[1:-1]), (verts[i] for i in f[2:])):
            vol += (a[0] * (b[1] * c[2] - b[2] * c[1]) - a[1] * (b[0] * c[2] - b[2] * c[0])
                    + a[2] * (b[0] * c[1] - b[1] * c[0])) / 6
    return vol


def face_normal(verts, face):
    n = [0.0, 0.0, 0.0]
    for i, j in zip(face, face[1:] + face[:1]):
        (x1, y1, z1), (x2, y2, z2) = verts[i], verts[j]
        n[0] += (y1 - y2) * (z1 + z2)
        n[1] += (z1 - z2) * (x1 + x2)
        n[2] += (x1 - x2) * (y1 + y2)
    return n


def components(faces):
    parent = {}

    def find(i):
        while parent.setdefault(i, i) != i:
            i = parent[i]
        return i

    for f in faces:
        for v in f[1:]:
            parent[find(v)] = find(f[0])
    groups = {}
    for f in faces:
        groups.setdefault(find(f[0]), []).append(f)
    return list(groups.values())


# --------------------------------------------------------------- round 2 measuring
# The round-2 base (main) adds spec.continuity and contract.car_origin/project. On the
# first-round base they are absent: the same values are used from MAIN_CONTINUITY, and
# the contract helpers are compared whenever the running base provides them.

MAIN_CONTINUITY = {"exposure_ev": -1.05, "glass_y": [-0.012, 0.012],
                   "street": {"car_x_frame1": -15.5, "speed_kmh": 20.0, "direction": 1, "lane_y": -24.25,
                              "road_z": -0.45, "curb": 0.15, "street_end_y": -55.0, "first_front_y": -58.0}}
CONTINUITY = SPEC.get("continuity", MAIN_CONTINUITY)
SPEC2 = dict(SPEC, continuity=CONTINUITY)
GLASS = CONTINUITY.get("glass_y", [0.0])
EXPOSURE = 2 ** CONTINUITY.get("exposure_ev", -1.05)
W, H = 960, 540
F_PX = W * LENS / SENSOR                       # focal length in pixels at 960 wide
REVIEW_FRAMES = (80, 81, 82, 114, 115, 116, 144, 145, 173, 190, 191, 199, 207, 208, 209)
ROUND1 = {"headlamp_style": "box", "headlamp_radiance": 60.0, "lamp_globe_radiance": 10.0, "lamp_power_w": 10.0,
          "beam_power_w": 120.0, "beam_tilt_deg": 2.0,
          "lamp_x0": 2.0, "lamp_far_x0": None, "lamp_far_spacing": None}   # first-round lantern layout
VARIANTS = {"A box (round 1)": ROUND1, "B wrap, no strip": {"strip_radiance": 0.0}, "C wrap + strip": {}}
PRISMS = [(U.BODY_PROFILE, U.BODY_HALF_WIDTH), (U.CABIN_PROFILE, U.CABIN_HALF_WIDTH)]


def luminance(rgb):
    return 0.2126 * rgb[0] + 0.7152 * rgb[1] + 0.0722 * rgb[2]


def uv(frame, point, plane=0.0):
    """Top-left image UV of a street point mirrored in the glass layer y=plane."""
    cx, cy, cz, shift = contract.pose(frame)
    x, y, z = point
    scale = LENS / ((2 * plane - y - cy) * SENSOR)
    return 0.5 - shift + (x - cx) * scale, 0.5 - (z - cz) * scale * (16 / 9)


def px(a, b):
    return math.hypot((a[0] - b[0]) * W, (a[1] - b[1]) * H)


def _inside(pt, poly):
    x, z = pt
    hit = False
    for (x1, z1), (x2, z2) in zip(poly, poly[1:] + poly[:1]):
        if (z1 > z) != (z2 > z) and x < x1 + (z - z1) * (x2 - x1) / (z2 - z1):
            hit = not hit
    return hit


def _crosses(a, b, c, d):
    def side(p, q, r):
        return (q[0] - p[0]) * (r[1] - p[1]) - (q[1] - p[1]) * (r[0] - p[0])
    return (side(a, b, c) > 0) != (side(a, b, d) > 0) and (side(c, d, a) > 0) != (side(c, d, b) > 0)


def blocked(p, q, eps=1e-3):
    """Car-space segment p->q against the body and cabin prisms (exact for y-extrusions)."""
    d = [b - a for a, b in zip(p, q)]
    length = math.sqrt(sum(c * c for c in d))
    for poly, hw in PRISMS:
        if abs(d[1]) < 1e-12:
            if abs(p[1]) > hw:
                continue
            s0, s1 = 0.0, 1.0
        else:
            s0, s1 = sorted(((-hw - p[1]) / d[1], (hw - p[1]) / d[1]))
        s0, s1 = max(s0, eps / length), min(s1, 1.0)
        if s0 >= s1:
            continue
        a = (p[0] + s0 * d[0], p[2] + s0 * d[2])
        b = (p[0] + s1 * d[0], p[2] + s1 * d[2])
        if _inside(a, poly) or _inside(b, poly) or any(
                _crosses(a, b, e0, e1) for e0, e1 in zip(poly, poly[1:] + poly[:1])):
            return True
    return False


def surface_samples(verts, faces, offset, spacing):
    """(point, unit normal, area) on every planar face, a cell grid clipped to the polygon."""
    out = []
    for face in faces:
        pts = [verts[i] for i in face]
        n = face_normal(verts, face)
        norm = math.sqrt(sum(c * c for c in n))
        n = [c / norm for c in n]
        e = [b - a for a, b in zip(pts[0], pts[1])]
        el = math.sqrt(sum(c * c for c in e))
        ax = [c / el for c in e]
        ay = [n[1] * ax[2] - n[2] * ax[1], n[2] * ax[0] - n[0] * ax[2], n[0] * ax[1] - n[1] * ax[0]]
        flat = [(sum((q[k] - pts[0][k]) * ax[k] for k in range(3)), sum((q[k] - pts[0][k]) * ay[k] for k in range(3)))
                for q in pts]
        (u0, u1), (v0, v1) = [(min(c), max(c)) for c in zip(*flat)]
        nu, nv = max(1, math.ceil((u1 - u0) / spacing)), max(1, math.ceil((v1 - v0) / spacing))
        du, dv = (u1 - u0) / nu, (v1 - v0) / nv
        for i in range(nu):
            for j in range(nv):
                s, t = u0 + (i + 0.5) * du, v0 + (j + 0.5) * dv
                if _inside((s, t), flat):
                    q = [pts[0][k] + s * ax[k] + t * ay[k] + offset[k] for k in range(3)]
                    out.append((tuple(q), tuple(n), du * dv))
    return out


def emission_of(material):
    node = next(n for n in material.node_tree.nodes if n.bl_idname == "ShaderNodeEmission")
    return node.inputs["Strength"].default_value * luminance(node.inputs["Color"].default_value[:3])


def emitters(ctx, spacing=0.02):
    """Glowing car parts exactly as built: car-space samples and luminance per part."""
    obs, out = objects(ctx), []
    for name in ("headlamp_L", "headlamp_R", "headlamp_strip_L", "headlamp_strip_R", "taillamp_L", "taillamp_R"):
        obj = obs.get("04_" + name)
        if obj is None:
            continue
        assert obj.parent is obs["04_car"] and obj.rotation_euler == [0.0, 0.0, 0.0]
        out.append(dict(name=name, lum=emission_of(obj.data.materials[0]),
                        samples=surface_samples(obj.data.vertices, obj.data.faces, obj.location, spacing)))
    return out


def car_frame(ctx, frame):
    """car space -> world and world -> car space at a frame, from the keyed root."""
    root = objects(ctx)["04_car"]
    m = world_matrix(root, frame)
    ox, oy, oz = m[0][3], m[1][3], m[2][3]
    c, s = m[0][0], m[1][0]

    def to_world(q):
        return (ox + c * q[0] - s * q[1], oy + s * q[0] + c * q[1], oz + q[2])

    def to_car(w):
        dx, dy = w[0] - ox, w[1] - oy
        return (c * dx + s * dy, -s * dx + c * dy, w[2] - oz)

    return to_world, to_car


def post_band(frame, u):
    k = LENS / (-contract.pose(frame)[1] * SENSOR)
    gaps = [abs(u - contract.screen_x(frame, e)) for e in SPEC["panes"]["edges"][1:-1]]
    if min(gaps) < 0.065 / 2 * k:
        return "core"
    return "profile" if min(gaps) < SPEC["panes"]["post_width"] / 2 * k else None


def look(ctx, frame, parts, plane=0.0):
    """What the camera sees of each glowing part in the glass layer y=plane: facing the
    mirrored camera, not inside or behind the body, on screen; px^2 split by post cover."""
    p = U.settings(ctx.get("overrides"), ctx["spec"])
    to_world, to_car = car_frame(ctx, frame)
    cx, cy, cz, _ = contract.pose(frame)
    eye = (cx, 2 * plane - cy, cz)
    eye_car = to_car(eye)
    report = {}
    for part in parts:
        facing = hidden_body = 0.0
        seen = []
        for q, n, area in part["samples"]:
            v = [a - b for a, b in zip(eye_car, q)]
            dist = math.sqrt(sum(c * c for c in v))
            cos = sum(a * b for a, b in zip(n, v)) / dist
            if cos <= 0:
                continue
            weight = area * cos / dist ** 2 * F_PX ** 2           # projected px^2 at 960 wide
            facing += weight
            if blocked(q, eye_car):
                hidden_body += weight
                continue
            w = to_world(q)
            u, v_ = uv(frame, w, plane)
            if 0.0 <= u <= 1.0 and 0.0 <= v_ <= 1.0:
                seen.append((u, v_, weight, post_band(frame, u), w))
        clear = [s for s in seen if s[3] is None]
        total = sum(s[2] for s in clear)
        centre = (sum(s[0] * s[2] for s in clear) / total, sum(s[1] * s[2] for s in clear) / total) if total else None
        trail = None
        if clear and part["name"].startswith("headlamp"):
            road = []
            for s in clear:                                       # image of the glow in the wet road
                wp = s[4]
                img = (wp[0], wp[1], 2 * p["road_z"] - wp[2])
                k = (eye[2] - p["road_z"]) / (eye[2] - img[2])
                hit = tuple(e + k * (i - e) for e, i in zip(eye, img))
                if not p["road_y"][0] <= hit[1] <= p["road_y"][1]:
                    continue
                if blocked(to_car(hit), eye_car) or blocked(to_car(wp), to_car(hit)):
                    continue
                road.append((uv(frame, img, plane), s[2], hit[1]))
            if road:
                rw = sum(r[1] for r in road)
                trail = dict(uv=(sum(r[0][0] * r[1] for r in road) / rw, sum(r[0][1] * r[1] for r in road) / rw),
                             y=sum(r[2] * r[1] for r in road) / rw,
                             wet=U.road_fields(sum(r[2] * r[1] for r in road) / rw, 0.5, 0.5, p)["wet"])
        us, vs = [s[0] for s in clear], [s[1] for s in clear]
        report[part["name"]] = dict(
            facing=facing, body=hidden_body, post=sum(s[2] for s in seen if s[3]), px2=total, centre=centre,
            length=(max(us) - min(us)) * W if us else 0.0, height=(max(vs) - min(vs)) * H if vs else 0.0,
            weight=total * part["lum"], trail=trail)
    return report


def loudest_globe(ctx, frame, plane=0.0):
    """Largest reflected lantern globe on screen: (px^2, luminance x px^2)."""
    p = U.settings(ctx.get("overrides"), ctx["spec"])
    cx, cy, cz, _ = contract.pose(frame)
    lum = p["lamp_globe_radiance"] * luminance(U.kelvin_rgb(p["lamp_kelvin"]))
    best = (0.0, 0.0)
    for x, y, z in U.lamp_sites(p):
        centre = (x, y, z + p["lamp_height"] + U.GLOBE_RADIUS)
        u, v = uv(frame, centre, plane)
        if 0 <= u <= 1 and 0 <= v <= 1 and post_band(frame, u) is None:
            dist = math.dist((cx, 2 * plane - cy, cz), centre)
            area = math.pi * (U.GLOBE_RADIUS / dist * F_PX) ** 2
            best = max(best, (area, area * lum), key=lambda b: b[1])
    return best


def review_rows(ctx, frames, parts=None):
    parts = parts or emitters(ctx)
    return {f: look(ctx, f, parts) for f in frames}


# Node graph evaluation for the road shader. Noise nodes are fed fixed values by label.
MATH_EVAL = {"ADD": lambda a, b, c: a + b, "SUBTRACT": lambda a, b, c: a - b, "MULTIPLY": lambda a, b, c: a * b,
             "MULTIPLY_ADD": lambda a, b, c: a * b + c, "ABSOLUTE": lambda a, b, c: abs(a),
             "MINIMUM": lambda a, b, c: min(a, b), "MAXIMUM": lambda a, b, c: max(a, b),
             "MODULO": lambda a, b, c: math.fmod(a, b) if b else 0.0, "DIVIDE": lambda a, b, c: a / b if b else 0.0,
             "SQRT": lambda a, b, c: math.sqrt(a) if a > 0 else 0.0}


def as_float(value):
    if isinstance(value, tuple):
        return luminance(value) if len(value) == 4 else sum(value) / len(value)
    return value


def evaluate(tree, socket, env):
    """Value of an output socket; memoised per sample, since layers reuse earlier values."""
    memo = env.setdefault("_memo", {})
    if id(socket) not in memo:
        memo[id(socket)] = _evaluate(tree, socket, env)
    return memo[id(socket)]


def _evaluate(tree, socket, env):
    node = socket.node

    def inp(i):
        target = node.inputs[i]
        link = next((a for a, b in tree.links if b is target), None)
        return evaluate(tree, link, env) if link is not None else target.default_value

    kind = node.bl_idname
    if kind == "ShaderNodeNewGeometry":
        assert socket.name == "Position"
        return env["position"]
    if kind == "ShaderNodeSeparateXYZ":
        return inp(0)["XYZ".index(socket.name)]
    if kind == "ShaderNodeTexNoise":
        assert socket.name == "Fac"
        return env["noise"][node.label]
    if kind == "ShaderNodeMath":
        value = MATH_EVAL[node.operation](*(as_float(inp(i)) for i in range(3)))
        return min(1.0, max(0.0, value)) if node.use_clamp else value
    if kind == "ShaderNodeValToRGB":
        first, last = node.color_ramp.elements
        t = (as_float(inp(0)) - first.position) / (last.position - first.position)
        t = min(1.0, max(0.0, t))
        if node.color_ramp.interpolation == "EASE":
            t = t * t * (3 - 2 * t)
        return tuple(a + (b - a) * t for a, b in zip(first.color, last.color))
    raise NotImplementedError(kind)


def principled_value(material, name, env):
    tree = material.node_tree
    bsdf = next(n for n in tree.nodes if n.bl_idname == "ShaderNodeBsdfPrincipled")
    link = next((a for a, b in tree.links if b is bsdf.inputs[name]), None)
    return as_float(evaluate(tree, link, env))


def sound_rows(spec=SPEC2):
    """Real time and world position of the car for unit 12; listener is the camera."""
    p = U.settings(None, spec)
    rows = []
    for f in (1, 61, 121, 145, 181, 190.51, 199, 241, 288):
        x, y, z = U.car_origin(f, p, spec)
        cx, cy, cz, _ = contract.pose(f)
        d = math.dist((x, y, z), (cx, cy, cz))
        d2 = math.dist(U.car_origin(f + 0.5, p, spec), contract.pose(f + 0.5)[:3])
        d1 = math.dist(U.car_origin(f - 0.5, p, spec), contract.pose(f - 0.5)[:3])
        rows.append(dict(frame=f, t=(f - 1) / spec["fps"], sample=round((f - 1) / spec["fps"] * 48000),
                         x=x, y=y, z=z, dist=d, azimuth=math.degrees(math.atan2(x - cx, y - cy)),
                         radial=(d2 - d1) * spec["fps"]))
    return rows


# --------------------------------------------------------------- round 3 measuring
# Close-up 289..432 and the gold sphere. core/extension.py exists only on the round-3 base;
# the same formulas from tasks/round-three are kept here and compared when it is present.

try:
    import extension  # noqa: E402  (round-3 base only)
    extension.camera_at(1)
except Exception:  # first-round base: no module, or no continuity in the spec
    extension = None

CLOSEUP = dict(A=None, B=(3.465, 1.842, 1.36), H=(3.40, 2.38, 1.34), radius=0.085, end_lens=51.0,
               arc=(-0.30, 0.09), hold=288, last=432)
ACCEPT = (81, 115, 144, 173, 191, 199, 208, 279, 288, 289, 352, 432)
ROUND2_LAYOUT = {"lamp_x0": 2.0, "lamp_far_x0": None, "lamp_far_spacing": None}
ROUND2_ROAD = {"dry": 0.24}                     # and no puddle or packed stretch
GLASS_RT = 0.04 + 0.04 * 0.92 ** 2              # two uncoated layers near normal incidence
BUMP_SIGMA = 0.02                               # rad, estimate of the aggregate bump's normal spread


def _unit(v):
    n = math.sqrt(sum(c * c for c in v))
    return tuple(c / n for c in v)


def closeup_camera(frame):
    """(eye, forward, shift, lens mm) for 1..432; contract pose up to the hold."""
    c = CLOSEUP
    if frame <= c["hold"]:
        x, y, z, shift = contract.pose(frame)
        return (x, y, z), (0.0, 1.0, 0.0), shift, float(LENS)
    a = contract.pose(c["hold"])[:3]
    t = (frame - c["hold"]) / (c["last"] - c["hold"])
    u = t * t * t * (10 + t * (6 * t - 15))
    d0, d1 = math.dist(a, c["H"]), math.dist(c["B"], c["H"])
    p = (d0 - d0 * math.exp(math.log(d1 / d0) * u)) / (d0 - d1)
    x, y, z = (q + (r - q) * p for q, r in zip(a, c["B"]))
    bend = math.sin(math.pi * p) ** 2
    eye = (x + c["arc"][0] * bend, y, z + c["arc"][1] * bend)
    blend = 1 - (1 - u) ** 4
    aim = _unit(tuple(h - e for h, e in zip(c["H"], eye)))
    fwd = _unit(tuple(q + (r - q) * blend for q, r in zip((0.0, 1.0, 0.0), aim)))
    return eye, fwd, contract.pose(c["hold"])[3] * (1 - blend), LENS + (c["end_lens"] - LENS) * u


def _basis(fwd):
    right = _unit((fwd[1], -fwd[0], 0.0))       # cross(fwd, +Z)
    up = (right[1] * fwd[2] - right[2] * fwd[1], right[2] * fwd[0] - right[0] * fwd[2],
          right[0] * fwd[1] - right[1] * fwd[0])
    return right, up


def project_any(frame, point, plane=None):
    """Top-left UV through the camera of any frame; plane mirrors the point in glass y=plane."""
    eye, fwd, shift, lens = closeup_camera(frame)
    if plane is not None:
        point = (point[0], 2 * plane - point[1], point[2])
    right, up = _basis(fwd)
    d = [p - e for p, e in zip(point, eye)]
    depth = sum(a * b for a, b in zip(fwd, d))
    if depth <= 0:
        return None
    s = lens / (SENSOR * depth)
    return 0.5 - shift + sum(a * b for a, b in zip(right, d)) * s, 0.5 - sum(a * b for a, b in zip(up, d)) * s * 16 / 9


def sphere_ray(frame, u, v):
    """Pixel ray reflected by the ideal gold sphere: (hit, direction) or None."""
    eye, fwd, shift, lens = closeup_camera(frame)
    right, up = _basis(fwd)
    s = SENSOR / lens
    inc = _unit(tuple(a + s * ((u - 0.5 + shift) * b + (0.5 - v) * c / (16 / 9)) for a, b, c in zip(fwd, right, up)))
    off = [e - h for e, h in zip(eye, CLOSEUP["H"])]
    b = sum(a * c for a, c in zip(inc, off))
    disc = b * b - sum(c * c for c in off) + CLOSEUP["radius"] ** 2
    if disc < 0 or b >= 0:
        return None
    k = -b - math.sqrt(disc)
    hit = tuple(e + k * d for e, d in zip(eye, inc))
    n = _unit(tuple(h - c for h, c in zip(hit, CLOSEUP["H"])))
    dn = sum(a * c for a, c in zip(inc, n))
    return hit, tuple(d - 2 * dn * c for d, c in zip(inc, n))


def ball_image(frame, target):
    """UV on the sphere that reflects target, the ray's crossing of the glass plane y=0, and
    whether it passes clear glass between the opaque profiles (calculation, ideal mirror)."""
    def miss(u, v):
        r = sphere_ray(frame, u, v)
        if r is None:
            return 9.0, None
        hit, d = r
        to = _unit(tuple(t - h for t, h in zip(target, hit)))
        return math.acos(max(-1.0, min(1.0, sum(a * b for a, b in zip(d, to))))), r
    best = min(((miss(0.3 + 0.4 * i / 40, 0.3 + 0.4 * j / 40)[0], 0.3 + 0.4 * i / 40, 0.3 + 0.4 * j / 40)
                for i in range(41) for j in range(41)))
    _, u, v = best
    step = 0.01
    for _ in range(40):
        u, v = min((miss(u + du, v + dv)[0], u + du, v + dv)
                   for du in (-step, 0, step) for dv in (-step, 0, step))[1:]
        step /= 2
    err, (hit, d) = miss(u, v)
    s = -hit[1] / d[1] if d[1] < 0 else None
    cross = tuple(h + s * c for h, c in zip(hit, d)) if s else None
    edges = SPEC["panes"]["edges"]
    clear = bool(cross) and 0.0 < cross[2] < 2.80 and any(
        a + SPEC["panes"]["post_width"] / 2 < cross[0] < b - SPEC["panes"]["post_width"] / 2
        for a, b in zip(edges, edges[1:]))
    return dict(uv=(u, v), error=err, cross=cross, clear=clear)


def lamp_faces(ctx):
    """Glowing faces of the headlamps in car space: (part, centre, unit normal, area, luminance)."""
    obs, out = objects(ctx), []
    for name in ("headlamp_L", "headlamp_strip_L", "headlamp_R", "headlamp_strip_R"):
        obj = obs.get("04_" + name)
        if obj is None:
            continue
        lum, verts = emission_of(obj.data.materials[0]), obj.data.vertices
        for face in obj.data.faces:
            n = face_normal(verts, face)
            area = math.sqrt(sum(c * c for c in n)) / 2
            centre = tuple(sum(verts[i][k] for i in face) / len(face) + obj.location[k] for k in range(3))
            out.append((name, centre, tuple(c / (2 * area) for c in n), area, lum))
    return out


def trail_map(ctx, frame, fields=None, step=0.05, half=1.2, y_span=(-22.0, -12.1), keep_posts=False):
    """Calculated image of the glowing lamp faces in the wet road, seen in the pane: GGX with
    the road roughness at each road point, broadened by the aggregate bump (none in water)
    and by the face's own angular size, never brighter than Fresnel x source. Pixels behind
    an opaque profile are dropped unless keep_posts. Returns {pixel at 960x540: {part:
    linear value after glass and AgX exposure}}. Not a render."""
    p = U.settings(ctx.get("overrides"), ctx["spec"])
    to_world, to_car = car_frame(ctx, frame)
    cx, cy, cz, _ = contract.pose(frame)
    eye = (cx, -cy, cz)
    zr = p["road_z"]
    fields = fields or (lambda x, y: U.road_fields(y, 0.5, 0.5, p, x))
    faces = [(name, to_world(c), c, n, a, lum) for name, c, n, a, lum in lamp_faces(ctx) if lum > 0]
    glint = to_world(U.headlamp_local(p)[0])
    img = (glint[0], glint[1], 2 * zr - glint[2])
    xc = eye[0] + (eye[2] - zr) / (eye[2] - img[2]) * (img[0] - eye[0])
    f0 = ((U.ROAD["ior"] - 1) / (U.ROAD["ior"] + 1)) ** 2
    out = {}
    for i in range(-round(half / step), round(half / step) + 1):
        x = xc + i * step
        for j in range(round((y_span[1] - y_span[0]) / step) + 1):
            y = y_span[0] + j * step
            road = (x, y, zr)
            fl = fields(x, y)
            alpha = fl["roughness"] ** 2
            wo = _unit(tuple(e - r for e, r in zip(eye, road)))
            values = {}
            for name, fc, centre, n, area, lum in faces:
                d = [f - r for f, r in zip(fc, road)]
                dist = math.sqrt(sum(c * c for c in d))
                wi = [c / dist for c in d]
                cos_e = -sum(a * b for a, b in zip(n, wi))
                if cos_e <= 0 or wi[2] <= 0 or blocked(centre, to_car(road)):
                    continue
                src = math.sqrt(area * cos_e / math.pi) / dist
                sig = BUMP_SIGMA * (1 - fl.get("water", 0.0))
                a = math.sqrt(alpha * alpha + sig * sig + src * src)
                h = _unit(tuple(p_ + q for p_, q in zip(wi, wo)))
                a2 = a * a
                dterm = a2 / (math.pi * (h[2] ** 2 * (a2 - 1) + 1) ** 2)
                fres = f0 + (1 - f0) * (1 - max(0.0, sum(p_ * q for p_, q in zip(wo, h)))) ** 5

                def g1(w):
                    c2 = max(1e-9, w[2] * w[2])
                    return 2 / (1 + math.sqrt(1 + a2 * (1 - c2) / c2))
                brdf = dterm * fres * g1(wi) * g1(wo) / (4 * wi[2] * wo[2])
                value = min(brdf * lum * area * cos_e * wi[2] / dist ** 2, fres * lum)
                values[name] = values.get(name, 0.0) + value
            if not values:
                continue
            u, v = uv(frame, road)
            if 0 <= u <= 1 and 0 <= v <= 1 and (keep_posts or post_band(frame, u) is None):
                cell = out.setdefault((int(u * W), int(v * H)), {})
                for name, value in values.items():
                    cell[name] = max(cell.get(name, 0.0), value * GLASS_RT * EXPOSURE)
    return out


def trail_runs(tmap, threshold=0.03):
    """Lit pixels, vertical extent, separate vertical runs and peak of a trail map."""
    lit = {k: sum(v.values()) for k, v in tmap.items() if sum(v.values()) >= threshold}
    if not lit:
        return dict(px=0, length=0, runs=[], peak=0.0, x=None, y=None)
    rows = sorted({k[1] for k in lit})
    runs, start = [], rows[0]
    for a, b in zip(rows, rows[1:] + [None]):
        if b != a + 1:
            runs.append(a - start + 1)
            start = b
    xs = [k[0] for k in lit]
    return dict(px=len(lit), length=rows[-1] - rows[0] + 1, runs=runs, peak=max(lit.values()),
                x=(min(xs), max(xs)), y=(rows[0], rows[-1]))


def trail_part(tmap, part, threshold=0.03):
    """Centre, main-axis angle (degrees, 90 = vertical) and length of one part's image."""
    pts = [(k, v[part]) for k, v in tmap.items() if v.get(part, 0.0) >= threshold]
    if not pts:
        return None
    w = sum(v for _, v in pts)
    mx = sum(k[0] * v for k, v in pts) / w
    my = sum(k[1] * v for k, v in pts) / w
    sxx = sum((k[0] - mx) ** 2 * v for k, v in pts) / w
    syy = sum((k[1] - my) ** 2 * v for k, v in pts) / w
    sxy = sum((k[0] - mx) * (k[1] - my) * v for k, v in pts) / w
    lam = (sxx + syy) / 2 + math.sqrt(((sxx - syy) / 2) ** 2 + sxy ** 2)
    return dict(centre=(mx, my), angle=abs(0.5 * math.degrees(math.atan2(2 * sxy, sxx - syy))),
                length=4 * math.sqrt(lam), peak=max(v for _, v in pts))


def with_round2_road(fn):
    """Evaluate fn with the round-2 road: dry asphalt roughness 0.24, no puddle or packed ruts."""
    return fn(lambda ctx: (lambda x, y: round3_road_fields(y, 0.5, 0.5, U.settings(ctx.get("overrides"), ctx["spec"]),
                                                            dry=ROUND2_ROAD["dry"])))


def round3_fields(ctx):
    p = U.settings(ctx.get("overrides"), ctx["spec"])
    return lambda x, y: round3_road_fields(y, 0.5, 0.5, p, x)


# --------------------------------------------------------------- round 4 measuring
# Round 4 asks for one readable trail under the proof settings of core/proof.py: 10 samples,
# denoiser, glossy bounces 3, sample_clamp_indirect 3.0. The street is seen only in the glass,
# so every road sample is an indirect one (the glass is bounce 0); Cycles picks the glass
# reflection with probability about 0.074 at full weight, so a road sample brighter than the
# clamp loses the excess. ROUND3_ROAD keeps the round-3 road (1b680ff), operation for
# operation, as the "before" of the round-4 comparisons.

ROUND3_ROAD = {
    "albedo": {"dry": 0.042, "rut": 0.020, "snow": 0.55, "grain": 0.02, "water": 0.015, "rim": 0.12, "packed": 0.45},
    "roughness": {"dry": 0.16, "rut": 0.06, "snow": 0.85, "grain": 0.08, "water": 0.02, "rim": 0.60, "packed": 0.90},
    "puddle": {"x": 2.3, "y": -16.9, "ax": 1.3, "ay": 0.7, "rim": 0.12, "soft": 0.03, "jitter": 0.12},
    "packed": {"x0": 3.7, "x1": 6.7, "soft": 0.3, "jitter": 0.4},
}
CLAMP_INDIRECT = 3.0        # core/proof.py; Cycles compares the sum of R, G and B with it
LIGHT_SHARE = 0.3           # assumed share of light-tree picks at the road landing on the near headlamp
SPEC_PICK = 0.96            # share of BSDF samples that take the road's specular lobe
ACCEPT4 = (115, 144, 173, 190, 199, 207, 250, 279)
VISIBLE = 0.005             # clamped estimate, linear: about 1/7 of the clamped lamp image in the glass
TERRACE = (-8.0, 0.0)       # y and z of the terrace edge, the first structure under the reflected rays


def round3_road_fields(y, edge_noise, grain_noise, p, x=None, dry=None):
    """The round-3 road: wet asphalt 0.16 (dry overrides it; 0.24 is the round-2 road), ruts
    0.06, a puddle (water 0.02) with a rough rim and packed-snow ruts. Rut and slush geometry
    are the same in round 4 and are read from build.ROAD."""
    r, g = ROUND3_ROAD, U.ROAD
    rough = dict(r["roughness"], dry=dry) if dry is not None else r["roughness"]
    road_lo, road_hi = p["road_y"]
    lane = (road_hi - road_lo) / 4
    u = math.fmod(y - road_lo, lane)
    d = abs(abs(u - lane / 2) - U.WHEEL_LOCAL[0][1]) + edge_noise * g["rut_wobble"] - g["rut_wobble"] / 2
    wet = 1.0 - U._ease((d - g["rut_core"]) / (g["rut_edge"] - g["rut_core"]))
    curb = min(y - road_lo, road_hi - y)
    margin = edge_noise * g["snow_jitter"] + g["snow_margin"] - g["snow_jitter"] / 2
    snow = 1.0 - U._ease((curb - margin) / (2 * g["snow_soft"]) + 0.5)
    water = rim = inside = 0.0
    if x is not None:
        pud, st = r["puddle"], r["packed"]
        dx = (x - pud["x"]) * (1.0 / pud["ax"])
        dy = (y - pud["y"]) * (1.0 / pud["ay"])
        q = math.sqrt(dx * dx + dy * dy) + (grain_noise * pud["jitter"] + -pud["jitter"] / 2)
        s = 1.0 / (2 * pud["soft"])
        water = 1.0 - U._ease(q * s + (0.5 - s))
        rim_q = 1.0 + pud["rim"] / min(pud["ax"], pud["ay"])
        rim = (1.0 - U._ease(q * s + (0.5 - rim_q * s))) - water
        jit = edge_noise * st["jitter"] + -st["jitter"] / 2
        s2 = 1.0 / (2 * st["soft"])
        inside = ((1.0 - U._ease((jit - x) * s2 + (st["x0"] * s2 + 0.5)))
                  * (1.0 - U._ease((x - jit) * s2 + (0.5 - st["x1"] * s2))))
    packed = wet * inside

    def layered(c):
        v = wet * (c["rut"] - c["dry"]) + c["dry"]
        v = snow * (c["snow"] - c["dry"]) + v
        for mask, key in ((packed, "packed"), (water, "water"), (rim, "rim")):
            v = mask * (c[key] - v) + v
        return (grain_noise * c["grain"] + v) + -c["grain"] / 2

    return dict(wet=wet, snow=snow, packed=packed, water=water, rim=rim, albedo=layered(r["albedo"]),
                roughness=min(1.0, max(0.0, layered(rough))))


def clamp_level(p):
    """sample_clamp_indirect in luminance units for the headlamp colour."""
    rgb = U.kelvin_rgb(p["headlamp_kelvin"])
    return CLAMP_INDIRECT / sum(rgb) * luminance(rgb)


def lamp_patches(ctx, frame, spacing=0.03):
    """Near diffuser and strip in ~3 cm patches, car space: faces turned up and patches the
    body hides from the frame's road image point are left out."""
    p = U.settings(ctx.get("overrides"), ctx["spec"])
    to_world, to_car = car_frame(ctx, frame)
    cx, cy, cz, _ = contract.pose(frame)
    glint = to_world(U.headlamp_local(p)[0])
    img = (glint[0], glint[1], 2 * p["road_z"] - glint[2])
    s = (cz - p["road_z"]) / (cz - img[2])
    target = to_car((cx + s * (img[0] - cx), -cy + s * (img[1] + cy), p["road_z"]))
    out = []
    for part in emitters(ctx, spacing):
        if part["name"] in ("headlamp_L", "headlamp_strip_L"):
            out += [(q, n, a, part["lum"]) for q, n, a in part["samples"] if n[2] <= 0.5 and not blocked(q, target)]
    return out


def trail_estimate(ctx, frame, fields=None, step=0.05, band=(-0.8, 0.4), y_span=(-23.6, -12.0),
                   light_share=LIGHT_SHARE, spacing=0.03):
    """Calculated image of the near headlamp in the wet road, seen in the pane, two ways:
    'clamped' as the proof render estimates it (per road hit one light sample and one GGX
    sample, power-heuristic MIS, each clamped at sample_clamp_indirect, the glass reflection
    taken with probability 0.074) and 'physical' (same lobes, no clamp). Each patch's lobe is
    widened by the aggregate bump and by the patch's own angular size. Road points follow the
    screen column of the lamp (band in metres along X); values are linear after glass and
    -1.05 EV, averaged per 960x540 pixel; pixels behind an opaque profile are dropped.
    Returns (clamped, physical) maps. Not a render."""
    p = U.settings(ctx.get("overrides"), ctx["spec"])
    fields = fields or (lambda x, y: U.road_fields(y, 0.5, 0.5, p, x))
    to_world, _ = car_frame(ctx, frame)
    cx, cy, cz, _ = contract.pose(frame)
    ex, ey, ez = cx, -cy, cz
    zr = p["road_z"]
    lamp = to_world(U.headlamp_local(p)[0])
    patches = [(to_world(q), n, a, lum) for q, n, a, lum in lamp_patches(ctx, frame, spacing)]
    yc = clamp_level(p)
    f0 = ((U.ROAD["ior"] - 1) / (U.ROAD["ior"] + 1)) ** 2
    sums = {}
    for j in range(round((y_span[1] - y_span[0]) / step) + 1):
        y = y_span[0] + j * step
        xc = ex + (lamp[0] - ex) * (y - ey) / (lamp[1] - ey)
        for i in range(round((band[1] - band[0]) / step) + 1):
            x = xc + band[0] + i * step
            u, v = uv(frame, (x, y, zr))
            if not (0 <= u <= 1 and 0 <= v <= 1) or post_band(frame, u) is not None:
                continue
            fl = fields(x, y)
            alpha2 = fl["roughness"] ** 4
            sig2 = (BUMP_SIGMA * (1 - fl.get("water", 0.0))) ** 2
            wo = _unit((ex - x, ey - y, ez - zr))
            seen, total = [], 0.0
            for (qx, qy, qz), n, area, lum in patches:
                dx, dy, dz = qx - x, qy - y, qz - zr
                dist2 = dx * dx + dy * dy + dz * dz
                dist = math.sqrt(dist2)
                wi = (dx / dist, dy / dist, dz / dist)
                cos_e = -(wi[0] * n[0] + wi[1] * n[1] + wi[2] * n[2])
                if cos_e > 0 and wi[2] > 0:
                    seen.append((wi, area * cos_e / dist2, lum, lum * area * cos_e))
                    total += lum * area * cos_e
            terms, physical, hits = [], 0.0, 0.0
            for wi, om, lum, imp in seen:
                a2 = alpha2 + sig2 + om / math.pi
                h = _unit((wi[0] + wo[0], wi[1] + wo[1], wi[2] + wo[2]))
                dterm = a2 / (math.pi * (h[2] * h[2] * (a2 - 1) + 1) ** 2)
                fres = f0 + (1 - f0) * (1 - max(0.0, wo[0] * h[0] + wo[1] * h[1] + wo[2] * h[2])) ** 5
                g1i = 2 / (1 + math.sqrt(1 + a2 * (1 - wi[2] ** 2) / wi[2] ** 2))
                g1o = 2 / (1 + math.sqrt(1 + a2 * (1 - wo[2] ** 2) / wo[2] ** 2))
                brdf_cos = dterm * fres * g1i * g1o / (4 * wo[2])
                contrib = brdf_cos * lum * om
                pick = light_share * imp / total
                p_light, p_bsdf = pick / om, SPEC_PICK * g1o * dterm / (4 * wo[2])
                w_light = p_light ** 2 / (p_light ** 2 + p_bsdf ** 2)
                terms.append((contrib, pick, w_light, p_bsdf * om, brdf_cos / p_bsdf * lum * (1 - w_light)))
                physical += contrib
                hits += p_bsdf * om
            norm = max(1.0, hits)                   # a GGX sample lands on one patch at most
            clamped = sum(pick * min(c / pick * wl, yc) + hit / norm * min(vb, yc) for c, pick, wl, hit, vb in terms)
            cell = sums.setdefault((int(u * W), int(v * H)), [0.0, 0.0, 0])
            cell[0] += clamped
            cell[1] += physical
            cell[2] += 1
    k = GLASS_RT * EXPOSURE
    return ({key: c[0] / c[2] * k for key, c in sums.items()}, {key: c[1] / c[2] * k for key, c in sums.items()})


def smooth3(pix):
    """3x3 mean over computed pixels: about the scale at which the proof denoiser keeps detail."""
    out = {}
    for x, y in {(a + i, b + j) for a, b in pix for i in (-1, 0, 1) for j in (-1, 0, 1)}:
        vals = [pix[(x + i, y + j)] for i in (-1, 0, 1) for j in (-1, 0, 1) if (x + i, y + j) in pix]
        out[(x, y)] = sum(vals) / len(vals)
    return out


def trail_shape(pix, lamp_row, threshold=VISIBLE):
    """Smoothed map -> first/last lit row, length, breaks (dark rows inside), and for the top,
    middle and bottom third: width above threshold, width at half the row's peak, row peak."""
    rows = {}
    for (x, y), v in smooth3(pix).items():
        rows.setdefault(y, {})[x] = v
    lit = sorted(y for y, r in rows.items() if max(r.values()) >= threshold)
    if not lit:
        return dict(length=0, breaks=[], top=None, bottom=None)
    breaks, run = [], 0
    for y in range(lit[0], lit[-1] + 1):
        if y in rows and max(rows[y].values()) >= threshold:
            if run:
                breaks.append(run)
            run = 0
        else:
            run += 1

    def span(y, level):
        xs = [x for x, v in rows[y].items() if v >= level]
        return max(xs) - min(xs) + 1 if xs else 0

    peak = {y: max(rows[y].values()) for y in lit}
    third = max(1, len(lit) // 3)
    parts = (lit[:third], lit[third:-third] or lit, lit[-third:])

    def mean(vals):
        return sum(vals) / len(vals)

    lit_px = [(x, y, v) for y in lit for x, v in rows[y].items() if v >= threshold]
    return dict(length=lit[-1] - lit[0] + 1, top=lit[0], bottom=lit[-1], gap=lit[0] - lamp_row, breaks=breaks,
                width=[mean([span(y, threshold) for y in ys]) for ys in parts],
                fwhm=[mean([span(y, peak[y] / 2) for y in ys]) for ys in parts],
                level=[mean([peak[y] for y in ys]) for ys in parts], peak=max(peak.values()),
                area=len(lit_px), x=sum(x * v for x, _, v in lit_px) / sum(v for _, _, v in lit_px))


ESTIMATES = {}


def estimate4(frame, road="round 4", **kw):
    """Cached trail_estimate on the final build: road 'round 4' (build.py) or 'round 3'."""
    key = (frame, road, tuple(sorted(kw.items())))
    if key not in ESTIMATES:
        fields = round3_fields(FINAL) if road == "round 3" else kw.pop("fields", None)
        ESTIMATES[key] = trail_estimate(FINAL, frame, fields, **kw)
    return ESTIMATES[key]


def lamp_row(frame):
    return uv(frame, U.headlamps(frame, U.settings(None, SPEC2), SPEC2)[0])[1] * H


def light_path(frame, camera=None):
    """lamp -> road -> glass -> lens for the near headlamp: road point (mirror condition),
    glass crossing, height over the terrace edge, image pixels of lamp and road point."""
    p = U.settings(None, SPEC2)
    eye = camera or contract.pose(frame)[:3]
    lamp = U.headlamps(frame, p, SPEC2)[0]
    img = (lamp[0], lamp[1], 2 * p["road_z"] - lamp[2])
    m = (eye[0], -eye[1], eye[2])                        # camera mirrored in the glass
    s = (m[2] - p["road_z"]) / (m[2] - img[2])
    road = (m[0] + s * (img[0] - m[0]), m[1] + s * (img[1] - m[1]), p["road_z"])
    t = -road[1] / (m[1] - road[1])                      # road point -> mirrored camera meets y=0
    glass = (road[0] + t * (m[0] - road[0]), road[2] + t * (m[2] - road[2]))
    t8 = (TERRACE[0] - road[1]) / (m[1] - road[1])
    over = road[2] + t8 * (m[2] - road[2]) - TERRACE[1]
    edges = SPEC["panes"]["edges"]
    half = SPEC["panes"]["post_width"] / 2
    post = next((e for e in edges[1:-1] if abs(glass[0] - e) < half), None)
    return dict(lamp=lamp, road=road, glass=glass, over_terrace=over, post=post,
                dry=U.road_fields(road[1], 0.5, 0.5, p, road[0])["dry"],
                lamp_px=(uv(frame, lamp)[0] * W, uv(frame, lamp)[1] * H),
                road_px=(uv(frame, road)[0] * W, uv(frame, road)[1] * H))


# ---------------------------------------------------------------------------- tests

DEFAULT = {stage: run_build(stage) for stage in STATES}
ROWS = track(DEFAULT["shell"])


class Geometry(unittest.TestCase):
    def test_solids_closed_and_outward(self):
        p = U.settings()
        poles, globes, caps, _ = U.lantern_parts(p)
        x0, x1 = p["street_x"]
        solids = {
            "box": U.box((1, 2, 3), (0.5, 0.2, 0.1)), "body": U.car_body(), "wheel": U.wheel(),
            "pole": U.cylinder_z(0.055, 0, 3.8, 12), "globe": U.uv_sphere(0.16, (0, 0, 4)), "poles": poles,
            "globes": globes, "caps": caps,
            "walk_near": U.slab(x0, x1, [-12.0, -8.0], -0.45, -0.3, [0]),
            "walk_far": U.slab(x0, x1, [-55.0, -30.0, -26.0], -0.45, -0.3, [1, 0]),
        }
        for name, (verts, faces, slots) in solids.items():
            with self.subTest(name):
                self.assertEqual(len(slots), len(faces))
                self.assertEqual(manifold_errors(verts, faces), [])
                for part in components(faces):
                    self.assertGreater(signed_volume(verts, part), 0, "inward winding")

    def test_profiles_and_open_surfaces(self):
        self.assertGreater(U._signed_area(U.BODY_PROFILE), 0)
        self.assertGreater(U._signed_area(U.CABIN_PROFILE), 0)
        verts, faces, slots = U.road_surface(U.settings())
        self.assertTrue(all(face_normal(verts, f)[2] > 0 for f in faces), "road faces must face up")
        self.assertEqual(sorted(set(slots)), [0, 1])

    def test_smooth_only_cylinder_sides(self):
        rim = U.wheel()
        flags = U.side_faces(rim, 1)
        self.assertEqual(sum(flags), 20, "tread quads only")
        for face, smooth in zip(rim[1], flags):
            if smooth:
                self.assertLess(abs(face_normal(rim[0], face)[1]), 1e-9)
        self.assertEqual(U.side_faces(U.cylinder_z(0.055, 0, 3.8, 12), 2), [False, False] + [True] * 12)
        meshes = {m.name: m for m in DEFAULT["home"]["bpy"].data.meshes}
        caps = meshes["04_lamp_caps"].polygons.attrs["use_smooth"]
        self.assertEqual(sum(caps), 16 * len(U.lamp_sites(U.settings())))
        self.assertNotIn("use_smooth", meshes["04_road"].polygons.attrs)

    def test_kelvin(self):
        warm, white, cool = U.kelvin_rgb(2200), U.kelvin_rgb(6504), U.kelvin_rgb(5000)
        self.assertEqual(max(warm), 1.0)
        self.assertTrue(warm[0] > warm[1] > warm[2])
        self.assertTrue(all(c > 0.9 for c in white))
        self.assertTrue(cool[2] > warm[2] and cool[1] > warm[1])


class Build(unittest.TestCase):
    def test_same_in_every_stage_and_repeatable(self):
        ref = dump(DEFAULT["shell"])
        for stage in STATES:
            self.assertEqual(dump(DEFAULT[stage]), ref, stage)
        self.assertEqual(dump(run_build("home")), ref, "second build differs")

    def test_api_variants(self):
        ref = dump(DEFAULT["finish"])
        for layered in (True, False):
            for nodes_by_default in (True, False):
                ctx = run_build("finish", layered, nodes_by_default)
                self.assertEqual(dump(ctx), ref, (layered, nodes_by_default))

    def test_scope(self):
        ctx = DEFAULT["drawing"]
        names = [o.name for o in ctx["collection"].objects]
        self.assertEqual(len(names), len(set(names)))
        self.assertEqual(len(names), len(list(ctx["bpy"].data.objects)), "object not linked to ctx collection")
        for kind in ("objects", "meshes", "lights", "materials"):
            for item in getattr(ctx["bpy"].data, kind):
                self.assertTrue(item.name.startswith("04_") and "." not in item.name, item.name)
        used = {m.name for mesh in ctx["bpy"].data.meshes for m in mesh.materials}
        self.assertTrue({"concrete", "aluminum", "glass"} <= used)
        for mesh in ctx["bpy"].data.meshes:
            slots = mesh.polygons.attrs["material_index"]
            self.assertLess(max(slots), len(mesh.materials), mesh.name)
        lanterns = len(U.lamp_sites(U.settings()))
        # ground 3, lantern meshes 3, one light per lantern, car root + body + 4 wheels
        # + 2 x (diffuser, edge strip, tail, beam); the first-round box style has no strip
        self.assertEqual(len(names), 3 + 3 + lanterns + 1 + 1 + 4 + 8)
        box = run_build("drawing", overrides={"headlamp_style": "box"})
        self.assertEqual(len(box["collection"].objects), len(names) - 2)

    def test_everything_inside_street_domain(self):
        ctx, (lo, hi) = DEFAULT["home"], U.DOMAIN_Y
        for obj in ctx["collection"].objects:
            for f in (1, SPEC["frames"], -30, SPEC["frames"] + 30):  # also motion-blur overscan
                m = world_matrix(obj, f)
                pts = [apply(m, v) for v in obj.data.vertices] if isinstance(obj.data, Mesh) else [apply(m, (0, 0, 0))]
                with self.subTest(obj=obj.name, frame=f):
                    self.assertTrue(all(lo <= p[1] <= hi for p in pts), "outside y=-55..-8")
                    self.assertTrue(all(-3.0 < p[2] < 6.0 for p in pts))

    def test_lights(self):
        ctx = DEFAULT["shell"]
        obs = objects(ctx)
        spots = [o for o in obs.values() if isinstance(o.data, Light) and o.data.type == "SPOT"]
        points = [o for o in obs.values() if isinstance(o.data, Light) and o.data.type == "POINT"]
        self.assertEqual(len(spots), 2)
        self.assertEqual(len(points), len(U.lamp_sites(U.settings())))
        for spot in spots:
            for f in (1, 144, 288):
                m = world_matrix(spot, f)
                aim = apply(m, (0, 0, -1), 0.0)
                self.assertGreater(aim[0] * U.PARAMS["direction"], 0.99, "beam must point along the drive")
                self.assertLess(aim[2], 0.0, "beam must dip toward the road")
        _, globe_geo, _, centres = U.lantern_parts(U.settings())
        globe_obj = obs["04_lamp_globes"]
        self.assertFalse(globe_obj.visible_shadow)
        for light in points:
            pos = apply(world_matrix(light, 1), (0, 0, 0))
            self.assertLess(min(math.dist(pos, c) for c in centres), 1e-9)
            self.assertLess(light.data.shadow_soft_size, U.GLOBE_RADIUS)

    def test_keys_linear_on_contract_frames(self):
        ctx = DEFAULT["finish"]
        obs = objects(ctx)
        animated = [o for o in obs.values() if o.animation_data]
        self.assertEqual(sorted(o.name for o in animated), ["04_car"] + [f"04_wheel_{t}" for t in U.WHEEL_NAMES])
        for obj in animated:
            for curve in all_fcurves(obj):
                self.assertEqual(curve.extrapolation, "LINEAR")
                self.assertEqual([k.co[0] for k in curve.keyframe_points], [1.0, float(SPEC["frames"])])
                self.assertTrue(all(k.interpolation == "LINEAR" for k in curve.keyframe_points))
        p = U.settings()
        root = obs["04_car"]
        for f in FRAMES:
            t = (f - 1) / 60
            self.assertAlmostEqual(channel(root, "location", 0, f), p["car_x_frame1"] + p["speed_kmh"] / 3.6 * t, 9)
            self.assertAlmostEqual(channel(root, "location", 2, f), p["road_z"], 12)

    def test_wheels_roll_without_slip(self):
        obs = objects(DEFAULT["home"])
        root = obs["04_car"]
        for tag in U.WHEEL_NAMES:
            w = obs[f"04_wheel_{tag}"]
            for f in (1, 97, 200, 288):
                travelled = channel(root, "location", 0, f) - channel(root, "location", 0, 1)
                self.assertAlmostEqual(channel(w, "rotation_euler", 1, f) * U.WHEEL_RADIUS, travelled, 9)

    def test_parameters(self):
        base = objects(DEFAULT["shell"])
        moved = run_build("shell", overrides={"road_z": -1.0, "speed_kmh": 40.0})
        obs = objects(moved)
        dz = -1.0 - U.PARAMS["road_z"]
        for name in ("04_road", "04_walk_near", "04_lamp_globes", "04_car_body"):
            a, b = world_vertices(base[name], 1), world_vertices(obs[name], 1)
            self.assertEqual(len(a), len(b))
            self.assertTrue(all(abs(q[2] - p[2] - dz) < 1e-9 for p, q in zip(a, b)), name)
        slope = lambda o: channel(o, "location", 0, 61) - channel(o, "location", 0, 1)
        self.assertAlmostEqual(slope(obs["04_car"]), 2 * slope(base["04_car"]), 9)
        self.assertAlmostEqual(channel(obs["04_car"], "location", 2, 100), -1.0, 12)
        for bad in ({"lane_y": -9.0}, {"lamp_y": (-7.0, -26.6)}, {"speed": 5}, {"direction": 0},
                    {"headlamp_style": "neon"}, {"street_end_y": -60.0}):
            with self.assertRaises((ValueError, KeyError)):
                U.settings(bad)

    def test_scene_fps_is_only_read(self):
        ctx = run_build("home", fps=30)  # mock scene refuses writes; drive still keyed at 60 fps
        self.assertEqual(dump(ctx), dump(DEFAULT["home"]))

    def test_source_has_no_forbidden_calls(self):
        """Code only (docstrings may mention what is avoided): imports, attributes, calls, constants."""
        tree = ast.parse((HERE / "build.py").read_text(encoding="utf8"))
        imports, attrs, calls, consts = set(), set(), set(), set()
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                imports |= {a.name.split(".")[0] for a in node.names}
            elif isinstance(node, ast.ImportFrom):
                imports.add(node.module.split(".")[0])
            elif isinstance(node, ast.Attribute):
                attrs.add(node.attr)
            elif isinstance(node, ast.Call) and isinstance(node.func, ast.Name):
                calls.add(node.func.id)
            elif isinstance(node, ast.Constant) and isinstance(node.value, str):
                consts.add(node.value)
        # round 5: build.py loads its sibling roads.py by file path (importlib, pathlib); test_roads.py
        # checks that this is the only use of both
        self.assertEqual(imports, {"math", "bpy_extras", "importlib", "pathlib"})
        self.assertFalse(attrs & {"ops", "context", "frame_set", "frame_current", "world", "handlers", "camera",
                                  "view_settings", "display_settings", "sequencer_colorspace_settings",
                                  "compositing_node_group", "use_nodes_compositor"})
        self.assertFalse(calls & {"open", "exec", "eval", "compile", "__import__", "input"})
        self.assertFalse(consts & {"FONT", "TEXT", "CAMERA", "CompositorNodeGlare", "SUN"})


class Reflection(unittest.TestCase):
    def test_projection_matches_contract(self):
        for f in FRAMES:
            for e in SPEC["panes"]["edges"]:
                self.assertAlmostEqual(reflection(f, (e, 0.0, 1.2))[0], contract.screen_x(f, e), 12)

    def test_crosses_every_boundary_in_order(self):
        seq = []
        for row in ROWS:
            s = row["screen"][0]
            if on_screen(s):
                state = state_at(row["frame"], s[0])
                if not seq or seq[-1] != state:
                    seq.append(state)
                self.assertTrue(0.25 < s[1] < 0.6, "reflection must stay in the lower middle of the frame")
        self.assertEqual(seq, STATES)
        visible = [r["frame"] for r in ROWS if on_screen(r["screen"][0])]
        self.assertLessEqual(visible[0], 12)
        self.assertGreaterEqual(visible[-1], 276)
        self.assertEqual(len(visible), visible[-1] - visible[0] + 1, "reflection leaves the frame mid-shot")

    def test_continuity_at_state_changes(self):
        sx = {r["frame"]: r["screen"][0][0] for r in ROWS}
        found = events(ROWS)
        crossings = [e for e in found if any(k.startswith("reflection") for k in e[1])]
        self.assertEqual(len(crossings), 3)
        self.assertGreaterEqual(len(found), 9)
        tracks = {stage: track(ctx, [f - 1 for f, _, _ in found] + [f for f, _, _ in found]) for stage, ctx in
                  DEFAULT.items()}
        for f, kinds, _ in found:
            if not 4 <= f <= SPEC["frames"] - 3:
                continue
            steps = [sx[g + 1] - sx[g] for g in range(f - 3, f + 3)]
            mean = sum(steps) / len(steps)
            with self.subTest(frame=f, kinds=kinds):
                for d in steps[2:4]:  # into and out of the event frame
                    self.assertTrue(0.8 < d / mean < 1.25, f"step {d:.5f} vs mean {mean:.5f}")
                self.assertLess(abs(steps[3] - steps[2]), 2e-3)
        for stage, rows in tracks.items():
            self.assertEqual([r["world"] for r in rows], [r["world"] for r in tracks["shell"]], stage)

    def test_reverse_and_preview(self):
        backward = track(DEFAULT["home"], reversed(FRAMES))[::-1]
        self.assertEqual([r["world"] for r in backward], [r["world"] for r in ROWS])
        states_back = []
        for row in reversed(ROWS):
            s = row["screen"][0]
            if on_screen(s):
                st = state_at(row["frame"], s[0])
                if not states_back or states_back[-1] != st:
                    states_back.append(st)
        self.assertEqual(states_back, STATES[::-1])
        v = U.car_speed(U.settings())
        for f in range(1, SPEC["frames"] - 1, 2):  # preview: odd frames played at 30 fps
            dx = ROWS[f + 1]["world"][0][0] - ROWS[f - 1]["world"][0][0]
            self.assertAlmostEqual(dx * 30, v, 9)
        obs = objects(DEFAULT["home"])
        mid = channel(obs["04_car"], "location", 0, 100.5)  # sub-frame (motion blur)
        self.assertAlmostEqual(mid, (channel(obs["04_car"], "location", 0, 100) +
                                     channel(obs["04_car"], "location", 0, 101)) / 2, 12)

    def test_reflection_lies_on_the_glass(self):
        hidden = 0
        for row in ROWS:
            f, s = row["frame"], row["screen"][0]
            if not on_screen(s):
                continue
            xg, zg = glass_hit(f, row["world"][0])
            self.assertTrue(-4.8 < xg < 4.8 and 0.0 < zg < SPEC["room"]["z"][1])
            self.assertAlmostEqual(project(f, (xg, 0.0, zg))[0], s[0], 9)
            hidden += post_hidden(f, s[0])
        self.assertLess(hidden, 15, "reflection must not hide behind posts for long")

    def test_pair_reads_on_approach(self):
        p, pair, gap = U.settings(), 0, 0.0
        for row in ROWS:
            f = row["frame"]
            front = row["world"][0][0] + p["direction"] * front_offset(p)
            facing = p["direction"] * (contract.pose(f)[0] - front) > 0
            if facing and all(on_screen(s) for s in row["screen"]):
                pair += 1
                gap = max(gap, abs(row["screen"][0][0] - row["screen"][1][0]))
        self.assertGreater(pair, 100)
        self.assertGreater(gap, 0.01)

    def test_clears_terrace_edge(self):
        lowest = min(terrace_clearance(ROWS))
        self.assertGreater(lowest, 0.9)
        for obj in DEFAULT["shell"]["collection"].objects:
            self.assertLessEqual(apply(world_matrix(obj, 1), (0, 0, 0))[1], -8.0)


REVIEW = {label: run_build("home", overrides=ov or None, spec=SPEC2) for label, ov in VARIANTS.items()}
FINAL = REVIEW["C wrap + strip"]
FINAL_ROWS = review_rows(FINAL, REVIEW_FRAMES)


def contract_car_origin(frame):
    """core.contract.car_origin on the round-2 base, else the same formula copied from it."""
    if hasattr(contract, "car_origin"):
        return contract.car_origin(frame)
    p, dt = CONTINUITY["street"], (frame - 1) / SPEC["fps"]
    return (p["car_x_frame1"] + p["direction"] * p["speed_kmh"] * dt / 3.6, p["lane_y"], p["road_z"])


class Round2(unittest.TestCase):
    def test_bound_to_continuity_street(self):
        street = CONTINUITY["street"]
        for spec in (SPEC, SPEC2):  # first-round base falls back to identical values
            p = U.settings(None, spec)
            self.assertEqual({k: p[k] for k in U.STREET_KEYS}, {k: street[k] for k in U.STREET_KEYS})
        self.assertEqual(dump(run_build("shell", spec=SPEC)), dump(run_build("shell", spec=SPEC2)))
        moved = dict(SPEC2, continuity=dict(CONTINUITY, street=dict(street, speed_kmh=30.0, car_x_frame1=-20.0)))
        root = objects(run_build("shell", spec=moved))["04_car"]
        self.assertAlmostEqual(channel(root, "location", 0, 1), -20.0, 12)
        self.assertAlmostEqual(channel(root, "location", 0, 61) - channel(root, "location", 0, 1), 30 / 3.6, 9)
        self.assertEqual(U.settings({"speed_kmh": 12.0}, moved)["speed_kmh"], 12.0, "local overrides still win")

    def test_matches_contract_car_origin(self):
        p = U.settings(None, SPEC2)
        root = objects(FINAL)["04_car"]
        for f in FRAMES:
            self.assertEqual(U.car_origin(f, p, SPEC2), contract_car_origin(f))
            for i in range(3):
                self.assertAlmostEqual(channel(root, "location", i, f), contract_car_origin(f)[i], 9)
        self.assertEqual(U.car_origin(1, p, SPEC2), (-15.5, -24.25, -0.45))

    def test_road_graph_is_road_fields(self):
        p = U.settings(None, SPEC2)
        mat = next(m for m in FINAL["bpy"].data.materials if m.name == "04_asphalt")
        kinds = {n.bl_idname for n in mat.node_tree.nodes}
        self.assertIn("ShaderNodeNewGeometry", kinds, "world position: stable metres")
        self.assertNotIn("ShaderNodeTexCoord", kinds)
        # round 3: the road also depends on x; round 4: across the film gradient and through
        # every dry spot, centre and ragged edge
        sweeps = [(x, [p["road_y"][0] + 0.05 * i for i in range(0, 281, 2)]) for x in (-8.0, 2.3, 6.6)]
        for sx, sy, ax, ay in U.ROAD["dry_spots"]:
            sweeps += [(sx + k * ax, [sy + ay * j / 6 for j in range(-9, 10)]) for k in (0.0, 0.8, 1.1)]
        for x, ys in sweeps:
            for y in ys:
                for edge, grain in ((0.0, 0.0), (0.35, 1.0), (0.5, 0.5), (1.0, 0.0)):
                    env = {"position": (x, y, p["road_z"]), "noise": {"04 edge noise": edge, "04 grain noise": grain}}
                    ref = U.road_fields(y, edge, grain, p, x)
                    self.assertAlmostEqual(principled_value(mat, "Base Color", env), ref["albedo"], 12)
                    self.assertAlmostEqual(principled_value(mat, "Roughness", env), ref["roughness"], 12)

    def test_ruts_snow_edge_and_street_end(self):
        p = U.settings(None, SPEC2)
        track = U.WHEEL_LOCAL[0][1]
        for y in (p["lane_y"] - track, p["lane_y"] + track):  # where this car's tyres run
            self.assertEqual(U.road_fields(y, 0.5, 0.5, p)["wet"], 1.0)
        self.assertEqual(U.road_fields(p["lane_y"], 0.5, 0.5, p)["wet"], 0.0)
        wet, dry = U.road_fields(p["lane_y"] - track, 0.5, 0.5, p), U.road_fields(p["lane_y"], 0.5, 0.5, p)
        self.assertLess(wet["albedo"], dry["albedo"])
        self.assertLess(wet["roughness"], dry["roughness"])
        for curb, inward in ((p["road_y"][0], 1), (p["road_y"][1], -1)):
            widths = []
            for edge in (0.0, 1.0):
                d = next(i * 0.01 for i in range(200)
                         if U.road_fields(curb + inward * i * 0.01, edge, 0.5, p)["snow"] < 0.5)
                widths.append(d)
            self.assertGreater(widths[1] - widths[0], 0.4, "ragged slush margin")
        far = objects(FINAL)["04_walk_far"]
        end = [v for v in world_vertices(far, 1) if abs(v[1] - CONTINUITY["street"]["street_end_y"]) < 1e-9]
        self.assertAlmostEqual(max(v[2] for v in end), -0.30, 12)

    def test_wrapped_lamp_geometry(self):
        for sign, ref in zip((1, -1), U.GLINT_LOCAL):
            for part in U.headlamp_parts(sign, ref):
                verts, faces, _ = part
                self.assertEqual(manifold_errors(verts, faces), [])
                self.assertGreater(signed_volume(verts, faces), 0)
        left, right = U.headlamp_parts(1), U.headlamp_parts(-1)
        for a, b in zip(left, right):
            self.assertEqual(sorted((x, -y, z) for x, y, z in a[0]), sorted(b[0]))
        diffuser, strip = left
        self.assertGreater(max(v[1] for v in diffuser[0]), U.BODY_HALF_WIDTH, "side wrap stands proud")
        self.assertGreater(max(v[0] for v in diffuser[0]), max(x for x, z in U.BODY_PROFILE if 0.6 <= z <= 0.76))
        self.assertAlmostEqual(min(v[2] for v in strip[0]) - max(v[2] for v in diffuser[0]), 0.004, 12)
        self.assertEqual(U.WHEEL_LOCAL, ((1.35, 0.78, 0.32), (1.35, -0.78, 0.32), (-1.35, 0.78, 0.32),
                                         (-1.35, -0.78, 0.32)), "track unchanged")

    def test_review_frames(self):
        for f, row in FINAL_ROWS.items():
            near, strip, far = row["headlamp_L"], row["headlamp_strip_L"], row["headlamp_R"]
            with self.subTest(frame=f):
                if f in (144, 145):        # the centre post passes mid-screen at 144.5: physical cover
                    self.assertEqual(near["px2"], 0.0)
                    self.assertGreater(near["post"], 10.0)
                    continue
                self.assertGreater(near["px2"], 15.0)
                self.assertGreater(strip["length"], 20.0, "edge strip reads as a line")
                self.assertGreater(strip["weight"], near["weight"], "thin strip carries the most light")
                self.assertGreater(strip["length"], 10 * max(strip["height"], 1.0), "a line, not a blob")
                self.assertLess(near["length"], strip["length"] / 2, "glint stays compact")
                self.assertGreater(px(near["trail"]["uv"], near["centre"]), 40.0, "wet-road trail separate")
                if f >= 173:               # far lamp behind the body: physical, not a jump
                    self.assertGreater(far["body"], 5 * far["px2"])
        a = review_rows(REVIEW["A box (round 1)"], (114, 115, 116))
        for f, row in a.items():
            self.assertLess(px(row["headlamp_L"]["centre"], row["headlamp_R"]["centre"]), 6.0, "round-1 merge")

    def test_globes_quieter_than_car(self):
        for label, ctx in REVIEW.items():
            parts = emitters(ctx)
            for f in (81, 115, 173, 199, 208):
                row = look(ctx, f, parts)
                ratio = loudest_globe(ctx, f)[1] / sum(v["weight"] for k, v in row.items() if k.startswith("headlamp"))
                with self.subTest(variant=label, frame=f):
                    if label.startswith("C"):
                        self.assertLess(ratio, 0.25)
                    if label.startswith("A"):
                        self.assertGreater(ratio, 0.6)
        light = next(l for l in FINAL["bpy"].data.lights if l.name == "04_lamp_light")
        self.assertEqual(light.color, U.kelvin_rgb(2200))
        globe = next(m for m in FINAL["bpy"].data.materials if m.name == "04_lamp_globe")
        self.assertLessEqual(emission_of(globe) * 3, 10 * luminance(U.kelvin_rgb(2200)))

    def test_animation_is_smooth_and_order_free(self):
        rows = track(FINAL)
        u = [r["screen"][0][0] for r in rows]                         # reference point, keyed motion
        steps = [b - a for a, b in zip(u, u[1:])]
        self.assertLess(max(abs(b - a) for a, b in zip(steps, steps[1:])), 5e-4, "no animation jump")
        frames = list(REVIEW_FRAMES)
        shuffled = frames[:]
        random.Random(SPEC["seed"]).shuffle(shuffled)
        self.assertEqual(review_rows(FINAL, frames[::-1]), FINAL_ROWS)
        self.assertEqual(review_rows(FINAL, shuffled), FINAL_ROWS)
        everything = list(FRAMES)
        random.Random(SPEC["seed"] + 4).shuffle(everything)
        self.assertEqual(sorted(track(FINAL, everything), key=lambda r: r["frame"]), rows)

    def test_glass_layers_do_not_double(self):
        parts = emitters(FINAL)
        for f in (81, 115, 199):
            a = look(FINAL, f, parts, plane=GLASS[0])["headlamp_L"]["centre"]
            b = look(FINAL, f, parts, plane=GLASS[-1])["headlamp_L"]["centre"]
            self.assertLess(px(a, b), 0.5)

    def test_sound_handoff(self):
        rows = sound_rows()
        cross = next(r for r in rows if r["frame"] == 190.51)
        self.assertLess(abs(cross["x"] - contract.pose(190.51)[0]), 0.01, "car passes behind the camera")
        dist = {f: math.dist(U.car_origin(f, U.settings(None, SPEC2), SPEC2), contract.pose(f)[:3]) for f in FRAMES}
        self.assertEqual(min(dist, key=dist.get), 199)


class Round3(unittest.TestCase):
    def test_drive_runs_on_to_432(self):
        """Two keys, linear extrapolation: no stop at 288, no restart after the gesture."""
        obs = objects(FINAL)
        root = obs["04_car"]
        p = U.settings(None, SPEC2)
        xs = [channel(root, "location", 0, f) for f in range(1, 433)]
        for f, x in zip(range(1, 433), xs):
            self.assertAlmostEqual(x, -15.5 + (f - 1) * 20 / (3.6 * 60), 9)
            self.assertAlmostEqual(x, contract_car_origin(f)[0], 9)
            self.assertAlmostEqual(channel(root, "location", 1, f), -24.25, 12)
            self.assertAlmostEqual(channel(root, "location", 2, f), -0.45, 12)
        steps = [b - a for a, b in zip(xs, xs[1:])]
        self.assertLess(max(steps) - min(steps), 1e-9, "constant speed through 288 -> 289")
        for f in (1, 288, 289, 352, 432):
            for i, side in enumerate("LR"):
                lens = apply(world_matrix(obs[f"04_headlamp_{side}"], f), (0, 0, 0))
                want = U.car_to_world(U.GLINT_LOCAL[i], f, p, SPEC2)
                self.assertLess(math.dist(lens, want), 1e-9)
                self.assertLess(math.dist(lens, tuple(o + g for o, g in zip(contract_car_origin(f), U.GLINT_LOCAL[i]))),
                                1e-9)
        wheel = obs["04_wheel_FL"]
        spin = [channel(wheel, "rotation_euler", 1, f) for f in (287, 288, 289)]
        self.assertAlmostEqual(spin[2] - spin[1], spin[1] - spin[0], 12)

    def test_closeup_camera_matches_extension(self):
        self.assertEqual(closeup_camera(288)[0], contract.pose(288)[:3])
        self.assertAlmostEqual(closeup_camera(432)[3], 51.0, 12)
        if extension is None:
            self.skipTest("first-round base: core/extension.py absent, formulas from tasks/round-three used")
        for f in range(1, 433):
            mine, ref = closeup_camera(f), extension.camera_at(f)
            self.assertLess(math.dist(mine[0], ref[0]), 1e-12)
            self.assertLess(math.dist(mine[1], ref[1]), 1e-12)
            self.assertAlmostEqual(mine[2], ref[2], 12)
            self.assertAlmostEqual(mine[3], ref[3], 12)
        for f in (300, 352, 432):
            cu, cv = extension.project_uv(f, CLOSEUP["H"])
            for du, dv in ((0, 0), (0.004, -0.003), (0.47 - cu, 0.47 - cv)):
                a, b = sphere_ray(f, cu + du, cv + dv), extension.reflection_ray(f, cu + du, cv + dv)
                self.assertEqual(a is None, b is None, (f, du, dv))
                if a is not None:
                    self.assertLess(math.dist(a[0], b[0]) + math.dist(a[1], b[1]), 1e-12)

    def test_road_water_rim_packed(self):
        """Round-3 requirement, replaced in round 4 (NOTES, Round 4): the near-mirror puddle and
        the packed-snow ruts are gone from build.py. They stay in round3_road_fields as the
        "before" of the round-4 comparisons and are checked here, so that baseline is still
        the round-3 road."""
        p = U.settings(None, SPEC2)
        self.assertFalse({"puddle", "packed"} & set(U.ROAD), "round 4 removed them")
        pud, st = ROUND3_ROAD["puddle"], ROUND3_ROAD["packed"]
        centre = round3_road_fields(pud["y"], 0.5, 0.5, p, pud["x"])
        self.assertEqual(centre["water"], 1.0)
        self.assertAlmostEqual(centre["roughness"], ROUND3_ROAD["roughness"]["water"], 12)
        edge = round3_road_fields(pud["y"], 0.5, 0.5, p, pud["x"] + pud["ax"] * (1 + pud["rim"] / pud["ay"] / 2))
        self.assertGreater(edge["rim"], 0.5, "rough slush rim around the water")
        self.assertGreater(edge["roughness"], 0.5)
        k = ROUND3_ROAD["roughness"]
        self.assertTrue(k["water"] < k["rut"] < k["dry"] < k["rim"] < k["packed"])
        rut = p["road_y"][0] + 3.5 * 2 + 1.75 - U.WHEEL_LOCAL[0][1]         # lane 3 inner rut
        inside = round3_road_fields(rut, 0.5, 0.5, p, (st["x0"] + st["x1"]) / 2)
        outside = round3_road_fields(rut, 0.5, 0.5, p, st["x1"] + 2.0)
        self.assertGreater(inside["packed"], 0.99)
        self.assertGreater(inside["roughness"], 0.85, "matte packed snow in the rut")
        self.assertLess(outside["roughness"], 0.1, "wet rut beyond the stretch")
        between = round3_road_fields(rut + 0.78, 0.5, 0.5, p, (st["x0"] + st["x1"]) / 2)
        self.assertEqual(between["packed"], 0.0, "only the ruts are packed")
        self.assertEqual(round3_road_fields(-12.2, 0.5, 0.5, p, 2.3)["snow"], 1.0, "front snow edge kept")
        self.assertEqual(U.road_fields(-12.2, 0.5, 0.5, p, 2.3)["snow"], 1.0, "and still there in round 4")
        # round 4 has no standing water: aggregate relief 0.15 on the film, more on a dry spot
        self.assertGreater(U.ROAD["bump_dry"], U.ROAD["bump"])
        mat = next(m for m in FINAL["bpy"].data.materials if m.name == "04_asphalt")
        bump = next(n for n in mat.node_tree.nodes if n.bl_idname == "ShaderNodeBump")
        link = next(a for a, b in mat.node_tree.links if b is bump.inputs["Strength"])
        spot = U.ROAD["dry_spots"][0]
        for x, y, want in ((pud["x"], pud["y"], U.ROAD["bump"]), (spot[0], spot[1], U.ROAD["bump_dry"])):
            env = {"position": (x, y, p["road_z"]), "noise": {"04 edge noise": 0.5, "04 grain noise": 0.5}}
            self.assertAlmostEqual(evaluate(mat.node_tree, link, env), want, 12)

    def test_trail_changes_with_the_surface(self):
        """Round-3 requirement on the round-3 road (the baseline): continuous on wet asphalt,
        sharper on water, broken on packed snow. Round 4 replaces it with
        Round4.test_dry_spots_cut_the_trail on the current road."""
        grid = dict(step=0.05, half=0.9, y_span=(-20.5, -13.5), fields=round3_fields(FINAL))
        wet = trail_runs(trail_map(FINAL, 115, **grid))
        water = trail_runs(trail_map(FINAL, 173, **grid))
        packed = trail_runs(trail_map(FINAL, 205, **grid))
        self.assertGreater(wet["length"], 25)
        self.assertGreaterEqual(max(wet["runs"]), 0.9 * wet["length"], "continuous trail on wet asphalt")
        self.assertGreater(water["peak"], 2 * wet["peak"], "water mirrors the lamps sharply")
        self.assertGreaterEqual(sum(r >= 4 for r in packed["runs"]), 3, "packed snow ruts cut the trail")
        self.assertLess(packed["peak"], wet["peak"], "light dies into the matte ruts")

    def test_power_unchanged(self):
        """The surface carries the change; lamp power stays as in round 2."""
        p = U.settings(None, SPEC2)
        self.assertEqual((p["headlamp_radiance"], p["strip_radiance"], p["beam_power_w"]), (40.0, 120.0, 150.0))
        self.assertEqual((p["lamp_globe_radiance"], p["lamp_power_w"], p["lamp_kelvin"]), (3.0, 6.0, 2200.0))

    def test_car_in_the_sphere(self):
        """Calculated, ideal mirror: a few pixels through the right pane, then behind the profile."""
        p = U.settings(None, SPEC2)
        for f, visible in ((352, True), (432, False)):
            car = U.car_origin(f, p, SPEC2)
            img = ball_image(f, (car[0], car[1], car[2] + 0.6))
            self.assertLess(img["error"], 1e-6)
            self.assertEqual(img["clear"], visible, f)
        front = ball_image(352, U.car_to_world((2.27, 0.0, 0.68), 352, p, SPEC2))["uv"]
        rear = ball_image(352, U.car_to_world((-2.27, 0.0, 0.68), 352, p, SPEC2))["uv"]
        self.assertLess(px(front, rear), 6.0, "too small for a second, readable car")
        self.assertNotIn("04_car_sphere", objects(FINAL))

    def test_sphere_zone_free_at_432(self):
        """No lantern globe within 35 px of (0.47, 0.47) in the sphere at 400..432."""
        for layout, expect_free in ((None, True), (ROUND2_LAYOUT, False)):
            p = U.settings(layout, SPEC2)
            nearest = 1e9
            for f in (400, 416, 432):
                for x, y, z in U.lamp_sites(p):
                    if abs(x) > 30:
                        continue
                    img = ball_image(f, (x, y, z + p["lamp_height"] + U.GLOBE_RADIUS))
                    if img["clear"]:
                        nearest = min(nearest, px(img["uv"], (0.47, 0.47)))
            with self.subTest(layout="round 2" if layout else "round 3"):
                self.assertEqual(nearest > 35.0, expect_free, nearest)


class Round4(unittest.TestCase):
    """One readable trail from the existing car. Trail numbers are calculations with the
    proof clamp (trail_estimate), not renders; see NOTES, Round 4."""

    def test_light_path_and_occlusion(self):
        """lamp -> wet film -> glass -> lens at the acceptance frames; the first structure the
        rays meet is the terrace edge, which lets the whole carriageway through."""
        p = U.settings(None, SPEC2)
        for f in ACCEPT4:
            lp = light_path(f)
            with self.subTest(frame=f):
                self.assertTrue(-17.0 < lp["road"][1] < -16.5, "lamp image point on the third lane")
                self.assertLess(lp["dry"], 0.01, "the image point is on the wet film")
                self.assertGreater(lp["over_terrace"], 0.4)
                self.assertTrue(1.2 < lp["glass"][1] < 1.35)
                self.assertEqual(lp["post"] is not None, f == 144, "only 144 crosses an opaque post")
                self.assertLess(abs(lp["lamp_px"][0] - lp["road_px"][0]), 1e-6, "trail hangs straight down")
                self.assertAlmostEqual(lp["road_px"][1] - lp["lamp_px"][1], 46.2, delta=0.6)
        for f in (115, 173, 199, 279):
            cx, cy, cz, _ = contract.pose(f)

            def over(y, z):
                return z + (TERRACE[0] - y) / (-cy - y) * (cz - z) - TERRACE[1]
            self.assertGreater(over(p["road_y"][1], p["road_z"]), 0.09, "near curb still seen")
            self.assertLess(over(-9.0, p["road_z"] + p["curb"]), 0.0, "near sidewalk hidden from y -10")

    def test_one_soft_trail_at_173_and_199(self):
        """One continuous trail from under the lamp almost to the near curb, wider and dimmer
        toward its end, no compact flash; round 3 had the puddle's flash at 173 and the packed
        ruts' cuts at 199."""
        src = clamp_level(U.settings(None, SPEC2)) * GLASS_RT * EXPOSURE
        for f in (173, 199):
            s = trail_shape(estimate4(f)[0], lamp_row(f))
            before = trail_shape(estimate4(f, "round 3")[0], lamp_row(f))
            with self.subTest(frame=f):
                self.assertGreaterEqual(s["length"], 40)
                self.assertEqual(s["breaks"], [])
                self.assertLess(s["gap"], 30.0)
                self.assertGreater(s["length"] / max(s["width"]), 2.5, "elongated")
                self.assertGreater(s["fwhm"][2], 1.5 * s["fwhm"][0], "wider end")
                self.assertLess(s["level"][2], 0.9 * s["level"][0], "dimmer end")
                self.assertLess(s["peak"], 1.5 * s["level"][0], "no flash")
                self.assertTrue(0.2 < s["level"][0] / src < 0.5)
                self.assertGreater(s["area"], 1.25 * before["area"])
        before = trail_shape(estimate4(173, "round 3")[0], lamp_row(173))
        self.assertGreater(before["peak"], 3 * before["level"][0], "round 3: the puddle flashed")
        self.assertTrue(trail_shape(estimate4(199, "round 3")[0], lamp_row(199))["breaks"], "round 3: cut")

    def test_dry_spots_cut_the_trail(self):
        """World-fixed dry spots cut the trail at 190 (its dim end) and 250 (its middle); it is
        whole at 115, 173, 199, 207 and 279."""
        p = U.settings(None, SPEC2)
        for f, cut in ((115, False), (173, False), (190, True), (199, False), (207, False), (250, True),
                       (279, False)):
            s = trail_shape(estimate4(f)[0], lamp_row(f))
            with self.subTest(frame=f):
                self.assertGreaterEqual(s["length"], 40)
                self.assertEqual(bool(s["breaks"]) and max(s["breaks"]) >= 4, cut, s["breaks"])
        for sx, sy, ax, ay in U.ROAD["dry_spots"]:
            inside = U.road_fields(sy, 0.5, 0.5, p, sx)
            self.assertEqual(inside["dry"], 1.0)
            self.assertAlmostEqual(inside["roughness"], U.ROAD["roughness"]["dry"], 12)
            self.assertEqual(U.road_fields(sy, 0.5, 0.5, p, sx + 2.2 * ax)["dry"], 0.0)
            self.assertEqual(U.road_fields(sy + 2.2 * ay, 0.5, 0.5, p, sx)["dry"], 0.0)

    def test_film_has_no_mirror_patch(self):
        """Round 3 had water 0.02 and ruts 0.06 on the trail band: GGX samples of such a mirror
        are far above the proof clamp. Now the film eases from 0.18 (far) to 0.30 (near), the
        ruts never go below 0.16 before the grain, and the drift with the coarse noise changes
        the trail's shape."""
        p = U.settings(None, SPEC2)
        band = [(x / 2, y / 10) for x in range(-22, 27) for y in range(-215, -119, 3)]

        def lowest(fields, noise):
            return min(fields(y, e, g, p, x)["roughness"] for x, y in band for e in noise for g in noise)
        self.assertGreaterEqual(lowest(U.road_fields, (0.3, 0.7)), 0.14)
        self.assertGreaterEqual(lowest(U.road_fields, (0.0, 1.0)), 0.08)
        self.assertLessEqual(lowest(round3_road_fields, (0.3, 0.7)), 0.03)
        far, near = (U.road_fields(y, 0.5, 0.5, p)["roughness"] for y in (-20.75, -12.6))   # off the ruts
        self.assertAlmostEqual(far, U.ROAD["roughness"]["far"], 12)
        self.assertAlmostEqual(near, U.ROAD["roughness"]["near"], 3)
        rut = U.road_fields(p["lane_y"] + U.WHEEL_LOCAL[0][1], 0.5, 0.5, p)
        self.assertEqual(rut["wet"], 1.0)
        self.assertLess(rut["albedo"], U.ROAD["albedo"]["film"])
        self.assertAlmostEqual(rut["roughness"], U.ROAD["roughness"]["rut_min"], 12)
        shapes = [trail_shape(trail_estimate(FINAL, 173, lambda x, y, e=e: U.road_fields(y, e, 0.5, p, x))[0],
                              lamp_row(173)) for e in (0.2, 0.8)]
        self.assertGreater(shapes[1]["fwhm"][0], 1.15 * shapes[0]["fwhm"][0], "uneven film, other trail")

    def test_no_step_smooth_and_reverse(self):
        """The trail rides on the keyed car: even steps through 207-208; through 288-289 the car
        keeps its step and the image point only feels the camera stopping for the close-up;
        frames give the same trail in any order."""
        cols = [light_path(f)["road_px"][0] for f in range(203, 213)]
        steps = [b - a for a, b in zip(cols, cols[1:])]
        self.assertLess(max(steps) - min(steps), 0.05, "px per frame")
        self.assertLess(max(abs(b - a) for a, b in zip(steps, steps[1:])), 0.01)
        pts = [light_path(f, closeup_camera(f)[0])["road"] for f in range(284, 294)]
        d = [math.dist(a, b) for a, b in zip(pts, pts[1:])]
        self.assertLess(max(d) - min(d), 0.003, "metres per frame")
        fwd = [trail_shape(trail_estimate(FINAL, f)[0], lamp_row(f)) for f in (207, 208)]
        back = [trail_shape(trail_estimate(FINAL, f)[0], lamp_row(f)) for f in (208, 207)][::-1]
        self.assertEqual(fwd, back)
        self.assertLessEqual(abs(fwd[1]["length"] - fwd[0]["length"]), 2)
        self.assertAlmostEqual(fwd[1]["x"] - fwd[0]["x"], cols[5] - cols[4], delta=1.5)

    def test_one_car_nothing_on_the_glass(self):
        """Still one car, keyed on its root and wheels only: no second car, no animated texture,
        no light of its own on the glass, no sound object."""
        obs = objects(FINAL)
        self.assertEqual(sorted(n for n in obs if n.startswith("04_car")), ["04_car", "04_car_body"])
        animated = sorted(n for n, o in obs.items() if all_fcurves(o))
        self.assertEqual(animated, ["04_car"] + [f"04_wheel_{w}" for w in U.WHEEL_NAMES])
        for o in obs.values():
            self.assertLessEqual(apply(world_matrix(o, 1), (0, 0, 0))[1], -8.0, o.name)


def terrace_clearance(rows):
    """Height at the terrace edge y=-8 of the ray from the glass to the near headlamp."""
    out = []
    for row in rows:
        f, s, p = row["frame"], row["screen"][0], row["world"][0]
        if on_screen(s):
            _, zg = glass_hit(f, p)
            out.append(zg + (-8.0 / p[1]) * (p[2] - zg))
    return out


def side_fragment(ctx, frame):
    """Visible px^2 of the near diffuser's side return (faces turned to +Y), posts included."""
    part = next(e for e in emitters(ctx) if e["name"] == "headlamp_L")
    side = dict(part, samples=[s for s in part["samples"] if s[1][1] > 0.9])
    return look(ctx, frame, [side])["headlamp_L"]["px2"]


def report_round4():
    p = U.settings(None, SPEC2)
    k, r = U.ROAD["roughness"], U.ROAD
    lum = emission_of(next(m for m in FINAL["bpy"].data.materials if m.name == "04_headlamp"))
    src, src_phys = clamp_level(p) * GLASS_RT * EXPOSURE, lum * GLASS_RT * EXPOSURE
    print("ROUND 4 | CALCULATION, not a render. Proof settings of core/proof.py: 960x540, 10 samples, denoiser, "
          "glossy bounces 3, sample_clamp_indirect 3.0, AgX, -1.05 EV")
    print(f"road now: film roughness {k['far']} on the far lanes (y <= {r['film_y'][0]}) easing to {k['near']} at the "
          f"near curb (y >= {r['film_y'][1]}), drift +-{r['uneven'] / 2} with the coarse noise; ruts {k['rut_drop']} "
          f"glossier, never below {k['rut_min']}; {len(r['dry_spots'])} dry spots, roughness {k['dry']}")
    print("road before (round 3): wet 0.16, ruts 0.06, puddle 0.02 with rim at (2.3,-16.9), packed-snow ruts x 3.7..6.7")
    print(f"clamp = {clamp_level(p):.3f} in luminance for 5000 K; near-headlamp share of light-tree picks assumed "
          f"{LIGHT_SHARE}; glass reflection picked with probability {GLASS_RT:.3f}")
    print(f"lamp (diffuser) image in the glass: {src:.4f} with the clamp, {src_phys:.3f} without; trail visible >= "
          f"{VISIBLE} after a 3x3 mean (clamped), >= 0.03 (physical, as in round 3)")
    print("\nframe | lamp px -> road px | road point   glass x,z  over terrace | BEFORE clamped len/breaks/peak "
          "| AFTER clamped rows, breaks, width t/m/b, fwhm t/m/b, level t/m/b, peak, area | physical len/peak")
    for f in ACCEPT4:
        lp = light_path(f)
        b = trail_shape(estimate4(f, "round 3")[0], lamp_row(f))
        clamped, physical = estimate4(f)
        a, ph = trail_shape(clamped, lamp_row(f)), trail_shape(physical, lamp_row(f), 0.03)
        path = (f"{f:4d} | ({lp['lamp_px'][0]:5.1f},{lp['lamp_px'][1]:5.1f})->({lp['road_px'][0]:5.1f},"
                f"{lp['road_px'][1]:5.1f}) | ({lp['road'][0]:5.2f},{lp['road'][1]:6.2f}) ({lp['glass'][0]:5.2f},"
                f"{lp['glass'][1]:4.2f}) {lp['over_terrace']:4.2f}")
        if lp["post"] is not None:
            print(path + f" | behind the opaque post at x={lp['post']:+.1f}: hidden, not compensated "
                  f"(after: {a['length']} px of edge left)")
            continue
        fmt = lambda v: "/".join(f"{x:.1f}" for x in v)
        lev = lambda v: "/".join(f"{x:.4f}" for x in v)
        print(path + f" | {b['length']:2d}/{len(b['breaks'])}/{b['peak']:.4f} | {a['top']}-{a['bottom']} "
              f"{str(a['breaks']):5s} {fmt(a['width'])} {fmt(a['fwhm'])} {lev(a['level'])} {a['peak']:.4f} "
              f"{a['area']:3d} | {ph['length']:2d}/{ph.get('peak', 0):.3f}")
    print("\nacceptance, px at 960x540 (calculated):")
    for f in (173, 199):
        for label, road in (("before", "round 3"), ("after", "round 4")):
            clamped, physical = estimate4(f, road)
            a, ph = trail_shape(clamped, lamp_row(f)), trail_shape(physical, lamp_row(f), 0.03)
            print(f"   {f} {label:6s}: clamped length {a['length']} px (rows {a['top']}-{a['bottom']}), breaks "
                  f"{a['breaks']}, width {max(a['width']):.1f} px max (top {a['width'][0]:.1f}, end {a['width'][2]:.1f}), "
                  f"half-max width top {a['fwhm'][0]:.1f} -> end {a['fwhm'][2]:.1f}, gap to lamp {a['gap']:.1f} px, "
                  f"trail/lamp {a['level'][0] / src:.2f} (top third), peak/lamp {a['peak'] / src:.2f}; physical length "
                  f"{ph['length']} px, gap {ph.get('gap', float('nan')):.1f}, peak/lamp {ph.get('peak', 0) / src_phys:.2f}")
    print("\nnear-headlamp share of light-tree picks (assumption) at 173:")
    for share in (0.1, 0.3, 0.6):
        out = []
        for road in ("round 3", "round 4"):
            a = trail_shape(estimate4(173, road, light_share=share)[0], lamp_row(173))
            out.append(f"{road}: length {a['length']}, top level {a['level'][0] / src if a['length'] else 0:.2f} of "
                       f"the lamp, peak {a['peak'] / src if a['length'] else 0:.2f}, area {a.get('area', 0)}")
        print(f"   {share}: " + " | ".join(out))
    hidden, cuts = [], []
    for f in range(100, 289):
        u = light_path(f)["road_px"][0] / W
        if 0 <= u <= 1 and post_band(f, u) is not None:
            hidden.append(f)
    for f in range(100, 289, 3):
        if light_path(f)["post"] is None:
            a = trail_shape(estimate4(f)[0], lamp_row(f))
            if a["breaks"] and max(a["breaks"]) >= 4:
                cuts.append(f"{f}({max(a['breaks'])})")
    print(f"\nlamp column behind an opaque profile on frames {hidden}")
    print(f"dry spots cut the trail (every 3rd frame, gap px): {' '.join(cuts)}")
    for e in (0.2, 0.5, 0.8):
        fields = (lambda x, y, e=e: U.road_fields(y, e, 0.5, p, x))
        a = trail_shape(trail_estimate(FINAL, 173, fields)[0], lamp_row(173))
        print(f"coarse noise {e} under the whole trail at 173: half-max width {'/'.join(f'{x:.1f}' for x in a['fwhm'])}, "
              f"area {a['area']}")
    cx, cy, cz, _ = contract.pose(173)
    for y, z, what in ((p["road_y"][1], p["road_z"], "near curb"), (-9.0, p["road_z"] + p["curb"], "sidewalk y -9")):
        over = z + (TERRACE[0] - y) / (-cy - y) * (cz - z)
        print(f"ray to the {what} passes the terrace edge y=-8 at z {over:+.3f} (173)")
    print()


def report_round3():
    p = U.settings(None, SPEC2)
    pud, st = ROUND3_ROAD["puddle"], ROUND3_ROAD["packed"]
    road3 = round3_fields(FINAL)
    print(f"ROUND 3 | close-up camera from {'core/extension.py' if extension else 'tasks/round-three formulas'}; "
          f"car x = -15.5 + (f-1)*20/(3.6*60), y -24.25, z -0.45, keys 1 and 288, linear beyond")
    print("(trail columns below use the round-3 road kept in round3_road_fields; build.py has the round-4 road)")
    print(f"road: wet asphalt roughness {ROUND3_ROAD['roughness']['dry']} (round 2: {ROUND2_ROAD['dry']}); puddle centre "
          f"({pud['x']}, {pud['y']}) half {pud['ax']} x {pud['ay']} m, rim {pud['rim']} m; packed-snow ruts x "
          f"{st['x0']}..{st['x1']}; lanterns near x0 {p['lamp_x0']} / far x0 {p['lamp_far_x0']} every "
          f"{p['lamp_far_spacing']} m (round 2: x0 2, far stagger 10)")
    print("CALCULATION, not a render: positions from the contract camera; trail = GGX estimate of the glowing faces in "
          "the road, value = linear after glass 0.074 and -1.05 EV, visible >= 0.03")
    grid = dict(step=0.05, half=1.0, y_span=(-21.0, -12.5))
    before = with_round2_road(lambda make: {f: trail_runs(trail_map(FINAL, f, make(FINAL), **grid))
                                            for f in ACCEPT if f <= 279})
    print("frame   t s  car x   glint L px (960)  speed px/f  dspeed | trail road x,y  m/s | before len/runs/peak"
          "        after len/runs/peak         | side px2")
    for f in ACCEPT:
        car = U.car_origin(f, p, SPEC2)[0]
        head = f"{f:5d} {(f - 1) / 60:5.3f} {car:7.3f} "
        if f <= 279:
            g = [uv(k, U.headlamps(k, p, SPEC2)[0]) for k in (f - 1, f, f + 1)]
            sp0, sp1 = (g[1][0] - g[0][0]) * W, (g[2][0] - g[1][0]) * W
            glint = f"({g[1][0] * W:6.1f},{g[1][1] * H:5.1f})"
            tm = trail_map(FINAL, f, road3, **grid)
            after = trail_runs(tm)
            def road_point(k_):
                eye, img = contract.pose(k_), U.headlamps(k_, p, SPEC2)[0]
                s = (eye[2] - p["road_z"]) / (eye[2] - (2 * p["road_z"] - img[2]))
                return eye[0] + s * (img[0] - eye[0]), -eye[1] + s * (img[1] + eye[1])
            road, ahead = road_point(f), road_point(f + 1)
            b = before[f]
            print(head + f"{glint:17s} {sp1:6.2f}  {sp1 - sp0:+6.3f} | ({road[0]:6.2f},{road[1]:6.2f}) "
                  f"{(ahead[0] - road[0]) * 60:4.2f} | "
                  f"{b['length']:3d}/{len(b['runs'])}/{b['peak']:5.2f} {str(b['runs'])[:14]:14s} "
                  f"{after['length']:3d}/{len(after['runs'])}/{after['peak']:5.2f} {str(after['runs'])[:16]:16s} | "
                  f"{side_fragment(FINAL, f):5.1f}")
        elif f <= 342:
            eye = closeup_camera(f)[0]
            g = project_any(f, U.headlamps(f, p, SPEC2)[0], plane=0.0)
            print(head + f"camera outside, glint in the pane at u {g[0]:.3f}: off screen right; car keeps "
                  f"+{U.car_origin(f, p, SPEC2)[0] - U.car_origin(f - 1, p, SPEC2)[0]:.4f} m per frame, no restart")
        else:
            img = ball_image(f, (car, p["lane_y"], p["road_z"] + 0.6))
            fr = ball_image(f, U.car_to_world((2.27, 0.0, 0.68), f, p, SPEC2))["uv"]
            rr = ball_image(f, U.car_to_world((-2.27, 0.0, 0.68), f, p, SPEC2))["uv"]
            where = "clear glass" if img["clear"] else f"profile/wall at x {img['cross'][0]:.2f}"
            print(head + f"camera inside; car in the sphere at uv ({img['uv'][0]:.4f},{img['uv'][1]:.4f}) "
                  f"= px ({img['uv'][0] * W:.1f},{img['uv'][1] * H:.1f}), length {px(fr, rr):.1f} px, path {where}")
    print("\ntwo short reflections (calculated, per glowing part; angle 90 = vertical streak)")
    for f in (81, 115, 173, 205):
        tm = trail_map(FINAL, f, road3, **grid)
        parts = {name: trail_part(tm, name) for name in ("headlamp_L", "headlamp_strip_L", "headlamp_R")}
        cells = [f"{n.replace('headlamp_', '')}: ({v['centre'][0]:.0f},{v['centre'][1]:.0f}) {v['angle']:.0f} deg "
                 f"{v['length']:.0f} px peak {v['peak']:.2f}" for n, v in parts.items() if v]
        pair = ""
        if parts["headlamp_L"] and parts["headlamp_R"]:
            (x1, y1), (x2, y2) = parts["headlamp_L"]["centre"], parts["headlamp_R"]["centre"]
            angle = math.degrees(math.atan2(y1 - y2, x2 - x1))
            pair = f" | L->R offset {math.hypot(x2 - x1, y2 - y1):.1f} px at {angle:.0f} deg"
        print(f"{f:5d}  " + " | ".join(cells) + pair)
    print("\ncar in the sphere, ideal mirror (calculation): frames with a clear path through the right pane")
    seen = []
    for f in range(343, 433, 3):
        car = U.car_origin(f, p, SPEC2)
        img = ball_image(f, (car[0], car[1], car[2] + 0.6))
        if img["clear"]:
            seen.append(f)
    print(f"   clear on sampled frames {seen[0]}..{seen[-1]}; afterwards the reflected ray meets the x=4.8 profile")
    for layout, label in ((ROUND2_LAYOUT, "round 2 lanterns"), (None, "round 3 lanterns")):
        q = U.settings(layout, SPEC2)
        best = (1e9, None)
        for f in (400, 416, 432):
            for x, y, z in U.lamp_sites(q):
                if abs(x) <= 30:
                    img = ball_image(f, (x, y, z + q["lamp_height"] + U.GLOBE_RADIUS))
                    if img["clear"]:
                        best = min(best, (px(img["uv"], (0.47, 0.47)), (f, x, y)), key=lambda b: b[0])
        print(f"   {label}: nearest globe to (0.47,0.47) at 400..432: {best[0]:.1f} px (frame {best[1][0]}, "
              f"lantern x {best[1][1]:+.0f} y {best[1][2]})")
    print("\nlanterns against headlamps, main camera (calculated weight = px^2 x luminance)")
    parts = emitters(FINAL)
    for f in (81, 115, 173, 199, 208, 279):
        row = look(FINAL, f, parts)
        car = sum(v["weight"] for k, v in row.items() if k.startswith("headlamp"))
        print(f"   {f}: globe/car {loudest_globe(FINAL, f)[1] / car if car else float('nan'):.2f}")
    print()


def report_round2():
    p = U.settings(None, SPEC2)
    base = "spec.continuity" if "continuity" in SPEC else "first-round base, same values kept in build.py"
    print(f"ROUND 2 | street from {base}: x {p['car_x_frame1']} on frame 1, {p['speed_kmh']} km/h "
          f"dir {p['direction']:+d}, lane y {p['lane_y']}, road z {p['road_z']}, ground ends y {p['street_end_y']} "
          f"at z {p['road_z'] + p['curb']:.2f}")
    print(f"UV from top left, mirror y=0; px at {W}x{H}; px2 = projected area; body/post = px2 hidden by the "
          f"car body or a post; trail = image of the glow in the wet road")
    ref = {r["frame"]: r for r in track(FINAL)}
    print("frame   t s  L uv           R uv           L-R px | L px2 body post | R px2 body post | strip px | "
          "trail dpx  road y  wet | layers px | step")
    parts = emitters(FINAL)
    for f in REVIEW_FRAMES:
        row = FINAL_ROWS[f]
        near, far, strip = row["headlamp_L"], row["headlamp_R"], row["headlamp_strip_L"]
        luv, ruv = uv(f, ref[f]["world"][0]), uv(f, ref[f]["world"][1])
        layers = px(look(FINAL, f, parts, GLASS[0])["headlamp_L"]["centre"] or luv,
                    look(FINAL, f, parts, GLASS[-1])["headlamp_L"]["centre"] or luv)
        steps = [ref[g + 1]["screen"][0][0] - ref[g]["screen"][0][0] for g in range(f - 3, f + 3)]
        tr = near["trail"]
        trail = f"{px(tr['uv'], near['centre']):5.1f}  {tr['y']:6.2f} {tr['wet']:4.2f}" if tr else "    -      -     -"
        step = steps[2] / (sum(steps) / 6)
        print(f"{f:5d} {(f - 1) / 60:5.3f}  ({luv[0]:.4f},{luv[1]:.4f}) ({ruv[0]:.4f},{ruv[1]:.4f}) "
              f"{px(luv, ruv):6.1f} | {near['px2']:5.1f} {near['body']:4.1f} {near['post']:4.1f} | "
              f"{far['px2']:5.1f} {far['body']:4.1f} {far['post']:4.1f} | {strip['length']:7.1f}  | {trail} | "
              f"{layers:8.2f}  | {step:4.2f}")
    frames = list(REVIEW_FRAMES)
    shuffled = frames[:]
    random.Random(SPEC["seed"]).shuffle(shuffled)
    same = review_rows(FINAL, frames[::-1]) == FINAL_ROWS == review_rows(FINAL, shuffled)
    print(f"order: forward, reverse and shuffled {shuffled} give {'identical' if same else 'DIFFERENT'} rows")
    print("\nvariant              frame  L-R px  strip px  trail dpx  car weight  globe weight  globe/car")
    for label, ctx in REVIEW.items():
        vparts = emitters(ctx)
        for f in (81, 115, 173, 199, 208):
            row = look(ctx, f, vparts)
            near, far = row["headlamp_L"], row["headlamp_R"]
            car = sum(v["weight"] for k, v in row.items() if k.startswith("headlamp"))
            globe = loudest_globe(ctx, f)[1]
            lr = px(near["centre"], far["centre"]) if far["centre"] else float("nan")
            strip = row.get("headlamp_strip_L", {}).get("length", 0.0) if row.get("headlamp_strip_L", {}).get(
                "weight") else 0.0
            print(f"{label:20s} {f:5d}  {lr:6.1f}  {strip:8.1f}  {px(near['trail']['uv'], near['centre']):9.1f}  "
                  f"{car:10.0f}  {globe:12.0f}  {globe / car:9.2f}")
    glass = 0.04 + 0.04 * 0.92 ** 2  # two coated-free layers near normal incidence, calculation only
    lum = {name: emission_of(next(m for m in FINAL["bpy"].data.materials if m.name == "04_" + name))
           for name in ("headlamp", "headlamp_strip", "lamp_globe")}
    print(f"\ncalculated, not rendered: reflected luminance x glass {glass:.3f} x 2^{CONTINUITY['exposure_ev']} EV = "
          + ", ".join(f"{k} {v * glass * EXPOSURE:.3f}" for k, v in lum.items()))
    print("\nsound (unit 12): listener = camera pose, source = car_origin (road contact, body centre ~0.5 m up)")
    print(" frame      t s   sample@48k   car x     car y   car z   dist m  azimuth deg  radial m/s")
    for r in sound_rows():
        print(f"{r['frame']:6} {r['t']:8.4f} {r['sample']:10d} {r['x']:8.3f} {r['y']:8.2f} {r['z']:6.2f} "
              f"{r['dist']:7.2f} {r['azimuth']:11.1f} {r['radial']:10.3f}")
    print()


def report():
    p = U.settings()
    print(f"road_z {p['road_z']} m, curb {p['curb']} m, lane y {p['lane_y']}, speed {p['speed_kmh']} km/h "
          f"({U.car_speed(p):.4f} m/s), car x on frame 1 {p['car_x_frame1']}, direction {p['direction']:+d}")
    for e in SPEC["panes"]["edges"][1:-1]:
        fr = [f for f in FRAMES if 0 <= contract.screen_x(f, e) <= 1]
        print(f"post x={e:+.1f} on screen frames {fr[0]}-{fr[-1]}")
    vis = [r for r in ROWS if on_screen(r["screen"][0])]
    print(f"near headlamp reflection on screen frames {vis[0]['frame']}-{vis[-1]['frame']}, "
          f"height {min(r['screen'][0][1] for r in vis):.3f}-{max(r['screen'][0][1] for r in vis):.3f} of frame")
    print("frame  t s     event                              refl x  refl y  stage     hidden")
    by_frame = {r["frame"]: r for r in ROWS}
    for f, kinds, state in events(ROWS):
        s = by_frame[f]["screen"][0]
        print(f"{f:5d}  {(f - 1) / 60:5.3f}  {'; '.join(kinds):34s} {s[0]:6.3f}  {s[1]:6.3f}  "
              f"{state or '-':8s}  {'yes' if on_screen(s) and post_hidden(f, s[0]) else 'no'}")
    hidden = [r["frame"] for r in vis if post_hidden(r["frame"], r["screen"][0][0])]
    print(f"hidden behind posts on {len(hidden)} frames: {hidden}")
    front = [r["frame"] for r in ROWS if p["direction"] * (contract.pose(r["frame"])[0] - (
             r["world"][0][0] + p["direction"] * front_offset(p))) > 0 and all(on_screen(s) for s in r["screen"])]
    print(f"both lenses facing the mirrored camera and on screen: frames {front[0]}-{front[-1]}")
    z8 = terrace_clearance(ROWS)
    print(f"ray to near headlamp passes the terrace edge y=-8 at z {min(z8):.3f}-{max(z8):.3f} m")
    print("road_z  refl y      edge z    | speed  on screen  crossings")
    for road_z, kmh in zip((0.0, -0.15, -0.45, -0.9, -1.5), (16, 18, 20, 24, 30)):
        q = U.settings({"road_z": road_z})
        lamps = [(f, U.headlamps(f, q, SPEC)[0]) for f in FRAMES]
        refl = [(f, reflection(f, x)) for f, x in lamps]
        rows = [dict(frame=f, screen=[s], world=[x]) for (f, s), (_, x) in zip(refl, lamps)]
        sy = [s[1] for _, s in refl if on_screen(s)]
        z8 = terrace_clearance(rows)
        v = U.settings({"speed_kmh": kmh})
        vrows = [dict(frame=f, screen=[reflection(f, U.headlamps(f, v, SPEC)[0])]) for f in FRAMES]
        vis = [r["frame"] for r in vrows if on_screen(r["screen"][0])]
        cross = [f for f, kinds, _ in events(vrows) if any(k.startswith("reflection") for k in kinds)]
        print(f"{road_z:+5.2f}  {min(sy):.3f}-{max(sy):.3f}  {min(z8):.2f}-{max(z8):.2f} | {kmh:3d}    "
              f"{vis[0]:3d}-{vis[-1]:3d}    {cross}")


if __name__ == "__main__":
    if "--report" in sys.argv:
        report_round4()
        report_round3()
        report_round2()
        report()
    else:
        unittest.main(verbosity=2)
