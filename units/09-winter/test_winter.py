"""Checks for unit 09.  Plain Python by default, real Blender when bpy imports.

    python units/09-winter/test_winter.py
    blender -b --factory-startup --python-exit-code 1 --python units/09-winter/test_winter.py

A small fake ``bpy`` records what build(ctx) creates, validates socket names,
link types and data paths, refuses modifier id properties like Blender 5.2.5,
and evaluates the snow node graph and the bulb shader so they can be compared
with the pure-Python references.  This proves the wiring and the numbers, not
the rendered look.  RealBlenderTests run only inside Blender: they build the
snow, step frames with scene.frame_set forward and backward, and compare the
evaluated instances with the reference.
"""
import ast
import importlib.util
import json
import math
import subprocess
import sys
import time
import tracemalloc
import unittest
from pathlib import Path

sys.dont_write_bytecode = True
HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]


def _load(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


W = _load("winter_build_09", HERE / "build.py")
SPEC = json.loads((ROOT / "spec" / "shot.json").read_text(encoding="utf8"))
CONTRACT = W.load_contract(ROOT)
STATES = SPEC["panes"]["states"]
REPORT = {}
_CACHE = {}


def shared():
    """Generate the expensive data once for all tests."""
    if not _CACHE:
        t0 = time.perf_counter()
        layout = W.snow_layout(SPEC, CONTRACT.pose)
        flakes = W.snow_flakes(SPEC, layout)
        t1 = time.perf_counter()
        front = W.front_azimuth(SPEC, CONTRACT)
        model = W.tree_model(SPEC["seed"], front, SPEC["frames"] / SPEC["fps"], spec=SPEC)
        bufs, scale = W.tree_buffers(model, SPEC["seed"], spec=SPEC)
        t2 = time.perf_counter()
        _CACHE.update(layout=layout, flakes=flakes, front=front, model=model, bufs=bufs,
                      scale=scale)
        REPORT["time_snow_s"] = round(t1 - t0, 3)
        REPORT["time_tree_s"] = round(t2 - t1, 3)
    return _CACHE


# --------------------------------------------------------------------------
# Fake bpy
# --------------------------------------------------------------------------
class Tripwire:
    """Any use fails: build() must not touch scene, context or operators."""

    def __init__(self, label):
        object.__setattr__(self, "_label", label)

    def __getattr__(self, name):
        raise AssertionError("%s.%s used" % (self._label, name))

    def __setattr__(self, name, value):
        raise AssertionError("%s.%s set" % (self._label, name))


NUMERIC = {"VALUE", "INT", "BOOLEAN", "VECTOR", "RGBA"}


class Sock:
    def __init__(self, node, name, kind, is_output, identifier=None, default=None):
        self.node, self.name, self.type, self.is_output = node, name, kind, is_output
        self.identifier = identifier or name
        self.enabled = True
        self.default_value = default
        self.link = None


class SockList(list):
    def __getitem__(self, key):
        if isinstance(key, str):
            for s in self:
                if s.name == key:
                    return s
            raise KeyError(key)
        return list.__getitem__(self, key)


def _defaults(kind):
    return {"VALUE": 0.0, "INT": 0, "BOOLEAN": True, "VECTOR": (0.0, 0.0, 0.0),
            "RGBA": (0.8, 0.8, 0.8, 1.0), "STRING": "", "ROTATION": (0.0, 0.0, 0.0)}.get(kind)


V, I, B, VEC, COL, SH, GEO, MAT, ROT, STR = ("VALUE", "INT", "BOOLEAN", "VECTOR", "RGBA", "SHADER",
                                              "GEOMETRY", "MATERIAL", "ROTATION", "STRING")
NODE_SPECS = {
    "ShaderNodeMath": ([("Value", V, "Value"), ("Value", V, "Value_001"), ("Value", V, "Value_002")],
                       [("Value", V)]),
    "ShaderNodeSeparateXYZ": ([("Vector", VEC)], [("X", V), ("Y", V), ("Z", V)]),
    "ShaderNodeCombineXYZ": ([("X", V), ("Y", V), ("Z", V)], [("Vector", VEC)]),
    "GeometryNodeInputPosition": ([], [("Position", VEC)]),
    "GeometryNodeInputNamedAttribute": ([("Name", STR)], [
        ("Attribute", V, "Attribute_Float"), ("Attribute", I, "Attribute_Int"),
        ("Attribute", VEC, "Attribute_Vector"), ("Attribute", COL, "Attribute_Color"),
        ("Attribute", B, "Attribute_Bool"), ("Exists", B)]),
    "GeometryNodeSetPosition": ([("Geometry", GEO), ("Selection", B), ("Position", VEC),
                                 ("Offset", VEC)], [("Geometry", GEO)]),
    "GeometryNodeMeshIcoSphere": ([("Radius", V), ("Subdivisions", I)], [("Mesh", GEO), ("UV Map", VEC)]),
    "GeometryNodeSetShadeSmooth": ([("Geometry", GEO), ("Selection", B), ("Shade Smooth", B)],
                                   [("Geometry", GEO)]),
    "GeometryNodeSetMaterial": ([("Geometry", GEO), ("Selection", B), ("Material", MAT)], [("Geometry", GEO)]),
    "GeometryNodeInstanceOnPoints": ([("Points", GEO), ("Selection", B), ("Instance", GEO),
                                      ("Pick Instance", B), ("Instance Index", I), ("Rotation", ROT),
                                      ("Scale", VEC)], [("Instances", GEO)]),
    "NodeGroupInput": ([], []),
    "NodeGroupOutput": ([], []),
    "ShaderNodeOutputMaterial": ([("Surface", SH), ("Volume", SH), ("Displacement", VEC),
                                  ("Thickness", V)], []),
    "ShaderNodeBsdfPrincipled": ([("Base Color", COL), ("Metallic", V), ("Roughness", V), ("IOR", V),
                                  ("Alpha", V), ("Normal", VEC), ("Weight", V), ("Subsurface Weight", V),
                                  ("Specular IOR Level", V), ("Transmission Weight", V),
                                  ("Coat Weight", V), ("Sheen Weight", V), ("Emission Color", COL),
                                  ("Emission Strength", V), ("Specular Tint", COL)], [("BSDF", SH)]),
    "ShaderNodeBsdfTranslucent": ([("Color", COL), ("Normal", VEC), ("Weight", V)], [("BSDF", SH)]),
    "ShaderNodeMixShader": ([("Fac", V), ("Shader", SH, "Shader"), ("Shader", SH, "Shader_001")],
                            [("Shader", SH)]),
    "ShaderNodeAttribute": ([], [("Color", COL), ("Vector", VEC), ("Fac", V), ("Alpha", V)]),
    "ShaderNodeValToRGB": ([("Fac", V)], [("Color", COL), ("Alpha", V)]),
    "ShaderNodeValue": ([], [("Value", V)]),
    "ShaderNodeBlackbody": ([("Temperature", V)], [("Color", COL)]),
    "ShaderNodeEmission": ([("Color", COL), ("Strength", V), ("Weight", V)], [("Emission", SH)]),
    "GeometryNodeInputSceneTime": ([], [("Seconds", V), ("Frame", V)]),
    "ShaderNodeTexCoord": ([], [("Generated", VEC), ("Normal", VEC), ("UV", VEC), ("Object", VEC),
                                ("Camera", VEC), ("Window", VEC), ("Reflection", VEC)]),
    "ShaderNodeNewGeometry": ([], [("Position", VEC), ("Normal", VEC), ("Tangent", VEC), ("True Normal", VEC),
                                   ("Incoming", VEC), ("Parametric", VEC), ("Backfacing", V),
                                   ("Pointiness", V), ("Random Per Island", V)]),
    "ShaderNodeVectorMath": ([("Vector", VEC, "Vector"), ("Vector", VEC, "Vector_001"),
                              ("Vector", VEC, "Vector_002"), ("Scale", V)], [("Vector", VEC), ("Value", V)]),
    "ShaderNodeLayerWeight": ([("Blend", V), ("Normal", VEC)], [("Fresnel", V), ("Facing", V)]),
    "ShaderNodeBsdfTransparent": ([("Color", COL), ("Weight", V)], [("BSDF", SH)]),
}
GEOMETRY_ONLY = {"GeometryNodeInputPosition", "GeometryNodeInputNamedAttribute", "GeometryNodeSetPosition",
                 "GeometryNodeMeshIcoSphere", "GeometryNodeSetShadeSmooth", "GeometryNodeSetMaterial",
                 "GeometryNodeInstanceOnPoints", "NodeGroupInput", "NodeGroupOutput",
                 "GeometryNodeInputSceneTime"}
SHADER_ONLY = {"ShaderNodeOutputMaterial", "ShaderNodeBsdfPrincipled", "ShaderNodeBsdfTranslucent",
               "ShaderNodeMixShader", "ShaderNodeAttribute", "ShaderNodeValToRGB", "ShaderNodeValue",
               "ShaderNodeBlackbody", "ShaderNodeEmission", "ShaderNodeTexCoord", "ShaderNodeNewGeometry",
               "ShaderNodeLayerWeight", "ShaderNodeBsdfTransparent"}
MATH_OPS = {"ADD", "SUBTRACT", "MULTIPLY", "DIVIDE", "MULTIPLY_ADD", "SINE", "COSINE", "FRACT", "EXPONENT",
            "SQRT", "GREATER_THAN", "LESS_THAN", "MINIMUM", "MAXIMUM", "WRAP", "FLOOR", "POWER"}
VECTOR_OPS = {"ADD", "SUBTRACT", "MULTIPLY", "SCALE", "NORMALIZE", "LENGTH", "DOT_PRODUCT", "CROSS_PRODUCT"}
NAMED_TYPES = {"FLOAT": V, "INT": I, "FLOAT_VECTOR": VEC, "FLOAT_COLOR": COL, "BOOLEAN": B}


class Element:
    def __init__(self, position):
        self.position = position
        self.color = (0.0, 0.0, 0.0, 1.0)


class Elements(list):
    def new(self, position):
        e = Element(position)
        self.append(e)
        return e


class Ramp:
    def __init__(self):
        self.elements = Elements([Element(0.0), Element(1.0)])


class Node:
    ALLOWED = {"location", "name", "label", "operation", "use_clamp", "data_type",
               "attribute_type", "attribute_name"}

    def __init__(self, tree, kind):
        object.__setattr__(self, "tree", tree)
        object.__setattr__(self, "bl_idname", kind)
        object.__setattr__(self, "props", {"name": kind})
        ins, outs = NODE_SPECS[kind]
        object.__setattr__(self, "inputs", SockList(Sock(self, n, k, False, *(rest or (None,)), default=_defaults(k))
                                                    for n, k, *rest in ins))
        object.__setattr__(self, "outputs", SockList(Sock(self, n, k, True, *(rest or (None,)))
                                                     for n, k, *rest in outs))
        if kind == "ShaderNodeValToRGB":
            object.__setattr__(self, "color_ramp", Ramp())
        if kind == "GeometryNodeInputNamedAttribute":
            self.data_type = "FLOAT"
        if kind == "NodeGroupInput":
            for item in tree.interface.items:
                if item.in_out == "INPUT":
                    self.outputs.append(Sock(self, item.name, item.kind, True, item.identifier))
        if kind == "NodeGroupOutput":
            for item in tree.interface.items:
                if item.in_out == "OUTPUT":
                    self.inputs.append(Sock(self, item.name, item.kind, False, item.identifier))

    def __setattr__(self, key, value):
        if key not in self.ALLOWED:
            raise AttributeError("%s has no property %s" % (self.bl_idname, key))
        if key == "operation":
            assert value in (VECTOR_OPS if self.bl_idname == "ShaderNodeVectorMath" else MATH_OPS), value
        if key == "data_type":
            assert value in NAMED_TYPES, value
            for s in self.outputs:
                if s.name == "Attribute":
                    s.enabled = s.type == NAMED_TYPES[value]
        if key == "attribute_type":
            assert value in {"GEOMETRY", "OBJECT", "INSTANCER", "VIEW_LAYER"}, value
        self.props[key] = value

    def __getattr__(self, key):
        props = object.__getattribute__(self, "props")
        if key in props:
            return props[key]
        raise AttributeError(key)


class Nodes(list):
    def __init__(self, tree):
        super().__init__()
        self.tree = tree

    def new(self, kind):
        assert kind in NODE_SPECS, "unknown node type %s" % kind
        if self.tree.kind == "GeometryNodeTree":
            assert kind not in SHADER_ONLY, kind
        else:
            assert kind not in GEOMETRY_ONLY, kind
        node = Node(self.tree, kind)
        self.append(node)
        return node

    def __getitem__(self, key):
        if isinstance(key, str):
            for n in self:
                if n.name == key:
                    return n
            raise KeyError(key)
        return list.__getitem__(self, key)


class Links(list):
    def __init__(self, tree):
        super().__init__()
        self.tree = tree

    def new(self, a, b):
        assert isinstance(a, Sock) and isinstance(b, Sock)
        assert a.is_output and not b.is_output, "link must go from output to input"
        assert a.node.tree is self.tree and b.node.tree is self.tree, "link across trees"
        assert a.enabled and b.enabled, "link to a disabled socket %s/%s" % (a.identifier, b.identifier)
        ok = a.type == b.type or (a.type in NUMERIC and b.type in NUMERIC) or (a.type == VEC and b.type == ROT)
        assert ok, "incompatible link %s -> %s" % (a.type, b.type)
        assert b.link is None, "input %s linked twice" % b.identifier
        b.link = a
        self.append((a, b))
        return (a, b)


class InterfaceItem:
    def __init__(self, name, in_out, kind, identifier):
        self.name, self.in_out, self.kind, self.identifier = name, in_out, kind, identifier
        self.item_type = "SOCKET"
        self.default_value = 0.0


class Interface:
    KINDS = {"NodeSocketGeometry": GEO, "NodeSocketFloat": V}

    def __init__(self):
        self.items = []

    def new_socket(self, name, in_out="INPUT", socket_type="NodeSocketFloat", description=""):
        assert in_out in ("INPUT", "OUTPUT") and socket_type in self.KINDS
        item = InterfaceItem(name, in_out, self.KINDS[socket_type], "Socket_%d" % len(self.items))
        self.items.append(item)
        return item


class Driver:
    def __init__(self):
        self.type = "AVERAGE"
        self.expression = ""


class FCurve:
    def __init__(self, path):
        self.data_path = path
        self.driver = Driver()


class Animated:
    def driver_add(self, path):
        assert self.resolve(path) is not None, "driver path does not resolve: %s" % path
        curve = FCurve(path)
        self.drivers.append(curve)
        return curve


class NodeTree(Animated):
    def __init__(self, name, kind):
        self.name, self.kind = name, kind
        self.nodes, self.links = Nodes(self), Links(self)
        self.interface = Interface()
        self.drivers = []
        self.is_modifier = False

    def resolve(self, path):
        head = 'nodes["'
        if not path.startswith(head):
            return None
        name, rest = path[len(head):].split('"]', 1)
        node = self.nodes[name]
        assert rest == ".outputs[0].default_value", rest
        return node.outputs[0]


class Cycles:
    def __init__(self):
        object.__setattr__(self, "emission_sampling", "AUTO")

    def __setattr__(self, key, value):
        assert key == "emission_sampling" and value in {"NONE", "AUTO", "FRONT", "BACK", "FRONT_BACK"}
        object.__setattr__(self, key, value)


class Material:
    def __init__(self, name):
        self.name = name
        self.node_tree = None
        self.diffuse_color = (0.8, 0.8, 0.8, 1.0)
        self.cycles = Cycles()

    @property
    def use_nodes(self):
        return self.node_tree is not None

    @use_nodes.setter
    def use_nodes(self, value):
        if value and self.node_tree is None:
            self.node_tree = NodeTree(self.name, "ShaderNodeTree")
            self.node_tree.nodes.new("ShaderNodeBsdfPrincipled")
            self.node_tree.nodes.new("ShaderNodeOutputMaterial")


class AttrData:
    PROPS = {"FLOAT": ("value", 1), "INT": ("value", 1), "BOOLEAN": ("value", 1),
             "FLOAT_VECTOR": ("vector", 3), "FLOAT_COLOR": ("color", 4)}

    def __init__(self, attr):
        self.attr = attr

    def foreach_set(self, prop, seq):
        want, width = self.PROPS[self.attr.data_type]
        assert prop == want, "%s attribute needs %r" % (self.attr.data_type, want)
        seq = list(seq)
        size = self.attr.mesh.domain_size(self.attr.domain)
        assert len(seq) == size * width, "%s: %d values for %d elements" % (self.attr.name, len(seq), size)
        self.attr.values = [tuple(seq[i:i + width]) for i in range(0, len(seq), width)] if width > 1 else seq


class Attribute:
    def __init__(self, mesh, name, data_type, domain):
        self.mesh, self.name, self.data_type, self.domain = mesh, name, data_type, domain
        self.data = AttrData(self)
        self.values = None


class Attributes(dict):
    def __init__(self, mesh):
        super().__init__()
        self.mesh = mesh

    def new(self, name, data_type, domain):
        assert data_type in AttrData.PROPS and domain in ("POINT", "EDGE", "FACE", "CORNER")
        assert name not in self, "attribute %s exists" % name
        attr = Attribute(self.mesh, name, data_type, domain)
        self[name] = attr
        return attr


class Polygons:
    def __init__(self, mesh):
        self.mesh = mesh
        self.material_index = None

    def __len__(self):
        return len(self.mesh.faces)

    def foreach_set(self, prop, seq):
        assert prop == "material_index" and len(seq) == len(self.mesh.faces)
        assert all(0 <= m < max(1, len(self.mesh.materials)) for m in seq), "material index out of range"
        self.material_index = list(seq)


class Mesh:
    def __init__(self, name):
        self.name = name
        self.verts, self.faces = [], []
        self.materials = []
        self.attributes = Attributes(self)
        self.polygons = Polygons(self)
        self.updated = False

    def from_pydata(self, verts, edges, faces):
        assert not edges
        n = len(verts)
        for f in faces:
            assert len(f) >= 3 and len(set(f)) == len(f), "degenerate face %r" % (f,)
            assert all(0 <= i < n for i in f), "index out of range"
        self.verts, self.faces = list(verts), [tuple(f) for f in faces]

    def domain_size(self, domain):
        return {"POINT": len(self.verts), "FACE": len(self.faces),
                "CORNER": sum(len(f) for f in self.faces)}[domain]

    def update(self):
        self.updated = True


class Modifier(dict):
    """Blender 5.2.5 refuses id properties on a modifier (review-09 blocker)."""

    def __init__(self, name, kind):
        super().__init__()
        assert kind == "NODES"
        self.name, self.type, self.node_group = name, kind, None

    def __setitem__(self, key, value):
        raise TypeError("bpy_struct[key] = val: id properties not supported for this type")


class Modifiers(list):
    def new(self, name, kind):
        mod = Modifier(name, kind)
        self.append(mod)
        return mod


class Object(Animated):
    def __init__(self, name, data):
        self.name, self.data = name, data
        self.location = (0.0, 0.0, 0.0)
        self.modifiers = Modifiers()
        self.drivers = []
        self.props = {}
        self.collections = []

    def __setitem__(self, key, value):
        self.props[key] = value

    def __getitem__(self, key):
        return self.props[key]

    def resolve(self, path):
        head = 'modifiers["'
        if not path.startswith(head):
            return None
        name, rest = path[len(head):].split('"]', 1)
        mod = next(m for m in self.modifiers if m.name == name)
        key = rest[2:-2]
        assert rest == '["%s"]' % key and key in mod, "modifier input %s missing" % key
        return mod


class Collection:
    def __init__(self, name):
        self.name = name
        self.objects = Linker(self)


class Linker(list):
    def __init__(self, coll):
        super().__init__()
        self.coll = coll

    def link(self, ob):
        assert ob not in self, "object linked twice"
        ob.collections.append(self.coll)
        self.append(ob)


class IDs(list):
    def __init__(self, factory):
        super().__init__()
        self.factory = factory

    def _unique(self, name):
        names = {x.name for x in self}
        if name not in names:
            return name
        i = 1
        while "%s.%03d" % (name, i) in names:
            i += 1
        return "%s.%03d" % (name, i)

    def new(self, name, *args):
        item = self.factory(self._unique(name), *args)
        self.append(item)
        return item


class Data:
    def __init__(self):
        self.meshes = IDs(Mesh)
        self.objects = IDs(Object)
        self.materials = IDs(Material)
        self.node_groups = IDs(NodeTree)


class FakeBpy:
    def __init__(self):
        self.data = Data()
        self.ops = Tripwire("bpy.ops")
        self.context = Tripwire("bpy.context")


def fake_ctx(stage, bpy=None):
    bpy = bpy or FakeBpy()
    shared_mats = {k: bpy.data.materials.new("shared_" + k) for k in SPEC["materials"]}
    coll = Collection("unit-09")
    return dict(bpy=bpy, scene=Tripwire("scene"), stage=stage, spec=SPEC, materials=shared_mats,
                collection=coll, lots=SPEC["example_lots"], root=ROOT)


def run_driver(expression, frame):
    """Evaluate a driver with Blender's simple-expression subset only."""
    tree = ast.parse(expression, mode="eval")
    for node in ast.walk(tree):
        assert isinstance(node, (ast.Expression, ast.BinOp, ast.Constant, ast.Name, ast.Load,
                                 ast.Add, ast.Sub, ast.Mult, ast.Div, ast.UnaryOp, ast.USub)), node
        if isinstance(node, ast.Name):
            assert node.id == "frame"
    return eval(compile(tree, "<driver>", "eval"), {"__builtins__": {}}, {"frame": frame})


# --------------------------------------------------------------------------
# Graph evaluation on the fake data
# --------------------------------------------------------------------------
def _math(op, a, b, c, clamp):
    r = {"ADD": lambda: a + b, "SUBTRACT": lambda: a - b, "MULTIPLY": lambda: a * b,
         "DIVIDE": lambda: a / b if b else 0.0, "MULTIPLY_ADD": lambda: a * b + c,
         "SINE": lambda: math.sin(a), "COSINE": lambda: math.cos(a), "FRACT": lambda: a - math.floor(a),
         "SQRT": lambda: math.sqrt(a) if a > 0 else 0.0, "GREATER_THAN": lambda: 1.0 if a > b else 0.0,
         "LESS_THAN": lambda: 1.0 if a < b else 0.0, "MINIMUM": lambda: min(a, b),
         "MAXIMUM": lambda: max(a, b), "FLOOR": lambda: math.floor(a), "EXPONENT": lambda: math.exp(a),
         "POWER": lambda: a ** b if a > 0 else 0.0}[op]()
    return min(1.0, max(0.0, r)) if clamp else r


def point_free(out):
    """True when an output does not read per-point data (only the frame).

    The flag lives on the socket object itself: id() keys would be reused by
    the sockets of a later graph once an earlier graph is freed.
    """
    flag = out.__dict__.get("_point_free")
    if flag is None:
        kind = out.node.bl_idname
        if kind in ("GeometryNodeInputPosition", "GeometryNodeInputNamedAttribute"):
            flag = False
        else:
            flag = all(point_free(s.link) for s in out.node.inputs if s.link is not None)
        out._point_free = flag
    return flag


class FieldEval:
    """Evaluate GN fields per point in the context of one geometry."""

    def __init__(self, geometry, frame):
        self.geo, self.frame = geometry, frame
        self.once = {}

    def value(self, sock, i):
        v = sock.default_value if sock.link is None else self.output(sock.link, i)
        if sock.type == VEC and isinstance(v, float):
            return (v, v, v)                      # implicit float -> vector
        if sock.type == B and isinstance(v, float):
            return v > 0.0                        # implicit float -> boolean
        return v

    def output(self, out, i):
        if point_free(out):
            key = id(out)
            if key not in self.once:
                self.once[key] = self._output(out, i)
            return self.once[key]
        return self._output(out, i)

    def _output(self, out, i):
        node, kind = out.node, out.node.bl_idname
        if kind == "ShaderNodeMath":
            a, b, c = (self.value(node.inputs[k], i) for k in range(3))
            return _math(node.operation, a, b, c, node.use_clamp)
        if kind == "ShaderNodeSeparateXYZ":
            return self.value(node.inputs[0], i)["XYZ".index(out.name)]
        if kind == "ShaderNodeCombineXYZ":
            return tuple(self.value(node.inputs[k], i) for k in range(3))
        if kind == "GeometryNodeInputPosition":
            return self.geo["position"][i]
        if kind == "GeometryNodeInputNamedAttribute":
            assert out.enabled and out.type == NAMED_TYPES[node.data_type]
            return self.geo["attrs"][node.inputs["Name"].default_value][i]
        if kind == "GeometryNodeInputSceneTime":
            return float(self.frame) if out.name == "Frame" else self.frame / SPEC["fps"]
        raise AssertionError("field node %s not supported" % kind)


def eval_geometry(sock, mesh, frame):
    """Evaluate the geometry flowing into ``sock`` on the fake snow mesh."""
    src = sock.link
    assert src is not None, "geometry input %s not linked" % sock.name
    node, kind = src.node, src.node.bl_idname
    if kind == "NodeGroupInput":
        return {"position": list(mesh.verts),
                "attrs": {n: a.values for n, a in mesh.attributes.items() if a.domain == "POINT"}}
    if kind == "GeometryNodeSetPosition":
        geo = eval_geometry(node.inputs["Geometry"], mesh, frame)
        fe = FieldEval(geo, frame)
        pos = [fe.value(node.inputs["Position"], i) for i in range(len(geo["position"]))]
        return {"position": pos, "attrs": geo["attrs"]}
    if kind == "GeometryNodeInstanceOnPoints":
        geo = eval_geometry(node.inputs["Points"], mesh, frame)
        proto = eval_geometry(node.inputs["Instance"], mesh, frame)
        fe = FieldEval(geo, frame)
        out = []
        for i, p in enumerate(geo["position"]):
            if fe.value(node.inputs["Selection"], i):
                out.append((geo["attrs"]["id"][i], p, fe.value(node.inputs["Scale"], i)))
        return {"instances": out, "prototype": proto}
    if kind == "GeometryNodeMeshIcoSphere":
        return {"mesh": "ico", "radius": node.inputs["Radius"].default_value,
                "subdivisions": node.inputs["Subdivisions"].default_value}
    if kind in ("GeometryNodeSetShadeSmooth", "GeometryNodeSetMaterial"):
        geo = dict(eval_geometry(node.inputs["Geometry"], mesh, frame))
        if kind == "GeometryNodeSetMaterial":
            geo["material"] = node.inputs["Material"].default_value
        else:
            geo["smooth"] = node.inputs["Shade Smooth"].default_value
        return geo
    raise AssertionError("geometry node %s not supported" % kind)


def snow_instances(ob, frame):
    tree = ob.modifiers[0].node_group
    out = next(n for n in tree.nodes if n.bl_idname == "NodeGroupOutput")
    return eval_geometry(out.inputs["Geometry"], ob.data, frame)


def shader_value(sock, mesh, vertex, frame, tree):
    """Evaluate a scalar shader socket for one vertex of a mesh."""
    if sock.link is None:
        return sock.default_value
    out = sock.link
    node, kind = out.node, out.node.bl_idname
    if kind == "ShaderNodeMath":
        a, b, c = (shader_value(node.inputs[k], mesh, vertex, frame, tree) for k in range(3))
        return _math(node.operation, a, b, c, node.use_clamp)
    if kind == "ShaderNodeSeparateXYZ":
        return shader_value(node.inputs[0], mesh, vertex, frame, tree)["XYZ".index(out.name)]
    if kind == "ShaderNodeAttribute":
        assert node.attribute_type == "GEOMETRY"
        values = mesh.attributes[node.attribute_name].values
        return values[vertex] if out.name in ("Vector", "Color", "Fac") else None
    if kind == "ShaderNodeValue":
        curve = next(c for c in tree.drivers if c.data_path == 'nodes["%s"].outputs[0].default_value' % node.name)
        return run_driver(curve.driver.expression, frame)
    raise AssertionError("shader node %s not supported" % kind)


# --------------------------------------------------------------------------
# Helpers
# --------------------------------------------------------------------------
def project(frame, p):
    """Image UV from the top left (as contract.project) and depth; None behind."""
    x, y, z, shift = CONTRACT.pose(frame)
    c = SPEC["camera"]
    d = p[1] - y
    if d <= 1e-6:
        return None
    k = c["lens"] / (d * c["sensor"])
    return 0.5 - shift + (p[0] - x) * k, 0.5 - (p[2] - z) * k * 16.0 / 9.0, d


def world(buf):
    cx, cy, cz = W.tree_center(SPEC)
    return [(v[0] + cx, v[1] + cy, v[2] + cz) for v in buf.verts]


def signed_volume(verts, faces):
    vol = 0.0
    for f in faces:
        a = verts[f[0]]
        for i in range(1, len(f) - 1):
            b, c = verts[f[i]], verts[f[i + 1]]
            vol += (a[0] * (b[1] * c[2] - b[2] * c[1]) - a[1] * (b[0] * c[2] - b[2] * c[0])
                    + a[2] * (b[0] * c[1] - b[1] * c[0])) / 6.0
    return vol


# --------------------------------------------------------------------------
# Tests
# --------------------------------------------------------------------------
REVIEW_FRAMES = (1, 81, 144, 207, 288)
CLOSEUP_FRAMES = (279, 288, 289, 320, 342, 343, 352, 372, 408, 432)
LAST = W.continuity(SPEC)["marks"]["closeup_last"]


def eye_at(frame):
    return W.camera_at(frame, SPEC, CONTRACT.pose)[0]


class Viewer:
    """Camera of one frame for fast in-frame tests (same maths as project_uv)."""

    def __init__(self, frame):
        self.eye, self.fwd, self.shift, lens, _ = W.camera_at(frame, SPEC, CONTRACT.pose)
        self.right, self.up = W.camera_axes(self.fwd)
        self.k = lens / SPEC["camera"]["sensor"]

    def sees(self, p):
        d = (p[0] - self.eye[0], p[1] - self.eye[1], p[2] - self.eye[2])
        depth = W._dot(d, self.fwd)
        if depth <= 0.0:
            return False
        u = 0.5 - self.shift + W._dot(d, self.right) * self.k / depth
        v = 0.5 - W._dot(d, self.up) * self.k * 16.0 / 9.0 / depth
        return 0.0 <= u <= 1.0 and 0.0 <= v <= 1.0


def old_spec():
    """The first-round spec: no continuity block, no exposure in ctx."""
    spec = json.loads(json.dumps(SPEC))
    spec.pop("continuity", None)
    return spec


class ContractTests(unittest.TestCase):
    def test_spec_values_and_fallback(self):
        self.assertEqual(W.TREE_STAGE, "home")
        self.assertEqual(W.SNOW_Y_LIMIT, -0.12)
        cont = SPEC.get("continuity", {})
        tree = cont.get("tree", W.FALLBACK["tree"])
        hero = cont.get("hero", W.FALLBACK["hero"])
        self.assertEqual(W.tree_center(SPEC), tuple(float(v) for v in tree["center"]))
        self.assertEqual((W.tree_height(SPEC), W.tree_radius(SPEC)), (tree["height"], tree["radius"]))
        self.assertEqual(W.hero_ball(SPEC), (tuple(float(v) for v in hero["center"]), hero["radius"]))
        old = old_spec()
        self.assertEqual(W.tree_center(old), (3.65, 2.75, 0.0))
        self.assertEqual(W.hero_ball(old), ((3.40, 2.38, 1.34), 0.085))
        self.assertEqual(W.exposure_ev({}, old), -1.05)
        self.assertEqual(W.exposure_ev({"exposure": -0.5}, old), -0.5)

    def test_source_rules(self):
        src = (HERE / "build.py").read_text(encoding="utf8")
        tree = ast.parse(src)
        imported = {a.name for n in ast.walk(tree) if isinstance(n, (ast.Import, ast.ImportFrom))
                    for a in n.names} | {n.module for n in ast.walk(tree) if isinstance(n, ast.ImportFrom)}
        self.assertTrue(imported <= {"bisect", "importlib.util", "math", "pathlib", "Path"}, imported)
        self.assertNotIn("bpy.ops", src)
        self.assertNotIn(".frame_set", src)
        self.assertNotIn("mod[", src)                 # no modifier id properties (5.2.5)
        self.assertNotIn("driver_add('modifiers", src)
        self.assertNotIn('driver_add(\'modifiers', src)

    def test_closeup_camera_mirror(self):
        for f in (1, 100, 288):
            self.assertEqual(eye_at(f), CONTRACT.pose(f)[:3])
        want = {279: (0.57699, 0.53509), 288: (0.56547, 0.53354), 352: (0.52440, 0.51641), 432: (0.5, 0.5)}
        hero = W.hero_ball(SPEC)[0]
        for f, uv in want.items():
            got = W.project_uv(f, hero, SPEC, CONTRACT.pose)
            self.assertAlmostEqual(got[0], uv[0], delta=6e-6)
            self.assertAlmostEqual(got[1], uv[1], delta=6e-6)
        ext = ROOT / "core" / "extension.py"
        if ext.exists():                                  # new base: compare with the shared module
            sys.path.insert(0, str(ROOT / "core"))
            import extension
            worst = max(max(abs(a - b) for a, b in zip(extension.camera_at(f)[0] + extension.camera_at(f)[1],
                                                       eye_at(f) + W.camera_at(f, SPEC, CONTRACT.pose)[1]))
                        for f in range(1, LAST + 1))
            REPORT["camera_vs_extension"] = worst
            self.assertLess(worst, 1e-9)

    def test_stream_is_keyed_and_repeatable(self):
        a = [W.Stream(1729, "k", 1).random() for _ in range(3)]
        self.assertEqual(a, [W.Stream(1729, "k", 1).random() for _ in range(3)])
        self.assertNotEqual(W.Stream(1729, "k", 1).random(), W.Stream(1729, "k", 2).random())
        g = W.Stream(5)
        vals = [g.random() for _ in range(20000)]
        self.assertTrue(0.49 < sum(vals) / len(vals) < 0.51 and min(vals) >= 0.0 and max(vals) < 1.0)


class SnowTests(unittest.TestCase):
    def setUp(self):
        d = shared()
        self.layout, self.flakes = d["layout"], d["flakes"]

    def test_counts_and_memory(self):
        n = len(self.flakes)
        self.assertTrue(4000 < n < 14000, n)
        ids = [f[0] for f in self.flakes]
        self.assertEqual(len(set(ids)), n)
        base = n * (12 + 4 + 3 * 12)          # position, id, three vector attributes
        instances = n * (64 + 4 + 3 * 12)     # transform, id, propagated attributes
        REPORT.update(snow_flakes=n, snow_points_bytes=base, snow_instances_bytes=instances,
                      snow_prototype="ico sphere subdiv 2, 42 vertices / 80 triangles",
                      snow_tris_if_realized=n * 80)
        self.assertLess(base + instances, 2_000_000)

    def test_bounds_keep_snow_outdoors(self):
        lim = W.SNOW_Y_LIMIT
        worst = max(f[2] + f[9] + f[5] for f in self.flakes)   # y0 + sway + radius
        REPORT["snow_max_y_extent"] = round(worst, 4)
        self.assertLess(worst, lim - 0.02)
        worst_t = -1e9
        for frame in range(1, SPEC["frames"] + 1, 7):
            for fid, x, y, z, scale, kept in W.snow_at(self.flakes, self.layout, frame):
                worst_t = max(worst_t, y + scale)
        self.assertLess(worst_t, lim)

    def test_loop_and_endpoint(self):
        # Round 3: frame 289 is the first close-up frame, the eye is elsewhere
        # than at frame 1, so only the positions loop; the size fade follows the eye.
        a = W.snow_at(self.flakes, self.layout, 1)
        b = W.snow_at(self.flakes, self.layout, 1 + SPEC["frames"])
        last = W.snow_at(self.flakes, self.layout, SPEC["frames"])
        err = max(max(abs(p[k] - q[k]) for k in (1, 2, 3)) for p, q in zip(a, b))
        moved = max(math.dist(p[1:4], q[1:4]) for p, q in zip(a, last))
        REPORT["snow_loop_error_m"] = err
        self.assertLess(err, 1e-9)
        self.assertGreater(moved, 0.005)

    def test_forward_and_reverse_frames(self):
        forward = {f: W.snow_at(self.flakes, self.layout, f) for f in REVIEW_FRAMES}
        backward = {f: W.snow_at(self.flakes, self.layout, f) for f in reversed(REVIEW_FRAMES)}
        self.assertEqual(forward, backward)
        self.assertEqual(len({tuple(forward[f][0][1:4]) for f in REVIEW_FRAMES}), len(REVIEW_FRAMES))

    def test_time_uses_source_fps(self):
        self.assertEqual(W.frame_time(1, 60), 0.0)
        self.assertAlmostEqual(W.frame_time(289, 60), 4.8)
        f = self.flakes[:400]
        a, b = W.snow_at(f, self.layout, 1), W.snow_at(f, self.layout, 3)
        drops = [p[3] - q[3] for p, q, fl in zip(a, b, f) if p[3] > q[3]]
        speeds = sorted(d / (2.0 / 60.0) for d in drops)
        self.assertAlmostEqual(speeds[0], W.SNOW_SPEED[0], delta=0.03)
        self.assertAlmostEqual(speeds[-1], W.SNOW_SPEED[1], delta=0.03)

    def test_wrap_is_invisible(self):
        flakes = self.flakes[::3]
        prev = W.snow_at(flakes, self.layout, 1)
        for frame in range(2, SPEC["frames"] + 2):
            cur = W.snow_at(flakes, self.layout, frame)
            for p, q, fl in zip(prev, cur, flakes):
                if abs(q[3] - p[3]) > 0.5:          # wrapped from bottom to top
                    self.assertLess(p[4] / fl[5], 0.05)
                    self.assertLess(q[4] / fl[5], 0.05)
            prev = cur

    def test_camera_clearance_and_soft_growth(self):
        # Round 3: the clearance follows the eye on the rail and on the close-up
        # (the camera now flies through the snow), so it is checked to 432.
        radius = {f[0]: f[5] for f in self.flakes}
        worst_full = worst_any = 9.0
        jumps, hidden_jumps = [], []
        prev = None
        for frame in range(1, LAST + 1):
            view = Viewer(frame)
            cur = {}
            for fid, x, y, z, scale, kept in W.snow_at(self.flakes, self.layout, frame):
                if not kept:
                    continue
                d = math.dist((x, y, z), view.eye)
                worst_any = min(worst_any, d)
                if scale > 0.999 * radius[fid]:
                    worst_full = min(worst_full, d)
                cur[fid] = scale
                if prev is not None and fid not in prev and d < 1.0:
                    (jumps if view.sees((x, y, z)) else hidden_jumps).append(scale / radius[fid])
            prev = cur
        REPORT.update(snow_min_distance_to_lens=round(worst_any, 3),
                      snow_full_size_min_distance=round(worst_full, 3),
                      snow_near_appear_max_share_in_view=round(max(jumps or [0.0]), 3),
                      snow_near_appear_max_share_off_view=round(max(hidden_jumps or [0.0]), 3))
        self.assertGreater(worst_any, W.SNOW_CLEAR[0])
        self.assertGreater(worst_full, W.SNOW_CLEAR[1] - 0.05)
        self.assertLess(max(jumps or [0.0]), 0.1)         # no sudden pop inside the frame

    def test_no_flakes_in_front_after_glass(self):
        glass = max(SPEC.get("continuity", {}).get("glass_y", [0.012]))
        inside = [f for f in range(SPEC["frames"] + 1, LAST + 1) if eye_at(f)[1] > glass]
        self.assertEqual(inside[0], 343)
        seen = 0
        for frame in inside:
            view = Viewer(frame)
            seen += sum(1 for fid, x, y, z, scale, kept in W.snow_at(self.flakes, self.layout, frame)
                        if kept and view.sees((x, y, z)))
        REPORT["snow_in_view_after_glass"] = seen
        self.assertEqual(seen, 0)

    def test_seams_and_reverse(self):
        frames = list(range(280, 300)) + list(range(336, 350))
        step = {}
        for f in frames:
            a = W.snow_at(self.flakes[::7], self.layout, f)
            b = W.snow_at(self.flakes[::7], self.layout, f + 1)
            step[f] = max(math.dist(p[1:4], q[1:4]) for p, q in zip(a, b) if p[5] and q[5])
        typical = max(v for f, v in step.items() if f not in (288, 342))
        REPORT["snow_seam_steps_m"] = {"288_289": round(step[288], 4), "342_343": round(step[342], 4),
                                       "typical_max": round(typical, 4)}
        self.assertLessEqual(step[288], typical * 1.05)
        self.assertLessEqual(step[342], typical * 1.05)
        forward = [W.snow_at(self.flakes[::11], self.layout, f) for f in (287, 288, 289, 342, 343)]
        backward = [W.snow_at(self.flakes[::11], self.layout, f) for f in (343, 342, 289, 288, 287)][::-1]
        self.assertEqual(forward, backward)

    def test_size_follows_depth_and_near_layer_is_thin(self):
        cy = self.layout["axis"][0]
        front = [(f[2] - cy, f[5]) for f in self.flakes if f[0] < 1000000]
        near = [r / d for d, r in front if 0.3 < d < 0.5]
        far = [r / d for d, r in front if 1.4 < d < 1.6]
        ratio = (sum(near) / len(near)) / (sum(far) / len(far))
        layer = self.layout["layers"][0]
        span = layer[1] - layer[0]
        dens_near = sum(1 for d, _ in front if 0.2 < d < 0.6) / 0.4
        dens_far = sum(1 for d, _ in front if 1.0 < d < span) / (span - 1.0)
        REPORT.update(snow_near_far_projected_ratio=round(ratio, 2),
                      snow_near_far_density_ratio=round(dens_near / dens_far, 2))
        self.assertLess(ratio, 2.6)                       # 3.5 without the depth factor
        self.assertLess(dens_near / dens_far, 0.75)

    def test_fill_follows_exposure(self):
        self.assertAlmostEqual(W.snow_fill(-1.05), W.SNOW_FILL * 2 ** 1.05)
        self.assertAlmostEqual(W.snow_fill(0.0), W.SNOW_FILL)
        world = 0.31 * 0.24                               # proof.py dusk sky, green channel
        lit = 0.86 * world * 2 ** -1.05                   # white diffuse under the sky only
        filled = (lit + W.snow_fill(-1.05) * W.SNOW_FILL_COLOR[1]) * 2 ** -1.05
        REPORT.update(snow_value_sky_only=round(lit, 3), snow_value_with_fill=round(filled, 3))
        self.assertGreater(filled, 4 * lit)

    def test_visible_density(self):
        counts, thirds = [], [0, 0, 0]
        for frame in range(1, SPEC["frames"] + 1, 4):
            n = 0
            for fid, x, y, z, scale, kept in W.snow_at(self.flakes, self.layout, frame):
                if not kept:
                    continue
                uvd = project(frame, (x, y, z))
                if uvd and 0.0 <= uvd[0] <= 1.0 and 0.0 <= uvd[1] <= 1.0:
                    n += 1
                    thirds[min(2, int(uvd[0] * 3))] += 1
            counts.append(n)
        mean = sum(counts) / len(counts)
        REPORT.update(snow_visible_mean=round(mean, 1), snow_visible_min=min(counts),
                      snow_visible_max=max(counts))
        self.assertTrue(25 <= mean <= 160, mean)
        self.assertGreater(min(thirds) / max(thirds), 0.6)


class SpruceTests(unittest.TestCase):
    def setUp(self):
        d = shared()
        self.model, self.bufs, self.scale, self.front = d["model"], d["bufs"], d["scale"], d["front"]
        self.hero = self.model["ornaments"]["polished"]
        self.center = W.tree_center(SPEC)

    def guard(self):
        return W.Guard(self.hero["center"], self.hero["radius"], W.hero_cameras(SPEC, CONTRACT))

    def test_bounds_height_radius(self):
        cx, cy, _ = self.center
        pts = [v for b in self.bufs.values() for v in world(b)]
        zmax = max(p[2] for p in pts)
        rmax = max(math.hypot(p[0] - cx, p[1] - cy) for p in pts)
        REPORT.update(tree_height=round(zmax, 6), tree_radius=round(rmax, 4), tree_scale=self.scale)
        self.assertAlmostEqual(zmax, W.tree_height(SPEC), places=9)
        self.assertGreaterEqual(min(p[2] for p in pts), 0.0)
        self.assertLessEqual(rmax, W.tree_radius(SPEC))
        self.assertEqual(self.scale["scale_r"], 1.0)
        self.assertAlmostEqual(self.scale["scale_z"], 1.0, delta=0.01)

    def test_irregular_tiers_and_short_shoots(self):
        zs = self.model["whorls"]
        gaps = [b - a for a, b in zip(zs, zs[1:])]
        mean = sum(gaps) / len(gaps)
        cv = math.sqrt(sum((g - mean) ** 2 for g in gaps) / len(gaps)) / mean
        hanging = sum(1 for t in self.model["twigs"] if t.get("hanging")) / len(self.model["twigs"])
        trunk_shoots = sum(1 for t in self.model["twigs"] if t["key"][0] == 77)
        needles = self.bufs["09_spruce_needles"]
        REPORT.update(whorls=len(zs), whorl_gap_cv=round(cv, 3), hanging_share=round(hanging, 3),
                      trunk_shoots=trunk_shoots, needle_verts_per_needle=round(len(needles.verts) / len(needles.faces), 2))
        self.assertEqual(len(zs), 15)
        self.assertGreater(cv, 0.12)
        self.assertTrue(0.2 < hanging < 0.6, hanging)
        self.assertGreater(trunk_shoots, 60)
        self.assertLess(len(needles.verts) / len(needles.faces), 2.5)
        widths = []
        for f in needles.faces[:3000]:
            a, b, _ = (needles.verts[i] for i in f)
            widths.append(math.dist(a, b))
        self.assertGreater(max(widths) / min(widths), 1.6)   # no uniform needles

    def test_asymmetric_compact_crown(self):
        sectors = [0.0] * 8
        sx = sy = 0.0
        for t in self.model["tufts"]:
            p = t[0]
            k = int((math.atan2(p[1], p[0]) % W.TAU) / W.TAU * 8) % 8
            sectors[k] = max(sectors[k], math.hypot(p[0], p[1]))
            sx += p[0]
            sy += p[1]
        n = len(self.model["tufts"])
        offset = math.hypot(sx / n, sy / n)
        ratio = max(sectors) / min(sectors)
        REPORT.update(crown_sector_ratio=round(ratio, 3), crown_centroid_offset=round(offset, 4))
        self.assertGreater(ratio, 1.12)
        self.assertGreater(offset, 0.01)
        self.assertTrue(0.55 < 2 * max(sectors) / W.tree_height(SPEC) < 0.75)

    def test_structure_and_budget(self):
        m = self.model
        orders = {1: len(m["branches"]), 2: len(m["twigs"]), 3: len(m["small"])}
        stats = {k: W.mesh_stats(b) for k, b in self.bufs.items()}
        tris = sum(s["tris"] for s in stats.values())
        data = sum(s["data_bytes"] for s in stats.values())
        cache = sum(s["cache_bytes"] for s in stats.values())
        REPORT.update(branches_by_order=orders, tufts=len(m["tufts"]),
                      needles=len(self.bufs["09_spruce_needles"].faces), tree_tris=tris,
                      tree_mesh_data_mb=round(data / 1e6, 2), tree_mesh_cache_mb=round(cache / 1e6, 2),
                      tree_objects={k: (s["verts"], s["tris"]) for k, s in stats.items()})
        self.assertGreater(orders[1], 120)
        self.assertGreater(orders[2], 1000)
        # Round 5 adds single needles on the near branches (budget split in NearLayerTests);
        # the far rows stay one triangle per blade.  Was < 320 000 and < 36 MB in round 4.
        self.assertLess(tris, 520000)
        self.assertLess(data + cache, 52_000_000)

    def test_meshes_valid_and_outward(self):
        for name, b in self.bufs.items():
            n = len(b.verts)
            self.assertEqual(len(b.faces), len(b.mats), name)
            for f in b.faces:
                self.assertTrue(len(set(f)) == len(f) >= 3 and max(f) < n, name)
            for kind, data in b.attrs.values():
                self.assertEqual(len(data), n, name)
            for kind, data in b.face_attrs.values():
                self.assertEqual(len(data), len(b.faces), name)
        probe = W.Buf("probe")
        W.sphere(probe, (0.0, 0.0, 0.0), 0.05, 1.3, 20, 10)
        self.assertGreater(signed_volume(probe.verts, probe.faces), 0.0)
        probe = W.Buf("probe")
        W.ellipsoid_ico(probe, (1.0, 2.0, 3.0), (0.3, 0.2, 1.0), 0.003, 0.005)
        self.assertGreater(signed_volume(probe.verts, probe.faces), 0.0)
        probe = W.Buf("probe")
        W.tube(probe, [(0, 0, 0), (0.1, 0.02, 0.2), (0.15, 0.1, 0.3)], [0.02, 0.015, 0.01], 8,
               end="flat", start="flat")
        self.assertGreater(signed_volume(probe.verts, probe.faces), 0.0)
        probe = W.Buf("probe")
        W.torus(probe, (0.0, 0.0, 0.0), (0.2, 1.0, 0.1), 0.05, 0.01)
        self.assertGreater(signed_volume(probe.verts, probe.faces), 0.0)

    def test_hero_ball_at_continuity(self):
        center_w, radius = W.hero_ball(SPEC)
        c = tuple(a + b for a, b in zip(self.hero["center"], self.center))
        self.assertTrue(all(abs(a - b) < 1e-12 for a, b in zip(c, center_w)))
        self.assertEqual(self.hero["radius"], radius)
        buf = self.bufs["09_ornament_polished"]
        ball = [world(buf)[i] for f, m in zip(buf.faces, buf.mats) if m == 0 for i in f]
        reach = max(math.dist(p, center_w) for p in ball)
        self.assertAlmostEqual(reach, radius, places=9)
        rows = {}
        for f in (235, 250, 279, 288):
            u, v, d = project(f, center_w)
            k = SPEC["camera"]["lens"] / SPEC["camera"]["sensor"]
            rows[f] = (round(u, 4), round(v, 4), round(2 * radius * k / d * 1920, 1))
        REPORT["hero_uv_and_diameter_px"] = rows
        self.assertAlmostEqual(rows[288][0], 0.565, delta=0.003)
        self.assertAlmostEqual(rows[288][1], 0.534, delta=0.003)

    def test_hero_hardware_and_collisions(self):
        h = self.hero
        c, r = h["center"], h["radius"]
        carrier = next(b for b in self.model["branches"] if b.get("carrier"))
        hang = h["hang"]
        self.assertAlmostEqual(min(math.dist(hang, p) for p in carrier["line"].points), 0.0, places=9)
        # the hang height of rounds 2-4 stays, so the carrier and the crown keep their place
        self.assertAlmostEqual(hang[2] - (c[2] + r), W.CAP[0] + 1.75 * W.RING[0] + W.RING[1]
                               + W.CORD[0] + W.TWIG_AT_HANG, places=9)
        buf = self.bufs["09_ornament_polished"]
        hardware = [buf.verts[i] for f, m in zip(buf.faces, buf.mats) if m == 1 for i in f]
        top = max(p[2] for p in hardware)
        support = h["chain"]["support_point"][2]          # round 5: the hook bend lies over the bark
        self.assertAlmostEqual(top, support + 2 * W.HOOK[0] - W.PRESS, delta=0.0001)
        self.assertGreater(support, hang[2] * self.scale["scale_z"] + 0.9 * W.TWIG_AT_HANG)
        for t in self.model["tufts"]:
            self.assertGreater(math.dist(t[0], c), r + t[4] + 0.004)
        for item in self.model["branches"] + self.model["twigs"] + self.model["small"]:
            pts, radii = item["line"].points, item["line"].radii
            for a, b, rr in zip(pts, pts[1:], radii):
                self.assertGreater(W._seg_dist(c, a, b), r + rr, item["key"])
        REPORT["hero_hook_drop_mm"] = round(h["chain"]["hook_drop"] * 1000, 2)

    def test_hero_close_up_detail(self):
        h = self.hero
        c, r = h["center"], h["radius"]
        buf = self.bufs["09_ornament_polished"]
        ball = {i for f, m in zip(buf.faces, buf.mats) if m == 0 for i in f}
        self.assertEqual(len(ball), W.HERO_SEGMENTS[0] * (W.HERO_SEGMENTS[1] - 1) + 2)
        # Round 5 crimped cap: sharp ribs on the skirt that fade into a smooth shoulder
        zt = c[2] + r
        lo, hi = h["parts"]["cap"]
        cap = {i for f in buf.faces[lo:hi] for i in f}

        def ring(dz):
            pts = [buf.verts[i] for i in cap if abs(buf.verts[i][2] - (zt + dz)) < 1e-12]
            pts.sort(key=lambda p: math.atan2(p[1] - c[1], p[0] - c[0]))
            return [math.hypot(p[0] - c[0], p[1] - c[1]) for p in pts]
        waist = ring(0.0016)
        self.assertEqual(len(waist), W.CAP_RIBS[0] * W.CAP_RIBS[1])
        self.assertAlmostEqual(max(waist) - min(waist), 0.0007, delta=1e-6)      # rib depth peak to valley
        peaks = sum(1 for k in range(len(waist)) if waist[k] > waist[k - 1] and waist[k] >= waist[(k + 1) % len(waist)])
        self.assertEqual(peaks, W.CAP_RIBS[0])
        shoulder = ring(0.0106)
        self.assertLess(max(shoulder) - min(shoulder), 1e-9)                       # smooth top
        # the flange bead rests on the glass, the hole fits the pinched eyelet legs
        seat = h["cap"][0]
        self.assertAlmostEqual(math.hypot(W.CAP_BEAD[0], seat - c[2]), r + W.CAP_BEAD[1] - W.PRESS, places=12)
        ch = h["chain"]
        REPORT["hanger_chain_mm"] = {k: round(v * 1000, 4) for k, v in ch.items()
                                     if k in ("support_gap", "hook_eyelet_gap", "eyelet_hole_play", "cap_glass_gap",
                                              "plumb_offset")}
        REPORT["hook_contact_point_world"] = tuple(round(a + b, 5) for a, b in zip(ch["support_point"], self.center))
        self.assertAlmostEqual(ch["support_gap"], -W.PRESS, places=9)
        self.assertAlmostEqual(ch["cap_glass_gap"], -W.PRESS, places=12)
        self.assertAlmostEqual(ch["eyelet_hole_play"], W.WIRE_PLAY, places=12)
        self.assertTrue(-2 * W.PRESS <= ch["hook_eyelet_gap"] <= 0.0, ch["hook_eyelet_gap"])
        # no needle reaches the gold shell
        needles = self.bufs["09_spruce_needles"]
        close = min(math.dist(v, c) for v in needles.verts if abs(v[2] - c[2]) < 0.2) - r
        REPORT["needle_clearance_mm"] = round(close * 1000, 2)
        self.assertGreater(close, 0.002)
        # nearest tufts: single needles (round 5: whole near branches, see NearLayerTests)
        near = self.model["near_tufts"]
        REPORT.update(near_tufts=len(near), window_pruned_tufts=self.model["window_pruned"])
        self.assertTrue(100 <= len(near) <= 500, len(near))

    def _halo_inside(self, np, halo, pts):
        """Vectorised Halo.touches(p) for many points (extent 0)."""
        pts = np.asarray(pts, dtype=np.float64)
        inside = np.zeros(len(pts), dtype=bool)
        for eye, b, dist, rho, delta, right, up in halo.cams:
            d = pts - np.asarray(eye)
            along = d @ np.asarray(b)
            n = np.linalg.norm(d, axis=1)
            ang = np.arccos(np.clip(along / n, -1.0, 1.0))
            lat = d - along[:, None] * np.asarray(b)
            th = np.degrees(np.arctan2(lat @ np.asarray(up), lat @ np.asarray(right))) % 360.0
            inside |= ((along <= dist + W.HALO[1]) & (along >= dist - 1.5 * halo.r) & (ang > rho)
                       & (ang <= rho + delta) & (th >= W.HALO_ARC[0]) & (th < W.HALO_ARC[1]))
        return inside

    def _needle_points(self, np, buf):
        V = np.asarray(buf.verts, dtype=np.float64)
        c = np.asarray(self.hero["center"])
        keep = np.linalg.norm(V - c, axis=1) < 0.45
        pts = [V[keep]]
        for f in buf.faces:
            if keep[f[0]]:
                q = V[list(f)]
                pts.append((q + np.roll(q, 1, axis=0)) / 2.0)
                pts.append(q.mean(axis=0, keepdims=True))
        return np.concatenate(pts)

    def test_halo_outline_clear(self):
        """Round 4: no needle or twig in the band around the outer upper outline, frames 250..432.

        The band is 2 cm beyond the outline as each camera sees it, needles
        down to 20 cm behind the ball centre.  Checked on every second frame,
        denser than the frames the model uses, and against the geometry the
        model would have without the turns (round 3), where needles do enter.
        """
        try:
            import numpy as np
        except ImportError:
            self.skipTest("numpy is not available")
        c, r, tc = self.hero["center"], self.hero["radius"], self.center
        views = []
        for f in range(W.HALO_FROM, LAST + 1, 2):
            eye, fwd = W.camera_at(f, SPEC, CONTRACT.pose)[:2]
            views.append((W._sub(eye, tc), fwd))
        halo = W.Halo(c, r, views)
        pts = self._needle_points(np, self.bufs["09_spruce_needles"])
        inside = self._halo_inside(np, halo, pts)
        for k in range(0, len(pts), max(1, len(pts) // 300)):     # the vectorised test matches the class
            self.assertEqual(bool(inside[k]), halo.touches(tuple(pts[k])))
        kz = self.scale["scale_z"]
        wood = [(p[0], p[1], p[2] * kz) for it in self.model["twigs"] + self.model["small"]
                if min(math.dist(q, c) for q in it["line"].points) < 0.45 for p in W._samples(it["line"], 0.004)]
        wood_in = int(self._halo_inside(np, halo, wood).sum())
        saved = W._halo_turn, W.comb_needles
        try:                                       # the same tree without turns and combing (round 3)
            W._halo_turn = lambda item, *args: (item, 0.0)
            W.comb_needles = lambda buf, record, halo: {}
            m0 = W.tree_model(SPEC["seed"], front=self.front, period=SPEC["frames"] / SPEC["fps"], spec=SPEC,
                              pose=CONTRACT.pose, cams=W.hero_cameras(SPEC, CONTRACT))
            b0, _ = W.tree_buffers(m0, SPEC["seed"], spec=SPEC)
        finally:
            W._halo_turn, W.comb_needles = saved
        before = int(self._halo_inside(np, halo, self._needle_points(np, b0["09_spruce_needles"])).sum())
        REPORT.update(halo_points_inside=int(inside.sum()), halo_wood_inside=wood_in, halo_points_inside_round3=before,
                      tufts_round3=len(m0["tufts"]), needles_round3=len(b0["09_spruce_needles"].faces))
        self.assertEqual(int(inside.sum()), 0)
        self.assertEqual(wood_in, 0)
        self.assertGreater(before, 100)
        self.assertEqual(m0["halo_turned"], {})
        self.assertLessEqual(abs(len(m0["tufts"]) - len(self.model["tufts"])), 3)     # nothing removed
        # round 5: near tufts carry 8-12 faces per needle, so compare tufts, not faces
        keys0, keys1 = {t[-1] for t in m0["tufts"]}, {t[-1] for t in self.model["tufts"]}
        self.assertLessEqual(len(keys0 ^ keys1), 6)

    def test_halo_turns_local_and_bounded(self):
        turned = self.model["halo_turned"]
        self.assertTrue(turned)
        self.assertNotIn(None, turned.values())
        self.assertLessEqual(max(turned.values()), W.HALO_TURN[1])
        self.assertLessEqual(len(turned), 20)
        c = self.hero["center"]
        items = {t["key"]: t for t in self.model["twigs"] + self.model["small"]}
        for key in turned:
            self.assertLess(min(math.dist(q, c) for q in items[key]["line"].points), 0.40, key)
            self.assertEqual(items[key]["halo_turn"], turned[key])
        carrier = next(b for b in self.model["branches"] if b.get("carrier"))
        self.assertNotIn(carrier["key"], turned)                 # the hang point and the loop stay
        self.assertTrue(any(math.dist(q, self.hero["hang"]) < 1e-9 for q in carrier["line"].points))
        self.assertEqual(self.scale["combing"].get("left", 0), 0)
        REPORT.update(halo_turned=len(turned), halo_turn_max_deg=max(turned.values()),
                      halo_combing=self.scale["combing"])

    def test_free_zone_at_432(self):
        """Round 4: around (0.47, 0.47) on 432 no tree part stands in front and no bulb shines in the mirror."""
        zu, zv, zr = 0.47, 0.47, 0.04
        aspect = 16 / 9
        c_world = W.hero_ball(SPEC)[0]
        eye = eye_at(LAST)
        d_ball = math.dist(eye, c_world) - self.hero["radius"]
        tc, kz = self.center, self.scale["scale_z"]
        front = 0
        for name, buf in self.bufs.items():
            if name == "09_ornament_polished":
                continue
            for v in buf.verts:
                w = (v[0] + tc[0], v[1] + tc[1], v[2] + tc[2])
                if math.dist(w, eye) >= d_ball:
                    continue
                uvd = W.project_uv(LAST, w, SPEC, CONTRACT.pose)
                if uvd and math.hypot(uvd[0] - zu, (uvd[1] - zv) / aspect) <= zr:
                    front += 1
        glints = 0
        for b in self.model["bulbs"]:
            L = (b["center"][0] + tc[0], b["center"][1] + tc[1], b["center"][2] * kz + tc[2])
            n = W._unit(W._add(W._unit(W._sub(eye, c_world)), W._unit(W._sub(L, c_world))))
            for _ in range(30):
                p = W._add(c_world, W._mul(n, self.hero["radius"]))
                n = W._unit(W._add(W._unit(W._sub(eye, p)), W._unit(W._sub(L, p))))
            p = W._add(c_world, W._mul(n, self.hero["radius"]))
            uvd = W.project_uv(LAST, p, SPEC, CONTRACT.pose)
            if uvd and math.hypot(uvd[0] - zu, (uvd[1] - zv) / aspect) <= zr:
                glints += 1
        REPORT["free_zone_432"] = {"tree_vertices_in_front": front, "bulb_glints": glints}
        self.assertEqual(front, 0)
        self.assertEqual(glints, 0)

    def test_hero_front_is_clear(self):
        g = self.guard()
        blocked = [t for t in self.model["tufts"] if g.blocks(t[0], t[4])]
        wire = [p for p in self.model["garland"].points if g.blocks(p, W.WIRE_RADIUS)]
        bulbs = [b for b in self.model["bulbs"] if g.blocks(b["center"], W.BULB_SIZE[1])]
        orn = [o for o in self.model["ornaments"]["matte"] if g.blocks(o["center"], o["radius"])]
        wood = [t["key"] for t in self.model["twigs"] + self.model["small"]
                if any(g.blocks(p, rr) for p, rr in zip(t["line"].points, t["line"].radii))]
        self.assertEqual((blocked, wire, bulbs, orn, wood), ([], [], [], [], []))
        self.assertTrue(all(math.dist(b["center"], self.hero["center"]) > W.BULB_HERO_GAP
                            for b in self.model["bulbs"]))
        REPORT["pruned_tufts_for_hero"] = self.model["pruned_tufts"]

    def test_matte_ornaments_are_muted(self):
        matte = self.model["ornaments"]["matte"]
        h = self.hero
        for o in matte:
            srgb = W.PALETTE[o["palette"]]
            self.assertLessEqual(max(srgb), 0.6)
            self.assertLess(0.2126 * o["color"][0] + 0.7152 * o["color"][1] + 0.0722 * o["color"][2], 0.25)
            gap = math.dist(o["center"], h["center"]) - h["radius"] - o["radius"] * o["stretch"]
            self.assertGreater(gap, 0.15)
            self.assertLessEqual(math.hypot(*o["center"][:2]) + o["radius"], W.tree_radius(SPEC))
        for i, a in enumerate(matte):
            for b in matte[i + 1:]:
                self.assertGreater(math.dist(a["center"], b["center"]),
                                   a["radius"] * a["stretch"] + b["radius"] * b["stretch"])
        REPORT["ornaments_matte"] = len(matte)
        self.assertGreaterEqual(len(matte), 14)

    def test_garland_laid_on_foliage(self):
        """Round 5: the wire rests on real shoots and every bulb stands on a support."""
        line, bulbs = self.model["garland"], self.model["bulbs"]
        gaps = [math.dist(a["center"], b["center"]) for a, b in zip(bulbs, bulbs[1:])]
        holds = line.holds
        spans = [line.cum[b] - line.cum[a] for a, b in zip(holds, holds[1:])]
        REPORT.update(bulbs=len(bulbs), garland_length_m=round(line.length, 2),
                      garland_laid_share=round(self.model["garland_laid"], 3), garland_supports=len(holds),
                      garland_span_m={"mean": round(sum(spans) / len(spans), 3), "max": round(max(spans), 3)})
        self.assertEqual(len(bulbs), W.BULB_COUNT)                       # the same light as before
        self.assertGreater(len(holds), 200)
        self.assertLess(sorted(spans)[int(0.9 * len(spans))], 0.12)
        self.assertLess(max(gaps), 0.6)
        shoots = W.Capsules.of([it["line"] for it in self.model["branches"] + self.model["twigs"] + self.model["small"]])
        for b in bulbs:                                          # each bulb's base touches a supported wire point
            a = (b["center"][0] - b["axis"][0] * (W.WIRE_RADIUS + W.BULB_SIZE[1] * 0.92),
                 b["center"][1] - b["axis"][1] * (W.WIRE_RADIUS + W.BULB_SIZE[1] * 0.92),
                 b["center"][2] - b["axis"][2] * (W.WIRE_RADIUS + W.BULB_SIZE[1] * 0.92))
            self.assertLess(min(math.dist(a, line.points[i]) for i in holds), 1e-9)
            self.assertLess(shoots.clearance(a, 0.02)[0], W.WIRE_RADIUS + 0.0003)

    def test_no_common_pulse(self):
        bulbs = self.model["bulbs"]
        frames = range(1, LAST + 1)
        series = [[W.bulb_level(b, W.frame_time(f, SPEC["fps"])) for f in frames] for b in bulbs]

        def corr(a, b):
            ma, mb = sum(a) / len(a), sum(b) / len(b)
            va = sum((x - ma) ** 2 for x in a)
            vb = sum((y - mb) ** 2 for y in b)
            return sum((x - ma) * (y - mb) for x, y in zip(a, b)) / math.sqrt(va * vb)
        cs = [corr(series[i], series[j]) for i in range(len(series)) for j in range(i + 1, len(series))]
        synced = sum(c > 0.95 for c in cs) / len(cs)
        totals = [sum(s[k] for s in series) for k in range(len(frames))]
        swing = (max(totals) - min(totals)) / (sum(totals) / len(totals))
        REPORT.update(bulb_mean_abs_corr=round(sum(abs(c) for c in cs) / len(cs), 3),
                      bulb_pairs_synced=round(synced, 3), garland_total_swing=swing)
        self.assertLess(sum(abs(c) for c in cs) / len(cs), 0.5)
        self.assertLess(synced, 0.05)
        self.assertLess(swing, 1e-9)

    def test_lead_groups_guide_the_eye(self):
        bulbs = self.model["bulbs"]
        a = [b for b in bulbs if b["team"] == 1]
        bb = [b for b in bulbs if b["team"] == 2]
        self.assertEqual((len(a), len(bb)), W.LEAD_COUNTS)
        h = self.hero["center"]
        self.assertLess(max(math.dist(b["center"], h) for b in a), min(math.dist(b["center"], h) for b in bb) + 0.12)

        def ratio(f):
            t = W.frame_time(f, SPEC["fps"])
            return (sum(W.bulb_level(x, t) for x in a) / len(a)) / (sum(W.bulb_level(x, t) for x in bb) / len(bb))
        r = {f: ratio(f) for f in (200, 219, 240, 250, 269, 279, 288, 289, 320, 342, 343, 352, 432)}
        REPORT["lead_ratio_A_to_B"] = {f: round(v, 3) for f, v in r.items()}
        # Round 4: the change is done by 269, one calm contrast holds through
        # 279-288, then the original level returns softly before the glass
        # (round 3 kept the contrast up to 432; that expectation is replaced).
        self.assertLess(abs(r[200] - r[219]), 1e-12)
        self.assertGreater(r[269], 1.5 * r[219])
        for f in (279, 288, 289):
            self.assertAlmostEqual(r[f], r[269], places=9)
        self.assertGreater(r[240], r[219])
        self.assertGreater(r[320], r[342])
        for f in (342, 343, 352, 432):
            self.assertAlmostEqual(r[f], r[219], places=9)
        for b in a + bb:                                   # calm: 40 % of the swing while leading
            for f in (269, 279, 288):
                t = W.frame_time(f, SPEC["fps"])
                level = W.bulb_level(b, t) / (b["lead"] * W.lead_envelope(t) + 1.0)
                self.assertLessEqual(abs(level - b["base"]), (1.0 - W.LEAD_CALM) * W.BULB_LEVEL[1] + 1e-12)
        for team in (a, bb):                               # no synchronous flashes inside a team
            phases = sorted(b["phase"] % W.TAU for b in team)
            gaps = [q - p for p, q in zip(phases, phases[1:])] + [phases[0] + W.TAU - phases[-1]]
            self.assertLess(max(gaps) - min(gaps), 1e-9)
            self.assertEqual(len({b["omega"] for b in team}), 1)
        steps = [abs(sum(W.bulb_level(x, W.frame_time(f + 1, 60)) for x in a)
                     - sum(W.bulb_level(x, W.frame_time(f, 60)) for x in a)) for f in range(200, 360)]
        self.assertLess(max(steps), 0.05 * sum(x["base"] for x in a))
        REPORT["lead_step_max_share"] = round(max(steps) / sum(x["base"] for x in a), 4)

def _numpy():
    try:
        import numpy
        return numpy
    except ImportError:
        return None


MEASURE = _load("winter_measure_09", HERE / "measure.py")


@unittest.skipUnless(_numpy(), "numpy is not available")
class HangerTests(unittest.TestCase):
    """Round 5: the ball hangs on a closed chain, the garland rests on shoots."""

    def setUp(self):
        d = shared()
        self.np = _numpy()
        self.model, self.bufs, self.scale = d["model"], d["bufs"], d["scale"]
        self.hero = self.model["ornaments"]["polished"]

    def test_chain_closed_on_meshes(self):
        """carrier - hook - eyelet - cap - glass touch on the built meshes, no gap at any zoom."""
        gaps = MEASURE.chain_mesh(self.np, W, self.model, self.bufs, self.scale)
        REPORT["hanger_mesh_gaps_mm"] = {k: round(v * 1000, 4) for k, v in gaps.items()}
        for key in ("carrier_hook", "hook_eyelet", "eyelet_cap"):
            self.assertLess(gaps[key], 0.00005, key)              # under 0.05 mm: 0.13 px at 2.5 px/mm
        self.assertTrue(-0.0001 < gaps["hook_into_bark"] < 0.0, gaps["hook_into_bark"])
        self.assertTrue(-0.0001 < gaps["bead_glass"] <= 0.0, gaps["bead_glass"])

    def test_hook_hangs_plumb(self):
        """Both bends sit on the vertical through the ball centre; the bark contact is in the friction cone."""
        h, ch = self.hero, self.hero["chain"]
        c = h["center"]
        low = min(h["hook"], key=lambda p: p[2] if abs(p[2] - c[2]) < 0.12 else 9.0)
        self.assertLess(math.hypot(low[0] - c[0], low[1] - c[1]), 1e-12)    # the eyelet hangs on the plumb line
        top = max(h["eyelet"], key=lambda p: p[2])
        self.assertLess(math.hypot(top[0] - c[0], top[1] - c[1]), 1e-12)
        self.assertLess(ch["plumb_offset"], W.TWIG_AT_HANG * math.sin(math.pi / W.CARRIER_SIDES) + 1e-9)
        self.assertLess(math.radians(ch["support_angle_deg"]), math.atan(W.WOOD[2]))
        self.assertTrue(3.0 < ch["shank_tilt_deg"] < 15.0)
        REPORT.update(hook_shank_tilt_deg=round(ch["shank_tilt_deg"], 2),
                      hook_support_angle_deg=round(ch["support_angle_deg"], 2))

    def test_carrier_load_keeps_the_ball(self):
        """The ball's weight bends the carrier a few millimetres; stress far below the wood's strength."""
        load = W.carrier_load(self.model, self.scale["scale_z"])
        REPORT["carrier_load"] = {k: (round(v, 4) if isinstance(v, float) else v) for k, v in load.items()
                                  if k not in ("slopes_deg",)}
        REPORT["carrier_slopes_deg"] = tuple(round(v, 2) for v in load["slopes_deg"])
        self.assertAlmostEqual(load["mass_kg"], W.hero_mass(W.HERO_RADIUS), places=12)
        self.assertTrue(0.10 < load["mass_kg"] < 0.20)
        self.assertTrue(0.001 < load["sag_at_hang_m"] < 0.015, load["sag_at_hang_m"])
        self.assertGreater(load["sag_at_tip_m"], load["sag_at_hang_m"])
        self.assertGreater(load["safety"], 4.0)
        self.assertTrue(load["holds"])
        # the load does not move the ball: its mesh is centred on spec.continuity.hero
        buf = self.bufs["09_ornament_polished"]
        lo, hi = self.hero["parts"]["ball"]
        ball = [buf.verts[i] for f in buf.faces[lo:hi] for i in f]
        mid = tuple((min(p[k] for p in ball) + max(p[k] for p in ball)) / 2 for k in range(3))
        world = tuple(a + b for a, b in zip(mid, W.tree_center(SPEC)))
        self.assertLess(math.dist(world, W.hero_ball(SPEC)[0]), 1e-12)

    def test_wire_never_cuts_wood_negative(self):
        """No garland segment passes through a branch; an injected cut is caught (defect of round 4)."""
        np = self.np
        caps = MEASURE.capsule_arrays(np, [self.model["trunk"]] + [it["line"] for it in self.model["branches"]
                                                                    + self.model["twigs"]]
                                      + [it["line"] for it in self.model.get("near_small", [])])
        wire = self.model["garland"].points
        hits = MEASURE.polyline_capsule_hits(np, wire, W.WIRE_RADIUS, caps)
        REPORT["wire_wood_cuts"] = len(hits)
        self.assertEqual(hits, [])
        branch = next(b for b in self.model["branches"] if not b.get("carrier"))["line"]
        a, b = branch.points[2], branch.points[3]
        across = W._unit(W._cross(W._sub(b, a), (0.0, 0.0, 1.0)))
        mid = W._mul(W._add(a, b), 0.5)
        bad = [W._add(mid, W._mul(across, -0.01)), W._add(mid, W._mul(across, 0.01))]   # straight through it
        found = MEASURE.polyline_capsule_hits(np, bad, W.WIRE_RADIUS, caps)
        self.assertEqual(len(found), 1)
        self.assertLess(found[0][1], -branch.radii[2] * 0.5)

    def test_bulbs_rest_on_foliage(self):
        """Every bulb sits within 6 mm of needles or bark and no bulb enters a branch."""
        np = self.np
        rest = MEASURE.bulb_rest(np, W, self.model, self.bufs, self.scale)
        surf = rest["surface_m"]
        REPORT["bulb_rest_mm"] = {"median": round(float(np.median(surf)) * 1000, 2), "max": round(float(surf.max()) * 1000, 2),
                                  "body_clearance_min": round(float(rest["body_clearance_m"].min()) * 1000, 3)}
        self.assertLess(float(surf.max()), 0.006)
        self.assertGreater(float(rest["body_clearance_m"].min()), 0.0)

    def test_needles_clear_of_ball_negative(self):
        """No needle triangle touches the gold shell; a needle pushed through it is counted."""
        np = self.np
        c, r = self.hero["center"], self.hero["radius"]
        needles = self.bufs["09_spruce_needles"]
        count, clearance = MEASURE.needle_sphere_hits(np, needles, c, r)
        REPORT["needle_ball_hits"] = count
        REPORT["needle_ball_clearance_mm"] = round(clearance * 1000, 3)
        self.assertEqual(count, 0)
        self.assertGreater(clearance, 0.002)
        bad = W.Buf("probe")
        bad.verts = list(needles.verts[:30]) + [(c[0] - 0.12, c[1] - 0.001, c[2]), (c[0] - 0.12, c[1] + 0.001, c[2]),
                                                (c[0] + 0.02, c[1], c[2] + 0.004)]
        bad.faces = list(needles.faces[:10]) + [(30, 31, 32)]
        bad.mats = [0] * len(bad.faces)
        self.assertEqual(MEASURE.needle_sphere_hits(np, bad, c, r)[0], 1)
        # the hook and the eyelet: needles pressed aside, none through a wire
        for key, radius in (("hook", W.HOOK[0]), ("eyelet", W.EYELET[0])):
            hits, gap = MEASURE.needle_capsule_hits(np, needles, self.hero[key], radius)
            REPORT["needles_through_" + key] = hits
            self.assertEqual(hits, 0, key)
        REPORT["hanger_combing"] = self.scale["combing_hanger"]
        mid = self.hero["hook"][len(self.hero["hook"]) // 2]
        cross = W.Buf("probe")
        cross.verts = [(mid[0] - 0.01, mid[1], mid[2]), (mid[0] + 0.01, mid[1] + 0.0004, mid[2]),
                       (mid[0] + 0.01, mid[1] - 0.0004, mid[2])]
        cross.faces, cross.mats = [(0, 1, 2)], [0]
        self.assertEqual(MEASURE.needle_capsule_hits(np, cross, self.hero["hook"], W.HOOK[0])[0], 1)


class NearLayerTests(unittest.TestCase):
    """Round 5: near branches by screen length get single bent needles; the far layer keeps rows."""

    def setUp(self):
        d = shared()
        self.model, self.bufs, self.scale = d["model"], d["bufs"], d["scale"]

    def test_selection_by_screen_length_every_frame(self):
        """The ranked branches are the longest on screen over frames 1..432, checked frame by frame."""
        np = _numpy()
        if np is None:
            self.skipTest("numpy is not available")
        m = self.model
        units = W.branch_units(m["branches"], m["twigs"], m["small"])
        tc = W.tree_center(SPEC)
        cams = W.shot_cameras(SPEC, CONTRACT.pose, range(1, LAST + 1))
        lengths = {}
        for key, items in units.items():
            P = np.asarray(items[0]["line"].points) + np.asarray(tc)
            best = 0.0
            for cam in cams:
                if cam is None:
                    continue
                eye, fwd, right, up, shift, k, lo, hi = (np.asarray(v) if isinstance(v, tuple) else v for v in cam)
                d = P - eye
                z = d @ fwd
                u = 0.5 - shift + (d @ right) * k / np.maximum(z, 1e-9)
                v = 0.5 - (d @ up) * k * 16 / 9 / np.maximum(z, 1e-9)
                ok = (z > 0.05) & (u >= lo) & (u <= hi) & (v >= 0) & (v <= 1)
                seg = ok[1:] & ok[:-1]
                if seg.any():
                    best = max(best, float(np.hypot(np.diff(u), np.diff(v) * 9 / 16)[seg].sum()))
            lengths[key] = best * 960
        top = sorted(lengths, key=lambda k: -lengths[k])[:W.NEAR_BRANCHES]
        ranked = [k for _, _, k in m["near_ranking"][:W.NEAR_BRANCHES]]
        # vertex-only projection differs from exact clipping only for branches cut by the frame edge
        self.assertGreaterEqual(len(set(top) & set(ranked)), W.NEAR_BRANCHES - 2, (top, ranked))
        for L, f, key in m["near_ranking"][:W.NEAR_BRANCHES]:
            self.assertGreaterEqual(L + 1e-6, lengths[key] - 2.0)       # exact clip >= vertex-only estimate
            self.assertIn(key, m["near_units"])
        REPORT["near_ranking_top"] = [(round(L, 1), f, list(k)) for L, f, k in m["near_ranking"][:W.NEAR_BRANCHES]]
        REPORT["near_branches"] = len(m["near_units"])

    def test_near_needles_bent_tapered_varied(self):
        nd = self.bufs["09_spruce_needles"]
        self.assertEqual(set(nd.mats), {0, 1})
        age = nd.face_attrs["09_age"][1]
        self.assertEqual(len(age), len(nd.faces))
        near_faces = [i for i, m in enumerate(nd.mats) if m == 1]
        self.assertTrue(all(age[i] == 0.0 for i, m in enumerate(nd.mats) if m == 0))
        ages = [age[i] for i in near_faces]
        self.assertGreater(max(ages) - min(ages), 0.7)
        # walk the needles: 4 vertices per ring, tip last
        V = nd.verts
        widths, bends, tapers = [], [], []
        i = near_faces[0]
        while i < len(nd.faces) and nd.mats[i] == 1 and len(widths) < 4000:
            base = nd.faces[i][0]
            nr = 3 if i + 12 <= len(nd.faces) and nd.faces[i + 8][2] == base + 12 else 2
            rings = [[V[base + 4 * r + k] for k in range(4)] for r in range(nr)]
            tip = V[base + 4 * nr]
            cen = [tuple(sum(q[c] for q in ring) / 4 for c in range(3)) for ring in rings]
            w0 = math.dist(rings[0][0], rings[0][2])
            widths.append(w0)
            tapers.append(math.dist(rings[-1][0], rings[-1][2]) / w0)
            d = W._unit(W._sub(cen[1], cen[0]))
            off = W._sub(tip, cen[0])
            bends.append(math.sqrt(max(0.0, W._dot(off, off) - W._dot(off, d) ** 2)) / math.dist(tip, cen[0]))
            i += 4 * nr
        REPORT["near_needle_shape"] = {"width_mm": [round(min(widths) * 1000, 2), round(max(widths) * 1000, 2)],
                                       "tip_taper": round(sum(tapers) / len(tapers), 3),
                                       "bend_share": [round(min(bends), 3), round(max(bends), 3)]}
        self.assertGreater(max(widths) / min(widths), 1.3)               # thickness varies
        self.assertTrue(all(t < 0.99 for t in tapers))                   # every needle narrows to its tip
        self.assertGreater(min(bends), 0.005)                            # every needle is bent
        self.assertLess(max(bends), 0.2)

    def test_brown_shoots_of_near_branches(self):
        wood = self.bufs["09_spruce_wood"]
        young = wood.face_attrs["09_young"][1]
        self.assertEqual(len(young), len(wood.faces))
        self.assertEqual(set(young), {0.0, 0.3, 0.7, 1.0})
        small = self.model["near_small"]
        self.assertTrue(small)                                            # short shoots get bark tubes
        mesh = W.mesh_stats(wood)
        REPORT["near_small_shoots"] = len(small)
        self.assertGreater(mesh["faces"], len(small) * W.SHOOT_SIDES[3])

    def test_same_silhouette_density(self):
        """Near needles cover what the rows they replace cover (orthographic area, 18 directions)."""
        np = _numpy()
        if np is None:
            self.skipTest("numpy is not available")
        par = MEASURE.layer_parity(np, W, self.model, SPEC["seed"], samples=24, dirs=12, res=0.0002)
        REPORT["layer_parity"] = par
        self.assertTrue(0.9 <= par["mean"] <= 1.1, par)
        self.assertGreater(par["p10"], 0.75)

    def test_one_level_set_for_every_frame(self):
        """The level of each tuft is fixed once; the build reads no frame and animates no mesh."""
        again = W.tree_model(SPEC["seed"], shared()["front"], SPEC["frames"] / SPEC["fps"], spec=SPEC)
        self.assertEqual({t[-1] for t in again["near_tufts"]}, {t[-1] for t in self.model["near_tufts"]})
        self.assertEqual(again["near_fine"], self.model["near_fine"])
        src = (HERE / "build.py").read_text(encoding="utf8")
        self.assertNotIn("frame_current", src)
        self.assertNotIn("keyframe_insert", src)

    def test_budget_split(self):
        nd = self.bufs["09_spruce_needles"]
        near = sum(len(f) - 2 for f, m in zip(nd.faces, nd.mats) if m == 1)
        far = sum(len(f) - 2 for f, m in zip(nd.faces, nd.mats) if m == 0)
        REPORT["needle_tris"] = {"near": near, "far": far, "near_tufts": len(self.model["near_tufts"]),
                                 "far_tufts": len(self.model["tufts"]) - len(self.model["near_tufts"])}
        self.assertLess(near, 200000)
        self.assertLess(far, 175000)              # the far rows never grow: round 4 had 174 556 blades in all
        far_per_tuft = far / (len(self.model["tufts"]) - len(self.model["near_tufts"]))
        self.assertLess(far_per_tuft, 12.5)        # one triangle per blade


@unittest.skipUnless(_numpy(), "numpy is not available")
class SweepTests(unittest.TestCase):
    """Round 5: camera rays to the ball on every frame 288..432 and silhouette facets."""

    def setUp(self):
        d = shared()
        self.np = _numpy()
        self.model, self.bufs, self.scale = d["model"], d["bufs"], d["scale"]
        self.hero = self.model["ornaments"]["polished"]
        self.center = W.tree_center(SPEC)
        self.ball = tuple(a + b for a, b in zip(self.hero["center"], self.center))

    def occluders(self):
        name = "09_ornament_polished"
        pol = self.bufs[name]
        hw = W.Buf("hardware")
        lo, hi = self.hero["parts"]["ball"]
        hw.verts, hw.faces, hw.mats = pol.verts, pol.faces[hi:], pol.mats[hi:]
        parts = {k: b for k, b in self.bufs.items() if k != name}
        parts["hardware"] = hw
        return MEASURE.triangles(self.np, parts, self.center)

    def test_central_zone_clear_288_432_negative(self):
        """No tree part or hanger crosses a camera ray to the central zone (r <= 0.7 R); an injected needle does."""
        np = self.np
        V, T = self.occluders()
        r = self.hero["radius"]
        worst = []
        for f in range(SPEC["frames"], LAST + 1):
            cam = MEASURE.Camera(W, SPEC, CONTRACT, f, 960, 540)
            ss = 2 if f > 360 else 4
            occ, _, n, _ = MEASURE.central_occlusion(np, cam, self.ball, r, V, T, ss)
            self.assertGreater(n, 100, f)
            worst.append((occ, f))
        REPORT["ray_sweep_288_432"] = {"frames": len(worst), "worst_central_occlusion": max(worst)[0],
                                       "worst_frame": max(worst)[1]}
        self.assertEqual(max(worst)[0], 0.0)
        cam = MEASURE.Camera(W, SPEC, CONTRACT, 381, 960, 540)          # a needle across the line of sight
        eye = np.asarray(cam.eye)
        q = eye + 0.8 * (np.asarray(self.ball) - eye)
        right, up = np.asarray(cam.right), np.asarray(cam.up)
        extra = np.asarray([q - right * 0.01, q + right * 0.01 + up * 0.0008, q + right * 0.01 - up * 0.0008])
        V2 = np.concatenate([V, extra])
        T2 = np.concatenate([T, np.asarray([[len(V), len(V) + 1, len(V) + 2]])])
        occ, _, _, _ = MEASURE.central_occlusion(np, cam, self.ball, r, V2, T2, 2)
        self.assertGreater(occ, 0.001)

    def test_silhouette_facets_round5_parts(self):
        """Largest chord sag of the round-5 parts on screen (frames 1..432) stays under a third of a pixel."""
        np = self.np
        cams = [MEASURE.Camera(W, SPEC, CONTRACT, f, 960, 540) for f in range(1, LAST + 1)]

        def zoom(pts):
            P = np.asarray(pts, dtype=np.float64)
            best = 0.0
            for cam in cams:
                k, inside = MEASURE.visible_scale(np, cam, P)
                if inside.any():
                    best = max(best, float(k[inside].max()))
            return best
        tc = self.center
        hook = [tuple(a + b for a, b in zip(q, tc)) for q in self.hero["hook"]]
        eye = [tuple(a + b for a, b in zip(q, tc)) for q in self.hero["eyelet"]]
        z_ball = zoom([self.ball])
        sag = {"ball": z_ball * self.hero["radius"] * (1 - math.cos(math.pi / W.HERO_SEGMENTS[0])),
               "cap_bead": z_ball * W.CAP_BEAD[1] * (1 - math.cos(math.pi / 8)),
               "hook": zoom(hook) * max(W.HOOK[0] * (1 - math.cos(math.pi / W.WIRE_SIDES)),
                                        W.HOOK[1] * (1 - math.cos(math.radians(3.0)))),
               "eyelet": zoom(eye) * max(W.EYELET[0] * (1 - math.cos(math.pi / W.WIRE_SIDES)),
                                         W.EYELET[1] * (1 - math.cos(math.radians(3.0))))}
        kz = self.scale["scale_z"]
        worst_shoot = 0.0
        for it in self.model["near_items"]:
            if it.get("carrier"):
                continue
            for x, y, z_, r in zip(*zip(*it["line"].points), it["line"].radii):
                worst_shoot = max(worst_shoot, zoom([(x + tc[0], y + tc[1], z_ * kz + tc[2])]) * r
                                  * (1 - math.cos(math.pi / it["sides"])))
        sag["near_shoots"] = worst_shoot
        car = next(b for b in self.model["branches"] if b.get("carrier"))
        pts = [(x + tc[0], y + tc[1], z * kz + tc[2]) for x, y, z in car["line"].points]
        sag["carrier"] = max(zoom([p]) * r * (1 - math.cos(math.pi / car["sides"]))
                             for p, r in zip(pts, car["line"].radii))
        bend = 0.0
        fine = self.model["near_fine"]
        for t in self.model["near_tufts"]:
            du = 1.0 / 3.0 if t[-1] in fine else 0.5
            p = (t[0][0] + tc[0], t[0][1] + tc[1], t[0][2] * kz + tc[2])
            bend = max(bend, zoom([p]) * t[4] * 1.10 * W.NEAR_BEND[1] * du * du / 4.0)
        sag["near_needle_bend"] = bend
        REPORT["silhouette_sag_px"] = {k: round(v, 3) for k, v in sag.items()}
        for k, v in sag.items():
            self.assertLess(v, 0.35, k)


class FakeBlenderTests(unittest.TestCase):
    def build(self, stage, spec=None, exposure=-1.05):
        ctx = fake_ctx(stage)
        if spec is not None:
            ctx["spec"] = spec
        if exposure is not None:
            ctx["exposure"] = exposure
        made = W.build(ctx)
        return ctx, made

    def test_stages_objects_names_collection(self):
        for stage in STATES:
            ctx, made = self.build(stage)
            names = [o.name for o in ctx["collection"].objects]
            self.assertEqual(names, [o.name for o in made])
            expect = ["09_snow"] + (["09_spruce_wood", "09_spruce_needles", "09_spruce_stand",
                                     "09_garland_wire", "09_garland_bulbs", "09_ornaments_matte",
                                     "09_ornament_polished"] if stage == "home" else [])
            self.assertEqual(names, expect, stage)
            data = ctx["bpy"].data
            for coll in (data.objects, data.meshes, data.node_groups):
                for item in coll:
                    self.assertTrue(item.name.startswith("09_"), item.name)
            own = [m for m in data.materials if not m.name.startswith("shared_")]
            self.assertTrue(all(m.name.startswith("09_") for m in own))
            for ob in ctx["collection"].objects:
                self.assertEqual(ob.collections, [ctx["collection"]])
                if ob.name != "09_snow":
                    self.assertEqual(tuple(ob.location), W.tree_center(SPEC))

    def test_snow_has_no_modifier_input_or_driver(self):
        ctx, made = self.build("shell")
        snow = made[0]
        tree = snow.modifiers[0].node_group
        self.assertEqual(snow.drivers, [])
        self.assertEqual(dict(snow.modifiers[0]), {})
        self.assertEqual([i.in_out for i in tree.interface.items], ["INPUT", "OUTPUT"])
        clock = [n for n in tree.nodes if n.bl_idname == "GeometryNodeInputSceneTime"]
        self.assertEqual(len(clock), 1)
        self.assertTrue(any(l[0] is clock[0].outputs["Frame"] for l in tree.links))
        with self.assertRaises(TypeError):
            snow.modifiers[0]["Socket_1"] = 0.0            # the 5.2.5 refusal is emulated

    def test_snow_identical_between_stages(self):
        ref = None
        for stage in STATES:
            ctx, made = self.build(stage)
            snow = made[0]
            mat = next(m for m in ctx["bpy"].data.materials if m.name == "09_snow")
            sig = (snow.data.verts, {k: a.values for k, a in snow.data.attributes.items()},
                   [(n.bl_idname, n.props.get("operation"),
                     tuple(s.default_value for s in n.inputs if s.type in (V, I)))
                    for n in snow.modifiers[0].node_group.nodes],
                   [(n.bl_idname, tuple(s.default_value for s in n.inputs if s.type in (V, COL)))
                    for n in mat.node_tree.nodes])
            frames = [snow_instances(snow, f)["instances"] for f in (1, 100, 288)]
            if ref is None:
                ref = (sig, frames)
            else:
                self.assertEqual(sig, ref[0], stage)
                self.assertEqual(frames, ref[1], stage)

    def test_snow_graph_matches_reference_forward_and_reverse(self):
        ctx, made = self.build("shell")
        snow = made[0]
        d = shared()
        worst = 0.0
        results = {}
        for frame in list(REVIEW_FRAMES) + list(reversed(REVIEW_FRAMES)) + [61.5, 289, 342, 343, 432, 288]:
            got = snow_instances(snow, frame)
            proto = got["prototype"]
            self.assertEqual((proto["mesh"], proto["subdivisions"], proto["radius"]), ("ico", W.SNOW_SUBDIV, 1.0))
            self.assertIs(proto["material"], next(m for m in ctx["bpy"].data.materials if m.name == "09_snow"))
            ref = [(fid, (x, y, z), (s, s, s)) for fid, x, y, z, s, kept in W.snow_at(d["flakes"], d["layout"], frame)
                   if kept]
            self.assertEqual(len(got["instances"]), len(ref))
            for (ia, pa, sa), (ib, pb, sb) in zip(got["instances"], ref):
                self.assertEqual(ia, ib)
                worst = max(worst, max(abs(a - b) for a, b in zip(pa + sa, pb + sb)))
            if frame in results:
                self.assertEqual(results[frame], got["instances"])
            results[frame] = got["instances"]
        REPORT.update(graph_vs_reference_max_error=worst,
                      snow_instances_kept={f: len(results[f]) for f in REVIEW_FRAMES + (289, 343, 432)})
        self.assertLess(worst, 1e-12)

    def test_bulb_shader_matches_reference(self):
        ctx, made = self.build("home")
        bulbs_ob = next(o for o in made if o.name == "09_garland_bulbs")
        mat = bulbs_ob.data.materials[0]
        tree = mat.node_tree
        self.assertEqual(mat.cycles.emission_sampling, "FRONT")
        (curve,) = tree.drivers
        self.assertEqual(curve.driver.expression, "(frame - 1) / 60.0")
        em = next(n for n in tree.nodes if n.bl_idname == "ShaderNodeEmission")
        body = em.inputs["Color"].link.node
        self.assertEqual(body.bl_idname, "ShaderNodeBlackbody")
        self.assertEqual(body.inputs["Temperature"].link.node.attribute_name, "09_kelvin")
        bulbs = shared()["model"]["bulbs"]
        picks = list(enumerate(bulbs[:30])) + [(k, b) for k, b in enumerate(bulbs) if b["team"]]
        for frame in (1, 37, 200, 245, 269, 279, 300, 342, 432):
            t = W.frame_time(frame, SPEC["fps"])
            for k, b in picks:
                got = shader_value(em.inputs["Strength"], bulbs_ob.data, 12 * k, frame, tree)
                self.assertAlmostEqual(got, W.bulb_level(b, t) * W.BULB_STRENGTH, places=9)

    def test_round_trip_state(self):
        """Round 4: 250 > 288 > 352 > 432 > 352 > 288 > 250 shows the same state on every revisit."""
        ctx, made = self.build("home")
        by = {o.name: o for o in made}
        snow, bulbs_ob = by["09_snow"], by["09_garland_bulbs"]
        tree = bulbs_ob.data.materials[0].node_tree
        em = next(n for n in tree.nodes if n.bl_idname == "ShaderNodeEmission")
        (curve,) = tree.drivers
        d = shared()
        bulbs = d["model"]["bulbs"]
        picks = [k for k, b in enumerate(bulbs) if b["team"]] + [0, 1, 2]
        seen, order = {}, (250, 288, 352, 432, 352, 288, 250)
        for f in order:
            geo = snow_instances(snow, f)
            inst = tuple((fid, tuple(p), tuple(sc)) for fid, p, sc in geo["instances"])
            light = tuple(shader_value(em.inputs["Strength"], bulbs_ob.data, 12 * k, f, tree) for k in picks)
            state = (inst, light, run_driver(curve.driver.expression, f))
            ref = [(fid, (x, y, z), sc) for fid, x, y, z, sc, kept in W.snow_at(d["flakes"], d["layout"], f) if kept]
            self.assertEqual([i[0] for i in inst], [r[0] for r in ref], f)
            err = max(max(abs(a - b) for a, b in zip(i[1] + i[2][:1], r[1] + (r[2],))) for i, r in zip(inst, ref))
            self.assertLess(err, 1e-12, f)
            t = W.frame_time(f, SPEC["fps"])
            for k, v in zip(picks, light):
                self.assertAlmostEqual(v, W.bulb_level(bulbs[k], t) * W.BULB_STRENGTH, places=9)
            if f in seen:
                self.assertEqual(seen[f], state, f)
            seen[f] = state
            self.assertLess(max(p[1] + sc[0] for _, p, sc in inst), W.SNOW_Y_LIMIT)    # no snow indoors
        REPORT["round_trip_frames"] = list(order)

    def test_closeup_sweep_reverse_and_repeat(self):
        """Round 5: 288..432 forward, then backward, then frames twice: the same lamps and snow."""
        ctx, made = self.build("home")
        by = {o.name: o for o in made}
        snow, bulbs_ob = by["09_snow"], by["09_garland_bulbs"]
        tree = bulbs_ob.data.materials[0].node_tree
        em = next(n for n in tree.nodes if n.bl_idname == "ShaderNodeEmission")
        (curve,) = tree.drivers
        bulbs = shared()["model"]["bulbs"]
        picks = [k for k, b in enumerate(bulbs) if b["team"]][:6] + [0, len(bulbs) // 2]
        sweep = list(range(288, LAST + 1))
        seen = {}
        for f in sweep + sweep[::-1] + [365, 365, 381, 381]:
            light = tuple(shader_value(em.inputs["Strength"], bulbs_ob.data, 12 * k, f, tree) for k in picks)
            state = (light, run_driver(curve.driver.expression, f))
            if f in seen:
                self.assertEqual(seen[f], state, f)
            seen[f] = state
        flakes = {}
        for f in (288, 365, 381, 432, 432, 381, 365, 288):
            got = snow_instances(snow, f)["instances"]
            if f in flakes:
                self.assertEqual(flakes[f], got, f)
            flakes[f] = got
        for ob in made:
            if ob.name != "09_snow":
                self.assertEqual(ob.drivers, [])                      # the tree itself is still
        hero = by["09_ornament_polished"]
        self.assertEqual(tuple(hero["09_hero_center"]), W.hero_ball(SPEC)[0])
        self.assertEqual(hero["09_hero_radius"], W.hero_ball(SPEC)[1])
        self.assertAlmostEqual(math.hypot(*hero["09_hero_front"]), 1.0, places=12)
        REPORT["closeup_sweep_checked_frames"] = len(seen)

    def test_materials_and_attributes(self):
        ctx, made = self.build("home")
        by = {o.name: o for o in made}
        needles = by["09_spruce_needles"].data
        self.assertEqual(needles.attributes["09_tint"].domain, "FACE")
        self.assertEqual(needles.attributes["09_age"].domain, "FACE")
        self.assertEqual([m.name for m in needles.materials], ["09_needle", "09_needle_near"])
        self.assertEqual(set(needles.polygons.material_index), {0, 1})
        near_nt = needles.materials[1].node_tree
        kinds = {n.bl_idname for n in near_nt.nodes}
        self.assertTrue({"ShaderNodeBsdfTranslucent", "ShaderNodeLayerWeight", "ShaderNodeMixShader"} <= kinds)
        self.assertTrue(any(n.bl_idname == "ShaderNodeAttribute" and n.attribute_name == "09_age" for n in near_nt.nodes))
        wood = by["09_spruce_wood"].data
        self.assertEqual(wood.attributes["09_young"].domain, "FACE")
        self.assertTrue(any(n.bl_idname == "ShaderNodeAttribute" and n.attribute_name == "09_young"
                            for n in wood.materials[0].node_tree.nodes))
        nt = needles.materials[0].node_tree
        bsdf = next(n for n in nt.nodes if n.bl_idname == "ShaderNodeBsdfPrincipled")
        self.assertIsNotNone(bsdf.inputs["Normal"].link)
        self.assertGreaterEqual(bsdf.inputs["Roughness"].default_value, 0.6)
        matte = by["09_ornaments_matte"].data
        self.assertEqual([m.name for m in matte.materials], ["09_ornament_matte", "09_cap_dull"])
        self.assertEqual(set(matte.polygons.material_index), {0, 1})
        lights = by["09_garland_bulbs"].data
        self.assertEqual({a.domain for n, a in lights.attributes.items() if n in ("09_lead", "09_calm")}, {"POINT"})
        self.assertEqual(set(lights.attributes["09_calm"].data.attr.values), {0.0, 1.0})
        pol = by["09_ornament_polished"].data
        self.assertEqual([m.name for m in pol.materials], ["09_gold", "09_brass"])
        gold = next(n for n in pol.materials[0].node_tree.nodes if n.bl_idname == "ShaderNodeBsdfPrincipled")
        self.assertEqual(gold.inputs["Metallic"].default_value, 1.0)
        self.assertEqual(gold.inputs["Roughness"].default_value, W.HERO_ROUGHNESS)   # round 3: 0.07 -> 0.025
        self.assertEqual(gold.inputs["Specular Tint"].default_value, W.HERO_EDGE + (1.0,))
        self.assertEqual(gold.inputs["Emission Strength"].default_value, 0.0)          # no self glow
        self.assertIsNone(gold.inputs["Base Color"].link)                             # no image in the sphere
        color = gold.inputs["Base Color"].default_value
        self.assertTrue(color[0] > color[1] > color[2])
        mt = matte.materials[0].node_tree
        bsdf = next(n for n in mt.nodes if n.bl_idname == "ShaderNodeBsdfPrincipled")
        self.assertGreaterEqual(bsdf.inputs["Roughness"].default_value, 0.6)
        self.assertEqual(bsdf.inputs["Metallic"].default_value, 0.0)
        self.assertEqual(by["09_spruce_stand"].data.materials[0].name, "shared_oak")
        for ob in made:
            self.assertTrue(ob.data.updated)
            for m in ob.data.materials:
                if m.name.startswith("shared_"):
                    continue                             # library material from ctx, not ours
                outs = [n for n in m.node_tree.nodes if n.bl_idname == "ShaderNodeOutputMaterial"]
                self.assertEqual(len(outs), 1, m.name)
                self.assertIsNotNone(outs[0].inputs["Surface"].link)

    def test_snow_material_soft_and_exposure_aware(self):
        values = {}
        for exposure in (-1.05, -2.0, None):
            ctx, made = self.build("drawing", exposure=exposure)
            mat = next(m for m in ctx["bpy"].data.materials if m.name == "09_snow")
            nodes = mat.node_tree.nodes
            p = next(n for n in nodes if n.bl_idname == "ShaderNodeBsdfPrincipled")
            values[exposure] = p.inputs["Emission Strength"].default_value
            mix = next(n for n in nodes if n.bl_idname == "ShaderNodeMixShader")
            self.assertEqual(mix.inputs[2].link.node.bl_idname, "ShaderNodeBsdfTransparent")
            self.assertEqual(mix.inputs[0].link.node.bl_idname, "ShaderNodeMath")
        self.assertAlmostEqual(values[-1.05], W.snow_fill(-1.05))
        self.assertAlmostEqual(values[-2.0], W.snow_fill(-2.0))
        self.assertAlmostEqual(values[None], W.snow_fill(SPEC.get("continuity", W.FALLBACK)["exposure_ev"]))

    def test_old_spec_without_continuity(self):
        old = old_spec()
        ctx, made = self.build("home", spec=old, exposure=None)
        self.assertEqual(len(made), 8)
        hero = next(o for o in made if o.name == "09_ornament_polished")
        c = W.tree_center(old)
        ball = [hero.data.verts[i] for f, m in zip(hero.data.faces, hero.data.polygons.material_index or
                                                   [0] * len(hero.data.faces)) if m == 0 for i in f]
        mid = tuple((min(p[k] for p in ball) + max(p[k] for p in ball)) / 2 + c[k] for k in range(3))
        self.assertTrue(all(abs(a - b) < 1e-9 for a, b in zip(mid, W.HERO_CENTER)))

    def test_build_memory_and_time(self):
        tracemalloc.start()
        t0 = time.perf_counter()
        ctx, made = self.build("home")
        elapsed = time.perf_counter() - t0
        _, peak = tracemalloc.get_traced_memory()
        tracemalloc.stop()
        t0 = time.perf_counter()
        self.build("home")
        REPORT.update(home_build_python_peak_mb=round(peak / 1e6, 1),
                      home_build_seconds=round(time.perf_counter() - t0, 2),
                      home_build_seconds_traced=round(elapsed, 2))
        self.assertLess(peak, 700_000_000)


def _real_bpy():
    try:
        import bpy
        return bpy if hasattr(bpy, "data") and hasattr(bpy.data, "collections") else None
    except ImportError:
        return None


@unittest.skipUnless(_real_bpy(), "needs Blender: blender -b --python units/09-winter/test_winter.py")
class RealBlenderTests(unittest.TestCase):
    """Run inside Blender: real Scene Time, frame_set forward and backward."""

    def test_frame_set_forward_and_reverse(self):
        bpy = _real_bpy()
        scene = bpy.context.scene
        coll = bpy.data.collections.new("09_test_snow")
        scene.collection.children.link(coll)
        mats = {k: bpy.data.materials.new("09_test_" + k) for k in SPEC["materials"]}
        ctx = dict(bpy=bpy, scene=scene, stage="shell", spec=SPEC, materials=mats, collection=coll,
                   lots=SPEC["example_lots"], root=ROOT, exposure=-1.05)
        W.build(ctx)
        snow = next(o for o in coll.objects if o.name.startswith("09_snow"))
        d = shared()

        def grab():
            dg = bpy.context.evaluated_depsgraph_get()
            out = []
            for inst in dg.object_instances:
                if inst.is_instance and inst.parent is not None and inst.parent.original == snow:
                    m = inst.matrix_world
                    out.append((tuple(m.translation), m.to_scale()[0]))
            return sorted(out)
        seen = {}
        for f in (list(REVIEW_FRAMES) + list(reversed(REVIEW_FRAMES)) + [289, 342, 343, 432, 343, 342, 289]
                  + [250, 288, 352, 432, 352, 288, 250]):
            scene.frame_set(f)
            got = grab()
            ref = sorted(((x, y, z), s) for _, x, y, z, s, kept in W.snow_at(d["flakes"], d["layout"], f) if kept)
            self.assertEqual(len(got), len(ref), f)
            err = max(max(abs(a - b) for a, b in zip(p + (s,), q + (t,))) for (p, s), (q, t) in zip(got, ref))
            self.assertLess(err, 2e-4, f)
            if f in seen:
                self.assertEqual(seen[f], got, f)
            seen[f] = got
            self.assertLess(max(p[1] + s for p, s in got), W.SNOW_Y_LIMIT)
            if f >= 343:
                for p, s in got:
                    uvd = W.project_uv(f, p, SPEC, CONTRACT.pose)
                    self.assertFalse(uvd and 0 <= uvd[0] <= 1 and 0 <= uvd[1] <= 1, (f, p))
        scene.collection.children.unlink(coll)


class ToolTests(unittest.TestCase):
    @unittest.skipIf(_real_bpy(), "runs with plain Python only")
    def test_check_tool(self):
        out = subprocess.run([sys.executable, str(ROOT / "tools" / "check.py"), "--unit", "9"],
                             capture_output=True, text=True, cwd=str(ROOT))
        self.assertEqual(out.returncode, 0, out.stdout + out.stderr)
        self.assertIn("FOUND 09-winter/build.py", out.stdout)


class RoughPairTests(unittest.TestCase):
    """rough_pair.py against a tiny fake bpy: only 09_gold roughness changes, then restored."""

    @unittest.skipIf(_real_bpy(), "would render in a real Blender")
    def test_only_gold_roughness_changes(self):
        import tempfile
        import types

        class Node:
            def __init__(self, kind, value):
                self.type = kind
                self.inputs = {"Roughness": types.SimpleNamespace(default_value=value)}

        gold, brass = Node("BSDF_PRINCIPLED", 0.03), Node("BSDF_PRINCIPLED", 0.26)
        mats = [types.SimpleNamespace(name="09_gold", users=1, node_tree=types.SimpleNamespace(
                    nodes=[gold, Node("OUTPUT_MATERIAL", 0.0)])),
                types.SimpleNamespace(name="09_brass", users=1, node_tree=types.SimpleNamespace(nodes=[brass]))]
        scene = types.SimpleNamespace(frame=1, render=types.SimpleNamespace(filepath=""))
        scene.frame_set = lambda f: setattr(scene, "frame", f)
        shots = []

        def render(write_still=False):
            self.assertTrue(write_still)
            shots.append((scene.frame, Path(scene.render.filepath).relative_to(out).as_posix(),
                          gold.inputs["Roughness"].default_value, brass.inputs["Roughness"].default_value))
        fake = types.ModuleType("bpy")
        fake.data = types.SimpleNamespace(materials=mats)
        fake.context = types.SimpleNamespace(scene=scene)
        fake.ops = types.SimpleNamespace(render=types.SimpleNamespace(render=render))
        saved = sys.modules.get("bpy")
        sys.modules["bpy"] = fake
        try:
            R = _load("winter_rough_pair_09", HERE / "rough_pair.py")
            with tempfile.TemporaryDirectory() as folder:
                out = Path(folder)
                code = R.main(["--frames", "352", "432", "--out", folder])
        finally:
            if saved is None:
                del sys.modules["bpy"]
            else:
                sys.modules["bpy"] = saved
        self.assertEqual(code, 0)
        self.assertEqual(shots, [(352, "0.014/0352.png", 0.014, 0.26), (432, "0.014/0432.png", 0.014, 0.26),
                                 (352, "0.025/0352.png", 0.025, 0.26), (432, "0.025/0432.png", 0.025, 0.26)])
        self.assertEqual(gold.inputs["Roughness"].default_value, 0.03)      # restored


def _png_bytes(rows, width, channels, depth=8):
    """Encode a PNG with filter y % 5 on row y so the reader meets every filter."""
    import zlib
    step = depth // 8
    bpp = channels * step
    prev = bytes(width * bpp)
    data = bytearray()
    for y, row in enumerate(rows):
        raw = b"".join(int(v).to_bytes(step, "big") for v in row)
        kind = y % 5
        data.append(kind)
        for i in range(len(raw)):
            a = raw[i - bpp] if i >= bpp else 0
            b = prev[i]
            c = prev[i - bpp] if i >= bpp else 0
            if kind == 4:
                pa, pb, pc = abs(b - c), abs(a - c), abs(a + b - 2 * c)
                pred = a if pa <= pb and pa <= pc else b if pb <= pc else c
            else:
                pred = (0, a, b, (a + b) // 2)[kind]
            data.append((raw[i] - pred) & 255)
        prev = raw

    def chunk(kind, body):
        return len(body).to_bytes(4, "big") + kind + body + zlib.crc32(kind + body).to_bytes(4, "big")
    head = (width.to_bytes(4, "big") + len(rows).to_bytes(4, "big")
            + bytes([depth, {1: 0, 2: 4, 3: 2, 4: 6}[channels], 0, 0, 0]))
    return (b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", head) + chunk(b"IDAT", zlib.compress(bytes(data)))
            + chunk(b"IEND", b""))


class MeasureImageTests(unittest.TestCase):
    """measure.py --image: the PNG reader and the region medians on known pixels."""

    def setUp(self):
        try:
            import numpy
        except ImportError:
            self.skipTest("numpy is not available")
        self.np = numpy
        self.M = _load("winter_measure_09", HERE / "measure.py")

    def _write(self, folder, name, rows, width, channels, depth=8):
        path = Path(folder) / name
        path.write_bytes(_png_bytes(rows, width, channels, depth))
        return path

    def test_png_reader_all_filters(self):
        import tempfile
        rnd = W.Stream(SPEC["seed"], "png")
        with tempfile.TemporaryDirectory() as folder:
            for channels, depth in ((3, 8), (4, 8), (1, 16), (2, 8)):
                width, height = 23, 17
                top = 255 if depth == 8 else 65535
                rows = [[int(rnd.uniform(0, top + 1)) for _ in range(width * channels)] for _ in range(height)]
                path = self._write(folder, "c%d_%d.png" % (channels, depth), rows, width, channels, depth)
                got = self.M.read_png(self.np, path)
                want = self.np.array(rows, float).reshape(height, width, channels)
                if depth == 16:
                    want = want / 257.0
                self.assertEqual(got.shape, want.shape)
                self.assertLess(float(abs(got - want).max()), 1e-9, (channels, depth))

    def test_region_medians(self):
        import tempfile
        width, height = 96, 54
        rnd = W.Stream(SPEC["seed"], "region")
        pixels = [[(int(rnd.uniform(0, 256)), int(rnd.uniform(0, 256)), int(rnd.uniform(0, 256)))
                   for _ in range(width)] for _ in range(height)]
        rows = [[v for px in line for v in px] for line in pixels]
        with tempfile.TemporaryDirectory() as folder:
            path = self._write(folder, "frame.png", rows, width, 3)
            got = self.M.region_stats(self.np, path)            # default region scaled to 96 px
            k = width / 960.0
            cx, cy, r = 554 * k, 289 * k, 14 * k
            inside = [pixels[y][x] for y in range(height) for x in range(width)
                      if (x - cx) ** 2 + (y - cy) ** 2 <= r * r]
            luma = sorted((299 * a + 587 * b + 114 * c) / 1000.0 for a, b, c in inside)
            n = len(luma)
            median = luma[n // 2] if n % 2 else 0.5 * (luma[n // 2 - 1] + luma[n // 2])
            self.assertEqual(got["pixels"], n)
            self.assertAlmostEqual(got["median_luma"], median, places=9)
            self.assertEqual(got["at"], [55.4, 28.9, 1.4])
            k = width / 960.0
            x0, y0, x1, y1 = (int(round(v * k)) for v in (560, 238, 657, 429))
            grey = [(a * 19595 + b * 38470 + c * 7471 + 0x8000) >> 16
                    for y in range(y0, y1 + 1) for x in range(x0, x1 + 1) for a, b, c in [pixels[y][x]]]
            self.assertEqual(got["needle_box"], [x0, y0, x1, y1])
            self.assertAlmostEqual(got["needle_dark_share"], round(sum(g < 12 for g in grey) / len(grey), 4))
            report = self.M.main(["--image", str(path), "--at", "10", "12", "3"], quiet=True)
            self.assertEqual(report["pixels"], sum(1 for y in range(height) for x in range(width)
                                                   if (x - 10) ** 2 + (y - 12) ** 2 <= 9))


def tearDownModule():
    if REPORT:
        print("\nREPORT " + json.dumps(REPORT, sort_keys=True, default=str))


if __name__ == "__main__":
    argv = [sys.argv[0]] + (sys.argv[sys.argv.index("--") + 1:] if "--" in sys.argv else
                            ([] if _real_bpy() else sys.argv[1:]))
    result = unittest.main(argv=argv, verbosity=2, exit=False).result
    sys.exit(0 if result.wasSuccessful() else 1)
