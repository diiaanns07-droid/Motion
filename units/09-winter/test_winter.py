"""Plain-Python checks for unit 09 (no Blender needed).

    python units/09-winter/test_winter.py

A small fake ``bpy`` records what build(ctx) creates, validates socket names,
link types and data paths, and evaluates the snow node graph and the bulb
shader so they can be compared with the pure-Python references.  This proves
the wiring and the numbers, not the rendered look: visual checks and the real
Blender API stay with blender_check.py on a machine with Blender.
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
        model = W.tree_model(SPEC["seed"], front, SPEC["frames"] / SPEC["fps"])
        bufs, scale = W.tree_buffers(model, SPEC["seed"])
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
                                  ("Emission Strength", V)], [("BSDF", SH)]),
    "ShaderNodeBsdfTranslucent": ([("Color", COL), ("Normal", VEC), ("Weight", V)], [("BSDF", SH)]),
    "ShaderNodeMixShader": ([("Fac", V), ("Shader", SH, "Shader"), ("Shader", SH, "Shader_001")],
                            [("Shader", SH)]),
    "ShaderNodeAttribute": ([], [("Color", COL), ("Vector", VEC), ("Fac", V), ("Alpha", V)]),
    "ShaderNodeValToRGB": ([("Fac", V)], [("Color", COL), ("Alpha", V)]),
    "ShaderNodeValue": ([], [("Value", V)]),
    "ShaderNodeBlackbody": ([("Temperature", V)], [("Color", COL)]),
    "ShaderNodeEmission": ([("Color", COL), ("Strength", V), ("Weight", V)], [("Emission", SH)]),
}
GEOMETRY_ONLY = {"GeometryNodeInputPosition", "GeometryNodeInputNamedAttribute", "GeometryNodeSetPosition",
                 "GeometryNodeMeshIcoSphere", "GeometryNodeSetShadeSmooth", "GeometryNodeSetMaterial",
                 "GeometryNodeInstanceOnPoints", "NodeGroupInput", "NodeGroupOutput"}
SHADER_ONLY = {"ShaderNodeOutputMaterial", "ShaderNodeBsdfPrincipled", "ShaderNodeBsdfTranslucent",
               "ShaderNodeMixShader", "ShaderNodeAttribute", "ShaderNodeValToRGB", "ShaderNodeValue",
               "ShaderNodeBlackbody", "ShaderNodeEmission"}
MATH_OPS = {"ADD", "SUBTRACT", "MULTIPLY", "DIVIDE", "MULTIPLY_ADD", "SINE", "COSINE", "FRACT",
            "SQRT", "GREATER_THAN", "LESS_THAN", "MINIMUM", "MAXIMUM", "WRAP", "FLOOR"}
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
            assert value in MATH_OPS, value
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
    def __init__(self, name, kind):
        super().__init__()
        assert kind == "NODES"
        self.name, self.type, self.node_group = name, kind, None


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
         "MAXIMUM": lambda: max(a, b), "FLOOR": lambda: math.floor(a)}[op]()
    return min(1.0, max(0.0, r)) if clamp else r


class FieldEval:
    """Evaluate GN fields per point in the context of one geometry."""

    def __init__(self, geometry, time_value):
        self.geo, self.t = geometry, time_value

    def value(self, sock, i):
        v = sock.default_value if sock.link is None else self.output(sock.link, i)
        if sock.type == VEC and isinstance(v, float):
            return (v, v, v)                      # implicit float -> vector
        if sock.type == B and isinstance(v, float):
            return v > 0.0                        # implicit float -> boolean
        return v

    def output(self, out, i):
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
        if kind == "NodeGroupInput":
            assert out.name == "Time"
            return self.t
        raise AssertionError("field node %s not supported" % kind)


def eval_geometry(sock, mesh, time_value):
    """Evaluate the geometry flowing into ``sock`` on the fake snow mesh."""
    src = sock.link
    assert src is not None, "geometry input %s not linked" % sock.name
    node, kind = src.node, src.node.bl_idname
    if kind == "NodeGroupInput":
        return {"position": list(mesh.verts),
                "attrs": {n: a.values for n, a in mesh.attributes.items() if a.domain == "POINT"}}
    if kind == "GeometryNodeSetPosition":
        geo = eval_geometry(node.inputs["Geometry"], mesh, time_value)
        fe = FieldEval(geo, time_value)
        pos = [fe.value(node.inputs["Position"], i) for i in range(len(geo["position"]))]
        return {"position": pos, "attrs": geo["attrs"]}
    if kind == "GeometryNodeInstanceOnPoints":
        geo = eval_geometry(node.inputs["Points"], mesh, time_value)
        proto = eval_geometry(node.inputs["Instance"], mesh, time_value)
        fe = FieldEval(geo, time_value)
        out = []
        for i, p in enumerate(geo["position"]):
            if fe.value(node.inputs["Selection"], i):
                out.append((geo["attrs"]["id"][i], p, fe.value(node.inputs["Scale"], i)))
        return {"instances": out, "prototype": proto}
    if kind == "GeometryNodeMeshIcoSphere":
        return {"mesh": "ico", "radius": node.inputs["Radius"].default_value,
                "subdivisions": node.inputs["Subdivisions"].default_value}
    if kind in ("GeometryNodeSetShadeSmooth", "GeometryNodeSetMaterial"):
        geo = dict(eval_geometry(node.inputs["Geometry"], mesh, time_value))
        if kind == "GeometryNodeSetMaterial":
            geo["material"] = node.inputs["Material"].default_value
        else:
            geo["smooth"] = node.inputs["Shade Smooth"].default_value
        return geo
    raise AssertionError("geometry node %s not supported" % kind)


def snow_instances(ob, frame):
    mod = ob.modifiers[0]
    tree = mod.node_group
    (curve,) = ob.drivers
    t = run_driver(curve.driver.expression, frame)
    out = next(n for n in tree.nodes if n.bl_idname == "NodeGroupOutput")
    return eval_geometry(out.inputs["Geometry"], ob.data, t)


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
    """Normalized image coordinates and depth for the contract camera."""
    x, y, z, shift = CONTRACT.pose(frame)
    c = SPEC["camera"]
    d = p[1] - y
    if d <= 1e-6:
        return None
    u = 0.5 - shift + (p[0] - x) * c["lens"] / (d * c["sensor"])
    v = 0.5 + (p[2] - z) * c["lens"] / (d * c["sensor"] * 9.0 / 16.0)
    return u, v, d


def world(buf):
    cx, cy, cz = W.TREE_CENTER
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
class ContractTests(unittest.TestCase):
    def test_constants_follow_task(self):
        self.assertEqual(W.TREE_CENTER, (3.65, 2.75, 0.0))
        self.assertEqual((W.TREE_HEIGHT, W.TREE_RADIUS, W.SNOW_Y_LIMIT), (2.36, 0.82, -0.12))
        self.assertEqual(W.TREE_STAGE, "home")

    def test_source_has_no_operators_or_bpy_import(self):
        src = (HERE / "build.py").read_text(encoding="utf8")
        tree = ast.parse(src)
        imported = {a.name for n in ast.walk(tree) if isinstance(n, (ast.Import, ast.ImportFrom))
                    for a in n.names} | {n.module for n in ast.walk(tree) if isinstance(n, ast.ImportFrom)}
        self.assertTrue(imported <= {"bisect", "importlib.util", "math", "pathlib", "Path"}, imported)
        self.assertNotIn("bpy.ops", src)
        self.assertNotIn(".frame_set", src)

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
        self.assertTrue(4000 < n < 12000, n)
        ids = [f[0] for f in self.flakes]
        self.assertEqual(len(set(ids)), n)
        base = n * (12 + 4 + 3 * 12)          # position, id, three vector attributes
        instances = n * (64 + 4 + 3 * 12)     # transform, id, propagated attributes
        REPORT.update(snow_flakes=n, snow_points_bytes=base, snow_instances_bytes=instances,
                      snow_prototype="ico sphere, 12 vertices / 20 triangles",
                      snow_realized_tris_if_realized=n * 20)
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
        a = W.snow_at(self.flakes, self.layout, 1)
        b = W.snow_at(self.flakes, self.layout, 1 + SPEC["frames"])
        last = W.snow_at(self.flakes, self.layout, SPEC["frames"])
        err = max(max(abs(p[k] - q[k]) for k in (1, 2, 3, 4)) for p, q in zip(a, b))
        moved = max(math.dist(p[1:4], q[1:4]) for p, q in zip(a, last))
        REPORT["snow_loop_error_m"] = err
        self.assertLess(err, 1e-9)
        self.assertGreater(moved, 0.005)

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

    def test_camera_clearance(self):
        radius = {f[0]: f[5] for f in self.flakes}
        worst_full = worst_any = 9.0
        for frame in range(1, SPEC["frames"] + 1, 5):
            cam = CONTRACT.pose(frame)[:3]
            for fid, x, y, z, scale, kept in W.snow_at(self.flakes, self.layout, frame):
                if not kept:
                    continue
                d = math.dist((x, y, z), cam)
                worst_any = min(worst_any, d)
                if scale > 0.999 * radius[fid]:
                    worst_full = min(worst_full, d)
        REPORT.update(snow_min_distance_to_lens=round(worst_any, 3),
                      snow_full_size_min_distance=round(worst_full, 3))
        self.assertGreater(worst_any, 0.2)
        self.assertGreater(worst_full, 0.36)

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

    def test_bounds_height_radius(self):
        cx, cy, _ = W.TREE_CENTER
        pts = [v for b in self.bufs.values() for v in world(b)]
        zmax = max(p[2] for p in pts)
        rmax = max(math.hypot(p[0] - cx, p[1] - cy) for p in pts)
        REPORT.update(tree_height=round(zmax, 6), tree_radius=round(rmax, 4), tree_scale=self.scale)
        self.assertAlmostEqual(zmax, W.TREE_HEIGHT, places=9)
        self.assertGreaterEqual(min(p[2] for p in pts), 0.0)
        self.assertLessEqual(rmax, W.TREE_RADIUS)
        self.assertEqual(self.scale["scale_r"], 1.0)
        self.assertAlmostEqual(self.scale["scale_z"], 1.0, delta=0.01)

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
        counts = {}
        for b in self.model["branches"]:
            counts.setdefault(b["key"][0], 0)
            counts[b["key"][0]] += b["key"][1] < 10
        REPORT.update(crown_sector_ratio=round(ratio, 3), crown_centroid_offset=round(offset, 4),
                      whorl_branch_counts=sorted(set(counts.values())))
        self.assertGreater(ratio, 1.12)
        self.assertGreater(offset, 0.01)
        self.assertGreater(len(set(counts.values())), 1)
        width = 2 * max(sectors)
        self.assertTrue(0.55 < width / W.TREE_HEIGHT < 0.75)

    def test_structure_and_needle_budget(self):
        m = self.model
        orders = {1: len(m["branches"]), 2: len(m["twigs"]), 3: len(m["small"])}
        needles = self.bufs["09_spruce_needles"]
        stats = {k: W.mesh_stats(b) for k, b in self.bufs.items()}
        tris = sum(s["tris"] for s in stats.values())
        data = sum(s["data_bytes"] for s in stats.values())
        cache = sum(s["cache_bytes"] for s in stats.values())
        REPORT.update(branches_by_order=orders, tufts=len(m["tufts"]), needles=len(needles.faces),
                      tree_tris=tris, tree_mesh_data_mb=round(data / 1e6, 2),
                      tree_mesh_cache_mb=round(cache / 1e6, 2),
                      tree_objects={k: (s["verts"], s["tris"]) for k, s in stats.items()})
        self.assertGreater(orders[1], 60)
        self.assertGreater(orders[2], 400)
        self.assertGreater(orders[3], 800)
        self.assertGreater(len(needles.faces), 40000)
        self.assertEqual(len(needles.verts), 3 * len(needles.faces))
        self.assertLess(tris, 300000)
        self.assertLess(data + cache, 32_000_000)

    def test_meshes_valid_and_outward(self):
        for name, b in self.bufs.items():
            n = len(b.verts)
            self.assertEqual(len(b.faces), len(b.mats), name)
            for f in b.faces:
                self.assertTrue(len(set(f)) == len(f) >= 3 and max(f) < n, name)
            for kind, data in b.attrs.values():
                self.assertEqual(len(data), n, name)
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

    def test_ornaments(self):
        orn = self.model["ornaments"]
        pol, matte = orn["polished"], orn["matte"]
        balls = [pol] + matte
        for i, a in enumerate(balls):
            for b in balls[i + 1:]:
                gap = math.dist(a["center"], b["center"]) - a["radius"] * a["stretch"] - b["radius"] * b["stretch"]
                self.assertGreater(gap, 0.0)
            self.assertLessEqual(math.hypot(*a["center"][:2]) + a["radius"], W.TREE_RADIUS)
        facing = W._angle_gap(math.atan2(pol["center"][1], pol["center"][0]), self.front)
        colours = {o["palette"] for o in matte}
        REPORT.update(ornaments_matte=len(matte), ornament_polished=1,
                      polished_center=tuple(round(v, 3) for v in pol["center"]),
                      polished_view_angle_deg=round(math.degrees(facing), 1))
        self.assertGreaterEqual(len(matte), 18)
        self.assertLess(math.degrees(facing), 45.0)
        self.assertTrue(0.9 < pol["center"][2] < 1.5)
        self.assertEqual(len(colours), len(W.PALETTE))

    def test_garland_on_foliage(self):
        line, bulbs = self.model["garland"], self.model["bulbs"]
        self.assertGreater(len(bulbs), 60)
        cells = {}
        for t in self.model["tufts"]:
            p = t[0]
            cells.setdefault(tuple(int(c // 0.05) for c in p), []).append(p)

        def nearest(q):
            k = tuple(int(c // 0.05) for c in q)
            best = 1.0
            for dx in (-2, -1, 0, 1, 2):
                for dy in (-2, -1, 0, 1, 2):
                    for dz in (-2, -1, 0, 1, 2):
                        for p in cells.get((k[0] + dx, k[1] + dy, k[2] + dz), ()):
                            best = min(best, math.dist(p, q))
            return best
        near = sorted(nearest(b["center"]) for b in bulbs)
        share = sum(d < 0.06 for d in near) / len(near)
        REPORT.update(bulbs=len(bulbs), garland_length_m=round(line.length, 2),
                      bulbs_within_6cm_of_foliage=round(share, 2))
        self.assertGreater(share, 0.6)
        self.assertLess(near[-1], 0.16)
        gaps = [math.dist(a["center"], b["center"]) for a, b in zip(bulbs, bulbs[1:])]
        self.assertLess(max(gaps), 2.5 * W.BULB_SPACING)

    def test_bulbs_twinkle_out_of_sync(self):
        bulbs = self.model["bulbs"]
        frames = range(1, SPEC["frames"] + 1)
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
        peaks = max(sum(s[k] > 0.95 * max(s) for s in series) / len(series) for k in range(len(frames)))
        REPORT.update(bulb_mean_abs_corr=round(sum(abs(c) for c in cs) / len(cs), 3),
                      bulb_pairs_synced=round(synced, 3), garland_total_swing=round(swing, 3),
                      bulb_max_share_at_peak=round(peaks, 3))
        self.assertLess(sum(abs(c) for c in cs) / len(cs), 0.5)
        self.assertLess(synced, 0.05)
        self.assertLess(swing, 0.15)
        self.assertLess(peaks, 0.4)


class FakeBlenderTests(unittest.TestCase):
    def build(self, stage):
        ctx = fake_ctx(stage)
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
                    self.assertEqual(tuple(ob.location), W.TREE_CENTER)

    def test_snow_identical_between_stages(self):
        ref = None
        for stage in STATES:
            ctx, made = self.build(stage)
            snow = made[0]
            sig = (snow.data.verts, {k: a.values for k, a in snow.data.attributes.items()},
                   [(n.bl_idname, n.props.get("operation"),
                     tuple(s.default_value for s in n.inputs if s.type in (V, I))) for n in snow.modifiers[0].node_group.nodes],
                   snow.drivers[0].driver.expression)
            frames = [snow_instances(snow, f)["instances"] for f in (1, 100, 288)]
            if ref is None:
                ref = (sig, frames)
            else:
                self.assertEqual(sig, ref[0], stage)
                self.assertEqual(frames, ref[1], stage)

    def test_snow_graph_matches_reference(self):
        ctx, made = self.build("shell")
        snow = made[0]
        d = shared()
        self.assertEqual(snow.drivers[0].driver.expression, "(frame - 1) / 60.0")
        self.assertEqual(snow.drivers[0].driver.type, "SCRIPTED")
        worst = 0.0
        counts = []
        for frame in (1, 2, 61.5, 144, 287, 288, 289):
            got = snow_instances(snow, frame)
            proto = got["prototype"]
            self.assertEqual((proto["mesh"], proto["subdivisions"], proto["radius"]), ("ico", 1, 1.0))
            self.assertIs(proto["material"], next(m for m in ctx["bpy"].data.materials if m.name == "09_snow"))
            ref = [(fid, (x, y, z), (s, s, s)) for fid, x, y, z, s, kept in W.snow_at(d["flakes"], d["layout"], frame)
                   if kept]
            self.assertEqual(len(got["instances"]), len(ref))
            for (ia, pa, sa), (ib, pb, sb) in zip(got["instances"], ref):
                self.assertEqual(ia, ib)
                worst = max(worst, max(abs(a - b) for a, b in zip(pa + sa, pb + sb)))
            counts.append(len(ref))
        REPORT.update(graph_vs_reference_max_error=worst, snow_instances_kept=(min(counts), max(counts)))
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
        bulbs = shared()["model"]["bulbs"]
        for frame in (1, 37, 200):
            t = W.frame_time(frame, SPEC["fps"])
            for k, b in enumerate(bulbs[:30]):
                v = 12 * k
                got = shader_value(em.inputs["Strength"], bulbs_ob.data, v, frame, tree)
                self.assertAlmostEqual(got, W.bulb_level(b, t) * W.BULB_STRENGTH, places=9)
                kel = body.inputs["Temperature"].link
                self.assertEqual(kel.node.attribute_name, "09_kelvin")

    def test_materials_and_attributes(self):
        ctx, made = self.build("home")
        by = {o.name: o for o in made}
        needles = by["09_spruce_needles"].data
        self.assertIn("09_tint", needles.attributes)
        matte = by["09_ornaments_matte"].data
        self.assertEqual([m.name for m in matte.materials], ["09_ornament_matte", "shared_aluminum"])
        self.assertEqual(set(matte.polygons.material_index), {0, 1})
        pol = by["09_ornament_polished"].data.materials[0].node_tree
        bsdf = next(n for n in pol.nodes if n.bl_idname == "ShaderNodeBsdfPrincipled")
        self.assertEqual(bsdf.inputs["Metallic"].default_value, 1.0)
        self.assertLess(bsdf.inputs["Roughness"].default_value, 0.06)
        mt = matte.materials[0].node_tree
        bsdf = next(n for n in mt.nodes if n.bl_idname == "ShaderNodeBsdfPrincipled")
        self.assertGreaterEqual(bsdf.inputs["Roughness"].default_value, 0.5)
        self.assertEqual(bsdf.inputs["Metallic"].default_value, 0.0)
        self.assertEqual(by["09_spruce_stand"].data.materials[0].name, "shared_oak")
        for ob in made:
            self.assertTrue(ob.data.updated)
            mats = ob.data.materials
            for m in mats:
                if m.node_tree is not None:
                    outs = [n for n in m.node_tree.nodes if n.bl_idname == "ShaderNodeOutputMaterial"]
                    self.assertEqual(len(outs), 1)
                    self.assertIsNotNone(outs[0].inputs["Surface"].link)

    def test_build_memory_and_time(self):
        tracemalloc.start()
        t0 = time.perf_counter()
        ctx, made = self.build("home")
        elapsed = time.perf_counter() - t0
        _, peak = tracemalloc.get_traced_memory()
        tracemalloc.stop()
        REPORT.update(home_build_python_peak_mb=round(peak / 1e6, 1), home_build_seconds=round(elapsed, 2))
        self.assertLess(peak, 400_000_000)


class ToolTests(unittest.TestCase):
    def test_check_tool(self):
        out = subprocess.run([sys.executable, str(ROOT / "tools" / "check.py"), "--unit", "9"],
                             capture_output=True, text=True, cwd=str(ROOT))
        self.assertEqual(out.returncode, 0, out.stdout + out.stderr)
        self.assertIn("FOUND 09-winter/build.py", out.stdout)


def tearDownModule():
    if REPORT:
        print("\nREPORT " + json.dumps(REPORT, sort_keys=True, default=str))


if __name__ == "__main__":
    unittest.main(verbosity=2)
