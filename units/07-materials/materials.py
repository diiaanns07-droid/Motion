"""Procedural Cycles material library for Motion unit 07.

make_materials(bpy, spec) returns {key: bpy.types.Material} for every key of
spec["materials"]. A repeated call returns the materials created before.

* Built-in shader nodes only: no images, node groups, scripts or file paths.
* Texture space is the world position in meters (Geometry > Position). A
  pattern depends on the surface position and face orientation only, so it is
  identical in every stage, for any object scale and however a surface is
  split into objects.
* Colours are written as sRGB 0..1 and converted to scene-linear values.
* Nothing outside the module's own materials is touched: no scene, world,
  lights, colour management, collections, images or bpy.ops.
"""
import math
import zlib
from collections import namedtuple

UNIT = "07"
PREFIX = "07_"
VERSION = 1
SPACE = "world position, meters"
TAG_UNIT, TAG_KEY, TAG_VERSION = "motion_unit", "motion_key", "motion_version"
BSDF_NAME, OUTPUT_NAME = "07_bsdf", "07_output"


def _srgb(r, g, b):
    """sRGB-encoded 0..1 triplet -> scene-linear RGBA, as BSDF sockets expect."""
    def linear(c):
        return c / 12.92 if c <= 0.04045 else ((c + 0.055) / 1.055) ** 2.4
    return (linear(r), linear(g), linear(b), 1.0)


# Physical feature sizes in meters. A Mapping node turns world meters into
# texture units with Scale = 1 / size, and every texture keeps Scale = 1.
SIZES_M = {
    "concrete": {"mottle": 0.85, "cloud": 0.14, "blotch": 0.45, "sand": 0.004,
                 "pore_cell": 0.03, "pore_r_min": 0.0006, "pore_r_max": 0.006,
                 "relief": 0.0015},
    "oak": {"ring_spacing": 0.006, "wobble_across": 0.09, "wobble_along": 1.6,
            "growth_across": 0.3, "growth_along": 3.0, "contrast_across": 0.012, "contrast_along": 0.5,
            "streak_across": 0.025, "streak_along": 0.9,
            "pore_across": 0.0007, "pore_along": 0.010, "relief": 0.00025},
    "parquet": {"board_width": 0.20, "board_length": 2.0, "joint": 0.0002, "bevel": 0.0015,
                "ring_spacing": 0.005, "wobble_across": 0.08, "wobble_along": 1.4,
                "growth_across": 0.25, "growth_along": 2.5, "contrast_across": 0.01, "contrast_along": 0.4,
                "streak_across": 0.03, "streak_along": 0.8,
                "pore_across": 0.0007, "pore_along": 0.010, "relief": 0.0008},
    "stone": {"cloud": 0.6, "fleck": 0.08, "vein_spacing": 1.1, "vein_turbulence": 0.9,
              "vein_thickness": 0.4, "vein_mask": 2.0, "hair_spacing": 0.45, "hair_turbulence": 0.4,
              "hair_thickness": 0.4, "hair_mask": 1.3, "relief": 0.0002},
    "aluminum": {"smudge": 0.18, "blast": 0.0015},
    "textile": {"thread": 0.0012, "heather": 0.005, "slub_along": 0.03,
                "slub_across": 0.002, "wear": 0.3, "relief": 0.0003},
    "glass": {},
}

# Range of the main BSDF roughness. Every textured roughness ends in a clamped
# Map Range with exactly these limits; glass uses a constant inside its range.
ROUGHNESS = {
    "concrete": (0.80, 0.96),
    "oak": (0.36, 0.56),
    "stone": (0.26, 0.40),
    "parquet": (0.42, 0.82),
    "aluminum": (0.34, 0.48),
    "textile": (0.84, 0.96),
    "glass": (0.0, 0.02),
}
FALLBACK_ROUGHNESS = (0.5, 0.5)

PALETTE = {
    "concrete_cool": _srgb(0.545, 0.553, 0.557),
    "concrete_warm": _srgb(0.580, 0.565, 0.540),
    "oak": {"early": _srgb(0.80, 0.68, 0.53), "mid": _srgb(0.78, 0.655, 0.505),
            "late": _srgb(0.69, 0.55, 0.40)},
    "parquet": {"early": _srgb(0.74, 0.60, 0.45), "mid": _srgb(0.72, 0.58, 0.43),
                "late": _srgb(0.63, 0.49, 0.35)},
    "board_warm": (1.0, 0.955, 0.91, 1.0),          # linear multiplier for warmer boards
    "stone_dark": _srgb(0.62, 0.60, 0.565),
    "stone_base": _srgb(0.69, 0.67, 0.635),
    "stone_light": _srgb(0.74, 0.725, 0.69),
    "stone_vein": _srgb(0.86, 0.85, 0.82),
    "stone_hair": _srgb(0.42, 0.41, 0.40),
    "aluminum": _srgb(0.915, 0.92, 0.925),          # metallic F0, anodised
    "yarn_a": _srgb(0.56, 0.52, 0.47),
    "yarn_b": _srgb(0.50, 0.465, 0.42),
    "glass_tint": (0.965, 0.978, 0.972, 1.0),       # linear transmittance of one pane
}
GLASS_IOR = 1.52

# Solid-view colour (linear RGBA), metallic, roughness. Cycles ignores these.
VIEWPORT = {
    "concrete": ((0.27, 0.265, 0.255, 1.0), 0.0, 0.88),
    "oak": ((0.46, 0.31, 0.16, 1.0), 0.0, 0.46),
    "stone": ((0.42, 0.40, 0.36, 1.0), 0.0, 0.33),
    "parquet": ((0.38, 0.24, 0.12, 1.0), 0.0, 0.5),
    "aluminum": ((0.82, 0.83, 0.84, 1.0), 1.0, 0.41),
    "textile": ((0.26, 0.22, 0.18, 1.0), 0.0, 0.9),
    "glass": ((0.90, 0.95, 0.95, 0.15), 0.0, 0.01),
}

_XYZ = namedtuple("_XYZ", "X Y Z")


# --------------------------------------------------------------- socket access
def _find(sockets, key):
    """Socket by identifier, else the first enabled socket with that name."""
    if isinstance(key, int):
        return sockets[key]
    named = []
    for sock in sockets:
        if sock.identifier == key:
            return sock
        if sock.name == key:
            named.append(sock)
    for sock in named:
        if sock.enabled:
            return sock
    return named[0] if named else None


def _sock(sockets, key):
    sock = _find(sockets, key)
    if sock is None:
        raise KeyError("socket %r not found" % (key,))
    return sock


def _in(node, key):
    return _sock(node.inputs, key)


def _in_first(node, keys):
    """First input found among keys, e.g. a Mix identifier, then its enabled name."""
    for key in keys:
        sock = _find(node.inputs, key)
        if sock is not None:
            return sock
    raise KeyError("none of %r on %s" % (keys, node.bl_idname))


def _out(node, key):
    return _sock(node.outputs, key)


def _result(node, identifier):
    sock = _find(node.outputs, identifier)
    return sock if sock is not None else _out(node, "Result")


def _assign(sock, value):
    kind = sock.type
    if kind == "RGBA":
        value = (value,) * 3 + (1.0,) if isinstance(value, (int, float)) else tuple(value)
        sock.default_value = tuple(float(v) for v in (value + (1.0,))[:4])
    elif kind == "VECTOR":
        value = (value,) * 3 if isinstance(value, (int, float)) else tuple(value)
        sock.default_value = tuple(float(v) for v in value[:3])
    elif kind == "VALUE":
        sock.default_value = float(value)
    elif kind == "INT":
        sock.default_value = int(value)
    elif kind == "BOOLEAN":
        sock.default_value = bool(value)
    else:
        raise TypeError("cannot assign %r to %s socket %r" % (value, kind, sock.name))


def _set_attr(owner, name, value, optional=False):
    if optional and not hasattr(owner, name):
        return
    setattr(owner, name, value)


def _is_socket(value):
    return hasattr(value, "is_output") and hasattr(value, "identifier")


# ---------------------------------------------------------------- tree builder
class _Tree:
    """Builds one node tree. Every helper returns an output socket."""

    def __init__(self, tree, seed, key):
        self.tree, self.nodes, self.links = tree, tree.nodes, tree.links
        self.seed, self.key, self.count = seed, key, 0
        self._geometry = None

    def node(self, kind, label="", **props):
        node = self.nodes.new(kind)
        if label:
            node.label = label
        for name, value in props.items():
            setattr(node, name, value)
        return node

    def feed(self, sock, value):
        if _is_socket(value):
            self.links.new(value, sock)
        elif value is not None:
            _assign(sock, value)

    def set_first(self, node, names, value, required=True):
        """Feed the first existing input of `names` (inputs renamed across versions)."""
        for name in names:
            sock = _find(node.inputs, name)
            if sock is not None:
                self.feed(sock, value)
                return sock
        if required:
            raise KeyError("%s has none of the inputs %r" % (node.bl_idname, names))
        return None

    def offset(self):
        """Deterministic texture-space offset from spec seed, key and call order."""
        self.count += 1
        digest = zlib.crc32(("%s:%s:%d" % (self.seed, self.key, self.count)).encode("ascii"))
        values = []
        for _ in range(3):
            digest = (digest * 1103515245 + 12345) & 0x7FFFFFFF
            values.append(round((digest / 0x7FFFFFFF * 2.0 - 1.0) * 50.0, 4))
        return tuple(values)

    # -- inputs
    def geometry(self):
        if self._geometry is None:
            self._geometry = self.node("ShaderNodeNewGeometry", "world space, meters")
        return self._geometry

    def position(self):
        return _out(self.geometry(), "Position")

    def true_normal(self):
        return _out(self.geometry(), "True Normal")

    # -- vectors
    def separate(self, vector):
        node = self.node("ShaderNodeSeparateXYZ")
        self.feed(_in(node, "Vector"), vector)
        return _XYZ(_out(node, "X"), _out(node, "Y"), _out(node, "Z"))

    def combine(self, x, y, z):
        node = self.node("ShaderNodeCombineXYZ")
        for key, value in zip("XYZ", (x, y, z)):
            self.feed(_in(node, key), value)
        return _out(node, "Vector")

    def mapping(self, vector, size, label=""):
        """World meters -> texture units of one feature `size` (scalar or per axis)."""
        sizes = (size,) * 3 if isinstance(size, (int, float)) else tuple(size)
        label = label or "feature %s mm" % "x".join("%g" % round(s * 1000, 2) for s in sizes)
        node = self.node("ShaderNodeMapping", label, vector_type="POINT")
        self.feed(_in(node, "Vector"), vector)
        _assign(_in(node, "Location"), self.offset())
        _assign(_in(node, "Scale"), tuple(1.0 / s for s in sizes))
        return _out(node, "Vector")

    def vmath(self, operation, a, b=None, c=None):
        node = self.node("ShaderNodeVectorMath", operation=operation)
        for index, value in enumerate((a, b, c)):
            if value is not None:
                self.feed(node.inputs[index], value)
        return _out(node, "Vector")

    def dot(self, a, b):
        node = self.node("ShaderNodeVectorMath", operation="DOT_PRODUCT")
        self.feed(node.inputs[0], a)
        self.feed(node.inputs[1], b)
        return _out(node, "Value")

    def mix_vector(self, factor, a, b):
        node = self.node("ShaderNodeMix", data_type="VECTOR")
        _set_attr(node, "factor_mode", "UNIFORM", optional=True)
        _set_attr(node, "clamp_factor", True, optional=True)
        self.feed(_in_first(node, ("Factor_Float", "Factor")), factor)
        self.feed(_in_first(node, ("A_Vector", "A")), a)
        self.feed(_in_first(node, ("B_Vector", "B")), b)
        return _result(node, "Result_Vector")

    # -- scalars
    def math(self, operation, a, b=None, c=None, label=""):
        node = self.node("ShaderNodeMath", label, operation=operation, use_clamp=False)
        for index, value in enumerate((a, b, c)):
            if value is not None:
                self.feed(node.inputs[index], value)
        return node.outputs[0]

    def map_range(self, value, from_min, from_max, to_min, to_max, interpolation="LINEAR", label=""):
        node = self.node("ShaderNodeMapRange", label, data_type="FLOAT",
                         interpolation_type=interpolation, clamp=True)
        for key, item in (("Value", value), ("From Min", from_min), ("From Max", from_max),
                          ("To Min", to_min), ("To Max", to_max)):
            self.feed(_in(node, key), item)
        return _out(node, "Result")

    # -- textures
    def noise(self, vector, detail=2.0, roughness=0.5, distortion=0.0, label=""):
        node = self.node("ShaderNodeTexNoise", label, noise_dimensions="3D")
        _set_attr(node, "noise_type", "FBM", optional=True)
        _set_attr(node, "normalize", True, optional=True)
        self.feed(_in(node, "Vector"), vector)
        for name, value in (("Scale", 1.0), ("Detail", detail), ("Roughness", roughness),
                            ("Lacunarity", 2.0), ("Distortion", distortion)):
            sock = _find(node.inputs, name)
            if sock is not None:
                _assign(sock, value)
            elif name != "Lacunarity":
                raise KeyError("Noise Texture has no %r input" % name)
        return _out(node, "Fac")

    def voronoi(self, vector, label=""):
        node = self.node("ShaderNodeTexVoronoi", label, voronoi_dimensions="3D",
                         feature="F1", distance="EUCLIDEAN")
        _set_attr(node, "normalize", False, optional=True)
        self.feed(_in(node, "Vector"), vector)
        _assign(_in(node, "Scale"), 1.0)
        _assign(_in(node, "Randomness"), 1.0)
        detail = _find(node.inputs, "Detail")
        if detail is not None:
            _assign(detail, 0.0)
        return _out(node, "Distance"), _out(node, "Color")

    def white_1d(self, w):
        node = self.node("ShaderNodeTexWhiteNoise", noise_dimensions="1D")
        self.feed(_in(node, "W"), w)
        return _out(node, "Value")

    def white_3d(self, vector):
        node = self.node("ShaderNodeTexWhiteNoise", noise_dimensions="3D")
        self.feed(_in(node, "Vector"), vector)
        return _out(node, "Value"), _out(node, "Color")

    # -- colour
    def rgb_mix(self, factor, a, b, blend="MIX", label=""):
        node = self.node("ShaderNodeMix", label, data_type="RGBA", blend_type=blend)
        _set_attr(node, "clamp_factor", True, optional=True)
        _set_attr(node, "clamp_result", False, optional=True)
        self.feed(_in_first(node, ("Factor_Float", "Factor")), factor)
        self.feed(_in_first(node, ("A_Color", "A")), a)
        self.feed(_in_first(node, ("B_Color", "B")), b)
        return _result(node, "Result_Color")

    def scale_color(self, color, factor, label=""):
        return self.rgb_mix(1.0, color, factor, "MULTIPLY", label)

    def ramp(self, fac, stops, interpolation="LINEAR", label=""):
        node = self.node("ShaderNodeValToRGB", label)
        self.feed(_in(node, "Fac"), fac)
        ramp = node.color_ramp
        ramp.interpolation = interpolation
        elements = ramp.elements
        while len(elements) > 2:
            elements.remove(elements[len(elements) - 1])
        # Set the end stops first and insert the rest: the list stays sorted.
        elements[0].position = stops[0][0]
        elements[1].position = stops[-1][0]
        for position, _ in stops[1:-1]:
            elements.new(position)
        for element in elements:
            element.color = min(stops, key=lambda stop: abs(stop[0] - element.position))[1]
        return _out(node, "Color")

    # -- shading
    def bump(self, height, distance, strength=1.0):
        node = self.node("ShaderNodeBump", "relief %g mm" % round(distance * 1000, 3))
        _assign(_in(node, "Strength"), strength)
        _assign(_in(node, "Distance"), distance)
        self.feed(_in(node, "Height"), height)
        return _out(node, "Normal")

    def principled(self, base, roughness, normal=None, metallic=0.0, coat=None, sheen=None):
        node = self.node("ShaderNodeBsdfPrincipled", "main BSDF", name=BSDF_NAME)
        self.set_first(node, ("Base Color",), base)
        self.set_first(node, ("Metallic",), metallic)
        self.set_first(node, ("Roughness",), roughness)
        if normal is not None:
            self.set_first(node, ("Normal",), normal)
        if coat:
            self.set_first(node, ("Coat Weight", "Clearcoat"), coat[0])
            self.set_first(node, ("Coat Roughness", "Clearcoat Roughness"), coat[1])
            if normal is not None:
                self.set_first(node, ("Coat Normal", "Clearcoat Normal"), normal)
        if sheen:
            self.set_first(node, ("Sheen Weight", "Sheen"), sheen[0])
            self.set_first(node, ("Sheen Roughness",), sheen[1], required=False)
        return _out(node, "BSDF")

    def output(self, shader):
        node = self.node("ShaderNodeOutputMaterial", name=OUTPUT_NAME)
        _set_attr(node, "target", "ALL", optional=True)
        node.is_active_output = True
        self.links.new(shader, _in(node, "Surface"))
        return node


# ---------------------------------------------------------------------- recipes
def _concrete(t):
    """Cast concrete: cloudy mottling, darker blotches, sand, sparse bug holes."""
    s, p = SIZES_M["concrete"], t.position()
    mottle = t.noise(t.mapping(p, s["mottle"]), 4.0, 0.55, label="mottling")
    cloud = t.noise(t.mapping(p, s["cloud"]), 3.0, 0.5, label="cloud")
    blotch = t.noise(t.mapping(p, s["blotch"]), 5.0, 0.6, 0.3, label="blotches")
    sand = t.noise(t.mapping(p, s["sand"]), 2.0, 0.6, label="sand")
    base = t.rgb_mix(t.map_range(mottle, 0.35, 0.65, 0.0, 1.0),
                     PALETTE["concrete_cool"], PALETTE["concrete_warm"])
    shade = t.math("MULTIPLY", t.map_range(mottle, 0.3, 0.7, 0.90, 1.07),
                   t.map_range(cloud, 0.3, 0.7, 0.95, 1.04))
    shade = t.math("MULTIPLY", shade, t.map_range(sand, 0.3, 0.7, 0.96, 1.03))
    shade = t.math("MULTIPLY", shade, t.map_range(blotch, 0.58, 0.68, 1.0, 0.92, "SMOOTHSTEP"))
    # Bug holes: a Voronoi feature point inside a random radius, kept in a
    # random subset of cells. Clustered with the blotches, fewer on floor slabs.
    cell = s["pore_cell"]
    distance, color = t.voronoi(t.mapping(p, cell, "pore cells 30 mm"), label="bug holes")
    rnd = t.separate(color)
    radius = t.math("MULTIPLY_ADD", t.math("POWER", rnd.Y, 2.0),
                    (s["pore_r_max"] - s["pore_r_min"]) / cell, s["pore_r_min"] / cell,
                    label="hole radius")
    up = t.math("MAXIMUM", t.separate(t.true_normal()).Z, 0.0)
    density = t.math("MULTIPLY", t.math("MULTIPLY_ADD", up, -0.65 * 0.4, 0.4),
                     t.map_range(blotch, 0.35, 0.65, 0.5, 1.5), label="holes per cell")
    gate = t.math("LESS_THAN", rnd.X, density)
    shape = t.map_range(distance, t.math("MULTIPLY", radius, 0.55), radius, 1.0, 0.0, "SMOOTHSTEP")
    pore = t.math("MULTIPLY", shape, gate, label="bug hole mask")
    shade = t.math("MULTIPLY", shade, t.math("MULTIPLY_ADD", pore, -0.7, 1.0))
    color = t.scale_color(base, shade, "concrete colour")
    sig = t.math("MULTIPLY_ADD", sand, 0.5, t.math("MULTIPLY_ADD", cloud, 0.4, t.math("MULTIPLY", pore, 0.5)))
    rough = t.map_range(sig, 0.15, 1.05, *ROUGHNESS["concrete"], label="roughness")
    height = t.math("MULTIPLY_ADD", sand, 0.25,
                    t.math("MULTIPLY_ADD", cloud, 0.15, t.math("MULTIPLY_ADD", pore, -1.0, 1.0)))
    return t.principled(color, rough, t.bump(height, s["relief"]))


def _grain(t, q, palette, s):
    """Straight oak grain, fibres along q.z, rings across q.x + q.y.

    Rings are the fractional part of a phase that grows across the fibres;
    a stretched noise bends them, a coarser one gives readable figure streaks,
    a fine one gives open pores that sit mostly in the earlywood.
    """
    axes = t.separate(q)
    across = t.math("ADD", axes.X, axes.Y)
    bend = t.noise(t.mapping(q, (s["wobble_across"], s["wobble_across"], s["wobble_along"])),
                   2.0, 0.5, 0.1, label="ring wobble")
    growth = t.noise(t.mapping(q, (s["growth_across"], s["growth_across"], s["growth_along"])),
                     1.0, 0.5, label="growth rate")
    phase = t.math("MULTIPLY_ADD", growth, 30.0, t.math(
        "MULTIPLY_ADD", bend, 10.0, t.math("MULTIPLY", across, 1.0 / s["ring_spacing"])))
    ring = t.math("FRACT", phase, label="growth ring 0..1")
    rings = t.ramp(ring, [(0.0, palette["early"]), (0.55, palette["mid"]),
                          (0.84, palette["late"]), (1.0, palette["late"])], label="ring colour")
    contrast = t.map_range(t.noise(t.mapping(q, (s["contrast_across"], s["contrast_across"],
                                                 s["contrast_along"])), 2.0, 0.5),
                           0.3, 0.7, 0.3, 1.0, label="ring contrast")
    color = t.rgb_mix(contrast, palette["early"], rings)
    late = t.map_range(ring, 0.6, 0.9, 0.0, 1.0, "SMOOTHSTEP", label="latewood")
    streak = t.noise(t.mapping(q, (s["streak_across"], s["streak_across"], s["streak_along"])),
                     3.0, 0.6, label="figure streaks")
    pores = t.noise(t.mapping(q, (s["pore_across"], s["pore_across"], s["pore_along"])),
                    1.0, 0.5, label="open pores")
    pore = t.math("MULTIPLY", t.map_range(pores, 0.6, 0.7, 0.0, 1.0),
                  t.math("MULTIPLY_ADD", late, -0.75, 1.0), label="pore mask")
    shade = t.math("MULTIPLY", t.map_range(streak, 0.3, 0.7, 0.86, 1.10),
                   t.math("MULTIPLY_ADD", pore, -0.4, 1.0))
    return t.scale_color(color, shade, "wood colour"), late, pore


def _oak(t):
    """Oak veneer. Fibres run vertically on walls and along X on flat faces."""
    s, p = SIZES_M["oak"], t.position()
    axes = t.separate(p)
    flat = t.math("GREATER_THAN", t.math("ABSOLUTE", t.separate(t.true_normal()).Z), 0.7071,
                  label="flat face")
    q = t.mix_vector(flat, p, t.combine(axes.Z, axes.Y, axes.X))
    color, late, pore = _grain(t, q, PALETTE["oak"], s)
    sig = t.math("MULTIPLY_ADD", pore, 0.55, t.math("MULTIPLY_ADD", late, -0.2, 0.45))
    rough = t.map_range(sig, 0.0, 1.0, *ROUGHNESS["oak"], label="roughness")
    height = t.math("MULTIPLY_ADD", pore, -0.8, t.math("MULTIPLY_ADD", late, 0.25, 0.75))
    return t.principled(color, rough, t.bump(height, s["relief"]))


def _parquet(t):
    """Oak boards along Y: 0.20 m wide, 2.0 m long, joints at x = k * 0.20 m."""
    s, p = SIZES_M["parquet"], t.position()
    axes = t.separate(p)
    width, length = s["board_width"], s["board_length"]
    across = t.math("MULTIPLY", axes.X, 1.0 / width)
    row = t.math("FLOOR", across, label="board row")
    # Golden-ratio stagger with jitter keeps end joints of neighbours >= 0.2 m apart.
    stagger = t.math("FRACT", t.math("MULTIPLY_ADD", row, 0.618034,
                                     t.math("MULTIPLY", t.white_1d(row), 0.27)))
    along = t.math("MULTIPLY_ADD", axes.Y, 1.0 / length, stagger)
    col = t.math("FLOOR", along, label="board in row")
    du = t.math("MULTIPLY", t.math("FRACT", along), length)
    dv = t.math("MULTIPLY", t.math("FRACT", across), width)
    edge = t.math("MINIMUM", t.math("MINIMUM", du, t.math("SUBTRACT", length, du)),
                  t.math("MINIMUM", dv, t.math("SUBTRACT", width, dv)), label="distance to joint, m")
    face = t.map_range(edge, s["joint"], s["bevel"], 0.0, 1.0, "SMOOTHSTEP")
    # Joints belong to the walking surface only: vertical faces (edges, risers) stay plain.
    flat = t.math("GREATER_THAN", t.math("ABSOLUTE", t.separate(t.true_normal()).Z), 0.5)
    face = t.math("MAXIMUM", face, t.math("MULTIPLY_ADD", flat, -1.0, 1.0), label="board face")
    value, offset = t.white_3d(t.combine(row, col, 0.0))
    q = t.vmath("MULTIPLY_ADD", offset, (37.0, 41.0, 43.0), t.combine(axes.X, axes.Z, axes.Y))
    color, late, pore = _grain(t, q, PALETTE["parquet"], s)
    color = t.rgb_mix(t.separate(offset).X, color, PALETTE["board_warm"], "MULTIPLY")
    shade = t.math("MULTIPLY", t.map_range(value, 0.0, 1.0, 0.82, 1.10, label="board tone"),
                   t.math("MULTIPLY_ADD", face, 0.65, 0.35))
    color = t.scale_color(color, shade, "board colour")
    sig = t.math("MULTIPLY_ADD", face, -0.75, t.math("MULTIPLY_ADD", pore, 0.25,
                                                     t.math("MULTIPLY_ADD", late, -0.1, 0.95)))
    rough = t.map_range(sig, 0.0, 1.0, *ROUGHNESS["parquet"], label="roughness")
    height = t.math("MULTIPLY_ADD", pore, -0.1, face)
    return t.principled(color, rough, t.bump(height, s["relief"]), coat=(0.25, 0.30))


def _vein_family(t, p, s, prefix, direction, amplitude, width, mask_range, halo, label):
    """Warped parallel veins: a phase grows along `direction` (spacing in meters),
    turbulence bends it, lines sit where the phase crosses an integer, a coarse
    mask lets each vein fade in and out. `width` is a fraction of the spacing."""
    norm = math.sqrt(sum(c * c for c in direction))
    phase = t.math("MULTIPLY_ADD", t.noise(t.mapping(p, s[prefix + "_turbulence"]), 3.0, 0.55, 0.2),
                   2.0 * amplitude, t.math("MULTIPLY", t.dot(p, tuple(c / norm for c in direction)),
                                           1.0 / s[prefix + "_spacing"]))
    gap = t.math("ABSOLUTE", t.math("SUBTRACT", t.math("FRACT", t.math("ADD", phase, 0.5)), 0.5))
    thickness = t.noise(t.mapping(p, s[prefix + "_thickness"]), 1.0, 0.5)
    w = t.math("MULTIPLY_ADD", thickness, 1.3 * width, 0.35 * width)
    mask = t.map_range(t.noise(t.mapping(p, s[prefix + "_mask"]), 1.0, 0.5),
                       mask_range[0], mask_range[1], 0.0, 1.0, "SMOOTHSTEP")
    line = t.math("MULTIPLY", t.map_range(gap, 0.0, w, 1.0, 0.0, "SMOOTHSTEP"), mask, label=label)
    if not halo:
        return line, None
    glow = t.math("MULTIPLY", t.map_range(gap, 0.0, t.math("MULTIPLY", w, halo), 1.0, 0.0, "SMOOTHSTEP"),
                  mask, label=label + " halo")
    return line, glow


def _stone(t):
    """Honed light stone: soft clouds, rare long light veins, rarer dark hairlines."""
    s, p = SIZES_M["stone"], t.position()
    cloud = t.noise(t.mapping(p, s["cloud"]), 5.0, 0.55, 0.4, label="clouds")
    fleck = t.noise(t.mapping(p, s["fleck"]), 3.0, 0.5, label="flecks")
    base = t.ramp(cloud, [(0.30, PALETTE["stone_dark"]), (0.50, PALETTE["stone_base"]),
                          (0.68, PALETTE["stone_light"])], label="stone body")
    base = t.scale_color(base, t.map_range(fleck, 0.3, 0.7, 0.96, 1.03))
    vein, halo = _vein_family(t, p, s, "vein", (0.55, 0.3, 0.78), 1.0, 0.006, (0.42, 0.58), 10.0, "vein")
    hair, _ = _vein_family(t, p, s, "hair", (0.8, 0.25, -0.55), 0.45, 0.003, (0.55, 0.66), None, "hairline")
    color = t.rgb_mix(t.math("MULTIPLY", halo, 0.35), base, PALETTE["stone_vein"])
    color = t.rgb_mix(vein, color, PALETTE["stone_vein"])
    color = t.rgb_mix(t.math("MULTIPLY", hair, 0.55), color, PALETTE["stone_hair"], label="stone colour")
    sig = t.math("MULTIPLY_ADD", fleck, 0.5, t.math("MULTIPLY_ADD", vein, -0.25, 0.25))
    rough = t.map_range(sig, 0.0, 1.0, *ROUGHNESS["stone"], label="roughness")
    height = t.math("MULTIPLY_ADD", hair, -0.3, t.math("MULTIPLY_ADD", fleck, 0.1, 0.9))
    return t.principled(color, rough, t.bump(height, s["relief"], 0.5))


def _aluminum(t):
    """Matte anodised aluminium: metallic F0, soft handling marks in roughness."""
    s, p = SIZES_M["aluminum"], t.position()
    smudge = t.noise(t.mapping(p, s["smudge"]), 3.0, 0.5, label="handling marks")
    blast = t.noise(t.mapping(p, s["blast"]), 2.0, 0.6, label="bead blast")
    color = t.scale_color(PALETTE["aluminum"], t.map_range(smudge, 0.3, 0.7, 0.985, 1.01))
    sig = t.math("MULTIPLY_ADD", blast, 0.25, t.math("MULTIPLY", smudge, 0.75))
    rough = t.map_range(sig, 0.3, 0.7, *ROUGHNESS["aluminum"], label="roughness")
    return t.principled(color, rough, metallic=1.0)


def _textile(t):
    """Woven upholstery: sub-millimetre crosshatch, heathered yarn, slubs, sheen."""
    s, p = SIZES_M["textile"], t.position()
    axes = t.separate(p)
    k = 2.0 * math.pi / s["thread"]
    waves = [t.math("SINE", t.math("MULTIPLY", axis, k * f)) for axis, f in zip(axes, (1.0, 1.09, 0.93))]
    weave = t.math("MULTIPLY_ADD", t.math("ADD", t.math("ADD", waves[0], waves[1]), waves[2]),
                   1.0 / 6.0, 0.5, label="weave 0..1")
    heather = t.noise(t.mapping(p, s["heather"]), 2.0, 0.6, label="heathered yarn")
    slub = t.map_range(t.noise(t.mapping(p, (s["slub_along"], s["slub_across"], s["slub_across"])), 1.0, 0.5),
                       0.64, 0.74, 0.0, 1.0, label="slubs")
    wear = t.noise(t.mapping(p, s["wear"]), 3.0, 0.55, label="pile wear")
    color = t.rgb_mix(t.map_range(heather, 0.3, 0.7, 0.0, 1.0), PALETTE["yarn_a"], PALETTE["yarn_b"])
    shade = t.math("MULTIPLY", t.math("MULTIPLY_ADD", slub, 0.07, 1.0), t.map_range(wear, 0.3, 0.7, 0.95, 1.04))
    shade = t.math("MULTIPLY", shade, t.math("MULTIPLY_ADD", weave, 0.06, 0.97))
    color = t.scale_color(color, shade, "fabric colour")
    sig = t.math("MULTIPLY_ADD", wear, 0.6, t.math("MULTIPLY", weave, 0.4))
    rough = t.map_range(sig, 0.2, 0.8, *ROUGHNESS["textile"], label="roughness")
    height = t.math("MULTIPLY_ADD", heather, 0.3, weave)
    return t.principled(color, rough, t.bump(height, s["relief"]), sheen=(0.85, 0.45))


def _glass(t):
    """Thin architectural pane: straight transmission plus angle-dependent reflection.

    One surface stands for one pane (two interfaces), so a single plane per pane
    needs no thickness and nothing refracts or darkens the interior. Reflectance
    uses Schlick's term on |cos| from Layer Weight > Facing, identical for front
    and back faces (no total internal reflection on back-facing hits).
    """
    r0 = ((GLASS_IOR - 1.0) / (GLASS_IOR + 1.0)) ** 2
    facing = t.node("ShaderNodeLayerWeight", "1 - |cos|")
    _assign(_in(facing, "Blend"), 0.5)
    surface = t.math("MULTIPLY_ADD", t.math("POWER", _out(facing, "Facing"), 5.0), 1.0 - r0, r0,
                     label="one interface (Schlick)")
    pane = t.math("DIVIDE", t.math("MULTIPLY", surface, 2.0), t.math("ADD", surface, 1.0),
                  label="pane reflectance 2R/(1+R)")
    clear = t.node("ShaderNodeBsdfTransparent", "transmission")
    _assign(_in(clear, "Color"), PALETTE["glass_tint"])
    mirror = t.node("ShaderNodeBsdfGlossy", "reflection", name=BSDF_NAME, distribution="GGX")
    _assign(_in(mirror, "Color"), (1.0, 1.0, 1.0, 1.0))
    _assign(_in(mirror, "Roughness"), 0.01)
    mix = t.node("ShaderNodeMixShader", "thin pane")
    t.feed(mix.inputs[0], pane)
    t.feed(mix.inputs[1], _out(clear, "BSDF"))
    t.feed(mix.inputs[2], _out(mirror, "BSDF"))
    return _out(mix, "Shader")


def _fallback(t):
    return t.principled(_srgb(0.5, 0.5, 0.5), FALLBACK_ROUGHNESS[0])


BUILDERS = {"concrete": _concrete, "oak": _oak, "stone": _stone, "parquet": _parquet,
            "aluminum": _aluminum, "textile": _textile, "glass": _glass}


# ------------------------------------------------------------------ assembly
def _layout(tree):
    """Columns by distance from the output, so the tree reads left to right."""
    nodes = {node.name: node for node in tree.nodes}
    downstream = {name: [] for name in nodes}
    for link in tree.links:
        downstream[link.from_node.name].append(link.to_node.name)
    depth = {}

    def walk(name):
        if name not in depth:
            depth[name] = 0
            depth[name] = 1 + max((walk(n) for n in downstream[name]), default=-1)
        return depth[name]

    columns = {}
    for name in nodes:
        columns.setdefault(walk(name), []).append(name)
    for column, names in columns.items():
        for row, name in enumerate(names):
            nodes[name].location = (-260.0 * column, 90.0 * len(names) - 180.0 * row)


def _node_tree(mat):
    if getattr(mat, "use_nodes", True) is False:
        mat.use_nodes = True            # before 5.x the tree is created on demand
    tree = getattr(mat, "node_tree", None)
    if tree is None:
        raise RuntimeError("material %r has no node tree" % mat.name)
    return tree


def _viewport(mat, key):
    color, metallic, roughness = VIEWPORT.get(key, ((0.5, 0.5, 0.5, 1.0), 0.0, 0.5))
    mat.diffuse_color = color
    mat.metallic = metallic
    mat.roughness = roughness
    if key == "glass":                  # viewport only; Cycles reads the nodes
        if hasattr(mat, "surface_render_method"):
            mat.surface_render_method = "DITHERED"
        elif hasattr(mat, "blend_method"):
            mat.blend_method = "HASHED"


def _build(mat, key, seed):
    tree = _node_tree(mat)
    tree.nodes.clear()
    t = _Tree(tree, seed, key)
    t.output(BUILDERS.get(key, _fallback)(t))
    _layout(tree)
    _viewport(mat, key)
    low, high = ROUGHNESS.get(key, FALLBACK_ROUGHNESS)
    mat[TAG_UNIT], mat[TAG_KEY], mat[TAG_VERSION] = UNIT, key, VERSION
    mat["motion_space"] = SPACE
    mat["motion_roughness"] = [float(low), float(high)]
    mat.use_fake_user = True            # a library material survives until assigned


def _is_ours(mat, key):
    return mat.get(TAG_UNIT) == UNIT and mat.get(TAG_KEY) == key


def _existing(materials, key):
    named = materials.get(PREFIX + key)
    if named is not None and _is_ours(named, key):
        return named
    for mat in materials:
        if _is_ours(mat, key):
            return mat
    return None


def _keys(spec):
    keys = []
    for key in spec["materials"]:
        if not isinstance(key, str) or not key:
            raise ValueError("material keys must be non-empty strings, got %r" % (key,))
        if key not in keys:
            keys.append(key)
    return keys


def make_materials(bpy, spec):
    """Return {key: bpy.types.Material} for spec["materials"], creating only what is missing."""
    keys = _keys(spec)
    seed = int(spec.get("seed", 0))
    result = {}
    for key in keys:
        mat = _existing(bpy.data.materials, key)
        if mat is None:
            if key not in BUILDERS:
                print("[07-materials] no recipe for %r: neutral grey fallback" % key)
            mat = bpy.data.materials.new(PREFIX + key)
            _build(mat, key, seed)
        elif mat.get(TAG_VERSION) != VERSION and getattr(mat, "library", None) is None:
            _build(mat, key, seed)      # an older library version: rebuild in place
        result[key] = mat
    return result
