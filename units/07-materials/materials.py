"""Procedural Cycles material library for Motion unit 07.

make_materials(bpy, spec) returns {key: bpy.types.Material} for every key of
spec["materials"]. A repeated call returns the materials created before.

* Built-in shader nodes only: no images, node groups, scripts or file paths.
* Texture space is the world position in meters (Geometry > Position). A
  pattern depends on the surface position and face orientation only, so it is
  identical in every stage, for any object scale and however a surface is
  split into objects. Boards and veneer panels of unit 05 also carry stable
  per-part attributes (05_element, 05_rand, metre UVMap); when present they
  give every part its own region of the pattern instead of a painted layout.
* No texture reads the camera or the frame number. Detail that projects to less
  than about two pixels of the 960 px screening raster wherever the film shows a
  surface in motion (6 mm rings, pores, weave, sand, small holes, the finest
  noise octaves) is left out once, by its metric size: it could only ripple.
  Coarser octaves keep the amplitude they had with the fine ones present.
* The island vein is drawn in a fold of world space around the real top/end
  edge of the island: the same vein, width and angle on the top, the edge
  round and the end face.
* Glass is a thin, optically two-sided pane: one response per surface. Only a
  camera that touches the pane sees it fade (close-up crossing at 342-343);
  this visibility fade is the one place that reads the camera.
* Colours are written as sRGB 0..1 and converted to scene-linear values.
* Nothing outside the module's own materials is touched: no scene, world,
  lights, colour management, collections, images or bpy.ops.
"""
import math
import zlib
from collections import namedtuple

UNIT = "07"
PREFIX = "07_"
VERSION = 4                             # round 4: island vein over the edge, static band limit
SPACE = "world position, meters"
TAG_UNIT, TAG_KEY, TAG_VERSION = "motion_unit", "motion_key", "motion_version"
BSDF_NAME, OUTPUT_NAME = "07_bsdf", "07_output"
# Attributes written by unit 05 on its boards and panels (FACE domain): part id
# from 1, a stable random value and a metre UV map with a random offset per part.
PART_ID, PART_RAND, PART_UV = "05_element", "05_rand", "UVMap"
# Metres per metre of distance for one pixel of the 32 mm lens on the 960 px
# screening raster (36 mm sensor).
FILM_PIXEL = 36.0 / 32.0 / 960.0
# Distance in metres at which the film shows each textured surface while the camera
# moves (edge_motion.py, frames 1-432): back-wall veneer 7.4 m during the dolly, floor
# 5-7.5 m, sofa 5-6 m, concrete 5-9 m. The band limit is fixed per material from it.
RIPPLE_DISTANCE = {"concrete": 5.0, "oak": 7.3, "parquet": 6.0, "textile": 5.0}
RIPPLE_DEFAULT = 5.0
# Island vein, drawn in the fold coordinates around the top/end edge: angle to the
# edge in degrees (the same on both faces), meander amplitude (share of the spacing).
ISLAND_VEIN = (50.0, 0.06)
VEIN_GLOSS = -0.003                     # roughness change in the vein core: far below its colour change
# Book-matched veneer: fibre slope of a leaf in degrees, sign alternating with the
# leaf parity, plus a random share per leaf from 05_rand.
LEAF_SLOPE = (1.5, 1.0)


def _smoothstep(edge0, edge1, x):
    """Map Range SMOOTHSTEP on numbers."""
    t = min(max((x - edge0) / (edge1 - edge0), 0.0), 1.0)
    return t * t * (3.0 - 2.0 * t)


def _fbm_norm(detail, roughness):
    """Divisor that a normalised Noise Texture applies for this Detail (as Cycles does,
    a fractional Detail blends the last octave and its normalisation)."""
    whole, rmd = int(math.floor(detail)), detail - math.floor(detail)
    total = sum(roughness ** i for i in range(whole + 1))
    if rmd <= 0.0:
        return total
    amp = roughness ** (whole + 1)
    return 1.0 / ((1.0 - rmd) / total + rmd / (total + amp))


def _srgb(r, g, b):
    """sRGB-encoded 0..1 triplet -> scene-linear RGBA, as BSDF sockets expect."""
    def linear(c):
        return c / 12.92 if c <= 0.04045 else ((c + 0.055) / 1.055) ** 2.4
    return (linear(r), linear(g), linear(b), 1.0)


# Physical feature sizes in meters. A Mapping node turns world meters into
# texture units with Scale = 1 / size, and every texture keeps Scale = 1.
SIZES_M = {
    "concrete": {"layer": 1.2, "streak_across": 0.35, "streak_along": 2.4, "sand": 0.004,
                 "pore_cell": 0.03, "pore_r_min": 0.0006, "pore_r_max": 0.006,
                 "relief": 0.0015},
    "oak": {"ring_spacing": 0.006, "leaf_shift": 0.0071, "wobble_across": 0.09, "wobble_along": 1.6,
            "growth_across": 0.3, "growth_along": 3.0, "contrast_across": 0.012, "contrast_along": 0.5,
            "streak_across": 0.025, "streak_along": 0.9, "band_across": 0.06, "band_along": 1.2,
            "pore_across": 0.0007, "pore_along": 0.010, "relief": 0.0004},
    "parquet": {"board_width": 0.20, "board_length": 2.0, "joint": 0.0002, "bevel": 0.0015,
                "ring_spacing": 0.005, "wobble_across": 0.08, "wobble_along": 1.4,
                "growth_across": 0.25, "growth_along": 2.5, "contrast_across": 0.01, "contrast_along": 0.4,
                "streak_across": 0.03, "streak_along": 0.8, "band_across": 0.06, "band_along": 1.2,
                "pore_across": 0.0007, "pore_along": 0.010, "relief": 0.0008},
    "stone": {"cloud": 0.6, "fleck": 0.08, "thickness": 0.4, "vein_spacing": 1.1, "vein_turbulence": 0.9,
              "vein_mask": 2.0, "layer_spacing": 1.7, "layer_turbulence": 1.2, "layer_mask": 2.4,
              "sharp_spacing": 0.9, "sharp_turbulence": 0.5, "sharp_mask": 1.6,
              "isle_spacing": 2.6, "isle_turbulence": 1.0, "isle_mask": 2.0, "isle_width": 0.024, "relief": 0.0002},
    "aluminum": {"smudge": 0.18, "blast": 0.0015},
    "textile": {"thread": 0.0012, "heather": 0.005, "slub_along": 0.03,
                "slub_across": 0.002, "nub": 0.012, "wear": 0.3, "relief": 0.0005},
    "glass": {},
}

# Range of the main BSDF roughness. Every textured roughness ends in a clamped
# Map Range with exactly these limits; glass uses a constant inside its range.
ROUGHNESS = {
    "concrete": (0.80, 0.96),
    "oak": (0.30, 0.46),                 # satin wood: the glossiest of the three under one lamp
    "stone": (0.52, 0.66),               # matte honed stone
    "parquet": (0.42, 0.82),
    "aluminum": (0.34, 0.48),
    "textile": (0.84, 0.96),
    "glass": (0.0, 0.02),
}
FALLBACK_ROUGHNESS = (0.5, 0.5)
ISLAND = {"x": [-3.5, -0.9], "y": [3.0, 4.3], "top_z": 0.92}     # used when spec has no continuity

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
    "stone_layer": _srgb(0.79, 0.775, 0.745),
    "stone_sharp": _srgb(0.36, 0.35, 0.34),
    "aluminum": _srgb(0.915, 0.92, 0.925),          # metallic F0, anodised
    "yarn_a": _srgb(0.56, 0.52, 0.47),
    "yarn_b": _srgb(0.50, 0.465, 0.42),
    "sheen_tint": (1.0, 0.96, 0.9, 1.0),            # warm rim on cushion edges
    "glass_tint": (0.965, 0.978, 0.972, 1.0),       # linear transmittance of one pane
}
GLASS_IOR = 1.52
NEAR_FADE = (0.03, 0.45)                # view depth, m: a camera pane closer than this fades out

# Solid-view colour (linear RGBA), metallic, roughness. Cycles ignores these.
VIEWPORT = {
    "concrete": ((0.27, 0.265, 0.255, 1.0), 0.0, 0.88),
    "oak": ((0.46, 0.31, 0.16, 1.0), 0.0, 0.38),
    "stone": ((0.42, 0.40, 0.36, 1.0), 0.0, 0.59),
    "parquet": ((0.38, 0.24, 0.12, 1.0), 0.0, 0.5),
    "aluminum": ((0.82, 0.83, 0.84, 1.0), 1.0, 0.41),
    "textile": ((0.26, 0.22, 0.18, 1.0), 0.0, 0.9),
    "glass": ((0.90, 0.95, 0.95, 0.15), 0.0, 0.01),
}

_XYZ = namedtuple("_XYZ", "X Y Z")
_FOLD = {"ADD": lambda a, b: a + b, "SUBTRACT": lambda a, b: a - b, "MULTIPLY": lambda a, b: a * b,
         "MULTIPLY_ADD": lambda a, b, c: a * b + c, "MAXIMUM": max, "MINIMUM": min}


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

    def __init__(self, tree, seed, key, anchor=None):
        self.tree, self.nodes, self.links = tree, tree.nodes, tree.links
        self.seed, self.key, self.count, self.anchor = seed, key, 0, anchor
        self._geometry, self._attributes = None, {}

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

    def attribute(self, name, output="Fac"):
        """Mesh attribute by name (Cycles reads a missing one as 0). One node per name."""
        if name not in self._attributes:
            self._attributes[name] = self.node("ShaderNodeAttribute", "attribute " + name,
                                               attribute_type="GEOMETRY", attribute_name=name)
        return _out(self._attributes[name], output)

    def parts(self):
        """Unit 05 parts: id from 1 (0 without the attribute), random 0..1, presence flag."""
        element, rand = self.attribute(PART_ID), self.attribute(PART_RAND)
        return element, rand, self.math("GREATER_THAN", element, 0.5, label="05 parts present")

    def square(self, value):
        return self.math("MULTIPLY", value, value)

    def camera(self, output):
        """Camera Data: used by the glass near-fade only, never by a texture."""
        if "camera" not in self._attributes:
            self._attributes["camera"] = self.node("ShaderNodeCameraData", "distance to the camera")
        return _out(self._attributes["camera"], output)

    def pixel(self):
        """Metres of surface per pixel of the screening raster at the ripple distance."""
        return FILM_PIXEL * RIPPLE_DISTANCE.get(self.key, RIPPLE_DEFAULT)

    def keep(self, size, low=1.0, high=2.5, label=""):
        """Share of a detail of `size` m that stays, 0..1: all of it from `high` pixels at
        the material's ripple distance, none below `low`. A number gives a number; a
        socket (a size that varies per cell) gives a Map Range. Same in every frame."""
        if _is_socket(size):
            return self.map_range(self.math("MULTIPLY", size, 1.0 / self.pixel()), low, high, 0.0, 1.0,
                                  "SMOOTHSTEP", label=label)
        return _smoothstep(low, high, size / self.pixel())

    def octaves(self, size, detail):
        """Noise Detail that keeps the octaves of a `size` m noise which still read at the
        ripple distance: octave k has features size / 2**k and keeps keep() of itself."""
        kept, k = 0.0, 1
        while kept < detail:
            weight = min(self.keep(size / 2.0 ** k, 1.2, 3.0), detail - kept)
            if weight <= 1e-3:
                break
            kept += weight
            if weight < 1.0:            # a fractional Detail blends the last octave only
                break
            k += 1
        return round(kept, 3)

    def band_noise(self, vector, size, detail, roughness, distortion=0.0, label=""):
        """fBm Noise Texture without the octaves that fall below the ripple limit. The
        octaves it keeps have the amplitude they have with all `detail` octaves."""
        kept = self.octaves(size, detail)
        out = self.noise(vector, kept, roughness, distortion)
        ratio = _fbm_norm(kept, roughness) / _fbm_norm(detail, roughness)
        if abs(ratio - 1.0) < 1e-6:
            if label:
                out.node.label = label
            return out
        return self.math("MULTIPLY_ADD", out, ratio, 0.5 * (1.0 - ratio), label=label)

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

    def mapping(self, vector, size, label="", offset=None):
        """World meters -> texture units of one feature `size` (scalar or per axis)."""
        sizes = (size,) * 3 if isinstance(size, (int, float)) else tuple(size)
        label = label or "feature %s mm" % "x".join("%g" % round(s * 1000, 2) for s in sizes)
        node = self.node("ShaderNodeMapping", label, vector_type="POINT")
        self.feed(_in(node, "Vector"), vector)
        _assign(_in(node, "Location"), offset if offset is not None else self.offset())
        _assign(_in(node, "Scale"), tuple(1.0 / s for s in sizes))
        return _out(node, "Vector")

    def vmath(self, operation, a, b=None, c=None):
        node = self.node("ShaderNodeVectorMath", operation=operation)
        for index, value in enumerate((a, b, c)):
            if value is not None:
                self.feed(node.inputs[index], value)
        return _out(node, "Vector")

    def distance(self, a, b):
        node = self.node("ShaderNodeVectorMath", operation="DISTANCE")
        self.feed(node.inputs[0], a)
        self.feed(node.inputs[1], b)
        return _out(node, "Value")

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
        values = [v for v in (a, b, c) if v is not None]
        if operation in _FOLD and not any(_is_socket(v) for v in values):
            return _FOLD[operation](*values)        # a detail left out: no constant nodes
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
            tint = _find(node.inputs, "Sheen Tint") if len(sheen) > 2 else None
            if tint is not None and tint.type == "RGBA":        # a float factor before 4.0
                _assign(tint, sheen[2])
        return _out(node, "BSDF")

    def output(self, shader):
        node = self.node("ShaderNodeOutputMaterial", name=OUTPUT_NAME)
        _set_attr(node, "target", "ALL", optional=True)
        node.is_active_output = True
        self.links.new(shader, _in(node, "Surface"))
        return node


# ---------------------------------------------------------------------- recipes
def _concrete(t):
    """Cast concrete: one readable absorption layer and bug holes of a real size.

    The layer is a 1.2 m field plus streaks that run along the formwork panel
    (vertical on walls, along X on slabs). On unit 05 panels every panel also
    gets its own absorption level and its own part of the streak field from
    05_rand. Holes keep their metric size; a hole smaller than about one pixel
    at the ripple distance is left out, whatever the camera does. The 4 mm sand
    projects below a pixel everywhere in the film, so only its average stays.
    """
    s, p = SIZES_M["concrete"], t.position()
    axes = t.separate(p)
    flat = t.math("GREATER_THAN", t.math("ABSOLUTE", t.separate(t.true_normal()).Z), 0.7071)
    q = t.mix_vector(flat, p, t.combine(axes.Z, axes.Y, axes.X))
    element, rand, present = t.parts()
    level = t.math("MULTIPLY", present, t.math("MULTIPLY_ADD", rand, 2.0, -1.0), label="panel absorption")
    qp = t.vmath("MULTIPLY_ADD", t.combine(rand, rand, rand), (7.7, 3.3, 5.1), q)
    streak = t.noise(t.mapping(qp, (s["streak_across"], s["streak_across"], s["streak_along"])), 2.0, 0.5,
                     label="absorption along the panel")
    large = t.noise(t.mapping(p, s["layer"]), 3.0, 0.5, label="large absorption layer")
    # fBm values sit mostly in 0.35..0.65: the map range stretches that spread to 0..1.
    absorb = t.map_range(t.math("MULTIPLY_ADD", large, 1.1, t.math("MULTIPLY_ADD", streak, 0.3, t.math(
        "MULTIPLY_ADD", level, 0.12, 0.0))), 0.42, 0.98, 0.0, 1.0, label="absorption 0..1")
    base = t.rgb_mix(absorb, PALETTE["concrete_cool"], PALETTE["concrete_warm"])
    shade = t.map_range(absorb, 0.0, 1.0, 1.16, 0.82)
    sand_kept = t.keep(s["sand"])
    if sand_kept > 0.0:
        sand = t.noise(t.mapping(p, s["sand"]), 2.0, 0.6, label="sand")
        shade = t.math("MULTIPLY", shade, t.math("MULTIPLY_ADD", t.math("MULTIPLY_ADD", sand, 0.15, -0.075),
                                                 sand_kept, 1.0, label="sand"))
    else:
        t.offset()                      # the hole cells keep the place they had with sand

    # Bug holes: a Voronoi feature point inside a random radius, kept in a
    # random subset of cells. Clustered where the wall absorbed more, fewer on slabs.
    cell = s["pore_cell"]
    distance, color = t.voronoi(t.mapping(p, cell, "pore cells 30 mm"), label="bug holes")
    # The cell colour equals the jitter of its feature point, so on a flat wall it would
    # tie hole size to the wall position. A hash of that colour is random per cell only.
    rnd = t.separate(t.white_3d(color)[1])
    radius = t.math("MULTIPLY_ADD", t.math("POWER", rnd.Y, 2.0),
                    (s["pore_r_max"] - s["pore_r_min"]) / cell, s["pore_r_min"] / cell,
                    label="hole radius")
    up = t.math("MAXIMUM", t.separate(t.true_normal()).Z, 0.0)
    density = t.math("MULTIPLY", t.math("MULTIPLY_ADD", up, -0.65 * 0.4, 0.4),
                     t.map_range(large, 0.35, 0.65, 0.5, 1.5), label="holes per cell")
    gate = t.math("LESS_THAN", rnd.X, density)
    shape = t.map_range(distance, t.math("MULTIPLY", radius, 0.55), radius, 1.0, 0.0, "SMOOTHSTEP")
    seen = t.keep(t.math("MULTIPLY", radius, 2.0 * cell), 0.7, 1.8, label="hole visible")
    pore = t.math("MULTIPLY", t.math("MULTIPLY", shape, gate, label="hole shape"), seen, label="bug hole mask")
    depth = t.map_range(radius, s["pore_r_min"] / cell, s["pore_r_max"] / cell, 0.3, 1.0, label="hole depth")
    shade = t.math("MULTIPLY", shade, t.math("MULTIPLY_ADD", pore, -0.7, 1.0))
    color = t.scale_color(base, shade, "concrete colour")
    sig = t.math("MULTIPLY_ADD", absorb, 0.6, t.math("MULTIPLY_ADD", pore, 0.3, 0.2))
    rough = t.map_range(sig, 0.0, 1.0, *ROUGHNESS["concrete"], label="roughness")
    height = t.math("MULTIPLY_ADD", large, 0.12, t.math(
        "MULTIPLY_ADD", t.math("MULTIPLY", pore, depth), -1.0, 1.0))
    return t.principled(color, rough, t.bump(height, s["relief"]))


def _ring_average(palette, contrast=0.65):
    """Colour that distant rings blend to: the ramp average mixed with earlywood."""
    e, m, l = palette["early"], palette["mid"], palette["late"]
    ramp = [0.55 * (e[i] + m[i]) / 2 + 0.29 * (m[i] + l[i]) / 2 + 0.16 * l[i] for i in range(3)]
    return tuple((1 - contrast) * e[i] + contrast * ramp[i] for i in range(3)) + (1.0,)


def _grain(t, q, palette, s):
    """Straight oak grain, fibres along q.z, rings across q.x + q.y.

    Rings are the fractional part of a phase that grows across the fibres;
    a stretched noise bends them, a coarser one gives the figure streaks and
    bands, a fine one gives open pores that sit mostly in the earlywood. Each
    part is kept, weakened or left out by the size it has on the screening
    raster at the ripple distance: in this film the 6 mm rings and the pores
    project below one pixel wherever wood is seen in motion, so they could only
    ripple and only their average tone stays. The figure loses its octaves
    below about two pixels and keeps the amplitude of the others.
    """
    rings_kept = t.keep(s["ring_spacing"], 1.2, 3.0)
    color, late = _ring_average(palette), 0.0
    if rings_kept > 0.0:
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
        color = t.rgb_mix(rings_kept, color, t.rgb_mix(contrast, palette["early"], rings), label="rings")
        late = t.math("MULTIPLY", t.map_range(ring, 0.6, 0.9, 0.0, 1.0, "SMOOTHSTEP"), rings_kept,
                      label="latewood")
    else:
        for _ in range(3):          # wobble, growth, contrast: the figure keeps its place
            t.offset()
    streak = t.band_noise(t.mapping(q, (s["streak_across"], s["streak_across"], s["streak_along"])),
                          s["streak_across"], 3.0, 0.6, label="figure streaks")
    band = t.band_noise(t.mapping(q, (s["band_across"], s["band_across"], s["band_along"])),
                        s["band_across"], 2.0, 0.5, label="figure bands")
    shade = t.math("MULTIPLY", t.map_range(streak, 0.3, 0.7, 0.78, 1.18), t.map_range(band, 0.3, 0.7, 0.92, 1.08))
    pores_kept, pore = t.keep(2.0 * s["pore_across"]), 0.0
    if pores_kept > 0.0:
        pores = t.noise(t.mapping(q, (s["pore_across"], s["pore_across"], s["pore_along"])),
                        1.0, 0.5, label="open pores")
        pore = t.math("MULTIPLY", t.math("MULTIPLY", t.map_range(pores, 0.6, 0.7, 0.0, 1.0),
                                         t.math("MULTIPLY_ADD", late, -0.75, 1.0)), pores_kept, label="pore mask")
        shade = t.math("MULTIPLY", shade, t.math("MULTIPLY_ADD", pore, -0.4, 1.0))
    return t.scale_color(color, shade, "wood colour"), late, pore, streak


def _oak(t):
    """Oak veneer. Fibres run vertically on walls and along X on flat faces.

    On unit 05 panels (05_element present) every leaf gets a sequence shift of
    the cut and every second leaf is mirrored, so the figure breaks at each
    joint and alternates calmly like book-matched veneer. The fibres of a leaf
    also slope by LEAF_SLOPE, mirrored with the leaf, so neighbouring panels keep
    their own fibre direction once the sub-pixel rings are gone. Without the
    attribute the field stays continuous (round 1 behaviour).
    """
    s, p = SIZES_M["oak"], t.position()
    axes, normal = t.separate(p), t.separate(t.true_normal())
    flat = t.math("GREATER_THAN", t.math("ABSOLUTE", normal.Z), 0.7071, label="flat face")
    q = t.mix_vector(flat, p, t.combine(axes.Z, axes.Y, axes.X))
    element, rand, present = t.parts()
    parity = t.math("MULTIPLY_ADD", t.math("FLOOR", t.math("MULTIPLY", element, 0.5)), -2.0, element)
    mirror = t.math("MULTIPLY_ADD", parity, -2.0, 1.0, label="leaf mirror +1/-1")
    qa = t.separate(q)
    # Fibre slope on the panel face: the across coordinate (along the wall, from the
    # true normal) shifts with height. Added after the mirror, it leans the other way
    # on every second leaf. Flat faces and parts without 05 attributes stay straight.
    lean0, lean1 = (math.tan(math.radians(a)) for a in LEAF_SLOPE)
    slope = t.math("MULTIPLY", t.math("MULTIPLY_ADD", rand, lean1, lean0 - 0.5 * lean1),
                   t.math("MULTIPLY", present, t.math("SUBTRACT", 1.0, flat)), label="leaf fibre slope")
    rise = t.math("MULTIPLY", slope, qa.Z)
    q = t.combine(t.math("SUBTRACT", t.math("MULTIPLY_ADD", qa.X, mirror, t.math("MULTIPLY", element, s["leaf_shift"])),
                         t.math("MULTIPLY", rise, normal.Y)),
                  t.math("MULTIPLY_ADD", rise, normal.X, t.math("MULTIPLY", qa.Y, mirror)), qa.Z)
    color, late, pore, streak = _grain(t, q, PALETTE["oak"], s)
    # Mirrored leaves catch the light differently: every second leaf 3.5 % darker
    # and a touch rougher, plus a small random tone per leaf.
    tone = t.math("MULTIPLY_ADD", parity, -0.035, t.math(
        "MULTIPLY_ADD", t.math("MULTIPLY_ADD", present, -0.5, rand), 0.04, 1.0), label="leaf tone")
    color = t.scale_color(color, tone, "veneer colour")
    sig = t.math("MULTIPLY_ADD", parity, 0.25, 0.35)
    if _is_socket(late):
        sig = t.math("MULTIPLY_ADD", late, -0.2, sig)
    if _is_socket(pore):
        sig = t.math("MULTIPLY_ADD", pore, 0.55, sig)
    rough = t.map_range(sig, 0.0, 1.0, *ROUGHNESS["oak"], label="roughness")
    # Rings (6 mm) and pores (0.7 mm) shape colour and roughness only where they are
    # kept, and leave a trace in the normal; the 25 mm figure streaks carry a gentle
    # undulation that a grazing light can pick up.
    height = t.math("MULTIPLY", streak, 0.6)
    if _is_socket(late):
        height = t.math("MULTIPLY_ADD", late, 0.06, height)
    if _is_socket(pore):
        height = t.math("MULTIPLY_ADD", pore, -0.08, height)
    return t.principled(color, rough, t.bump(height, s["relief"]))


def _parquet(t):
    """Oak boards with fibres along Y.

    On unit 05 boards (05_element present) the physical layout is used as is:
    no painted joints, one tone and one region of the log per board taken from
    05_rand and the metre UVMap (V runs along the board). On bare geometry the
    material draws its own boards: 0.20 m wide, 2.0 m long, joints at x = k * 0.20 m.
    """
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
    face = t.math("MAXIMUM", face, t.math("MULTIPLY_ADD", flat, -1.0, 1.0))
    element, rand, present = t.parts()
    face = t.math("MAXIMUM", face, present, label="board face")      # physical boards: no painted grid
    value, offset = t.white_3d(t.combine(row, col, 0.0))
    q_own = t.vmath("MULTIPLY_ADD", offset, (37.0, 41.0, 43.0), t.combine(axes.X, axes.Z, axes.Y))
    uv = t.separate(t.attribute(PART_UV, "Vector"))
    q_part = t.combine(uv.X, t.math("MULTIPLY", rand, 13.7), uv.Y)
    q = t.mix_vector(present, q_own, q_part)
    color, late, pore, _ = _grain(t, q, PALETTE["parquet"], s)
    warm_own = t.separate(offset).X
    warm = t.math("MULTIPLY_ADD", present, t.math("SUBTRACT", t.math("FRACT", t.math("MULTIPLY", rand, 7.31)),
                                                  warm_own), warm_own)
    color = t.rgb_mix(warm, color, PALETTE["board_warm"], "MULTIPLY")
    tone = t.math("MULTIPLY_ADD", present, t.math("SUBTRACT", rand, value), value)
    shade = t.math("MULTIPLY", t.map_range(tone, 0.0, 1.0, 0.82, 1.10, label="board tone"),
                   t.math("MULTIPLY_ADD", face, 0.65, 0.35))
    color = t.scale_color(color, shade, "board colour")
    sig = t.math("MULTIPLY_ADD", face, -0.75, t.math("MULTIPLY_ADD", pore, 0.25,
                                                     t.math("MULTIPLY_ADD", late, -0.1, 0.95)))
    rough = t.map_range(sig, 0.0, 1.0, *ROUGHNESS["parquet"], label="roughness")
    height = t.math("MULTIPLY_ADD", pore, -0.03, face) if _is_socket(pore) else face
    return t.principled(color, rough, t.bump(height, s["relief"]), coat=(0.25, 0.30))


def _vein_family(t, p, s, prefix, direction, amplitude, width, mask_range, halo, label, edge=0.0, anchor=None,
                 detail=3.0, boost=None, suppress=None, thickness=None, gate=None):
    """Warped parallel veins: a phase grows along `direction` (spacing in meters),
    turbulence bends it, lines sit where the phase crosses an integer, a coarse
    mask lets each vein fade in and out. `width` is a fraction of the spacing,
    `edge` the flat share of the profile (0 soft, 0.75 crisp)."""
    norm = math.sqrt(sum(c * c for c in direction))
    unit = tuple(c / norm for c in direction)
    offset = t.offset()
    bend = t.noise(t.mapping(p, s[prefix + "_turbulence"], offset=offset), detail, 0.55, 0.2)
    if anchor:
        # Same field read at the anchor: subtracting it puts phase 0, a vein, there.
        bend = t.math("SUBTRACT", bend, t.noise(t.mapping(anchor, s[prefix + "_turbulence"], "anchor",
                                                            offset=offset), detail, 0.55, 0.2))
        along = t.dot(t.vmath("SUBTRACT", p, anchor), unit)
    else:
        along = t.dot(p, unit)
    phase = t.math("MULTIPLY_ADD", bend, 2.0 * amplitude, t.math("MULTIPLY", along, 1.0 / s[prefix + "_spacing"]))
    gap = t.math("ABSOLUTE", t.math("SUBTRACT", t.math("FRACT", t.math("ADD", phase, 0.5)), 0.5))
    if thickness is None:
        thickness = t.noise(t.mapping(p, s["thickness"]), 1.0, 0.5, label="vein thickness")
    w = t.math("MULTIPLY_ADD", thickness, 1.3 * width, 0.35 * width)
    mask = t.map_range(t.noise(t.mapping(p, s[prefix + "_mask"]), 1.0, 0.5),
                       mask_range[0], mask_range[1], 0.0, 1.0, "SMOOTHSTEP")
    if boost is not None:
        mask = t.math("MAXIMUM", mask, boost)
    if suppress is not None:
        mask = t.math("MULTIPLY", mask, t.math("SUBTRACT", 1.0, suppress))
    if gate is not None:
        mask = t.math("MULTIPLY", mask, gate)
    inner = t.math("MULTIPLY", w, edge) if edge else 0.0
    line = t.math("MULTIPLY", t.map_range(gap, inner, w, 1.0, 0.0, "SMOOTHSTEP"), mask, label=label)
    if not halo:
        return line, None, gap
    glow = t.math("MULTIPLY", t.map_range(gap, 0.0, t.math("MULTIPLY", w, halo), 1.0, 0.0, "SMOOTHSTEP"),
                  mask, label=label + " halo")
    return line, glow, gap


def _stone(t):
    """Matte honed stone: soft clouds, rare long light veins with halos, broad light
    layers along the same bedding and a rarer crisp dark vein, all 3D in world space.

    On the island one calm vein with a soft halo runs over the top and down the end
    face. It is drawn in fold coordinates around the real top/end edge (corner line
    from spec.continuity.island): distance from the edge on either face, measured
    in metres in world space, and position along the edge. So the line, its 20 mm
    width, its 50 degree angle to the edge and its slow meander are the same on the
    top, over the 4 mm edge round and on the end face, as on a slab folded over the
    edge. The other veins step back near it, and it changes roughness far less than
    colour (VEIN_GLOSS), so a reflection does not draw it as a glossy stripe.
    """
    s, p = SIZES_M["stone"], t.position()
    cloud = t.noise(t.mapping(p, s["cloud"]), 5.0, 0.55, 0.4, label="clouds")
    fleck = t.noise(t.mapping(p, s["fleck"]), 3.0, 0.5, label="flecks")
    base = t.ramp(cloud, [(0.30, PALETTE["stone_dark"]), (0.50, PALETTE["stone_base"]),
                          (0.68, PALETTE["stone_light"])], label="stone body")
    base = t.scale_color(base, t.map_range(fleck, 0.3, 0.7, 0.96, 1.03))
    near = None
    thick = t.noise(t.mapping(p, s["thickness"]), 1.0, 0.5, label="vein thickness")
    if t.anchor:
        near = t.map_range(t.distance(p, t.anchor), 2.0, 1.3, 0.0, 1.0, "SMOOTHSTEP", label="near the island vein")
    layer, _, _ = _vein_family(t, p, s, "layer", (0.55, 0.3, 0.78), 0.6, 0.03, (0.45, 0.6), None, "broad layer",
                               thickness=thick)
    vein, halo, _ = _vein_family(t, p, s, "vein", (0.55, 0.3, 0.78), 1.0, 0.006, (0.42, 0.58), 10.0, "vein",
                                 detail=1.5, suppress=near, thickness=thick)
    if t.anchor:
        ax, ay, az = t.anchor
        axes = t.separate(p)
        fold = t.math("ADD", t.math("SUBTRACT", ax, axes.X), t.math("SUBTRACT", az, axes.Z),
                      label="distance from the island edge")
        unfolded = t.combine(fold, t.math("SUBTRACT", axes.Y, ay), 0.0)
        angle, meander = math.radians(ISLAND_VEIN[0]), ISLAND_VEIN[1]
        isle, glow, _ = _vein_family(t, unfolded, s, "isle", (math.cos(angle), -math.sin(angle), 0.0), meander,
                                     s["isle_width"] / s["isle_spacing"], (0.9, 1.0), 5.0, "island vein",
                                     anchor=(0.0, 0.0, 0.0), detail=1.5, boost=near, thickness=0.5)
        t.offset()                      # round 3 branches (bend and mask): gone, the
        t.offset()                      # sharp veins keep the place they had
        vein = t.math("MAXIMUM", vein, isle, label="veins")
        halo = t.math("MAXIMUM", halo, t.math("MULTIPLY", glow, 1.3))
    sharp, _, _ = _vein_family(t, p, s, "sharp", (0.8, 0.25, -0.55), 0.3, 0.004, (0.58, 0.68), None,
                               "sharp vein", edge=0.75, detail=1.5, thickness=thick, suppress=near)
    color = t.rgb_mix(t.math("MULTIPLY", layer, 0.55), base, PALETTE["stone_layer"])
    color = t.rgb_mix(t.math("MULTIPLY", halo, 0.35), color, PALETTE["stone_vein"])
    color = t.rgb_mix(vein, color, PALETTE["stone_vein"])
    color = t.rgb_mix(t.math("MULTIPLY", sharp, 0.8), color, PALETTE["stone_sharp"], label="stone colour")
    low, high = ROUGHNESS["stone"]
    sig = t.math("MULTIPLY_ADD", fleck, 0.5, t.math("MULTIPLY_ADD", vein, VEIN_GLOSS / (high - low), 0.25))
    rough = t.map_range(sig, 0.0, 1.0, low, high, label="roughness")
    height = t.math("MULTIPLY_ADD", sharp, -0.15, t.math("MULTIPLY_ADD", fleck, 0.1, 0.9))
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
    """Woven upholstery read through a soft warm sheen on cushion edges.

    The 1.2 mm weave, 5 mm heather and 2 mm slubs project below one pixel
    wherever the film shows the sofa (5-6 m away: about 6 mm per pixel at 960),
    so only their average stays in colour and roughness, at every camera
    position. The normal carries a 12 mm nubby relief that stays smooth at
    distance instead of turning into sand.
    """
    s, p = SIZES_M["textile"], t.position()
    weave_kept, heather_kept, slub_kept = t.keep(s["thread"]), t.keep(s["heather"]), t.keep(s["slub_across"])
    weave, heather_mix, slub = 0.5, 0.5, 0.0
    if weave_kept > 0.0:
        k = 2.0 * math.pi / s["thread"]
        waves = [t.math("SINE", t.math("MULTIPLY", axis, k * f)) for axis, f in zip(t.separate(p), (1.0, 1.09, 0.93))]
        weave = t.math("MULTIPLY_ADD", t.math("ADD", t.math("ADD", waves[0], waves[1]), waves[2]),
                       weave_kept / 6.0, 0.5, label="weave 0..1")
    if heather_kept > 0.0:
        heather = t.noise(t.mapping(p, s["heather"]), 2.0, 0.6, label="heathered yarn")
        heather_mix = t.math("MULTIPLY_ADD", t.math("SUBTRACT", t.map_range(heather, 0.3, 0.7, 0.0, 1.0), 0.5),
                             heather_kept, 0.5, label="heather")
    else:
        t.offset()                      # nub and wear keep the place they had
    if slub_kept > 0.0:
        slub = t.math("MULTIPLY", t.map_range(t.noise(t.mapping(p, (s["slub_along"], s["slub_across"],
                                                                       s["slub_across"])), 1.0, 0.5),
                                              0.64, 0.74, 0.0, 1.0), slub_kept, label="slubs")
    else:
        t.offset()
    nub = t.noise(t.mapping(p, s["nub"]), 2.0, 0.45, label="nubby relief")
    wear = t.noise(t.mapping(p, s["wear"]), 3.0, 0.55, label="pile wear")
    if _is_socket(heather_mix):
        color = t.rgb_mix(heather_mix, PALETTE["yarn_a"], PALETTE["yarn_b"])
    else:
        color = tuple((1.0 - heather_mix) * a + heather_mix * b
                      for a, b in zip(PALETTE["yarn_a"][:3], PALETTE["yarn_b"][:3])) + (1.0,)
    shade = t.map_range(wear, 0.3, 0.7, 0.95, 1.04)
    if _is_socket(slub):
        shade = t.math("MULTIPLY", shade, t.math("MULTIPLY_ADD", slub, 0.07, 1.0))
    if _is_socket(weave):               # left out, the weave averages to a factor of 1
        shade = t.math("MULTIPLY", shade, t.math("MULTIPLY_ADD", weave, 0.04, 0.98))
    shade = t.math("MULTIPLY", shade, t.map_range(nub, 0.3, 0.7, 0.97, 1.02))
    color = t.scale_color(color, shade, "fabric colour")
    sig = t.math("MULTIPLY_ADD", wear, 0.6, t.math("MULTIPLY", weave, 0.4))
    rough = t.map_range(sig, 0.2, 0.8, *ROUGHNESS["textile"], label="roughness")
    return t.principled(color, rough, t.bump(nub, s["relief"]), sheen=(1.0, 0.35, PALETTE["sheen_tint"]))


def _glass(t):
    """Thin architectural pane, optically two-sided: one response per surface.

    One surface stands for one pane (two interfaces, incoherent), so unit 02
    places one plane per pane and nothing refracts or darkens the interior.
    Reflectance is the exact unpolarised Fresnel term of air-glass-air on
    |cos| from Layer Weight > Facing, identical for front and back faces (no
    total internal reflection). The mirror lobe answers camera and glossy rays
    only: shadow and diffuse rays see the same transmission (1 - r) * tint and
    no reflection, so the panes cast no caustic glints into the room. A camera
    closer than NEAR_FADE[1] sees the pane fade out smoothly (close-up crossing).
    """
    n = GLASS_IOR
    facing = t.node("ShaderNodeLayerWeight", "1 - |cos|")
    _assign(_in(facing, "Blend"), 0.5)
    c = t.math("SUBTRACT", 1.0, _out(facing, "Facing"), label="|cos| on both sides")
    ct = t.math("SQRT", t.math("MULTIPLY_ADD", t.square(c), 1.0 / (n * n), 1.0 - 1.0 / (n * n)),
                label="cos inside glass")

    def pane(a, b):
        r = t.square(t.math("DIVIDE", a, b))
        return t.math("DIVIDE", t.math("MULTIPLY", r, 2.0), t.math("ADD", r, 1.0))

    s_pol = pane(t.math("MULTIPLY_ADD", ct, -n, c), t.math("MULTIPLY_ADD", ct, n, c))
    p_pol = pane(t.math("SUBTRACT", t.math("MULTIPLY", c, n), ct), t.math("MULTIPLY_ADD", c, n, ct))
    r = t.math("MULTIPLY", t.math("ADD", s_pol, p_pol), 0.5, label="pane reflectance (Fresnel, 2 interfaces)")
    path = t.node("ShaderNodeLightPath", "ray type")
    seen = t.math("MAXIMUM", _out(path, "Is Camera Ray"), _out(path, "Is Glossy Ray"), label="camera or glossy ray")
    # Close-up crossing (frames 336-342): for camera rays only, the pane fades out
    # between 0.45 m and 0.03 m of view depth, so passing through it is not a step.
    # Shadow, diffuse and glossy rays (the ornament -> window -> city path) keep it.
    near = t.map_range(t.camera("View Z Depth"), NEAR_FADE[0], NEAR_FADE[1], 0.0, 1.0, "SMOOTHSTEP",
                       label="pane presence for a close eye")
    fade = t.math("MULTIPLY_ADD", _out(path, "Is Camera Ray"), t.math("SUBTRACT", near, 1.0), 1.0,
                  label="1, or the fade for camera rays")
    clear = t.node("ShaderNodeBsdfTransparent", "transmission")
    t.feed(_in(clear, "Color"), t.rgb_mix(fade, (1.0, 1.0, 1.0, 1.0),
                                          t.scale_color(PALETTE["glass_tint"], t.math("SUBTRACT", 1.0, r))))
    mirror = t.node("ShaderNodeBsdfGlossy", "reflection", name=BSDF_NAME, distribution="GGX")
    t.feed(_in(mirror, "Color"), t.math("MULTIPLY", t.math("MULTIPLY", r, seen), fade))
    _assign(_in(mirror, "Roughness"), 0.01)
    both = t.node("ShaderNodeAddShader", "thin pane")
    t.feed(both.inputs[0], _out(clear, "BSDF"))
    t.feed(both.inputs[1], _out(mirror, "BSDF"))
    return _out(both, "Shader")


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


def _build(mat, key, seed, anchor=None):
    tree = _node_tree(mat)
    tree.nodes.clear()
    t = _Tree(tree, seed, key, anchor)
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


def _vein_anchor(spec):
    """Point on the edge between the island top and its camera-side end face,
    0.45 m behind the front. The island vein passes through it: diagonally over
    the top and steeply down the end face. Values come from spec.continuity.island;
    older specs without that block fall back to the task 06 layout."""
    island = dict(ISLAND, **spec.get("continuity", {}).get("island", {}))
    return (float(island["x"][1]), float(island["y"][0]) + 0.45, float(island["top_z"]))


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
    anchor = _vein_anchor(spec)
    result = {}
    for key in keys:
        mat = _existing(bpy.data.materials, key)
        if mat is None:
            if key not in BUILDERS:
                print("[07-materials] no recipe for %r: neutral grey fallback" % key)
            mat = bpy.data.materials.new(PREFIX + key)
            _build(mat, key, seed, anchor)
        elif mat.get(TAG_VERSION) != VERSION and getattr(mat, "library", None) is None:
            _build(mat, key, seed, anchor)      # an older library version: rebuild in place
        result[key] = mat
    return result
