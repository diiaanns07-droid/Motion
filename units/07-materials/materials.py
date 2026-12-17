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
* Coordinate rules (round 5), the same for every object:
  - separate objects share one space: pieces cut from one stone block (wall
    slabs, island top, waterfall end, their edge bands) show one volume, with
    no restart at a joint, an edge or an object boundary;
  - rotation: an object's own rotation never turns its pattern. The stone
    block is placed once, by the cut frame (STONE_CUT, one Mapping node
    "stone cut frame"); veneer fibres follow the face (vertical on walls, along
    X on flat faces) and the leaf order of unit 05;
  - unapplied scale: never stretches a pattern. Positions are world metres, so
    a scaled object shows more or less of the block at its true size.
  Stone and wood that move would swim through the pattern: not used in this film.
* No texture reads the camera position or the frame number. In the two hero
  materials, detail below about two pixels at the far frames (crystals, grain,
  thin veins, fine bedding and figure octaves) is band limited by its metric
  size against one pixel footprint: the value node "filter: m per pixel"
  (RIPPLE_DISTANCE x FILM_PIXEL) grown by 1 / |cos| of the incidence (Layer
  Weight, at most GRAZE_CAP), as a pixel spreads over a face seen edge-on. A
  thin vein widens to the footprint and keeps its area, a crystal or an octave
  below it leaves only its mean; the pattern itself never moves. No temporal
  noise, no dither, no transparency; that one node sharpens or softens the
  whole material (half of it for a 1920 px master).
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
VERSION = 5                             # round 5: one stone volume, book-matched veneer sequence
SPACE = "world position, meters"
TAG_UNIT, TAG_KEY, TAG_VERSION = "motion_unit", "motion_key", "motion_version"
BSDF_NAME, OUTPUT_NAME = "07_bsdf", "07_output"
# Attributes written by unit 05 on its boards and panels (FACE domain): part id
# from 1, a stable random value and a metre UV map with a random offset per part.
PART_ID, PART_RAND, PART_UV = "05_element", "05_rand", "UVMap"
# Optional veneer leaf frame (round 5 proposal, nobody writes it yet): a vector
# attribute (u, v, w) = metres across the fibres from the leaf's left joint, metres
# along the fibres, leaf width. w > 0 turns on the exact book match about every
# joint; without it (Cycles reads 0) the leaves keep their order, lean and sheen.
LEAF_FRAME = "07_leaf"
# Metres per metre of distance for one pixel of the 32 mm lens on the 960 px
# screening raster (36 mm sensor).
FILM_PIXEL = 36.0 / 32.0 / 960.0
# Distance in metres at which the film shows each textured surface while the camera
# moves (edge_motion.py, frames 1-432): back-wall veneer 7.4 m during the dolly, floor
# 5-7.5 m, sofa 5-6 m, concrete 5-9 m, island stone 4.8-5.5 m. The band limit is fixed
# per material from it: baked for the others, one "filter: m per pixel" value node
# (FILTER_DISTANCE x FILM_PIXEL) in the two hero materials, stone and oak veneer.
RIPPLE_DISTANCE = {"concrete": 5.0, "oak": 7.3, "parquet": 6.0, "textile": 5.0, "stone": 5.0}
RIPPLE_DEFAULT = 5.0
FILTERED = ("stone", "oak")             # hero materials with the filter value node
# The footprint grows as 1 / |cos| of the incidence up to this factor: the island top is
# seen from the facade 5-7 degrees above its plane (cos 0.08-0.12) during the dolly.
GRAZE_CAP = 10.0
VEIN_GLOSS = -0.0015                    # roughness change in a vein core: far below its colour change

# Stone cut system: one rigid frame (no scale) for every stone surface. World metres
# P become block coordinates c = R^T (P - origin); the bedding lies in the block XY
# plane, strike is its horizontal direction, dip its tilt from horizontal. Moving or
# turning the whole block is this one entry, one Mapping node in the tree.
STONE_CUT = {"origin": (0.0, 0.0, 0.0), "strike_deg": 24.0, "dip_deg": 62.0}
# Vein families: sub-parallel sheets of one orientation (sheet normal in block
# coordinates) at irregular spacing (1D Voronoi along the normal, a share of the
# cells holds a vein), each with its own metric thickness range (thin ones are more
# common), meander (warp amplitude, warp scale, m) and break-up mask (scale m, share
# of the sheet area left): the vein tapers before it breaks.
VEIN_FAMILIES = (
    # label, sheet normal, spacing m, thickness m, share, warp (m, m), break-up (m, share)
    ("main vein", (0.62, 0.18, 0.76), 0.95, (0.0025, 0.0080), 0.75, (0.13, 0.80), (1.6, 0.72)),
    ("secondary vein", (-0.70, 0.52, 0.49), 0.40, (0.0010, 0.0030), 0.55, (0.050, 0.32), (0.60, 0.60)),
    ("hairline", (0.12, -0.62, 0.78), 0.17, (0.0004, 0.0012), 0.60, (0.022, 0.13), (0.22, 0.50)),
)
# The island keeps one calm vein over its top/end edge (round 4 direction): a sheet of
# the same volume through the edge point, normal (cos a, sin a, cos a) in world space
# so its trace meets the edge at the same angle a on the top and on the end face.
ISLAND_VEIN = {"angle_deg": 50.0, "core": 0.020, "halo": 5.0, "warp": (0.04, 1.0), "reach": (1.3, 2.0),
               "behind_front": 0.45}       # m along the edge from the island front to the crossing point
# Book-matched veneer from one flitch: visible fibre lean of a leaf (degrees, its sign
# flips with every leaf), slice thickness (the next leaf is the next slice), the loose
# side of every second leaf takes the finish a touch darker, and the specular lobe is
# directional: anisotropic across the fibres, with its own fibre-aligned roughness.
VENEER = {"lean_deg": 2.0, "slice": 0.0006, "loose_side": 0.015, "anisotropic": 0.55}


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
    # Veneer: 6 mm rings and 0.7 mm pores stay below the filter in this film (only their
    # average tone is used); the figure, its bands and the fibre gloss streaks remain.
    "oak": {"leaf_shift": 0.0071, "streak_across": 0.025, "streak_along": 0.9, "band_across": 0.06,
            "band_along": 1.2, "gloss_across": 0.03, "gloss_along": 0.6, "relief": 0.0004},
    "parquet": {"board_width": 0.20, "board_length": 2.0, "joint": 0.0002, "bevel": 0.0015,
                "ring_spacing": 0.005, "wobble_across": 0.08, "wobble_along": 1.4,
                "growth_across": 0.25, "growth_along": 2.5, "contrast_across": 0.01, "contrast_along": 0.4,
                "streak_across": 0.03, "streak_along": 0.8, "band_across": 0.06, "band_along": 1.2,
                "pore_across": 0.0007, "pore_along": 0.010, "relief": 0.0008},
    # Stone body, bedding and crystals; the vein families add their warp and break-up
    # scales from VEIN_FAMILIES and ISLAND_VEIN below (each size is written once).
    "stone": {"cloud": 0.6, "grain": 0.012, "crystal": 0.0025, "bed_along": 1.0, "bed_across": 0.10,
              "relief": 0.0002},
    "aluminum": {"smudge": 0.18, "blast": 0.0015},
    "textile": {"thread": 0.0012, "heather": 0.005, "slub_along": 0.03,
                "slub_across": 0.002, "nub": 0.012, "wear": 0.3, "relief": 0.0005},
    "glass": {},
}
for _label, _normal, _spacing, _thick, _share, _warp, _breakup in VEIN_FAMILIES:
    SIZES_M["stone"][_label + " spacing"] = _spacing
    SIZES_M["stone"][_label + " warp"] = _warp[1]
    SIZES_M["stone"][_label + " break-up"] = _breakup[0]
SIZES_M["stone"]["island vein warp"] = ISLAND_VEIN["warp"][1]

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
FLAT_FACE = 0.7071                      # |normal z| above it: a horizontal face (fibres and streaks along X)
ISLAND = {"x": [-3.5, -0.9], "y": [3.0, 4.3], "top_z": 0.92}     # used when spec has no continuity

PALETTE = {
    "concrete_cool": _srgb(0.545, 0.553, 0.557),
    "concrete_warm": _srgb(0.580, 0.565, 0.540),
    "oak": {"early": _srgb(0.80, 0.68, 0.53), "mid": _srgb(0.78, 0.655, 0.505),
            "late": _srgb(0.69, 0.55, 0.40)},
    "parquet": {"early": _srgb(0.74, 0.60, 0.45), "mid": _srgb(0.72, 0.58, 0.43),
                "late": _srgb(0.63, 0.49, 0.35)},
    "board_warm": (1.0, 0.955, 0.91, 1.0),          # linear multiplier for warmer boards
    # Dark honed stone (round 5): warm charcoal body, a lighter bed now and then,
    # calcite veins in three weights and small light crystals.
    "stone_dark": _srgb(0.235, 0.225, 0.21),
    "stone_base": _srgb(0.30, 0.287, 0.268),
    "stone_light": _srgb(0.355, 0.34, 0.317),
    "stone_bed": _srgb(0.43, 0.41, 0.38),
    "stone_vein": _srgb(0.76, 0.74, 0.70),
    "stone_vein2": _srgb(0.58, 0.565, 0.535),
    "stone_hair": _srgb(0.50, 0.49, 0.465),
    "stone_crystal": _srgb(0.56, 0.545, 0.515),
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
    "stone": ((0.075, 0.068, 0.060, 1.0), 0.0, 0.59),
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

    # -- round 5: one filter value per hero material, read by every band limit
    def filter(self):
        """The node "filter: m per pixel": surface metres per pixel at the far frames.
        Every band limit of the material reads it, so this one value sharpens or
        softens the whole material (a 1920 px master: half of it)."""
        if "filter" not in self._attributes:
            node = self.node("ShaderNodeValue", "filter: m per pixel")
            _assign(node.outputs[0], self.pixel())
            self._attributes["filter"] = node.outputs[0]
        return self._attributes["filter"]

    def footprint(self):
        """Pixel footprint on the surface, m: the filter value grown by 1 / |cos| of the
        incidence (Layer Weight Facing = 1 - |cos|), at most GRAZE_CAP times. A face seen
        edge-on (the island top from the facade, cos 0.1) spreads one pixel over ten times
        its depth; the pattern stays where it is, only its sub-pixel part weakens."""
        if "footprint" not in self._attributes:
            facing = self.node("ShaderNodeLayerWeight", "incidence")
            _assign(_in(facing, "Blend"), 0.5)
            cos = self.math("MAXIMUM", self.math("SUBTRACT", 1.0, _out(facing, "Facing")), 1.0 / GRAZE_CAP,
                            label="|cos| of the incidence")
            self._attributes["footprint"] = self.math("DIVIDE", self.filter(), cos,
                                                      label="pixel footprint on the surface, m")
        return self._attributes["footprint"]

    def half_filter(self):
        """Half the pixel footprint in metres: the narrowest half width a line is drawn with."""
        if "half filter" not in self._attributes:
            self._attributes["half filter"] = self.math("MULTIPLY", self.footprint(), 0.5, label="half a pixel, m")
        return self._attributes["half filter"]

    def kept(self, size, low=1.0, high=2.5, label=""):
        """Share 0..1 of a detail of `size` m that stays: all of it from `high` pixels of
        the footprint, none below `low` (a reversed Map Range on the footprint)."""
        return self.map_range(self.footprint(), size / low, size / high, 0.0, 1.0, "SMOOTHSTEP", label=label)

    def log_filter(self):
        if "log filter" not in self._attributes:
            self._attributes["log filter"] = self.math("LOGARITHM", self.footprint(), 2.0, label="log2 footprint")
        return self._attributes["log filter"]

    def figure_noise(self, vector, size, detail, roughness, label="", out_label=None):
        """fBm around 0.5 without the detail below the pixel footprint. Octaves: Detail =
        clamp(log2(size / 3) - log2(footprint), 0, detail), so an octave fades in between
        1.5 and 3 footprints (round 4: between 1.2 and 3). The base octave, which Detail
        never removes, fades with kept(size) between 2.5 and 1 footprint. Unnormalised
        octaves keep their amplitude when finer ones drop out (Blender 3.6 has no switch
        and renormalises the octaves it keeps)."""
        kept = self.math("MAXIMUM", self.math("MINIMUM", self.math(
            "SUBTRACT", math.log2(size / 3.0), self.log_filter()), float(detail)), 0.0, label=label + " octaves")
        node = self.node("ShaderNodeTexNoise", label, noise_dimensions="3D")
        _set_attr(node, "noise_type", "FBM", optional=True)
        raw = hasattr(node, "normalize")
        _set_attr(node, "normalize", False, optional=True)
        self.feed(_in(node, "Vector"), vector)
        for name, value in (("Scale", 1.0), ("Detail", kept), ("Roughness", roughness), ("Lacunarity", 2.0),
                            ("Distortion", 0.0)):
            sock = _find(node.inputs, name)
            if sock is not None:
                self.feed(sock, value)
        out = _out(node, "Fac")
        base = self.kept(size, label=label + " kept")
        if raw:                                     # signed sum of octaves: scale it, centre on 0.5
            return self.math("MULTIPLY_ADD", out, self.math("MULTIPLY", base, 0.5 / _fbm_norm(detail, roughness)),
                             0.5, label=out_label or label + " 0..1")
        return self.math("MULTIPLY_ADD", self.math("SUBTRACT", out, 0.5), base, 0.5, label=out_label or label + " 0..1")

    def cut_frame(self, origin, rotation):
        """Block coordinates of the stone, c = R^T (P - origin): one TEXTURE Mapping node
        with unit scale (rigid). Every stone texture reads its vector from here."""
        if "cut" not in self._attributes:
            node = self.node("ShaderNodeMapping", "stone cut frame", vector_type="TEXTURE")
            self.feed(_in(node, "Vector"), self.position())
            _assign(_in(node, "Location"), origin)
            _assign(_in(node, "Rotation"), rotation)
            _assign(_in(node, "Scale"), (1.0, 1.0, 1.0))
            self._attributes["cut"] = _out(node, "Vector")
        return self._attributes["cut"]

    def voronoi_1d(self, w, label=""):
        """F1 of jittered points on a line: distance to the nearest point and its cell colour."""
        node = self.node("ShaderNodeTexVoronoi", label, voronoi_dimensions="1D", feature="F1",
                         distance="EUCLIDEAN")
        _set_attr(node, "normalize", False, optional=True)
        self.feed(_in(node, "W"), w)
        _assign(_in(node, "Scale"), 1.0)
        _assign(_in(node, "Randomness"), 1.0)
        detail = _find(node.inputs, "Detail")
        if detail is not None:
            _assign(detail, 0.0)
        return _out(node, "Distance"), _out(node, "Color")

    def noise_vector(self, vector, detail=1.0, roughness=0.5, label=""):
        """Three decorrelated fBm channels (Noise Texture Color) for a domain warp."""
        node = self.node("ShaderNodeTexNoise", label, noise_dimensions="3D")
        _set_attr(node, "noise_type", "FBM", optional=True)
        _set_attr(node, "normalize", True, optional=True)
        self.feed(_in(node, "Vector"), vector)
        for name, value in (("Scale", 1.0), ("Detail", detail), ("Roughness", roughness), ("Lacunarity", 2.0),
                            ("Distortion", 0.0)):
            sock = _find(node.inputs, name)
            if sock is not None:
                _assign(sock, value)
        return _out(node, "Color")

    def cross(self, a, b):
        return self.vmath("CROSS_PRODUCT", a, b)

    def normalize(self, v):
        return self.vmath("NORMALIZE", v)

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

    def principled(self, base, roughness, normal=None, metallic=0.0, coat=None, sheen=None, anisotropic=None):
        node = self.node("ShaderNodeBsdfPrincipled", "main BSDF", name=BSDF_NAME)
        self.set_first(node, ("Base Color",), base)
        self.set_first(node, ("Metallic",), metallic)
        self.set_first(node, ("Roughness",), roughness)
        if normal is not None:
            self.set_first(node, ("Normal",), normal)
        if anisotropic:
            # Directional lobe: a positive amount stretches the highlight along the
            # tangent (Cycles: alpha_x = a / aspect along it, alpha_y = a * aspect).
            self.set_first(node, ("Anisotropic",), anisotropic[0])
            self.set_first(node, ("Tangent",), anisotropic[1])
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
    flat = t.math("GREATER_THAN", t.math("ABSOLUTE", t.separate(t.true_normal()).Z), FLAT_FACE)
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
    """Oak veneer from one flitch, book matched (round 5).

    Fibres run vertically on walls and along X on flat faces. On unit 05 panels
    (05_element) the leaves keep their order: each is the next slice of the same
    flitch and every second one is turned over, so the fibres open in pairs (the
    visible lean is +VENEER["lean_deg"] on one leaf, minus it on the next) and the
    directional lobe turns with them: Anisotropic across the fibres, tangent
    from the same lean. The difference between two leaves is moderate and
    physical: the turned leaf shows its loose side, which takes the finish 1.5 %
    darker, and its sheen answers the light from the other side. No random colour
    or roughness per leaf (round 4 made every second panel 3.5 % darker and 0.04
    rougher: under a spot four panels read as two repeated tiles).

    With the optional leaf frame (attribute 07_leaf = across, along, width in
    metres) the figure mirrors exactly about every joint and drifts by one slice
    per leaf; without it each leaf shows its own part of the flitch (round 2
    restart at the joint). Bare geometry keeps one continuous field. The figure
    octaves and the fibre-aligned roughness are band limited against the filter
    value; rings and pores stay below it and only their average tone is used.
    """
    s, v = SIZES_M["oak"], VENEER
    p = t.position()
    normal = t.true_normal()
    nz, axes = t.separate(normal).Z, t.separate(p)
    flat = t.math("GREATER_THAN", t.math("ABSOLUTE", nz), FLAT_FACE, label="flat face")
    element = t.attribute(PART_ID)
    present = t.math("GREATER_THAN", element, 0.5, label="05 parts present")
    parity = t.math("MULTIPLY_ADD", t.math("FLOOR", t.math("MULTIPLY", element, 0.5)), -2.0, element,
                    label="leaf parity")
    turn = t.math("MULTIPLY_ADD", parity, -2.0, 1.0, label="leaf turned over: +1 / -1")
    wall = t.math("MULTIPLY", present, t.math("SUBTRACT", 1.0, flat), label="leaf on a wall")
    lean = math.tan(math.radians(v["lean_deg"]))
    lean_on = t.math("MULTIPLY", wall, lean)
    # Face frame: across the fibres (h on walls, Y on flat faces), out of the face, along.
    across_dir = t.normalize(t.cross((0.0, 0.0, 1.0), normal))
    on_wall = t.combine(t.dot(p, across_dir), t.dot(p, normal), axes.Z)
    on_flat = t.combine(axes.Y, axes.Z, axes.X)
    face = t.separate(t.mix_vector(flat, on_wall, on_flat))
    # Leaves without a frame: own part of the flitch per leaf, turned leaves mirrored.
    restart = t.combine(t.math("SUBTRACT", t.math("MULTIPLY_ADD", face.X, turn, t.math("MULTIPLY", element,
                                                                                    s["leaf_shift"])),
                                 t.math("MULTIPLY", lean_on, face.Z)),
                        t.math("MULTIPLY", face.Y, turn), face.Z)
    # Leaves with a frame: one flitch, mirrored about every joint, one slice deeper per leaf.
    frame = t.separate(t.attribute(LEAF_FRAME, "Vector"))
    framed = t.math("GREATER_THAN", frame.Z, 0.0, label="07_leaf frame present")
    matched = t.combine(t.math("SUBTRACT", t.math("MULTIPLY", t.math("MULTIPLY_ADD", frame.Z, -0.5, frame.X), turn),
                                 t.math("MULTIPLY", frame.Y, lean)),
                        t.math("MULTIPLY", element, v["slice"]), frame.Y)
    q = t.mix_vector(framed, restart, matched)
    streak = t.figure_noise(t.mapping(q, (s["streak_across"], s["streak_across"], s["streak_along"])),
                            s["streak_across"], 3.0, 0.6, label="figure streaks")
    band = t.figure_noise(t.mapping(q, (s["band_across"], s["band_across"], s["band_along"])),
                          s["band_across"], 2.0, 0.5, label="figure bands")
    shade = t.math("MULTIPLY", t.map_range(streak, 0.3, 0.7, 0.78, 1.18), t.map_range(band, 0.3, 0.7, 0.88, 1.12))
    color = t.scale_color(_ring_average(PALETTE["oak"]), shade, "wood colour")
    tone = t.math("MULTIPLY_ADD", t.math("MULTIPLY", parity, present), -v["loose_side"], 1.0,
                  label="loose side of a turned leaf")
    color = t.scale_color(color, tone, "veneer colour")
    # Directional roughness: its own fibre-aligned streaks (pores and finish), not the colour figure.
    fibre = t.figure_noise(t.mapping(q, (s["gloss_across"], s["gloss_across"], s["gloss_along"])),
                           s["gloss_across"], 1.0, 0.5, label="fibre roughness")
    rough = t.map_range(t.math("MULTIPLY_ADD", fibre, 0.5, 0.15), 0.0, 1.0, *ROUGHNESS["oak"], label="roughness")
    tangent = t.mix_vector(flat, t.vmath("ADD", across_dir, t.combine(0.0, 0.0, t.math(
        "MULTIPLY", t.math("MULTIPLY", turn, lean_on), -1.0))), (0.0, 1.0, 0.0))
    tangent.node.label = "across the fibres (anisotropy tangent)"
    height = t.math("MULTIPLY", streak, 0.6)
    return t.principled(color, rough, t.bump(height, s["relief"]), anisotropic=(v["anisotropic"], tangent))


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


def _unit(v):
    norm = math.sqrt(sum(c * c for c in v))
    return tuple(c / norm for c in v)


def _cut_rotation():
    """Euler XYZ of the block frame (Blender Mapping order): dip about X, then strike about Z."""
    return (math.radians(STONE_CUT["dip_deg"]), 0.0, math.radians(STONE_CUT["strike_deg"]))


def block_vector(v):
    """A world direction in block coordinates: R^T v (undo Z, then Y, then X)."""
    rx, ry, rz = _cut_rotation()
    x, y, z = v
    x, y = x * math.cos(rz) + y * math.sin(rz), -x * math.sin(rz) + y * math.cos(rz)
    x, z = x * math.cos(ry) - z * math.sin(ry), x * math.sin(ry) + z * math.cos(ry)
    y, z = y * math.cos(rx) + z * math.sin(rx), -y * math.sin(rx) + z * math.cos(rx)
    return (x, y, z)


def to_block(point):
    """World metres -> stone block coordinates, c = R^T (P - origin), as the cut frame node."""
    return block_vector(tuple(a - b for a, b in zip(point, STONE_CUT["origin"])))


def _vein_sheets(t, c, family, suppress=None):
    """One vein family in block coordinates: warped sub-parallel sheets at irregular
    spacing (1D Voronoi along the sheet normal), a share of them present, each with
    its own metric thickness. The break-up mask thins a vein before it breaks it.
    The profile is a smooth bell whose width at half height is the thickness. A vein
    thinner than the footprint is drawn one footprint wide and as much fainter as it is
    narrower, so its area, and so its pixel average, stays."""
    label, normal, spacing, (t_min, t_max), share, (amp, warp_size), (mask_size, mask_share) = family
    meander = t.noise_vector(t.mapping(c, warp_size), 1.0, 0.5, label=label + " meander")
    warped = t.vmath("MULTIPLY_ADD", meander, (2.0 * amp,) * 3, c)
    # Sheets along the normal, one cell per spacing: the seeded offset sits in the Mapping.
    w = t.dot(t.mapping(warped, spacing), _unit(normal))
    dist, cell = t.voronoi_1d(w, label=label + " sheets")
    rgb = t.separate(cell)
    present = t.math("LESS_THAN", rgb.X, share, label=label + " present")
    thick = t.math("MULTIPLY_ADD", t.square(rgb.Y), t_max - t_min, t_min, label=label + " thickness, m")
    low, high = _breakup_window(mask_share)
    mask = t.map_range(t.noise(t.mapping(c, mask_size), 2.0, 0.5, label=label + " break-up noise"),
                       low, high, 0.0, 1.0, "SMOOTHSTEP", label=label + " break-up")
    half = t.math("MULTIPLY", thick, t.math("MULTIPLY_ADD", mask, 0.325, 0.175), label=label + " half width, m")
    drawn = t.math("MAXIMUM", half, t.half_filter(), label=label + " drawn half width, m")
    metric = t.math("MULTIPLY", dist, spacing, label=label + " distance, m")
    # A smooth bell: full width at half height = 2 x drawn, area = 2 x half = thickness.
    line = t.map_range(metric, 0.0, t.math("MULTIPLY", drawn, 2.0), 1.0, 0.0, "SMOOTHSTEP")
    line = t.math("MULTIPLY", line, t.math("DIVIDE", half, drawn), label=label + " line")
    vein = t.math("MULTIPLY", t.math("MULTIPLY", line, present), mask)
    if suppress is not None:
        vein = t.math("MULTIPLY", vein, suppress)
    vein.node.label = label
    return vein


# fBm (Detail 2, Roughness 0.5) values sit around 0.5 with a spread of 0.087 (emulate.py,
# 400k points): the break-up mask opens on the share of a sheet asked for (normal quantiles).
BREAKUP_SPREAD = 0.087


def _breakup_window(share):
    """(low, high) of the smoothstep that leaves about `share` of a sheet visible."""
    # inverse normal CDF by bisection on erf: no extra imports
    lo, hi = -4.0, 4.0
    target = 1.0 - share
    for _ in range(60):
        mid = 0.5 * (lo + hi)
        if 0.5 * (1.0 + math.erf(mid / math.sqrt(2.0))) < target:
            lo = mid
        else:
            hi = mid
    centre = 0.5 + BREAKUP_SPREAD * 0.5 * (lo + hi)
    return round(centre - 0.02, 4), round(centre + 0.02, 4)


def _island_vein(t, c):
    """The island vein: one sheet of the same volume through the point on the
    top/end edge (spec.continuity.island). Its world normal (cos a, sin a, cos a)
    makes the trace meet the edge at the angle a on the top and on the end face; a
    slow warp anchored at that point bends it without moving it off the edge. Its
    core is 20 mm at half height wherever the pixel footprint is smaller."""
    iv = ISLAND_VEIN
    a = t.anchor
    anchor_block = to_block(a)
    ang = math.radians(iv["angle_deg"])
    m = _unit(block_vector((math.cos(ang), math.sin(ang), math.cos(ang))))
    amp, size = iv["warp"]
    offset = t.offset()
    here = t.noise_vector(t.mapping(c, size, offset=offset), 1.0, 0.5, label="island vein meander")
    there = t.noise_vector(t.mapping(anchor_block, size, "anchor", offset=offset), 1.0, 0.5)
    warped = t.vmath("MULTIPLY_ADD", t.vmath("SUBTRACT", here, there), (2.0 * amp,) * 3, c)
    level = sum(x * y for x, y in zip(anchor_block, m))
    dist = t.math("ABSOLUTE", t.math("SUBTRACT", t.dot(warped, m), level), label="distance to the island vein, m")
    half = 0.5 * iv["core"]
    drawn = t.math("MAXIMUM", t.half_filter(), half)
    opacity = t.math("DIVIDE", half, drawn)
    core = t.math("MULTIPLY", t.map_range(dist, 0.0, t.math("MULTIPLY", drawn, 2.0), 1.0, 0.0, "SMOOTHSTEP"),
                  opacity)
    glow = t.map_range(dist, 0.0, t.math("MULTIPLY", drawn, iv["halo"]), 1.0, 0.0, "SMOOTHSTEP")
    near = t.map_range(t.distance(t.position(), a), iv["reach"][1], iv["reach"][0], 0.0, 1.0, "SMOOTHSTEP",
                       label="near the island vein")
    return (t.math("MULTIPLY", core, near, label="island vein"),
            t.math("MULTIPLY", glow, near, label="island vein halo"), near)


# Share of the crystal cells that hold a light crystal, and the mean of the crystal
# mask over the stone (share x core area of a cell, measured with emulate.py): the
# colour a crystal leaves once it is below the filter.
CRYSTAL_SHARE = 0.12
CRYSTAL_MEAN = 0.021


def _stone(t):
    """Dark honed stone cut from one block (round 5).

    Every value is a function of the block coordinates c = R^T (P - origin) of
    STONE_CUT (one TEXTURE Mapping node "stone cut frame"), in metres: the wall
    slabs, the island top, its waterfall end and every edge band show the same
    volume, continuous over joints and object boundaries, independent of an
    object's origin, rotation or unapplied scale. In that volume:
    - a charcoal body with soft clouds and a fine grain;
    - bedding: thin anisotropic layers in the block XY plane (long along it, short
      across it), a lighter bed now and then;
    - small light crystals (Voronoi cells 2.5 mm, re-hashed, a share of them);
    - three vein families of their own orientation, spacing and thickness (main
      3-10 mm, secondary 1.2-3.5 mm, hairline 0.4-1.2 mm), irregular, meandering
      and broken up by a mask that thins each vein before it ends;
    - the island vein: one calm 20 mm sheet with a soft halo through the top/end
      edge, the main family steps back around it.
    Crystals, grain, fine bedding and every vein are band limited against the pixel
    footprint (the "filter: m per pixel" value, grown edge-on): a crystal below it
    leaves its mean colour, a vein narrower than it widens to it and fades by the
    same factor. Seen from the facade the island top is edge-on (cos 0.1), so its
    veins soften there and stay sharp on the end face and the wall. Veins change
    roughness far less than colour (VEIN_GLOSS); relief is a 0.1 mm bump.
    """
    s = SIZES_M["stone"]
    c = t.cut_frame(STONE_CUT["origin"], _cut_rotation())
    cloud = t.noise(t.mapping(c, s["cloud"]), 4.0, 0.55, 0.3, label="clouds")
    body = t.ramp(cloud, [(0.32, PALETTE["stone_dark"]), (0.50, PALETTE["stone_base"]),
                          (0.66, PALETTE["stone_light"])], label="stone body")
    grain = t.noise(t.mapping(c, s["grain"]), 0.0, 0.5, label="grain")
    fine = t.math("MULTIPLY", t.math("SUBTRACT", grain, 0.5), t.kept(s["grain"], label="grain kept"),
                  label="grain, kept")
    body = t.scale_color(body, t.math("MULTIPLY_ADD", fine, 0.24, 1.0))
    # Bedding: a darker bed, the body, a lighter bed, as one tint over the body.
    bed = t.figure_noise(t.mapping(c, (s["bed_along"], s["bed_along"], s["bed_across"])), s["bed_across"], 2.0,
                         0.5, label="bedding", out_label="bedding, kept")
    light = tuple(1.0 + 0.35 * (b / a - 1.0) for a, b in zip(PALETTE["stone_base"][:3], PALETTE["stone_bed"][:3]))
    tint = t.ramp(bed, [(0.33, (0.88, 0.88, 0.88, 1.0)), (0.44, (1.0, 1.0, 1.0, 1.0)), (0.56, (1.0, 1.0, 1.0, 1.0)),
                        (0.68, light + (1.0,))], label="bedding tint")
    color = t.rgb_mix(1.0, body, tint, "MULTIPLY", label="bedded body")
    cdist, ccolor = t.voronoi(t.mapping(c, s["crystal"], "crystal cells"), label="crystal cells")
    # The cell colour is the jitter of its feature point: re-hash it, or the chosen
    # crystals would line up in rows of the cell grid.
    chosen = t.math("LESS_THAN", t.white_3d(ccolor)[0], CRYSTAL_SHARE)
    crystal = t.math("MULTIPLY", t.map_range(cdist, 0.42, 0.28, 0.0, 1.0, "SMOOTHSTEP"), chosen, label="crystals")
    crystal = t.math("MULTIPLY_ADD", t.math("SUBTRACT", crystal, CRYSTAL_MEAN),
                     t.kept(s["crystal"], label="crystals kept"), CRYSTAL_MEAN, label="crystals, kept")
    color = t.rgb_mix(t.math("MULTIPLY", crystal, 0.55), color, PALETTE["stone_crystal"])
    near = None
    if t.anchor:
        isle, glow, near = _island_vein(t, c)
        apart = t.math("SUBTRACT", 1.0, near, label="away from the island vein")
    veins = []
    for family, weight, colour in zip(VEIN_FAMILIES, (1.0, 0.85, 0.7),
                                      (PALETTE["stone_vein"], PALETTE["stone_vein2"], PALETTE["stone_hair"])):
        main = family is VEIN_FAMILIES[0]
        vein = _vein_sheets(t, c, family, suppress=apart if (near is not None and main) else None)
        veins.append((vein, weight, colour))
    for vein, weight, colour in reversed(veins):           # hairlines first, main veins on top
        color = t.rgb_mix(t.math("MULTIPLY", vein, weight), color, colour)
    lines = t.math("MAXIMUM", t.math("MAXIMUM", veins[0][0], veins[1][0]), veins[2][0])
    if near is not None:
        color = t.rgb_mix(t.math("MULTIPLY", glow, 0.22), color, PALETTE["stone_vein"])
        color = t.rgb_mix(t.math("MULTIPLY", isle, 0.85), color, PALETTE["stone_vein"])
        lines = t.math("MAXIMUM", lines, isle)
    lines.node.label = "veins"
    color.node.label = "stone colour"
    low, high = ROUGHNESS["stone"]
    sig = t.math("MULTIPLY_ADD", fine, 0.1, t.math("MULTIPLY_ADD", lines, VEIN_GLOSS / (high - low), 0.5))
    rough = t.map_range(sig, 0.0, 1.0, low, high, label="roughness")
    height = t.math("MULTIPLY_ADD", fine, 0.2, t.math("MULTIPLY_ADD", lines, -0.1, 0.9))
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
    return (float(island["x"][1]), float(island["y"][0]) + ISLAND_VEIN["behind_front"], float(island["top_z"]))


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
