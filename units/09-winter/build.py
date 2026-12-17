"""09 · Spruce, needles, garland and exterior snow for the Motion shot.

build(ctx) is called once per clean stage state (see CLAUDE.md).

* Every stage: ``09_snow`` is a point mesh with stable ids and per-flake
  parameters.  A Geometry Nodes modifier computes each flake position in
  closed form from the Scene Time frame, t = (Frame - 1) / fps with fps from
  spec (60).  There is no simulation state and no modifier input, so playing
  forward, backward or rendering a single frame gives the same flakes,
  identical in all stages.  Every flake, with radius and sway, stays at
  y < -0.12.  Flakes have a cold emissive fill compensated for the shot
  exposure and a transparent rim, and their size follows the viewing depth.
* Home only: a compact asymmetric spruce (15 irregular whorls, laterals and
  short shoots, needles merged into one mesh), a stand, a garland wire laid
  on the foliage with emissive micro bulbs twinkling with balanced phases,
  muted matte ornaments and one polished gold ball at spec.continuity.hero
  on a carrier twig with cap, ring and cord loop, its front kept clear.
  Round 4: the few shoots and needles that would touch the outer upper
  outline of the ball (from frame 250 to the end of the close-up) are turned
  about their base or root, so the outline reads against a gap; the two
  bulb groups nearest the ball part by frame 269, stay calm through 288 and
  return to the common level before the glass.
  Round 5: the ball hangs on a closed chain carrier bark -> wire S-hook ->
  spring-wire eyelet -> crimped cap (ribs, rolled flange) -> glass, both
  hook bends on the plumb line through the fixed ball centre; the carrier
  load is checked with a beam model.  The garland wire rests on real shoots
  and goes around every branch; bulbs stand only at supports.

The generators below never import bpy, so plain Python tests can run them.
Random values come from a counter-based hash of spec.seed and a stable key
per element, so an element keeps its values when counts change.  Values come
from spec.continuity when present, with a compact fallback for the first
spec (round-1 interface kept).
"""
import bisect
import importlib.util
import math
from pathlib import Path

PREFIX = "09_"
ROOT = Path(__file__).resolve().parents[2]
TAU = 2.0 * math.pi
GOLDEN = math.pi * (3.0 - math.sqrt(5.0))

# Contract values.  spec.continuity overrides them; these keep an old spec working.
TREE_STAGE = "home"
TREE_CENTER = (3.65, 2.75, 0.0)
TREE_HEIGHT = 2.36
TREE_RADIUS = 0.82
HERO_CENTER = (3.40, 2.38, 1.34)
HERO_RADIUS = 0.085
FALLBACK = {
    "tree": {"center": list(TREE_CENTER), "height": TREE_HEIGHT, "radius": TREE_RADIUS},
    "hero": {"center": list(HERO_CENTER), "radius": HERO_RADIUS},
    "exposure_ev": -1.05,
    # Round 3: optional home close-up 289..432 (core/extension.py on the new base).
    "marks": {"drawing_center": 81.248, "finish_center": 144.5, "home_center": 207.752,
              "string_attack": 207.752, "hold": 288, "closeup_first": 289, "chime": 352,
              "closeup_last": 432},
    "closeup": {"stage": "home", "end_xyz": [3.465, 1.842, 1.36], "end_lens_mm": 51, "arc_xz": [-0.3, 0.09]},
}

# Snow.  Positions are scene metres, the wrap box follows the camera rail.
SNOW_Y_LIMIT = -0.12          # nothing of a flake may reach this plane
SNOW_Y_MARGIN = 0.045         # centre limit = SNOW_Y_LIMIT - margin
SNOW_SWAY_Y = 0.018           # max sway towards the glass, < margin - radius
SNOW_RADIUS = (0.0012, 0.0030)  # base radius before the depth factor
SNOW_DEPTH = (0.6, 0.5, 1.45)   # size factor d**0.6 clamped to [0.5, 1.45], d = depth
SNOW_BACK = 1.4               # size factor behind the camera (seen in reflections)
SNOW_NEAR = (0.35, 0.30, 1.0)   # keep share a + (1 - a) * smoothstep(0.3, 1.0, depth)
SNOW_SPEED = (0.50, 0.95)     # fall speed, m/s; one fall cycle per shot length
SNOW_DENSITY = (70.0, 20.0)   # flakes per m3 in front of / behind the camera
SNOW_SLANT = 0.10             # +X drift per metre of fall (light wind)
SNOW_FADE = 0.08              # part of the cycle used to grow and shrink
SNOW_KEEP = 0.02              # flakes under 2 % of their size are not instanced
SNOW_CLEAR = (0.30, 0.60)     # flakes fade out between these distances from the eye
SNOW_Z0 = 0.0                 # flakes land and vanish at terrace level
SNOW_SUBDIV = 2               # ico sphere 42 vertices, round silhouette up close
SNOW_FILL = 0.25              # display-referred cold fill, x 2**-exposure
SNOW_FILL_COLOR = (0.72, 0.82, 1.0)
SNOW_EDGE = (0.30, 0.95, 0.12)  # facing smoothstep range, transparency at the core

# Garland look.  Strength is scene-linear emission for local tuning.
WIRE_RADIUS = 0.0011
BULB_SPACING = 0.105           # rounds 1-4; round 5 spreads BULB_COUNT bulbs over the supports
BULB_COUNT = 123              # as in rounds 2-4: the same light, not more
BULB_SIZE = (0.0026, 0.0040)  # radius across and along the bulb axis
BULB_STRENGTH = 180.0
BULB_LEVEL = (0.70, 0.30)     # level = gain * base + swing * sin(omega * t + phase)
BULB_KELVIN = (2350.0, 2800.0)
BULB_CYCLES = (1, 2, 3, 4, 5)   # whole cycles per shot length
BULB_HERO_GAP = 0.20          # no bulb this close to the hero centre
LEAD_FRAMES = (220, 269, 289, 342)  # rise, done by 269, calm hold through 288, soft return
LEAD_GAIN = 0.30              # the nearest six rise 30 %, the next eight dip to keep the
LEAD_COUNTS = (6, 8)          # total light constant; each group twinkles balanced
LEAD_CALM = 0.6               # while they lead, both groups twinkle at 40 % of their swing

# Hero hardware, metres.
CAP = (0.011, 0.0004, 0.0145)  # height above the ball top, inset below, radius
RING = (0.0055, 0.0011)        # round 4 ring and cord: they only fix the hang height now,
CORD = (0.045, 0.0007)         # so the carrier, its twigs and the halo stay where they were
TWIG_AT_HANG = 0.004           # carrier twig radius at the hang point
CARRIER_SIDES = 16             # at least; more where the carrier is large on screen (SHOOT_SAG)

# Round 5: the hanger chain carrier bark -> wire hook -> eyelet -> crimped cap
# -> glass.  Each link presses PRESS into the next, so no gap opens at any zoom.
CAP_BEAD = (0.0160, 0.00042)   # rolled flange: ring radius, bead radius; the bead rests on the glass
CAP_RIBS = (30, 8)             # crimp ribs around the skirt, mesh segments per rib
CAP_PROFILE = (                # (radius, height above the ball top, rib depth peak to valley)
    (0.01540, -0.00030, 0.00012), (0.01512, 0.00055, 0.00048), (0.01508, 0.00160, 0.00070),
    (0.01520, 0.00300, 0.00066), (0.01532, 0.00460, 0.00056), (0.01530, 0.00620, 0.00042),
    (0.01510, 0.00760, 0.00026), (0.01460, 0.00880, 0.00010), (0.01370, 0.00965, 0.0),
    (0.01250, 0.01025, 0.0), (0.01100, 0.01060, 0.0), (0.00800, 0.01085, 0.0),
    (0.00500, 0.01097, 0.0), (0.00250, 0.01100, 0.0))
EYELET = (0.00035, 0.0020, 0.0005, 0.0026)  # wire radius, loop radius, neck above the cap, neck to loop centre
HOOK = (0.00045, 0.0056, 0.0019)            # wire radius, top and bottom bend radius (centre lines)
HOOK_ENDS = (-30.0, 145.0)     # the top bend ends 30 deg under the far side, the bottom bend rises to 145 deg
WIRE_SIDES = 8                 # hook and eyelet tubes
PRESS = 0.00003                # contact press, 0.03 mm
WIRE_PLAY = 0.00003            # eyelet legs in the cap hole
# Load on the carrier: blown glass ball, fresh spruce branch wood.
HERO_GLASS = (2500.0, 0.0006)  # glass density kg/m3, wall thickness m
HARDWARE_KG = 0.003            # cap, eyelet and hook
WOOD = (6.0e9, 35.0e6, 0.4)    # modulus of elasticity, bending strength (Pa), wire-on-bark friction

# Hero metal: a moderately warm gold, physically reflective, no emission.
# Round 3 compared roughness 0.014 and 0.025 (NOTES.md); 0.07 blurred the
# window bars on the 432 close-up.
HERO_GOLD = (0.96, 0.76, 0.44)   # F0, linear
HERO_EDGE = (1.0, 0.93, 0.82)    # F82 tint toward grazing angles
HERO_ROUGHNESS = 0.025
HERO_SEGMENTS = (160, 80)        # sphere tessellation for a clean mirror at 432
NEAR_DETAIL = (0.22, 0.10)       # single needles within 0.22 m of the hero, < 0.10 m behind it

# Round 5: two needle layers, one set for every frame.  The near layer is the
# branches with the largest screen length over frames 1..432 plus those that
# carry tufts in the sharp zone right around the ball (NEAR_DETAIL); the far
# layer keeps the flat rows, whose silhouette the near needles match.
NEAR_BRANCHES = 12                   # branches ranked by screen length
NEAR_NEEDLE = (0.00050, 0.00072)     # needle half width: 1.0-1.44 mm wide, older needles thicker
NEAR_RINGS = (                       # (u along the needle, rhombus half-diagonals); the tip closes it
    ((0.0, 1.0, 0.74), (1.0 / 3.0, 1.0, 0.74), (2.0 / 3.0, 0.82, 0.60)),   # tufts seen >= NEAR_FINE_PX
    ((0.0, 1.0, 0.74), (0.5, 0.94, 0.70)))                                # the rest of the near layer
NEAR_FINE_PX = 36.0                  # needle length on screen (960 px wide) that earns the third ring
NEAR_BEND = (0.04, 0.12)             # tip offset of the forward-upward bend, share of the length
NEAR_DENSITY = 0.400                 # needles per tuft = seg * sin(beta) / (NEAR_DENSITY * width): same
                                     # mean silhouette area as the flat rows (measured in the tests)
SHOOT_SIDES = {1: 10, 2: 8, 3: 6}    # bark tubes of near branches at least, round enough up close
SHOOT_SAG = 0.25                     # px: more sides where a near branch is large on screen (one count per branch)
SHOOT_YOUNG = (0.135, 0.062, 0.026)  # young shoot bark, linear: warm brown between the needle bases

# Round 4: a clear band around the outer upper outline of the hero, so the
# ball reads against a gap instead of merging with the nearest needles.
HALO = (0.020, 0.20)          # band width beyond the outline, depth behind the hero centre (m)
HALO_ARC = (45.0, 225.0)      # outer upper part of the outline, image degrees (0 = right, y up)
HALO_FROM = 250               # cameras from here to the end of the close-up
HALO_TURN = (4.0, 40.0)       # twig turn step and limit about its base, degrees
HALO_COMB = (5.0, 50.0)       # needle comb step and limit about its root, degrees

# Muted matte palette as sRGB, converted to linear when stored.  No near-white.
PALETTE = (
    (0.42, 0.49, 0.39),   # sage
    (0.56, 0.31, 0.22),   # dusty terracotta
    (0.37, 0.10, 0.12),   # deep burgundy
    (0.56, 0.43, 0.21),   # muted ochre
    (0.29, 0.36, 0.43),   # slate blue
    (0.43, 0.36, 0.30),   # warm taupe
)

# Crown density.  "shoots" is the chosen variant.  "fat" is the review probe on
# the same skeleton: round-1 shoots and tufts with uniformly thick needle blades.
DENSITY = {
    "whorls": 15,
    "whorl_count": (5, 7),
    "inter_count": (3, 5),
    "lateral_step": (0.026, 0.034),
    "tertiary_min": 0.05,
    "tertiary_step": (0.022, 0.030),
    "hang": (0.25, 0.35, 40.0, 72.0),   # comb habit: share a + b * (1 - h) hangs 40-72 deg
    "trunk_shoots": (70.0, 0.07, 0.18),  # short shoots per metre of trunk between whorls
    "needles": "rows",                  # four needle rows per shoot, shared root points
    "needle_width": (0.0007, 0.0010),   # blade half width (blades mode only)
    "tufts": {
        # order: start fraction, spacing, needle length, needles, angle, tint base, tint slope
        0: (0.0, 0.026, 0.023, 12, 0.62, 0.62, 0.20),
        1: (0.08, 0.024, 0.023, 12, 0.95, 0.25, 0.45),
        2: (0.03, 0.024, 0.022, 12, 0.95, 0.40, 0.30),
        3: (0.0, 0.024, 0.020, 8, 0.98, 0.55, 0.25),
    },
}
VARIANTS = {
    "shoots": {},
    "fat": {
        "hang": (0.0, 0.0, 40.0, 72.0),
        "trunk_shoots": (0.0, 0.07, 0.18),
        "needles": "blades",
        "tertiary_min": 0.06,
        "tertiary_step": (0.028, 0.038),
        "needle_width": (0.0016, 0.0016),
        "tufts": {
            0: (0.0, 0.026, 0.023, 12, 0.62, 0.62, 0.20),
            1: (0.18, 0.026, 0.023, 10, 0.95, 0.25, 0.45),
            2: (0.03, 0.026, 0.023, 10, 0.95, 0.40, 0.30),
            3: (0.0, 0.026, 0.021, 9, 0.98, 0.55, 0.25),
        },
    },
}


# --------------------------------------------------------------------------
# Deterministic random numbers
# --------------------------------------------------------------------------
_MASK = (1 << 64) - 1


def _fmix(x):
    x ^= x >> 33
    x = (x * 0xFF51AFD7ED558CCD) & _MASK
    x ^= x >> 33
    x = (x * 0xC4CEB9FE1A85EC53) & _MASK
    return x ^ (x >> 33)


def _hash(*parts):
    h = 0x243F6A8885A308D3
    for part in parts:
        if isinstance(part, str):
            data = part.encode("utf8")
        else:
            data = int(part).to_bytes(8, "little", signed=True)
        for i in range(0, len(data), 8):
            h = _fmix(((h ^ int.from_bytes(data[i:i + 8], "little")) * 0x9E3779B97F4A7C15) & _MASK)
        h = _fmix(h ^ len(data))
    return h


class Stream:
    """SplitMix64 stream keyed by a tuple; same draws on every platform."""
    __slots__ = ("_s",)

    def __init__(self, *key):
        self._s = _hash(*key)

    def random(self):
        self._s = (self._s + 0x9E3779B97F4A7C15) & _MASK
        z = self._s
        z = ((z ^ (z >> 30)) * 0xBF58476D1CE4E5B9) & _MASK
        z = ((z ^ (z >> 27)) * 0x94D049BB133111EB) & _MASK
        return ((z ^ (z >> 31)) >> 11) * (1.0 / 9007199254740992.0)

    def uniform(self, a, b):
        return a + (b - a) * self.random()

    def index(self, n):
        return min(n - 1, int(self.random() * n))


# --------------------------------------------------------------------------
# Small vector helpers on tuples
# --------------------------------------------------------------------------
def _add(a, b):
    return (a[0] + b[0], a[1] + b[1], a[2] + b[2])


def _sub(a, b):
    return (a[0] - b[0], a[1] - b[1], a[2] - b[2])


def _mul(a, s):
    return (a[0] * s, a[1] * s, a[2] * s)


def _dot(a, b):
    return a[0] * b[0] + a[1] * b[1] + a[2] * b[2]


def _cross(a, b):
    return (a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0])


def _unit(a, fallback=(0.0, 0.0, 1.0)):
    n = math.sqrt(a[0] * a[0] + a[1] * a[1] + a[2] * a[2])
    return (a[0] / n, a[1] / n, a[2] / n) if n > 1e-12 else fallback


def _smooth(e0, e1, x):
    u = (x - e0) / (e1 - e0)
    u = 0.0 if u < 0.0 else 1.0 if u > 1.0 else u
    return u * u * (3.0 - 2.0 * u)


def _clamp(x, lo=0.0, hi=1.0):
    return lo if x < lo else hi if x > hi else x


def _linear(c):
    return tuple(v / 12.92 if v <= 0.04045 else ((v + 0.055) / 1.055) ** 2.4 for v in c)


def _angle_gap(a, b):
    return abs((a - b + math.pi) % TAU - math.pi)


class Polyline:
    """Arc-length sampling of a centre line with radii."""

    def __init__(self, points, radii):
        self.points = points
        self.radii = radii
        self.cum = [0.0]
        for a, b in zip(points, points[1:]):
            self.cum.append(self.cum[-1] + math.sqrt(_dot(_sub(b, a), _sub(b, a))))
        self.length = self.cum[-1]

    def at(self, s):
        s = _clamp(s, 0.0, self.length)
        i = min(max(bisect.bisect_right(self.cum, s) - 1, 0), len(self.points) - 2)
        seg = self.cum[i + 1] - self.cum[i]
        f = (s - self.cum[i]) / seg if seg > 0.0 else 0.0
        a, b = self.points[i], self.points[i + 1]
        p = (a[0] + (b[0] - a[0]) * f, a[1] + (b[1] - a[1]) * f, a[2] + (b[2] - a[2]) * f)
        r = self.radii[i] + (self.radii[i + 1] - self.radii[i]) * f
        return p, _unit(_sub(b, a)), r


# --------------------------------------------------------------------------
# Contract and spec access
# --------------------------------------------------------------------------
def load_contract(root=None):
    """Load core/contract.py by path so the shared pose() is used as is."""
    path = Path(root or ROOT) / "core" / "contract.py"
    spec = importlib.util.spec_from_file_location("_motion_contract_09", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def continuity(spec):
    """spec.continuity merged over the fallback of the first spec version."""
    merged = dict(FALLBACK)
    merged.update((spec or {}).get("continuity") or {})
    return merged


def tree_center(spec):
    return tuple(float(v) for v in continuity(spec)["tree"]["center"])


def tree_height(spec):
    return float(continuity(spec)["tree"]["height"])


def tree_radius(spec):
    return float(continuity(spec)["tree"]["radius"])


def hero_ball(spec):
    hero = continuity(spec)["hero"]
    return tuple(float(v) for v in hero["center"]), float(hero["radius"])


def exposure_ev(ctx, spec):
    value = ctx.get("exposure")
    return float(value) if value is not None else float(continuity(spec)["exposure_ev"])


def frame_time(frame, fps):
    """Time in seconds of a source frame, as the node graph computes it."""
    return (frame - 1.0) * (1.0 / fps)


def front_azimuth(spec, contract):
    """Mean direction from the tree to the camera while the home pane is seen."""
    cx, cy, _ = tree_center(spec)
    sx = sy = 0.0
    for f in range(1, spec["frames"] + 1):
        if "home" in contract.spans(f):
            x, y, _, _ = contract.pose(f)
            d = _unit((x - cx, y - cy, 0.0))
            sx += d[0]
            sy += d[1]
    return math.atan2(sy, sx) if sx or sy else -math.pi / 2


def camera_at(frame, spec, pose):
    """Eye, unit forward, shift, lens and focus distance; mirrors core/extension.py.

    Frames 1..hold keep the contract camera.  After the hold the eye moves
    toward the hero on the documented ease, so old bases without
    core/extension.py measure the same close-up.  No camera is created.
    """
    c = continuity(spec)
    marks, close = c["marks"], c["closeup"]
    hold, last = marks["hold"], marks["closeup_last"]
    hero = hero_ball(spec)[0]
    lens = spec["camera"]["lens"]
    x, y, z, shift = pose(min(frame, hold))
    start = (x, y, z)
    if frame <= hold:
        return start, (0.0, 1.0, 0.0), shift, lens, math.dist(start, hero)
    end = tuple(close["end_xyz"])
    t = (frame - hold) / (last - hold)
    u = t * t * t * (10 + t * (6 * t - 15))
    d0, d1 = math.dist(start, hero), math.dist(end, hero)
    p = (d0 - d0 * math.exp(math.log(d1 / d0) * u)) / (d0 - d1)
    x, y, z = (a + (b - a) * p for a, b in zip(start, end))
    dx, dz = close["arc_xz"]
    bend = math.sin(math.pi * p) ** 2
    eye = (x + dx * bend, y, z + dz * bend)
    blend = 1 - (1 - u) ** 4
    aim = _unit(_sub(hero, eye))
    forward = _unit(tuple(a + (b - a) * blend for a, b in zip((0.0, 1.0, 0.0), aim)))
    lens += (close["end_lens_mm"] - lens) * u
    return eye, forward, shift * (1 - blend), lens, math.dist(eye, hero)


def camera_axes(forward):
    right = _unit(_cross(forward, (0.0, 0.0, 1.0)))
    return right, _cross(right, forward)


def project_uv(frame, point, spec, pose, aspect=16 / 9):
    """Image fraction from the top left and depth, for any frame 1..432."""
    eye, forward, shift, lens, _ = camera_at(frame, spec, pose)
    right, up = camera_axes(forward)
    delta = _sub(point, eye)
    depth = _dot(forward, delta)
    if depth <= 0:
        return None
    scale = lens / (spec["camera"]["sensor"] * depth)
    return 0.5 - shift + _dot(right, delta) * scale, 0.5 - _dot(up, delta) * scale * aspect, depth


def reflection_ray(frame, u, v, spec, pose, aspect=16 / 9):
    """Hit point and mirror direction on the hero for image point (u, v), or None."""
    eye, forward, shift, lens, _ = camera_at(frame, spec, pose)
    right, up = camera_axes(forward)
    s = spec["camera"]["sensor"] / lens
    inc = _unit(tuple(a + s * ((u - 0.5 + shift) * b + (0.5 - v) * c / aspect)
                      for a, b, c in zip(forward, right, up)))
    center, radius = hero_ball(spec)
    off = _sub(eye, center)
    b = _dot(inc, off)
    disc = b * b - _dot(off, off) + radius * radius
    if disc < 0 or b >= 0:
        return None
    k = -b - math.sqrt(disc)
    hit = _add(eye, _mul(inc, k))
    n = _unit(_sub(hit, center))
    return hit, _sub(inc, _mul(n, 2.0 * _dot(inc, n)))


def reflection_keepout(spec, pose, frames=(352, 372, 392, 412, 432), grid=24, reach=0.9):
    """Mirror rays from the visible hero toward the window, as tree-local segments.

    Needles near these segments would sit in front of the window inside the
    reflection on the close-up, so the tree model removes those tufts.
    """
    tc = tree_center(spec)
    center, radius = hero_ball(spec)
    edges = spec["panes"]["edges"]
    zr = spec["room"]["z"]
    segs = []
    for f in frames:
        u0, v0, _ = project_uv(f, center, spec, pose)
        eye, _, _, lens, dist = camera_at(f, spec, pose)
        half = math.tan(math.asin(radius / dist)) * lens / spec["camera"]["sensor"]
        for i in range(grid):
            for j in range(grid):
                u = u0 + half * (2.0 * (i + 0.5) / grid - 1.0)
                v = v0 + half * 16.0 / 9.0 * (2.0 * (j + 0.5) / grid - 1.0)
                ray = reflection_ray(f, u, v, spec, pose)
                if ray is None or ray[1][1] >= 0.0:
                    continue
                hit, out = ray
                k = -hit[1] / out[1]
                wp = _add(hit, _mul(out, k))
                if edges[0] <= wp[0] <= edges[-1] and zr[0] <= wp[2] <= zr[1]:
                    segs.append((_sub(hit, tc), _sub(_add(hit, _mul(out, min(k, reach))), tc)))
    return segs


def hero_cameras(spec, contract, frames=None):
    """Eye positions while the hero is on screen (208..432), in tree-local space."""
    c = tree_center(spec)
    if frames is None:
        frames = list(range(208, 289, 8)) + list(range(296, continuity(spec)["marks"]["closeup_last"] + 1, 8))
    return [tuple(p - q for p, q in zip(camera_at(f, spec, contract.pose)[0], c)) for f in frames]


# --------------------------------------------------------------------------
# Snow
# --------------------------------------------------------------------------
def snow_layout(spec, pose):
    """Wrap box, layers and camera clearance derived from the contract rail."""
    frames, fps = spec["frames"], spec["fps"]
    cams = [pose(f) for f in range(1, frames + 1)]
    xs = [c[0] for c in cams]
    ys = [c[1] for c in cams]
    zs = [c[2] for c in cams]
    cy = 0.5 * (min(ys) + max(ys))
    cz = 0.5 * (min(zs) + max(zs))
    reach = max(math.hypot(c[1] - cy, c[2] - cz) for c in cams)
    y_top = SNOW_Y_LIMIT - SNOW_Y_MARGIN
    y_mid = min(ys) - 0.10
    y_bottom = min(ys) - 2.7
    return {
        "period": frames / fps,
        "fps": fps,
        "x": (min(xs) - 2.4, max(xs) + 2.4),
        "layers": ((y_mid, y_top, SNOW_DENSITY[0]), (y_bottom, y_mid, SNOW_DENSITY[1])),
        "axis": (cy, cz),
        "reach": reach,
        "clear": SNOW_CLEAR,
        "eye": eye_constants(spec, pose),
    }


def eye_constants(spec, pose):
    """Numbers of the eye path the snow graph rebuilds from Scene Time."""
    c = continuity(spec)
    hold, last = c["marks"]["hold"], c["marks"]["closeup_last"]
    hero = hero_ball(spec)[0]
    a = pose(hold)[:3]
    b = tuple(c["closeup"]["end_xyz"])
    d0, d1 = math.dist(a, hero), math.dist(b, hero)
    return {"hold": float(hold), "inv_span": 1.0 / (spec["frames"] - 1), "inv_close": 1.0 / (last - hold),
            "wob": -0.72 / TAU, "cam_y": spec["camera"]["y"], "cam_z": spec["camera"]["z"],
            "log_ratio": math.log(d1 / d0), "p_mul": -d0 / (d0 - d1), "p_add": d0 / (d0 - d1),
            "a": a, "ab": _sub(b, a), "arc": tuple(c["closeup"]["arc_xz"])}


def snow_eye(frame, k):
    """Camera eye as the snow graph computes it: rail up to the hold, close-up after."""
    tr = _clamp((frame - 1.0) * k["inv_span"])
    ur = math.sin(tr * TAU) * k["wob"] + tr
    sp = math.sin(tr * math.pi)
    rail = (ur * 7.96 + -3.98, (sp * sp) * 0.12 + k["cam_y"], sp * 0.042 + k["cam_z"])
    tc = _clamp((frame - k["hold"]) * k["inv_close"])
    u = ((tc * tc) * tc) * (tc * (tc * 6.0 + -15.0) + 10.0)
    p = math.exp(u * k["log_ratio"]) * k["p_mul"] + k["p_add"]
    sb = math.sin(p * math.pi)
    bend = sb * sb
    a, ab, (dx, dz) = k["a"], k["ab"], k["arc"]
    close = (bend * dx + (p * ab[0] + a[0]), p * ab[1] + a[1], bend * dz + (p * ab[2] + a[2]))
    w = 1.0 if frame > k["hold"] else 0.0
    return tuple(w * (q - r) + r for q, r in zip(close, rail))


def snow_size(depth):
    """World radius factor: near flakes shrink, far ones grow (visible size ~ d**-0.4)."""
    exp, lo, hi = SNOW_DEPTH
    return min(hi, max(lo, max(depth, 1e-3) ** exp))


def snow_flakes(spec, layout):
    """Per-flake tuples (id, x0, y0, H, sigma, r, ax, wx, px, ay, wy, py).

    A flake falls once per shot length T over its own height H = v * T, so
    frame f and frame f + frames are identical.  Sway frequencies are whole
    multiples of 1 / T for the same reason.  Count follows the mean of 1/H.
    In front of the camera the radius follows the depth and the nearest
    metre is thinned; ids stay stable because every flake owns its stream.
    """
    period = layout["period"]
    hmin, hmax = SNOW_SPEED[0] * period, SNOW_SPEED[1] * period
    mean_inv_h = math.log(hmax / hmin) / (hmax - hmin)
    x0, x1 = layout["x"]
    cy = layout["axis"][0]
    keep_base, near0, near1 = SNOW_NEAR
    flakes = []
    for layer, (ya, yb, density) in enumerate(layout["layers"]):
        count = int(round(density * (x1 - x0) * (yb - ya) / mean_inv_h))
        for k in range(count):
            g = Stream(spec["seed"], "09-snow", layer, k)
            x, y = g.uniform(x0, x1), g.uniform(ya, yb)
            h, sigma = g.uniform(hmin, hmax), g.random()
            base = SNOW_RADIUS[0] + (SNOW_RADIUS[1] - SNOW_RADIUS[0]) * g.random() ** 1.7
            sway = (g.uniform(0.006, 0.030), TAU * (2 + g.index(3)) / period, g.uniform(0.0, TAU),
                    g.uniform(0.003, SNOW_SWAY_Y), TAU * (1 + g.index(3)) / period, g.uniform(0.0, TAU))
            keep = g.random()
            if layer == 0:
                depth = y - cy
                if keep > keep_base + (1.0 - keep_base) * _smooth(near0, near1, depth):
                    continue
                r = base * snow_size(depth)
            else:
                r = base * SNOW_BACK
            flakes.append((layer * 1000000 + k, x, y, h, sigma, r) + sway)
    return flakes


def _smoothstep_unit(u):
    q = u * -2.0 + 3.0
    return u * u * q


def snow_at(flakes, layout, frame):
    """Reference of the node graph, in the same operation order.

    Returns (id, x, y, z, scale, kept) per flake for a (sub)frame.
    """
    t = frame_time(frame, layout["fps"])
    inv_t = 1.0 / layout["period"]
    inv_f = 1.0 / SNOW_FADE
    ex, ey, ez = snow_eye(frame, layout["eye"])
    r0, r1 = layout["clear"]
    k_clear, o_clear = 1.0 / (r1 - r0), -r0 / (r1 - r0)
    out = []
    for fid, x0, y0, h, sigma, r, ax, wx, px, ay, wy, py in flakes:
        s = sigma - t * inv_t
        s = s - math.floor(s)
        z = h * s + SNOW_Z0
        xb = ((0.5 - s) * h) * SNOW_SLANT + x0
        x = math.sin(t * wx + px) * ax + xb
        y = math.sin(t * wy + py) * ay + y0
        g1 = _smoothstep_unit(_clamp(s * inv_f))
        g2 = _smoothstep_unit(_clamp((1.0 - s) * inv_f))
        dx, dy, dz = x - ex, y - ey, z - ez
        d = math.sqrt((dx * dx + dy * dy) + dz * dz)
        g3 = _smoothstep_unit(_clamp(d * k_clear + o_clear))
        g = (g1 * g2) * g3
        out.append((fid, x, y, z, g * r, g > SNOW_KEEP))
    return out


# --------------------------------------------------------------------------
# Mesh buffers
# --------------------------------------------------------------------------
class Buf:
    """Vertex/face lists with per-vertex attributes and per-face flags."""

    def __init__(self, name):
        self.name = name
        self.verts = []
        self.faces = []
        self.mats = []
        self.smooth = []
        self.attrs = {}
        self.face_attrs = {}

    def face(self, idx, mat=0, smooth=True):
        self.faces.append(tuple(idx))
        self.mats.append(mat)
        self.smooth.append(smooth)

    def paint(self, name, kind, value, start):
        data = self.attrs.setdefault(name, (kind, []))[1]
        if len(data) < start:
            data.extend([_DEFAULTS[kind]] * (start - len(data)))
        data.extend([value] * (len(self.verts) - len(data)))

    def finish(self):
        for kind, data in self.attrs.values():
            data.extend([_DEFAULTS[kind]] * (len(self.verts) - len(data)))
        for kind, data in self.face_attrs.values():
            data.extend([_DEFAULTS[kind]] * (len(self.faces) - len(data)))
        return self


_DEFAULTS = {"FLOAT": 0.0, "FLOAT_VECTOR": (0.0, 0.0, 0.0), "FLOAT_COLOR": (0.0, 0.0, 0.0, 1.0)}


def _frame_for(t):
    up = (1.0, 0.0, 0.0) if abs(t[2]) > 0.95 else (0.0, 0.0, 1.0)
    n = _unit(_sub(up, _mul(t, _dot(up, t))))
    return n, _cross(t, n)


def tube(buf, points, radii, sides, mat=0, end="cone", start=None):
    """Generalised cylinder with parallel-transport frames, outward winding."""
    count = len(points)
    tangents = []
    for i in range(count):
        a = points[max(i - 1, 0)]
        b = points[min(i + 1, count - 1)]
        tangents.append(_unit(_sub(b, a)))
    normal, _ = _frame_for(tangents[0])
    rings = []
    cs = [(math.cos(TAU * k / sides), math.sin(TAU * k / sides)) for k in range(sides)]
    for i in range(count):
        t = tangents[i]
        normal = _unit(_sub(normal, _mul(t, _dot(normal, t))), _frame_for(t)[0])
        binormal = _cross(t, normal)
        p, r = points[i], radii[i]
        base = len(buf.verts)
        for c, s in cs:
            buf.verts.append((p[0] + r * (c * normal[0] + s * binormal[0]),
                              p[1] + r * (c * normal[1] + s * binormal[1]),
                              p[2] + r * (c * normal[2] + s * binormal[2])))
        rings.append(base)
    for i in range(count - 1):
        a, b = rings[i], rings[i + 1]
        for k in range(sides):
            k1 = (k + 1) % sides
            buf.face((a + k, a + k1, b + k1, b + k), mat)
    for cap, ring, sign in ((end, rings[-1], 1.0), (start, rings[0], -1.0)):
        if not cap:
            continue
        i = count - 1 if sign > 0 else 0
        p, t = points[i], tangents[i]
        tip = _add(p, _mul(t, sign * radii[i] * (1.5 if cap == "cone" else 0.0)))
        c = len(buf.verts)
        buf.verts.append(tip)
        flat = cap == "flat"
        for k in range(sides):
            k1 = (k + 1) % sides
            if sign > 0:
                buf.face((ring + k, ring + k1, c), mat, not flat)
            else:
                buf.face((ring + k1, ring + k, c), mat, not flat)


def sphere(buf, center, radius, stretch=1.0, seg=24, rings=12, mat=0):
    """UV sphere stretched along Z, outward winding."""
    top = len(buf.verts)
    buf.verts.append((center[0], center[1], center[2] + radius * stretch))
    for i in range(1, rings):
        th = math.pi * i / rings
        st, ct = math.sin(th), math.cos(th)
        for j in range(seg):
            ph = TAU * j / seg
            buf.verts.append((center[0] + radius * st * math.cos(ph),
                              center[1] + radius * st * math.sin(ph),
                              center[2] + radius * stretch * ct))
    bottom = len(buf.verts)
    buf.verts.append((center[0], center[1], center[2] - radius * stretch))

    def ring(i, j):
        return top + 1 + (i - 1) * seg + (j % seg)
    for j in range(seg):
        buf.face((top, ring(1, j), ring(1, j + 1)), mat)
        for i in range(1, rings - 1):
            buf.face((ring(i, j), ring(i + 1, j), ring(i + 1, j + 1), ring(i, j + 1)), mat)
        buf.face((ring(rings - 1, j), bottom, ring(rings - 1, j + 1)), mat)


def ellipsoid_ico(buf, center, axis, r_across, r_along, mat=0):
    """Icosahedron (12 vertices, 20 faces) scaled along an axis."""
    p = (1.0 + math.sqrt(5.0)) / 2.0
    raw = [(-1, p, 0), (1, p, 0), (-1, -p, 0), (1, -p, 0), (0, -1, p), (0, 1, p),
           (0, -1, -p), (0, 1, -p), (p, 0, -1), (p, 0, 1), (-p, 0, -1), (-p, 0, 1)]
    tri = [(0, 11, 5), (0, 5, 1), (0, 1, 7), (0, 7, 10), (0, 10, 11), (1, 5, 9), (5, 11, 4),
           (11, 10, 2), (10, 7, 6), (7, 1, 8), (3, 9, 4), (3, 4, 2), (3, 2, 6), (3, 6, 8),
           (3, 8, 9), (4, 9, 5), (2, 4, 11), (6, 2, 10), (8, 6, 7), (9, 8, 1)]
    w = _unit(axis)
    u, v = _frame_for(w)
    base = len(buf.verts)
    for x, y, z in raw:
        n = math.sqrt(x * x + y * y + z * z)
        a, b, c = x / n * r_across, y / n * r_across, z / n * r_along
        buf.verts.append(_add(center, _add(_add(_mul(u, a), _mul(v, b)), _mul(w, c))))
    for a, b, c in tri:
        buf.face((base + a, base + b, base + c), mat)


def torus(buf, center, normal, major, minor, seg=16, sides=6, mat=0):
    """Ring around ``normal``, outward winding."""
    w = _unit(normal)
    u, v = _frame_for(w)
    base = len(buf.verts)
    for i in range(seg):
        a = TAU * i / seg
        e = _add(_mul(u, math.cos(a)), _mul(v, math.sin(a)))
        rc = _add(center, _mul(e, major))
        for j in range(sides):
            b = TAU * j / sides
            buf.verts.append(_add(rc, _add(_mul(e, minor * math.cos(b)), _mul(w, minor * math.sin(b)))))
    for i in range(seg):
        for j in range(sides):
            i1, j1 = (i + 1) % seg, (j + 1) % sides
            buf.face((base + i * sides + j, base + i1 * sides + j, base + i1 * sides + j1,
                      base + i * sides + j1), mat)


def _spline(knots, steps):
    """Catmull-Rom through 2D knots; every knot is a sample."""
    pts = [knots[0]] + list(knots) + [knots[-1]]
    out = []
    for i in range(1, len(pts) - 2):
        p0, p1, p2, p3 = pts[i - 1], pts[i], pts[i + 1], pts[i + 2]
        for s in range(steps):
            t = s / steps
            out.append(tuple(0.5 * (2 * p1[k] + (p2[k] - p0[k]) * t + (2 * p0[k] - 5 * p1[k] + 4 * p2[k] - p3[k]) * t * t
                                    + (3 * p1[k] - p0[k] - 3 * p2[k] + p3[k]) * t ** 3) for k in range(2)))
    out.append(tuple(knots[-1]))
    return out


# --------------------------------------------------------------------------
# Spruce model
# --------------------------------------------------------------------------
def _rotate(p, origin, axis, angle):
    """Rodrigues rotation of point p about a unit axis through origin."""
    v = _sub(p, origin)
    c, s = math.cos(angle), math.sin(angle)
    return _add(origin, _add(_add(_mul(v, c), _mul(_cross(axis, v), s)), _mul(axis, _dot(axis, v) * (1.0 - c))))


def halo_frames(spec):
    marks = continuity(spec)["marks"]
    last = marks["closeup_last"]
    return sorted(set(range(HALO_FROM, last + 1, 4)) | {269, 279, marks["hold"], 320, 352, last})


class Halo:
    """Band just outside the hero outline on its outer upper arc, per camera.

    For the cameras of frames HALO_FROM..432 a point is inside when it lies
    within HALO[0] beyond the outline as seen from that camera, on the arc
    HALO_ARC, and not deeper than HALO[1] behind the hero centre.  Points the
    ball itself hides are outside.  ``extent`` widens a point to a ball.
    """

    def __init__(self, center, radius, views):
        self.c, self.r = center, radius
        self.cams = []
        for eye, forward in views:
            to = _sub(center, eye)
            dist = math.sqrt(_dot(to, to))
            rho = math.asin(radius / dist)
            delta = math.asin(min(1.0, (radius + HALO[0]) / dist)) - rho
            right, up = camera_axes(forward)
            self.cams.append((eye, _mul(to, 1.0 / dist), dist, rho, delta, right, up))
        self.view = _unit(tuple(sum(c[1][k] for c in self.cams) for k in range(3)), (0.0, 1.0, 0.0))

    def touches(self, p, extent=0.0):
        for eye, b, dist, rho, delta, right, up in self.cams:
            d = _sub(p, eye)
            along = _dot(d, b)
            if along > dist + HALO[1] + extent or along < dist - 1.5 * self.r - extent:
                continue
            n = math.sqrt(_dot(d, d))
            ang = math.acos(_clamp(along / n, -1.0, 1.0))
            eps = extent / n
            if ang + eps <= rho or ang - eps > rho + delta:
                continue
            lat = _sub(d, _mul(b, along))
            th = math.degrees(math.atan2(_dot(lat, up), _dot(lat, right))) % 360.0
            tol = 0.0
            if extent > 0.0:                       # the ball of the point may reach over the arc ends
                tol = math.degrees(math.asin(min(1.0, extent / max(1e-9, math.sqrt(_dot(lat, lat))))))
            if HALO_ARC[0] - tol <= th < HALO_ARC[1] + tol:
                return True
        return False

    def outward(self, p):
        """Comb direction at p: away from the hero across the view, or straight
        back when the ball hides p."""
        d = _sub(p, self.c)
        lat = _sub(d, _mul(self.view, _dot(d, self.view)))
        n = math.sqrt(_dot(lat, lat))
        if n < self.r and _dot(d, self.view) > 0.0:
            return self.view
        return _mul(lat, 1.0 / n) if n > 1e-9 else (0.0, 0.0, 1.0)


def halo_views(spec, pose, origin=(0.0, 0.0, 0.0)):
    out = []
    for f in halo_frames(spec):
        eye, forward = camera_at(f, spec, pose)[:2]
        out.append((_sub(eye, origin), forward))
    return out


def _samples(line, step=0.008):
    n = max(2, int(line.length / step) + 1)
    return [line.at(line.length * i / (n - 1))[0] for i in range(n)]


def _halo_turn(item, halo, guard, cord, reach):
    """Turn a twig about its base, by the least angle that clears the halo.

    Lift first, then swing about the vertical or the view axis (sideways in
    the picture), then mixed turns; the twig keeps its shape and its base on
    the parent.  Returns the item and the angle (0 when untouched,
    None when nothing up to HALO_TURN[1] clears it).
    """
    line = item["line"]
    pts = _samples(line)
    if not any(halo.touches(p, reach) for p in pts):
        return item, 0.0
    base = line.points[0]
    d = _unit(_sub(line.points[-1], base))
    lift = _unit(_cross(d, (0.0, 0.0, 1.0)), (1.0, 0.0, 0.0))
    view = halo.view
    axes = (lift, (0.0, 0.0, 1.0), (0.0, 0.0, -1.0), view, _mul(view, -1.0),
            _unit(_add(lift, (0.0, 0.0, 1.0))), _unit(_add(lift, (0.0, 0.0, -1.0))), _mul(lift, -1.0))
    step, limit = HALO_TURN
    a = step
    while a <= limit + 1e-9:
        for k in axes:
            turned = [_rotate(p, base, k, math.radians(a)) for p in pts]
            if any(halo.touches(p, reach) or guard.blocks(p, reach) for p in turned):
                continue
            if any(_seg_dist(p, *cord) < reach + 0.004 for p in turned):
                continue
            new = dict(item)
            new["line"] = Polyline([_rotate(p, base, k, math.radians(a)) for p in line.points], line.radii)
            new["halo_turn"] = a
            return new, a
        a += step
    return item, None


class Guard:
    """Keep the hero ball free: collision shell plus its view toward the camera."""

    def __init__(self, center, radius, cams):
        self.c, self.r = center, radius
        self.views = [_unit(_sub(cam, center)) for cam in cams]

    def blocks(self, p, extent):
        d = _sub(p, self.c)
        dd = _dot(d, d)
        if dd < (self.r + extent + 0.004) ** 2:
            return True
        lim = (1.08 * self.r + extent) ** 2
        for v in self.views:
            a = _dot(d, v)
            if a > -0.25 * self.r and dd - a * a < lim:
                return True
        return False


def _primary(axis, trunk_r, z, theta, length, h, g, key, inter=False, droop=1.0):
    base = axis(z)
    rt = trunk_r(z)
    elev = math.radians(-8.0 + 30.0 * h) + g.uniform(-0.07, 0.07) + (0.10 if inter else 0.0)
    sag = (0.05 + 0.12 * (1.0 - h)) * min(1.2, length / 0.6) * g.uniform(0.8, 1.2) * droop
    curl = g.uniform(0.10, 0.18) * (1.0 - 0.5 * h)
    bend = g.uniform(-0.16, 0.16)
    segs = max(4, int(length / 0.06))
    rb = 0.0042 + 0.0105 * min(1.0, length / 0.75)
    pts, radii = [], []
    te = math.tan(elev)
    for i in range(segs + 1):
        u = i / segs
        rho = 0.6 * rt + (length - 0.6 * rt) * u
        dz = length * (te * u - sag * u * u + curl * _smooth(0.55, 1.0, u) * u)
        phi = theta + bend * u * u
        pts.append((base[0] + rho * math.cos(phi), base[1] + rho * math.sin(phi), z + dz))
        radii.append(rb * (1.0 - 0.80 * u) + 0.0006)
    return {"line": Polyline(pts, radii), "order": 1, "h": h, "theta": theta, "key": key}


def _carrier(axis, trunk_r, hang, h):
    """Branch that carries the hero: passes exactly through ``hang`` and dips there."""
    za = hang[2] - 0.035
    base = axis(za)
    dx, dy = hang[0] - base[0], hang[1] - base[1]
    rho_h, th = math.hypot(dx, dy), math.atan2(dy, dx)
    rt = trunk_r(za)
    knots = [(0.6 * rt, za), (0.35 * rho_h, za + 0.028), (0.72 * rho_h, hang[2] + 0.010),
             (rho_h, hang[2]), (rho_h + 0.07, hang[2] + 0.014)]
    pts, radii = [], []
    for rho, z in _spline(knots, 4):
        pts.append((base[0] + rho * math.cos(th), base[1] + rho * math.sin(th), z))
        f = rho / rho_h
        radii.append(0.0085 + (TWIG_AT_HANG - 0.0085) * f if f <= 1.0 else
                     TWIG_AT_HANG - 0.0016 * (f - 1.0) * rho_h / 0.07)
    return {"line": Polyline(pts, radii), "order": 1, "h": h, "theta": th, "key": (99, 0),
            "carrier": True, "dir": th}


def _side_frame(t):
    s = _unit(_cross(t, (0.0, 0.0, 1.0)), (1.0, 0.0, 0.0))
    return s, _cross(s, t)


def _twig(p, t, side, yaw_deg, droop, ell, nseg, r0, r1, bend):
    s, u = _side_frame(t)
    yaw = math.radians(yaw_deg)
    d0 = _add(_mul(t, math.cos(yaw)), _mul(s, side * math.sin(yaw)))
    d = _unit(_sub(_mul(d0, math.cos(droop)), _mul(u, math.sin(droop))))
    pts = [p]
    for i in range(1, nseg + 1):
        v = i / nseg
        dv = _unit(_add(d, _add(_mul(t, bend[0] * v), _mul(u, bend[1] * v))))
        pts.append(_add(pts[-1], _mul(dv, ell / nseg)))
    radii = [r0 + (r1 - r0) * i / nseg for i in range(nseg + 1)]
    return Polyline(pts, radii)


def _laterals(branch, g, step, hang):
    """Alternating side shoots, longest near the trunk; some hang like a comb."""
    line, h = branch["line"], branch["h"]
    total = line.length
    out = []
    s = (0.10 + g.uniform(0.0, 0.04)) * total
    side = 1.0 if g.random() < 0.5 else -1.0
    j = 0
    while s < 0.95 * total:
        p, t, _ = line.at(s)
        frac = s / total
        ell = max(0.03, min(0.30, 0.48 * total) * (1.0 - frac) ** 0.5 * g.uniform(0.75, 1.2))
        droop = math.radians(6.0 + 22.0 * (1.0 - h)) + g.uniform(-0.30, 0.25)
        bend = (0.30, -0.22)
        hanging = g.random() < hang[0] + hang[1] * (1.0 - h)
        if hanging:
            droop = math.radians(g.uniform(hang[2], hang[3]))
            bend = (0.12, -0.35)
            low = p[2] - 0.25                 # never below the stand top
            if low < ell * math.sin(droop):
                droop = math.asin(_clamp(low / ell, 0.0, 1.0))
        r0 = 0.0012 + 0.0024 * min(1.0, ell / 0.25)
        tw = _twig(p, t, side, g.uniform(40.0, 78.0), droop, ell, max(3, int(ell / 0.03)),
                   r0, 0.4 * r0, bend)
        out.append({"line": tw, "order": 2, "h": h, "key": branch["key"] + (j,), "frac": frac,
                    "hanging": hanging})
        side = -side
        j += 1
        s += g.uniform(*step)
    return out


def _tertiaries(twig, g, step):
    """Short shoots along a lateral, alternating sides."""
    line, h = twig["line"], twig["h"]
    total = line.length
    out = []
    side = 1.0 if g.random() < 0.5 else -1.0
    s = (0.15 + g.uniform(0.0, 0.08)) * total
    j = 0
    while s < 0.86 * total:
        p, t, _ = line.at(s)
        frac = s / total
        ell = max(0.02, 0.46 * total * (1.0 - frac) ** 0.5 * g.uniform(0.75, 1.2))
        droop = math.radians(8.0 + 14.0 * (1.0 - h)) + g.uniform(-0.35, 0.35)
        tw = _twig(p, t, side, g.uniform(40.0, 70.0), droop, ell, 2, 0.0009, 0.0005, (0.25, -0.15))
        out.append({"line": tw, "order": 3, "h": h, "key": twig["key"] + (j,), "frac": frac})
        side = -side
        j += 1
        s += g.uniform(*step)
    return out


def _tufts(line, start, spacing, length, count, beta, tint0, slope, g, key):
    out = []
    total = line.length
    s = start * total + g.uniform(0.0, 0.5) * spacing
    i = 0
    while s < total - 0.25 * spacing:
        p, t, r = line.at(s)
        tip = total - s < 2.2 * spacing
        tint = _clamp(tint0 + slope * (s / total) + (0.15 if tip else 0.0) + g.uniform(-0.12, 0.12))
        out.append((p, t, r, min(spacing, total - s), length * (0.78 if tip else 1.0), count,
                    beta, tint, key + (i,)))
        s += spacing
        i += 1
    return out


def _clip(item, guard):
    """Cut a branch where it would enter the hero zone; None when nothing is left."""
    pts, radii = item["line"].points, item["line"].radii
    for i, (p, r) in enumerate(zip(pts, radii)):
        if guard.blocks(p, r + 0.004):
            if i < 3:
                return None
            item = dict(item)
            item["line"] = Polyline(pts[:i], radii[:i])
            return item
    return item


def _crown_profile(tufts, envelope, asym, zbin=0.04, nth=48):
    """Outer foliage radius near (z, azimuth) for laying the garland.

    Each (height, azimuth) cell keeps the 85th percentile radius of its tufts;
    a query takes the largest cell value within +-0.12 m and ``spread`` azimuth
    cells, so a wire crossing the gap between tiers rests on the tier tips.
    """
    grid = {}
    for t in tufts:
        p = t[0]
        th = math.atan2(p[1], p[0]) % TAU
        grid.setdefault((int(p[2] / zbin), int(th / TAU * nth) % nth), []).append(math.hypot(p[0], p[1]))
    cells = {}
    for key, vals in grid.items():
        if len(vals) >= 3:
            vals.sort()
            cells[key] = vals[int(0.85 * (len(vals) - 1))]

    def radius(z, th, spread=1):
        iz, it = int(z / zbin), int((th % TAU) / TAU * nth) % nth
        vals = [cells[k] for k in ((iz + a, (it + b) % nth) for a in range(-3, 4)
                                   for b in range(-spread, spread + 1)) if k in cells]
        return max(vals) if vals else envelope(z) * asym(th)
    return radius


def _seg_dist(p, a, b):
    ab = _sub(b, a)
    den = _dot(ab, ab)
    f = _clamp(_dot(_sub(p, a), ab) / den) if den > 0.0 else 0.0
    d = _sub(p, _add(a, _mul(ab, f)))
    return math.sqrt(_dot(d, d))


def hero_layout(center, radius, hang_twig_r=TWIG_AT_HANG):
    """Vertical stack of the hero: ball, cap, carrier twig axis (local).

    The hang height is the one of rounds 2-4 (ring and cord lengths), so the
    carrier and the crown around the ball keep their place; round 5 hangs
    the ball there on a wire hook and an eyelet (see _hero_buffer).
    """
    top = center[2] + radius
    cap_top = top + CAP[0]
    seat = center[2] + math.sqrt((radius + CAP_BEAD[1] - PRESS) ** 2 - CAP_BEAD[0] ** 2)
    ring_top = (cap_top + RING[0] * 0.75) + RING[0] + RING[1]      # same float steps as round 4
    twig_axis = ring_top + CORD[0] + hang_twig_r
    return {"center": center, "radius": radius, "stretch": 1.0, "kind": "polished",
            "cap": (seat, cap_top), "hang": (center[0], center[1], twig_axis)}


def branch_units(branches, twigs, small):
    """Branch units of the near layer: a primary axis with its own needles, a
    lateral with its short shoots, a short shoot of the trunk."""
    units = {}
    for b in branches:
        units[("axis",) + tuple(b["key"])] = [b]
    for t in twigs:
        units[unit_of(t["key"])] = [t]
    for t in small:
        units.setdefault(unit_of(t["key"]), []).append(t)
    return units


def unit_of(item_key):
    """Branch unit of an item (or of a tuft through its item key)."""
    k = tuple(item_key)
    if k[0] == 77:
        return ("shoot", 77, k[1])
    if len(k) == 2:
        return ("axis",) + k
    return ("lateral",) + k[:3]


def _clip_length(p, q, cam, near=0.05):
    """Visible length of segment p-q on the image (share of its width)."""
    eye, fwd, right, up, shift, k, lo, hi = cam
    dp, dq = _sub(p, eye), _sub(q, eye)
    zp, zq = _dot(dp, fwd), _dot(dq, fwd)
    if zp < near and zq < near:
        return 0.0
    if zp < near:
        dp, zp = _add(dp, _mul(_sub(dq, dp), (near - zp) / (zq - zp))), near
    elif zq < near:
        dq, zq = _add(dq, _mul(_sub(dp, dq), (near - zq) / (zp - zq))), near
    aspect = 16.0 / 9.0
    x0, y0 = 0.5 - shift + _dot(dp, right) * k / zp, 0.5 - _dot(dp, up) * k * aspect / zp
    x1, y1 = 0.5 - shift + _dot(dq, right) * k / zq, 0.5 - _dot(dq, up) * k * aspect / zq
    dx, dy = x1 - x0, y1 - y0
    t0, t1 = 0.0, 1.0
    for pp, qq in ((-dx, x0 - lo), (dx, hi - x0), (-dy, y0), (dy, 1.0 - y0)):
        if pp == 0.0:
            if qq < 0.0:
                return 0.0
        elif pp < 0.0:
            t0 = max(t0, qq / pp)
        else:
            t1 = min(t1, qq / pp)
    return (t1 - t0) * math.hypot(dx, dy / aspect) if t1 > t0 else 0.0


def shot_cameras(spec, pose, frames):
    """Per frame: eye, axes, shift, scale and the image span where the home
    stage is drawn (the whole width after the hold); None when it is off."""
    c = continuity(spec)
    hold = c["marks"]["hold"]
    edges = spec["panes"]["edges"]
    out = []
    for f in frames:
        eye, fwd, shift, lens, _ = camera_at(f, spec, pose)
        right, up = camera_axes(fwd)
        lo, hi = 0.0, 1.0
        if f <= hold:                                   # the tree is only drawn in the home pane
            x, y, _, sh = pose(f)
            k0 = spec["camera"]["lens"] / (-y * spec["camera"]["sensor"])
            lo = _clamp(0.5 - sh + (edges[3] - x) * k0)
            hi = _clamp(0.5 - sh + (edges[4] - x) * k0)
        out.append(None if hi <= lo else (eye, fwd, right, up, shift, lens / spec["camera"]["sensor"], lo, hi))
    return out


def rank_branches(units, spec, pose, origin, count, width=960):
    """Branch units by their largest screen length over every frame 1..432.

    A coarse pass on every sixth frame keeps four times ``count`` candidates,
    the fine pass measures them on every frame.  Returns (px at ``width``,
    frame, unit) from the longest; lengths are those of each unit's own axis.
    """
    last = continuity(spec)["marks"]["closeup_last"]

    def longest(line, cams, frames):
        pts = [_add(q, origin) for q in line.points]
        best = (0.0, 0)
        for f, cam in zip(frames, cams):
            if cam is not None:
                length = sum(_clip_length(a, b, cam) for a, b in zip(pts, pts[1:]))
                if length > best[0]:
                    best = (length, f)
        return best
    coarse = list(range(1, last + 1, 6)) + [last]
    cams = shot_cameras(spec, pose, coarse)
    first = sorted(((longest(items[0]["line"], cams, coarse)[0], key) for key, items in units.items()), reverse=True)
    keep = [key for _, key in first[:4 * count]]
    fine = list(range(1, last + 1))
    cams = shot_cameras(spec, pose, fine)
    ranked = []
    for key in keep:
        length, f = longest(units[key][0]["line"], cams, fine)
        ranked.append((length * width, f, key))
    ranked.sort(key=lambda r: (-r[0], r[2]))
    return ranked


def tree_model(seed, front=-math.pi / 2, period=4.8, spec=None, density=None, cams=None, pose=None):
    """Spruce skeleton, needle tufts, garland path, bulbs and ornaments (local)."""
    H = tree_height(spec)
    rmax = tree_radius(spec)
    tc = tree_center(spec)
    hero_w, hero_r = hero_ball(spec)
    hero = hero_layout((hero_w[0] - tc[0], hero_w[1] - tc[1], hero_w[2] - tc[2]), hero_r)
    dens = dict(DENSITY)
    dens.update(density or {})
    sp = spec or {"continuity": FALLBACK, "panes": {"edges": [-4.8, 4.8]}, "room": {"z": [0.0, 3.1]},
                  "camera": {"lens": 32, "sensor": 36}}
    if cams is None or pose is None:
        contract = load_contract()
        pose = pose or contract.pose
        cams = cams if cams is not None else hero_cameras(sp, contract)
    guard = Guard(hero["center"], hero_r, cams)
    halo = Halo(hero["center"], hero_r, halo_views(sp, pose, tc))
    cord = (_add(hero["center"], (0.0, 0.0, hero["radius"])), hero["hang"])
    turned = {}

    def settle(items, order):
        """Round 4: local twigs that touch the halo turn about their base."""
        reach = 0.8 * dens["tufts"][order][2]
        out = []
        for it in items:
            if min(math.dist(q, hero["center"]) for q in it["line"].points) < 0.40:
                it, angle = _halo_turn(it, halo, guard, cord, reach)
                if angle != 0.0:
                    turned[it["key"]] = angle
            out.append(it)
        return out

    def rnd(*key):
        return Stream(seed, "09-tree", *key)

    g = rnd("trunk")
    lean_dir = g.uniform(0.0, TAU)
    lean_mag = g.uniform(0.016, 0.026)
    wig_dir = lean_dir + g.uniform(1.2, 1.9)
    wig_phase = g.uniform(0.0, TAU)

    def axis(z):
        h = _clamp(z / H)
        lean = lean_mag * h ** 1.7
        wig = 0.007 * h * math.sin(TAU * 1.4 * h + wig_phase)
        return (lean * math.cos(lean_dir) + wig * math.cos(wig_dir),
                lean * math.sin(lean_dir) + wig * math.sin(wig_dir), z)

    def trunk_r(z):
        return 0.0032 + 0.041 * max(0.0, 1.0 - z / H) ** 0.95

    crown_base, top_whorl = 0.42, H - 0.27
    span = top_whorl - crown_base
    full_side = front - math.radians(70.0)
    flat_side = front + math.radians(35.0) + g.uniform(-0.25, 0.25)

    def envelope(z):
        return 0.69 * max(0.0, (H - z) / (H - 0.30)) ** 0.93

    def asym(th):
        return 1.0 + 0.12 * math.cos(th - full_side) + 0.05 * math.cos(2.0 * (th - flat_side))

    def hfrac(z):
        return _clamp((z - crown_base) / span)

    # Irregular tiers: spacing shrinks upward with +-28 % noise per interval.
    n_whorls = dens["whorls"]
    gz = rnd("whorl-heights")
    weights = [(1.0 - 0.40 * i / max(1, n_whorls - 2)) * gz.uniform(0.72, 1.28) for i in range(n_whorls - 1)]
    zs, acc = [crown_base], 0.0
    for w in weights:
        acc += w
        zs.append(crown_base + span * acc / sum(weights))

    trunk_pts = [axis(0.02 + (H - 0.012 - 0.02) * i / 47) for i in range(48)]
    trunk = Polyline(trunk_pts, [trunk_r(p[2]) for p in trunk_pts])

    branches = []
    lo, hi = dens["whorl_count"]
    for w, zw in enumerate(zs):
        gw = rnd("whorl", w)
        count = lo + gw.index(hi - lo + 1)
        theta0 = w * GOLDEN + gw.uniform(-0.3, 0.3)
        for k in range(count):
            gb = rnd("primary", w, k)
            theta = theta0 + TAU * k / count + gb.uniform(-0.24, 0.24)
            if 0 < w < n_whorls - 1 and gb.random() < 0.07:
                continue
            length = envelope(zw) * asym(theta) * gb.uniform(0.86, 1.06)
            if gb.random() < 0.08:
                length *= 0.68
            length = min(length, rmax - 0.06 - math.hypot(*axis(zw)[:2]))
            droop = 1.9 if hfrac(zw) < 0.22 and gb.random() < 0.35 else 1.0
            branches.append(_primary(axis, trunk_r, zw, theta, length, hfrac(zw), gb, (w, k), droop=droop))
        if w < n_whorls - 1:
            ilo, ihi = dens["inter_count"]
            for k in range(ilo + gw.index(ihi - ilo + 1)):
                gb = rnd("inter", w, k)
                zi = zw + (zs[w + 1] - zw) * gb.uniform(0.2, 0.8)
                theta = gb.uniform(0.0, TAU)
                length = envelope(zi) * asym(theta) * gb.uniform(0.55, 0.80)
                branches.append(_primary(axis, trunk_r, zi, theta, length, hfrac(zi), gb,
                                         (w, 10 + k), inter=True))
    branches = [b for b in (_clip(b, guard) for b in branches) if b is not None]
    carrier = _carrier(axis, trunk_r, hero["hang"], hfrac(hero["hang"][2]))
    branches.append(carrier)
    hero["dir"] = carrier["dir"]

    twigs = []
    for b in branches:
        for t in _laterals(b, rnd("lateral", *b["key"]), dens["lateral_step"], dens["hang"]):
            if _clip(t, guard) is t:
                twigs.append(t)
    # Short shoots straight from the trunk between whorls, as on a young spruce.
    per_m, s_lo, s_hi = dens["trunk_shoots"]
    gt = rnd("trunk-shoots")
    for j in range(int(per_m * span)):
        zt = crown_base + span * (j + gt.random()) / int(per_m * span)
        a = axis(zt)
        th = j * GOLDEN + gt.uniform(-0.4, 0.4)
        out = (math.cos(th), math.sin(th), 0.0)
        p0 = _add(a, _mul(out, trunk_r(zt) * 0.8))
        shoot = {"line": _twig(p0, out, 1.0, 0.0, math.radians(gt.uniform(-15.0, 35.0)), gt.uniform(s_lo, s_hi),
                               3, 0.0016, 0.0008, (0.0, -0.2)),
                 "order": 3, "h": hfrac(zt), "key": (77, j), "frac": 0.0}
        if _clip(shoot, guard) is shoot:
            twigs.append(shoot)
    twigs = settle(twigs, 2)
    small = []
    for t in twigs:
        if t["line"].length > dens["tertiary_min"]:
            for s in _tertiaries(t, rnd("tertiary", *t["key"]), dens["tertiary_step"]):
                if _clip(s, guard) is s:
                    small.append(s)
    small = settle(small, 3)

    rules = dens["tufts"]
    leader_from = zs[-3] - 0.02
    leader = Polyline([p for p in trunk_pts if p[2] >= leader_from - 0.05],
                      [trunk_r(p[2]) for p in trunk_pts if p[2] >= leader_from - 0.05])
    raw = _tufts(leader, 0.05, *rules[0][1:], rnd("tufts", 0), (0,))
    for item in branches + twigs + small:
        raw += _tufts(item["line"], *rules[item["order"]], rnd("tufts", item["order"], *item["key"]),
                      (item["order"],) + item["key"])
    tufts = [t for t in raw if not guard.blocks(t[0], t[4] + 0.004)
             and _seg_dist(t[0], *cord) > 0.5 * t[4] + 0.006]
    # Close-up: drop the few tufts that would stand in front of the window
    # inside the reflection; the crown behind the ball is untouched.
    keepout = reflection_keepout(sp, pose)
    reach = 0.9 + hero_r + 0.05
    near = []
    kept = []
    for t in tufts:
        if math.dist(t[0], hero["center"]) < reach and any(_seg_dist(t[0], a, b) < t[4] + 0.010 for a, b in keepout):
            continue
        kept.append(t)
    window_pruned = len(tufts) - len(kept)
    tufts = kept
    if dens["needles"] == "rows" and spec is not None:
        # Close-up LOD: tufts around the ball that the last close-up camera sees
        # at or in front of the ball depth; the crown behind keeps its rows.
        eye, fwd, _, _, _ = camera_at(continuity(spec)["marks"]["closeup_last"], spec, pose)
        depth = lambda q: _dot(_sub(_add(q, tc), eye), fwd)
        d_ball = depth(hero["center"])
        near = [t for t in tufts if math.dist(t[0], hero["center"]) < NEAR_DETAIL[0]
                and depth(t[0]) - d_ball < NEAR_DETAIL[1]]

    # Needles of these tufts may still reach into the halo; tree_buffers combs them.
    combed = {t[-1] for t in tufts if math.dist(t[0], hero["center"]) < 0.40
              and halo.touches(t[0], t[3] + t[4])}
    # Round 5: and those that could reach the hook or the eyelet (within the
    # hook's swing around the plumb line), combed once the hook is built.
    hanger = {t[-1] for t in tufts if _seg_dist(t[0], *cord) < t[3] + t[4] + HOOK[1] + 0.006}
    # Round 5 near layer: branches by screen length, plus those around the ball.
    units = branch_units(branches, twigs, small)
    ranking = rank_branches(units, sp, pose, tc, NEAR_BRANCHES) if spec is not None else []
    chosen = {key for _, _, key in ranking[:NEAR_BRANCHES]} | {unit_of(t[-1][1:-1]) for t in near if t[-1][0]}
    near_items = [it for key in sorted(chosen) for it in units.get(key, [])]
    near_keys = {(it["order"],) + tuple(it["key"]) for it in near_items}
    near = [t for t in tufts if t[-1][:-1] in near_keys]
    near_small = [it for it in near_items if it in small]
    fine = set()
    if near:
        cams = [c for c in shot_cameras(sp, pose, range(1, continuity(sp)["marks"]["closeup_last"] + 1)) if c]
        for it in near_items:                       # bark sides from the largest radius on screen
            big = 0.0
            for q, r in zip(it["line"].points, it["line"].radii):
                q = _add(q, tc)
                for eye, fwd, right, up, shift, k, lo, hi in cams:
                    d = _sub(q, eye)
                    z = _dot(d, fwd)
                    if z > 0.05 and lo - 0.02 <= 0.5 - shift + _dot(d, right) * k / z <= hi + 0.02 \
                            and -0.04 <= 0.5 - _dot(d, up) * k * 16.0 / 9.0 / z <= 1.04:
                        big = max(big, r * k / z * 960.0)
            low = CARRIER_SIDES if it.get("carrier") else SHOOT_SIDES[it["order"]]
            need = math.pi / math.acos(1.0 - SHOOT_SAG / big) if big > SHOOT_SAG else 3.0
            it["sides"] = int(min(24, max(low, math.ceil(need))))
        for t in near:
            q = _add(t[0], tc)
            for eye, fwd, right, up, shift, k, lo, hi in cams:
                d = _sub(q, eye)
                z = _dot(d, fwd)
                if z > 0.05 and lo - 0.02 <= 0.5 - shift + _dot(d, right) * k / z <= hi + 0.02 \
                        and -0.04 <= 0.5 - _dot(d, up) * k * 16.0 / 9.0 / z <= 1.04 \
                        and t[4] * k / z * 960.0 >= NEAR_FINE_PX:
                    fine.add(t[-1])
                    break
    profile = _crown_profile(tufts, envelope, asym)
    hold_eye = _sub(camera_at(continuity(spec)["marks"]["hold"], sp, pose)[0], tc)
    wood_lines = [trunk] + [it["line"] for it in branches + twigs + near_small]
    shoots = Capsules.of([it["line"] for it in branches + twigs + small])
    garland, bulbs, laid = _garland(profile, tufts, axis, trunk_r, rnd("garland"), front, period, seed,
                                    guard, hero, hold_eye, shoots=shoots, wood=Capsules.of(wood_lines))
    matte = _ornaments(branches, garland, bulbs, front, rnd("ornaments"), trunk, profile, guard, hero, rmax)
    return {
        "trunk": trunk, "whorls": zs, "branches": branches, "twigs": twigs, "small": small,
        "tufts": tufts, "pruned_tufts": len(raw) - len(tufts), "window_pruned": window_pruned,
        "near_tufts": near, "near_ranking": ranking, "near_units": sorted(chosen), "near_items": near_items,
        "near_small": near_small, "near_fine": fine, "garland": garland, "bulbs": bulbs,
        "halo": halo, "halo_turned": turned, "halo_tufts": combed, "hanger_tufts": hanger,
        "garland_laid": laid, "ornaments": {"polished": hero, "matte": matte}, "front": front,
        "full_side": full_side, "needle_width": dens["needle_width"], "needle_mode": dens["needles"],
        "height": H, "radius": rmax,
    }


class Capsules:
    """Round segments (branch and shoot axes with radii) in a hash grid."""

    def __init__(self, segs, cell=0.03):
        self.segs, self.cell, self.grid = segs, cell, {}
        for i, (a, b, ra, rb) in enumerate(segs):
            r = max(ra, rb)
            lo = [math.floor((min(a[k], b[k]) - r) / cell) for k in range(3)]
            hi = [math.floor((max(a[k], b[k]) + r) / cell) for k in range(3)]
            for x in range(lo[0], hi[0] + 1):
                for y in range(lo[1], hi[1] + 1):
                    for z in range(lo[2], hi[2] + 1):
                        self.grid.setdefault((x, y, z), []).append(i)

    @classmethod
    def of(cls, items, cell=0.03):
        segs = []
        for line in items:
            pts, radii = line.points, line.radii
            segs += [(pts[i], pts[i + 1], radii[i], radii[i + 1]) for i in range(len(pts) - 1)]
        return cls(segs, cell)

    def near(self, p, reach):
        c = self.cell
        lo = [math.floor((p[k] - reach) / c) for k in range(3)]
        hi = [math.floor((p[k] + reach) / c) for k in range(3)]
        out = set()
        for x in range(lo[0], hi[0] + 1):
            for y in range(lo[1], hi[1] + 1):
                for z in range(lo[2], hi[2] + 1):
                    out.update(self.grid.get((x, y, z), ()))
        return out

    def axis_point(self, i, p):
        a, b, ra, rb = self.segs[i]
        ab = _sub(b, a)
        den = _dot(ab, ab)
        f = _clamp(_dot(_sub(p, a), ab) / den) if den > 0.0 else 0.0
        return _add(a, _mul(ab, f)), ra + (rb - ra) * f

    def clearance(self, p, reach=0.02):
        """Distance from p to the nearest capsule surface (negative inside), axis point, radius."""
        best = (float("inf"), None, 0.0)
        for i in self.near(p, reach):
            q, r = self.axis_point(i, p)
            c = math.dist(p, q) - r
            if c < best[0]:
                best = (c, q, r)
        return best

    def segment_clearance(self, p0, p1, reach=0.02):
        """Smallest surface distance of the segment p0-p1 to the capsules
        (radius taken at the closest point of each capsule axis)."""
        mid = _mul(_add(p0, p1), 0.5)
        best = float("inf")
        for i in self.near(mid, reach + 0.5 * math.dist(p0, p1)):
            a, b, ra, rb = self.segs[i]
            d, t = _seg_seg(p0, p1, a, b, with_t=True)
            best = min(best, d - (ra + (rb - ra) * t))
        return best


def _push_out(p, wood, margin):
    """Move p out of every capsule it is in: along the normal of the deepest
    one, then straight up if it lands in another (branch forks)."""
    for k in range(12):
        c, q, r = wood.clearance(p, 0.02)
        if q is None or c >= margin:
            return p
        d = _sub(p, q)
        n = math.sqrt(_dot(d, d))
        out = _mul(d, 1.0 / n) if n > 1e-9 and k < 6 else (0.0, 0.0, 1.0)
        p = _add(q, _mul(out, r + margin + 1e-5)) if k < 6 else _add(p, (0.0, 0.0, margin - c + 1e-5))
    return p


def _drape(guide, ramps, shoots, wood, guard, step=0.005, gap=0.03, reach=(0.035, 0.06)):
    """Lay the wire on real shoots: supports every ``gap`` along the guide, a
    light sag between them, and never through a branch.

    A support is the top of the shoot nearest the guide point, at most
    reach[0] aside and reach[1] below it, raised by the shoot and wire radii:
    the wire rests on the bark inside the needles.  Returns the path, ramp
    per point and the indices of the supports in the path.
    """
    line = Polyline(guide, [0.0] * len(guide))
    n = max(2, int(line.length / step))
    cum = line.cum
    path, ramp, pinned = [], [], []
    last = -gap
    side, drop = reach
    for i in range(n + 1):
        s = line.length * i / n
        p, _, _ = line.at(s)
        j = min(bisect.bisect_right(cum, s), len(ramps) - 1)
        path.append(p)
        ramp.append(ramps[j])
        pinned.append(False)
        if ramps[j] < 0.999 or s - last < gap:
            continue
        best = None
        for k in shoots.near(p, max(side, drop)):
            q, r = shoots.axis_point(k, p)
            top = (q[0], q[1], q[2] + r + WIRE_RADIUS)
            dh, dz = math.hypot(top[0] - p[0], top[1] - p[1]), p[2] - top[2]
            if dh > side or not -0.012 <= dz <= drop or guard.blocks(top, WIRE_RADIUS + 0.004):
                continue
            score = dh + 0.5 * abs(dz)
            if best is None or score < best[0]:
                best = (score, top)
        if best is not None:
            path[-1] = best[1]
            pinned[-1] = True
            last = s
    # Between supports the wire hangs straight with a small sag (5 % of the span).
    marks = [i for i, f in enumerate(pinned) if f]
    for a, b in zip(marks, marks[1:]):
        pa, pb = path[a], path[b]
        span = math.dist(pa, pb)
        for i in range(a + 1, b):
            t = (i - a) / (b - a)
            q = _add(pa, _mul(_sub(pb, pa), t))
            path[i] = (q[0], q[1], q[2] - 0.05 * span * 4.0 * t * (1.0 - t))
    # Round 5: the wire goes around every branch it meets, never through the
    # wood.  Points inside a branch move out (a light smoothing keeps the wire
    # stiff), then segments that still graze a branch get a point lifted out.
    margin = WIRE_RADIUS + 0.0002
    for _ in range(8):
        path = [_push_out(p, wood, margin) for p in path]
        for i in range(1, len(path) - 1):
            if not pinned[i]:
                path[i] = tuple(0.5 * path[i][k] + 0.25 * (path[i - 1][k] + path[i + 1][k]) for k in range(3))
    path = [_push_out(p, wood, margin) for p in path]
    for _ in range(6):
        out, flags, ramps2 = [path[0]], [pinned[0]], [ramp[0]]
        for i in range(1, len(path)):
            if math.dist(path[i - 1], path[i]) > 0.0005 and \
                    wood.segment_clearance(path[i - 1], path[i]) < WIRE_RADIUS - 1e-7:
                out.append(_push_out(_mul(_add(path[i - 1], path[i]), 0.5), wood, margin))
                flags.append(False)
                ramps2.append(ramp[i])
            out.append(path[i])
            flags.append(pinned[i])
            ramps2.append(ramp[i])
        if len(out) == len(path):
            break
        path, pinned, ramp = out, flags, ramps2
    # Drop points the wire does not need: the chord past them stays within
    # 0.3 mm of the dropped points and clear of the wood; supports stay.
    keep = [0]
    i = 1
    while i < len(path) - 1:
        j = i
        while j < len(path) - 1 and not pinned[j] and j - keep[-1] < 12:
            a, b = path[keep[-1]], path[j + 1]
            if max(_seg_dist(path[k], a, b) for k in range(keep[-1] + 1, j + 1)) > 0.0003 \
                    or wood.segment_clearance(a, b) < WIRE_RADIUS:
                break
            j += 1
        keep.append(j)
        i = j + 1
    if keep[-1] != len(path) - 1:
        keep.append(len(path) - 1)
    keep = sorted(set(keep))
    path, ramp, pinned = [path[k] for k in keep], [ramp[k] for k in keep], [pinned[k] for k in keep]
    return path, ramp, [i for i, f in enumerate(pinned) if f]


def _garland(profile, tufts, axis, trunk_r, g, front, period, seed, guard, hero, hold_eye=None,
             shoots=None, wood=None):
    """Spiral wire draped on the shoots, kept behind the hero, with bulbs.

    The guide spiral sits just inside the foliage surface; the wire rests on
    real shoots near it (supports), sags a little between them and never
    passes through wood.  Bulbs stand on the wire at supports only, so each
    one sits on a shoot among the needles; there are BULB_COUNT of them.
    """
    turns, z0, z1 = 6.0, 0.50, 2.08
    th0 = front + math.pi + g.uniform(-0.4, 0.4)
    support = math.radians(42.0)
    n = int(turns * 160)
    raw = []
    for i in range(n + 1):
        w = i / n
        th = th0 + TAU * turns * w
        f = ((th - th0) / support) % 1.0
        z = z0 + (z1 - z0) * w - 0.026 * math.sin(math.pi * f) ** 2
        raw.append([w, th, z, 0.88 * profile(z, th) - 0.02 * math.sin(math.pi * f)])
    for i, item in enumerate(raw):                # stiff wire: smooth the radius
        window = raw[max(0, i - 6):i + 7]
        item.append(sum(r[3] for r in window) / len(window))
    pts, ramps = [], []
    for w, th, z, _, radius in raw:
        ramp = _smooth(0.0, 0.035, w) * _smooth(1.0, 0.975, w)
        rt = trunk_r(z)
        rad = rt + (radius - rt) * ramp
        a = axis(z)
        p = [a[0] + rad * math.cos(th), a[1] + rad * math.sin(th), z]
        for _ in range(40):                       # pass behind the hero, never in front of it
            if not guard.blocks(p, WIRE_RADIUS + 0.004):
                break
            rad = max(rt, rad - 0.01)
            p = [a[0] + rad * math.cos(th), a[1] + rad * math.sin(th), z]
        pts.append(tuple(p))
        ramps.append(ramp)
    path, ramp, holds = _drape(pts, ramps, shoots, wood, guard)
    line = Polyline(path, [WIRE_RADIUS] * len(path))
    line.holds = holds
    laid = sum(line.cum[i + 1] - line.cum[i] for i in range(len(path) - 1)
               if shoots.clearance(path[i], 0.02)[0] < 0.012) / line.length
    # Bulbs stand on the wire at supports only (never in a free span), evenly
    # along the wire; the count stays BULB_COUNT, so the light is not multiplied.
    def free(i):
        p = path[i]
        if ramp[i] < 0.999 or math.dist(p, hero["center"]) <= BULB_HERO_GAP \
                or guard.blocks(p, BULB_SIZE[1] + 0.004):
            return False
        a = axis(p[2])
        stem = _unit(_add(_mul(_unit((p[0] - a[0], p[1] - a[1], 0.0)), 0.8), (0.0, 0.0, 0.6)))
        c = _add(p, _mul(stem, WIRE_RADIUS + BULB_SIZE[1] * 0.92))
        ends = (_add(c, _mul(stem, BULB_SIZE[0] - BULB_SIZE[1])), _add(c, _mul(stem, BULB_SIZE[1] - BULB_SIZE[0])))
        return wood.segment_clearance(*ends) > BULB_SIZE[0] + 0.0001
    ok = [i for i in holds if free(i)]
    spots = []
    if ok:
        s0, s1 = line.cum[ok[0]], line.cum[ok[-1]]
        count = min(BULB_COUNT, len(ok))
        used = set()
        for k in range(count):
            target = s0 + (s1 - s0) * (k + 0.5) / count
            i = min((i for i in ok if i not in used), key=lambda i: abs(line.cum[i] - target))
            used.add(i)
        spots = [path[i] for i in sorted(used)]
    # Lead groups: the bulbs nearest the hero on the camera side (A) and the
    # next ones (B).  A rises and B dips with equal and opposite power over
    # LEAD_FRAMES, so the eye is led to the ball while the total stays.
    team = [0] * len(spots)
    if hold_eye is not None:
        view = _unit(_sub(hold_eye, hero["center"]))
        seen = sorted((math.dist(p, hero["center"]), i) for i, p in enumerate(spots)
                      if _dot(_unit(_sub(p, hero["center"])), view) > -0.25)
        for rank, (_, i) in enumerate(seen[:LEAD_COUNTS[0] + LEAD_COUNTS[1]]):
            team[i] = 1 if rank < LEAD_COUNTS[0] else 2
    # Phases: per frequency and team, equally spaced phases dealt at random, so
    # every set of sine terms sums to zero and the garland has no common pulse.
    cycles = [BULB_CYCLES[Stream(seed, "09-bulb", i).index(len(BULB_CYCLES))] for i in range(len(spots))]
    for i, k in enumerate(team):
        if k:
            cycles[i] = (2, 3)[k - 1]
    phases = [0.0] * len(spots)
    for k in BULB_CYCLES:
        for side in (0, 1, 2):
            group = [i for i, c in enumerate(cycles) if c == k and team[i] == side]
            if not group:
                continue
            gk = Stream(seed, "09-bulb-phase", k, side)
            offset = gk.random()
            slots = list(range(len(group)))
            for j in range(len(slots) - 1, 0, -1):
                m = gk.index(j + 1)
                slots[j], slots[m] = slots[m], slots[j]
            for i, slot in zip(group, slots):
                phases[i] = TAU * (slot + offset) / len(group)
    bulbs = []
    for i, p in enumerate(spots):
        a = axis(p[2])
        out = _unit((p[0] - a[0], p[1] - a[1], 0.0))
        gb = Stream(seed, "09-bulb", i)
        gb.random()
        stem = _unit(_add(_mul(out, 0.8), (0.0, 0.0, 0.6)))
        bulbs.append({
            "center": _add(p, _mul(stem, WIRE_RADIUS + BULB_SIZE[1] * 0.92)),   # base on the wire
            "axis": stem,
            "omega": TAU * cycles[i] / period,
            "phase": phases[i],
            "base": gb.uniform(0.75, 1.0) * BULB_LEVEL[0],
            "kelvin": gb.uniform(*BULB_KELVIN),
            "team": team[i],
            "lead": 0.0,
            "calm": 1.0 if team[i] else 0.0,
        })
    a_sum = sum(b["base"] for b in bulbs if b["team"] == 1)
    b_sum = sum(b["base"] for b in bulbs if b["team"] == 2)
    for b in bulbs:
        if b["team"] == 1:
            b["lead"] = LEAD_GAIN
        elif b["team"] == 2 and b_sum:
            b["lead"] = -LEAD_GAIN * a_sum / b_sum
    return line, bulbs, laid


def lead_envelope(t, fps=60):
    """Lead weight at time t: 0, smooth rise to 1 by LEAD_FRAMES[1], 1 through
    the hold, smooth return to 0 over LEAD_FRAMES[2..3], then 0 again."""
    f0, f1, f2, f3 = (frame_time(f, fps) for f in LEAD_FRAMES)
    up = _smoothstep_unit(_clamp(t * (1.0 / (f1 - f0)) + (-f0 / (f1 - f0))))
    down = _smoothstep_unit(_clamp(t * (1.0 / (f3 - f2)) + (-f2 / (f3 - f2))))
    return up * (1.0 - down)


def bulb_level(bulb, t, fps=60):
    """Reference of the bulb shader: relative emission at time t (seconds)."""
    env = lead_envelope(t, fps)
    swing = math.sin(t * bulb["omega"] + bulb["phase"]) * ((bulb.get("calm", 0.0) * env) * -LEAD_CALM + 1.0)
    level = swing * BULB_LEVEL[1] + bulb["base"]
    return level * (bulb.get("lead", 0.0) * env + 1.0)


def _ornaments(branches, garland, bulbs, front, g, trunk, profile, guard, hero, rmax):
    """Matte balls on outer branch parts, clear of wood, wire, bulbs and the hero."""
    wire = garland.points
    wood = []
    for b in branches:
        pts, radii = b["line"].points, b["line"].radii
        wood.extend((pts[i], pts[i + 1], radii[i]) for i in range(len(pts) - 1))
    tpts = trunk.points
    wood.extend((tpts[i], tpts[i + 1], trunk.radii[i]) for i in range(len(tpts) - 1))
    cands = []
    for b in branches:
        if b.get("carrier"):
            continue
        line = b["line"]
        for frac in (0.66, 0.73, 0.80, 0.87):
            p, _, r = line.at(frac * line.length)
            cands.append((p, r, b, frac))
    placed = []

    def make(p, r, radius, stretch, hook):
        cap_h = 0.010
        top = p[2] - r - hook - cap_h
        return {"center": (p[0], p[1], top - radius * stretch * 0.96), "radius": radius,
                "stretch": stretch, "cap_top": top + cap_h, "cap_h": cap_h,
                "hang": (p[0], p[1], p[2] - r), "rim": top}

    def fits(o, gap):
        c, radius, st = o["center"], o["radius"], o["stretch"]
        rho = math.hypot(c[0], c[1])
        if rho + radius > rmax - 0.012 or rho < 0.16 or c[2] - radius * st < 0.36:
            return False
        if rho + radius < 0.8 * profile(c[2], math.atan2(c[1], c[0]), 4):
            return False                      # keep it at the foliage surface, visible
        if math.dist(c, hero["center"]) < hero["radius"] + radius * st + 0.15:
            return False                      # one accent: nothing crowds the hero
        if guard.blocks(c, radius * st + 0.01):
            return False
        for q in placed:
            if math.dist(c, q["center"]) < radius * st + q["radius"] * q["stretch"] + gap:
                return False
        reach = radius * st + 0.010
        for w in wire:
            if abs(w[2] - c[2]) < reach and math.dist(w, c) < reach:
                return False
        for b in bulbs:
            if math.dist(b["center"], c) < reach + BULB_SIZE[1]:
                return False
        for a, b, r in wood:
            if min(a[2], b[2]) - r > c[2] + radius * st or max(a[2], b[2]) + r < c[2] - radius * st:
                continue
            if _seg_dist(c, a, b) < radius * st + r + 0.004:
                return False
        return True

    scored = []
    for i, (p, r, b, frac) in enumerate(cands):
        th = math.atan2(p[1], p[0])
        weight = (0.30 + 0.70 * max(0.0, math.cos(th - front))) * (1.0 if p[2] < 1.6 else 0.6)
        scored.append((g.random() * weight, i))
    scored.sort(reverse=True)
    matte = []
    for _, i in scored:
        if len(matte) >= 18:
            break
        p, r, b, frac = cands[i]
        drop = g.random() < 0.2
        radius = (0.039 - 0.013 * b["h"]) * g.uniform(0.85, 1.12) * (0.85 if drop else 1.0)
        o = make(p, r, radius, 1.35 if drop else 1.0, g.uniform(0.022, 0.045))
        if not fits(o, 0.12):
            continue
        o["kind"] = "drop" if drop else "ball"
        matte.append(o)
        placed.append(o)
    # Balanced palette; neighbours closer than 0.35 m never share a colour.
    used = [0] * len(PALETTE)
    for o in matte:
        near = {q["palette"] for q in matte if "palette" in q and math.dist(q["center"], o["center"]) < 0.35}
        free = [k for k in range(len(PALETTE)) if k not in near] or list(range(len(PALETTE)))
        low = min(used[k] for k in free)
        pick = [k for k in free if used[k] == low]
        o["palette"] = pick[g.index(len(pick))]
        o["color"] = _linear(PALETTE[o["palette"]])
        used[o["palette"]] += 1
    return matte


# --------------------------------------------------------------------------
# Tree buffers
# --------------------------------------------------------------------------
def _needles(buf, tufts, seed, width):
    """Needles as thin triangles: root edge across the needle, tip outward.

    Needles circle the shoot by the golden angle; underside needles swing up
    and sideways like a spruce shoot.  The blade spans the needle and the
    direction around the shoot, so blades face outward like scales: coherent
    normals instead of random glints, and full width toward the viewer.
    """
    verts, faces = buf.verts, buf.faces
    tint = []
    first = len(faces)
    w_lo, w_hi = width
    for p, t, r, seg, nlen, count, beta, tnt, key in tufts:
        g = Stream(seed, "09-needles", *key)
        tx, ty, tz = t
        ux, uy, uz = (1.0, 0.0, 0.0) if abs(tz) > 0.95 else (0.0, 0.0, 1.0)
        d = ux * tx + uy * ty + uz * tz
        ux, uy, uz = ux - d * tx, uy - d * ty, uz - d * tz
        n = math.sqrt(ux * ux + uy * uy + uz * uz)
        ux, uy, uz = ux / n, uy / n, uz / n
        sx, sy, sz = ty * uz - tz * uy, tz * ux - tx * uz, tx * uy - ty * ux
        phi0 = g.random() * TAU
        for j in range(count):
            a = (j + 0.5) / count * seg
            phi = phi0 + j * GOLDEN
            c, s = math.cos(phi), math.sin(phi)
            rx, ry, rz = ux * c + sx * s, uy * c + sy * s, uz * c + sz * s
            if c < 0.0:
                k = -0.9 * c
                rx, ry, rz = rx + ux * k, ry + uy * k, rz + uz * k
                n = math.sqrt(rx * rx + ry * ry + rz * rz)
                rx, ry, rz = rx / n, ry / n, rz / n
            b = beta + g.uniform(-0.14, 0.14)
            cb, sb = math.cos(b), math.sin(b)
            dx, dy, dz = tx * cb + rx * sb, ty * cb + ry * sb, tz * cb + rz * sb
            ln = nlen * g.uniform(0.86, 1.12) * (0.85 if c < -0.3 else 1.0)
            ox = p[0] + tx * a + rx * r * 0.8
            oy = p[1] + ty * a + ry * r * 0.8
            oz = p[2] + tz * a + rz * r * 0.8
            # q = t x r is perpendicular to the needle; twist it a little about d
            qx, qy, qz = ty * rz - tz * ry, tz * rx - tx * rz, tx * ry - ty * rx
            n = math.sqrt(qx * qx + qy * qy + qz * qz)
            qx, qy, qz = qx / n, qy / n, qz / n
            fx, fy, fz = dy * qz - dz * qy, dz * qx - dx * qz, dx * qy - dy * qx
            tw = g.uniform(-0.35, 0.35)
            hw = g.uniform(w_lo, w_hi)
            cw, sw = math.cos(tw) * hw, math.sin(tw) * hw
            ex, ey, ez = qx * cw + fx * sw, qy * cw + fy * sw, qz * cw + fz * sw
            base = len(verts)
            verts.append((ox - ex, oy - ey, oz - ez))
            verts.append((ox + ex, oy + ey, oz + ez))
            verts.append((ox + dx * ln, oy + dy * ln, oz + dz * ln))
            faces.append((base, base + 1, base + 2))
        tint.extend([tnt] * (3 * count))
    added = len(faces) - first
    buf.mats.extend([0] * added)
    buf.smooth.extend([True] * added)
    buf.attrs["09_tint"] = ("FLOAT", tint)


def _needle_rows(buf, tufts, seed, record=None):
    """Needles in four rows along each shoot segment, roots shared in a row.

    Every needle is one triangle from its root gap on the shoot to its tip.
    Rows sit at diagonal azimuths so a shoot reads as a brush from any side;
    underside rows swing up and sideways.  Needle length, spacing and angle
    vary per needle, so nothing is a uniformly thick blade.
    """
    verts, faces = buf.verts, buf.faces
    tint = []
    first = len(faces)
    for p, t, r, seg, nlen, count, beta, tnt, key in tufts:
        g = Stream(seed, "09-needles", *key)
        tx, ty, tz = t
        ux, uy, uz = (1.0, 0.0, 0.0) if abs(tz) > 0.95 else (0.0, 0.0, 1.0)
        d = ux * tx + uy * ty + uz * tz
        ux, uy, uz = ux - d * tx, uy - d * ty, uz - d * tz
        n = math.sqrt(ux * ux + uy * uy + uz * uz)
        ux, uy, uz = ux / n, uy / n, uz / n
        sx, sy, sz = ty * uz - tz * uy, tz * ux - tx * uz, tx * uy - ty * ux
        per_row = max(2, count // 4)
        phi0 = math.pi / 4 + g.uniform(-0.35, 0.35)
        for row in range(4):
            phi = phi0 + row * math.pi / 2
            c, s = math.cos(phi), math.sin(phi)
            rx, ry, rz = ux * c + sx * s, uy * c + sy * s, uz * c + sz * s
            if c < 0.0:
                k = -0.9 * c
                rx, ry, rz = rx + ux * k, ry + uy * k, rz + uz * k
                n = math.sqrt(rx * rx + ry * ry + rz * rz)
                rx, ry, rz = rx / n, ry / n, rz / n
            b_row = beta + g.uniform(-0.12, 0.12)
            cuts = [0.0]
            for _ in range(per_row):
                cuts.append(cuts[-1] + g.uniform(0.75, 1.25))
            cuts = [v * seg / cuts[-1] for v in cuts]
            ox, oy, oz = p[0] + rx * r * 0.8, p[1] + ry * r * 0.8, p[2] + rz * r * 0.8
            base = len(verts)
            for a in cuts:
                verts.append((ox + tx * a, oy + ty * a, oz + tz * a))
            short = 0.85 if c < -0.3 else 1.0
            for i in range(per_row):
                mid = 0.5 * (cuts[i] + cuts[i + 1]) + g.uniform(-0.15, 0.15) * (cuts[i + 1] - cuts[i])
                b = b_row + g.uniform(-0.08, 0.08)
                cb, sb = math.cos(b), math.sin(b)
                ln = nlen * g.uniform(0.80, 1.15) * short
                verts.append((ox + tx * mid + (tx * cb + rx * sb) * ln,
                              oy + ty * mid + (ty * cb + ry * sb) * ln,
                              oz + tz * mid + (tz * cb + rz * sb) * ln))
                faces.append((base + i, base + i + 1, base + per_row + 1 + i))
                tint.append(tnt)
                if record is not None:
                    record.append(((base + i, base + i + 1), (base + per_row + 1 + i,)))
    added = len(faces) - first
    buf.mats.extend([0] * added)
    buf.smooth.extend([True] * added)
    buf.face_attrs.setdefault("09_tint", ("FLOAT", []))[1].extend(tint)


def _needles_near(buf, tufts, seed, record=None, fine=()):
    """Curved, tapering four-sided needles of the near branches (round 5).

    The count per tuft follows the silhouette of the flat rows it replaces:
    on average a needle covers NEAR_DENSITY times its width, so
    seg * sin(beta) / (NEAR_DENSITY * width) needles cover what the rows do.
    Every needle has its own age (older toward the shoot base: darker,
    longer, thicker, more spread), tilt, thickness, roll and a forward and
    upward bend resolved by three rhombic rings; its root sits in the bark,
    so the brown shoot shows between the needle bases.  Face attributes
    09_tint and 09_age feed the near needle material.
    """
    verts, faces = buf.verts, buf.faces
    tint, ages = [], []
    first = len(faces)
    w_mid = 0.5 * (NEAR_NEEDLE[0] + NEAR_NEEDLE[1])
    for p, t, r, seg, nlen, count, beta, tnt, key in tufts:
        g = Stream(seed, "09-needles-near", *key)
        n = max(8, int(round(seg * math.sin(beta) / (NEAR_DENSITY * 2.0 * w_mid))))
        rings = NEAR_RINGS[0 if key in fine else 1]
        nr = len(rings)
        up_ref = (1.0, 0.0, 0.0) if abs(t[2]) > 0.95 else (0.0, 0.0, 1.0)
        ux = _unit(_sub(up_ref, _mul(t, _dot(up_ref, t))))
        sx = _cross(t, ux)
        want = _unit(_add(t, (0.0, 0.0, 0.6)))
        phi0 = g.random() * TAU
        for j in range(n):
            a = (j + g.uniform(0.25, 0.75)) / n * seg
            c, s_ = math.cos(phi0 + j * GOLDEN), math.sin(phi0 + j * GOLDEN)
            radial = _add(_mul(ux, c), _mul(sx, s_))
            if c < 0.0:                                   # underside needles swing up and aside
                radial = _unit(_add(radial, _mul(ux, -0.9 * c)))
            age = _clamp(1.0 - tnt + g.uniform(-0.15, 0.15))
            b = beta + g.uniform(-0.22, 0.22) + 0.18 * (age - 0.5)
            d = _unit(_add(_mul(t, math.cos(b)), _mul(radial, math.sin(b))))
            ln = nlen * g.uniform(0.84, 1.10) * (0.86 + 0.14 * age) * (0.85 if c < -0.3 else 1.0)
            w = g.uniform(*NEAR_NEEDLE) * (0.9 + 0.2 * age)
            bend = g.uniform(*NEAR_BEND)
            lift = _sub(want, _mul(d, _dot(want, d)))
            lift = _unit(lift, _frame_for(d)[0])
            e1 = _unit(_cross(t, radial), _frame_for(d)[0])
            e1 = _unit(_sub(e1, _mul(d, _dot(e1, d))), _frame_for(d)[0])
            roll = g.uniform(0.0, math.pi / 2)
            ea0 = _add(_mul(e1, math.cos(roll)), _mul(_cross(d, e1), math.sin(roll)))
            root = _add(p, _add(_mul(t, a), _mul(radial, r * 0.85)))
            base = len(verts)
            for u, ha, hb in rings:
                q = _add(root, _add(_mul(d, ln * u), _mul(lift, ln * bend * u * u)))
                tg = _unit(_add(d, _mul(lift, 2.0 * bend * u)))
                ea = _unit(_sub(ea0, _mul(tg, _dot(ea0, tg))))
                eb = _cross(tg, ea)
                verts.extend([_add(q, _mul(ea, w * ha)), _add(q, _mul(eb, w * hb)),
                              _add(q, _mul(ea, -w * ha)), _add(q, _mul(eb, -w * hb))])
            verts.append(_add(root, _add(_mul(d, ln), _mul(lift, ln * bend))))
            tip = base + 4 * nr
            for ring in range(0, 4 * (nr - 1), 4):
                for k in range(4):
                    k1 = (k + 1) % 4
                    faces.append((base + ring + k, base + ring + k1, base + ring + 4 + k1, base + ring + 4 + k))
            last = base + 4 * (nr - 1)
            for k in range(4):
                faces.append((last + k, last + (k + 1) % 4, tip))
            tint.extend([tnt] * (4 * nr))
            ages.extend([age] * (4 * nr))
            if record is not None:
                record.append((tuple(range(base, base + 4)), tuple(range(base + 4, tip + 1))))
    added = len(faces) - first
    buf.mats.extend([1] * added)
    buf.smooth.extend([True] * added)
    buf.face_attrs.setdefault("09_tint", ("FLOAT", []))[1].extend(tint)
    data = buf.face_attrs.setdefault("09_age", ("FLOAT", []))[1]
    data.extend([0.0] * (len(faces) - len(data) - added))     # rows carry no age
    data.extend(ages)


def _needle_probe(root, pts):
    """Points that stand for a needle: its moving vertices and its axis."""
    tip = pts[-1]
    return list(pts) + [_add(root, _mul(_sub(tip, root), k)) for k in (0.35, 0.7)]


def _needle_line(verts, roots, movers):
    """Centre line of a recorded needle: root, the centre of each ring, tip."""
    pts = [verts[i] for i in movers]
    line = [tuple(sum(verts[i][k] for i in roots) / len(roots) for k in range(3))]
    for j in range(0, len(pts) - 1, 4):
        ring = pts[j:j + 4]
        line.append(tuple(sum(q[k] for q in ring) / len(ring) for k in range(3)))
    return line + [pts[-1]]


def clear_hanger(buf, record, keep, limit=85.0, step=5.0):
    """Round 5: needles that the hook or the eyelet would pierce are pressed
    aside about their root (up to ``limit``, as the wire pushes them along
    the bark), then shortened; returns counts.  Thick needles (4 vertices per
    ring) are tested as capsules of their half width, flat blades as lines."""
    verts = buf.verts
    turned = shortened = left = 0
    for roots, movers in record:
        line = _needle_line(verts, roots, movers) if len(movers) >= 5 else \
            [tuple(sum(verts[i][k] for i in roots) / len(roots) for k in range(3)), verts[movers[-1]]]
        half = 0.5 * max(math.dist(verts[roots[0]], verts[roots[2]]), 0.0) if len(roots) == 4 else 0.0002
        if not keep.crosses(line, half):
            continue
        root, pts = line[0], [verts[i] for i in movers]
        n = _unit(_sub(line[-1], root))
        target = keep.outward(root)
        axis = _cross(n, target)
        axis = _unit(axis) if _dot(axis, axis) > 1e-18 else _unit(_cross(n, (0.0, 0.0, 1.0)), (1.0, 0.0, 0.0))
        best = None
        a = step
        while a <= limit + 1e-9:
            moved = [_rotate(q, root, axis, math.radians(a)) for q in pts]
            test = [root] + [_rotate(q, root, axis, math.radians(a)) for q in line[1:]]
            if not keep.crosses(test, half):
                best = moved
                turned += 1
                break
            a += step
        if best is None:
            moved = [_rotate(q, root, axis, math.radians(limit)) for q in pts]
            for k in (0.7, 0.5, 0.35, 0.2):
                short = [_add(root, _mul(_sub(q, root), k)) for q in moved]
                test = [root] + [_add(root, _mul(_sub(_rotate(q, root, axis, math.radians(limit)), root), k))
                                 for q in line[1:]]
                if not keep.crosses(test, half):
                    best = short
                    shortened += 1
                    break
            else:
                left += 1
                best = [_add(root, _mul(_sub(q, root), 0.2)) for q in moved]
        for i, q in zip(movers, best):
            verts[i] = q
    return {"turned": turned, "shortened": shortened, "left": left}


def comb_needles(buf, record, halo):
    """Round 4: turn needles of the flagged tufts about their root, away from
    the hero, by the least angle (HALO_COMB) that takes them out of the halo.

    A needle whose root is too close keeps the full turn and is shortened
    toward its root, as if pressed against the shoot.  Returns the counts of
    turned, shortened and remaining needles.
    """
    step, limit = HALO_COMB
    verts = buf.verts
    turned = shortened = left = 0
    for roots, movers in record:
        root = tuple(sum(verts[i][k] for i in roots) / len(roots) for k in range(3))
        pts = [verts[i] for i in movers]
        if not any(halo.touches(q) for q in _needle_probe(root, pts)):
            continue
        n = _unit(_sub(pts[-1], root))
        target = halo.outward(root)
        axis = _cross(n, target)
        if _dot(axis, axis) < 1e-18:
            axis = _cross(n, (0.0, 0.0, 1.0)) if abs(n[2]) < 0.9 else _cross(n, (1.0, 0.0, 0.0))
        axis = _unit(axis)
        reach = min(limit, math.degrees(math.acos(_clamp(_dot(n, target), -1.0, 1.0))))
        best = None
        a = min(step, reach)
        while a <= reach + 1e-9:
            new = [_rotate(q, root, axis, math.radians(a)) for q in pts]
            best = new
            if not any(halo.touches(q) for q in _needle_probe(root, new)):
                break
            a += step
        else:
            best = None
        if best is not None:
            turned += 1
        else:
            bent = [_rotate(q, root, axis, math.radians(reach)) for q in pts]
            for k in (0.7, 0.5, 0.35):
                best = [_add(root, _mul(_sub(q, root), k)) for q in bent]
                if not any(halo.touches(q) for q in _needle_probe(root, best)):
                    shortened += 1
                    break
            else:
                left += 1
        for i, q in zip(movers, best):
            verts[i] = q
    return {"turned": turned, "shortened": shortened, "left": left}


class Keepout:
    """Tubes around the hook and eyelet wires that needles keep out of.

    Same interface as Halo for comb_needles: touches(p) and outward(p).
    """

    def __init__(self, lines, clearance=0.0004):
        self.segs = [(a, b, r + clearance) for pts, r in lines for a, b in zip(pts, pts[1:])]
        reach = max(r for _, _, r in self.segs)
        pts = [q for a, b, _ in self.segs for q in (a, b)]
        self.lo = tuple(min(q[k] for q in pts) - reach for k in range(3))
        self.hi = tuple(max(q[k] for q in pts) + reach for k in range(3))

    def touches(self, p, extent=0.0):
        if any(p[k] < self.lo[k] - extent or p[k] > self.hi[k] + extent for k in range(3)):
            return False
        return any(_seg_dist(p, a, b) < r + extent for a, b, r in self.segs)

    def crosses(self, line, extent):
        """Does a needle (centre line, half thickness) come into the tubes?"""
        lo = [min(q[k] for q in line) - extent for k in range(3)]
        hi = [max(q[k] for q in line) + extent for k in range(3)]
        if any(hi[k] < self.lo[k] or lo[k] > self.hi[k] for k in range(3)):
            return False
        return any(_seg_seg(p0, p1, a, b) < r + extent for p0, p1 in zip(line, line[1:]) for a, b, r in self.segs)

    def outward(self, p):
        a, b, _ = min(self.segs, key=lambda s: _seg_dist(p, s[0], s[1]) - s[2])
        ab = _sub(b, a)
        den = _dot(ab, ab)
        q = _add(a, _mul(ab, _clamp(_dot(_sub(p, a), ab) / den) if den > 0.0 else 0.0))
        return _unit(_sub(p, q), (0.0, 0.0, 1.0))


def _cap(buf, o):
    c = o["center"]
    rim, top = o["rim"], o["cap_top"]
    rc = 0.27 * o["radius"]
    tube(buf, [(c[0], c[1], rim - 0.004), (c[0], c[1], top)], [rc, rc], 12, mat=1, end="flat")
    hang = o["hang"]
    if hang[2] - top > 0.002:
        tube(buf, [(c[0], c[1], top), hang], [0.0005, 0.0005], 4, mat=1, end=None)


def _arc(cx, cz, r, th0, th1, step=6.0, keys=()):
    """Points of a circle in a vertical (a, z) plane from th0 to th1 degrees,
    in either direction, at most ``step`` degrees apart, with every angle of
    ``keys`` (contact points) sampled exactly."""
    lo, hi = min(th0, th1), max(th0, th1)
    cuts = sorted({float(th0), float(th1)} | {float(k) for k in keys if lo < k < hi})
    if th1 < th0:
        cuts.reverse()
    out = []
    for a, b in zip(cuts, cuts[1:]):
        n = max(1, int(math.ceil(abs(b - a) / step)))
        for i in range(n):
            t = math.radians(a + (b - a) * i / n)
            out.append((cx + r * math.cos(t), cz + r * math.sin(t)))
    t = math.radians(th1)
    out.append((cx + r * math.cos(t), cz + r * math.sin(t)))
    return out


def _hermite(p0, t0, p1, t1, n):
    """Interior points of a cubic Hermite curve between two 2D points."""
    out = []
    for i in range(1, n):
        s = i / n
        h = (2 * s ** 3 - 3 * s * s + 1, s ** 3 - 2 * s * s + s, -2 * s ** 3 + 3 * s * s, s ** 3 - s * s)
        out.append(tuple(h[0] * a + h[1] * ta + h[2] * b + h[3] * tb for a, ta, b, tb in zip(p0, t0, p1, t1)))
    return out


def _plane_points(c, axis, pts):
    """3D points of (a, z) pairs in the vertical plane through c along a horizontal axis."""
    return [(c[0] + a * axis[0], c[1] + a * axis[1], z) for a, z in pts]


def _crimped_cap(buf, c, radius, mat=1):
    """Crimped sheet cap: rolled flange (bead) resting on the glass, a skirt
    with sharp crimp ribs that fade into a smooth shoulder, a domed top with
    the hole the eyelet legs pass through.  Returns the bead centre height
    and the hole radius."""
    ribs, per = CAP_RIBS
    segs = ribs * per
    top = c[2] + radius
    rb, bead = CAP_BEAD
    zb = c[2] + math.sqrt((radius + bead - PRESS) ** 2 - rb * rb)       # touches the glass
    torus(buf, (c[0], c[1], zb), (0.0, 0.0, 1.0), rb, bead, segs, 8, mat)
    hole = 2.0 * EYELET[0] + WIRE_PLAY
    joint = (rb - bead * math.sqrt(0.5), zb - top + bead * math.sqrt(0.5), 0.0)   # sheet leaves the bead
    profile = [joint] + list(CAP_PROFILE) + [(hole, CAP_PROFILE[-1][1], 0.0)]
    rings = []
    for r, dz, depth in profile:
        base = len(buf.verts)
        for k in range(segs):
            a = TAU * k / segs
            q = r + 0.5 * depth * (1.0 - 2.0 * abs(math.sin(0.5 * ribs * a)))   # ridge on the rib line
            buf.verts.append((c[0] + q * math.cos(a), c[1] + q * math.sin(a), top + dz))
        rings.append(base)
    for a, b in zip(rings, rings[1:]):
        for k in range(segs):
            k1 = (k + 1) % segs
            buf.face((a + k, a + k1, b + k1, b + k), mat)
    return zb, hole


def eyelet_line(hero):
    """Centre line (a, z) of the spring-wire eyelet in its plane along the carrier.

    The two legs are pinched side by side through the cap hole and splay
    under the cap top (hidden); above the cap they open into a round loop
    through smooth necks.  The loop top, sampled exactly, carries the ball.
    """
    re, R, neck, rise = EYELET
    c = hero["center"]
    top = c[2] + hero["radius"] + CAP[0]
    hc, zn = top + neck + rise, top + neck
    th = math.radians(-50.0)
    cr = (R * math.cos(th), hc + R * math.sin(th))
    k = math.dist((re, zn), cr)
    legs = [(re + 0.0017, top - 0.0024), (re + 0.0011, top - 0.0015), (re + 0.0002, top - 0.0007),
            (re, top - 0.0003), (re, zn)]
    side = legs + _hermite((re, zn), (0.0, k), cr, (-math.sin(th) * k, math.cos(th) * k), 6)
    loop = _arc(0.0, hc, R, -50.0, 230.0, 6.0, keys=(90.0,))
    return side + loop + [(-a, z) for a, z in reversed(side)]


def plane_section(verts, faces, origin, normal, axis):
    """(a, z) points where face edges cross the plane through ``origin``."""
    out = []
    for f in faces:
        for i in range(len(f)):
            p, q = verts[f[i]], verts[f[(i + 1) % len(f)]]
            dp, dq = _dot(_sub(p, origin), normal), _dot(_sub(q, origin), normal)
            if (dp < 0.0) != (dq < 0.0):
                x = _add(p, _mul(_sub(q, p), dp / (dp - dq)))
                out.append((_dot(_sub(x, origin), axis), x[2]))
    return out


def hook_line(hero, section):
    """Centre line (a, z) of the S-hook in the vertical plane across the carrier.

    Both bends are centred on the plumb line through the ball centre: the
    bottom bend carries the eyelet at its lowest point, the top bend comes
    down on the carrier section (its polygon in this plane) until the bark
    touches its inner side, pressed PRESS.  A straight shank joins the
    bends on their inner common tangent, as on a bent S-hook.
    """
    rh, rt, rb = HOOK
    re, R, neck, rise = EYELET
    c = hero["center"]
    hc = c[2] + hero["radius"] + CAP[0] + neck + rise
    low = hc + R - re - rh + PRESS
    zb = low + rb
    rin = rt - rh + PRESS
    zt, a_c, z_c = max((z - math.sqrt(rin * rin - a * a), a, z) for a, z in section if abs(a) < rin)
    span = zt - zb
    nz = (rt + rb) / span
    na = math.sqrt(1.0 - nz * nz)
    th_t = math.degrees(math.atan2(-nz, -na)) % 360.0
    th_b = math.degrees(math.atan2(nz, na))
    upper = _arc(0.0, zt, rt, HOOK_ENDS[0], th_t, 6.0, keys=(90.0,))
    lower = _arc(0.0, zb, rb, th_b, HOOK_ENDS[1] - 360.0, 6.0, keys=(-90.0,))
    p, q = upper[-1], lower[0]
    shank = [(p[0] + (q[0] - p[0]) * i / 8.0, p[1] + (q[1] - p[1]) * i / 8.0) for i in range(1, 8)]
    info = {"top_center": zt, "bottom_center": zb, "low": low, "span": span,
            "shank_tilt_deg": math.degrees(math.asin(nz)),
            "support": (a_c, z_c), "support_angle_deg": math.degrees(math.asin(abs(a_c) / rin))}
    return upper + shank + lower, info


def _polyline_gap(a, b):
    """Smallest distance between two 3D polylines (segment pairs)."""
    best = float("inf")
    for p0, p1 in zip(a, a[1:]):
        for q0, q1 in zip(b, b[1:]):
            best = min(best, _seg_seg(p0, p1, q0, q1))
    return best


def _seg_seg(p0, p1, q0, q1, with_t=False):
    """Closest distance of segments p0-p1 and q0-q1 (and the parameter on q)."""
    d1, d2, r = _sub(p1, p0), _sub(q1, q0), _sub(p0, q0)
    a, e, f = _dot(d1, d1), _dot(d2, d2), _dot(d2, r)
    c, b = _dot(d1, r), _dot(d1, d2)
    den = a * e - b * b
    s = _clamp((b * f - c * e) / den) if den > 1e-24 else 0.0
    t = (b * s + f) / e if e > 1e-24 else 0.0
    if t < 0.0:
        t, s = 0.0, _clamp(-c / a) if a > 1e-24 else 0.0
    elif t > 1.0:
        t, s = 1.0, _clamp((b - c) / a) if a > 1e-24 else 0.0
    d = math.dist(_add(p0, _mul(d1, s)), _add(q0, _mul(d2, t)))
    return (d, t) if with_t else d


def _hero_buffer(hero, hang, section):
    """Gold ball with its hanger chain: crimped cap, eyelet and wire hook.

    ``section`` is the carrier polygon in the hook plane (a across the
    carrier, z), from the scaled wood mesh.  The chain gaps are measured on
    the built centre lines and stored in hero["chain"] (metres, negative
    when the parts press into each other).
    """
    buf = Buf(PREFIX + "ornament_polished")
    c, r = hero["center"], hero["radius"]
    parts = {}

    def part(name, first):
        parts[name] = (first, len(buf.faces))
    first = len(buf.faces)
    sphere(buf, c, r, 1.0, HERO_SEGMENTS[0], HERO_SEGMENTS[1], 0)
    part("ball", first)
    first = len(buf.faces)
    zb, hole = _crimped_cap(buf, c, r)
    part("cap", first)
    across = (-math.sin(hero["dir"]), math.cos(hero["dir"]), 0.0)
    along = (math.cos(hero["dir"]), math.sin(hero["dir"]), 0.0)
    eye = _plane_points(c, along, eyelet_line(hero))
    first = len(buf.faces)
    tube(buf, eye, [EYELET[0]] * len(eye), WIRE_SIDES, mat=1, end="flat", start="flat")
    part("eyelet", first)
    flat, info = hook_line(hero, section)
    hook = _plane_points(c, across, flat)
    first = len(buf.faces)
    tube(buf, hook, [HOOK[0]] * len(hook), WIRE_SIDES, mat=1, end="flat", start="flat")
    part("hook", first)
    hero["parts"] = parts
    rin = HOOK[1] - HOOK[0]
    press = max(math.hypot(a, z - info["top_center"]) - rin for a, z in section if z > info["top_center"])
    a_c, z_c = info["support"]
    hero["hook"], hero["eyelet"] = hook, eye
    hero["chain"] = {
        "support_gap": -press,                                   # hook inner side to carrier bark
        "hook_eyelet_gap": _polyline_gap(hook, eye) - HOOK[0] - EYELET[0],
        "eyelet_hole_play": hole - 2.0 * EYELET[0],              # legs in the cap hole
        "cap_glass_gap": math.dist((0.0, zb), (CAP_BEAD[0], c[2])) - r - CAP_BEAD[1],
        "plumb_offset": abs(a_c),                                # support contact from the plumb line
        "support_angle_deg": info["support_angle_deg"],
        "shank_tilt_deg": info["shank_tilt_deg"], "hook_span": info["span"],
        "support_point": _plane_points(c, across, [(a_c, z_c)])[0],
        "hook_drop": info["top_center"] + HOOK[1] - (info["low"] - HOOK[2]),
    }
    hero["contact"] = hero["chain"]["support_point"]
    return buf.finish()


def hero_mass(radius):
    """Blown glass shell of the given radius plus its hardware, kg."""
    density, wall = HERO_GLASS
    return 4.0 * math.pi * radius * radius * wall * density + HARDWARE_KG


def carrier_load(model, scale_z=1.0, gravity=9.81):
    """Euler-Bernoulli check of the carrier under the ball; the ball stays put.

    The modelled carrier is the loaded shape: clamped at the trunk, tapered
    round section, the ball's weight at the hang point.  The unit-load
    integral gives how far the load bends it down at the hang point (and so
    how far it would spring up without the ball), the turn there, the
    bending stress against the strength of fresh branch wood, and whether
    the hook can stay on the bark (local low point or slope inside the
    friction cone).  Lengths in metres.
    """
    hero = model["ornaments"]["polished"]
    car = next(b for b in model["branches"] if b.get("carrier"))
    pts = [(p[0], p[1], p[2] * scale_z) for p in car["line"].points]
    radii = car["line"].radii
    hang = (hero["hang"][0], hero["hang"][1], hero["hang"][2] * scale_z)
    i_h = min(range(len(pts)), key=lambda i: math.dist(pts[i], hang))
    force = hero_mass(hero["radius"]) * gravity
    modulus, strength, friction = WOOD
    sag = turn = stress = 0.0
    for i in range(i_h):
        a, b = pts[i], pts[i + 1]
        ds = math.dist(a, b) / 16.0
        for k in range(16):
            f = (k + 0.5) / 16.0
            p = _add(a, _mul(_sub(b, a), f))
            r = radii[i] + (radii[i + 1] - radii[i]) * f
            lever = math.hypot(hang[0] - p[0], hang[1] - p[1])
            inertia = math.pi * r ** 4 / 4.0
            curve = force * lever / (modulus * inertia)
            sag += curve * lever * ds
            turn += curve * ds
            stress = max(stress, force * lever * r / inertia)

    def slope(p, q):
        return (q[2] - p[2]) / max(1e-12, math.hypot(q[0] - p[0], q[1] - p[1]))
    inward = slope(pts[i_h], pts[i_h - 1])                    # rise toward the trunk
    outward = slope(pts[i_h], pts[i_h + 1]) if i_h + 1 < len(pts) else -inward
    tip = pts[-1]
    beyond = math.hypot(tip[0] - hang[0], tip[1] - hang[1])
    return {"mass_kg": hero_mass(hero["radius"]), "force_n": force,
            "lever_m": math.hypot(hang[0] - pts[0][0], hang[1] - pts[0][1]),
            "root_moment_nm": force * math.hypot(hang[0] - pts[0][0], hang[1] - pts[0][1]),
            "sag_at_hang_m": sag, "sag_at_tip_m": sag + turn * beyond, "turn_deg": math.degrees(turn),
            "stress_max_pa": stress, "safety": strength / stress,
            "slopes_deg": (math.degrees(math.atan(inward)), math.degrees(math.atan(outward))),
            "seated": inward >= 0.0 and outward >= 0.0,
            "holds": (inward >= 0.0 and outward >= 0.0)
            or max(abs(inward), abs(outward)) <= friction}


def tree_buffers(model, seed, spec=None):
    """Mesh buffers in local tree space at the exact contract height.

    The tree (not the hero ball, fixed by spec) is scaled in z to end at the
    height; the hero hook is then hung on the scaled carrier mesh.
    """
    H = model.get("height", TREE_HEIGHT)
    rmax = model.get("radius", TREE_RADIUS)
    wood = Buf(PREFIX + "spruce_wood")
    tube(wood, model["trunk"].points, model["trunk"].radii, 12)
    young = wood.face_attrs.setdefault("09_young", ("FLOAT", []))[1]
    young.extend([0.0] * len(wood.faces))
    carrier = (0, 0)
    near_keys = {(it["order"],) + tuple(it["key"]) for it in model.get("near_items", [])}
    for item in model["branches"] + model["twigs"] + model.get("near_small", []):
        near = (item["order"],) + tuple(item["key"]) in near_keys
        sides = item.get("sides") or (CARRIER_SIDES if item.get("carrier")
                                      else (SHOOT_SIDES if near else {1: 6, 2: 4, 3: 3})[item["order"]])
        first = len(wood.faces)
        tube(wood, item["line"].points, item["line"].radii, sides)
        young.extend([{1: 0.3, 2: 0.7, 3: 1.0}[item["order"]]] * (len(wood.faces) - first))   # bark colour
        if item.get("carrier"):
            carrier = (first, len(wood.faces))

    needles = Buf(PREFIX + "spruce_needles")
    record = []
    if model.get("needle_mode", "rows") == "rows":
        near = model.get("near_tufts", [])
        own = {t[-1] for t in near}
        comb = model.get("halo_tufts", set()) | model.get("hanger_tufts", set())
        fine = model.get("near_fine", set())
        far = [t for t in model["tufts"] if t[-1] not in own]
        _needle_rows(needles, [t for t in far if t[-1] not in comb], seed)
        _needles_near(needles, [t for t in near if t[-1] not in comb], seed, fine=fine)
        _needle_rows(needles, [t for t in far if t[-1] in comb], seed, record)
        _needles_near(needles, [t for t in near if t[-1] in comb], seed, record=record, fine=fine)
    else:
        _needles(needles, model["tufts"], seed, model.get("needle_width", DENSITY["needle_width"]))

    stand = Buf(PREFIX + "spruce_stand")
    rings = ((0.0, 0.175), (0.19, 0.164), (0.20, 0.157))
    tube(stand, [(0.0, 0.0, z) for z, _ in rings], [r for _, r in rings], 48, end=None)
    top = len(stand.verts)
    for k in range(48):
        a = TAU * k / 48
        stand.verts.append((0.157 * math.cos(a), 0.157 * math.sin(a), 0.20))
    stand.verts.append((0.0, 0.0, 0.20))
    for k in range(48):
        stand.face((top + k, top + (k + 1) % 48, top + 48), 0, False)

    line, bulbs = model["garland"], model["bulbs"]
    wire = Buf(PREFIX + "garland_wire")
    tube(wire, line.points, line.radii, 5, end="flat", start="flat")

    lights = Buf(PREFIX + "garland_bulbs")
    for b in bulbs:
        start = len(lights.verts)
        ellipsoid_ico(lights, b["center"], b["axis"], BULB_SIZE[0], BULB_SIZE[1])
        lights.paint("09_bulb", "FLOAT_VECTOR", (b["omega"], b["phase"], b["base"]), start)
        lights.paint("09_kelvin", "FLOAT", b["kelvin"], start)
        lights.paint("09_lead", "FLOAT", b.get("lead", 0.0), start)
        lights.paint("09_calm", "FLOAT", b.get("calm", 0.0), start)

    matte = Buf(PREFIX + "ornaments_matte")
    for o in model["ornaments"]["matte"]:
        start = len(matte.verts)
        sphere(matte, o["center"], o["radius"], o["stretch"], 28, 14, 0)
        matte.paint("09_color", "FLOAT_COLOR", tuple(o["color"]) + (1.0,), start)
        _cap(matte, o)

    bufs = [wood, needles, stand, wire, lights, matte]
    for b in bufs:
        b.finish()
    zmax = max(v[2] for b in bufs for v in b.verts)
    rmax_now = max(math.hypot(v[0], v[1]) for b in bufs for v in b.verts)
    kz = H / zmax
    kr = min(1.0, (rmax - 0.003) / rmax_now)
    for b in bufs:
        b.verts = [(v[0] * kr, v[1] * kr, v[2] * kz) for v in b.verts]
    # Comb in the final (scaled) space: the halo is built on the true hero.
    combing = comb_needles(needles, record, model["halo"]) if record and model.get("halo") else {}
    hero = model["ornaments"]["polished"]
    hang = (hero["hang"][0] * kr, hero["hang"][1] * kr, hero["hang"][2] * kz)
    along = (math.cos(hero["dir"]), math.sin(hero["dir"]), 0.0)
    across = (-math.sin(hero["dir"]), math.cos(hero["dir"]), 0.0)
    near = [f for f in wood.faces[carrier[0]:carrier[1]] if math.dist(wood.verts[f[0]], hang) < 0.03]
    bufs.append(_hero_buffer(hero, hang, plane_section(wood.verts, near, hang, along, across)))
    # Round 5: needles pushed aside by the hook and the eyelet, like real ones.
    clear = clear_hanger(needles, record, Keepout([(hero["hook"], HOOK[0]), (hero["eyelet"], EYELET[0])])) \
        if record and hero.get("hook") else {}
    return {b.name: b for b in bufs}, {"scale_z": kz, "scale_r": kr, "combing": combing, "carrier_faces": carrier,
                                       "combing_hanger": clear}


def mesh_stats(buf):
    """Counts and an estimate of Blender mesh memory in bytes (SoA, 4.x/5.x).

    Data: positions 12 B/vertex, edges 8 B, corner vertex+edge 8 B, face
    offsets 4 B, sharp_face 1 B, material_index 4 B when used, attributes.
    Cache: vertex and face normals plus 12 B per loop triangle.
    """
    edges = set()
    corners = tris = 0
    for f in buf.faces:
        corners += len(f)
        tris += len(f) - 2
        for a, b in zip(f, f[1:] + f[:1]):
            edges.add((a, b) if a < b else (b, a))
    size = {"FLOAT": 4, "FLOAT_VECTOR": 12, "FLOAT_COLOR": 16}
    attr = sum(size[kind] * len(data) for kind, data in list(buf.attrs.values()) + list(buf.face_attrs.values()))
    nv, nf = len(buf.verts), len(buf.faces)
    data = 12 * nv + 8 * len(edges) + 8 * corners + 4 * (nf + 1) + nf + attr
    if any(buf.mats):
        data += 4 * nf
    return {"verts": nv, "edges": len(edges), "faces": nf, "tris": tris,
            "data_bytes": data, "cache_bytes": 12 * nv + 12 * nf + 12 * tris}


# --------------------------------------------------------------------------
# Blender layer
# --------------------------------------------------------------------------
def _sock(sockets, name, kind=None):
    """Socket by name or identifier; prefer an enabled one of the given type."""
    fallback = None
    for s in sockets:
        if s.name != name and getattr(s, "identifier", None) != name:
            continue
        if kind is not None and getattr(s, "type", kind) != kind:
            continue
        if getattr(s, "enabled", True):
            return s
        fallback = fallback or s
    if fallback is None:
        raise KeyError("socket %r not found" % name)
    return fallback


def _set(node, names, value):
    for name in names:
        for s in node.inputs:
            if s.name == name:
                s.default_value = value
                return True
    return False


class _Graph:
    """Thin builder for node trees: math chains, links and layout."""

    def __init__(self, tree):
        self.tree = tree
        self.col = 0

    def node(self, kind, **props):
        n = self.tree.nodes.new(kind)
        n.location = (200.0 * (self.col % 14), -160.0 * (self.col // 14))
        self.col += 1
        for key, value in props.items():
            setattr(n, key, value)
        return n

    def link(self, a, b):
        self.tree.links.new(a, b)

    def feed(self, sock, value):
        if isinstance(value, (int, float)):
            sock.default_value = float(value)
        else:
            self.link(value, sock)

    def math(self, op, *args, clamp=False):
        n = self.node("ShaderNodeMath", operation=op, use_clamp=clamp)
        for i, v in enumerate(args):
            self.feed(n.inputs[i], v)
        return n.outputs[0]

    def vmath(self, op, a, b=None, scale=None):
        n = self.node("ShaderNodeVectorMath", operation=op)
        self.link(a, n.inputs[0])
        if b is not None:
            self.link(b, n.inputs[1])
        if scale is not None:
            _sock(n.inputs, "Scale").default_value = scale
        return _sock(n.outputs, "Vector")

    def smooth(self, u):
        return self.math("MULTIPLY", self.math("MULTIPLY", u, u), self.math("MULTIPLY_ADD", u, -2.0, 3.0))

    def separate(self, vector):
        n = self.node("ShaderNodeSeparateXYZ")
        self.link(vector, n.inputs[0])
        return _sock(n.outputs, "X"), _sock(n.outputs, "Y"), _sock(n.outputs, "Z")

    def combine(self, x, y, z):
        n = self.node("ShaderNodeCombineXYZ")
        for i, v in enumerate((x, y, z)):
            self.feed(n.inputs[i], v)
        return _sock(n.outputs, "Vector")

    def attribute(self, name):
        n = self.node("GeometryNodeInputNamedAttribute", data_type="FLOAT_VECTOR")
        _sock(n.inputs, "Name").default_value = name
        return self.separate(_sock(n.outputs, "Attribute", "VECTOR"))


def _time_driver(owner, path, fps):
    """Driver t = (frame - 1) / fps; a simple expression, no Python needed."""
    curve = owner.driver_add(path)
    curve.driver.type = "SCRIPTED"
    curve.driver.expression = "(frame - 1) / %s" % repr(float(fps))
    return curve


def _new_material(bpy, name, viewport):
    mat = bpy.data.materials.new(name)
    try:
        mat.use_nodes = True
    except (AttributeError, TypeError):
        pass
    mat.diffuse_color = viewport
    tree = mat.node_tree
    tree.nodes.clear()
    return mat, _Graph(tree)


def _principled(gr, color, rough, metal=0.0, spec=None):
    p = gr.node("ShaderNodeBsdfPrincipled")
    _set(p, ("Base Color",), tuple(color) + (1.0,))
    _set(p, ("Roughness",), rough)
    _set(p, ("Metallic",), metal)
    if spec is not None:
        _set(p, ("Specular IOR Level", "Specular"), spec)
    return p


def _output(gr, shader):
    out = gr.node("ShaderNodeOutputMaterial")
    gr.link(shader, _sock(out.inputs, "Surface"))


def _mix(gr, a, b, fac):
    m = gr.node("ShaderNodeMixShader")
    gr.feed(m.inputs[0], fac)
    gr.link(a, m.inputs[1])
    gr.link(b, m.inputs[2])
    return m.outputs[0]


def snow_fill(exposure):
    """Emission strength of the cold fill at a given exposure (EV)."""
    return SNOW_FILL * 2.0 ** (-exposure)


def snow_material(bpy, exposure=None):
    """Soft cold flakes: emissive fill, matte body, transparent rim."""
    exposure = FALLBACK["exposure_ev"] if exposure is None else exposure
    mat, gr = _new_material(bpy, PREFIX + "snow", (0.9, 0.92, 0.95, 1.0))
    p = _principled(gr, (0.80, 0.86, 0.95), 0.6)
    _set(p, ("Emission Color", "Emission"), SNOW_FILL_COLOR + (1.0,))
    _set(p, ("Emission Strength",), snow_fill(exposure))
    rim = gr.node("ShaderNodeLayerWeight")
    _sock(rim.inputs, "Blend").default_value = 0.5
    e0, e1, core = SNOW_EDGE
    edge = gr.smooth(gr.math("MULTIPLY_ADD", _sock(rim.outputs, "Facing"), 1.0 / (e1 - e0), -e0 / (e1 - e0),
                             clamp=True))
    clear = gr.node("ShaderNodeBsdfTransparent")
    _output(gr, _mix(gr, _sock(p.outputs, "BSDF"), _sock(clear.outputs, "BSDF"),
                     gr.math("MULTIPLY_ADD", edge, 1.0 - core, core)))
    return mat


def tree_materials(bpy, shared, fps):
    mats = {}
    mat, gr = _new_material(bpy, PREFIX + "needle", (0.03, 0.07, 0.03, 1.0))
    attr = gr.node("ShaderNodeAttribute", attribute_type="GEOMETRY", attribute_name="09_tint")
    ramp = gr.node("ShaderNodeValToRGB")
    elements = ramp.color_ramp.elements
    elements[0].position, elements[0].color = 0.0, (0.010, 0.026, 0.013, 1.0)
    elements[1].position, elements[1].color = 1.0, (0.046, 0.092, 0.036, 1.0)
    elements.new(0.55).color = (0.020, 0.050, 0.022, 1.0)
    gr.link(_sock(attr.outputs, "Fac"), _sock(ramp.inputs, "Fac"))
    # Shading normal leans toward the crown normal: soft volume, no needle glints.
    coords = gr.node("ShaderNodeTexCoord")
    x, y, _ = gr.separate(_sock(coords.outputs, "Object"))
    rr = gr.math("SQRT", gr.math("ADD", gr.math("MULTIPLY", x, x), gr.math("MULTIPLY", y, y)))
    crown = gr.vmath("NORMALIZE", gr.combine(x, y, gr.math("MULTIPLY_ADD", rr, 0.45, 0.05)))
    geo = gr.node("ShaderNodeNewGeometry")
    normal = gr.vmath("NORMALIZE", gr.vmath("ADD", gr.vmath("SCALE", crown, scale=0.6),
                                             gr.vmath("SCALE", _sock(geo.outputs, "Normal"), scale=0.4)))
    p = _principled(gr, (0.02, 0.05, 0.02), 0.62, spec=0.30)
    gr.link(_sock(ramp.outputs, "Color"), _sock(p.inputs, "Base Color"))
    gr.link(normal, _sock(p.inputs, "Normal"))
    tr = gr.node("ShaderNodeBsdfTranslucent")
    gr.link(_sock(ramp.outputs, "Color"), _sock(tr.inputs, "Color"))
    gr.link(normal, _sock(tr.inputs, "Normal"))
    _output(gr, _mix(gr, _sock(p.outputs, "BSDF"), _sock(tr.outputs, "BSDF"), 0.15))
    mats["needle"] = mat

    # Round 5 near needles: colour by age, translucent at the silhouette edges.
    mat, gr = _new_material(bpy, PREFIX + "needle_near", (0.03, 0.08, 0.03, 1.0))
    age = gr.node("ShaderNodeAttribute", attribute_type="GEOMETRY", attribute_name="09_age")
    ramp = gr.node("ShaderNodeValToRGB")
    elements = ramp.color_ramp.elements
    elements[0].position, elements[0].color = 0.0, (0.062, 0.120, 0.034, 1.0)    # this year's: light
    elements[1].position, elements[1].color = 1.0, (0.012, 0.030, 0.017, 1.0)    # old: dark blue-green
    elements.new(0.45).color = (0.026, 0.062, 0.026, 1.0)
    gr.link(_sock(age.outputs, "Fac"), _sock(ramp.inputs, "Fac"))
    p = _principled(gr, (0.03, 0.07, 0.03), 0.55, spec=0.35)
    gr.link(_sock(ramp.outputs, "Color"), _sock(p.inputs, "Base Color"))
    tr = gr.node("ShaderNodeBsdfTranslucent")
    gr.link(_sock(ramp.outputs, "Color"), _sock(tr.inputs, "Color"))
    edge = gr.node("ShaderNodeLayerWeight")
    _sock(edge.inputs, "Blend").default_value = 0.35
    rim = gr.math("POWER", _sock(edge.outputs, "Facing"), 1.5)
    young_lit = gr.math("MULTIPLY_ADD", _sock(age.outputs, "Fac"), -0.15, 0.40)  # young needles let more through
    _output(gr, _mix(gr, _sock(p.outputs, "BSDF"), _sock(tr.outputs, "BSDF"),
                     gr.math("MULTIPLY_ADD", rim, young_lit, 0.08, clamp=True)))
    mats["needle_near"] = mat

    mat, gr = _new_material(bpy, PREFIX + "bark", (0.1, 0.07, 0.05, 1.0))
    shoot = gr.node("ShaderNodeAttribute", attribute_type="GEOMETRY", attribute_name="09_young")
    tone = gr.node("ShaderNodeValToRGB")
    elements = tone.color_ramp.elements
    elements[0].position, elements[0].color = 0.0, (0.050, 0.034, 0.024, 1.0)     # old grey-brown bark
    elements[1].position, elements[1].color = 1.0, SHOOT_YOUNG + (1.0,)           # young shoot
    gr.link(_sock(shoot.outputs, "Fac"), _sock(tone.inputs, "Fac"))
    p = _principled(gr, (0.050, 0.034, 0.024), 0.80)
    gr.link(_sock(tone.outputs, "Color"), _sock(p.inputs, "Base Color"))
    _output(gr, _sock(p.outputs, "BSDF"))
    mats["bark"] = mat

    for key, color, rough, metal, view in (
            ("wire", (0.010, 0.018, 0.011), 0.42, 0.0, (0.02, 0.04, 0.02, 1.0)),
            ("gold", HERO_GOLD, HERO_ROUGHNESS, 1.0, (0.96, 0.76, 0.44, 1.0)),
            ("brass", (0.70, 0.48, 0.20), 0.26, 1.0, (0.7, 0.5, 0.2, 1.0)),
            ("cap_dull", (0.25, 0.18, 0.10), 0.55, 1.0, (0.25, 0.18, 0.1, 1.0))):
        mat, gr = _new_material(bpy, PREFIX + key, view)
        p = _principled(gr, color, rough, metal)
        if key == "gold":
            try:                               # F82 tint (colour socket since 4.0)
                _set(p, ("Specular Tint",), HERO_EDGE + (1.0,))
            except (TypeError, ValueError):
                pass
        _output(gr, _sock(p.outputs, "BSDF"))
        mats[key] = mat

    mat, gr = _new_material(bpy, PREFIX + "ornament_matte", (0.45, 0.35, 0.3, 1.0))
    attr = gr.node("ShaderNodeAttribute", attribute_type="GEOMETRY", attribute_name="09_color")
    p = _principled(gr, (0.4, 0.4, 0.4), 0.72, spec=0.28)
    gr.link(_sock(attr.outputs, "Color"), _sock(p.inputs, "Base Color"))
    _output(gr, _sock(p.outputs, "BSDF"))
    mats["matte"] = mat

    mat, gr = _new_material(bpy, PREFIX + "bulb", (1.0, 0.7, 0.4, 1.0))
    attr = gr.node("ShaderNodeAttribute", attribute_type="GEOMETRY", attribute_name="09_bulb")
    omega, phase, base = gr.separate(_sock(attr.outputs, "Vector"))
    kelvin = gr.node("ShaderNodeAttribute", attribute_type="GEOMETRY", attribute_name="09_kelvin")
    clock = gr.node("ShaderNodeValue", name="09_time", label="t = (frame - 1) / fps")
    wave = gr.math("SINE", gr.math("MULTIPLY_ADD", clock.outputs[0], omega, phase))
    lead = gr.node("ShaderNodeAttribute", attribute_type="GEOMETRY", attribute_name="09_lead")
    calm = gr.node("ShaderNodeAttribute", attribute_type="GEOMETRY", attribute_name="09_calm")
    f0, f1, f2, f3 = (frame_time(f, fps) for f in LEAD_FRAMES)
    up = gr.smooth(gr.math("MULTIPLY_ADD", clock.outputs[0], 1.0 / (f1 - f0), -f0 / (f1 - f0), clamp=True))
    down = gr.smooth(gr.math("MULTIPLY_ADD", clock.outputs[0], 1.0 / (f3 - f2), -f2 / (f3 - f2), clamp=True))
    env = gr.math("MULTIPLY", up, gr.math("SUBTRACT", 1.0, down))
    quiet = gr.math("MULTIPLY_ADD", gr.math("MULTIPLY", _sock(calm.outputs, "Fac"), env), -LEAD_CALM, 1.0)
    level = gr.math("MULTIPLY_ADD", gr.math("MULTIPLY", wave, quiet), BULB_LEVEL[1], base)
    factor = gr.math("MULTIPLY_ADD", _sock(lead.outputs, "Fac"), env, 1.0)
    body = gr.node("ShaderNodeBlackbody")
    gr.link(_sock(kelvin.outputs, "Fac"), _sock(body.inputs, "Temperature"))
    em = gr.node("ShaderNodeEmission")
    gr.link(_sock(body.outputs, "Color"), _sock(em.inputs, "Color"))
    gr.link(gr.math("MULTIPLY", gr.math("MULTIPLY", level, factor), BULB_STRENGTH), _sock(em.inputs, "Strength"))
    _output(gr, _sock(em.outputs, "Emission"))
    _time_driver(mat.node_tree, 'nodes["09_time"].outputs[0].default_value', fps)
    try:
        mat.cycles.emission_sampling = "FRONT"
    except (AttributeError, TypeError, ValueError):
        pass
    mats["bulb"] = mat

    if shared.get("oak") is not None:
        mats["oak"] = shared["oak"]
    else:
        mat, gr = _new_material(bpy, PREFIX + "oak_fallback", (0.32, 0.20, 0.11, 1.0))
        _output(gr, _sock(_principled(gr, (0.32, 0.20, 0.11), 0.6).outputs, "BSDF"))
        mats["oak"] = mat
    return mats


def _write_mesh(bpy, buf, materials):
    me = bpy.data.meshes.new(buf.name)
    me.from_pydata(buf.verts, [], buf.faces)
    for mat in materials:
        me.materials.append(mat)
    if buf.faces:
        if any(buf.mats):
            me.polygons.foreach_set("material_index", buf.mats)
        sharp = me.attributes.get("sharp_face") or me.attributes.new("sharp_face", "BOOLEAN", "FACE")
        sharp.data.foreach_set("value", [not s for s in buf.smooth])
    for domain, attrs in (("POINT", buf.attrs), ("FACE", buf.face_attrs)):
        for name, (kind, data) in attrs.items():
            attr = me.attributes.new(name, kind, domain)
            if kind == "FLOAT":
                attr.data.foreach_set("value", data)
            else:
                prop = "vector" if kind == "FLOAT_VECTOR" else "color"
                attr.data.foreach_set(prop, [c for v in data for c in v])
    me.update()
    return me


def _object(bpy, collection, name, data, location=(0.0, 0.0, 0.0)):
    ob = bpy.data.objects.new(name, data)
    ob.location = location
    collection.objects.link(ob)
    return ob


def _eye_graph(gr, frame, k):
    """snow_eye() in nodes: the eye position from the Scene Time frame."""
    tr = gr.math("MULTIPLY", gr.math("SUBTRACT", frame, 1.0), k["inv_span"], clamp=True)
    ur = gr.math("MULTIPLY_ADD", gr.math("SINE", gr.math("MULTIPLY", tr, TAU)), k["wob"], tr)
    sp = gr.math("SINE", gr.math("MULTIPLY", tr, math.pi))
    rail = (gr.math("MULTIPLY_ADD", ur, 7.96, -3.98),
            gr.math("MULTIPLY_ADD", gr.math("MULTIPLY", sp, sp), 0.12, k["cam_y"]),
            gr.math("MULTIPLY_ADD", sp, 0.042, k["cam_z"]))
    tc = gr.math("MULTIPLY", gr.math("SUBTRACT", frame, k["hold"]), k["inv_close"], clamp=True)
    cube = gr.math("MULTIPLY", gr.math("MULTIPLY", tc, tc), tc)
    u = gr.math("MULTIPLY", cube, gr.math("MULTIPLY_ADD", tc, gr.math("MULTIPLY_ADD", tc, 6.0, -15.0), 10.0))
    p = gr.math("MULTIPLY_ADD", gr.math("EXPONENT", gr.math("MULTIPLY", u, k["log_ratio"])), k["p_mul"], k["p_add"])
    sb = gr.math("SINE", gr.math("MULTIPLY", p, math.pi))
    bend = gr.math("MULTIPLY", sb, sb)
    a, ab, (dx, dz) = k["a"], k["ab"], k["arc"]
    close = (gr.math("MULTIPLY_ADD", bend, dx, gr.math("MULTIPLY_ADD", p, ab[0], a[0])),
             gr.math("MULTIPLY_ADD", p, ab[1], a[1]),
             gr.math("MULTIPLY_ADD", bend, dz, gr.math("MULTIPLY_ADD", p, ab[2], a[2])))
    w = gr.math("GREATER_THAN", frame, k["hold"])
    return tuple(gr.math("MULTIPLY_ADD", w, gr.math("SUBTRACT", q, r), r) for q, r in zip(close, rail))


def _snow_graph(bpy, layout, material, fps):
    """Closed-form flake motion; time from Scene Time, no inputs or drivers."""
    ng = bpy.data.node_groups.new(PREFIX + "snow_motion", "GeometryNodeTree")
    if hasattr(ng, "is_modifier"):
        ng.is_modifier = True
    ng.interface.new_socket(name="Geometry", in_out="INPUT", socket_type="NodeSocketGeometry")
    ng.interface.new_socket(name="Geometry", in_out="OUTPUT", socket_type="NodeSocketGeometry")
    gr = _Graph(ng)
    gin = gr.node("NodeGroupInput")
    gout = gr.node("NodeGroupOutput")
    clock = gr.node("GeometryNodeInputSceneTime")
    frame = _sock(clock.outputs, "Frame")
    time = gr.math("MULTIPLY", gr.math("SUBTRACT", frame, 1.0), 1.0 / fps)
    r0, r1 = layout["clear"]

    # Position: rest x0, y0 from the point, fall from per-flake attributes.
    rest = gr.node("GeometryNodeInputPosition")
    x0, y0, _ = gr.separate(_sock(rest.outputs, "Position"))
    h, sigma, radius = gr.attribute("09_snow_fall")
    ax, wx, px = gr.attribute("09_snow_sway_x")
    ay, wy, py = gr.attribute("09_snow_sway_y")
    s = gr.math("FRACT", gr.math("SUBTRACT", sigma, gr.math("MULTIPLY", time, 1.0 / layout["period"])))
    z = gr.math("MULTIPLY_ADD", h, s, SNOW_Z0)
    xb = gr.math("MULTIPLY_ADD", gr.math("MULTIPLY", gr.math("SUBTRACT", 0.5, s), h), SNOW_SLANT, x0)
    x = gr.math("MULTIPLY_ADD", gr.math("SINE", gr.math("MULTIPLY_ADD", time, wx, px)), ax, xb)
    y = gr.math("MULTIPLY_ADD", gr.math("SINE", gr.math("MULTIPLY_ADD", time, wy, py)), ay, y0)
    setpos = gr.node("GeometryNodeSetPosition")
    gr.link(_sock(gin.outputs, "Geometry"), _sock(setpos.inputs, "Geometry"))
    gr.link(gr.combine(x, y, z), _sock(setpos.inputs, "Position"))

    # Size: grow and shrink at the wrap and fade near the moving eye (rail up
    # to the hold, close-up after it).  These fields are evaluated on the moved
    # points, so the distance reads the new position.
    g1 = gr.smooth(gr.math("MULTIPLY", s, 1.0 / SNOW_FADE, clamp=True))
    g2 = gr.smooth(gr.math("MULTIPLY", gr.math("SUBTRACT", 1.0, s), 1.0 / SNOW_FADE, clamp=True))
    ex, ey, ez = _eye_graph(gr, frame, layout["eye"])
    moved = gr.node("GeometryNodeInputPosition")
    xm, ym, zm = gr.separate(_sock(moved.outputs, "Position"))
    dx = gr.math("SUBTRACT", xm, ex)
    dy = gr.math("SUBTRACT", ym, ey)
    dz = gr.math("SUBTRACT", zm, ez)
    dist = gr.math("SQRT", gr.math("ADD", gr.math("ADD", gr.math("MULTIPLY", dx, dx), gr.math("MULTIPLY", dy, dy)),
                                   gr.math("MULTIPLY", dz, dz)))
    g3 = gr.smooth(gr.math("MULTIPLY_ADD", dist, 1.0 / (r1 - r0), -r0 / (r1 - r0), clamp=True))
    size = gr.math("MULTIPLY", gr.math("MULTIPLY", g1, g2), g3)
    scale = gr.math("MULTIPLY", size, radius)
    keep = gr.math("GREATER_THAN", size, SNOW_KEEP)

    ico = gr.node("GeometryNodeMeshIcoSphere")
    _sock(ico.inputs, "Radius").default_value = 1.0
    _sock(ico.inputs, "Subdivisions").default_value = SNOW_SUBDIV
    smooth = gr.node("GeometryNodeSetShadeSmooth")
    gr.link(_sock(ico.outputs, "Mesh"), _sock(smooth.inputs, "Geometry"))
    setmat = gr.node("GeometryNodeSetMaterial")
    gr.link(_sock(smooth.outputs, "Geometry"), _sock(setmat.inputs, "Geometry"))
    _sock(setmat.inputs, "Material").default_value = material
    inst = gr.node("GeometryNodeInstanceOnPoints")
    gr.link(_sock(setpos.outputs, "Geometry"), _sock(inst.inputs, "Points"))
    gr.link(keep, _sock(inst.inputs, "Selection"))
    gr.link(_sock(setmat.outputs, "Geometry"), _sock(inst.inputs, "Instance"))
    gr.link(scale, _sock(inst.inputs, "Scale"))
    gr.link(_sock(inst.outputs, "Instances"), _sock(gout.inputs, "Geometry"))
    return ng


def build_snow(bpy, collection, spec, contract, material):
    layout = snow_layout(spec, contract.pose)
    flakes = snow_flakes(spec, layout)
    buf = Buf(PREFIX + "snow_points")
    for f in flakes:
        sig = f[4] - math.floor(f[4])
        buf.verts.append((f[1], f[2], f[3] * sig + SNOW_Z0))
    me = _write_mesh(bpy, buf, [])
    ids = me.attributes.new("id", "INT", "POINT")
    ids.data.foreach_set("value", [f[0] for f in flakes])
    for name, cols in (("09_snow_fall", (3, 4, 5)), ("09_snow_sway_x", (6, 7, 8)),
                       ("09_snow_sway_y", (9, 10, 11))):
        attr = me.attributes.new(name, "FLOAT_VECTOR", "POINT")
        attr.data.foreach_set("vector", [f[c] for f in flakes for c in cols])
    ob = _object(bpy, collection, PREFIX + "snow", me)
    mod = ob.modifiers.new(PREFIX + "snow_motion", "NODES")
    mod.node_group = _snow_graph(bpy, layout, material, spec["fps"])
    ob["09_seed"] = spec["seed"]
    ob["09_flakes"] = len(flakes)
    return ob


def build_tree(bpy, collection, spec, contract, mats):
    period = spec["frames"] / spec["fps"]
    model = tree_model(spec["seed"], front_azimuth(spec, contract), period, spec=spec,
                       cams=hero_cameras(spec, contract))
    bufs, _ = tree_buffers(model, spec["seed"], spec=spec)
    plan = (
        ("spruce_wood", [mats["bark"]]),
        ("spruce_needles", [mats["needle"], mats["needle_near"]]),
        ("spruce_stand", [mats["oak"]]),
        ("garland_wire", [mats["wire"]]),
        ("garland_bulbs", [mats["bulb"]]),
        ("ornaments_matte", [mats["matte"], mats["cap_dull"]]),
        ("ornament_polished", [mats["gold"], mats["brass"]]),
    )
    objects = []
    center = tree_center(spec)
    for key, materials in plan:
        buf = bufs[PREFIX + key]
        ob = _object(bpy, collection, PREFIX + key, _write_mesh(bpy, buf, materials), center)
        ob["09_seed"] = spec["seed"]
        ob["09_tris"] = sum(len(f) - 2 for f in buf.faces)
        objects.append(ob)
    # Anchors for the integrator's relief on the front hemisphere (read only;
    # the ball keeps the spec centre and radius, material 0 is its glass).
    hero = model["ornaments"]["polished"]
    ball, radius = hero_ball(spec)
    eye = camera_at(continuity(spec)["marks"]["closeup_last"], spec, contract.pose)[0]
    polished = objects[-1]
    polished["09_hero_center"] = tuple(ball)
    polished["09_hero_radius"] = radius
    polished["09_hero_front"] = _unit(_sub(eye, ball))
    polished["09_hook_contact"] = tuple(a + b for a, b in zip(hero["chain"]["support_point"], center))
    return objects


def build(ctx):
    """Create snow in every stage and the decorated spruce in home only."""
    bpy, spec, collection = ctx["bpy"], ctx["spec"], ctx["collection"]
    if ctx["stage"] not in spec["panes"]["states"]:
        raise ValueError("unknown stage %r" % ctx["stage"])
    contract = load_contract(ctx.get("root"))
    made = [build_snow(bpy, collection, spec, contract, snow_material(bpy, exposure_ev(ctx, spec)))]
    if ctx["stage"] == TREE_STAGE:
        mats = tree_materials(bpy, ctx.get("materials") or {}, spec["fps"])
        made += build_tree(bpy, collection, spec, contract, mats)
    return made
