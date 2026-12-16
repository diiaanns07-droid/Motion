"""09 · Spruce, needles, garland and exterior snow for the Motion shot.

build(ctx) is called once per clean stage state (see CLAUDE.md).

* Every stage: ``09_snow`` is a point mesh with stable ids and per-flake
  parameters.  A Geometry Nodes modifier computes each flake position in
  closed form from a driven Time input t = (frame - 1) / fps, where fps is
  spec.fps (60).  There is no simulation state, so playing forward, backward
  or rendering a single frame gives the same flakes, identical in all stages.
  Every flake, including its radius and sway, stays at y < -0.12.
* Home only: a compact asymmetric spruce with whorl and inter-whorl branches,
  laterals and twigs, needle tufts merged into one mesh, a stand, a garland
  wire with emissive micro bulbs twinkling with individual phases, matte
  ornaments and one polished ball.

The generators below never import bpy, so plain Python tests can run them.
Random values come from a counter-based hash of spec.seed and a stable key
per element, so an element keeps its values when counts change.
"""
import bisect
import importlib.util
import math
from pathlib import Path

PREFIX = "09_"
ROOT = Path(__file__).resolve().parents[2]
TAU = 2.0 * math.pi
GOLDEN = math.pi * (3.0 - math.sqrt(5.0))

# Tree contract from tasks/09-winter.md.  Local coordinates have the origin at
# the tree centre on the floor; objects are placed at TREE_CENTER.
TREE_STAGE = "home"
TREE_CENTER = (3.65, 2.75, 0.0)
TREE_HEIGHT = 2.36
TREE_RADIUS = 0.82

# Snow.  Positions are scene metres, the wrap box follows the camera rail.
SNOW_Y_LIMIT = -0.12          # nothing of a flake may reach this plane
SNOW_Y_MARGIN = 0.045         # centre limit = SNOW_Y_LIMIT - margin
SNOW_SWAY_Y = 0.018           # max sway towards the glass, < margin - radius
SNOW_RADIUS = (0.0012, 0.0032)
SNOW_SPEED = (0.50, 0.95)     # fall speed, m/s; one fall cycle per shot length
SNOW_DENSITY = (60.0, 20.0)   # flakes per m3 in front of / behind the camera
SNOW_SLANT = 0.10             # +X drift per metre of fall (light wind)
SNOW_FADE = 0.06              # part of the cycle used to grow and shrink
SNOW_KEEP = 0.02              # flakes under 2 % of their size are not instanced
SNOW_CLEAR = (0.22, 0.38)     # fade band added to the camera reach around its rail
SNOW_Z0 = 0.0                 # flakes land and vanish at terrace level

# Garland look.  Strength is scene-linear emission for local tuning.
WIRE_RADIUS = 0.0011
BULB_SPACING = 0.105
BULB_SIZE = (0.0026, 0.0040)  # radius across and along the bulb axis
BULB_STRENGTH = 240.0
BULB_LEVEL = (0.70, 0.30)     # level = base + swing * sin(omega * t + phase)
BULB_KELVIN = (2350.0, 2800.0)
NEEDLE_WIDTH = 0.0016         # half width of a needle blade at its root

# Matte palette as sRGB, converted to linear when stored.
PALETTE = (
    (0.86, 0.82, 0.72),   # ivory
    (0.50, 0.58, 0.46),   # sage
    (0.70, 0.38, 0.26),   # terracotta
    (0.45, 0.10, 0.13),   # burgundy
    (0.78, 0.60, 0.28),   # ochre
    (0.36, 0.45, 0.52),   # smoky blue
)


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
# Contract access
# --------------------------------------------------------------------------
def load_contract(root=None):
    """Load core/contract.py by path so the shared pose() is used as is."""
    path = Path(root or ROOT) / "core" / "contract.py"
    spec = importlib.util.spec_from_file_location("_motion_contract_09", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def frame_time(frame, fps):
    """Time in seconds of a source frame; preview frames use the same value."""
    return (frame - 1) / fps


def front_azimuth(spec, contract):
    """Mean direction from the tree to the camera while the home pane is seen."""
    cx, cy = TREE_CENTER[0], TREE_CENTER[1]
    sx = sy = 0.0
    for f in range(1, spec["frames"] + 1):
        if "home" in contract.spans(f):
            x, y, _, _ = contract.pose(f)
            d = _unit((x - cx, y - cy, 0.0))
            sx += d[0]
            sy += d[1]
    return math.atan2(sy, sx) if sx or sy else -math.pi / 2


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
        "clear": (reach + SNOW_CLEAR[0], reach + SNOW_CLEAR[1]),
    }


def snow_flakes(spec, layout):
    """Per-flake tuples (id, x0, y0, H, sigma, r, ax, wx, px, ay, wy, py).

    A flake falls once per shot length T over its own height H = v * T, so
    frame f and frame f + frames are identical.  Sway frequencies are whole
    multiples of 1 / T for the same reason.  Count follows the mean of 1/H.
    """
    period = layout["period"]
    hmin, hmax = SNOW_SPEED[0] * period, SNOW_SPEED[1] * period
    mean_inv_h = math.log(hmax / hmin) / (hmax - hmin)
    x0, x1 = layout["x"]
    flakes = []
    for layer, (ya, yb, density) in enumerate(layout["layers"]):
        count = int(round(density * (x1 - x0) * (yb - ya) / mean_inv_h))
        for k in range(count):
            g = Stream(spec["seed"], "09-snow", layer, k)
            flakes.append((
                layer * 1000000 + k,
                g.uniform(x0, x1),
                g.uniform(ya, yb),
                g.uniform(hmin, hmax),
                g.random(),
                SNOW_RADIUS[0] + (SNOW_RADIUS[1] - SNOW_RADIUS[0]) * g.random() ** 1.7,
                g.uniform(0.006, 0.030),
                TAU * (2 + g.index(3)) / period,
                g.uniform(0.0, TAU),
                g.uniform(0.003, SNOW_SWAY_Y),
                TAU * (1 + g.index(3)) / period,
                g.uniform(0.0, TAU),
            ))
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
    cy, cz = layout["axis"]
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
        dy = y - cy
        dz = z - cz
        d = math.sqrt(dy * dy + dz * dz)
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


# --------------------------------------------------------------------------
# Spruce model
# --------------------------------------------------------------------------
def _primary(axis, trunk_r, z, theta, length, h, g, key, inter=False):
    base = axis(z)
    rt = trunk_r(z)
    elev = math.radians(-8.0 + 30.0 * h) + g.uniform(-0.07, 0.07) + (0.10 if inter else 0.0)
    sag = (0.05 + 0.12 * (1.0 - h)) * min(1.2, length / 0.6) * g.uniform(0.8, 1.2)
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


def _laterals(branch, g):
    """Alternating side shoots every 3.6-5 cm, longest near the trunk."""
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
        r0 = 0.0012 + 0.0024 * min(1.0, ell / 0.25)
        tw = _twig(p, t, side, g.uniform(40.0, 78.0), droop, ell, max(3, int(ell / 0.03)),
                   r0, 0.4 * r0, (0.30, -0.22))
        out.append({"line": tw, "order": 2, "h": h, "key": branch["key"] + (j,), "frac": frac})
        side = -side
        j += 1
        s += 0.030 + 0.010 * g.random()
    return out


def _tertiaries(twig, g):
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
        s += 0.028 + 0.010 * g.random()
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


TUFT_RULES = {
    # order: start fraction, spacing, needle length, needles, angle, tint base, tint slope
    0: (0.0, 0.030, 0.023, 12, 0.62, 0.62, 0.20),
    1: (0.18, 0.030, 0.023, 10, 0.95, 0.25, 0.45),
    2: (0.03, 0.030, 0.023, 10, 0.95, 0.40, 0.30),
    3: (0.0, 0.030, 0.021, 9, 0.98, 0.55, 0.25),
}


def _crown_profile(tufts, envelope, asym, zbin=0.04, nth=48):
    """Outer foliage radius near (z, azimuth) for draping the garland.

    Each (height, azimuth) cell keeps the 85th percentile radius of its tufts;
    a query takes the largest cell value within +-0.12 m and one azimuth cell,
    so a wire crossing the gap between tiers rests on the tier tips.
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


def tree_model(seed, front=-math.pi / 2, period=4.8):
    """Spruce skeleton, needle tufts, garland path, bulbs and ornaments (local)."""
    H = TREE_HEIGHT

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

    crown_base, top_whorl = 0.44, H - 0.31
    span = top_whorl - crown_base
    full_side = front - math.radians(70.0)
    flat_side = front + math.radians(35.0) + g.uniform(-0.25, 0.25)

    def envelope(z):
        return 0.69 * max(0.0, (H - z) / (H - 0.30)) ** 0.93

    def asym(th):
        return 1.0 + 0.12 * math.cos(th - full_side) + 0.05 * math.cos(2.0 * (th - flat_side))

    def hfrac(z):
        return _clamp((z - crown_base) / span)

    n_whorls = 9
    weights = [1.0 - 0.42 * i / (n_whorls - 2) for i in range(n_whorls - 1)]
    zs, acc = [crown_base], 0.0
    for w in weights:
        acc += w
        zs.append(crown_base + span * acc / sum(weights))
    gz = rnd("whorl-heights")
    for i in range(1, n_whorls - 1):
        zs[i] += gz.uniform(-0.022, 0.022)

    trunk_pts = [axis(0.02 + (H - 0.012 - 0.02) * i / 47) for i in range(48)]
    trunk = Polyline(trunk_pts, [trunk_r(p[2]) for p in trunk_pts])

    branches = []
    for w, zw in enumerate(zs):
        gw = rnd("whorl", w)
        count = 5 + (gw.random() < 0.6) + (gw.random() < 0.25)
        theta0 = w * GOLDEN + gw.uniform(-0.3, 0.3)
        for k in range(count):
            gb = rnd("primary", w, k)
            theta = theta0 + TAU * k / count + gb.uniform(-0.24, 0.24)
            if 0 < w < n_whorls - 1 and gb.random() < 0.06:
                continue
            length = envelope(zw) * asym(theta) * gb.uniform(0.86, 1.06)
            if gb.random() < 0.08:
                length *= 0.68
            length = min(length, TREE_RADIUS - 0.05 - math.hypot(*axis(zw)[:2]))
            branches.append(_primary(axis, trunk_r, zw, theta, length, hfrac(zw), gb, (w, k)))
        if w < n_whorls - 1:
            for k in range(4 + (gw.random() < 0.6) + (gw.random() < 0.3)):
                gb = rnd("inter", w, k)
                zi = zw + (zs[w + 1] - zw) * gb.uniform(0.15, 0.88)
                theta = gb.uniform(0.0, TAU)
                length = envelope(zi) * asym(theta) * gb.uniform(0.55, 0.80)
                branches.append(_primary(axis, trunk_r, zi, theta, length, hfrac(zi), gb,
                                         (w, 10 + k), inter=True))

    twigs = []
    for b in branches:
        twigs.extend(_laterals(b, rnd("lateral", *b["key"])))
    small = []
    for t in twigs:
        if t["line"].length > 0.06:
            small.extend(_tertiaries(t, rnd("tertiary", *t["key"])))

    tufts = []
    leader_from = zs[-3] - 0.02
    rule = TUFT_RULES[0]
    leader = Polyline([p for p in trunk_pts if p[2] >= leader_from - 0.05],
                      [trunk_r(p[2]) for p in trunk_pts if p[2] >= leader_from - 0.05])
    tufts += _tufts(leader, 0.05, *rule[1:], rnd("tufts", 0), (0,))
    for item in branches + twigs + small:
        rule = TUFT_RULES[item["order"]]
        tufts += _tufts(item["line"], *rule, rnd("tufts", item["order"], *item["key"]),
                        (item["order"],) + item["key"])

    profile = _crown_profile(tufts, envelope, asym)
    garland, bulbs = _garland(profile, axis, trunk_r, rnd("garland"), front, period, seed)
    ornaments = _ornaments(branches, garland, bulbs, front, rnd("ornaments"), trunk, profile)
    return {
        "trunk": trunk, "whorls": zs, "branches": branches, "twigs": twigs, "small": small,
        "tufts": tufts, "garland": garland, "bulbs": bulbs, "ornaments": ornaments,
        "front": front, "full_side": full_side,
    }


def _garland(profile, axis, trunk_r, g, front, period, seed):
    """Spiral wire resting on the foliage, sagging between supports."""
    turns, z0, z1 = 6.0, 0.50, 2.08
    th0 = front + math.pi + g.uniform(-0.4, 0.4)
    support = math.radians(42.0)
    n = int(turns * 160)
    raw = []
    for i in range(n + 1):
        w = i / n
        th = th0 + TAU * turns * w
        f = ((th - th0) / support) % 1.0
        z = z0 + (z1 - z0) * w
        sag = 0.026 * math.sin(math.pi * f) ** 2
        raw.append((w, th, z - sag, 0.88 * profile(z - sag, th) - 0.02 * math.sin(math.pi * f)))
    pts, ramps = [], []
    for i, (w, th, z, _) in enumerate(raw):
        window = raw[max(0, i - 6):i + 7]
        radius = sum(r for _, _, _, r in window) / len(window)
        ramp = _smooth(0.0, 0.035, w) * _smooth(1.0, 0.975, w)
        rt = trunk_r(z)
        rad = rt + (radius - rt) * ramp
        a = axis(z)
        pts.append((a[0] + rad * math.cos(th), a[1] + rad * math.sin(th), z))
        ramps.append(ramp)
    line = Polyline(pts, [WIRE_RADIUS] * len(pts))
    bulbs = []
    s = 0.5 * BULB_SPACING
    while s < line.length:
        p, t, _ = line.at(s)
        i = min(bisect.bisect_right(line.cum, s), len(ramps) - 1)
        if ramps[i] > 0.999:
            a = axis(p[2])
            out = _unit((p[0] - a[0], p[1] - a[1], 0.0))
            gb = Stream(seed, "09-bulb", len(bulbs))
            bulbs.append({
                "center": _add(p, _mul(out, WIRE_RADIUS + BULB_SIZE[0] * 0.9)),
                "axis": _unit(_add(_mul(out, 0.8), (0.0, 0.0, 0.6))),
                "omega": TAU * (1 + gb.index(4)) / period,
                "phase": gb.uniform(0.0, TAU),
                "gain": gb.uniform(0.75, 1.0),
                "kelvin": gb.uniform(*BULB_KELVIN),
            })
        s += BULB_SPACING
    return line, bulbs


def bulb_level(bulb, t):
    """Reference of the bulb shader: relative emission at time t (seconds)."""
    return (math.sin(t * bulb["omega"] + bulb["phase"]) * BULB_LEVEL[1] + BULB_LEVEL[0]) * bulb["gain"]


def _ornaments(branches, garland, bulbs, front, g, trunk, profile):
    """Hang balls from outer branch parts, clear of wood, wire, bulbs and each other."""
    wire = garland.points
    wood = []
    for b in branches:
        pts, radii = b["line"].points, b["line"].radii
        wood.extend((pts[i], pts[i + 1], radii[i]) for i in range(len(pts) - 1))
    tpts = trunk.points
    wood.extend((tpts[i], tpts[i + 1], trunk.radii[i]) for i in range(len(tpts) - 1))
    cands = []
    for b in branches:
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
        if rho + radius > TREE_RADIUS - 0.012 or rho < 0.16 or c[2] - radius * st < 0.36:
            return False
        if rho + radius < 0.8 * profile(c[2], math.atan2(c[1], c[0]), 4):
            return False                      # keep it at the foliage surface, visible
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

    # One polished ball, slightly left of the view axis at eye-catching height.
    want = front - math.radians(15.0)
    best = None
    for p, r, b, frac in cands:
        o = make(p, r, 0.046, 1.0, 0.030)
        cost = _angle_gap(math.atan2(p[1], p[0]), want) * 0.6 + abs(o["center"][2] - 1.16) \
            + 0.5 * abs(frac - 0.8)
        if (best is None or cost < best[0]) and fits(o, 0.03):
            best = (cost, o)
    if best is None:
        raise RuntimeError("no free branch tip for the polished ball")
    polished = best[1]
    polished["kind"] = "polished"
    placed.append(polished)

    scored = []
    for i, (p, r, b, frac) in enumerate(cands):
        th = math.atan2(p[1], p[0])
        weight = (0.30 + 0.70 * max(0.0, math.cos(th - front))) * (1.0 if p[2] < 1.6 else 0.6)
        scored.append((g.random() * weight, i))
    scored.sort(reverse=True)
    matte = []
    for _, i in scored:
        if len(matte) >= 22:
            break
        p, r, b, frac = cands[i]
        drop = g.random() < 0.2
        radius = (0.041 - 0.014 * b["h"]) * g.uniform(0.85, 1.12) * (0.85 if drop else 1.0)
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
    return {"polished": polished, "matte": matte}


# --------------------------------------------------------------------------
# Tree buffers
# --------------------------------------------------------------------------
def _needles(buf, tufts, seed):
    """Needles as thin triangles: root edge across the needle, tip outward.

    Needles circle the shoot by the golden angle; underside needles swing up
    and sideways like a spruce shoot.  One triangle per needle keeps a dense
    crown affordable; the blade plane turns randomly about the needle axis.
    """
    verts, faces = buf.verts, buf.faces
    tint = []
    w = NEEDLE_WIDTH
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
            # e1 = unit(d x u), e2 = d x e1; the blade edge is cos(psi) e1 + sin(psi) e2
            ex, ey, ez = dy * uz - dz * uy, dz * ux - dx * uz, dx * uy - dy * ux
            n = math.sqrt(ex * ex + ey * ey + ez * ez)
            if n < 1e-6:
                ex, ey, ez = dy * sz - dz * sy, dz * sx - dx * sz, dx * sy - dy * sx
                n = math.sqrt(ex * ex + ey * ey + ez * ez)
            ex, ey, ez = ex / n, ey / n, ez / n
            fx, fy, fz = dy * ez - dz * ey, dz * ex - dx * ez, dx * ey - dy * ex
            psi = g.random() * math.pi
            cp, sp = math.cos(psi) * w, math.sin(psi) * w
            qx, qy, qz = ex * cp + fx * sp, ey * cp + fy * sp, ez * cp + fz * sp
            base = len(verts)
            verts.append((ox - qx, oy - qy, oz - qz))
            verts.append((ox + qx, oy + qy, oz + qz))
            verts.append((ox + dx * ln, oy + dy * ln, oz + dz * ln))
            faces.append((base, base + 1, base + 2))
        tint.extend([tnt] * (3 * count))
    added = len(faces) - first
    buf.mats.extend([0] * added)
    buf.smooth.extend([True] * added)
    buf.attrs["09_tint"] = ("FLOAT", tint)


def tree_buffers(model, seed):
    """Mesh buffers in local tree space, scaled to the exact contract height."""
    wood = Buf(PREFIX + "spruce_wood")
    tube(wood, model["trunk"].points, model["trunk"].radii, 12)
    for item in model["branches"] + model["twigs"]:
        sides = {1: 6, 2: 4}[item["order"]]
        tube(wood, item["line"].points, item["line"].radii, sides)

    needles = Buf(PREFIX + "spruce_needles")
    _needles(needles, model["tufts"], seed)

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
        lights.paint("09_bulb", "FLOAT_VECTOR", (b["omega"], b["phase"], b["gain"]), start)
        lights.paint("09_kelvin", "FLOAT", b["kelvin"], start)

    matte = Buf(PREFIX + "ornaments_matte")
    for o in model["ornaments"]["matte"]:
        start = len(matte.verts)
        sphere(matte, o["center"], o["radius"], o["stretch"], 28, 14, 0)
        matte.paint("09_color", "FLOAT_COLOR", tuple(o["color"]) + (1.0,), start)
        _cap(matte, o)
    polished = Buf(PREFIX + "ornament_polished")
    o = model["ornaments"]["polished"]
    sphere(polished, o["center"], o["radius"], o["stretch"], 56, 28, 0)
    _cap(polished, o)

    bufs = [wood, needles, stand, wire, lights, matte, polished]
    for b in bufs:
        b.finish()
    zmax = max(v[2] for b in bufs for v in b.verts)
    rmax = max(math.hypot(v[0], v[1]) for b in bufs for v in b.verts)
    kz = TREE_HEIGHT / zmax
    kr = min(1.0, (TREE_RADIUS - 0.003) / rmax)
    for b in bufs:
        b.verts = [(v[0] * kr, v[1] * kr, v[2] * kz) for v in b.verts]
    return {b.name: b for b in bufs}, {"scale_z": kz, "scale_r": kr}


def _cap(buf, o):
    c = o["center"]
    rim, top = o["rim"], o["cap_top"]
    rc = 0.27 * o["radius"]
    tube(buf, [(c[0], c[1], rim - 0.004), (c[0], c[1], top)], [rc, rc], 12, mat=1, end="flat")
    hang = o["hang"]
    if hang[2] - top > 0.002:
        tube(buf, [(c[0], c[1], top), hang], [0.0005, 0.0005], 4, mat=1, end=None)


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
    attr = sum(size[kind] * len(data) for kind, data in buf.attrs.values())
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
    m.inputs[0].default_value = fac
    gr.link(a, m.inputs[1])
    gr.link(b, m.inputs[2])
    return m.outputs[0]


def snow_material(bpy):
    """One look for flakes in every stage: diffuse white with some translucency."""
    mat, gr = _new_material(bpy, PREFIX + "snow", (0.9, 0.92, 0.95, 1.0))
    p = _principled(gr, (0.86, 0.89, 0.93), 0.55)
    tr = gr.node("ShaderNodeBsdfTranslucent")
    _set(tr, ("Color",), (0.80, 0.85, 0.92, 1.0))
    _output(gr, _mix(gr, _sock(p.outputs, "BSDF"), _sock(tr.outputs, "BSDF"), 0.3))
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
    p = _principled(gr, (0.02, 0.05, 0.02), 0.42, spec=0.45)
    gr.link(_sock(ramp.outputs, "Color"), _sock(p.inputs, "Base Color"))
    tr = gr.node("ShaderNodeBsdfTranslucent")
    gr.link(_sock(ramp.outputs, "Color"), _sock(tr.inputs, "Color"))
    _output(gr, _mix(gr, _sock(p.outputs, "BSDF"), _sock(tr.outputs, "BSDF"), 0.12))
    mats["needle"] = mat

    for key, color, rough, metal, view in (
            ("bark", (0.050, 0.034, 0.024), 0.86, 0.0, (0.1, 0.07, 0.05, 1.0)),
            ("wire", (0.010, 0.018, 0.011), 0.42, 0.0, (0.02, 0.04, 0.02, 1.0)),
            ("polished", (0.92, 0.91, 0.89), 0.035, 1.0, (0.9, 0.9, 0.9, 1.0))):
        mat, gr = _new_material(bpy, PREFIX + key, view)
        _output(gr, _sock(_principled(gr, color, rough, metal).outputs, "BSDF"))
        mats[key] = mat

    mat, gr = _new_material(bpy, PREFIX + "ornament_matte", (0.6, 0.4, 0.3, 1.0))
    attr = gr.node("ShaderNodeAttribute", attribute_type="GEOMETRY", attribute_name="09_color")
    p = _principled(gr, (0.5, 0.5, 0.5), 0.6, spec=0.35)
    gr.link(_sock(attr.outputs, "Color"), _sock(p.inputs, "Base Color"))
    _output(gr, _sock(p.outputs, "BSDF"))
    mats["matte"] = mat

    mat, gr = _new_material(bpy, PREFIX + "bulb", (1.0, 0.7, 0.4, 1.0))
    attr = gr.node("ShaderNodeAttribute", attribute_type="GEOMETRY", attribute_name="09_bulb")
    omega, phase, gain = gr.separate(_sock(attr.outputs, "Vector"))
    kelvin = gr.node("ShaderNodeAttribute", attribute_type="GEOMETRY", attribute_name="09_kelvin")
    clock = gr.node("ShaderNodeValue", name="09_time", label="t = (frame - 1) / fps")
    wave = gr.math("SINE", gr.math("MULTIPLY_ADD", clock.outputs[0], omega, phase))
    level = gr.math("MULTIPLY", gr.math("MULTIPLY_ADD", wave, BULB_LEVEL[1], BULB_LEVEL[0]), gain)
    body = gr.node("ShaderNodeBlackbody")
    gr.link(_sock(kelvin.outputs, "Fac"), _sock(body.inputs, "Temperature"))
    em = gr.node("ShaderNodeEmission")
    gr.link(_sock(body.outputs, "Color"), _sock(em.inputs, "Color"))
    gr.link(gr.math("MULTIPLY", level, BULB_STRENGTH), _sock(em.inputs, "Strength"))
    _output(gr, _sock(em.outputs, "Emission"))
    _time_driver(mat.node_tree, 'nodes["09_time"].outputs[0].default_value', fps)
    try:
        mat.cycles.emission_sampling = "FRONT"
    except (AttributeError, TypeError, ValueError):
        pass
    mats["bulb"] = mat

    for key, fallback in (("oak", (0.32, 0.20, 0.11)), ("aluminum", (0.8, 0.8, 0.8))):
        if shared.get(key) is not None:
            mats[key] = shared[key]
        else:
            mat, gr = _new_material(bpy, PREFIX + key + "_fallback", fallback + (1.0,))
            metal = 1.0 if key == "aluminum" else 0.0
            _output(gr, _sock(_principled(gr, fallback, 0.35 if metal else 0.6, metal).outputs, "BSDF"))
            mats[key] = mat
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
    for name, (kind, data) in buf.attrs.items():
        attr = me.attributes.new(name, kind, "POINT")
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


def _snow_graph(bpy, layout, material):
    ng = bpy.data.node_groups.new(PREFIX + "snow_motion", "GeometryNodeTree")
    if hasattr(ng, "is_modifier"):
        ng.is_modifier = True
    ng.interface.new_socket(name="Geometry", in_out="INPUT", socket_type="NodeSocketGeometry")
    time_socket = ng.interface.new_socket(name="Time", in_out="INPUT", socket_type="NodeSocketFloat")
    ng.interface.new_socket(name="Geometry", in_out="OUTPUT", socket_type="NodeSocketGeometry")
    gr = _Graph(ng)
    gin = gr.node("NodeGroupInput")
    gout = gr.node("NodeGroupOutput")
    time = _sock(gin.outputs, "Time")
    cy, cz = layout["axis"]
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

    # Size: grow and shrink at the wrap, keep clear of the camera rail.  These
    # fields are evaluated on the moved points, so clearance reads the new
    # position instead of reusing the rest position chain.
    g1 = gr.smooth(gr.math("MULTIPLY", s, 1.0 / SNOW_FADE, clamp=True))
    g2 = gr.smooth(gr.math("MULTIPLY", gr.math("SUBTRACT", 1.0, s), 1.0 / SNOW_FADE, clamp=True))
    moved = gr.node("GeometryNodeInputPosition")
    _, ym, zm = gr.separate(_sock(moved.outputs, "Position"))
    dy = gr.math("SUBTRACT", ym, cy)
    dz = gr.math("SUBTRACT", zm, cz)
    dist = gr.math("SQRT", gr.math("ADD", gr.math("MULTIPLY", dy, dy), gr.math("MULTIPLY", dz, dz)))
    g3 = gr.smooth(gr.math("MULTIPLY_ADD", dist, 1.0 / (r1 - r0), -r0 / (r1 - r0), clamp=True))
    size = gr.math("MULTIPLY", gr.math("MULTIPLY", g1, g2), g3)
    scale = gr.math("MULTIPLY", size, radius)
    keep = gr.math("GREATER_THAN", size, SNOW_KEEP)

    ico = gr.node("GeometryNodeMeshIcoSphere")
    _sock(ico.inputs, "Radius").default_value = 1.0
    _sock(ico.inputs, "Subdivisions").default_value = 1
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
    return ng, time_socket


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
    ng, time_socket = _snow_graph(bpy, layout, material)
    mod = ob.modifiers.new(PREFIX + "snow_motion", "NODES")
    mod.node_group = ng
    mod[time_socket.identifier] = 0.0
    _time_driver(ob, 'modifiers["%s"]["%s"]' % (mod.name, time_socket.identifier), spec["fps"])
    ob["09_seed"] = spec["seed"]
    ob["09_flakes"] = len(flakes)
    return ob


def build_tree(bpy, collection, spec, contract, mats):
    period = spec["frames"] / spec["fps"]
    model = tree_model(spec["seed"], front_azimuth(spec, contract), period)
    bufs, _ = tree_buffers(model, spec["seed"])
    plan = (
        ("spruce_wood", [mats["bark"]]),
        ("spruce_needles", [mats["needle"]]),
        ("spruce_stand", [mats["oak"]]),
        ("garland_wire", [mats["wire"]]),
        ("garland_bulbs", [mats["bulb"]]),
        ("ornaments_matte", [mats["matte"], mats["aluminum"]]),
        ("ornament_polished", [mats["polished"], mats["aluminum"]]),
    )
    objects = []
    for key, materials in plan:
        buf = bufs[PREFIX + key]
        ob = _object(bpy, collection, PREFIX + key, _write_mesh(bpy, buf, materials), TREE_CENTER)
        ob["09_seed"] = spec["seed"]
        ob["09_tris"] = sum(len(f) - 2 for f in buf.faces)
        objects.append(ob)
    return objects


def build(ctx):
    """Create snow in every stage and the decorated spruce in home only."""
    bpy, spec, collection = ctx["bpy"], ctx["spec"], ctx["collection"]
    if ctx["stage"] not in spec["panes"]["states"]:
        raise ValueError("unknown stage %r" % ctx["stage"])
    contract = load_contract(ctx.get("root"))
    made = [build_snow(bpy, collection, spec, contract, snow_material(bpy))]
    if ctx["stage"] == TREE_STAGE:
        mats = tree_materials(bpy, ctx.get("materials") or {}, spec["fps"])
        made += build_tree(bpy, collection, spec, contract, mats)
    return made
