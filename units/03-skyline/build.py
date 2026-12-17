"""03 · Distant city: a procedural night skyline that is only seen in the glass.

Everything except build(ctx) is plain Python without bpy, so the plan, the mesh
data and the light statistics can be tested outside Blender. Geometry and light
never read ctx["stage"]: every state rebuilds the same city from spec.seed and
the lot ids, so the reflection does not jump at a pane boundary.

Round 2 keeps the three facade families, the room pockets and the light baked on
face corners. Light is grouped by apartments, stairwells and partly drawn curtains,
shop rows are broken up, a few deep amber lamps and rare cool kitchens appear, some
openings show a dark partition and others only a band of lit ceiling. The far line
fades and loses saturation with distance, facade groups behind the projection of
spec.continuity.hero stay dark, one ground surface runs from the street edge into
the blocks and the level of detail follows the window size on screen. Values come
from spec.continuity when present, with compact fallbacks for the first-round base.

Round 3 adds the second view: the gold ornament of the close-up (frames 289-432) sees the
city through the window. Only groups really seen behind the ornament in the flat reflection
(not hidden by a post or another block) are reduced, and selectively: they keep a quarter
of their light; in the far plane only cold stairwells and rare warm kitchens stay, in the
near plane one apartment shows a drawn curtain, another a side partition under a lit
ceiling and two a calm gradient. Groups that would cut the island outline or the stone
cheek while the drawing is read are quieted, a free spot is kept dark for the coordinator
at frame 432, and windows that are below a pixel in every view that shows them merge by
energy into one flat cell per run. The rest of the city is lit exactly as in round two.

Local frame of a building: origin at the lot centre on the ground level,
+X along the facade, +Y towards the camera, +Z up, metres, unit scale.
"""
import importlib.util
import math
import os
import random
import zlib
from dataclasses import dataclass, field

# ------------------------------------------------------------------ parameters
GROUND_Z = -0.30         # fallback ground: road_z + curb of spec.continuity.street
BELOW_GRADE = 1.0        # dark plinth below the ground hides any seam with the street
STREET_FAR_Y = -55.0     # fallback street_end_y; the ground surface of 03 starts here
STREET_CLEAR = 1.0       # fronts stay at y <= street end - STREET_CLEAR
VIEW_MARGIN = 1.0        # side facades get windows only if seen from the room/camera x range
WINDOW_RADIANCE = 0.36   # emission strength of the light attribute (round 2, two glass layers)
BEACON_RADIANCE = 8.0    # red obstruction lights on tall roofs
FACE_BUDGET = 400_000    # checked on the estimate, before any mesh exists
MAX_ROOF_ITEMS = 8       # objects per building = 1 shell + roof items
ROOF_GRID = 0.5          # roof kit snapping grid
MODULE = 0.05            # bays, windows and sills snap to 5 cm
GLAZING = True           # thin transparent/glossy pane inside every reveal at full detail
LIGHT_ATTR = "03_light"  # FLOAT_COLOR on face corners, scene-linear RGB
CURTAIN_DEPTH = 0.12     # a drawn curtain right behind the glass
PARTITION_DEPTH = 0.7    # a dark partition close behind the glass
LOD1_DEPTH = 0.15        # shallow pocket instead of a room
PARAPET_T = 0.3          # parapet wall thickness
WALL = 0.3               # least solid wall at corners and behind the deepest room
SLAB = 0.25              # structure between a ceiling and the next floor line
FINISH = 0.05            # finished floor above the floor line
FLUO_TINT = 0.006        # chromaticity shift towards green for fluorescent tubes
FAR_START = 100.0        # mirrored depth (m) where the far line starts to fade
FADE_LENGTH = 400.0      # e-folding length of window radiance beyond FAR_START
DESAT_LENGTH = 200.0     # saturation lost towards the dusk haze beyond FAR_START
HAZE_LENGTH = 200.0      # growth length of the haze lift on far facades
HAZE_RGB = (0.62, 0.74, 1.0)   # dusk haze tint, normalised to luminance 1 in code
HAZE_MAX = 0.045         # radiance lift of far facades, about 60 % of the pilot sky
LOD_PX = (14.0, 5.0)     # window width on a 1920 px frame: rooms above, pockets above, else flat
REF_WIDTH = 1920
RUN_CAP = 5              # longest run of lit office windows on one floor
HERO_HALO = 3.0          # dark disk around spec.continuity.hero, in ball radii
REF_CAM = (0.0, -1.8, 1.45)    # camera reference when the contract cannot be loaded
LENS_K = 32.0 / 36.0           # lens / sensor fallback
HERO_FALLBACK = {"center": (3.40, 2.38, 1.34), "radius": 0.085}
STREET_FALLBACK = {"street_end_y": -55.0, "road_z": -0.45, "curb": 0.15, "first_front_y": -58.0}
CALM = 0.25              # light kept by a group really seen behind the ornament (round 3)
DRAWING_READ = (110, 122)  # the calm reading moment of the drawing of unit 10
QUIET = 0.3              # light kept by a group that would cross a line of the drawing stage
EYE_CLEAR = 3.0          # staged apartments start above this height (the eye-level band)
CUE_FRAMES = (384, 408, 420, 432)  # close-up frames that must show both depth groups (round 4)
CUE_GAP = 1.6            # the second plane lies at least this much farther from the ornament
CUE_NEAR_K = (2500.0, 2700.0)      # warm lamp deep in the near apartment
CUE_NEAR_POWER = 1.5     # soft warm depth, inside the range of the other lamp rooms
CUE_CLOTH = 0.25         # heavy curtain over half of the neighbouring window (0.8 elsewhere)
CUE_FAR_K = (5300.0, 5700.0)       # cold stairwell of the second plane
CUE_FAR_POWER = 0.4      # every landing alike and low: less contrast than its old light
CUE_SPOT_CLEAR = 2.0     # depth groups stay this many SPOT_R from the centre of the free spot at 432
CUE_DEPTH = 6.0          # the warm room reaches this deep (or its deepest possible room)
LABEL = {"frame": 115, "drop": 0.1, "rise": 0.3}   # assumed 2600 label strip on the island front edge
FAR_PLANE = 160.0        # mirrored depth of the far plane: cold stairs and rare warm kitchens
MERGE_PX = 1.0           # windows narrower than this in the ornament at 432 merge by energy
SPOT_UV = (0.47, 0.47)   # free spot on the ornament at the last close-up frame
SPOT_R = 0.012           # its radius in frame widths (11.5 px at 960, 23 px at 1920)
GLASS_TOP = 2.80         # top of the glazing seen from the room (spec.continuity.soffit_z)
MARKS_FALLBACK = {"hold": 288, "closeup_last": 432}
CLOSEUP_FALLBACK = {"end_xyz": (3.465, 1.842, 1.36), "end_lens_mm": 51.0, "arc_xz": (-0.30, 0.09)}
DRAWING_FALLBACK = {"soffit_z": 2.80, "cove_yz": (5.40, 2.94), "cove_start_y": 5.20,
                    "stone_x": (-6.0, -0.72), "island": {"x": (-3.5, -0.9), "y": (3.0, 4.3), "top_z": 0.92}}

FACADE, INTERIOR, GLASS, BEACON = range(4)
FAMILIES = ("loft", "slab", "tower")
SIDES = ("right", "front", "left", "back")     # counter-clockwise seen from above
SIDE_RANK = {side: i for i, side in enumerate(SIDES)}
UP, DOWN, ZERO = (0.0, 0.0, 1.0), (0.0, 0.0, -1.0), (0.0, 0.0, 0.0)

FAMILY = {
    # residential slab: punched windows, stair columns at half landings
    "slab": dict(floor=(2.9, 3.0, 3.15), bay=(3.0, 3.6), win=(1.4, 1.7), win_h=(1.45, 1.6),
                 sill=(0.85, 0.95), reveal=0.22, room=(3.2, 4.6), shop=(5.0, 6.5), margin=1.0,
                 parapet=1.1, partition=0.18, facade="concrete"),
    # office tower: ribbon glazing on a mullion module, mechanical floors, crown
    "tower": dict(floor=(3.75, 3.9, 4.1), bay=(1.5, 1.8), mullion=0.14, win_h=(2.3, 2.6),
                  sill=(0.85, 0.95), reveal=0.12, room=(4.5, 6.5), shop=(6.0, 8.0), margin=0.6,
                  parapet=1.4, partition=0.04, facade="aluminum"),
    # mixed-use loft: paired windows, lit shops, office podium and a set-back block
    "loft": dict(floor=(3.3, 3.45, 3.6), bay=(3.2, 3.8), win=(1.0, 1.2), gap=(0.3, 0.4),
                 win_h=(1.9, 2.2), sill=(0.7, 0.8), reveal=0.3, room=(3.2, 5.0), shop=(6.0, 8.0),
                 margin=1.2, parapet=1.0, partition=0.15, facade="stone"),
}
PALETTE = {  # (weight, lowest K, highest K)
    "home": ((0.76, 2600, 3200), (0.21, 3300, 4000), (0.03, 5000, 6200)),
    "office": ((0.20, 3000, 3300), (0.55, 3500, 4400), (0.25, 4700, 6000)),
    "shop": ((0.60, 2800, 3300), (0.35, 3400, 4000), (0.05, 4800, 5600)),
}
HOME_STYLES = ((0.30, "ceiling"), (0.32, "lamp"), (0.23, "strip"), (0.11, "partition"), (0.04, "tv"))
OFFICE_STATES = ((0.18, "full"), (0.35, "partial"), (0.17, "dim"), (0.30, "dark"))
OFFICE_ZONES = ((0.62, "ceiling"), (0.22, "strip"), (0.16, None))
SHOP_MODES = ((0.40, "open"), (0.30, "late"), (0.20, "closed"), (0.10, "partition"))
ROOF_KIT = {  # half footprint x, y at rotation 0; pivot at the bottom centre
    "stair": (2.2, 1.6), "lift": (1.3, 1.3), "hvac": (1.2, 0.65), "cooling": (1.6, 1.6),
    "tank": (1.42, 1.42), "mast": (0.55, 0.45), "vents": (0.6, 0.6),
}


# ------------------------------------------------------------------ helpers
def _key(lot_id):
    try:
        return int(lot_id)
    except (TypeError, ValueError):
        return zlib.crc32(str(lot_id).encode("utf8"))


def _rng(*parts):
    """Independent stream per purpose; never Python's salted hash()."""
    return random.Random(zlib.crc32("|".join(map(str, parts)).encode("utf8")))


def _uni(r, a, b):
    return a + (b - a) * r.random()


def _normal(r):
    """Box-Muller from random() only, stable across Python versions."""
    u = max(r.random(), 1e-12)
    return math.sqrt(-2.0 * math.log(u)) * math.cos(2.0 * math.pi * r.random())


def _pick(r, items):
    x = r.random() * sum(it[0] for it in items)
    for it in items:
        x -= it[0]
        if x < 0:
            return it
    return items[-1]


def _snap(v, grid=MODULE):
    return round(v / grid) * grid


def _clamp(v, lo, hi):
    return min(hi, max(lo, v))


def _k(v):
    return round(v * 1e5)


def _mul(c, s):
    return (c[0] * s, c[1] * s, c[2] * s)


def _dot(a, b):
    return a[0] * b[0] + a[1] * b[1] + a[2] * b[2]


def _unit(v):
    n = math.sqrt(_dot(v, v))
    return (v[0] / n, v[1] / n, v[2] / n)


def _cross(a, b):
    return (a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0])


def kelvin_rgb(kelvin, tint=0.0):
    """Linear Rec.709 colour of a Planckian source with luminance 1 (Kang et al. 2002)."""
    t = _clamp(kelvin, 1667.0, 25000.0)
    if t <= 4000:
        x = -0.2661239e9 / t ** 3 - 0.2343589e6 / t ** 2 + 0.8776956e3 / t + 0.179910
    else:
        x = -3.0258469e9 / t ** 3 + 2.1070379e6 / t ** 2 + 0.2226347e3 / t + 0.240390
    if t <= 2222:
        y = -1.1063814 * x ** 3 - 1.34811020 * x ** 2 + 2.18555832 * x - 0.20219683
    elif t <= 4000:
        y = -0.9549476 * x ** 3 - 1.37418593 * x ** 2 + 2.09137015 * x - 0.16748867
    else:
        y = 3.0817580 * x ** 3 - 5.87338670 * x ** 2 + 3.75112997 * x - 0.37001483
    y += tint
    big_x, big_z = x / y, (1.0 - x - y) / y
    r = max(0.0, 3.2404542 * big_x - 1.5371385 - 0.4985314 * big_z)
    g = max(0.0, -0.9692660 * big_x + 1.8760108 + 0.0415560 * big_z)
    b = max(0.0, 0.0556434 * big_x - 0.2040259 + 1.0572252 * big_z)
    lum = 0.2126 * r + 0.7152 * g + 0.0722 * b
    return (r / lum, g / lum, b / lum)


def _newell(pts):
    nx = ny = nz = 0.0
    for i, (x0, y0, z0) in enumerate(pts):
        x1, y1, z1 = pts[(i + 1) % len(pts)]
        nx += (y0 - y1) * (z0 + z1)
        ny += (z0 - z1) * (x0 + x1)
        nz += (x0 - x1) * (y0 + y1)
    return nx, ny, nz


class Mesh:
    """Welded polygons with material slot, role, projection axis and per-corner light."""

    def __init__(self):
        self.verts, self.faces, self.mats, self.roles, self.axes, self.light = [], [], [], [], [], []
        self._ids = {}

    def vert(self, p):
        key = (_k(p[0]), _k(p[1]), _k(p[2]))
        i = self._ids.get(key)
        if i is None:
            i = self._ids[key] = len(self.verts)
            self.verts.append((key[0] * 1e-5, key[1] * 1e-5, key[2] * 1e-5))
        return i

    def face(self, pts, mat, role, normal, light=None):
        """Add a planar polygon; its winding is fixed to face `normal` (towards the air)."""
        n = _newell(pts)
        if n[0] * normal[0] + n[1] * normal[1] + n[2] * normal[2] < 0:
            pts = pts[::-1]
            if isinstance(light, list):
                light = light[::-1]
        idx = tuple(self.vert(p) for p in pts)
        if len(set(idx)) != len(idx):
            raise ValueError("degenerate %s face" % role)
        if light is None:
            light = ZERO
        if not isinstance(light, list):
            light = [light] * len(idx)
        a = (abs(normal[0]), abs(normal[1]), abs(normal[2]))
        self.faces.append(idx)
        self.mats.append(mat)
        self.roles.append(role)
        self.axes.append(a.index(max(a)))
        self.light.append(tuple(light))


def _box(m, x0, x1, y0, y1, z0, z1, mat, role, light=None):
    m.face([(x0, y0, z0), (x1, y0, z0), (x1, y1, z0), (x0, y1, z0)], mat, role, DOWN, light)
    m.face([(x0, y0, z1), (x1, y0, z1), (x1, y1, z1), (x0, y1, z1)], mat, role, UP, light)
    m.face([(x0, y0, z0), (x1, y0, z0), (x1, y0, z1), (x0, y0, z1)], mat, role, (0, -1, 0), light)
    m.face([(x0, y1, z0), (x1, y1, z0), (x1, y1, z1), (x0, y1, z1)], mat, role, (0, 1, 0), light)
    m.face([(x0, y0, z0), (x0, y1, z0), (x0, y1, z1), (x0, y0, z1)], mat, role, (-1, 0, 0), light)
    m.face([(x1, y0, z0), (x1, y1, z0), (x1, y1, z1), (x1, y0, z1)], mat, role, (1, 0, 0), light)


def _prism(m, cx, cy, r0, r1, z0, z1, n, mat, role, phase=0.0):
    """Closed n-sided prism, frustum (r1 < r0) or cone (r1 == 0)."""
    angles = [phase + 2.0 * math.pi * i / n for i in range(n)]
    lo = [(cx + r0 * math.cos(a), cy + r0 * math.sin(a), z0) for a in angles]
    hi = [(cx + r1 * math.cos(a), cy + r1 * math.sin(a), z1) for a in angles]
    m.face(lo, mat, role, DOWN)
    if r1 > 0:
        m.face(hi, mat, role, UP)
    for i in range(n):
        j = (i + 1) % n
        mid = angles[i] + math.pi / n
        out = (math.cos(mid), math.sin(mid), 0.0)
        quad = [lo[i], lo[j], hi[j], hi[i]] if r1 > 0 else [lo[i], lo[j], (cx, cy, z1)]
        m.face(quad, mat, role, out)


# ------------------------------------------------------------------ plan
@dataclass
class Volume:
    x0: float
    x1: float
    y0: float
    y1: float
    z0: float
    z1: float          # parapet top
    deck: float        # roof deck inside the parapet
    k0: int            # first floor in this volume
    k1: int            # one past the last floor


@dataclass
class Window:
    vol: int
    side: str
    floor: int         # floor index; for stair windows the landing between floor and floor+1
    col: int
    kind: str          # home, office, shop, lobby or stair
    unit: tuple        # apartment or shop shared by windows on one floor
    s0: float          # opening along the facade (s) and height (z), local metres
    s1: float
    z0: float
    z1: float
    rs0: float         # room rectangle behind the reveal
    rs1: float
    rz0: float
    rz1: float
    reveal: float
    depth: float
    state: str = "dark"    # dark, open or curtain
    style: str = "ceiling"
    kelvin: float = 0.0
    tint: float = 0.0
    power: float = 0.0
    share: float = 0.0     # partly drawn curtain: covered share of the width, sign = side
    fade: float = 1.0      # far line: radiance factor by distance
    desat: float = 0.0     # far line: blend towards the dusk haze
    room_max: float = 0.0  # deepest room that stays inside its zone
    energy: tuple = None   # merged cell: energy-preserving light of the windows it replaces
    rule: str = ""         # camera pass that changed the light: hero, far, spot, stage, cue or drawing
    cloth: float = 0.8     # light of a partly drawn curtain against its lamp; a heavy cloth less
    count: int = 1         # windows this opening stands for (a merged cell: the run length)


@dataclass
class Building:
    id: object
    key: int
    tag: str
    family: str
    origin: tuple
    width: float
    depth: float
    height: float
    floor_h: float
    floors: int
    win_w: float
    win_h: float
    facade: str
    volumes: list
    windows: list = field(default_factory=list)
    roof: list = field(default_factory=list)      # (kind, x, y, z, quarter turns)
    beacons: list = field(default_factory=list)   # (x, y, z) box centres
    crown: bool = False
    lod: int = 2           # 2 rooms, 1 shallow pockets, 0 flat lit cells
    lod_px: float = 0.0    # window width on a 1920 px frame at the closest approach
    far: bool = False      # facade takes the haze material of the far line
    merge: bool = False    # lit windows below a pixel in the ornament merge by energy


@dataclass
class City:
    buildings: list
    report: list
    faces: int


def _frame(v, side):
    """Facade origin, tangent u and outward normal n in plan, and length; u x Z = n."""
    if side == "right":
        return (v.x1, v.y0), (0.0, 1.0), (1.0, 0.0), v.y1 - v.y0
    if side == "front":
        return (v.x1, v.y1), (-1.0, 0.0), (0.0, 1.0), v.x1 - v.x0
    if side == "left":
        return (v.x0, v.y1), (0.0, -1.0), (-1.0, 0.0), v.y1 - v.y0
    return (v.x0, v.y0), (1.0, 0.0), (0.0, -1.0), v.x1 - v.x0


def _pt(fr, s, z, d=0.0):
    """Point at s along the facade, height z, depth d behind the facade plane."""
    (ox, oy), (ux, uy), (nx, ny), _ = fr
    return (ox + ux * s - nx * d, oy + uy * s - ny * d, z)


def _world(b, v, side, s, z, d=0.0):
    """World position of a facade point of building b."""
    x, y, zz = _pt(_frame(v, side), s, z, d)
    return x + b.origin[0], y + b.origin[1], zz + b.origin[2]


def _depth(y):
    """Depth of a city point in the mirrored camera, about the same over the whole shot."""
    return -y - REF_CAM[1]


def _fit_floors(height, parapet, lo, nom, hi):
    """Whole storeys inside the family range; the roof band above them takes the remainder."""
    best = None
    guess = max(1, int(round((height - parapet) / nom)))
    for n in range(max(1, guess - 2), guess + 3):
        fh = _clamp((height - parapet) / n, lo, hi)
        band = height - n * fh
        if 0.3 <= band <= parapet + hi:
            score = abs(band - parapet) + 2.0 * abs(fh - nom)
            if best is None or score < best[0]:
                best = (score, n, fh, band)
    if best is None:                       # lower than one storey of the family
        return 1, height - 0.3, 0.3
    return best[1:]


def _columns(length, bay, win_w, gap, margin, pair):
    """Window centres along a facade, centred so both corner piers are equal."""
    nb = int((length - 2.0 * margin) / bay + 1e-9)
    if nb < 1:
        return []
    m = 0.5 * (length - nb * bay)
    out = []
    for b in range(nb):
        c = m + (b + 0.5) * bay
        if pair:
            off = 0.5 * (win_w + gap)
            out += [(b, c - off), (b, c + off)]
        else:
            out.append((b, c))
    return out


def _room_spans(centres, length, win_w, partition):
    """Room extent along the facade: halfway to the neighbours, minus a partition."""
    spans = []
    for i, c in enumerate(centres):
        if len(centres) > 1:
            left = 0.5 * (centres[i - 1] + c) if i else c - 0.5 * (centres[1] - c)
            right = 0.5 * (c + centres[i + 1]) if i + 1 < len(centres) else c + 0.5 * (c - centres[i - 1])
        else:
            left, right = c - win_w, c + win_w
        a = min(max(left + 0.5 * partition, WALL), c - 0.5 * win_w - 0.02)
        b = max(min(right - 0.5 * partition, length - WALL), c + 0.5 * win_w + 0.02)
        spans.append((a, b))
    return spans


def _units(count, r, sizes, breaks=()):
    """Split consecutive columns into units; break columns (stairs) end a unit."""
    out, uid, seg = {}, 0, []
    for i in list(range(count)) + [None]:
        if i is not None and i not in breaks:
            seg.append(i)
            continue
        j = 0
        while j < len(seg):
            size = sizes[int(r.random() * len(sizes))]
            if len(seg) - (j + size) == 1:
                size += 1
            for c in seg[j:j + size]:
                out[c] = uid
            uid += 1
            j += size
        seg = []
    return out


def plan_building(lot, seed, view_x=(-7.0, 7.0), report=None, variant=0, ground_z=GROUND_Z,
                  street_end=STREET_FAR_Y):
    """Deterministic plan for one lot; the same id and seed always give the same building."""
    report = [] if report is None else report
    lid = lot["id"]
    key = _key(lid) + 1000003 * variant
    width, depth, height = float(lot["width"]), float(lot["depth"]), float(lot["height"])
    ox, oy = float(lot["x"]), float(lot["y"])
    if min(width, depth) < 4.0 or height < 4.0:
        report.append("lot %s: skipped, smaller than 4 m" % lid)
        return None
    y_lim = street_end - STREET_CLEAR
    y1 = min(0.5 * depth, y_lim - oy)
    if y1 < 0.5 * depth:
        report.append("lot %s: front clipped to y=%g, behind the street" % (lid, y_lim))
    if y1 + 0.5 * depth < 4.0:
        report.append("lot %s: skipped, inside the street domain" % lid)
        return None
    fam = FAMILIES[(key + seed) % 3]
    p = FAMILY[fam]
    rs = _rng(seed, key, "shape")

    n, fh, roof_band = _fit_floors(height, p["parapet"], *p["floor"])
    bay = _snap(_uni(rs, *p["bay"]))
    win_w = bay - p["mullion"] if fam == "tower" else _snap(_uni(rs, *p["win"]))
    gap = _snap(_uni(rs, *p["gap"])) if fam == "loft" else 0.0
    sill = _snap(_uni(rs, *p["sill"]))
    win_h = min(_snap(_uni(rs, *p["win_h"])), fh - SLAB - 0.05 - sill)
    if win_h < 0.8:                       # very low storeys keep a readable window
        sill = max(0.3, fh - SLAB - 0.85)
        win_h = fh - SLAB - 0.05 - sill
    reveal, part = p["reveal"], p["partition"]

    x0, x1, y0 = -0.5 * width, 0.5 * width, -0.5 * depth
    top = n * fh
    vols, npod, mech = [], 1, set()
    if fam == "slab" and n >= 9 and width >= 12 and y1 - y0 >= 10 and rs.random() < 0.4:
        vols.append(Volume(x0, x1, y0, y1, -BELOW_GRADE, (n - 1) * fh + 0.9, (n - 1) * fh, 0, n - 1))
        vols.append(Volume(x0 + 0.6, x1 - 0.6, y0 + 0.6, y1 - 1.8, (n - 1) * fh, top + roof_band,
                           top, n - 1, n))
    elif fam == "tower" and n >= 10 and width >= 9.4 and y1 - y0 >= 9.4:
        kc = n - 2
        vols.append(Volume(x0, x1, y0, y1, -BELOW_GRADE, kc * fh + 0.6, kc * fh, 0, kc))
        vols.append(Volume(x0 + 1.2, x1 - 1.2, y0 + 1.2, y1 - 1.2, kc * fh, top + roof_band,
                           top, kc, n))
    elif fam == "loft" and n >= 5 and width >= 14 and y1 - y0 >= 12:
        npod = min(4, max(2, int(n * _uni(rs, 0.25, 0.45))))
        f_in, l_in, r_in = _snap(_uni(rs, 3.0, 5.0)), _snap(_uni(rs, 2.0, 3.5)), _snap(_uni(rs, 2.0, 3.5))
        b_in = _snap(_uni(rs, 0.6, 1.5))
        if width - l_in - r_in < 8.0:
            l_in = r_in = 0.5 * (width - 8.0)
        if (y1 - y0) - f_in - b_in < 6.0:
            f_in = max(0.6, (y1 - y0) - b_in - 6.0)
        vols.append(Volume(x0, x1, y0, y1, -BELOW_GRADE, npod * fh + 1.0, npod * fh, 0, npod))
        vols.append(Volume(x0 + l_in, x1 - r_in, y0 + b_in, y1 - f_in, npod * fh, top + roof_band,
                           top, npod, n))
    else:
        vols.append(Volume(x0, x1, y0, y1, -BELOW_GRADE, top + roof_band, top, 0, n))
    if fam == "tower" and n >= 14:
        step = 10 + int(rs.random() * 5)
        mech = set(range(step, n - 2, step))
    shops = fam == "loft" or (fam == "slab" and rs.random() < 0.3)

    b = Building(lid, key, ("%03d" % key) if 0 <= key < 1000 else str(key), fam, (ox, oy, ground_z),
                 width, depth, height, fh, n, win_w, win_h, p["facade"], vols)

    for vi, v in enumerate(vols):
        sides = ["front"]
        if ox + v.x1 < view_x[1]:
            sides.insert(0, "right")
        if ox + v.x0 > view_x[0]:
            sides.append("left")
        plan = {}
        for side in sides:
            fr = _frame(v, side)
            cols = _columns(fr[3], bay, win_w, gap, p["margin"], fam == "loft")
            if not cols:
                continue
            centres = [c for _, c in cols]
            stairs = set()
            if fam == "slab" and vi == 0 and side == "front" and len(cols) >= 5:
                picks = (0.5,) if fr[3] < 36 else (0.27, 0.73)
                stairs = {min(len(cols) - 2, max(1, int(round((len(cols) - 1) * (q + _uni(rs, -0.1, 0.1))))))
                          for q in picks}
            if fam == "loft":
                home = _units(len(cols), rs, (2, 2, 4))
                shop = _units(len(cols), rs, (2, 4))
            else:
                home = _units(len(cols), rs, (2, 3, 3, 4), stairs)
                shop = _units(len(cols), rs, (2, 3), stairs)
            prefs = [_uni(rs, *p["room"]) for _ in cols]
            plan[side] = (fr, cols, centres, stairs, home, shop, prefs,
                          _room_spans(centres, fr[3], win_w, part))
        wins = []
        for side, (fr, cols, centres, stairs, home, shop, prefs, spans) in plan.items():
            for k in range(v.k0, v.k1):
                if k in mech:
                    continue
                base = k * fh
                for ci, (_, c) in enumerate(cols):
                    if ci in stairs:
                        continue
                    if k == 0 and (fam == "loft" or (shops and side == "front")):
                        kind, unit, pref = "shop", (vi, side, "shop", shop[ci]), _uni(rs, *p["shop"])
                    elif fam == "tower" or (fam == "loft" and k < npod):
                        kind = "lobby" if (k == 0 and side == "front") else "office"
                        unit = (vi, side, "floor")
                        pref = _uni(rs, *p["shop"]) if kind == "lobby" else prefs[ci] * _uni(rs, 0.9, 1.1)
                    else:
                        kind, unit, pref = "home", (vi, side, "home", home[ci]), prefs[ci] * _uni(rs, 0.9, 1.1)
                    rs0, rs1 = spans[ci]
                    wins.append(Window(vi, side, k, ci, kind, unit, c - 0.5 * win_w, c + 0.5 * win_w,
                                       base + sill, base + sill + win_h, rs0, rs1, base + FINISH,
                                       base + fh - SLAB, reveal, pref))
            for ci in sorted(stairs):
                c = centres[ci]
                rs0, rs1 = spans[ci]
                for k in range(v.k0, v.k1 - 1):          # landing between floor k and k + 1
                    base = (k + 0.5) * fh
                    wins.append(Window(vi, side, k, ci, "stair", (vi, side, "stair", ci),
                                       c - 0.5 * win_w, c + 0.5 * win_w, base + sill, base + sill + win_h,
                                       rs0, rs1, base + FINISH, base + fh - SLAB, reveal, 2.4))
        _limit_depths(v, wins)
        b.windows += wins

    _light(b, seed)
    _roof(b, seed)
    return b


def _limit_depths(v, wins):
    """Keep every room inside its volume and disjoint from all other rooms.

    Front rooms take a full-width band; side rooms behind the band may reach the
    middle of the volume, side rooms inside the band stop before the first front room.
    """
    fr_front = _frame(v, "front")
    front = [w for w in wins if w.side == "front"]
    band = 0.0
    for w in front:
        w.room_max = max(0.05, (v.y1 - v.y0) - w.reveal - WALL)
        w.depth = max(0.05, min(w.depth, w.room_max))
        band = max(band, w.reveal + w.room_max)    # amber lamps may deepen a room later
    if front:
        clear_left = fr_front[3] - max(w.rs1 for w in front)
        clear_right = min(w.rs0 for w in front)
    else:
        clear_left = clear_right = 0.5 * (v.x1 - v.x0)
    y_band = v.y1 - band - 0.05
    half = 0.5 * (v.x1 - v.x0)
    for w in wins:
        if w.side == "front":
            continue
        if w.side == "left":
            in_band, clear = v.y1 - w.rs0 > y_band, clear_left
        else:
            in_band, clear = v.y0 + w.rs1 > y_band, clear_right
        limit = half - w.reveal - 0.05
        if in_band:
            limit = min(limit, clear - w.reveal - 0.05)
        w.room_max = max(0.01, limit)
        w.depth = max(0.01, min(w.depth, limit))


# ------------------------------------------------------------------ light
def _lit(w, kelvin, power, style, tint=0.0, curtain=False, share=0.0):
    """Light a window; share is a partly drawn curtain, or for "side" the partition place."""
    w.state = "curtain" if curtain else "open"
    w.style = "curtain" if curtain else style
    w.kelvin = _clamp(kelvin, 1900.0, 7000.0)
    w.tint, w.power = tint, power
    w.share = 0.0 if curtain else share


def _dark(w):
    w.state, w.style, w.power, w.share = "dark", "ceiling", 0.0, 0.0


def _runs(ws):
    """Consecutive windows that share a unit (apartment or shop) on one floor."""
    out = []
    for w in ws:
        if out and out[-1][0].unit == w.unit:
            out[-1].append(w)
        else:
            out.append([w])
    return out


def _light_home(ws, r, p_home, activity, dead):
    """An apartment lights together: one lamp colour, partly drawn curtains, strips of
    ceiling, a dark partition and now and then a cool kitchen window."""
    p = _clamp(p_home * math.exp(0.8 * activity), 0.03, 0.75) * (0.1 if dead else 1.0)
    for unit in _runs(ws):
        if r.random() >= p:
            for w in unit:
                if r.random() < 0.025:
                    _lit(w, _uni(r, 2400, 2800), 0.3, "lamp")
            continue
        cls = _pick(r, PALETTE["home"])
        kelvin = _uni(r, cls[1], cls[2])
        style = _pick(r, HOME_STYLES)[1]
        power = _clamp(math.exp(0.3 * _normal(r)), 0.5, 1.6)
        if style == "tv":
            kelvin, power = _uni(r, 6000, 7000), power * 0.6
        main = int(r.random() * len(unit))
        kitchen = -1
        if len(unit) > 1 and r.random() < 0.12:
            kitchen = (main + 1 + int(r.random() * (len(unit) - 1))) % len(unit)
        for i, w in enumerate(unit):
            if i == kitchen:
                _lit(w, _uni(r, 5000, 6000), power * 1.1, "ceiling")
                continue
            if i != main and r.random() >= 0.75:
                continue
            own = style if (i == main or r.random() < 0.7) else _pick(r, HOME_STYLES[:3])[1]
            full = r.random() < 0.12
            share = 0.0
            if not full and r.random() < 0.22:
                share = _uni(r, 0.35, 0.7) * (1.0 if r.random() < 0.5 else -1.0)
            _lit(w, kelvin + 80.0 * _normal(r), power * _uni(r, 0.9, 1.1), own, curtain=full, share=share)


def _cap_runs(styles, cap=RUN_CAP):
    """A dark core or meeting room ends any run of lit office windows longer than cap.

    Blinds are not enough: seen from below, an upper floor shows its whole lit ceiling."""
    run = 0
    for i, style in enumerate(styles):
        run = run + 1 if style else 0
        if run > cap:
            styles[i], run = None, 0


def _light_office(ws, r, state):
    """Floor states with inertia; a full floor is a sequence of 3-6 window zones."""
    cls = _pick(r, PALETTE["office"])
    kelvin = _uni(r, cls[1], cls[2])
    tint = FLUO_TINT if r.random() < 0.4 else 0.0
    power = _clamp(math.exp(0.2 * _normal(r)), 0.6, 1.4)
    n, dim = len(ws), 1.0
    styles = [None] * n
    if state == "full":
        i = 0
        while i < n:
            size = 3 + int(r.random() * 4)
            zone = _pick(r, OFFICE_ZONES)[1]
            for j in range(i, min(n, i + size)):
                styles[j] = zone if r.random() < 0.95 else None
            i += size
    elif state in ("partial", "dim"):
        spans = 1 if (state == "dim" or r.random() < 0.7) else 2
        lo, hi = (0.08, 0.2) if state == "dim" else (0.2, 0.5)
        dim = 0.4 if state == "dim" else 1.0
        for _ in range(spans):
            zone = "strip" if state == "dim" else ("ceiling" if r.random() < 0.7 else "strip")
            length = max(1 if state == "dim" else 2, int(n * _uni(r, lo, hi)))
            start = int(r.random() * max(1, n - length + 1))
            for i in range(start, min(n, start + length)):
                if r.random() < 0.95:
                    styles[i] = zone
    else:
        styles = ["ceiling" if r.random() < 0.015 else None for _ in ws]
        dim = 0.6
    _cap_runs(styles)
    for w, style in zip(ws, styles):
        if style:
            _lit(w, kelvin + 60.0 * _normal(r), power * dim * _uni(r, 0.92, 1.08), style, tint)


def _light_shop(ws, r):
    """Shop units differ: open, late display, closed shutter or a lit partition behind the
    glass; two open shops never stand side by side."""
    prev = None
    for unit in _runs(ws):
        mode = _pick(r, SHOP_MODES)[1]
        if mode == "open" and prev == "open":
            mode = "late"
        prev = mode
        if mode == "closed":
            continue
        cls = _pick(r, PALETTE["shop"])
        kelvin = _uni(r, cls[1], cls[2])
        if mode == "open":
            style, power = "shop", _clamp(1.2 * math.exp(0.2 * _normal(r)), 0.9, 1.5)
        elif mode == "late":
            style, power = "lamp", _uni(r, 0.35, 0.6)
        else:
            style, power = "partition", _uni(r, 0.6, 0.9)
        for w in unit:
            _lit(w, kelvin + 50.0 * _normal(r), power * _uni(r, 0.95, 1.05), style)


def _light_lobby(ws, r):
    """A lit middle of the lobby; the rest of the ground floor stays dim."""
    n = len(ws)
    width = max(1, int(round(n * _uni(r, 0.3, 0.5))))
    start = max(0, min(n - width, (n - width) // 2 + int(round(_uni(r, -1.5, 1.5)))))
    kelvin, power = _uni(r, 3100, 3600), _uni(r, 0.9, 1.2)
    for i, w in enumerate(ws):
        if start <= i < start + width:
            _lit(w, kelvin, power, "shop")
        elif r.random() < 0.25:
            _lit(w, kelvin, 0.4, "strip")


def _light_stairs(b, seed, cool):
    """A stairwell is one vertical group: either lit on every landing or on a timer,
    when a short run of landings follows somebody up the stairs."""
    columns = {}
    for w in b.windows:
        if w.kind == "stair":
            columns.setdefault((w.vol, w.side, w.col), []).append(w)
    for key in sorted(columns):
        ws = sorted(columns[key], key=lambda w: w.floor)
        r = _rng(seed, b.key, "stair", *key)
        if r.random() < 0.5:
            length = min(len(ws), 2 + int(r.random() * 3))
            start = int(r.random() * max(1, len(ws) - length + 1))
            on = set(range(start, start + length))
        else:
            on = {i for i in range(len(ws)) if r.random() < 0.9}
        for i, w in enumerate(ws):
            if i not in on:
                continue
            if cool:
                _lit(w, _uni(r, 4200, 5000), _uni(r, 0.45, 0.65), "ceiling", FLUO_TINT)
            else:
                _lit(w, _uni(r, 2600, 3000), _uni(r, 0.45, 0.65), "ceiling")


def _amber(b, seed):
    """A few deep amber lamps per building: the warmest light at the back of the deepest rooms."""
    r = _rng(seed, b.key, "amber")
    pool = [w for w in b.windows if w.kind == "home" and w.state == "open"
            and w.style in ("lamp", "ceiling") and not w.share]
    for _ in range(min(len(pool), 1 + int(r.random() * 3))):
        w = pool.pop(int(r.random() * len(pool)))
        w.kelvin, w.style, w.power = _uni(r, 2000, 2300), "lamp", _uni(r, 1.05, 1.3)
        w.depth = max(w.depth, w.room_max)


def _light(b, seed):
    """Floor-grouped light: building mood, correlated floor activity, unit-level choices."""
    rl = _rng(seed, b.key, "light")
    p_home = _uni(rl, 0.3, 0.5) if b.family == "slab" else _uni(rl, 0.28, 0.46)
    activity, dead, states = [], [], []
    a, state = _normal(rl), None
    weights = tuple((wt * _uni(rl, 0.7, 1.3), name) for wt, name in OFFICE_STATES)
    for _ in range(b.floors):
        a = 0.55 * a + 0.835 * _normal(rl)
        activity.append(a)
        dead.append(rl.random() < 0.14)
        if state is None or rl.random() > 0.55:
            state = _pick(rl, weights)[1]
        if state == "full" and states[-2:] == ["full", "full"]:
            state = _pick(rl, weights[1:])[1]          # no lit slab deeper than two floors
        states.append(state)
    if b.floors >= 6:                      # every tall building keeps a quiet, dark floor
        quiet = min(range(1, b.floors), key=lambda k: activity[k])
        dead[quiet] = True
        if not {"dark", "dim"} & set(states[1:]):
            states[quiet] = "dark"
    stair_cool = rl.random() < 0.55
    floors = {}
    for w in b.windows:
        if w.kind != "stair":
            floors.setdefault(w.floor, []).append(w)
    for k in sorted(floors):
        rk = _rng(seed, b.key, "light", k)
        groups = {}
        for w in sorted(floors[k], key=lambda w: (w.vol, SIDE_RANK[w.side], w.s0)):
            groups.setdefault(w.kind, []).append(w)
        for kind, ws in groups.items():
            if kind == "home":
                _light_home(ws, rk, p_home, activity[k], dead[k])
            elif kind == "office":
                _light_office(ws, rk, states[k])
            elif kind == "shop":
                _light_shop(ws, rk)
            else:
                _light_lobby(ws, rk)
    _light_stairs(b, seed, stair_cool)
    _amber(b, seed)


# ------------------------------------------------------------------ roof
def _roof(b, seed):
    rr = _rng(seed, b.key, "roof")
    v = b.volumes[-1]
    fam = b.family
    if fam == "slab":
        sections = 2 if v.x1 - v.x0 >= 36 else 1
        wants = ["stair", "lift"] * sections + ["vents"] * (1 + int(rr.random() < 0.5))
        wants += ["mast"] * (rr.random() < 0.5) + ["hvac"] * (rr.random() < 0.4)
    elif fam == "tower":
        wants = ["lift"] + ["cooling"] * (2 + int(rr.random() < 0.5)) + ["hvac"] * (1 + int(rr.random() < 0.5))
        wants += ["mast"] * (b.height >= 40 or rr.random() < 0.3)
    else:
        wants = ["tank"] * (1 + int(rr.random() < 0.6)) + ["stair"] + ["hvac"] * (1 + int(rr.random() * 2.99))
        wants += ["vents"] * (rr.random() < 0.4)
    lo_x, hi_x = v.x0 + PARAPET_T + 0.5, v.x1 - PARAPET_T - 0.5
    lo_y, hi_y = v.y0 + PARAPET_T + 0.5, v.y1 - PARAPET_T - 0.5
    placed = []
    for kind in wants[:MAX_ROOF_ITEMS]:
        for _ in range(60):
            q = int(rr.random() * 4)
            hx, hy = ROOF_KIT[kind] if q % 2 == 0 else ROOF_KIT[kind][::-1]
            if hi_x - lo_x < 2 * hx or hi_y - lo_y < 2 * hy:
                break
            cx = _snap(_uni(rr, lo_x + hx, hi_x - hx), ROOF_GRID)
            cy = _snap(_uni(rr, lo_y + hy, hi_y - hy), ROOF_GRID)
            if cx - hx < lo_x or cx + hx > hi_x or cy - hy < lo_y or cy + hy > hi_y:
                continue
            if any(abs(cx - px) < hx + phx + 0.6 and abs(cy - py) < hy + phy + 0.6
                   for _, px, py, _, phx, phy in placed):
                continue
            placed.append((kind, cx, cy, q, hx, hy))
            break
    b.roof = [(kind, cx, cy, v.deck + 0.001, q) for kind, cx, cy, q, _, _ in placed]
    if b.height >= 45:
        corners = [(v.x0, v.y1), (v.x1, v.y1)] + ([(v.x0, v.y0), (v.x1, v.y0)] if b.height >= 90 else [])
        h = 0.5 * PARAPET_T
        b.beacons = [(x + (h if x == v.x0 else -h), y + (h if y == v.y0 else -h), v.z1 + 0.121)
                     for x, y in corners]
    b.crown = fam == "tower" and rr.random() < 0.5


# ------------------------------------------------------------------ city
def _far_line(b):
    """Fade and desaturate windows with distance; far facades take the haze material."""
    for w in b.windows:
        y = _world(b, b.volumes[w.vol], w.side, 0.5 * (w.s0 + w.s1), 0.5 * (w.z0 + w.z1))[1]
        extra = max(0.0, _depth(y) - FAR_START)
        w.fade = math.exp(-extra / FADE_LENGTH)
        w.desat = 1.0 - math.exp(-extra / DESAT_LENGTH)
    b.far = _depth(b.origin[1] + b.volumes[0].y1) > FAR_START


def _screen_lod(b, viewer):
    """Rooms only where a window is wide enough on a 1920 px frame to show them."""
    k = viewer.k if viewer else LENS_K
    near = viewer.y_max if viewer else REF_CAM[1]
    depth = -(b.origin[1] + b.volumes[0].y1) - near
    b.lod_px = b.win_w * k / depth * REF_WIDTH
    b.lod = 2 if b.lod_px >= LOD_PX[0] else 1 if b.lod_px >= LOD_PX[1] else 0


def _boxes(buildings):
    """World box of every volume: the occluders of both views."""
    out = []
    for b in buildings:
        ox, oy, oz = b.origin
        for vi, v in enumerate(b.volumes):
            out.append(((id(b), vi), (ox + v.x0, oy + v.y0, oz + v.z0), (ox + v.x1, oy + v.y1, oz + v.z1)))
    return out


def _hit(a, d, lo, hi, t_max):
    """Entry parameter of the ray a + t d into the box (slab test), or None."""
    t0, t1 = 0.0, t_max
    for k in range(3):
        if -1e-12 < d[k] < 1e-12:
            if a[k] < lo[k] or a[k] > hi[k]:
                return None
            continue
        ta, tb = (lo[k] - a[k]) / d[k], (hi[k] - a[k]) / d[k]
        if ta > tb:
            ta, tb = tb, ta
        if ta > t0:
            t0 = ta
        if tb < t1:
            t1 = tb
        if t0 > t1:
            return None
    return t0


def _seen_flat(viewer, frame, point, boxes, own):
    """True when a city point shows in the flat reflection: inside the frame, not behind a
    post of the glazing and not behind another volume (exact segment-box test from the
    camera mirrored in the pane)."""
    u, v = viewer.project(frame, point)
    if not (0.0 <= u <= 1.0 and 0.0 <= v <= 1.0):
        return False
    x, y, z, _ = viewer.poses[frame - 1]
    half = viewer.post * viewer.k / -y
    if any(abs(u - viewer.screen_x(frame, e)) < half for e in viewer.edges):
        return False
    eye = (x, -y, z)
    d = (point[0] - x, point[1] + y, point[2] - z)
    lo_x, hi_x = min(x, point[0]), max(x, point[0])
    for key, lo, hi in boxes:
        if key == own or hi[1] <= point[1] or hi[0] < lo_x or lo[0] > hi_x:
            continue
        if _hit(eye, d, lo, hi, 1.0 - 1e-6) is not None:
            return False
    return True


def _rows(b):
    """Windows of each floor (landings apart) in facade order."""
    rows = {}
    for w in b.windows:
        rows.setdefault((w.floor, w.kind == "stair"), []).append(w)
    for row in rows.values():
        row.sort(key=lambda w: (w.vol, SIDE_RANK[w.side], w.s0))
    return rows


def _group_lists(b, marked, span=2):
    """Whole facade groups around marked windows, each window in one group, in a stable
    facade order: an apartment, a shop, a landing, and for offices and lobbies the window
    with span neighbours on each side (a zone)."""
    rows, out, seen = _rows(b), [], set()
    for w in sorted(marked, key=lambda w: (w.floor, w.vol, SIDE_RANK[w.side], w.s0)):
        row = rows[(w.floor, w.kind == "stair")]
        if w.kind in ("home", "shop"):
            group = [x for x in row if x.unit == w.unit]
        elif w.kind == "stair":
            group = [w]
        else:
            i = next(i for i, x in enumerate(row) if x is w)
            group = row[max(0, i - span):i + span + 1]
        group = [x for x in group if id(x) not in seen]
        seen.update(id(x) for x in group)
        if group:
            out.append(group)
    return out


def _groups(b, marked, span=2):
    """The windows of _group_lists in one list."""
    return [w for group in _group_lists(b, marked, span) for w in group]


def _window_corners(b, w):
    v = b.volumes[w.vol]
    return [_world(b, v, w.side, s, z) for s, z in ((w.s0, w.z0), (w.s1, w.z0), (w.s1, w.z1), (w.s0, w.z1))] + \
        [_world(b, v, w.side, 0.5 * (w.s0 + w.s1), 0.5 * (w.z0 + w.z1))]


def _hero_calm(buildings, viewer, seed=0):
    """Selective reduction behind spec.continuity.hero; round two darkened all of it.

    The halo set holds the lit windows projected inside the halo disk on a frame of
    1...288, as in round two; seen in the ornament, it lies around the centre and along the
    eye line. Its far plane keeps only cold stairwells and rare warm kitchens, a sparse
    texture. In its near plane shop fronts and lobbies stay dark as in round two: the
    ornament shows any light on a black facade, and they would draw a belt along the eye
    line. Apartments, offices and landings of the near plane, and every window of the set
    really seen in the flat reflection (not hidden by a post or by another volume), keep
    CALM of their light: too faint for the flat reflection (two layers of about 4 %), still
    alive in the ornament (about 80 %). Chosen once in world space by stable facade groups,
    in every state. Returns the calmed windows and the size of the set."""
    if viewer is None:
        return 0, 0
    aspect = 16.0 / 9.0
    samples = []
    for f in range(1, viewer.frames + 1):
        depth = viewer.hero[1] - viewer.poses[f - 1][1]
        u, v = viewer.project(f, viewer.hero, mirror=False)
        rad = HERO_HALO * viewer.hero_r * viewer.k / depth
        if -rad < u < 1.0 + rad:
            samples.append((f, u, v, rad))
    if not samples:
        return 0, 0
    v_lo = min(v - rad * aspect for _, _, v, rad in samples) - 0.02
    v_hi = max(v + rad * aspect for _, _, v, rad in samples) + 0.02
    boxes, calmed, total = _boxes(buildings), 0, 0
    for b in buildings:
        halo, seen = [], []
        for w in b.windows:
            if w.state == "dark":
                continue
            points = _window_corners(b, w)
            c = points[4]
            if not v_lo < viewer.project(samples[0][0], c)[1] < v_hi:
                continue
            reach = 0.75 * max(w.s1 - w.s0, w.z1 - w.z0) * viewer.k / (-c[1] - viewer.y_max)   # > half diagonal
            inside = False
            for f, u, v, rad in samples:
                cu, cv = viewer.project(f, c)
                if (cu - u) ** 2 + ((cv - v) / aspect) ** 2 > (rad + reach) ** 2:
                    continue
                uv = [viewer.project(f, p) for p in points[:4]]
                us, vs = [p[0] for p in uv], [p[1] for p in uv]
                du = max(min(us) - u, 0.0, u - max(us))
                dv = max(min(vs) - v, 0.0, v - max(vs)) / aspect
                if du * du + dv * dv > rad * rad:
                    continue
                inside = True
                if any(_seen_flat(viewer, f, p, boxes, (id(b), w.vol)) for p in points):
                    seen.append(w)
                    break
            if inside:
                halo.append(w)
        total += len(halo)
        far = [w for w in halo if _depth(_window_corners(b, w)[4][1]) > FAR_PLANE]
        near = [w for w in halo if _depth(_window_corners(b, w)[4][1]) <= FAR_PLANE]
        for group in _group_lists(b, far):
            _far_texture(b, group, seed)
        street = [w for w in near if w.kind in ("shop", "lobby")]
        for x in _groups(b, street):          # shop fronts on the eye line stay dark: no belt
            if x.kind in ("shop", "lobby"):
                _dark(x)
                x.rule = "hero"
        for x in _groups(b, [w for w in near + seen if w.kind not in ("shop", "lobby")]):
            if x.state != "dark" and x.rule != "hero":
                x.power *= CALM
                x.rule = "hero"
                calmed += 1
    return calmed, total


def _far_texture(b, group, seed):
    """Far plane of the halo set: a stairwell turns cold, an apartment keeps at most one warm
    kitchen (two in five do), offices, shops and lobbies go dark."""
    w0 = group[0]
    r = _rng(seed, b.key, "far", w0.floor, w0.vol, w0.side, w0.col)
    lit = [w for w in group if w.state != "dark"]
    if w0.kind == "stair":
        for w in lit:
            _lit(w, _uni(r, 4300, 5000), w.power, "ceiling", FLUO_TINT)
    elif w0.kind == "home" and lit and r.random() < 0.4:
        keep = lit[int(r.random() * len(lit))]
        for w in lit:
            if w is keep:
                _lit(w, _uni(r, 2700, 3100), _uni(r, 0.8, 1.1), "ceiling")
            else:
                _dark(w)
    else:
        for w in lit:
            _dark(w)
    for w in group:
        w.rule = "far"


def _ball_point(viewer, frame, point):
    """Mirror point on the ornament for a city point (three fixed-point steps of the inverse
    reflection) and its image position, or None when that point faces away from the camera."""
    eye = viewer.camera_at(frame)[0]
    h = viewer.hero
    out = _unit(tuple(p - c for p, c in zip(point, h)))
    hit = h
    for _ in range(3):
        inc = _unit(tuple(a - e for a, e in zip(hit, eye)))
        n = _unit(tuple(o - i for o, i in zip(out, inc)))
        hit = tuple(c + viewer.hero_r * x for c, x in zip(h, n))
        out = _unit(tuple(p - q for p, q in zip(point, hit)))
    if _dot(n, tuple(e - q for e, q in zip(eye, hit))) <= 0:
        return None
    return hit, out, _ball_uv(viewer, frame, hit)


def _seen_ball(viewer, frame, point, boxes, own):
    """True when the ornament shows a city point on this close-up frame: the mirror point on
    the sphere facing the camera, inside the frame, a clear path through the glazing and no
    other volume between."""
    mirror = _ball_point(viewer, frame, point)
    if mirror is None:
        return False
    hit, out, (u, v) = mirror
    if not viewer.through_glass(hit, out):
        return False
    if not (0.0 <= u <= 1.0 and 0.0 <= v <= 1.0):
        return False
    d = tuple(p - q for p, q in zip(point, hit))
    lo_x, hi_x = min(hit[0], point[0]), max(hit[0], point[0])
    for key, lo, hi in boxes:
        if key == own or hi[1] <= point[1] or hi[0] < lo_x or lo[0] > hi_x:
            continue
        if _hit(hit, d, lo, hi, 1.0 - 1e-6) is not None:
            return False
    return True


def _ball_uv(viewer, frame, point):
    """Image position of a room point on a close-up frame (inverse of Viewer.ray's camera)."""
    eye, forward, shift, lens = viewer.camera_at(frame)
    right = _unit(_cross(forward, (0.0, 0.0, 1.0)))
    up = _cross(right, forward)
    d = tuple(p - e for p, e in zip(point, eye))
    depth = _dot(d, forward)
    k = lens / viewer.sensor
    return 0.5 - shift + _dot(d, right) / depth * k, 0.5 - _dot(d, up) / depth * k * 16.0 / 9.0


def _stage_near(buildings, viewer, seed=0):
    """Life in a few near apartments that both views show: one drawn curtain, one side
    partition under a lit ceiling, two calm gradients through the rooms.

    Candidates are lit apartments with rooms (level of detail 2), untouched by the other
    passes, nearest first; an apartment qualifies when the flat reflection shows it on 115,
    173, 250 or 279 and the ornament on 372, 408 or 432. Returns the staged apartments."""
    if viewer is None:
        return []
    last = viewer.marks["closeup_last"]
    flat = [f for f in (115, 173, 250, 279) if f <= viewer.frames]
    ball = [f for f in (last - 60, last - 24, last) if f > viewer.marks["hold"]]
    boxes, units = _boxes(buildings), []
    for b in buildings:
        if b.lod < 2:
            continue
        rows = {}
        for w in b.windows:
            if w.kind == "home":
                rows.setdefault((w.floor, w.vol, w.side, w.unit), []).append(w)
        for key, ws in rows.items():
            if ws[0].z0 + b.origin[2] < EYE_CLEAR:
                continue                     # no staged light in the eye-level band
            if any(w.state != "dark" for w in ws) and not any(w.rule for w in ws):
                ws.sort(key=lambda w: w.s0)
                y = _window_corners(b, ws[0])[4][1]
                units.append((round(_depth(y), 1), b.key, str(b.id), key[0], key[1], SIDE_RANK[key[2]], ws[0].s0, b, ws))
    units.sort(key=lambda item: item[:7])
    wanted = ["curtain", "side", "gradient", "gradient"]
    staged = []
    for *_, b, ws in units:
        if not wanted:
            break
        style = wanted[0]
        if style == "gradient" and len(ws) < 2:
            continue
        lit = [w for w in ws if w.state != "dark"]
        own = (id(b), ws[0].vol)
        if not any(_seen_flat(viewer, f, _window_corners(b, w)[4], boxes, own) for f in flat for w in lit):
            continue
        if not any(_seen_ball(viewer, f, _window_corners(b, w)[4], boxes, own) for f in ball for w in lit):
            continue
        wanted.pop(0)
        r = _rng(seed, b.key, "stage", ws[0].floor, ws[0].vol, ws[0].side, ws[0].col)
        main = max(lit, key=lambda w: w.power)
        if style == "curtain":
            _lit(main, _uni(r, 2600, 3000), main.power, "curtain", curtain=True)
            touched = [main]
        elif style == "side":
            _lit(main, main.kelvin, main.power, "side",
                 share=_uni(r, 0.3, 0.5) * (1.0 if r.random() < 0.5 else -1.0))
            touched = [main]
        else:
            i0 = ws.index(main)
            for i, w in enumerate(ws):
                _lit(w, main.kelvin + 30.0 * abs(i - i0), main.power * max(0.35, 0.6 ** abs(i - i0)), "lamp")
            touched = list(ws)
        for w in touched:
            w.rule = "stage"
        staged.append((b.id, style, ws[0].floor, ws[0].side, len(touched)))
    return staged


def _halo_samples(viewer):
    """Frames of 1...288 where the halo disk of spec.continuity.hero touches the frame:
    (frame, u, v, radius in frame widths)."""
    out = []
    for f in range(1, viewer.frames + 1):
        u, v = viewer.project(f, viewer.hero, mirror=False)
        rad = HERO_HALO * viewer.hero_r * viewer.k / (viewer.hero[1] - viewer.poses[f - 1][1])
        if -rad < u < 1.0 + rad:
            out.append((f, u, v, rad))
    return out


def _in_halo(viewer, samples, corners):
    """True when an opening projects into the halo disk on one of the sampled frames."""
    aspect = 16.0 / 9.0
    for f, u, v, rad in samples:
        uv = [viewer.project(f, c) for c in corners]
        us, vs = [p[0] for p in uv], [p[1] for p in uv]
        du = max(min(us) - u, 0.0, u - max(us))
        dv = max(min(vs) - v, 0.0, v - max(vs)) / aspect
        if du * du + dv * dv <= rad * rad:
            return True
    return False


def label_box(viewer):
    """Screen box of the 2600 label of unit 10 on LABEL["frame"]: the front edge of the island
    from end to end, LABEL["drop"] below and LABEL["rise"] above its top, plus 4 px at 960.
    An assumption from tasks/fourth-10-drawing.md (one label anchored on the dimension line
    along the island); the room is seen straight through the glass, not mirrored."""
    isl, f = viewer.drawing["island"], LABEL["frame"]
    pts = [(x, isl["y"][0], isl["top_z"] + dz) for x in isl["x"] for dz in (-LABEL["drop"], LABEL["rise"])]
    uv = [viewer.project(f, p, mirror=False) for p in pts]
    return (min(u for u, _ in uv) - 4 / 960, min(v for _, v in uv) - 4 / 540,
            max(u for u, _ in uv) + 4 / 960, max(v for _, v in uv) + 4 / 540)


def _on_label(viewer, box, corners):
    uv = [viewer.project(LABEL["frame"], c) for c in corners]
    return not (max(u for u, _ in uv) < box[0] or min(u for u, _ in uv) > box[2] or
                max(v for _, v in uv) < box[1] or min(v for _, v in uv) > box[3])


def _depth_cues(buildings, viewer, seed=0):
    """Round 4: two groups that the ornament really shows, at two distances, so that the
    depth between houses reads in the small reflection.

    Near plane: the nearest apartment of two or more windows above the eye line whose two
    neighbouring windows the ornament shows on every frame of CUE_FRAMES. One window is
    dimmed over half its width by the existing partly drawn curtain, a heavier cloth
    (CUE_CLOTH), the next one shows a warm lamp at the back of its deepest room. Second plane:
    the nearest stairwell at least CUE_GAP times farther that the ornament shows with two
    landings or more on every frame; every landing gets the same low, cold light, so the
    sub-pixel landings read as one soft strip of less contrast. Candidates come from
    visibility (inverse mirror point, exact occlusion, glazing and posts), nearest first,
    ties by world position, never from lot ids, so a renumbered layout of 01 picks the same
    places. They keep CUE_SPOT_CLEAR spot radii from the free spot at 432, stay out of the
    halo of the hero on 1...288, off the 2600 label on 115 and off the drawing lines while it
    is read. Light and one curtain cloth only: the same in every state, forward and in
    reverse. Returns one record per group."""
    if viewer is None or viewer.contract is None:
        return []
    frames = [f for f in CUE_FRAMES if viewer.marks["hold"] < f <= viewer.marks["closeup_last"]]
    if not frames:
        return []
    last, boxes = frames[-1], _boxes(buildings)
    halo, drawing, label = _halo_samples(viewer), _drawing_frames(viewer), label_box(viewer)

    def shown(b, w, f):
        return _seen_ball(viewer, f, _window_corners(b, w)[4], boxes, (id(b), w.vol))

    def clear(b, ws):
        for w in ws:
            corners = _window_corners(b, w)
            mirror = _ball_point(viewer, last, corners[4])
            if mirror and math.hypot(mirror[2][0] - SPOT_UV[0],
                                     (mirror[2][1] - SPOT_UV[1]) * 9.0 / 16.0) < CUE_SPOT_CLEAR * SPOT_R:
                return False
            if _in_halo(viewer, halo, corners[:4]) or _on_label(viewer, label, corners[:4]) or \
                    _on_drawing(viewer, drawing, b, w, boxes):
                return False
        return True

    def place(b, ws):
        c = [sum(p) / len(ws) for p in zip(*(_window_corners(b, w)[4] for w in ws))]
        return round(math.dist(c, viewer.hero), 1), round(c[0], 2), round(c[2], 2), tuple(c)

    near = []
    for b in buildings:
        if b.lod < 2:
            continue
        units = {}
        for w in b.windows:
            if w.kind == "home" and w.energy is None:
                units.setdefault((w.floor, w.vol, w.side, w.unit), []).append(w)
        for ws in units.values():
            if len(ws) >= 2 and not any(w.rule for w in ws) and ws[0].z0 + b.origin[2] >= EYE_CLEAR:
                ws.sort(key=lambda w: w.s0)
                for a, c in zip(ws, ws[1:]):
                    near.append(place(b, [a, c]) + (b, a, c))
    near.sort(key=lambda item: item[:3])
    out = []
    for dist, _, _, centre, b, a, c in near:
        if all(shown(b, w, f) for w in (a, c) for f in frames) and clear(b, [a, c]):
            r = _rng(seed, "cue", "near", *(round(x, 1) for x in centre))
            kelvin = _uni(r, *CUE_NEAR_K)
            _lit(c, kelvin, CUE_NEAR_POWER, "lamp")
            _lit(a, kelvin + 60.0, 0.85 * CUE_NEAR_POWER, "lamp", share=0.5)   # cloth away from c
            a.cloth = CUE_CLOTH
            for w in (a, c):
                w.depth, w.rule = min(w.room_max, max(w.depth, CUE_DEPTH)), "cue"
            out.append(dict(plane="near", lot=b.id, kind="apartment", floor=a.floor, side=a.side, windows=[a, c],
                            centre=centre, distance=dist, kelvin=kelvin, building=b))
            break
    if not out:
        return out
    far = []
    for b in buildings:
        columns = {}
        for w in b.windows:
            if w.kind == "stair":
                columns.setdefault((w.vol, w.side, w.col), []).append(w)
        for ws in columns.values():
            if len(ws) >= 2 and not any(w.rule for w in ws):
                ws.sort(key=lambda w: w.floor)
                far.append(place(b, ws) + (b, ws))
    far.sort(key=lambda item: item[:3])
    for dist, _, _, centre, b, ws in far:
        if dist < CUE_GAP * out[0]["distance"]:
            continue
        if all(sum(shown(b, w, f) for w in ws) >= 2 for f in frames) and clear(b, ws):
            r = _rng(seed, "cue", "far", *(round(x, 1) for x in centre))
            kelvin = _uni(r, *CUE_FAR_K)
            for w in ws:
                _lit(w, kelvin, CUE_FAR_POWER, "ceiling", FLUO_TINT)
                w.rule = "cue"
            out.append(dict(plane="far", lot=b.id, kind="stairwell", floor=ws[0].floor, side=ws[0].side, windows=ws,
                            centre=centre, distance=dist, kelvin=kelvin, building=b))
            break
    return out


def _segment_box(p, q, box):
    """Liang-Barsky: does the segment pq cross the box (u0, v0, u1, v1)?"""
    t0, t1 = 0.0, 1.0
    du, dv = q[0] - p[0], q[1] - p[1]
    for pk, qk in ((-du, p[0] - box[0]), (du, box[2] - p[0]), (-dv, p[1] - box[1]), (dv, box[3] - p[1])):
        if pk == 0:
            if qk < 0:
                return False
            continue
        t = qk / pk
        if pk < 0:
            t0 = max(t0, t)
        else:
            t1 = min(t1, t)
        if t0 > t1:
            return False
    return True


def drawing_lines(viewer):
    """Lines the drawing of unit 10 builds and holds for reading: the island outline at
    its 0.92 m top and the stone cheek, both from spec.continuity."""
    d = viewer.drawing
    soffit, stone, isl = d["soffit_z"], d["stone_x"][1], d["island"]
    lines = [((stone, viewer.room_y, 0.0), (stone, viewer.room_y, soffit))]
    corners = [(x, y, z) for x in isl["x"] for y in isl["y"] for z in (0.0, isl["top_z"])]
    lines += [(a, c) for a in corners for c in corners if a < c and sum(p != q for p, q in zip(a, c)) == 1]
    return lines


def _drawing_frames(viewer):
    """Frames of DRAWING_READ with the drawing pane span and the screen segments of its lines."""
    lines, frames = drawing_lines(viewer), []
    for f in range(DRAWING_READ[0], min(DRAWING_READ[1], viewer.frames) + 1):
        span = viewer.contract.spans(f).get("drawing")
        if span:
            segs = [(viewer.project(f, p, mirror=False), viewer.project(f, q, mirror=False)) for p, q in lines]
            frames.append((f, span, segs, viewer.poses[f - 1]))
    return frames


def _on_drawing(viewer, frames, b, w, boxes):
    """True when the flat reflection shows the opening on a drawing line on a reading frame
    (2 px of margin at 960 px, inside the drawing pane, posts and other volumes counted)."""
    tol_u, tol_v = 2.0 / 960, 2.0 / 540
    k, aspect = viewer.k, 16.0 / 9.0
    points = _window_corners(b, w)
    for f, (a, c), segs, (x, y, z, shift) in frames:
        us, vs = [], []
        for px, py, pz in points[:4]:
            scale = k / (-py - y)
            us.append(0.5 - shift + (px - x) * scale)
            vs.append(0.5 - (pz - z) * scale * aspect)
        box = (max(min(us) - tol_u, a), min(vs) - tol_v, min(max(us) + tol_u, c), max(vs) + tol_v)
        if box[0] >= box[2] or box[1] > 1.0 or box[3] < 0.0:
            continue
        if not any(_segment_box(p, q, box) for p, q in segs):
            continue
        if any(_seen_flat(viewer, f, p, boxes, (id(b), w.vol)) for p in points):
            return True
    return False


def _drawing_guard(buildings, viewer):
    """Quiet the groups whose reflection would cut a drawing line while the drawing is read.

    Checked on every frame of DRAWING_READ inside the drawing pane, with 2 px of margin at
    960 px and the visibility of the hero pass. An apartment or a shop is quieted whole, an
    office or lobby window alone (offices show single dark windows anyway); a quieted
    window keeps QUIET of its light, a group already calmed behind the hero included."""
    if viewer is None or viewer.contract is None:
        return 0
    frames, boxes, quieted = _drawing_frames(viewer), _boxes(buildings), 0
    for b in buildings:
        marked = [w for w in b.windows if w.state != "dark" and w.rule not in ("spot", "drawing")
                  and _on_drawing(viewer, frames, b, w, boxes)]
        for x in _groups(b, marked, span=0):
            if x.state != "dark" and x.rule not in ("spot", "drawing"):
                x.power *= QUIET              # a calmed group behind the hero gets quieter still
                x.rule = "drawing"
                quieted += 1
    return quieted


def _free_spot(buildings, viewer):
    """Keep dark the groups the ornament shows around SPOT_UV on the last close-up frame.

    Rays of core.extension.reflection_ray (same formulas) over a disk of radius SPOT_R leave
    through clear glazing; the first volume each ray meets marks the windows near its hit,
    within the diagonal of the sample grid. Apartments and shops go dark whole, office
    windows alone, in every state."""
    if viewer is None:
        return 0
    frame, n = viewer.marks["closeup_last"], 41           # about two samples per pixel at 960
    du_step = 2.0 * SPOT_R / (n - 1)
    a = viewer.ray(frame, SPOT_UV[0], SPOT_UV[1])
    c = viewer.ray(frame, SPOT_UV[0] + du_step, SPOT_UV[1])
    if a is None or c is None:
        return 0
    step = math.acos(max(-1.0, min(1.0, _dot(a[1], c[1]))))
    rays, reach = [], 1.0 + 2.0 / (n - 1)      # one sample step beyond the rim
    for i in range(-1, n + 1):
        for j in range(-1, n + 1):
            du, dv = 2.0 * i / (n - 1) - 1.0, 2.0 * j / (n - 1) - 1.0
            if du * du + dv * dv > reach * reach + 1e-9:
                continue
            ray = viewer.ray(frame, SPOT_UV[0] + du * SPOT_R, SPOT_UV[1] + dv * SPOT_R * 16.0 / 9.0)
            if ray and viewer.through_glass(*ray):
                rays.append(ray)
    by_key = {(id(b), vi): b for b in buildings for vi in range(len(b.volumes))}
    boxes = _boxes(buildings)
    marked = {}
    for hit, d in rays:
        best = None
        for key, lo, hi in boxes:
            t = _hit(hit, d, lo, hi, 1e9)
            if t is not None and (best is None or t < best[0]):
                best = (t, key)
        if best is None:
            continue
        t, key = best
        b, vi = by_key[key], key[1]
        p = tuple(h + t * e for h, e in zip(hit, d))
        lo, hi = next((lo, hi) for k_, lo, hi in boxes if k_ == key)
        face = min(range(3), key=lambda k: min(abs(p[k] - lo[k]), abs(p[k] - hi[k])))
        # the diagonal between samples, stretched along the face when the ray grazes it
        tol = 0.75 * step * t / max(0.2, abs(d[face])) + 0.05
        for w in b.windows:
            if w.vol != vi:
                continue
            q = _window_corners(b, w)
            if all(min(e[k] for e in q) - tol <= p[k] <= max(e[k] for e in q) + tol for k in range(3)):
                marked.setdefault(id(b), (b, []))[1].append(w)
    count = 0
    for b, ws in marked.values():
        for x in _groups(b, ws, span=0):
            if x.state != "dark":
                count += 1
            _dark(x)
            x.rule = "spot"
    return count


def _flat_mean(style):
    """Mean of the flat glow over the opening height."""
    return sum(_flat_glow(style, h) for h in (0.0, 0.25, 0.5, 0.75, 1.0)) / 5.0


def _merge_far(b, viewer):
    """Lit windows below MERGE_PX in every view that shows them merge by energy.

    A facade qualifies when no camera of the film shows it in the flat reflection (it stays
    outside the frame on every frame of 1...288; the close-up turns inside that cone) and
    its windows are narrower than MERGE_PX in the ornament on the last close-up frame,
    measured at the centre of the ornament where it magnifies most. A run of lit windows of
    one floor and kind becomes one flat cell over the same rectangle of facade with the same
    emitted light; dark windows stay. Returns the number of windows merged."""
    if viewer is None:
        return 0
    magnify = 0.5 * viewer.ball_radius_px(viewer.marks["closeup_last"])   # px per radian
    merged, out = 0, []
    faces = {}
    for w in b.windows:
        faces.setdefault((w.vol, w.side), []).append(w)
    for (vi, side), ws in sorted(faces.items(), key=lambda item: (item[0][0], SIDE_RANK[item[0][1]])):
        v = b.volumes[vi]
        fr = _frame(v, side)
        corners = [_world(b, v, side, s, z) for s in (0.0, fr[3]) for z in (v.z0, v.z1)]
        near = min(math.dist(viewer.hero, p) for p in corners)
        if b.win_w / near * magnify >= MERGE_PX or _in_flat_view(viewer, corners):
            out += ws
            continue
        rows = {}
        for w in ws:
            rows.setdefault(w.floor if w.kind != "stair" else None, []).append(w)
        out += rows.pop(None, [])            # landings stay single, one per stairwell
        for key in sorted(rows):
            run = []
            for w in sorted(rows[key], key=lambda w: w.s0) + [None]:
                if w is not None and w.state != "dark" and (
                        not run or ((run[-1].z0, run[-1].z1, run[-1].kind) == (w.z0, w.z1, w.kind)
                                    and _gap_free(ws, run[-1].s1, w.s0, w.z0, w.z1))):
                    run.append(w)
                    continue
                if len(run) > 1:
                    out.append(_merged_cell(run))
                    merged += len(run)
                else:
                    out += run
                run = []
                if w is not None:
                    if w.state == "dark":
                        out.append(w)
                    else:
                        run = [w]
    if merged:                                   # untouched buildings keep their window order
        b.windows = out
    return merged


def _gap_free(ws, s0, s1, z0, z1):
    """No other opening of the facade lies in the wall between two windows of a run."""
    return not any(w.s0 < s1 and w.s1 > s0 and w.z0 < z1 and w.z1 > z0 for w in ws)


def _in_flat_view(viewer, corners):
    """True when a facade can enter the flat reflection on some frame of 1...288."""
    for f in range(1, viewer.frames + 1, 4):
        uv = [viewer.project(f, p) for p in corners]
        if min(u for u, _ in uv) < 1.02 and max(u for u, _ in uv) > -0.02 and \
                min(v for _, v in uv) < 1.02 and max(v for _, v in uv) > -0.02:
            return True
    return False


def _merged_cell(run):
    """One flat cell for a run of lit windows: the same rectangle sum of emitted light."""
    first, last = run[0], run[-1]
    area = (last.s1 - first.s0) * (first.z1 - first.z0)
    energy = [0.0, 0.0, 0.0]
    for w in run:
        g = _flat_mean(w.style) * (w.s1 - w.s0) * (w.z1 - w.z0) / area
        for i, c in enumerate(window_rgb(w)):
            energy[i] += c * g
    lum = 0.2126 * energy[0] + 0.7152 * energy[1] + 0.0722 * energy[2]
    top = max(run, key=lambda w: w.power)
    return Window(first.vol, first.side, first.floor, first.col, first.kind, first.unit, first.s0, last.s1,
                  first.z0, first.z1, first.s0, last.s1, first.z0, first.z1, first.reveal, 0.01,
                  state="open", style="merged", kelvin=top.kelvin, tint=top.tint, power=lum,
                  energy=tuple(energy), room_max=0.01, count=sum(w.count for w in run))


def plan_city(lots, seed, view_x=(-7.0, 7.0), viewer=None, ground_z=GROUND_Z, street_end=STREET_FAR_Y):
    """Plan all lots; output order and every building depend on ids, not on list order.

    Without a viewer (first-round call) the camera reference REF_CAM stands in and the
    passes that need the camera (hero, free spot, staging, depth cues, drawing, merging)
    are skipped."""
    report, buildings, seen = [], [], {}
    for lot in sorted(lots, key=lambda lot: (_key(lot["id"]), str(lot["id"]))):
        key = _key(lot["id"])
        variant = seen.get(key, 0)
        seen[key] = variant + 1
        if variant:
            report.append("lot %s: duplicate id, variant %d" % (lot["id"], variant))
        b = plan_building(lot, seed, view_x, report, variant, ground_z, street_end)
        if b is not None:
            _far_line(b)
            _screen_lod(b, viewer)
            buildings.append(b)
    calm, halo = _hero_calm(buildings, viewer, seed)
    if halo:
        report.append("hero: %d lit windows projected behind spec.continuity.hero; far plane thinned "
                      "to cold stairs and warm kitchens, shop fronts dark, %d windows of near or really seen "
                      "groups calmed"
                      % (halo, calm))
    spot = _free_spot(buildings, viewer)
    if spot:
        report.append("spot: %d windows kept dark at the free spot of the ornament" % spot)
    for staged in _stage_near(buildings, viewer, seed):
        report.append("stage: lot %s %s on floor %d, %s facade (%d windows)" % staged)
    for cue in _depth_cues(buildings, viewer, seed):
        x, y, z = cue["centre"]
        report.append("cue: %s plane, %s of lot %s, %d windows at (%.1f, %.1f, %.1f), %.1f m from the "
                      "ornament, %.0f K" % (cue["plane"], cue["kind"], cue["lot"], len(cue["windows"]), x, y, z,
                                            cue["distance"], cue["kelvin"]))
    quiet = _drawing_guard(buildings, viewer)
    if quiet:
        report.append("drawing: %d windows quieted under the drawing lines" % quiet)
    merged = sum(_merge_far(b, viewer) for b in buildings)
    if merged:
        report.append("merge: %d sub-pixel windows merged by energy into flat cells" % merged)
    faces = {id(b): estimate_faces(b) for b in buildings}
    total = sum(faces.values())
    for b in sorted(buildings, key=lambda b: -(b.origin[0] ** 2 + b.origin[1] ** 2)):
        while total > FACE_BUDGET and b.lod > 0:
            b.lod -= 1
            new = estimate_faces(b)
            total += new - faces[id(b)]
            faces[id(b)] = new
            report.append("lot %s: level of detail %d (face budget)" % (b.id, b.lod))
        if total <= FACE_BUDGET:
            break
    return City(buildings, report, total)


# ------------------------------------------------------------------ geometry
def _zlines(v, wins):
    zs = {_k(v.z0): v.z0, _k(v.z1): v.z1}
    for w in wins:
        zs[_k(w.z0)] = w.z0
        zs[_k(w.z1)] = w.z1
    return [z for _, z in sorted(zs.items())]


def _facade_layout(length, zl, wins):
    """Conforming grid: window edges cut the facade, wall rows are merged into runs."""
    ss = {_k(0.0): 0.0, _k(length): length}
    for w in wins:
        ss[_k(w.s0)] = w.s0
        ss[_k(w.s1)] = w.s1
    keys = sorted(ss)
    s_lines = [ss[q] for q in keys]
    s_idx = {q: i for i, q in enumerate(keys)}
    z_idx = {_k(z): j for j, z in enumerate(zl)}
    covered, spans = set(), []
    for w in wins:
        i0, i1, j0, j1 = s_idx[_k(w.s0)], s_idx[_k(w.s1)], z_idx[_k(w.z0)], z_idx[_k(w.z1)]
        spans.append((i0, i1, j0, j1))
        for i in range(i0, i1):
            for j in range(j0, j1):
                if (i, j) in covered:
                    raise ValueError("overlapping windows")
                covered.add((i, j))
    runs = []
    for j in range(len(zl) - 1):
        i = 0
        while i < len(s_lines) - 1:
            if (i, j) in covered:
                i += 1
                continue
            start = i
            while i < len(s_lines) - 1 and (i, j) not in covered:
                i += 1
            runs.append((j, start, i))
    return s_lines, spans, runs


def _glow(style, face, t, h):
    """Relative luminance in a lit room; t: 0 window plane..1 back wall, h: 0 floor..1 ceiling."""
    if style == "curtain":
        return {"back": 0.8, "ceil": 0.35, "side": 0.35, "floor": 0.2}.get(face, 0.25)
    if style == "strip":       # dark back wall: from the street only a band of lit ceiling reads
        return {"back": 0.05, "ceil": 0.95 - 0.45 * t, "side": 0.08 + 0.22 * h, "floor": 0.04}.get(face, 0.1)
    if style == "partition":   # a dark partition right behind the glass, light spills over it
        return {"back": 0.03, "ceil": 0.6, "side": 0.1 * h, "floor": 0.03}.get(face, 0.06)
    if style == "side":        # a side partition across the room, its ceiling lit on the open side
        return {"back": 0.3 + 0.3 * h, "ceil": 0.95 - 0.35 * t, "side": 0.18 + 0.25 * h,
                "floor": 0.12 + 0.1 * t, "partition": 0.4 + 0.3 * h - 0.15 * t}.get(face, 0.15)
    if style == "lamp":
        return {"back": 0.9 - 0.35 * h, "ceil": 0.2 + 0.3 * t, "side": 0.2 + 0.35 * t - 0.1 * h,
                "floor": 0.25 + 0.35 * t}.get(face, 0.2)
    if style == "tv":
        return {"back": 0.55 - 0.2 * h, "ceil": 0.1 + 0.1 * t, "side": 0.12 + 0.15 * t,
                "floor": 0.1 + 0.2 * t}.get(face, 0.1)
    if style == "shop":
        return {"back": 0.95 - 0.15 * h, "ceil": 1.0, "side": 0.75, "floor": 0.55 + 0.1 * t}.get(face, 0.4)
    return {"back": 0.45 + 0.4 * h, "ceil": 0.7 + 0.3 * t, "side": 0.25 + 0.25 * t + 0.25 * h,
            "floor": 0.2 + 0.15 * t}.get(face, 0.25)


def _haze_rgb():
    r, g, b = HAZE_RGB
    lum = 0.2126 * r + 0.7152 * g + 0.0722 * b
    return (r / lum, g / lum, b / lum)


def window_rgb(w):
    """Scene-linear colour of a lit window before the room glow: lamp colour, power,
    and the far line pulled towards the dusk haze. A merged cell carries its own light."""
    if w.energy is not None:
        return w.energy
    base, haze, m = kelvin_rgb(w.kelvin, w.tint), _haze_rgb(), w.desat
    scale = w.power * w.fade
    return tuple(((1.0 - m) * c + m * h) * scale for c, h in zip(base, haze))


def _flat_glow(style, h):
    """Glow of an opening without a room: strips and partitions keep a lit head."""
    if style == "merged":
        return 1.0
    if style in ("strip", "partition", "side"):
        return _glow(style, "back", 0.5, h) * (1.0 - h) + _glow(style, "ceil", 0.0, h) * h
    return _glow(style, "back", 0.5, 0.5)


def _cavity(m, fr, w, s_pts, z_pts, lod, haze=None):
    """Opening at the chosen detail: a room pocket, a shallow pocket or a flat lit cell."""
    r, s0, s1, z0, z1 = w.reveal, w.s0, w.s1, w.z0, w.z1
    u, n = (fr[1][0], fr[1][1], 0.0), (fr[2][0], fr[2][1], 0.0)
    nu, nn = (-u[0], -u[1], 0.0), (-n[0], -n[1], 0.0)
    lit = w.state != "dark"
    rgb = window_rgb(w) if lit else ZERO
    if w.energy is not None:
        lod = 0
    if lod <= 0:
        pts = ([(s, z0) for s in s_pts] + [(s1, z) for z in z_pts[1:-1]] + [(s, z1) for s in reversed(s_pts)]
               + [(s0, z) for z in reversed(z_pts[1:-1])])
        light = [_mul(rgb, _flat_glow(w.style, (z - z0) / (z1 - z0))) for _, z in pts]
        m.face([_pt(fr, s, z) for s, z in pts], INTERIOR, "room", n, light)
        return
    deep = r if lod >= 2 else r + LOD1_DEPTH

    def reveal(pts, normal):
        m.face(pts, FACADE, "reveal", normal, [haze(p) for p in pts] if haze else None)
    reveal([_pt(fr, s, z0) for s in s_pts] + [_pt(fr, s1, z0, deep), _pt(fr, s0, z0, deep)], UP)
    reveal([_pt(fr, s, z1) for s in s_pts] + [_pt(fr, s1, z1, deep), _pt(fr, s0, z1, deep)], DOWN)
    reveal([_pt(fr, s0, z) for z in z_pts] + [_pt(fr, s0, z1, deep), _pt(fr, s0, z0, deep)], u)
    reveal([_pt(fr, s1, z) for z in z_pts] + [_pt(fr, s1, z1, deep), _pt(fr, s1, z0, deep)], nu)
    if lod == 1:
        back = [(s0, z0), (s1, z0), (s1, z1), (s0, z1)]
        m.face([_pt(fr, s, z, deep) for s, z in back], INTERIOR, "room", n,
               [_mul(rgb, _flat_glow(w.style, (z - z0) / (z1 - z0))) for _, z in back])
        return
    d = {"curtain": min(w.depth, CURTAIN_DEPTH)}.get(w.state, w.depth)
    if w.style == "partition":
        d = min(d, PARTITION_DEPTH)
    a0, a1, b0, b1, e = w.rs0, w.rs1, w.rz0, w.rz1, r + d
    outer = [(a0, b0), (a1, b0), (a1, b1), (a0, b1)]
    inner = [(s0, z0), (s1, z0), (s1, z1), (s0, z1)]
    frame = _mul(rgb, _glow(w.style, "frame", 0.0, 0.0))
    for i in range(4):
        j = (i + 1) % 4
        m.face([_pt(fr, *outer[i], r), _pt(fr, *outer[j], r), _pt(fr, *inner[j], r), _pt(fr, *inner[i], r)],
               INTERIOR, "frame", nn, frame)

    side = w.style == "side" and w.share and lit
    dim_s = (a0 if w.share > 0 else a1) if side else None

    def room(kind, pts, normal):
        light = [_mul(rgb, _glow(w.style, kind, (dd - r) / d, (z - b0) / (b1 - b0)) * (0.2 if s == dim_s else 1.0))
                 for s, z, dd in pts]
        m.face([_pt(fr, s, z, dd) for s, z, dd in pts], INTERIOR, "room", normal, light)

    room("floor", [(a0, b0, r), (a1, b0, r), (a1, b0, e), (a0, b0, e)], UP)
    room("ceil", [(a0, b1, r), (a1, b1, r), (a1, b1, e), (a0, b1, e)], DOWN)
    room("side", [(a0, b0, r), (a0, b1, r), (a0, b1, e), (a0, b0, e)], u)
    room("side", [(a1, b0, r), (a1, b1, r), (a1, b1, e), (a1, b0, e)], nu)
    room("back", [(a0, b0, e), (a1, b0, e), (a1, b1, e), (a0, b1, e)], n)
    if side:                   # the partition: one quad across the depth, lit from the open side
        cut = s0 + abs(w.share) * (s1 - s0) if w.share > 0 else s1 - abs(w.share) * (s1 - s0)
        g = r + min(0.3, 0.4 * d)
        pts = [(cut, b0 + 0.001, g), (cut, b0 + 0.001, e - 0.001), (cut, b1 - 0.001, e - 0.001),
               (cut, b1 - 0.001, g)]
        m.face([_pt(fr, s, z, dd) for s, z, dd in pts], INTERIOR, "partition", u if w.share > 0 else nu,
               [_mul(rgb, _glow("side", "partition", (dd - r) / d, (z - b0) / (b1 - b0))) for _, z, dd in pts])
    elif w.share and lit and w.state != "curtain":
        cut = s0 + abs(w.share) * (s1 - s0) if w.share > 0 else s1 - abs(w.share) * (s1 - s0)
        c0, c1 = (a0 + 0.001, cut) if w.share > 0 else (cut, a1 - 0.001)
        g = r + min(0.05, 0.5 * d)
        cloth = _mul((rgb[0], rgb[1] * 0.9, rgb[2] * 0.75), w.cloth)
        m.face([_pt(fr, c0, b0 + 0.001, g), _pt(fr, c1, b0 + 0.001, g), _pt(fr, c1, b1 - 0.001, g),
                _pt(fr, c0, b1 - 0.001, g)], INTERIOR, "curtain", n, cloth)
    if GLAZING:
        g = 0.5 * r
        m.face([_pt(fr, s0, z0, g), _pt(fr, s1, z0, g), _pt(fr, s1, z1, g), _pt(fr, s0, z1, g)],
               GLASS, "glass", n)


def _haze_light(b):
    """Per-corner haze for the far facade material, None for near facades."""
    if not b.far:
        return None
    haze, oy = _haze_rgb(), b.origin[1]

    def light(p):
        extra = max(0.0, _depth(p[1] + oy) - FAR_START)
        return _mul(haze, HAZE_MAX * (1.0 - math.exp(-extra / HAZE_LENGTH)))
    return light


def building_mesh(b):
    """Closed shell per volume with window pockets, parapet, deck and roof lights."""
    m = Mesh()
    haze = _haze_light(b)

    def shell(pts, role, normal):
        m.face(pts, FACADE, role, normal, [haze(p) for p in pts] if haze else None)
    for vi, v in enumerate(b.volumes):
        wins = [w for w in b.windows if w.vol == vi]
        zl = _zlines(v, wins)
        bottom, inner = [], []
        for side in SIDES:
            fr = _frame(v, side)
            length = fr[3]
            out = (fr[2][0], fr[2][1], 0.0)
            sw = [w for w in wins if w.side == side]
            if sw:
                s_lines, spans, runs = _facade_layout(length, zl, sw)
                for j, i0, i1 in runs:
                    row = s_lines[i0:i1 + 1]
                    shell([_pt(fr, s, zl[j]) for s in row] + [_pt(fr, s, zl[j + 1]) for s in reversed(row)],
                          "wall", out)
                for w, (i0, i1, j0, j1) in zip(sw, spans):
                    _cavity(m, fr, w, s_lines[i0:i1 + 1], zl[j0:j1 + 1], b.lod, haze)
            else:
                s_lines = [0.0, length]
                shell([_pt(fr, 0.0, z) for z in zl] + [_pt(fr, length, z) for z in reversed(zl)], "wall", out)
            shell([_pt(fr, s, v.z1) for s in s_lines] + [_pt(fr, length - PARAPET_T, v.z1, PARAPET_T),
                                                         _pt(fr, PARAPET_T, v.z1, PARAPET_T)], "roof", UP)
            shell([_pt(fr, PARAPET_T, v.deck, PARAPET_T), _pt(fr, length - PARAPET_T, v.deck, PARAPET_T),
                   _pt(fr, length - PARAPET_T, v.z1, PARAPET_T), _pt(fr, PARAPET_T, v.z1, PARAPET_T)],
                  "roof", (-out[0], -out[1], 0.0))
            bottom += [_pt(fr, s, v.z0) for s in s_lines[:-1]]
            inner.append(_pt(fr, PARAPET_T, v.deck, PARAPET_T))
        shell(inner, "roof", UP)
        shell(bottom, "roof", DOWN)
    red = (1.0, 0.03, 0.01)
    for x, y, z in b.beacons:
        _box(m, x - 0.12, x + 0.12, y - 0.12, y + 0.12, z - 0.12, z + 0.12, BEACON, "beacon", red)
    if b.crown:
        v = b.volumes[-1]
        light = _mul(kelvin_rgb(5600.0), 1.2 * math.exp(-max(0.0, _depth(b.origin[1] + v.y1) - FAR_START)
                                                        / FADE_LENGTH))
        _box(m, v.x0 + 0.4, v.x1 - 0.4, v.y1 - 0.14, v.y1 - 0.06, v.z1 + 0.001, v.z1 + 0.07,
             INTERIOR, "crown", light)
    return m


def estimate_faces(b):
    """Face count from the plan alone (same grid code as building_mesh, no vertices)."""
    total = 0
    for vi, v in enumerate(b.volumes):
        wins = [w for w in b.windows if w.vol == vi]
        zl = _zlines(v, wins)
        for side in SIDES:
            sw = [w for w in wins if w.side == side]
            if sw:
                total += len(_facade_layout(_frame(v, side)[3], zl, sw)[2])
                for w in sw:
                    lod = 0 if w.energy is not None else b.lod
                    if lod >= 2:
                        total += 13 + GLAZING + bool(w.share and w.state == "open")
                    else:
                        total += 5 if lod == 1 else 1
            else:
                total += 1
            total += 2
        total += 2
    return total + 6 * len(b.beacons) + 6 * b.crown


def _reach(viewer, y):
    """Half width of the reflected view at world y over the whole shot."""
    if viewer is None:
        return 0.9 * _depth(y) + 10.0
    best = 0.0
    for x, cy, _, shift in viewer.poses[::4]:
        depth = -y - cy
        for u in (0.0, 1.0):
            best = max(best, abs(x + (u - 0.5 + shift) * depth / viewer.k))
    return best


def ground_mesh(city, viewer=None, street_end=STREET_FAR_Y, ground_z=GROUND_Z):
    """One cheap surface from the street edge into the blocks, in world coordinates.

    Row depths grow by 1.35 so every row spans about the same height on screen; the
    first row starts exactly at street_end and nothing reaches the street of 04."""
    backs = [b.origin[1] + b.volumes[0].y0 for b in city.buildings]
    sides = [abs(b.origin[0]) + 0.5 * b.width for b in city.buildings]
    far = min(backs + [street_end - 150.0]) - 60.0
    ys, d = [street_end], _depth(street_end)
    while ys[-1] > far:
        d *= 1.35
        ys.append(-REF_CAM[1] - d)
    ys.append(-REF_CAM[1] - 2500.0)          # thin horizon filler behind the last block
    widest = max(sides + [0.0])
    rows = [(y, max(_reach(viewer, y), widest) + 25.0) for y in ys]
    m = Mesh()
    for (y0, x0), (y1, x1) in zip(rows, rows[1:]):
        m.face([(-x0, y0, ground_z), (x0, y0, ground_z), (x1, y1, ground_z), (-x1, y1, ground_z)],
               0, "ground", UP)
    return m


def kit_mesh(kind):
    """Shared roof kit piece, pivot at the bottom centre, and its material slots."""
    m = Mesh()
    if kind == "stair":
        _box(m, -2.1, 2.1, -1.5, 1.5, 0.0, 3.0, 0, "kit")
        _box(m, -2.2, 2.2, -1.6, 1.6, 3.001, 3.2, 0, "kit")
        return m, ("concrete",)
    if kind == "lift":
        _box(m, -1.3, 1.3, -1.3, 1.3, 0.0, 3.8, 0, "kit")
        return m, ("concrete",)
    if kind == "hvac":
        _box(m, -1.2, 1.2, -0.65, 0.65, 0.0, 1.3, 0, "kit")
        for cx in (-0.6, 0.6):
            _prism(m, cx, 0.0, 0.42, 0.42, 1.301, 1.5, 8, 0, "kit", math.pi / 8)
        return m, ("aluminum",)
    if kind == "cooling":
        _box(m, -1.6, 1.6, -1.6, 1.6, 0.0, 0.5, 0, "kit")
        _prism(m, 0.0, 0.0, 1.5, 1.5, 0.501, 3.0, 8, 0, "kit", math.pi / 8)
        _prism(m, 0.0, 0.0, 1.05, 1.05, 3.001, 3.6, 8, 0, "kit", math.pi / 8)
        return m, ("aluminum",)
    if kind == "tank":
        for sx in (-1.0, 1.0):
            for sy in (-1.0, 1.0):
                _box(m, sx - 0.11, sx + 0.11, sy - 0.11, sy + 0.11, 0.0, 1.6, 1, "kit")
        _box(m, -1.4, 1.4, -1.4, 1.4, 1.601, 1.75, 1, "kit")
        _prism(m, 0.0, 0.0, 1.35, 1.35, 1.751, 4.9, 12, 0, "kit")
        _prism(m, 0.0, 0.0, 1.42, 0.0, 4.901, 5.7, 12, 0, "kit")
        return m, ("oak", "aluminum")
    if kind == "mast":
        _prism(m, 0.0, 0.0, 0.42, 0.12, 0.0, 9.0, 4, 0, "kit", math.pi / 4)
        for z in (5.2, 7.4):
            _box(m, -0.55, 0.55, -0.04, 0.04, z, z + 0.08, 0, "kit")
        _box(m, -0.12, 0.12, -0.12, 0.12, 9.001, 9.24, 1, "beacon", (1.0, 0.03, 0.01))
        return m, ("aluminum", "@beacon")
    if kind == "vents":
        for cx, cy, r, h in ((-0.3, -0.25, 0.22, 1.6), (0.3, -0.25, 0.22, 2.2), (0.0, 0.22, 0.26, 1.2)):
            _prism(m, cx, cy, r, r, 0.0, h, 8, 0, "kit", math.pi / 8)
        return m, ("aluminum",)
    raise KeyError(kind)


def describe(city):
    """Per-building summary used by the tests and NOTES."""
    rows = []
    for b in city.buildings:
        lit = [w for w in b.windows if w.state != "dark"]
        rows.append(dict(id=b.id, family=b.family, floors=b.floors, floor_h=round(b.floor_h, 3),
                         window=(round(b.win_w, 3), round(b.win_h, 3)), windows=len(b.windows),
                         lit=len(lit), roof=len(b.roof), objects=1 + len(b.roof),
                         faces=estimate_faces(b), lod=b.lod, window_px=round(b.lod_px, 1), far=b.far))
    return rows


# ------------------------------------------------------------------ Blender
_CONTRACTS = {}


def _load_contract(root):
    path = os.path.join(str(root), "core", "contract.py")
    spec = importlib.util.spec_from_file_location("_motion_contract_03", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _contract(root):
    if root is None:
        return None
    key = str(root)
    if key not in _CONTRACTS:
        try:
            _CONTRACTS[key] = _load_contract(root)
        except (OSError, ImportError, AttributeError):
            _CONTRACTS[key] = None
    return _CONTRACTS[key]


class Viewer:
    """Contract camera path, the close-up of round three and the glazing, all in world space.

    Used for art direction by stable facade groups, never as a screen mask."""

    def __init__(self, spec, poses, contract=None):
        self.poses = poses
        self.frames = len(poses)
        self.contract = contract
        self.k = spec["camera"]["lens"] / spec["camera"]["sensor"]
        self.lens, self.sensor = spec["camera"]["lens"], spec["camera"]["sensor"]
        cont = spec.get("continuity", {})
        hero = cont.get("hero", HERO_FALLBACK)
        self.hero = tuple(float(c) for c in hero["center"])
        self.hero_r = float(hero["radius"])
        self.y_max = max(p[1] for p in poses)
        self.marks = dict(MARKS_FALLBACK, **cont.get("marks", {}))
        self.closeup = dict(CLOSEUP_FALLBACK, **cont.get("closeup", {}))
        self.edges = list(spec["panes"]["edges"])
        self.post = 0.5 * spec["panes"]["post_width"]
        self.glass_top = float(cont.get("soffit_z", GLASS_TOP))
        self.drawing = {key: cont.get(key, value) for key, value in DRAWING_FALLBACK.items()}
        self.room_y = float(spec.get("room", {}).get("y", (0.0, 5.6))[1])

    def project(self, frame, point, mirror=True):
        """Image UV from the top left, as core.contract.project of the second-round base."""
        x, y, z, shift = self.poses[frame - 1]
        depth = (-point[1] if mirror else point[1]) - y
        scale = self.k / depth
        return 0.5 - shift + (point[0] - x) * scale, 0.5 - (point[2] - z) * scale * 16.0 / 9.0

    def screen_x(self, frame, edge):
        x, y, _, shift = self.poses[frame - 1]
        return 0.5 - shift + (edge - x) * self.k / -y

    def camera_at(self, frame):
        """Eye, forward, shift and lens; after the hold the close-up of core/extension.py."""
        hold, last = self.marks["hold"], self.marks["closeup_last"]
        x, y, z, shift = self.poses[min(frame, hold) - 1]
        if frame <= hold:
            return (x, y, z), (0.0, 1.0, 0.0), shift, self.lens
        start, end = (x, y, z), tuple(self.closeup["end_xyz"])
        t = (frame - hold) / (last - hold)
        u = t * t * t * (10 + t * (6 * t - 15))
        d0, d1 = math.dist(start, self.hero), math.dist(end, self.hero)
        p = (d0 - d0 * math.exp(math.log(d1 / d0) * u)) / (d0 - d1)
        bend = math.sin(math.pi * p) ** 2
        dx, dz = self.closeup["arc_xz"]
        eye = tuple(a + (b - a) * p for a, b in zip(start, end))
        eye = (eye[0] + dx * bend, eye[1], eye[2] + dz * bend)
        blend = 1 - (1 - u) ** 4
        look = _unit(tuple(h - e for h, e in zip(self.hero, eye)))
        forward = _unit(tuple(a + (b - a) * blend for a, b in zip((0.0, 1.0, 0.0), look)))
        return eye, forward, shift * (1 - blend), self.lens + (self.closeup["end_lens_mm"] - self.lens) * u

    def ray(self, frame, u, v):
        """Hit point and direction reflected by the ornament, as core.extension.reflection_ray."""
        eye, forward, shift, lens = self.camera_at(frame)
        right = _unit(_cross(forward, (0.0, 0.0, 1.0)))
        up = _cross(right, forward)
        s = self.sensor / lens
        inc = _unit(tuple(a + s * ((u - 0.5 + shift) * b + (0.5 - v) * c * 9.0 / 16.0)
                          for a, b, c in zip(forward, right, up)))
        off = tuple(e - h for e, h in zip(eye, self.hero))
        b = _dot(inc, off)
        disc = b * b - _dot(off, off) + self.hero_r ** 2
        if disc < 0 or b >= 0:
            return None
        hit = tuple(e + (-b - math.sqrt(disc)) * d for e, d in zip(eye, inc))
        n = _unit(tuple(p - h for p, h in zip(hit, self.hero)))
        dn = _dot(inc, n)
        return hit, tuple(d - 2 * dn * x for d, x in zip(inc, n))

    def through_glass(self, hit, d):
        """True when a ray from the room leaves through clear glazing, not a post or the frame."""
        if d[1] >= -1e-9:
            return False
        t = -hit[1] / d[1]
        gx, gz = hit[0] + t * d[0], hit[2] + t * d[2]
        if not (self.edges[0] + self.post < gx < self.edges[-1] - self.post and 0.0 < gz < self.glass_top):
            return False
        return all(abs(gx - e) >= self.post for e in self.edges)

    def ball_radius_px(self, frame, width=960):
        eye, _, _, lens = self.camera_at(frame)
        return math.tan(math.asin(self.hero_r / math.dist(eye, self.hero))) * lens / self.sensor * width


def make_viewer(spec, root=None):
    """Viewer from core.contract.pose, or None when the contract cannot be loaded."""
    contract = _contract(root)
    if contract is None:
        return None
    return Viewer(spec, [tuple(contract.pose(f)) for f in range(1, spec["frames"] + 1)], contract)


def street_params(spec):
    """Shared street edge of 01, 03 and 04; first-round fallback when continuity is absent."""
    out = dict(STREET_FALLBACK)
    out.update(spec.get("continuity", {}).get("street", {}))
    return out


def view_range(spec, root=None):
    """x range of every viewpoint that can see the city through the glass, plus a margin."""
    xs = list(spec["room"]["x"])
    contract = _contract(root)
    if contract is not None:
        xs += [contract.pose(f)[0] for f in range(1, spec["frames"] + 1)]
    return min(xs) - VIEW_MARGIN, max(xs) + VIEW_MARGIN


def _material(bpy, name):
    mat = bpy.data.materials.get(name)
    if mat is not None:
        return mat, None
    mat = bpy.data.materials.new(name)
    try:
        mat.use_nodes = True           # deprecated no-op in recent versions
    except (AttributeError, TypeError):
        pass
    nodes = mat.node_tree.nodes
    nodes.clear()
    return mat, mat.node_tree


def _quiet_emitter(mat):
    """Distant emitters are found by reflection rays only; keep them out of light sampling."""
    for owner in (getattr(mat, "cycles", None), mat):
        if owner is not None and hasattr(owner, "emission_sampling"):
            try:
                owner.emission_sampling = 'NONE'
                return
            except (AttributeError, TypeError, ValueError):
                pass


def _interior_material(bpy):
    mat, nt = _material(bpy, "03_interior")
    if nt is None:
        return mat
    out = nt.nodes.new("ShaderNodeOutputMaterial")
    attr = nt.nodes.new("ShaderNodeAttribute")
    attr.attribute_name = LIGHT_ATTR
    if hasattr(attr, "attribute_type"):
        attr.attribute_type = 'GEOMETRY'
    emit = nt.nodes.new("ShaderNodeEmission")
    emit.inputs["Strength"].default_value = WINDOW_RADIANCE
    base = nt.nodes.new("ShaderNodeBsdfDiffuse")
    base.inputs["Color"].default_value = (0.05, 0.05, 0.05, 1.0)
    add = nt.nodes.new("ShaderNodeAddShader")
    nt.links.new(attr.outputs["Color"], emit.inputs["Color"])
    nt.links.new(emit.outputs[0], add.inputs[0])
    nt.links.new(base.outputs[0], add.inputs[1])
    nt.links.new(add.outputs[0], out.inputs["Surface"])
    _quiet_emitter(mat)
    mat.diffuse_color = (0.9, 0.7, 0.45, 1.0)
    return mat


def _glazing_material(bpy):
    mat, nt = _material(bpy, "03_glazing")
    if nt is None:
        return mat
    out = nt.nodes.new("ShaderNodeOutputMaterial")
    fresnel = nt.nodes.new("ShaderNodeFresnel")
    fresnel.inputs["IOR"].default_value = 1.5
    clear = nt.nodes.new("ShaderNodeBsdfTransparent")
    gloss = nt.nodes.new("ShaderNodeBsdfGlossy")
    gloss.inputs["Roughness"].default_value = 0.04
    mix = nt.nodes.new("ShaderNodeMixShader")
    nt.links.new(fresnel.outputs["Fac"], mix.inputs[0])
    nt.links.new(clear.outputs[0], mix.inputs[1])
    nt.links.new(gloss.outputs[0], mix.inputs[2])
    nt.links.new(mix.outputs[0], out.inputs["Surface"])
    mat.diffuse_color = (0.2, 0.25, 0.3, 0.3)
    return mat


def _beacon_material(bpy):
    mat, nt = _material(bpy, "03_beacon")
    if nt is None:
        return mat
    out = nt.nodes.new("ShaderNodeOutputMaterial")
    emit = nt.nodes.new("ShaderNodeEmission")
    emit.inputs["Color"].default_value = (1.0, 0.03, 0.01, 1.0)
    emit.inputs["Strength"].default_value = BEACON_RADIANCE
    nt.links.new(emit.outputs[0], out.inputs["Surface"])
    _quiet_emitter(mat)
    mat.diffuse_color = (1.0, 0.05, 0.02, 1.0)
    return mat


def _far_facade_material(bpy):
    """Dark facade lifted towards the dusk haze by the per-corner attribute."""
    mat, nt = _material(bpy, "03_far_facade")
    if nt is None:
        return mat
    out = nt.nodes.new("ShaderNodeOutputMaterial")
    attr = nt.nodes.new("ShaderNodeAttribute")
    attr.attribute_name = LIGHT_ATTR
    if hasattr(attr, "attribute_type"):
        attr.attribute_type = 'GEOMETRY'
    emit = nt.nodes.new("ShaderNodeEmission")
    emit.inputs["Strength"].default_value = 1.0
    base = nt.nodes.new("ShaderNodeBsdfDiffuse")
    base.inputs["Color"].default_value = (0.06, 0.06, 0.07, 1.0)
    add = nt.nodes.new("ShaderNodeAddShader")
    nt.links.new(attr.outputs["Color"], emit.inputs["Color"])
    nt.links.new(emit.outputs[0], add.inputs[0])
    nt.links.new(base.outputs[0], add.inputs[1])
    nt.links.new(add.outputs[0], out.inputs["Surface"])
    _quiet_emitter(mat)
    mat.diffuse_color = (0.08, 0.09, 0.11, 1.0)
    return mat


def _ground_material(bpy):
    """Packed snow between the street edge and the blocks; diffuse only."""
    mat, nt = _material(bpy, "03_ground")
    if nt is None:
        return mat
    out = nt.nodes.new("ShaderNodeOutputMaterial")
    base = nt.nodes.new("ShaderNodeBsdfDiffuse")
    base.inputs["Color"].default_value = (0.42, 0.45, 0.5, 1.0)
    nt.links.new(base.outputs[0], out.inputs["Surface"])
    mat.diffuse_color = (0.42, 0.45, 0.5, 1.0)
    return mat


def _uvs(m):
    """Planar UVs in metres along the dominant axis, so metric textures keep their scale."""
    out = []
    for f, axis in zip(m.faces, m.axes):
        for i in f:
            x, y, z = m.verts[i]
            out += (y, z) if axis == 0 else (x, z) if axis == 1 else (x, y)
    return out


def _datablock(bpy, name, m, slots):
    me = bpy.data.meshes.new(name)
    me.from_pydata(m.verts, [], m.faces)
    for mat in slots:
        me.materials.append(mat)
    me.polygons.foreach_set("material_index", m.mats)
    if hasattr(me, "shade_flat"):
        me.shade_flat()
    else:
        me.polygons.foreach_set("use_smooth", [False] * len(m.faces))
    if INTERIOR in m.mats:
        try:
            attr = me.color_attributes.new(LIGHT_ATTR, 'FLOAT_COLOR', 'CORNER')
        except AttributeError:
            attr = me.attributes.new(LIGHT_ATTR, 'FLOAT_COLOR', 'CORNER')
        attr.data.foreach_set("color", [v for face in m.light for c in face for v in (c[0], c[1], c[2], 1.0)])
    uv = me.uv_layers.new(name="UVMap")
    uv.data.foreach_set("uv", _uvs(m))
    me.update()
    return me


def _district():
    """district.py of this folder (round 5), loaded by path like core/contract.py; no neighbour units."""
    path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "district.py")
    spec = importlib.util.spec_from_file_location("_motion_district_03", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def build(ctx):
    """Create the skyline and its ground in ctx["collection"]; identical for every stage.

    With ctx["district"] (structures, roads, cameras of the integrator) the buildings are made from
    their footprints by district.build_district instead; without it nothing below changes."""
    data = ctx.get("district")
    if data:
        return _district().build_district(ctx, data, ctx.get("district_view"), ctx.get("district_facade"))
    bpy, spec, coll = ctx["bpy"], ctx["spec"], ctx["collection"]
    if ctx["stage"] not in spec["panes"]["states"]:
        raise ValueError("unknown stage %r" % ctx["stage"])
    lots = ctx.get("lots") or spec["example_lots"]
    root = ctx.get("root")
    street = street_params(spec)
    ground = street["road_z"] + street["curb"]
    viewer = make_viewer(spec, root)
    city = plan_city(lots, int(spec.get("seed", 0)), view_range(spec, root), viewer=viewer,
                     ground_z=ground, street_end=street["street_end_y"])
    lib = ctx["materials"]
    mats = {name: lib.get(name) for name in ("concrete", "aluminum", "stone", "oak")}
    mats["@interior"] = _interior_material(bpy)
    mats["@glazing"] = _glazing_material(bpy)
    mats["@beacon"] = _beacon_material(bpy)
    mats["@far_facade"] = _far_facade_material(bpy)
    mats["@ground"] = _ground_material(bpy)
    kit, objects = {}, 0
    for b in city.buildings:
        facade = mats["@far_facade"] if b.far else mats[b.facade]
        me = _datablock(bpy, "03_bldg_" + b.tag, building_mesh(b),
                        [facade, mats["@interior"], mats["@glazing"], mats["@beacon"]])
        shell = bpy.data.objects.new(me.name, me)
        coll.objects.link(shell)
        shell.location = b.origin
        shell["03_family"] = b.family
        shell["03_lot"] = str(b.id)
        objects += 1
        for i, (kind, x, y, z, q) in enumerate(b.roof):
            if kind not in kit:
                km, slots = kit_mesh(kind)
                kit[kind] = _datablock(bpy, "03_kit_" + kind, km, [mats[s] for s in slots])
            ob = bpy.data.objects.new("03_%s_%s_%d" % (kind, b.tag, i), kit[kind])
            coll.objects.link(ob)
            ob.parent = shell
            ob.location = (x, y, z)
            ob.rotation_euler = (0.0, 0.0, q * 0.5 * math.pi)
            objects += 1
    gm = _datablock(bpy, "03_ground", ground_mesh(city, viewer, street["street_end_y"], ground),
                    [mats["@ground"]])
    floor = bpy.data.objects.new("03_ground", gm)
    coll.objects.link(floor)
    objects += 1
    if objects > 20 * max(1, len(city.buildings)) + 1:
        raise RuntimeError("object budget exceeded: %d" % objects)
    for line in city.report:
        print("03_skyline:", line)
    return dict(buildings=len(city.buildings), objects=objects, meshes=len(city.buildings) + len(kit) + 1,
                faces=city.faces, report=list(city.report))
