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


def _darken_groups(b, marked):
    """Darken whole facade groups (apartment, shop, office zone, landing), never single holes."""
    rows = {}
    for w in b.windows:
        rows.setdefault((w.floor, w.kind == "stair"), []).append(w)
    for row in rows.values():
        row.sort(key=lambda w: (w.vol, SIDE_RANK[w.side], w.s0))
    done = set()
    for w in marked:
        row = rows[(w.floor, w.kind == "stair")]
        if w.kind in ("home", "shop"):
            group = [x for x in row if x.unit == w.unit]
        elif w.kind == "stair":
            group = [w]
        else:
            i = next(i for i, x in enumerate(row) if x is w)
            group = row[max(0, i - 2):i + 3]
        for x in group:
            if x.state != "dark":
                done.add(id(x))
            _dark(x)
    return len(done)


def _hero_shadow(buildings, viewer):
    """Keep dark every facade group whose reflection passes behind spec.continuity.hero.

    The selection is made once in world space from the contract camera, so it is the
    same in every state and no screen mask is involved."""
    if viewer is None:
        return 0
    aspect = 16.0 / 9.0
    samples = []
    for f in range(1, viewer.frames + 1):
        depth = viewer.hero[1] - viewer.poses[f - 1][1]
        u, v = viewer.project(f, viewer.hero, mirror=False)
        rad = HERO_HALO * viewer.hero_r * viewer.k / depth
        if -rad < u < 1.0 + rad:
            samples.append((f, u, v, rad))
    if not samples:
        return 0
    v_lo = min(v - rad * aspect for _, _, v, rad in samples) - 0.01
    v_hi = max(v + rad * aspect for _, _, v, rad in samples) + 0.01
    darkened = 0
    for b in buildings:
        marked = []
        for w in b.windows:
            if w.state == "dark":
                continue
            vol = b.volumes[w.vol]
            corners = [_world(b, vol, w.side, s, z) for s, z in ((w.s0, w.z0), (w.s1, w.z0), (w.s1, w.z1), (w.s0, w.z1))]
            vs = [viewer.project(samples[0][0], c)[1] for c in corners]
            if max(vs) < v_lo or min(vs) > v_hi:
                continue
            for f, u, v, rad in samples:
                uv = [viewer.project(f, c) for c in corners]
                us, vs = [p[0] for p in uv], [p[1] for p in uv]
                du = max(min(us) - u, 0.0, u - max(us))
                dv = max(min(vs) - v, 0.0, v - max(vs)) / aspect
                if du * du + dv * dv <= rad * rad:
                    marked.append(w)
                    break
        darkened += _darken_groups(b, marked)
    return darkened


def plan_city(lots, seed, view_x=(-7.0, 7.0), viewer=None, ground_z=GROUND_Z, street_end=STREET_FAR_Y):
    """Plan all lots; output order and every building depend on ids, not on list order.

    Without a viewer (first-round call) the camera reference REF_CAM stands in and the
    dark disk behind the hero is skipped."""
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
    dark = _hero_shadow(buildings, viewer)
    if dark:
        report.append("hero: %d windows kept dark behind spec.continuity.hero" % dark)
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
    and the far line pulled towards the dusk haze."""
    base, haze, m = kelvin_rgb(w.kelvin, w.tint), _haze_rgb(), w.desat
    scale = w.power * w.fade
    return tuple(((1.0 - m) * c + m * h) * scale for c, h in zip(base, haze))


def _flat_glow(style, h):
    """Glow of an opening without a room: strips and partitions keep a lit head."""
    if style in ("strip", "partition"):
        return _glow(style, "back", 0.5, h) * (1.0 - h) + _glow(style, "ceil", 0.0, h) * h
    return _glow(style, "back", 0.5, 0.5)


def _cavity(m, fr, w, s_pts, z_pts, lod, haze=None):
    """Opening at the chosen detail: a room pocket, a shallow pocket or a flat lit cell."""
    r, s0, s1, z0, z1 = w.reveal, w.s0, w.s1, w.z0, w.z1
    u, n = (fr[1][0], fr[1][1], 0.0), (fr[2][0], fr[2][1], 0.0)
    nu, nn = (-u[0], -u[1], 0.0), (-n[0], -n[1], 0.0)
    lit = w.state != "dark"
    rgb = window_rgb(w) if lit else ZERO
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

    def room(kind, pts, normal):
        light = [_mul(rgb, _glow(w.style, kind, (dd - r) / d, (z - b0) / (b1 - b0))) for _, z, dd in pts]
        m.face([_pt(fr, s, z, dd) for s, z, dd in pts], INTERIOR, "room", normal, light)

    room("floor", [(a0, b0, r), (a1, b0, r), (a1, b0, e), (a0, b0, e)], UP)
    room("ceil", [(a0, b1, r), (a1, b1, r), (a1, b1, e), (a0, b1, e)], DOWN)
    room("side", [(a0, b0, r), (a0, b1, r), (a0, b1, e), (a0, b0, e)], u)
    room("side", [(a1, b0, r), (a1, b1, r), (a1, b1, e), (a1, b0, e)], nu)
    room("back", [(a0, b0, e), (a1, b0, e), (a1, b1, e), (a0, b1, e)], n)
    if w.share and lit and w.state != "curtain":
        cut = s0 + abs(w.share) * (s1 - s0) if w.share > 0 else s1 - abs(w.share) * (s1 - s0)
        c0, c1 = (a0 + 0.001, cut) if w.share > 0 else (cut, a1 - 0.001)
        g = r + min(0.05, 0.5 * d)
        cloth = _mul((rgb[0], rgb[1] * 0.9, rgb[2] * 0.75), 0.8)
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
                    if b.lod >= 2:
                        total += 13 + GLAZING + bool(w.share and w.state == "open")
                    else:
                        total += 5 if b.lod == 1 else 1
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
    """Contract camera path for art direction in world space (never a screen mask)."""

    def __init__(self, spec, poses):
        self.poses = poses
        self.frames = len(poses)
        self.k = spec["camera"]["lens"] / spec["camera"]["sensor"]
        hero = spec.get("continuity", {}).get("hero", HERO_FALLBACK)
        self.hero = tuple(float(c) for c in hero["center"])
        self.hero_r = float(hero["radius"])
        self.y_max = max(p[1] for p in poses)

    def project(self, frame, point, mirror=True):
        """Image UV from the top left, as core.contract.project of the second-round base."""
        x, y, z, shift = self.poses[frame - 1]
        depth = (-point[1] if mirror else point[1]) - y
        scale = self.k / depth
        return 0.5 - shift + (point[0] - x) * scale, 0.5 - (point[2] - z) * scale * 16.0 / 9.0


def make_viewer(spec, root=None):
    """Viewer from core.contract.pose, or None when the contract cannot be loaded."""
    contract = _contract(root)
    if contract is None:
        return None
    return Viewer(spec, [tuple(contract.pose(f)) for f in range(1, spec["frames"] + 1)])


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


def build(ctx):
    """Create the skyline and its ground in ctx["collection"]; identical for every stage."""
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
