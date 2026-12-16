"""05 · Архитектура комнаты (room shell).

Concrete envelope with window reveals, a cast ceiling niche for the hidden
back-wall light, formwork joints and tie holes (shell, drawing), and parquet,
oak veneer and stone cladding with shadow gaps (finish, home).

Only bpy.data is used: no operators, files, network or clock. Every random
value comes from a hash of spec.seed, so a surface is identical in every state
that shows it. Dimensions are metres derived from spec.room and spec.panes.
`layout(spec)` and `geometry(spec, stage)` are pure Python and run without
Blender, for the tests and for units 08 and 10.
"""
import hashlib
import math

STATES = ("shell", "drawing", "finish", "home")
RAW = ("shell", "drawing")

NICHE_DEPTH = 0.30   # niche height above the main soffit
NICHE_WIDTH = 0.40   # niche opening, measured from the back wall
SKIN = 0.025         # wall and ceiling skin in front of the structure
FLOOR_SKIN = 0.030   # raw floor bays or parquet above the slab
CLAD_T = 0.020       # cladding thickness, 5 mm air gap to the concrete
SHADOW = 0.020       # shadow gap under and above the cladding
WALL_T = 0.375       # concrete behind the skin
SLAB_T = 0.30
REVEAL = 0.25        # reveal depth on the street side of the glass line
SILL = 0.10          # concrete threshold under the glazing
OVERRUN = 0.05       # slabs pass the walls, so end faces stay outside the room
POST_EMBED = 0.010   # mullion sits this far inside the jamb, no coplanar faces
NOSING = 0.05        # unjointed edge of the niche, closes every soffit joint

FORM_BEVEL, FORM_GAP = 0.003, 0.001                # chamfer strip joint
TIE, TIE_DEPTH, TIE_TAPER, TIE_PITCH = 0.024, 0.016, 0.003, 0.6
SAW = 0.004                                        # saw cut in the raw floor
BOARD, BOARD_GAP, BOARD_BEVEL = 0.18, 0.0003, 0.0015
BOARD_MIN, BOARD_LO, BOARD_HI, STAGGER = 0.40, 1.20, 2.40, 0.30
EXPANSION = 0.010
VENEER_PITCH, VENEER_JOINT = 0.56, 0.005
STONE_W, STONE_H, STONE_JOINT = 1.30, 1.00, 0.003  # targets, fitted to walls
SPLIT_TARGET = -0.75  # stone behind the island, veneer behind the sofa
PROFILE_T = 0.0015    # aluminium profile at the back of the floor shadow gap


def rand01(seed, *keys):
    """Stable value in [0, 1) for a named element, independent of call order."""
    text = "|".join(str(k) for k in (seed, "05") + keys)
    return int.from_bytes(hashlib.sha256(text.encode()).digest()[:8], "big") / 2.0 ** 64


def breaks(a0, a1, pitch, origin, min_piece=0.1):
    """Joint lines of a grid through origin, clipped to [a0, a1] without slivers."""
    out = [a0]
    k = math.ceil((a0 + min_piece - origin) / pitch - 1e-9)
    while origin + k * pitch < a1 - min_piece - 1e-9:
        out.append(round(origin + k * pitch, 9))
        k += 1
    return out + [a1]


def pieces(cuts, joint, end0=None, end1=None):
    """Element intervals between cuts, joints centred on the interior cuts."""
    end0 = joint / 2 if end0 is None else end0
    end1 = joint / 2 if end1 is None else end1
    last = len(cuts) - 2
    return [(a + (joint / 2 if i else end0), b - (joint / 2 if i < last else end1))
            for i, (a, b) in enumerate(zip(cuts, cuts[1:]))]


def tie_centres(a0, a1, minimum=0.6):
    """Tie holes on the centres of an even subdivision of a formwork panel."""
    size = a1 - a0
    if size < minimum:
        return ()
    n = max(1, round(size / TIE_PITCH))
    return tuple(round(a0 + (k + 0.5) * size / n, 9) for k in range(n))


def _rounded(value):
    if isinstance(value, float):
        return round(value, 9) + 0.0
    if isinstance(value, dict):
        return {k: _rounded(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return type(value)(_rounded(v) for v in value)
    return value


def layout(spec):
    """All planes, joint lines and zones of the room, in metres."""
    return _rounded(_layout(spec))


def _layout(spec):
    r = spec["room"]
    (x0, x1), (y0, y1), (z0, z1) = r["x"], r["y"], r["z"]
    edges = spec["panes"]["edges"]
    half = spec["panes"]["post_width"] / 2 - POST_EMBED
    ceil = z1 - NICHE_DEPTH
    niche_y = y1 - NICHE_WIDTH
    module = edges[1] - edges[0]
    inner = [e for e in edges if x0 + 0.1 < e < x1 - 0.1]
    split = round(x1 - VENEER_PITCH * round((x1 - SPLIT_TARGET) / VENEER_PITCH), 9)
    stone_w = (split - x0) / max(1, round((split - x0) / STONE_W))
    clad = (z0 + SHADOW, z1 - SHADOW)
    stone_h = (clad[1] - clad[0]) / max(1, round((clad[1] - clad[0]) / STONE_H))
    stone_rows = breaks(clad[0], clad[1], stone_h, clad[0])
    side_top = ceil - SHADOW
    nosing_y = niche_y - NOSING
    sheet = (nosing_y - y0) / 2
    side_pitch = (y1 - y0) / max(1, round((y1 - y0) / 1.4))
    return {
        "room": {"x": (x0, x1), "y": (y0, y1), "z": (z0, z1)},
        "ceiling": ceil,
        "niche": {"x": (x0, x1), "y": (niche_y, y1), "z": (ceil, z1)},
        "light_line": {"y": y1 - 0.20, "z": ceil + 0.14},
        "light_clearance": {"x": (x0 + 0.1, x1 - 0.1), "y": (y1 - 0.30, y1 - 0.10),
                            "z": (ceil + 0.08, z1 - 0.08)},
        "reveals": {"jambs": (edges[0] - half, edges[-1] + half),
                    "y": (y0 - REVEAL, y0), "head": ceil, "sill": z0},
        "formwork": {
            "back_x": [x0] + inner + [x1],
            "back_z": [z0, round((z0 + ceil) / 2, 9), ceil, z1],
            "side_y": breaks(y0, y1, side_pitch, y0),
            "side_z": [z0, round((z0 + ceil) / 2, 9), ceil],
            "niche_end": {"y": (niche_y, y1), "z": (ceil, z1)},
            "ceiling_x": breaks(x0 - SKIN, x1 + SKIN, module / 2, edges[0]),
            "ceiling_y": ([y0, y0 + sheet, nosing_y],
                          [y0, y0 + sheet / 2, y0 + 1.5 * sheet, nosing_y]),
            "nosing_y": (nosing_y, niche_y),
            "joint": 2 * FORM_BEVEL + FORM_GAP, "tie": TIE, "tie_pitch": TIE_PITCH,
        },
        "saw_cuts": {"x": [x0 - SKIN] + inner + [x1 + SKIN],
                     "y": [y0, round((y0 + y1) / 2, 9), y1 + SKIN], "width": SAW},
        "parquet": {"x": breaks(x0 - SKIN + EXPANSION, x1 + SKIN - EXPANSION, BOARD,
                                (x0 + x1) / 2 + BOARD / 2),
                    "y": (y0 + EXPANSION, y1 + SKIN - EXPANSION),
                    "board": BOARD, "lengths": (BOARD_LO, BOARD_HI), "min": BOARD_MIN,
                    "stagger": STAGGER, "bevel": BOARD_BEVEL},
        "cladding": {
            "z": clad, "side_top": side_top, "split_x": split,
            "back_stone_x": breaks(x0, split, stone_w, x0),
            "back_veneer_x": breaks(split, x1, VENEER_PITCH, split),
            "stone_z": stone_rows,
            "side_stone_z": [z for z in stone_rows if z < side_top - 0.1] + [side_top],
            "left_stone_y": breaks(y0, y1, stone_w, y1),
            "right_veneer_y": breaks(y0, y1, VENEER_PITCH, y1),
            "veneer_joint": VENEER_JOINT, "stone_joint": STONE_JOINT,
            "stone_size": (round(stone_w, 9), round(stone_h, 9)),
            "veneer_pitch": VENEER_PITCH, "shadow_gap": SHADOW, "thickness": CLAD_T,
        },
    }


class Frame:
    """Right-handed plane frame: u, v span the surface, w points into the room."""

    def __init__(self, origin, u, v, w):
        self.o, self.u, self.v, self.w = origin, u, v, w

    def __call__(self, a, b, c):
        return tuple(o + a * u + b * v + c * w
                     for o, u, v, w in zip(self.o, self.u, self.v, self.w))

    def vec(self, a, b, c):
        return tuple(a * u + b * v + c * w for u, v, w in zip(self.u, self.v, self.w))


def _newell(pts):
    nx = ny = nz = 0.0
    for (ax, ay, az), (bx, by, bz) in zip(pts, pts[1:] + pts[:1]):
        nx += (ay - by) * (az + bz)
        ny += (az - bz) * (ax + bx)
        nz += (ax - bx) * (ay + by)
    return nx, ny, nz


def _uv(p, want, offset):
    a, b, c = p
    if want[2]:
        return a + offset[0], b + offset[1]
    if want[0]:
        return c + offset[0], b + offset[1]
    return a + offset[0], c + offset[1]


def _cuts(a0, a1, bevel, holes):
    pts = [a0] + ([a0 + bevel] if bevel else [])
    hole_cells = set()
    for c in sorted(holes):
        lo, hi = c - TIE / 2, c + TIE / 2
        if not (pts[-1] < lo and hi < a1 - bevel - 1e-9):
            raise ValueError("tie hole outside its panel")
        hole_cells.add(len(pts))
        pts += [lo, hi]
    return pts + ([a1 - bevel] if bevel else []) + [a1], hole_cells


class Builder:
    """Polygons with per-face element id, random value and metre UVs.

    Vertices are shared only inside one part (a box, board or panel), so
    separate parts never fuse into non-manifold edges.
    """

    def __init__(self):
        self.verts, self.faces, self.uvs, self.element, self.rand = [], [], [], [], []
        self._index, self.part = {}, 0

    def _vert(self, p):
        key = (self.part,) + tuple(round(c * 1e6) for c in p)
        if key not in self._index:
            self._index[key] = len(self.verts)
            self.verts.append(tuple(p))
        return self._index[key]

    def face(self, pts, uvs, want, rand):
        n = _newell(pts)
        if sum(a * b for a, b in zip(n, want)) < 0:
            pts, uvs = pts[::-1], uvs[::-1]
        ids = [self._vert(p) for p in pts]
        if len(set(ids)) != len(ids) or sum(c * c for c in n) < 1e-24:
            raise ValueError("degenerate polygon")
        self.faces.append(ids)
        self.uvs.append(list(uvs))
        self.element.append(self.part)
        self.rand.append(rand)

    def box(self, lo, hi, rand=0.0):
        """Closed axis-aligned box with outward normals."""
        self.part += 1
        for a in range(3):
            b, d = (a + 1) % 3, (a + 2) % 3
            for s, sign in ((0, -1.0), (1, 1.0)):
                pts = []
                for pb, pd in ((0, 0), (1, 0), (1, 1), (0, 1)):
                    p = [0.0, 0.0, 0.0]
                    p[a], p[b], p[d] = (lo, hi)[s][a], (lo, hi)[pb][b], (lo, hi)[pd][d]
                    pts.append(tuple(p))
                want = tuple(sign if i == a else 0.0 for i in range(3))
                self.face(pts, [(p[b], p[d]) for p in pts], want, rand)

    def tile(self, fr, u0, u1, v0, v1, depth, bevel=0.0, holes=((), ()), back=False,
             rand=0.0, offset=(0.0, 0.0)):
        """Panel whose face lies at w=0 with a chamfered rim and square tie pockets.

        Sides run back to w=-depth. Without `back` the panel sits on concrete
        and needs no hidden rear face.
        """
        self.part += 1
        ub, hole_i = _cuts(u0, u1, bevel, holes[0])
        vb, hole_j = _cuts(v0, v1, bevel, holes[1])
        nu, nv = len(ub) - 1, len(vb) - 1
        rim = -bevel if bevel else 0.0

        def point(i, j):
            border = i in (0, nu) or j in (0, nv)
            return ub[i], vb[j], rim if border else 0.0

        def emit(local, want):
            self.face([fr(*p) for p in local], [_uv(p, want, offset) for p in local],
                      fr.vec(*want), rand)

        up = (0.0, 0.0, 1.0)
        for i in range(nu):
            for j in range(nv):
                ij = [(i, j), (i + 1, j), (i + 1, j + 1), (i, j + 1)]
                c = [point(*k) for k in ij]
                if i in hole_i and j in hole_j:
                    self._pocket(emit, ub[i], ub[i + 1], vb[j], vb[j + 1])
                elif bevel and i in (0, nu - 1) and j in (0, nv - 1):
                    s = next(n for n, (a, b) in enumerate(ij) if a in (0, nu) and b in (0, nv))
                    o, n1, inner, n3 = (c[(s + k) % 4] for k in range(4))
                    emit([o, n1, inner], up)   # mitred corner of the chamfer
                    emit([o, inner, n3], up)
                else:
                    emit(c, up)

        def side(line, want):
            for (a0, b0), (a1, b1) in zip(line, line[1:]):
                emit([(a0, b0, rim), (a1, b1, rim), (a1, b1, -depth), (a0, b0, -depth)], want)

        side([(u, v0) for u in ub], (0.0, -1.0, 0.0))
        side([(u, v1) for u in ub], (0.0, 1.0, 0.0))
        side([(u0, v) for v in vb], (-1.0, 0.0, 0.0))
        side([(u1, v) for v in vb], (1.0, 0.0, 0.0))
        if back:
            ring = ([(u, v0) for u in ub] + [(u1, v) for v in vb[1:]]
                    + [(u, v1) for u in reversed(ub[:-1])] + [(u0, v) for v in reversed(vb[1:-1])])
            emit([(a, b, -depth) for a, b in ring], (0.0, 0.0, -1.0))

    @staticmethod
    def _pocket(emit, a0, a1, b0, b1):
        t, d = TIE_TAPER, -TIE_DEPTH
        top = [(a0, b0, 0.0), (a1, b0, 0.0), (a1, b1, 0.0), (a0, b1, 0.0)]
        low = [(a0 + t, b0 + t, d), (a1 - t, b0 + t, d), (a1 - t, b1 - t, d), (a0 + t, b1 - t, d)]
        wants = [(0.0, 1.0, 0.0), (-1.0, 0.0, 0.0), (0.0, -1.0, 0.0), (1.0, 0.0, 0.0)]
        for s in range(4):
            emit([top[s], top[(s + 1) % 4], low[(s + 1) % 4], low[s]], wants[s])
        emit(low, (0.0, 0.0, 1.0))


def _frames(L):
    (x0, x1), y1, z0 = L["room"]["x"], L["room"]["y"][1], L["room"]["z"][0]
    return {
        "floor": Frame((0.0, 0.0, z0), (1, 0, 0), (0, 1, 0), (0, 0, 1)),
        "ceiling": Frame((0.0, 0.0, L["ceiling"]), (1, 0, 0), (0, -1, 0), (0, 0, -1)),
        "back": Frame((0.0, y1, 0.0), (1, 0, 0), (0, 0, 1), (0, -1, 0)),
        "left": Frame((x0, 0.0, 0.0), (0, 1, 0), (0, 0, 1), (1, 0, 0)),
        "right": Frame((x1, 0.0, 0.0), (0, -1, 0), (0, 0, 1), (-1, 0, 0)),
    }


def _offset(seed, *keys):
    return 10.0 * rand01(seed, *keys, "u"), 10.0 * rand01(seed, *keys, "v")


def _common(L, seed):
    """Structure present in every state: slabs, walls, reveals, cast soffit."""
    (x0, x1), (y0, y1), (z0, z1) = L["room"]["x"], L["room"]["y"], L["room"]["z"]
    ceil, niche_y = L["ceiling"], L["niche"]["y"][0]
    j0, j1 = L["reveals"]["jambs"]
    F, fw, g = _frames(L), L["formwork"], FORM_GAP / 2
    xa, xb, yb = x0 - SKIN - WALL_T, x1 + SKIN + WALL_T, y1 + SKIN + WALL_T
    zb = z0 - FLOOR_SKIN - SLAB_T

    slab = Builder()
    slab.box((xa - OVERRUN, y0 - SILL, zb), (xb + OVERRUN, yb + OVERRUN, z0 - FLOOR_SKIN))
    slab.tile(F["floor"], j0, j1, y0 - SILL, y0 - SAW / 2, FLOOR_SKIN, rand=rand01(seed, "sill"))

    roof = Builder()   # slab above the niche and the cast lowered soffit
    roof.box((xa - OVERRUN, y0 - REVEAL, z1), (xb + OVERRUN, yb + OVERRUN, z1 + SLAB_T))
    roof.box((xa - OVERRUN, y0 - REVEAL, ceil + SKIN), (xb + OVERRUN, niche_y, z1))

    walls = Builder()
    walls.box((xa, y1 + SKIN, zb), (xb, yb, z1))
    walls.box((xa, y0, zb), (x0 - SKIN, yb, z1))
    walls.box((x1 + SKIN, y0, zb), (xb, yb, z1))
    walls.box((xa, y0 - REVEAL, zb), (j0, y0, ceil + SKIN))   # pier, jamb reveal at j0
    walls.box((j1, y0 - REVEAL, zb), (xb, y0, ceil + SKIN))

    soffit = Builder()  # staggered formwork sheets, the same seed in all states
    for i, (a, b) in enumerate(pieces(fw["ceiling_x"], FORM_GAP, 0.0, 0.0)):
        for j, (c, d) in enumerate(pieces(fw["ceiling_y"][i % 2], FORM_GAP)):
            soffit.tile(F["ceiling"], a, b, -d, -c, SKIN, FORM_BEVEL,
                        rand=rand01(seed, "ceiling", i, j), offset=_offset(seed, "ceiling", i, j))
    n0, n1 = fw["nosing_y"]   # one piece over the full width, flush with the lip
    soffit.tile(F["ceiling"], x0 - SKIN, x1 + SKIN, -n1, -n0 - g, SKIN, FORM_BEVEL,
                rand=rand01(seed, "nosing"), offset=_offset(seed, "nosing"))
    soffit.tile(F["ceiling"], j0 + g, j1 - g, -y0 + g, REVEAL - y0 - g, SKIN, FORM_BEVEL,
                rand=rand01(seed, "head"), offset=_offset(seed, "head"))
    return [("05_slab_floor", "concrete", slab), ("05_slab_ceiling", "concrete", roof),
            ("05_walls", "concrete", walls), ("05_soffit", "concrete", soffit)]


def _raw(L, seed):
    """Shell and drawing: power-floated floor with saw cuts, formwork walls."""
    y1, z1 = L["room"]["y"][1], L["room"]["z"][1]
    ceil, niche_y = L["ceiling"], L["niche"]["y"][0]
    F, fw, sc, g = _frames(L), L["formwork"], L["saw_cuts"], FORM_GAP / 2

    floor = Builder()
    for i, (a, b) in enumerate(pieces(sc["x"], SAW, 0.0, 0.0)):
        for j, (c, d) in enumerate(pieces(sc["y"], SAW, SAW / 2, 0.0)):
            floor.tile(F["floor"], a, b, c, d, FLOOR_SKIN,
                       rand=rand01(seed, "bay", i, j), offset=_offset(seed, "bay", i, j))

    form = Builder()

    def panel(fr, name, i, j, u0, u1, v0, v1):
        hu, hv = tie_centres(u0, u1), tie_centres(v0, v1)
        form.tile(fr, u0 + g, u1 - g, v0 + g, v1 - g, SKIN, FORM_BEVEL,
                  holes=(hu, hv) if hu and hv else ((), ()),
                  rand=rand01(seed, name, i, j), offset=_offset(seed, name, i, j))

    bx, bz = fw["back_x"], fw["back_z"]
    for i, (a, b) in enumerate(zip(bx, bx[1:])):
        for j, (c, d) in enumerate(zip(bz, bz[1:])):
            panel(F["back"], "back", i, j, a, b, c, d)
    sy, sz = fw["side_y"], fw["side_z"]
    for i, (a, b) in enumerate(zip(sy, sy[1:])):
        for j, (c, d) in enumerate(zip(sz, sz[1:])):
            panel(F["left"], "left", i, j, a, b, c, d)
            panel(F["right"], "right", i, j, -b, -a, c, d)
    panel(F["left"], "left-niche", 0, 0, niche_y, y1, ceil, z1)
    panel(F["right"], "right-niche", 0, 0, -y1, -niche_y, ceil, z1)
    return [("05_floor_concrete", "concrete", floor), ("05_formwork", "concrete", form)]


def _board_row(seed, row, span, previous):
    """Random lengths with a starter offset; end joints keep clear of the last row."""
    y0, y1 = span
    best = None
    for attempt in range(24):
        cuts, y, k = [y0], y0, 0
        while y1 - y > 1e-9:
            r = rand01(seed, "board-length", row, attempt, k)
            lo = BOARD_MIN if k == 0 else BOARD_LO
            length = lo + (BOARD_HI - lo) * r
            rest = y1 - y
            if rest - length < BOARD_MIN:
                length = rest if rest <= BOARD_HI else rest - BOARD_MIN
            y = y1 if abs(y1 - y - length) < 1e-9 else round(y + length, 9)
            cuts.append(y)
            k += 1
        gap = min((abs(a - b) for a in cuts[1:-1] for b in previous), default=9.0)
        if best is None or gap > best[0]:
            best = (gap, cuts)
        if gap >= STAGGER:
            break
    return best[1], best[1][1:-1]


def _finish(L, seed):
    """Finish and home: parquet, veneer and stone with shadow gaps."""
    (x0, x1), (y0, y1), (z0, _) = L["room"]["x"], L["room"]["y"], L["room"]["z"]
    F, cl, pq = _frames(L), L["cladding"], L["parquet"]

    floor, previous = Builder(), []
    for i, (a, b) in enumerate(pieces(pq["x"], BOARD_GAP, 0.0, 0.0)):
        cuts, previous = _board_row(seed, i, pq["y"], previous)
        for j, (c, d) in enumerate(pieces(cuts, BOARD_GAP, 0.0, 0.0)):
            floor.tile(F["floor"], a, b, c, d, FLOOR_SKIN, BOARD_BEVEL,
                       rand=rand01(seed, "board", i, j), offset=_offset(seed, "board", i, j))

    oak, stone = Builder(), Builder()

    def clad(target, fr, name, i, j, u0, u1, v0, v1):
        target.tile(fr, u0, u1, v0, v1, CLAD_T, back=True,
                    rand=rand01(seed, name, i, j), offset=_offset(seed, name, i, j))

    zc0, zc1 = cl["z"]
    for i, (a, b) in enumerate(pieces(cl["back_stone_x"], STONE_JOINT)):
        for j, (c, d) in enumerate(pieces(cl["stone_z"], STONE_JOINT, 0.0, 0.0)):
            clad(stone, F["back"], "back-stone", i, j, a, b, c, d)
    for i, (a, b) in enumerate(pieces(cl["back_veneer_x"], VENEER_JOINT)):
        clad(oak, F["back"], "back-veneer", i, 0, a, b, zc0, zc1)
    for i, (a, b) in enumerate(pieces(cl["left_stone_y"], STONE_JOINT)):
        for j, (c, d) in enumerate(pieces(cl["side_stone_z"], STONE_JOINT, 0.0, 0.0)):
            clad(stone, F["left"], "left-stone", i, j, a, b, c, d)
    for i, (a, b) in enumerate(pieces(cl["right_veneer_y"], VENEER_JOINT)):
        clad(oak, F["right"], "right-veneer", i, 0, -b, -a, zc0, cl["side_top"])

    profile = Builder()   # back of the floor shadow gap
    zp = (z0 - FLOOR_SKIN, z0 + SHADOW + 0.010)
    profile.box((x0 - SKIN + PROFILE_T, y1 + SKIN - PROFILE_T, zp[0]),
                (x1 + SKIN - PROFILE_T, y1 + SKIN, zp[1]))
    profile.box((x0 - SKIN, y0, zp[0]), (x0 - SKIN + PROFILE_T, y1 + SKIN, zp[1]))
    profile.box((x1 + SKIN - PROFILE_T, y0, zp[0]), (x1 + SKIN, y1 + SKIN, zp[1]))
    return [("05_floor_parquet", "parquet", floor), ("05_veneer", "oak", oak),
            ("05_stone", "stone", stone), ("05_shadow_profile", "aluminum", profile)]


def geometry(spec, stage):
    """[(object name, material key, Builder)] for one state, without Blender."""
    if stage not in STATES:
        raise ValueError(f"unknown stage {stage!r}")
    L, seed = layout(spec), spec.get("seed", 0)
    return _common(L, seed) + (_raw(L, seed) if stage in RAW else _finish(L, seed))


def _emit(bpy, collection, name, b, material):
    mesh = bpy.data.meshes.new(name)
    mesh.from_pydata(b.verts, [], b.faces)
    mesh.validate(verbose=False)
    if len(mesh.polygons) != len(b.faces):
        raise RuntimeError(f"{name}: validation changed the polygon count")
    layer = mesh.uv_layers.new(name="UVMap")
    flat = [c for face in b.uvs for uv in face for c in uv]
    target = getattr(layer, "uv", None)
    if target is not None and hasattr(target, "foreach_set"):
        target.foreach_set("vector", flat)
    else:
        layer.data.foreach_set("uv", flat)
    for attr, kind, values in (("05_element", "INT", b.element), ("05_rand", "FLOAT", b.rand)):
        mesh.attributes.new(name=attr, type=kind, domain="FACE").data.foreach_set("value", values)
    mesh.materials.append(material)
    mesh.update()
    obj = bpy.data.objects.new(name, mesh)
    collection.objects.link(obj)
    return obj


def build(ctx):
    """Create the room for ctx["stage"] inside ctx["collection"]."""
    bpy = ctx["bpy"]
    return [_emit(bpy, ctx["collection"], name, b, ctx["materials"][key])
            for name, key, b in geometry(ctx["spec"], ctx["stage"])]
