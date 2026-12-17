"""05 · Архитектура комнаты (room shell).

Concrete envelope with window reveals, a glazing pocket in the head and a cast
ceiling niche for the hidden back-wall light. Shell and drawing show formwork
with one construction joint on the mullion axis x=-2.4, plugged and open tie
cones and the slab edge (kicker) at the foot of the walls. Left of the joint
stands one site group on the back wall: two timber pads carry a plywood base
whose open front edge sits over a dark slot, a low sheet leans on the formwork
and in front of it a taller stone sample. The bevelled top arris of the sample
runs along x like the front edge of the island in the drawing, its free left
corner is chipped. The right arris of the joint is chipped and one removed tie
left a shallow, wide trace. Finish and home show parquet, stone with a deep
rounded reveal at x=-0.72, five oak ribs on a recessed backing, oak veneer and a
light trap at the foot of every wall. The floor of every state runs up to the
inner pane.

Only bpy.data is used: no operators, files, network or clock. Every random
value comes from a hash of spec.seed, so a surface is identical in every state
that shows it. Dimensions are metres from spec.room, spec.panes and
spec.continuity; an older spec without continuity falls back to the same
values. `layout(spec)` and `geometry(spec, stage)` are pure Python and run
without Blender, for the tests and for units 08 and 10.
"""
import hashlib
import math

STATES = ("shell", "drawing", "finish", "home")
RAW = ("shell", "drawing")

NICHE_DEPTH = 0.30   # fallback for continuity.soffit_z: niche height above the soffit
NICHE_WIDTH = 0.40   # fallback for continuity.cove_start_y, measured from the back wall
SKIN = 0.025         # wall and ceiling skin in front of the structure
FLOOR_SKIN = 0.030   # raw floor bays or parquet above the slab
AIR = 0.001          # behind cladding: no coplanar faces and no cavity that carries light
CLAD_T = SKIN - AIR  # 24 mm cladding
SHADOW = 0.020       # shadow gap under and above the cladding
WALL_T = 0.375       # concrete behind the skin
SLAB_T = 0.30
REVEAL = 0.25        # reveal depth on the street side of the glass line
SILL = 0.10          # concrete threshold under the glazing
OVERRUN = 0.05       # slabs pass the walls, so end faces stay outside the room
POST_EMBED = 0.010   # mullion sits this far inside the jamb, no coplanar faces
NOSING = 0.05        # unjointed edge of the niche, closes every soffit joint
HEAD_POCKET = (0.065, 0.080)  # half width and height of the glazing pocket in the head
GLASS_HALF = 0.012   # fallback for continuity.glass_y: the two panes sit 12 mm either side of y=0

KICKER, KICKER_SET, ISOLATION = 0.060, 0.006, 0.008  # slab edge at the wall foot
TRAP = 0.060         # cut into the wall foot behind the skin: a light trap when clad
POCKET = 0.060       # back wall recess behind the deep stone, the ribs and the block
PARQUET_GAP = 0.004  # parquet stops short of the wall planes, over the trap

FORM_BEVEL, FORM_GAP = 0.0015, 0.001     # ordinary formwork joint, 4 mm wide
MAIN_BEVEL, MAIN_GAP = 0.010, 0.0005     # the one construction joint: a 20.5 mm V, closed
MAIN_AXIS = -2.4                         # wanted axis, snapped to a mullion axis
TIE_PITCH = 0.6
TIE_OPEN, TIE_BOTTOM, TIE_DEPTH = 0.032, 0.020, 0.008     # open tie cone
PLUG, PLUG_DEPTH, OPEN_SHARE = 0.027, (0.0015, 0.003), 0.30
# one removed tie: a shallow 11° dish, 77 mm across; its ring shares grid lines with the cones
TRACE = (TIE_OPEN / 2 / math.tan(math.pi / 8), 0.019, 0.0035)   # open radius, bottom radius, depth
# chip on the right arris of the joint: (z, chamfer width) knots, 10 mm chamfer at both ends
CHIP = ((0.47, 0.010), (0.50, 0.017), (0.55, 0.022), (0.61, 0.018), (0.66, 0.021), (0.72, 0.010))
SAW, MAIN_SAW = 0.003, 0.008             # saw cuts in the raw floor
BOARD, BOARD_GAP, BOARD_BEVEL = 0.18, 0.0003, 0.0015
BOARD_MIN, BOARD_LO, BOARD_HI, STAGGER = 0.40, 1.20, 2.40, 0.30
VENEER_PITCH, VENEER_JOINT = 0.56, 0.008
STONE_W, STONE_H, STONE_JOINT = 1.30, 1.00, 0.006  # targets, fitted to walls
CLAD_BEVEL = 0.0015
SPLIT_TARGET = -0.75  # fallback for continuity.stone_x: stone behind the island

RIBS, RIB_W, RIB_ZONE = 5, 0.050, (0.10, 0.75)  # zone measured from the stone end
RIB_FACE, BACKING_SET = 0.030, 0.060    # rib face before, backing behind the wall plane
RIB_CHAMFER, GROOVE, STONE_ROUND = 0.003, (0.012, 0.008), 0.016

# site group of shell and drawing: the stone sample and two plywood sheets on timber pads
PAD, PAD_IN, PAD_OUT = (0.045, 0.045), 0.15, 0.03   # pad section; inset from the base ends; run-out
PLY = 0.018          # plywood sheets
BASE, BASE_BACK, BASE_SET = (1.02, 0.218), 0.012, 0.03   # base: length, depth; off the formwork; short of the stone
SHEET = (0.85, 0.30, 5.0)    # leaning sheet: width, face length, lean in degrees (stands left of the stone)
SAMPLE = (0.60, 0.45, 0.030)  # stone sample: width along the wall, face length, thickness
SAMPLE_LEAN, SAMPLE_SET = 12.0, 0.10  # degrees from vertical; right edge clear of the joint axis
SAMPLE_BEVEL = 0.017  # 45° bevel on the top front arris, parallel to the island front edge: the light face
SAMPLE_CHIP = ((0.0, 0.009), (0.016, 0.005), (0.042, 0.0))  # extra bevel width from the free left corner
EMBED = 0.0005       # a resting part bites into its support: contact without a gap
ISLAND = {"x": (-3.5, -0.9), "y": (3.0, 4.3), "top_z": 0.92}   # fallback for continuity.island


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
    """Element intervals between cuts, joints centred on the interior cuts.

    `joint` is a width or a function of the cut position.
    """
    width = joint if callable(joint) else (lambda c: joint)
    end0 = width(cuts[0]) / 2 if end0 is None else end0
    end1 = width(cuts[-1]) / 2 if end1 is None else end1
    last = len(cuts) - 2
    return [(a + (width(a) / 2 if i else end0), b - (width(b) / 2 if i < last else end1))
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
    r, c = spec["room"], spec.get("continuity", {})
    (x0, x1), (y0, y1), (z0, z1) = r["x"], r["y"], r["z"]
    edges = spec["panes"]["edges"]
    half = spec["panes"]["post_width"] / 2 - POST_EMBED
    ceil = c.get("soffit_z", z1 - NICHE_DEPTH)
    niche_y = c.get("cove_start_y", y1 - NICHE_WIDTH)
    ly, lz = c.get("cove_yz", (y1 - 0.20, ceil + 0.14))
    split = c.get("stone_x", (x0, None))[1]
    if split is None:
        split = x1 - VENEER_PITCH * round((x1 - SPLIT_TARGET) / VENEER_PITCH)
    glass_y = tuple(c.get("glass_y", (y0 - GLASS_HALF, y0 + GLASS_HALF)))
    glass, glass_in = sum(glass_y) / 2, max(glass_y)
    front = glass_in + AIR      # floors start just inside the inner pane, the sill stops before it
    isl = c.get("island", ISLAND)
    module = edges[1] - edges[0]
    inner = [e for e in edges if x0 + 0.1 < e < x1 - 0.1]
    main = min(inner, key=lambda e: abs(e - MAIN_AXIS))
    stone_w = (split - x0) / max(1, round((split - x0) / STONE_W))
    clad = (z0 + SHADOW, z1 - SHADOW)
    stone_h = (clad[1] - clad[0]) / max(1, round((clad[1] - clad[0]) / STONE_H))
    stone_rows = breaks(clad[0], clad[1], stone_h, clad[0])
    side_top = ceil - SHADOW
    nosing_y = niche_y - NOSING
    sheet = (nosing_y - y0) / 2
    side_pitch = (y1 - y0) / max(1, round((y1 - y0) / 1.4))
    zk = z0 + KICKER
    head = (glass - HEAD_POCKET[0], glass + HEAD_POCKET[0])
    veneer_grid = breaks(split, x1, VENEER_PITCH, x1)
    rib0, rib1 = split + RIB_ZONE[0], split + RIB_ZONE[1]
    block = (rib1, min(v for v in veneer_grid if v > rib1 + 0.1))
    pitch = (rib1 - rib0) / RIBS
    back_stone = breaks(x0, split, stone_w, x0)
    left = max(e for e in [x0] + inner if e < main - 1e-9)   # formwork panel left of the joint
    trace = (max(tie_centres(left, main)), min(tie_centres(round((z0 + ceil) / 2, 9), ceil)))
    fw = {
        "back_x": [x0] + inner + [x1],
        "back_z": [zk, round((z0 + ceil) / 2, 9), ceil, z1],
        "side_y": breaks(y0, y1, side_pitch, y0),
        "side_z": [zk, round((z0 + ceil) / 2, 9), ceil],
        "niche_end": {"y": (niche_y, y1), "z": (ceil, z1)},
        "ceiling_x": breaks(x0 - SKIN, x1 + SKIN, module / 2, edges[0]),
        "ceiling_y": ([head[1], y0 + sheet, nosing_y],
                      [head[1], y0 + sheet / 2, y0 + 1.5 * sheet, nosing_y]),
        "nosing_y": (nosing_y, niche_y),
        "main_axis": main, "main_joint": 2 * MAIN_BEVEL + MAIN_GAP,
        "joint": 2 * FORM_BEVEL + FORM_GAP, "tie": TIE_OPEN, "tie_pitch": TIE_PITCH,
        "tie_open": TIE_OPEN, "tie_bottom": TIE_BOTTOM, "tie_depth": TIE_DEPTH,
        "plug": PLUG, "plug_depth": PLUG_DEPTH,
        "trace": {"x": trace[0], "z": trace[1], "open": 2 * TRACE[0], "bottom": 2 * TRACE[1],
                  "depth": TRACE[2]},
        "chip": {"x": main, "z": (CHIP[0][0], CHIP[-1][0]), "width": max(w for _, w in CHIP),
                 "knots": CHIP},
    }
    plan = _form_plan(_rounded(fw), spec.get("seed", 0))
    holes = [h for p in plan for h in p[-1]]
    fw["tie_counts"] = {"open": sum(h[4] == TIE_DEPTH for h in holes),
                        "plugged": sum(h[4] < TIE_DEPTH and h[2] == TIE_OPEN / 2 for h in holes),
                        "trace": sum(h[2] != TIE_OPEN / 2 for h in holes)}
    return {
        "room": {"x": (x0, x1), "y": (y0, y1), "z": (z0, z1)},
        "ceiling": ceil,
        "niche": {"x": (x0, x1), "y": (niche_y, y1), "z": (ceil, z1)},
        "light_line": {"y": ly, "z": lz},
        "light_clearance": {"x": (x0 + 0.1, x1 - 0.1), "y": (ly - 0.10, ly + 0.10),
                            "z": (lz - 0.06, lz + 0.08)},
        "reveals": {"jambs": (edges[0] - half, edges[-1] + half),
                    "y": (y0 - REVEAL, y0), "head": ceil, "sill": z0},
        "threshold": {"y": (y0 - SILL, glass_in - AIR), "glass_y": glass_y, "floor_from": front},
        "head_pocket": {"x": (edges[0] - half, edges[-1] + half), "y": head,
                        "z": (ceil, ceil + HEAD_POCKET[1])},
        "formwork": fw,
        "base": {"kicker": KICKER, "kicker_top": zk, "kicker_set": KICKER_SET,
                 "isolation": ISOLATION, "trap": (z0 - FLOOR_SKIN, zk),
                 "trap_back": y1 + SKIN + TRAP, "trap_floor": z0 - FLOOR_SKIN,
                 "trap_depth": SKIN + TRAP, "parquet_end": y1 - PARQUET_GAP},
        "saw_cuts": {"x": [x0 - KICKER_SET + ISOLATION] + inner + [x1 + KICKER_SET - ISOLATION],
                     "y": [y0, round((y0 + y1) / 2, 9), y1 + KICKER_SET - ISOLATION],
                     "width": SAW, "main": main, "main_width": MAIN_SAW, "front": front},
        "parquet": {"x": breaks(x0 + PARQUET_GAP, x1 - PARQUET_GAP, BOARD,
                                (x0 + x1) / 2 + BOARD / 2),
                    "y": (front, y1 - PARQUET_GAP),
                    "board": BOARD, "lengths": (BOARD_LO, BOARD_HI), "min": BOARD_MIN,
                    "stagger": STAGGER, "bevel": BOARD_BEVEL},
        "cladding": {
            "z": clad, "side_top": side_top, "split_x": split,
            "back_stone_x": [x0 - SKIN + AIR] + back_stone[1:],
            "back_veneer_x": [block[1]] + [v for v in veneer_grid if block[1] + 1e-9 < v < x1 - 1e-9]
                             + [x1 + SKIN - AIR],
            "stone_z": stone_rows,
            "side_stone_z": [z for z in stone_rows if z < side_top - 0.1] + [side_top],
            "left_stone_y": breaks(y0, y1, stone_w, y1),
            "right_veneer_y": breaks(y0, y1, VENEER_PITCH, y1),
            "veneer_joint": VENEER_JOINT, "stone_joint": STONE_JOINT, "bevel": CLAD_BEVEL,
            "veneer_visible": VENEER_JOINT + 2 * CLAD_BEVEL,
            "stone_visible": STONE_JOINT + 2 * CLAD_BEVEL,
            "stone_size": (round(stone_w, 9), round(stone_h, 9)),
            "veneer_pitch": VENEER_PITCH, "shadow_gap": SHADOW, "thickness": CLAD_T, "air": AIR,
        },
        "relief": {"x": (split, block[0]), "block": block, "pocket": (back_stone[-2], block[1]),
                   "pocket_depth": SKIN + POCKET,
                   "ribs": [(rib0 + k * pitch, rib0 + k * pitch + RIB_W) for k in range(RIBS)],
                   "pitch": pitch, "width": RIB_W, "face_y": y1 - RIB_FACE,
                   "backing_y": y1 + BACKING_SET, "depth": RIB_FACE + BACKING_SET,
                   "chamfer": RIB_CHAMFER, "groove": GROOVE, "round": STONE_ROUND},
        "site": _site(main, y1, z0),
        # where drawing 10 picks up the island: the vertical plane of the construction joint
        # meets the front edges of the island; the floor saw cut meets the foot at the same x
        "handoff": {"axis_x": main, "island_top": (main, isl["y"][0], isl["top_z"]),
                    "island_floor": (main, isl["y"][0], z0), "chip_z": (CHIP[0][0], CHIP[-1][0]),
                    "trace": trace},
    }


def _site(main, y1, z0):
    """One group by the back wall, left of the joint, in shell and drawing.

    Two timber pads carry a plywood base sheet with an open front edge. On the
    base a second sheet leans on the formwork, and in front of it the taller
    stone sample, whose bevelled top arris runs along x like the front edge of
    the island. Every leaning part rests on its back lower arris and its back
    upper arris; each contact bites EMBED into the support.
    """
    sx1 = main - SAMPLE_SET
    bx1 = sx1 - BASE_SET
    bx0, by1 = bx1 - BASE[0], y1 - BASE_BACK
    by0 = by1 - BASE[1]
    pad_top = z0 + PAD[1]
    base_z = (pad_top - EMBED, pad_top - EMBED + PLY)
    foot = base_z[1] - EMBED

    def leaning(x, size, deg, bevel=0.0):
        width, length, thick = size
        th = math.radians(deg)
        back_top = (y1 + EMBED, foot + length * math.cos(th))
        return {"x": x, "size": size, "lean": deg, "foot": (y1 + EMBED - length * math.sin(th), foot),
                "back_top": back_top, "top": back_top[1] + (thick - bevel) * math.sin(th),
                "front_foot": (y1 + EMBED - length * math.sin(th) - thick * math.cos(th),
                               foot + thick * math.sin(th))}

    sheet = leaning((bx0 + 0.03, bx0 + 0.03 + SHEET[0]), (SHEET[0], SHEET[1], PLY), SHEET[2])
    sample = leaning((sx1 - SAMPLE[0], sx1), SAMPLE, SAMPLE_LEAN, SAMPLE_BEVEL)
    sample.update({"wall_y": y1, "embed": EMBED, "bevel": SAMPLE_BEVEL, "chip": SAMPLE_CHIP})
    return {
        "stack": ((bx0, by0 - PAD_OUT), (sx1, by1)),    # plan of the whole group
        "pads": {"x": [(c - PAD[0] / 2, c + PAD[0] / 2) for c in (bx0 + PAD_IN, bx1 - PAD_IN)],
                 "y": (by0 - PAD_OUT, by1), "z": (z0 - EMBED, pad_top), "size": PAD},
        "base": {"x": (bx0, bx1), "y": (by0, by1), "z": base_z, "thickness": PLY},
        "sheet": sheet,
        "sample": sample,
        "embed": EMBED,
    }


def _slab_frame(part):
    """Frame of a leaning part: u along x, v up the slab, w out of its front face."""
    th = math.radians(part["lean"])
    (y, z) = part["foot"]
    return Frame((0.0, y, z), (1, 0, 0), (0, math.sin(th), math.cos(th)), (0, -math.cos(th), math.sin(th)))


def _slab_rings(part, chip=()):
    """(u, profile) rings of a leaning part; profile points are (v, w), bevel on the top front arris."""
    (x0, x1), (_, length, thick) = part["x"], part["size"]
    bevel = part.get("bevel", 0.0)

    def profile(c):
        if c <= 0:
            return [(0.0, 0.0), (0.0, thick), (length, thick), (length, 0.0)]
        return [(0.0, 0.0), (0.0, thick), (length - c, thick), (length, thick - c), (length, 0.0)]

    rings = [(round(x0 + dx, 9), profile(bevel + extra)) for dx, extra in chip]
    if not rings:
        rings = [(x0, profile(bevel))]
    return rings + [(x1, profile(bevel))]


def _form_plan(fw, seed):
    """Formwork panels with their joints, chamfers and tie cones, in frame coordinates."""
    main, g = fw["main_axis"], FORM_GAP / 2

    def gap(c):
        return (MAIN_GAP if abs(c - main) < 1e-9 else FORM_GAP) / 2

    def bev(c):
        return MAIN_BEVEL if abs(c - main) < 1e-9 else FORM_BEVEL

    plan = []
    trace, chip = fw["trace"], fw["chip"]

    def add(frame, name, i, j, u0, u1, v0, v1, cut0, cut1, ties=True):
        hu, hv = (tie_centres(u0, u1), tie_centres(v0, v1)) if ties else ((), ())
        holes = []
        for k, (cu, cv) in enumerate((a, b) for a in hu for b in hv):
            if name == "back" and abs(cu - trace["x"]) < 1e-9 and abs(cv - trace["z"]) < 1e-9:
                holes.append((cu, cv, trace["open"] / 2, trace["bottom"] / 2, trace["depth"]))
            elif rand01(seed, "tie-open", name, i, j, k) < OPEN_SHARE:
                holes.append((cu, cv, TIE_OPEN / 2, TIE_BOTTOM / 2, TIE_DEPTH))
            else:
                d = PLUG_DEPTH[0] + (PLUG_DEPTH[1] - PLUG_DEPTH[0]) * rand01(seed, "plug", name, i, j, k)
                holes.append((cu, cv, TIE_OPEN / 2, PLUG / 2, round(d, 6)))
        ga, gb = (gap(u0), gap(u1)) if cut0 is None else (cut0, cut1)
        ba, bb = (bev(u0), bev(u1)) if cut0 is None else (FORM_BEVEL, FORM_BEVEL)
        chipped = name == "back" and abs(u0 - chip["x"]) < 1e-9 and v0 <= chip["z"][0] < chip["z"][1] <= v1
        plan.append((frame, name, i, j, (u0 + ga, u1 - gb, v0 + g, v1 - g),
                     (ba, bb, FORM_BEVEL, FORM_BEVEL), chip["knots"] if chipped else (), tuple(holes)))

    bx, bz = fw["back_x"], fw["back_z"]
    for i, (a, b) in enumerate(zip(bx, bx[1:])):
        for j, (c, d) in enumerate(zip(bz, bz[1:])):
            add("back", "back", i, j, a, b, c, d, None, None)
    sy, sz = fw["side_y"], fw["side_z"]
    for i, (a, b) in enumerate(zip(sy, sy[1:])):
        for j, (c, d) in enumerate(zip(sz, sz[1:])):
            add("left", "left", i, j, a, b, c, d, g, g)
            add("right", "right", i, j, -b, -a, c, d, g, g)
    (n0, n1), (m0, m1) = fw["niche_end"]["y"], fw["niche_end"]["z"]
    add("left", "left-niche", 0, 0, n0, n1, m0, m1, g, g, ties=False)
    add("right", "right-niche", 0, 0, -n1, -n0, m0, m1, g, g, ties=False)
    return plan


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


def _inset(profile, d):
    """Counter-clockwise convex polygon with every edge moved inwards by d."""
    n, normals = len(profile), []
    for k in range(n):
        (ua, wa), (ub, wb) = profile[k], profile[(k + 1) % n]
        ln = math.hypot(ub - ua, wb - wa)
        normals.append(((wa - wb) / ln, (ub - ua) / ln))
    out = []
    for k in range(n):
        (pu, pw), (au, aw), (bu, bw) = profile[k], normals[k - 1], normals[k]
        s = d / (1.0 + au * bu + aw * bw)
        out.append((pu + s * (au + bu), pw + s * (aw + bw)))
    return out


def _uv(p, want, offset):
    """Planar metre UVs on the plane closest to the face; ties keep the face plane."""
    a, b, c = p
    k = max(range(3), key=lambda i: (abs(want[i]), i == 2))
    if k == 2:
        return a + offset[0], b + offset[1]
    if k == 0:
        return c + offset[0], b + offset[1]
    return a + offset[0], c + offset[1]


class Builder:
    """Polygons with per-face element id, random value and metre UVs.

    Vertices are shared only inside one part (a box, board, panel or rib), so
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

    def hexa(self, corners, rand=0.0):
        """Closed hexahedron from 8 corners indexed i + 2j + 4k."""
        self.part += 1
        mid = tuple(sum(p[c] for p in corners) / 8 for c in range(3))
        for a in range(3):
            b, d = (a + 1) % 3, (a + 2) % 3
            for s in (0, 1):
                idx = []
                for pb, pd in ((0, 0), (1, 0), (1, 1), (0, 1)):
                    bits = [0, 0, 0]
                    bits[a], bits[b], bits[d] = s, pb, pd
                    idx.append(bits[0] + 2 * bits[1] + 4 * bits[2])
                pts = [corners[i] for i in idx]
                want = tuple(sum(p[c] for p in pts) / 4 - mid[c] for c in range(3))
                self.face(pts, [_uv(p, want, (0.0, 0.0)) for p in pts], want, rand)

    def tile(self, fr, u0, u1, v0, v1, depth, bevel=0.0, holes=(), back=False,
             rand=0.0, offset=(0.0, 0.0), chip=()):
        """Panel with its face at w=0, 45° chamfers per edge and conical tie pockets.

        bevel is one width or (u0, u1, v0, v1) widths. holes are
        (u, v, face radius, bottom radius, depth) of octagonal cones. Sides run
        back to w=-depth; without `back` the panel sits on a surface that closes it.
        chip is a list of (v, width) knots: the chamfer of the u0 edge widens
        between them, piecewise linear, as a broken arris.
        """
        self.part += 1
        e0, e1, f0, f1 = bevel if isinstance(bevel, (tuple, list)) else (bevel,) * 4
        us, vs = [], []

        def line(vals, x):
            """Grid line, snapped to an existing one closer than 0.1 µm."""
            for y in vals:
                if abs(y - x) < 1e-7:
                    return y
            vals.append(round(x, 9) + 0.0)
            return vals[-1]

        for x in (u0, u1, u0 + e0, u1 - e1):
            line(us, x)
        for x in (v0, v1, v0 + f0, v1 - f1):
            line(vs, x)
        for eu, uu, su in ((e0, u0, 1), (e1, u1, -1)):      # mitre kinks of unequal chamfers
            for ev, vv, sv in ((f0, v0, 1), (f1, v1, -1)):
                if eu > ev:
                    line(us, uu + su * (eu - ev))
                elif ev > eu:
                    line(vs, vv + sv * (ev - eu))
        for v, w in chip:
            line(vs, v)
            line(us, u0 + w)
        for (va, wa), (vb_, wb) in zip(chip, chip[1:]):      # the broken edge runs on cell diagonals
            for x in list(us):
                if min(wa, wb) + 1e-9 < x - u0 < max(wa, wb) - 1e-9:
                    line(vs, va + (x - u0 - wa) * (vb_ - va) / (wb - wa))

        def edge(v):
            if not chip or v <= chip[0][0] or v >= chip[-1][0]:
                return e0
            for (va, wa), (vb_, wb) in zip(chip, chip[1:]):
                if va <= v <= vb_:
                    return wa + (wb - wa) * (v - va) / (vb_ - va)
            return e0

        rings = []
        for cu, cv, ro, rb, d in holes:
            a, b = ro * math.cos(math.pi / 8), ro * math.sin(math.pi / 8)
            uq = [line(us, cu + s) for s in (-a, -b, b, a)]
            vq = [line(vs, cv + s) for s in (-a, -b, b, a)]
            rings.append((cu, cv, uq, vq, rb, d))
        ub, vb = sorted(us), sorted(vs)
        nu, nv = len(ub) - 1, len(vb) - 1

        def w_at(u, v):
            return round(min(0.0, u - u0 - edge(v), u1 - u - e1, v - v0 - f0, v1 - v - f1), 9) + 0.0

        def point(i, j):
            return ub[i], vb[j], w_at(ub[i], vb[j])

        def emit(local, want):
            self.face([fr(*p) for p in local], [_uv(p, want, offset) for p in local],
                      fr.vec(*want), rand)

        owner = {}
        for n, (_, _, uq, vq, _, _) in enumerate(rings):
            iu, jv = [ub.index(x) for x in uq], [vb.index(x) for x in vq]
            # the corner cells must be whole; other lines may cross the open middle of a ring
            if iu[1] - iu[0] != 1 or iu[3] - iu[2] != 1 or jv[1] - jv[0] != 1 or jv[3] - jv[2] != 1 \
                    or iu[0] == 0 or jv[0] == 0 or iu[3] == nu or jv[3] == nv:
                raise ValueError("tie pocket crosses a chamfer or another grid line")
            for i in range(iu[0], iu[3]):
                for j in range(jv[0], jv[3]):
                    if (i, j) in owner:
                        raise ValueError("tie pockets overlap")
                    owner[(i, j)] = (0 if i == iu[0] else 2 if i == iu[2] else 1,
                                     0 if j == jv[0] else 2 if j == jv[2] else 1)
        up = (0.0, 0.0, 1.0)
        for i in range(nu):
            for j in range(nv):
                c = [point(i, j), point(i + 1, j), point(i + 1, j + 1), point(i, j + 1)]
                if (i, j) in owner:
                    di, dj = owner[(i, j)]
                    if di == 1 or dj == 1:
                        continue                       # inside the cone opening
                    k = {(0, 0): 0, (2, 0): 1, (2, 2): 2, (0, 2): 3}[(di, dj)]
                    emit([c[(k + 3) % 4], c[k], c[(k + 1) % 4]], up)
                    continue
                w = [p[2] for p in c]
                if abs(w[0] + w[2] - w[1] - w[3]) < 1e-12:
                    emit(c, up)
                else:                                  # mitred chamfer corner
                    k = max(range(4), key=lambda m: w[m])
                    emit([c[k], c[(k + 1) % 4], c[(k + 2) % 4]], up)
                    emit([c[k], c[(k + 2) % 4], c[(k + 3) % 4]], up)

        def side(line, want):
            for (a0, b0), (a1, b1) in zip(line, line[1:]):
                emit([(a0, b0, w_at(a0, b0)), (a1, b1, w_at(a1, b1)),
                      (a1, b1, -depth), (a0, b0, -depth)], want)

        side([(u, v0) for u in ub], (0.0, -1.0, 0.0))
        side([(u, v1) for u in ub], (0.0, 1.0, 0.0))
        side([(u0, v) for v in vb], (-1.0, 0.0, 0.0))
        side([(u1, v) for v in vb], (1.0, 0.0, 0.0))
        if back:
            ring = ([(u, v0) for u in ub] + [(u1, v) for v in vb[1:]]
                    + [(u, v1) for u in reversed(ub[:-1])] + [(u0, v) for v in reversed(vb[1:-1])])
            emit([(a, b, -depth) for a, b in ring], (0.0, 0.0, -1.0))
        for cu, cv, uq, vq, rb, d in rings:
            ring = [(uq[3], vq[1]), (uq[3], vq[2]), (uq[2], vq[3]), (uq[1], vq[3]),
                    (uq[0], vq[2]), (uq[0], vq[1]), (uq[1], vq[0]), (uq[2], vq[0])]
            a, b = rb * math.cos(math.pi / 8), rb * math.sin(math.pi / 8)
            low = [(cu + a, cv - b), (cu + a, cv + b), (cu + b, cv + a), (cu - b, cv + a),
                   (cu - a, cv + b), (cu - a, cv - b), (cu - b, cv - a), (cu + b, cv - a)]
            for k in range(8):
                ang = math.pi * k / 4
                (pa, qa), (pb, qb) = ring[k], ring[(k + 1) % 8]
                mid = []                       # grid points on a straight ring edge
                if pa == pb:
                    mid = [(pa, y) for y in sorted(vb, reverse=qb < qa) if min(qa, qb) < y < max(qa, qb)]
                elif qa == qb:
                    mid = [(x, qa) for x in sorted(ub, reverse=pb < pa) if min(pa, pb) < x < max(pa, pb)]
                emit([ring[k] + (0.0,)] + [m + (0.0,) for m in mid]
                     + [ring[(k + 1) % 8] + (0.0,), low[(k + 1) % 8] + (-d,), low[k] + (-d,)],
                     (-math.cos(ang), -math.sin(ang), 0.5))
            emit([p + (-d,) for p in low], up)

    def prism(self, fr, profile, v0, v1, caps=None, open_edges=(), bevel=0.0, rand=0.0,
              offset=(0.0, 0.0)):
        """Counter-clockwise (u, w) profile extruded along v from v0 to v1.

        caps split a concave profile into convex index lists; open edges get no face.
        bevel chamfers both ends at 45° all round; it needs a closed convex profile.
        """
        self.part += 1
        if bevel and (open_edges or caps):
            raise ValueError("a bevelled prism needs a closed convex profile")

        def emit(local, want):
            self.face([fr(*p) for p in local], [_uv(p, want, offset) for p in local],
                      fr.vec(*want), rand)

        n = len(profile)
        inner = _inset(profile, bevel) if bevel else profile
        rings = [(inner, v0), (profile, v0 + bevel), (profile, v1 - bevel), (inner, v1)]
        rings = rings if bevel else [rings[1], rings[2]]
        for (pa, va), (pb, vb) in zip(rings, rings[1:]):
            for k in range(n):
                if k in open_edges:
                    continue
                (ua, wa), (ub, wb) = profile[k], profile[(k + 1) % n]
                ln = math.hypot(ub - ua, wb - wa)
                quad = [pa[k] + (va,), pa[(k + 1) % n] + (va,), pb[(k + 1) % n] + (vb,), pb[k] + (vb,)]
                emit([(u, v, w) for u, w, v in quad], ((wb - wa) / ln, 0.0, (ua - ub) / ln))
        for poly in caps or [list(range(n))]:
            emit([(rings[0][0][i][0], v0, rings[0][0][i][1]) for i in poly], (0.0, -1.0, 0.0))
            emit([(rings[-1][0][i][0], v1, rings[-1][0][i][1]) for i in poly], (0.0, 1.0, 0.0))

    def loft(self, fr, rings, rand=0.0, offset=(0.0, 0.0)):
        """Closed solid through convex (v, w) profiles placed at increasing u.

        All profiles have the same number of points; a quad between two rings
        that is not planar is split into two triangles.
        """
        self.part += 1

        def emit(local, want):
            self.face([fr(*p) for p in local], [_uv(p, want, offset) for p in local],
                      fr.vec(*want), rand)

        n = len(rings[0][1])
        cv, cw = (sum(p[i] for p in rings[0][1]) / n for i in (0, 1))
        for (ua, pa), (ub, pb) in zip(rings, rings[1:]):
            for k in range(n):
                (va, wa), (vb, wb) = pa[k], pa[(k + 1) % n]
                ln = math.hypot(vb - va, wb - wa)
                nv, nw = (wb - wa) / ln, (va - vb) / ln
                if nv * ((va + vb) / 2 - cv) + nw * ((wa + wb) / 2 - cw) < 0:
                    nv, nw = -nv, -nw
                quad = [(ua,) + pa[k], (ua,) + pa[(k + 1) % n], (ub,) + pb[(k + 1) % n], (ub,) + pb[k]]
                if _planar([fr(*p) for p in quad]):
                    emit(quad, (0.0, nv, nw))
                else:
                    emit(quad[:3], (0.0, nv, nw))
                    emit([quad[0], quad[2], quad[3]], (0.0, nv, nw))
        emit([(rings[0][0],) + p for p in rings[0][1]], (-1.0, 0.0, 0.0))
        emit([(rings[-1][0],) + p for p in rings[-1][1]], (1.0, 0.0, 0.0))


def _planar(pts, tol=1e-9):
    n = _newell(list(pts))
    ln = math.sqrt(sum(c * c for c in n))
    return all(abs(sum(c * (p - q) for c, p, q in zip(n, r, pts[0]))) <= tol * ln for r in pts[3:])


def _frames(L):
    (x0, x1), y1, z0 = L["room"]["x"], L["room"]["y"][1], L["room"]["z"][0]
    return {
        "floor": Frame((0.0, 0.0, z0), (1, 0, 0), (0, 1, 0), (0, 0, 1)),
        "ceiling": Frame((0.0, 0.0, L["ceiling"]), (1, 0, 0), (0, -1, 0), (0, 0, -1)),
        "back": Frame((0.0, y1, 0.0), (1, 0, 0), (0, 0, 1), (0, -1, 0)),
        "left": Frame((x0, 0.0, 0.0), (0, 1, 0), (0, 0, 1), (1, 0, 0)),
        "right": Frame((x1, 0.0, 0.0), (0, -1, 0), (0, 0, 1), (-1, 0, 0)),
        "backing": Frame((0.0, L["relief"]["backing_y"], 0.0), (1, 0, 0), (0, 0, 1), (0, -1, 0)),
    }


def _offset(seed, *keys):
    return 10.0 * rand01(seed, *keys, "u"), 10.0 * rand01(seed, *keys, "v")


def _common(L, seed):
    """Structure present in every state: slabs, walls with trap and pocket, soffit."""
    (x0, x1), (y0, y1), (z0, z1) = L["room"]["x"], L["room"]["y"], L["room"]["z"]
    ceil, niche_y = L["ceiling"], L["niche"]["y"][0]
    j0, j1 = L["reveals"]["jambs"]
    (h0, h1), hz = L["head_pocket"]["y"], L["head_pocket"]["z"][1]
    F, fw, g = _frames(L), L["formwork"], FORM_GAP / 2
    xa, xb, yb = x0 - SKIN - WALL_T, x1 + SKIN + WALL_T, y1 + SKIN + WALL_T
    zb, zs, zk = z0 - FLOOR_SKIN - SLAB_T, z0 - FLOOR_SKIN, L["base"]["kicker_top"]
    xl, xr, yc = x0 - SKIN, x1 + SKIN, y1 + SKIN
    xtl, xtr, yt = xl - TRAP, xr + TRAP, yc + TRAP
    p0, p1 = L["relief"]["pocket"]
    low = ceil + SKIN

    slab = Builder()
    slab.box((xa - OVERRUN, y0 - SILL, zb), (xb + OVERRUN, yb + OVERRUN, zs))
    s0, s1 = L["threshold"]["y"]   # under both panes, stops 1 mm before the inner one
    slab.tile(F["floor"], j0, j1, s0, s1, FLOOR_SKIN, rand=rand01(seed, "sill"))

    roof = Builder()   # slab above the niche, lowered soffit with the glazing pocket
    roof.box((xa - OVERRUN, y0 - REVEAL, z1), (xb + OVERRUN, yb + OVERRUN, z1 + SLAB_T))
    roof.box((xa - OVERRUN, y0 - REVEAL, low), (j0, niche_y, z1))
    roof.box((j1, y0 - REVEAL, low), (xb + OVERRUN, niche_y, z1))
    roof.box((j0, y0 - REVEAL, low), (j1, h0, z1))
    roof.box((j0, h1, low), (j1, niche_y, z1))
    roof.box((j0, h0, hz), (j1, h1, z1))

    walls = Builder()  # the foot of every wall is cut back: kicker or light trap
    walls.box((xa, yt, zb), (xb, yb, z1))
    walls.box((xa, yc, zk), (p0, yt, z1))
    walls.box((p1, yc, zk), (xb, yt, z1))
    walls.box((xa, y0, zb), (xtl, yb, z1))
    walls.box((xtl, y0, zk), (xl, yt, z1))
    walls.box((xtr, y0, zb), (xb, yb, z1))
    walls.box((xr, y0, zk), (xtr, yt, z1))
    walls.box((xa, y0 - REVEAL, zb), (j0, y0, low))   # pier, jamb reveal at j0
    walls.box((j1, y0 - REVEAL, zb), (xb, y0, low))

    main = fw["main_axis"]

    def gap(c):
        return MAIN_GAP if abs(c - main) < 1e-9 else FORM_GAP

    def bev(c):
        return MAIN_BEVEL if abs(c - main) < 1e-9 else FORM_BEVEL

    soffit = Builder()  # staggered formwork sheets, the same seed in all states
    cx = fw["ceiling_x"]
    for i, (a, b) in enumerate(pieces(cx, gap, 0.0, 0.0)):
        for j, (c, d) in enumerate(pieces(fw["ceiling_y"][i % 2], FORM_GAP)):
            soffit.tile(F["ceiling"], a, b, -d, -c, SKIN, (bev(cx[i]), bev(cx[i + 1]), FORM_BEVEL, FORM_BEVEL),
                        rand=rand01(seed, "ceiling", i, j), offset=_offset(seed, "ceiling", i, j))
    for k, (a, b) in enumerate(((xl, j0 - g), (j1 + g, xr))):   # beside the glazing pocket
        soffit.tile(F["ceiling"], a, b, -(h1 - g), -(y0 + g), SKIN, FORM_BEVEL,
                    rand=rand01(seed, "pocket-side", k), offset=_offset(seed, "pocket-side", k))
    n0, n1 = fw["nosing_y"]   # one piece over the full width, flush with the lip
    soffit.tile(F["ceiling"], xl, xr, -n1, -n0 - g, SKIN, FORM_BEVEL,
                rand=rand01(seed, "nosing"), offset=_offset(seed, "nosing"))
    soffit.tile(F["ceiling"], j0 + g, j1 - g, -(h0 - g), REVEAL - y0 - g, SKIN, FORM_BEVEL,
                rand=rand01(seed, "head"), offset=_offset(seed, "head"))
    return [("05_slab_floor", "concrete", slab), ("05_slab_ceiling", "concrete", roof),
            ("05_walls", "concrete", walls), ("05_soffit", "concrete", soffit)]


def _raw(L, seed):
    """Shell and drawing: floated floor, kicker, formwork with ties, site traces."""
    (x0, x1), (y0, y1), (z0, z1) = L["room"]["x"], L["room"]["y"], L["room"]["z"]
    F, fw, sc, base, site = _frames(L), L["formwork"], L["saw_cuts"], L["base"], L["site"]
    zs, zk = base["trap"]
    yc, yt = y1 + SKIN, base["trap_back"]
    xtl, xtr = x0 - SKIN - TRAP, x1 + SKIN + TRAP
    p0, p1 = L["relief"]["pocket"]
    g = FORM_GAP / 2

    def cut(c):
        return MAIN_SAW if abs(c - sc["main"]) < 1e-9 else SAW

    floor = Builder()   # the first bays start 1 mm inside the inner pane
    for i, (a, b) in enumerate(pieces(sc["x"], cut, 0.0, 0.0)):
        for j, (c, d) in enumerate(pieces(sc["y"], SAW, sc["front"] - sc["y"][0], 0.0)):
            floor.tile(F["floor"], a, b, c, d, FLOOR_SKIN,
                       rand=rand01(seed, "bay", i, j), offset=_offset(seed, "bay", i, j))

    cast = Builder()   # kicker set back under the formwork, filler of the back recess
    ks, top = KICKER_SET, zk - g
    cast.box((xtl, y1 + ks, zs), (xtr, yt, top), rand=rand01(seed, "kicker", 0))
    cast.box((xtl, y0, zs), (x0 - ks, yt, top), rand=rand01(seed, "kicker", 1))
    cast.box((x1 + ks, y0, zs), (xtr, yt, top), rand=rand01(seed, "kicker", 2))
    cast.box((p0, yc, zk), (p1, yt, z1 - g), rand=rand01(seed, "kicker", 3))

    form = Builder()
    for frame, name, i, j, (u0, u1, v0, v1), bev, chip, holes in _form_plan(fw, seed):
        form.tile(F[frame], u0, u1, v0, v1, SKIN, bev, holes=holes, chip=chip,
                  rand=rand01(seed, name, i, j), offset=_offset(seed, name, i, j))

    stack = Builder()   # two pads, the base sheet with its open front edge, a leaning sheet
    pads, base = site["pads"], site["base"]
    for k, (a, b) in enumerate(pads["x"]):
        stack.box((a, pads["y"][0], pads["z"][0]), (b, pads["y"][1], pads["z"][1]), rand=rand01(seed, "pad", k))
    fr = Frame((0.0, 0.0, base["z"][1]), (1, 0, 0), (0, 1, 0), (0, 0, 1))
    stack.tile(fr, *base["x"], *base["y"], base["thickness"], CLAD_BEVEL, back=True,
               rand=rand01(seed, "sheet", 0), offset=_offset(seed, "sheet", 0))
    stack.loft(_slab_frame(site["sheet"]), _slab_rings(site["sheet"]),
               rand=rand01(seed, "sheet", 1), offset=_offset(seed, "sheet", 1))

    sample = Builder()  # stone sample in front, its bevelled arris along x, its free corner chipped
    sm = site["sample"]
    sample.loft(_slab_frame(sm), _slab_rings(sm, sm["chip"]), rand=rand01(seed, "sample"),
                offset=_offset(seed, "sample"))
    return [("05_floor_concrete", "concrete", floor), ("05_kicker", "concrete", cast),
            ("05_formwork", "concrete", form), ("05_stack", "oak", stack),
            ("05_sample", "stone", sample)]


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


def _stone_end(a, b, depth, r):
    """Plan profile of a deep stone plate: chamfer at a, rounded arris and reveal at b."""
    arc = [(b - r + r * math.cos(t), -r + r * math.sin(t)) for t in (k * math.pi / 8 for k in range(5))]
    return [(a, -depth), (b, -depth)] + arc + [(a + CLAD_BEVEL, 0.0), (a, -CLAD_BEVEL)]


def _finish(L, seed):
    """Finish and home: parquet, stone with a deep reveal, oak ribs and veneer."""
    (y0, y1), z1 = L["room"]["y"], L["room"]["z"][1]
    F, cl, pq, rel = _frames(L), L["cladding"], L["parquet"], L["relief"]
    ceil, niche_y = L["ceiling"], L["niche"]["y"][0]

    floor, previous = Builder(), []
    for i, (a, b) in enumerate(pieces(pq["x"], BOARD_GAP, 0.0, 0.0)):
        cuts, previous = _board_row(seed, i, pq["y"], previous)
        for j, (c, d) in enumerate(pieces(cuts, BOARD_GAP, 0.0, 0.0)):
            floor.tile(F["floor"], a, b, c, d, FLOOR_SKIN, BOARD_BEVEL,
                       rand=rand01(seed, "board", i, j), offset=_offset(seed, "board", i, j))

    oak, stone, relief = Builder(), Builder(), Builder()
    sj, vj, cb, deep = STONE_JOINT, VENEER_JOINT, CLAD_BEVEL, rel["pocket_depth"] - AIR

    def clad(target, fr, name, i, j, u0, u1, v0, v1, bev, depth=CLAD_T):
        target.tile(fr, u0, u1, v0, v1, depth, bev, back=True,
                    rand=rand01(seed, name, i, j), offset=_offset(seed, name, i, j))

    zc0, zc1 = cl["z"]
    cols = pieces(cl["back_stone_x"], sj, 0.0, 0.0)
    for i, (a, b) in enumerate(cols):
        for j, (c, d) in enumerate(pieces(cl["stone_z"], sj, 0.0, 0.0)):
            if i < len(cols) - 1:
                clad(stone, F["back"], "back-stone", i, j, a, b, c, d, cb)
            else:   # the column at the reveal is 84 mm deep, its arris is rounded
                stone.prism(F["back"], _stone_end(a, b, deep, rel["round"]), c, d, bevel=cb,
                            rand=rand01(seed, "back-stone", i, j),
                            offset=_offset(seed, "back-stone", i, j))
    bx0, bx1 = rel["block"]
    clad(oak, F["back"], "back-veneer", 0, 0, bx0, bx1 - vj / 2, zc0, zc1,
         (rel["chamfer"], cb, 0.0, 0.0), depth=deep)
    for i, (a, b) in enumerate(pieces(cl["back_veneer_x"], vj, vj / 2, 0.0)):
        clad(oak, F["back"], "back-veneer", i + 1, 0, a, b, zc0, zc1, (cb, cb, 0.0, 0.0))
    for i, (a, b) in enumerate(pieces(cl["left_stone_y"], sj, sj / 2, sj)):
        for j, (c, d) in enumerate(pieces(cl["side_stone_z"], sj, 0.0, 0.0)):
            clad(stone, F["left"], "left-stone", i, j, a, b, c, d, cb)
    clad(stone, F["left"], "left-niche", 0, 0, niche_y + AIR, y1 - sj, ceil, zc1, cb)
    for i, (a, b) in enumerate(pieces(cl["right_veneer_y"], vj, vj / 2, vj)):
        clad(oak, F["right"], "right-veneer", i, 0, -b, -a, zc0, cl["side_top"], (cb, cb, 0.0, 0.0))
    clad(oak, F["right"], "right-niche", 0, 0, -(y1 - vj), -(niche_y + AIR), ceil, zc1,
         (cb, cb, 0.0, 0.0))

    xs, xe = rel["x"]   # recessed backing between the stone reveal and the deep block
    relief.tile(F["backing"], xs + AIR, xe - AIR, zc0, zc1, CLAD_T, back=True,
                rand=rand01(seed, "backing"), offset=_offset(seed, "backing"))
    h, c = rel["depth"], rel["chamfer"]
    gw, gd = rel["groove"]
    for k, (a, b) in enumerate(rel["ribs"]):
        m = (a + b) / 2
        profile = [(a, 0.0), (b, 0.0), (b, h - c), (b - c, h), (m + gw / 2, h), (m + gw / 2, h - gd),
                   (m - gw / 2, h - gd), (m - gw / 2, h), (a + c, h), (a, h - c)]
        relief.prism(F["backing"], profile, zc0, zc1,
                     caps=[[0, 1, 5, 6], [1, 2, 3, 4, 5], [0, 6, 7, 8, 9]], open_edges=(0,),
                     rand=rand01(seed, "rib", k), offset=_offset(seed, "rib", k))
    return [("05_floor_parquet", "parquet", floor), ("05_veneer", "oak", oak),
            ("05_relief", "oak", relief), ("05_stone", "stone", stone)]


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
