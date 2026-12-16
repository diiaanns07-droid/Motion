"""10 · Spatial drawing for the drawing stage.

Thin warm-white 3D linework that previews the next interior stage over the bare
concrete: dash-dot axes of the facade grid, opening arcs, furniture envelopes from
task 06, the concealed light line from task 08 and dimension chains with
single-stroke digits, all in world space and seen in perspective.

The plan and the tube meshes are computed in pure Python, so they can be checked
without Blender. build(ctx) only stores them as meshes in ctx["collection"] and
creates nothing in the other stages.
"""
import math
import zlib

STAGE = "drawing"
PREFIX = "10_"

# Contract values: x/y extents from task 06, the light line from task 08.
ISLAND = {"x": (-3.5, -0.9), "y": (3.0, 4.3)}
SOFA = {"x": (-0.6, 2.45), "y": (3.0, 4.65)}
TABLE_CENTER = (1.2, 2.0)
LIGHT_LINE = (5.40, 2.94)  # y, z

# Assumptions. No task fixes heights, the door layout or the table size (see NOTES.md).
ISLAND_TOP = 0.90
DOOR_HINGES = (-2.85, -1.55)  # two leaves meeting at the island centre
DOOR_LEAF = 0.65
DOOR_Z = (0.10, 0.86)
SOFA_SEAT, SOFA_BACK, SOFA_BACK_DEPTH = 0.40, 0.70, 0.26
TABLE_SIZE, TABLE_TOP = (0.90, 0.55), 0.38

# Pen weights: on-screen width in pixels at the far end of a line, 1920 px wide frame.
# Lower REF_WIDTH to thicken every pen for a low-resolution preview.
REF_WIDTH = 1920
TIER_PX = {"contour": 2.6, "detail": 2.0, "axis": 1.6}
TIER_ID = {"contour": 0, "detail": 1, "axis": 2}
SIDES = 8
OFFSET = (0.003, 0.006)  # centreline distance from a visible plane
CLEARANCE = 0.0015  # surface gap kept by a tube lying on a plane
R_MIN = 0.0015
R_LYING = OFFSET[1] - CLEARANCE

# Line types in metres along the line: on, off, on, off...
AXIS = (0.50, 0.09, 0.09, 0.09)  # dash-dot
HIDDEN = (0.16, 0.06)  # dashed
OPEN = (0.12, 0.07)  # alternate position of a leaf; dots would shrink below 3 px end-on

# Dimension layout.
DIM_Z = 1.10  # dimension level around the island and sofa
WALL_DIM_Z = 2.50  # axis chain on the far wall
AXIS_START_Y = 0.30  # keeps clear of the mullions and reveals
AXIS_TOP = 2.86  # below the light line
EXTEND = 0.04  # dimension and extension line overshoot
TICK = 0.07
TEXT_H = 0.075
WALL_TEXT_H = 0.10

INK = (1.0, 0.86, 0.69)  # warm white emission, scene linear
INK_ALBEDO = (0.80, 0.72, 0.60)
INK_STRENGTH = 5.5  # about 1.0 after the drawing exposure -2.45 of core/proof.py

GROUPS = ("axes", "furniture", "openings", "dimensions", "labels", "services")


def build(ctx):
    """Create the linework for the drawing stage only. Returns the created objects."""
    if ctx.get("stage") != STAGE:
        return []
    bpy = ctx["bpy"]
    material = ink_material(bpy)
    objects = []
    for group, lines in drawing(ctx["spec"]).items():
        if not lines:
            continue
        verts, faces, tiers, ids = mesh_arrays(lines)
        mesh = bpy.data.meshes.new(PREFIX + group)
        mesh.from_pydata(verts, [], faces)
        mesh.validate(verbose=False)
        if len(mesh.polygons) == len(faces):  # stored by name on faces, like a captured field
            for name, values in (("10_tier", tiers), ("10_line", ids)):
                mesh.attributes.new(name, "INT", "FACE").data.foreach_set("value", values)
        mesh.materials.append(material)
        mesh.update()
        obj = bpy.data.objects.new(PREFIX + "drawing_" + group, mesh)
        obj["10_group"] = group
        # A drawing aid: seen by the camera and through glass, but casts and bounces nothing.
        for flag in ("visible_diffuse", "visible_glossy", "visible_shadow", "visible_volume_scatter"):
            if hasattr(obj, flag):
                setattr(obj, flag, False)
        ctx["collection"].objects.link(obj)
        objects.append(obj)
    return objects


def ink_material(bpy):
    """Warm-white line material from standard nodes. Emission keeps the colour under the cold fill."""
    name = PREFIX + "ink"
    old = bpy.data.materials.get(name)
    if old is not None and old.get("10_role") == "ink":
        return old
    mat = bpy.data.materials.new(name)
    mat["10_role"] = "ink"
    mat.diffuse_color = (*INK, 1.0)
    try:
        mat.use_nodes = True
    except (AttributeError, TypeError):
        pass
    nodes, links = mat.node_tree.nodes, mat.node_tree.links
    out = next((n for n in nodes if n.bl_idname == "ShaderNodeOutputMaterial"), None)
    for node in [n for n in nodes if n is not out]:
        nodes.remove(node)
    out = out or nodes.new("ShaderNodeOutputMaterial")
    diffuse = nodes.new("ShaderNodeBsdfDiffuse")
    glow = nodes.new("ShaderNodeEmission")
    add = nodes.new("ShaderNodeAddShader")
    diffuse.inputs["Color"].default_value = (*INK_ALBEDO, 1.0)
    glow.inputs["Color"].default_value = (*INK, 1.0)
    glow.inputs["Strength"].default_value = INK_STRENGTH
    glow.label = "Ink strength, tune with exposure"
    links.new(diffuse.outputs[0], add.inputs[0])
    links.new(glow.outputs[0], add.inputs[1])
    links.new(add.outputs[0], out.inputs["Surface"])
    for node, location in ((diffuse, (-420, 140)), (glow, (-420, -80)), (add, (-200, 0)), (out, (0, 0))):
        node.location = location
    try:
        mat.cycles.emission_sampling = "NONE"  # thin strips are not light sources
    except (AttributeError, TypeError):
        pass
    return mat


# ---------------------------------------------------------------- vectors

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


def _unit(a):
    return _mul(a, 1.0 / math.sqrt(_dot(a, a)))


def _dist(a, b):
    return math.sqrt(_dot(_sub(a, b), _sub(a, b)))


# ---------------------------------------------------------------- plan

def pen(spec, tier, points, lying=False):
    """Tube radius that gives the tier's pixel width at the line's farthest depth."""
    cam = spec["camera"]
    focal = REF_WIDTH * cam["lens"] / cam["sensor"]
    far = max(p[1] for p in points) - cam["y"]
    radius = max(R_MIN, 0.5 * TIER_PX[tier] * far / focal)
    return min(radius, R_LYING) if lying else radius


def lift(radius):
    """Centreline offset of a tube lying on a visible plane."""
    return min(OFFSET[1], max(OFFSET[0], radius + CLEARANCE))


def onto_room(spec, points, offset):
    """Move points on the room's planes into the room by `offset`, leave inner points alone."""
    room = spec["room"]
    lo = [room[k][0] + offset for k in "xyz"]
    hi = [room[k][1] - offset for k in "xyz"]
    return [tuple(min(hi[i], max(lo[i], p[i])) for i in range(3)) for p in points]


def arc(center, radius, a0, a1, u, v, error=0.0005):
    """Points on a circular arc in the plane (u, v), chord error under `error` metres."""
    step = 2 * math.acos(1 - error / radius)
    n = max(4, math.ceil(abs(a1 - a0) / step))
    return [_add(center, _add(_mul(u, radius * math.cos(a)), _mul(v, radius * math.sin(a))))
            for a in (a0 + (a1 - a0) * i / n for i in range(n + 1))]


def dashed(points, pattern, anchor=0.0):
    """Split a polyline into dashes. The first dash of the pattern is centred at arclength `anchor`."""
    lengths = [_dist(a, b) for a, b in zip(points, points[1:])]
    total = sum(lengths)
    period = sum(pattern)
    s = anchor - pattern[0] / 2
    s -= math.ceil(s / period) * period
    shortest = 0.5 * min(pattern[::2])
    pieces = []
    while s < total:
        for i, length in enumerate(pattern):
            lo, hi = max(s, 0.0), min(s + length, total)
            if i % 2 == 0 and hi - lo > shortest:
                pieces.append(_slice(points, lengths, lo, hi))
            s += length
    return pieces


def _slice(points, lengths, lo, hi):
    out, start = [], 0.0
    for a, b, length in zip(points, points[1:], lengths):
        end = start + length
        if end > lo and start < hi and length > 0:
            t0, t1 = max(0.0, (lo - start) / length), min(1.0, (hi - start) / length)
            p0 = _add(a, _mul(_sub(b, a), t0))
            if not out:
                out.append(p0)
            out.append(_add(a, _mul(_sub(b, a), t1)))
        start = end
    return out


def drawing(spec):
    """Deterministic plan: {group: [line dict]} with points in metres and a tube radius."""
    room = spec["room"]
    groups = {g: [] for g in GROUPS}

    def put(group, key, tier, points, radius, closed=False, lying=False, pattern=None, anchor=0.0):
        if lying:
            points = onto_room(spec, points, lift(radius))
        pieces = dashed(points + points[:1] if closed else points, pattern, anchor) if pattern else [points]
        for i, piece in enumerate(pieces):
            groups[group].append({"key": key if len(pieces) == 1 else f"{key}/{i:03d}", "base": key,
                                  "tier": tier, "radius": radius, "points": piece,
                                  "closed": closed and not pattern, "lying": lying})

    def weight(tier, *paths, lying=False):
        return pen(spec, tier, [p for path in paths for p in path], lying)

    # One floor level for every footprint, from the deepest one.
    floor_r = weight("detail", [(0.0, max(ISLAND["y"][1], SOFA["y"][1]), 0.0)], lying=True)
    floor = lift(floor_r)

    # Axes of the facade grid along the floor and up the far wall, a long dash on the corner.
    wall_y = room["y"][1]
    for x in spec["panes"]["edges"]:
        if room["x"][0] < x < room["x"][1]:
            path = [(x, AXIS_START_Y, 0.0), (x, wall_y, 0.0), (x, wall_y, AXIS_TOP)]
            put("axes", f"axis/{x:+.2f}", "axis", path, weight("axis", path, lying=True), lying=True,
                pattern=AXIS, anchor=wall_y - AXIS_START_Y)

    # Furniture envelopes. Every edge of one piece shares its pen, footprints lie on the floor.
    def box(name, x, y, top, verticals="contour"):
        corners = [(x[0], y[0]), (x[1], y[0]), (x[1], y[1]), (x[0], y[1])]
        outline = [(u, v, top) for u, v in corners]
        put("furniture", f"{name}/top", "contour", outline, weight("contour", outline), closed=True)
        put("furniture", f"{name}/plan", "detail", [(u, v, 0.0) for u, v in corners], floor_r,
            closed=True, lying=True)
        r = weight(verticals, outline)
        for i, (u, v) in enumerate(corners):
            put("furniture", f"{name}/edge{i}", verticals, [(u, v, floor), (u, v, top)], r)

    box("island", ISLAND["x"], ISLAND["y"], ISLAND_TOP)
    front = ISLAND["y"][0]
    x0, x1 = DOOR_HINGES
    mid = 0.5 * (x0 + x1)
    doors = [(x0, front, DOOR_Z[0]), (x1, front, DOOR_Z[0]), (x1, front, DOOR_Z[1]), (x0, front, DOOR_Z[1])]
    r = weight("detail", doors)
    put("furniture", "island/doors", "detail", doors, r, closed=True)
    put("furniture", "island/meeting", "detail", [(mid, front, DOOR_Z[0]), (mid, front, DOOR_Z[1])], r)

    sx, sy = SOFA["x"], SOFA["y"]
    inner = sy[1] - SOFA_BACK_DEPTH
    ends = [[(x, sy[0], floor), (x, sy[0], SOFA_SEAT), (x, inner, SOFA_SEAT), (x, inner, SOFA_BACK),
             (x, sy[1], SOFA_BACK), (x, sy[1], floor)] for x in sx]
    pens = {tier: weight(tier, *ends) for tier in ("contour", "detail")}
    for i, end in enumerate(ends):
        put("furniture", f"sofa/end{i}", "contour", end, pens["contour"])
    for name, y, z, tier in (("seat", sy[0], SOFA_SEAT, "contour"), ("crease", inner, SOFA_SEAT, "detail"),
                             ("back", inner, SOFA_BACK, "contour"), ("rear", sy[1], SOFA_BACK, "contour")):
        put("furniture", f"sofa/{name}", tier, [(sx[0], y, z), (sx[1], y, z)], pens[tier])
    put("furniture", "sofa/plan", "detail",
        [(sx[0], sy[0], 0.0), (sx[1], sy[0], 0.0), (sx[1], sy[1], 0.0), (sx[0], sy[1], 0.0)], floor_r,
        closed=True, lying=True)

    (tx, ty), (tw, td) = TABLE_CENTER, TABLE_SIZE
    box("table", (tx - tw / 2, tx + tw / 2), (ty - td / 2, ty + td / 2), TABLE_TOP, verticals="detail")

    # Opening arcs swept by the top corner of each leaf, open leaves dashed.
    out = front - DOOR_LEAF
    for hinge in DOOR_HINGES:
        shut, open_ = (0.0, -0.5 * math.pi) if hinge < mid else (math.pi, 1.5 * math.pi)
        path = arc((hinge, front, DOOR_Z[1]), DOOR_LEAF, shut, open_, (1, 0, 0), (0, 1, 0))
        put("openings", f"arc/{hinge:+.2f}", "detail", path, weight("detail", path))
        leaf = [(hinge, front, DOOR_Z[1]), (hinge, out, DOOR_Z[1]), (hinge, out, DOOR_Z[0]), (hinge, front, DOOR_Z[0])]
        put("openings", f"leaf/{hinge:+.2f}", "axis", leaf, weight("axis", leaf), pattern=OPEN)

    # Dimension chain in the plane of the island and sofa fronts.
    stops = [(ISLAND["x"][0], ISLAND_TOP), (ISLAND["x"][1], ISLAND_TOP), (sx[0], SOFA_SEAT), (sx[1], SOFA_SEAT)]
    r = chain(put, weight, "front", [(x, front, DIM_Z) for x, _ in stops], TEXT_H)
    for x, z in stops:
        put("dimensions", f"front/ext{x:+.2f}", "detail", [(x, front, z + 0.03), (x, front, DIM_Z + EXTEND)], r)
    # Receding depth of the island on its free end at the same level.
    end, back = ISLAND["x"][0], ISLAND["y"][1]
    r = chain(put, weight, "depth", [(end, y, DIM_Z) for y in ISLAND["y"]], TEXT_H)
    put("dimensions", "depth/ext", "detail", [(end, back, ISLAND_TOP + 0.03), (end, back, DIM_Z + EXTEND)], r)

    # Module chain of the facade axes on the far wall.
    axes = [x for x in spec["panes"]["edges"] if abs(x) <= 2.4 + 1e-9]
    r = chain(put, weight, "module", [(x, wall_y, WALL_DIM_Z) for x in axes], WALL_TEXT_H, lying=True)
    for x in axes:
        put("dimensions", f"module/ext{x:+.2f}", "detail",
            [(x, wall_y, WALL_DIM_Z - 0.06), (x, wall_y, WALL_DIM_Z + EXTEND)], r, lying=True)

    # Concealed light line of the far-wall niche, dashed as a hidden line, clear of both faces.
    y, z = LIGHT_LINE
    r = weight("detail", [(0.0, y, z)], lying=True)
    o = lift(r)
    put("services", "light-line", "detail", [(room["x"][0] + 0.1, y - o, z - o), (room["x"][1] - 0.1, y - o, z - o)],
        r, pattern=HIDDEN, anchor=-room["x"][0] - 0.1)
    return groups


def chain(put, weight, name, stops, height, lying=False):
    """Dimension line through `stops` with 45° ticks and the value between neighbouring stops.

    Digits stand upright in a plane facing the camera axis. Returns the pen of the line."""
    right, up = (1.0, 0.0, 0.0), (0.0, 0.0, 1.0)
    first, last = stops[0], stops[-1]
    along = _unit(_sub(last, first))
    line = [_sub(first, _mul(along, EXTEND)), _add(last, _mul(along, EXTEND))]
    r = weight("detail", line, lying=lying)
    put("dimensions", f"{name}/line", "detail", line, r, lying=lying)
    slash = _unit(_add(along, up))
    ticks = [[_sub(p, _mul(slash, TICK / 2)), _add(p, _mul(slash, TICK / 2))] for p in stops]
    r_tick = weight("contour", *ticks, lying=lying)
    for i, tick in enumerate(ticks):
        put("dimensions", f"{name}/tick{i}", "contour", tick, r_tick, lying=lying)
    for i, (a, b) in enumerate(zip(stops, stops[1:])):
        value = "%d" % round(_dist(a, b) * 1000)
        strokes = text(value, _add(_mul(_add(a, b), 0.5), _mul(up, 0.03)), right, up, height)
        r_text = max(height / 28, weight("detail", *[p for p, _ in strokes], lying=lying))
        r_text = min(r_text, R_LYING) if lying else r_text
        for j, (points, closed) in enumerate(strokes):
            put("labels", f"{name}/{i}:{value}/{j:02d}", "detail", points, r_text, closed=closed, lying=lying)
    return r


# ---------------------------------------------------------------- single-stroke digits

GLYPH_W, GLYPH_GAP, SLANT = 0.55, 0.22, math.tan(math.radians(15))  # GOST 2.304 type B proportions


def _arc2(cx, cy, rx, ry, a0, a1, step=12.0):
    n = max(2, math.ceil(abs(a1 - a0) / step))
    return [(cx + rx * math.cos(math.radians(a0 + (a1 - a0) * i / n)),
             cy + ry * math.sin(math.radians(a0 + (a1 - a0) * i / n))) for i in range(n + 1)]


def _glyphs():
    six = [(_arc2(.55, .30, .53, .70, 100, 180) + _arc2(.28, .30, .26, .30, 180, 525)[1:], False)]
    return {
        "0": [(_arc2(.275, .725, .275, .275, 0, 180) + _arc2(.275, .275, .275, .275, 180, 360), True)],
        "1": [([(.10, .80), (.34, 1.0)], False), ([(.34, 1.0), (.34, 0.0)], False)],
        "2": [(_arc2(.275, .725, .265, .275, 165, -35) + [(0.0, 0.0)], False), ([(0.0, 0.0), (.55, 0.0)], False)],
        "3": [(_arc2(.27, .76, .25, .24, 150, -90), False), (_arc2(.27, .26, .28, .26, 90, -150), False)],
        "4": [([(.42, 0.0), (.42, 1.0)], False), ([(.42, 1.0), (0.0, .32)], False), ([(0.0, .32), (.55, .32)], False)],
        "5": [([(.50, 1.0), (.10, 1.0), (.073, .50)], False), (_arc2(.28, .31, .27, .29, 140, -140), False)],
        "6": six,
        "7": [([(0.0, 1.0), (.55, 1.0)], False), ([(.55, 1.0), (.17, 0.0)], False)],
        "8": [(_arc2(.275, .765, .225, .235, 90, 450)[:-1], True), (_arc2(.275, .27, .27, .27, 90, 450)[:-1], True)],
        "9": [([(GLYPH_W - x, 1 - y) for x, y in reversed(p)], c) for p, c in six],
    }


GLYPHS = _glyphs()


def text(value, centre, right, up, height):
    """Single-stroke slanted digits, centred on `centre` with the baseline through it."""
    total = len(value) * GLYPH_W + (len(value) - 1) * GLYPH_GAP
    start = -0.5 * total - 0.5 * SLANT
    strokes = []
    for i, ch in enumerate(value):
        left = start + i * (GLYPH_W + GLYPH_GAP)
        for points, closed in GLYPHS[ch]:
            strokes.append(([_add(centre, _add(_mul(right, (left + x + SLANT * y) * height), _mul(up, y * height)))
                             for x, y in points], closed))
    return strokes


# ---------------------------------------------------------------- tubes

MITRE_LIMIT = -0.3  # split polylines at turns sharper than about 107°


def plane_normal(points, hint=None):
    """Normal of a planar polyline. A straight line uses `hint` or a stable perpendicular."""
    tangents = [_unit(_sub(b, a)) for a, b in zip(points, points[1:])]
    normal = None
    for t0, t1 in zip(tangents, tangents[1:]):
        c = _cross(t0, t1)
        if _dot(c, c) > 1e-12:
            normal = _unit(c)
            break
    if normal is None:
        t = tangents[0]
        h = hint or ((0.0, 0.0, 1.0) if abs(t[2]) < 0.9 else (0.0, -1.0, 0.0))
        normal = _unit(_sub(h, _mul(t, _dot(h, t))))
    if any(abs(_dot(normal, t)) > 1e-6 for t in tangents):
        raise ValueError("Line is not planar")
    return normal


def _clean(points, closed):
    out = []
    for p in points:
        if not out or _dist(p, out[-1]) > 1e-9:
            out.append(p)
    if closed and len(out) > 2 and _dist(out[0], out[-1]) < 1e-9:
        out.pop()
    return out


def _split(points):
    """Break an open polyline where a mitre would spike."""
    parts, current = [], [points[0]]
    for i in range(1, len(points) - 1):
        current.append(points[i])
        t_in = _unit(_sub(points[i], points[i - 1]))
        t_out = _unit(_sub(points[i + 1], points[i]))
        if _dot(t_in, t_out) < MITRE_LIMIT:
            parts.append(current)
            current = [points[i]]
    current.append(points[-1])
    return parts + [current]


def tube(points, radius, closed=False, sides=SIDES):
    """Mitred prism around a planar polyline: (verts, faces), caps on open ends."""
    points = _clean(points, closed)
    if closed:
        pieces = [points]
    else:
        pieces = _split(points)
    verts, faces = [], []
    for piece in pieces:
        n = len(piece)
        if n < 2:
            continue
        normal = plane_normal(piece + piece[:1] if closed else piece)
        count = n if closed else n - 1
        tangents = [_unit(_sub(piece[(i + 1) % n], piece[i])) for i in range(count)]
        base = len(verts)
        for i in range(n):
            if closed:
                t_in, t_out = tangents[i - 1], tangents[i]
            else:
                t_in = tangents[max(i - 1, 0)]
                t_out = tangents[min(i, count - 1)]
            e2 = _cross(t_in, normal)
            mitre = _unit(_add(t_in, t_out))
            cos_half = _dot(t_in, mitre)
            for k in range(sides):
                phi = (k + 0.5) * 2 * math.pi / sides
                o = _add(_mul(normal, radius * math.cos(phi)), _mul(e2, radius * math.sin(phi)))
                o = _sub(o, _mul(t_in, _dot(o, mitre) / cos_half))
                verts.append(_add(piece[i], o))
        for i in range(count):
            a, b = base + i * sides, base + ((i + 1) % n) * sides
            for k in range(sides):
                k1 = (k + 1) % sides
                faces.append((a + k, a + k1, b + k1, b + k))
        if not closed:
            faces.append(tuple(base + k for k in reversed(range(sides))))
            last = base + (n - 1) * sides
            faces.append(tuple(last + k for k in range(sides)))
    return verts, faces


def mesh_arrays(lines):
    """Concatenate tubes, with the tier and a stable line id per face."""
    verts, faces, tiers, ids = [], [], [], []
    for line in lines:
        v, f = tube(line["points"], line["radius"], line["closed"])
        base = len(verts)
        verts.extend(v)
        faces.extend(tuple(base + i for i in face) for face in f)
        tiers.extend([TIER_ID[line["tier"]]] * len(f))
        ids.extend([zlib.crc32(line["base"].encode()) & 0x7FFFFFFF] * len(f))
    return verts, faces, tiers, ids
