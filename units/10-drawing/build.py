"""10 · Spatial drawing for the drawing stage.

Thin warm-white 3D linework that previews the next interior stage over the bare
concrete, in world space and seen in perspective. One focus: a single pen inks the stone
edge of the island between source frames 66 and 110: up the stone cheek, a stop at the
corner, then along the front edge. The one dimension, 2600, sits in the plane of that
front under the stone, next to the cheek, at the same weight as the edge. Everything else
stays at a second or third weight: the island outline and build-up with its four real
fronts, the sofa and table envelopes, one opening arc, dash-dot grid axes and the light
line inside the ceiling niche. Sizes come from spec.continuity, with the same numbers as
a fallback for the round-1 spec.

The plan and the tube meshes are computed in pure Python, so they can be checked
without Blender. build(ctx) only stores them as meshes in ctx["collection"], keys one
object colour for the reveal and creates nothing in the other stages: no graphics in
home, at the hold on 288 or in the close-up after it.
"""
import math
import zlib

STAGE = "drawing"
PREFIX = "10_"

# spec.continuity of round 2. A spec without it (round-1 base) gets the same numbers.
CONTINUITY = {
    "island": {"x": [-3.5, -0.9], "y": [3.0, 4.3], "top_z": 0.92},
    "sofa": {"x": [-0.58, 2.38], "y": [3.02, 4.40], "seat_z": 0.37, "back_z": 0.70},
    "table": {"center_xy": [1.2, 2.0], "size_xy": [1.16, 0.68], "top_z": 0.40, "corner_radius": 0.24},
    "soffit_z": 2.80,
    "cove_start_y": 5.20,
    "cove_yz": [5.40, 2.94],
}

# Build-up of the island that unit 06 shows in finish: stone slab and a stone waterfall end
# on +x, oak body set back under a seating overhang toward the glass, four equal fronts.
SLAB = 0.06
WATERFALL = 0.06
JOINT = 0.002
OVERHANG = 0.30
END_SET = 0.03  # slab overhang over the body at the free -x end
KICK, FRONT_LIFT, FRONT_REVEAL = 0.10, 0.003, 0.003
FRONTS, FRONT_GAP = 4, 0.004
OPEN_FRONT = FRONTS - 1  # the front next to the waterfall shows its opening arc
SOFA_BACK_DEPTH = 0.26  # assumption: no task fixes the depth of the back

# Three weights. Pen: on-screen width in pixels at the far end of an object, 1920 px wide
# frame (lower REF_WIDTH to thicken every pen for a low-resolution preview). Ink: radiance
# after the exposure of the pass.
REF_WIDTH = 1920
TIER_PX = {"w1": 3.2, "w2": 2.0, "w3": 1.5}
TIER_ID = {"w1": 0, "w2": 1, "w3": 2}
INK_WEIGHT = {"w1": 1.0, "w2": 0.45, "w3": 0.25}
GROUP_INK = {"edge": "w1", "furniture": "w2", "dimensions": "w2", "labels": "w1",
             "openings": "w3", "axes": "w3", "services": "w3"}
GROUPS = tuple(GROUP_INK)
SIDES = 8
OFFSET = (0.003, 0.006)  # centreline distance from a visible plane
CLEARANCE = 0.0015  # surface gap kept by a tube lying on a plane
R_MIN = 0.0015
R_LYING = OFFSET[1] - CLEARANCE

# Line types in metres along the line: on, off, on, off...
AXIS = (0.50, 0.09, 0.09, 0.09)  # dash-dot
HIDDEN = (0.16, 0.06)  # dashed

# Layout. The one dimension lies in the plane of the island front (y of the stone edge):
# its line under the stone, its value between that line and the stone, next to the cheek.
DIM_Z = 0.70  # dimension line, 0.16 under the slab and over the fronts
LABEL_GAP = 0.025  # value above its line
LABEL_FROM_END = 0.40  # centre of the value from the outer face of the stone cheek: in a 390x844
# cover crop gliding from 43 % toward 58.8 % it stays whole through 110-122 (0.48 left it at 121)
LABEL_CLEAR = 0.10  # construction lines over the value are muted this far around it
TEXT_H = 0.09  # digit height: 16 px at 960 across the island, the round-2 0.075 was 13.5
TEXT_STROKE = 0.10  # stroke width over digit height, GOST 2.304 type B
JOINT_CLEAR = 0.10  # joints of the fronts stop this far under the dimension line
AXIS_GAP = 0.10  # axes stop under the soffit
NICHE_RISE = 0.04  # light line on the far wall inside the strip seen under the soffit
EXTEND = 0.04  # dimension and extension line overshoot
TICK = 0.06
ARC_Z = 0.5  # opening arc at half the front height: at its bottom edge it ran 11 px from the frame

# Reveal of the stone edge, keyed on absolute source frames at 60 fps, played both ways.
REVEAL = (66, 110)
REVEAL_SOFT = 1.0  # frames of soft pen tip
REVEAL_ATTR = "10_reveal"
# One pen, one edge at a time. It rises up the stone cheek with a soft start and stops at
# the corner, passes the slab joint slowly and runs along the front edge to the free end,
# where it stops again. Each stroke follows smootherstep, so speed and acceleration are
# zero at both ends. Frames are absolute; the free end is behind post -2.4 until 110.
PEN = {"foot": 67, "corner": 76, "end": 109}  # peaks 68 and 53 px/frame against the scene
PEN_STEP = 0.5  # frames between attribute samples along a stroke
LABEL_DELAY = 1.0  # the value appears this many frames after the pen passes over each digit
SECONDARY_DELAY = 2.0  # the island's construction and its dimension follow the pen by this much
ALONG_MIN = 0.002  # closest spacing of the pen's samples inserted into construction lines
STATIC_REVEAL = -1.0  # attribute of lines that never wait for the pen, in a revealed object

INK = (1.0, 0.86, 0.69)  # warm white emission, scene linear
INK_ALBEDO = (0.80, 0.72, 0.60)
INK_STRENGTH = 5.5  # start balance: about 1.0 after the round-1 drawing exposure -2.45
EXPOSURE_REF = -2.45  # exposure of the round-1 pilot, used when ctx brings none


def continuity(spec):
    """spec.continuity where present, the round-2 numbers otherwise."""
    merged = dict(CONTINUITY)
    merged.update(spec.get("continuity") or {})
    return merged


def ink_strength(weight, exposure=EXPOSURE_REF):
    """Emission that lands near INK_WEIGHT[weight] after the exposure of the pass."""
    return INK_STRENGTH * 2.0 ** (EXPOSURE_REF - exposure) * INK_WEIGHT[weight]


def reveal_alpha(frame):
    """Keyed pen position, 0 before and 1 after the reveal: a pure function of the frame."""
    f0, f1 = REVEAL
    return min(1.0, max(0.0, (frame - f0) / (f1 - f0)))


def reveal_value(frame):
    """Attribute value of a point the pen passes at `frame`."""
    f0, f1 = REVEAL
    return (frame - f0) / (f1 - f0)


def revealed(alpha, value):
    """Shader gate, evaluated as the material does it: 1 drawn, 0 not yet."""
    f0, f1 = REVEAL
    return min(1.0, max(0.0, (alpha - value) * (f1 - f0) / REVEAL_SOFT + 0.5))


def smootherstep(t):
    """0 to 1 with zero speed and zero acceleration at both ends."""
    t = min(1.0, max(0.0, t))
    return t * t * t * (t * (6.0 * t - 15.0) + 10.0)


def pen_strokes(spec):
    """The pen's strokes as (start, end, first frame, last frame), all in the plane of the front."""
    isl = island_frame(continuity(spec))
    (x0, x1), y0, top = isl["x"], isl["y"][0], isl["top"]
    foot = (x1, y0, lift(pen(spec, "w1", [(x1, y0, 0.0)])))
    corner, end = (x1, y0, top), (x0, y0, top)
    return [(foot, corner, PEN["foot"], PEN["corner"]), (corner, end, PEN["corner"], PEN["end"])]


def pen_position(spec, frame):
    """Where the pen is at a frame: a pure function, the same forward and backward."""
    strokes = pen_strokes(spec)
    if frame <= strokes[0][2]:
        return strokes[0][0]
    for a, b, f0, f1 in strokes:
        if frame <= f1:
            s = smootherstep((frame - f0) / (f1 - f0))
            return tuple(a[k] + (b[k] - a[k]) * s for k in range(3))
    return strokes[-1][1]


def pen_time_at_z(spec, z):
    """Frame at which the pen, rising up the stone cheek, passes height z (bisection, monotone)."""
    (_, _, f0, f1), = [s for s in pen_strokes(spec) if s[0][0] == s[1][0]]
    lo, hi = float(f0), float(f1)
    for _ in range(40):
        mid = 0.5 * (lo + hi)
        if pen_position(spec, mid)[2] < z:
            lo = mid
        else:
            hi = mid
    return 0.5 * (lo + hi)


def follow_pen(spec, delay):
    """Reveal value for a point of the island's construction: it appears `delay` frames after
    the pen passes its place (see pen_time_for), and by the end of the reveal at the latest."""
    last = REVEAL[1] - REVEAL_SOFT  # whole by the end of the reveal, as the edge is

    def value(p):
        return reveal_value(min(pen_time_for(spec, p) + delay, last))
    return value


def pen_time_for(spec, p):
    """Frame at which the pen passes the place of p: points at the cheek's x go by the pen's
    height on the cheek (its depth lines rise with it), all others by the pen's x along the
    front edge, clamped to the island."""
    isl = island_frame(continuity(spec))
    (x0, x1), top = isl["x"], isl["top"]
    if p[0] >= x1 - 1e-9:
        return pen_time_at_z(spec, min(p[2], top))
    return pen_time_at_x(spec, max(p[0], x0))


def along_pen(spec, points):
    """Insert the pen's own samples into construction segments: its x along the front edge,
    its height for segments at the cheek, so that the linear attribute between rings keeps
    to the eased timing within half a frame."""
    path, _ = pen_path(spec)
    x1 = path[0][0]

    def spaced(values, keep=None):
        out = []
        for v in sorted(values):
            if keep is not None and abs(v - keep) <= ALONG_MIN:
                continue
            if not out or v - out[-1] > ALONG_MIN:
                out.append(v)
        return sorted(out + ([keep] if keep is not None else []))
    xs = spaced((p[0] for p in path), keep=x1)  # the cheek's x: where the timing turns the corner
    zs = spaced(p[2] for p in path if p[0] >= x1 - 1e-9)
    out = [points[0]]
    for a, b in zip(points, points[1:]):
        k = 0 if abs(b[0] - a[0]) > 1e-9 else (2 if min(a[0], b[0]) >= x1 - 1e-9 else None)
        if k is not None and abs(b[k] - a[k]) > 1e-9:
            lo, hi = min(a[k], b[k]), max(a[k], b[k])
            cuts = [v for v in (xs if k == 0 else zs) if lo + ALONG_MIN < v < hi - ALONG_MIN]
            cuts.sort(reverse=b[k] < a[k])
            for v in cuts:
                t = (v - a[k]) / (b[k] - a[k])
                out.append(tuple(a[j] + (b[j] - a[j]) * t for j in range(3)))
        out.append(b)
    return out


def pen_time_at_x(spec, x):
    """Frame at which the pen, running along the front edge, passes x (bisection, monotone)."""
    (_, _, f0, f1), = [s for s in pen_strokes(spec) if s[0][0] != s[1][0]]
    lo, hi = float(f0), float(f1)
    for _ in range(40):
        mid = 0.5 * (lo + hi)
        if pen_position(spec, mid)[0] > x:
            lo = mid
        else:
            hi = mid
    return 0.5 * (lo + hi)


def pen_path(spec):
    """Points of the stone edge sampled every PEN_STEP frames, with the frame the pen passes each.

    The shader interpolates the attribute linearly between these rings, so the eased timing
    holds to within half a frame."""
    points, frames = [], []
    for a, b, f0, f1 in pen_strokes(spec):
        n = round((f1 - f0) / PEN_STEP)
        for i in range(0 if not points else 1, n + 1):
            f = f0 + (f1 - f0) * i / n
            s = smootherstep(i / n)
            points.append(tuple(a[k] + (b[k] - a[k]) * s for k in range(3)))
            frames.append(f)
    return points, frames


def build(ctx):
    """Create the linework for the drawing stage only. Returns the created objects."""
    if ctx.get("stage") != STAGE:
        return []
    bpy = ctx["bpy"]
    exposure = ctx.get("exposure", EXPOSURE_REF)
    if exposure is None:
        exposure = EXPOSURE_REF
    materials = {weight: ink_material(bpy, weight, exposure) for weight in TIER_PX}
    objects = []
    for group, lines in drawing(ctx["spec"]).items():
        if not lines:
            continue
        verts, faces, tiers, ids, reveal = mesh_arrays(lines)
        mesh = bpy.data.meshes.new(PREFIX + group)
        mesh.from_pydata(verts, [], faces)
        mesh.validate(verbose=False)
        if len(mesh.polygons) == len(faces):  # stored by name on faces, like a captured field
            for name, values in (("10_tier", tiers), ("10_line", ids)):
                mesh.attributes.new(name, "INT", "FACE").data.foreach_set("value", values)
        if reveal is not None and len(mesh.vertices) == len(verts):
            mesh.attributes.new(REVEAL_ATTR, "FLOAT", "POINT").data.foreach_set("value", reveal)
        mesh.materials.append(materials[GROUP_INK[group]])
        mesh.update()
        obj = bpy.data.objects.new(PREFIX + "drawing_" + group, mesh)
        obj["10_group"] = group
        obj["10_weight"] = GROUP_INK[group]
        # A drawing aid: seen by the camera and through glass, but casts and bounces nothing.
        for flag in ("visible_diffuse", "visible_glossy", "visible_shadow", "visible_volume_scatter"):
            if hasattr(obj, flag):
                setattr(obj, flag, False)
        ctx["collection"].objects.link(obj)
        if reveal is not None:
            key_reveal(obj)
        objects.append(obj)
    return objects


def key_reveal(obj):
    """Pen position in the object colour, one key per source frame: exact forward and back."""
    f0, f1 = REVEAL
    for frame in range(f0 - 1, f1 + 1):
        a = reveal_alpha(frame)
        obj.color = (a, a, a, a)
        obj.keyframe_insert(data_path="color", frame=frame)


# ---------------------------------------------------------------- material

def ink_material(bpy, weight, exposure=EXPOSURE_REF):
    """Warm-white line material of one weight, rebuilt from scratch unless a complete one exists."""
    role = "ink-" + weight
    strength = ink_strength(weight, exposure)
    for mat in bpy.data.materials:
        if mat.get("10_role") == role and _ink_ready(mat):
            for node in mat.node_tree.nodes:  # a repeated call follows the exposure of this pass
                if node.bl_idname == "ShaderNodeEmission":
                    node.inputs["Strength"].default_value = strength
            return mat
    mat = bpy.data.materials.new(PREFIX + "ink_" + weight)
    try:
        _ink_nodes(mat, weight, strength)
    except Exception:
        bpy.data.materials.remove(mat)  # never leave a half-built material to be picked up later
        raise
    mat["10_role"] = role  # only a complete material is tagged
    return mat


def _ink_ready(mat):
    tree = getattr(mat, "node_tree", None)
    if tree is None:
        return False
    outs = [n for n in tree.nodes if n.bl_idname == "ShaderNodeOutputMaterial"]
    glow = [n for n in tree.nodes if n.bl_idname == "ShaderNodeEmission"]
    return len(outs) == 1 and len(glow) == 1 and outs[0].inputs["Surface"].is_linked


def _ink_nodes(mat, weight, strength):
    mat.diffuse_color = (*INK, 1.0)
    try:
        mat.use_nodes = True
    except (AttributeError, TypeError):
        pass
    nodes, links = mat.node_tree.nodes, mat.node_tree.links
    nodes.clear()  # Python wrappers of nodes are not stable, so nothing is kept by identity
    out = nodes.new("ShaderNodeOutputMaterial")
    diffuse = nodes.new("ShaderNodeBsdfDiffuse")
    glow = nodes.new("ShaderNodeEmission")
    add = nodes.new("ShaderNodeAddShader")
    k = INK_WEIGHT[weight]
    diffuse.inputs["Color"].default_value = (*(c * k for c in INK_ALBEDO), 1.0)
    glow.inputs["Color"].default_value = (*INK, 1.0)
    glow.inputs["Strength"].default_value = strength
    glow.label = "Ink %s: 5.5 * 2^(-2.45 - exposure) * %.2f" % (weight, k)
    links.new(diffuse.outputs[0], add.inputs[0])
    links.new(glow.outputs[0], add.inputs[1])
    shader = add.outputs[0]
    placed = [(out, (320, 0)), (add, (120, 0)), (diffuse, (-120, 140)), (glow, (-120, -60))]
    shader = _reveal_nodes(nodes, links, shader, placed)  # every weight: construction follows the pen
    links.new(shader, out.inputs["Surface"])
    for node, location in placed:
        node.location = location
    try:
        mat.cycles.emission_sampling = "NONE"  # thin strips are not light sources
    except (AttributeError, TypeError):
        pass


def _reveal_nodes(nodes, links, shader, placed):
    """Transparent until the keyed pen (object colour) passes the point's reveal attribute.

    A mesh without the attribute reads 0 and an object without keys has colour 1, so it stays
    drawn; inside a keyed object, lines that never wait carry STATIC_REVEAL."""
    attr = nodes.new("ShaderNodeAttribute")
    attr.attribute_name = REVEAL_ATTR
    info = nodes.new("ShaderNodeObjectInfo")
    ahead = nodes.new("ShaderNodeMath")
    ahead.operation = "SUBTRACT"
    gate = nodes.new("ShaderNodeMath")
    gate.operation = "MULTIPLY_ADD"
    gate.use_clamp = True
    gate.inputs[1].default_value = (REVEAL[1] - REVEAL[0]) / REVEAL_SOFT
    gate.inputs[2].default_value = 0.5
    clear = nodes.new("ShaderNodeBsdfTransparent")
    mix = nodes.new("ShaderNodeMixShader")
    links.new(_output(info, "Alpha", "Color"), ahead.inputs[0])
    links.new(_output(attr, "Fac"), ahead.inputs[1])
    links.new(ahead.outputs[0], gate.inputs[0])
    links.new(gate.outputs[0], mix.inputs[0])
    links.new(clear.outputs[0], mix.inputs[1])
    links.new(shader, mix.inputs[2])
    placed += [(attr, (-560, -260)), (info, (-560, -420)), (ahead, (-360, -300)), (gate, (-160, -300)),
               (clear, (120, -160)), (mix, (300, -120))]
    placed[0] = (placed[0][0], (500, 0))
    return mix.outputs[0]


def _output(node, *names):
    for name in names:
        try:
            return node.outputs[name]
        except (KeyError, IndexError):
            continue
    raise KeyError(names)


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


def rounded_rect(center, size, radius, z):
    """Closed outline of a rectangle with round corners, counter-clockwise from +x."""
    (cx, cy), (w, d) = center, size
    hx, hy = w / 2 - radius, d / 2 - radius
    points = []
    for i, (sx, sy) in enumerate(((1, 1), (-1, 1), (-1, -1), (1, -1))):
        a0 = i * math.pi / 2
        points += arc((cx + sx * hx, cy + sy * hy, z), radius, a0, a0 + math.pi / 2, (1, 0, 0), (0, 1, 0))
    return points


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


def island_frame(c):
    """Corners and planes of the island that unit 06 builds, from continuity."""
    isl = c["island"]
    (x0, x1), (y0, y1), top = isl["x"], isl["y"], isl["top_z"]
    under = top - SLAB
    inner = x1 - WATERFALL - JOINT
    body_x0 = x0 + END_SET
    width = (inner - body_x0 - (FRONTS - 1) * FRONT_GAP) / FRONTS
    fronts = [(body_x0 + i * (width + FRONT_GAP), body_x0 + i * (width + FRONT_GAP) + width) for i in range(FRONTS)]
    return dict(x=(x0, x1), y=(y0, y1), top=top, under=under, stone_in=x1 - WATERFALL, inner=inner,
                body_x0=body_x0, front_y=y0 + OVERHANG, front_z=(KICK + FRONT_LIFT, under - FRONT_REVEAL),
                fronts=fronts)


def drawing(spec):
    """Deterministic plan: {group: [line dict]} with points in metres and a tube radius."""
    c = continuity(spec)
    room = spec["room"]
    groups = {g: [] for g in GROUPS}

    def put(group, key, tier, points, radius, closed=False, lying=False, pattern=None, anchor=0.0, reveal=None):
        if lying:
            points = onto_room(spec, points, lift(radius))
        pieces = dashed(points + points[:1] if closed else points, pattern, anchor) if pattern else [points]
        for i, piece in enumerate(pieces):
            line = {"key": key if len(pieces) == 1 else f"{key}/{i:03d}", "base": key, "tier": tier,
                    "radius": radius, "points": piece, "closed": closed and not pattern, "lying": lying}
            if reveal is not None:
                line["reveal"] = list(reveal)
            groups[group].append(line)

    def weight(tier, *paths, lying=False):
        return pen(spec, tier, [p for path in paths for p in path], lying)

    # Focus: one pen inks the stone edge, up the cheek and along the front, in one plane.
    isl = island_frame(c)
    (x0, x1), (y0, y1), top = isl["x"], isl["y"], isl["top"]
    path, frames = pen_path(spec)
    put("edge", "island/stone-edge", "w1", path, weight("w1", path), reveal=[reveal_value(f) for f in frames])

    # The island at the second weight: the whole top outline and the cheek as construction
    # lines the pen inks over, slab underside, waterfall faces, the fronts. Every one of them,
    # and the dimension, appears SECONDARY_DELAY frames behind the pen: the front edge leads.
    follow = follow_pen(spec, SECONDARY_DELAY)

    def trail(group, key, tier, points, radius, closed=False, lying=False, dense=True):
        if dense:  # curves keep their own vertices, close enough for the timing
            points = along_pen(spec, points + points[:1] if closed else points)
            points = points[:-1] if closed else points
        put(group, key, tier, points, radius, closed=closed, lying=lying, reveal=[follow(p) for p in points])

    under, stone_in = isl["under"], isl["stone_in"]
    outline = [(x1, y0, top), (x1, y1, top), (x0, y1, top), (x0, y0, top)]
    r2 = weight("w2", outline)
    # Over the value the slab underside and the top of the fronts drop to the third weight.
    value = "%d" % round((x1 - x0) * 1000)
    label_x = x1 - LABEL_FROM_END
    half = 0.5 * (len(value) * GLYPH_W + (len(value) - 1) * GLYPH_GAP + SLANT) * TEXT_H
    m0, m1 = label_x - half - LABEL_CLEAR, label_x + half + LABEL_CLEAR
    trail("furniture", "island/outline", "w2", outline, r2, closed=True)
    trail("furniture", "island/cheek", "w2", [(x1, y0, lift(r2)), (x1, y0, top)], r2)
    trail("furniture", "island/slab", "w2", [(stone_in, y0, under), (m1, y0, under)], r2)
    trail("furniture", "island/slab-end", "w2", [(m0, y0, under), (x0, y0, under), (x0, y1, under)], r2)
    muted = [(m1, y0, under), (m0, y0, under)]
    trail("openings", "island/slab-muted", "w3", muted, weight("w3", muted))
    trail("furniture", "island/waterfall-inner", "w2", [(stone_in, y0, lift(r2)), (stone_in, y0, under)], r2)
    trail("furniture", "island/waterfall-back", "w2", [(x1, y1, lift(r2)), (x1, y1, top)], r2)
    foot = [(x1, y0, 0.0), (x1, y1, 0.0)]
    trail("furniture", "island/waterfall-foot", "w2", foot, weight("w2", foot, lying=True), lying=True)
    fy, (fz0, fz1), fronts = isl["front_y"], isl["front_z"], isl["fronts"]
    fl0, fr1 = fronts[0][0], fronts[-1][1]
    face = [(m0, fy, fz1), (fl0, fy, fz1), (fl0, fy, fz0), (fr1, fy, fz0), (fr1, fy, fz1), (m1, fy, fz1)]
    trail("furniture", "island/fronts", "w2", face, r2)
    r3 = weight("w3", face)
    trail("openings", "island/fronts-muted", "w3", [(m1, fy, fz1), (m0, fy, fz1)], r3)

    # Joints between the fronts, broken under the dimension, and one opening arc of the front
    # next to the waterfall.
    for i, (a, b) in enumerate(zip(fronts, fronts[1:])):
        gx = 0.5 * (a[1] + b[0])
        trail("openings", f"island/joint{i + 1}", "w3", [(gx, fy, fz0), (gx, fy, min(fz1, DIM_Z - JOINT_CLEAR))], r3)
    left, hinge = fronts[OPEN_FRONT]
    leaf = hinge - left
    swing = arc((hinge, fy, fz0 + ARC_Z * (fz1 - fz0)), leaf, math.pi, 1.5 * math.pi, (1, 0, 0), (0, 1, 0))
    trail("openings", f"arc/front{OPEN_FRONT + 1}", "w3", swing, weight("w3", swing), dense=False)

    # Sofa and table envelopes at the second weight.
    sofa = c["sofa"]
    sx, sy, seat, back = sofa["x"], sofa["y"], sofa["seat_z"], sofa["back_z"]
    inner_y = sy[1] - SOFA_BACK_DEPTH
    rs = weight("w2", [(0.0, sy[1], 0.0)])
    fl = lift(rs)
    ends = [[(x, sy[0], fl), (x, sy[0], seat), (x, inner_y, seat), (x, inner_y, back), (x, sy[1], back),
             (x, sy[1], fl)] for x in sx]
    for i, end in enumerate(ends):
        put("furniture", f"sofa/end{i}", "w2", end, rs)
    for name, y, z in (("seat", sy[0], seat), ("back", inner_y, back), ("rear", sy[1], back)):
        put("furniture", f"sofa/{name}", "w2", [(sx[0], y, z), (sx[1], y, z)], rs)
    table = c["table"]
    top_t = rounded_rect(table["center_xy"], table["size_xy"], table["corner_radius"], table["top_z"])
    put("furniture", "table/top", "w2", top_t, weight("w2", top_t), closed=True)

    # The one dimension, in the plane of the front under the stone. Its right end lies on the
    # stone cheek, which serves as the extension line; the free end gets a short one.
    r = dimension(put, weight, "main", (x0, y0, DIM_Z), (x1, y0, DIM_Z), TEXT_H, "w1",
                  centre_x=label_x, reveal=lambda p: reveal_value(pen_time_at_x(spec, p[0]) + LABEL_DELAY),
                  trail=trail)
    trail("dimensions", "main/ext-free-end", "w3", [(x0, y0, under), (x0, y0, DIM_Z - EXTEND)], r)

    # Axes of the facade grid up the far wall, a long dash at the floor line. The floor already
    # shows them as cut joints of unit 05, which may lay its site objects along them.
    wall_y = room["y"][1]
    axis_top = c["soffit_z"] - AXIS_GAP
    for x in spec["panes"]["edges"]:
        if room["x"][0] < x < room["x"][1]:
            path = [(x, wall_y, 0.0), (x, wall_y, axis_top)]
            put("axes", f"axis/{x:+.2f}", "w3", path, weight("w3", path, lying=True), lying=True,
                pattern=AXIS, anchor=0.0)

    # Light of the niche: the cove itself hides behind the soffit edge, so the line sits on the
    # far wall in the strip seen under the soffit, where the real light lands in finish.
    z = c["soffit_z"] + NICHE_RISE
    path = [(room["x"][0] + 0.1, wall_y, z), (room["x"][1] - 0.1, wall_y, z)]
    put("services", "light-line", "w3", path, weight("w3", path, lying=True), lying=True,
        pattern=HIDDEN, anchor=-room["x"][0] - 0.1)
    return groups


def dimension(put, weight, name, a, b, height, tick_tier, centre_x=None, label_tier="w1", reveal=None,
              trail=None):
    """Dimension line a-b with 45° ticks and its value in millimetres, computed from a and b.

    Ticks, line and digits get their own pens; digit strokes are TEXT_STROKE of their height.
    Digits stand upright in the plane of the line, centred at centre_x or mid-way; with
    `reveal`, each digit point gets the attribute value at which it appears; with `trail`, the
    line and ticks are put through it to follow the pen. Returns the pen of the line."""
    right, up = (1.0, 0.0, 0.0), (0.0, 0.0, 1.0)
    along = _unit(_sub(b, a))
    line = [_sub(a, _mul(along, EXTEND)), _add(b, _mul(along, EXTEND))]
    r = weight("w3", line)
    draw = trail or put
    draw("dimensions", f"{name}/line", "w3", line, r)
    slash = _unit(_add(along, up))
    ticks = [[_sub(p, _mul(slash, TICK / 2)), _add(p, _mul(slash, TICK / 2))] for p in (a, b)]
    r_tick = weight(tick_tier, *ticks)
    for i, tick in enumerate(ticks):
        draw("dimensions", f"{name}/tick{i}", tick_tier, tick, r_tick)
    value = "%d" % round(_dist(a, b) * 1000)
    mid = _mul(_add(a, b), 0.5)
    if centre_x is not None:
        mid = (centre_x, mid[1], mid[2])
    strokes = text(value, _add(mid, _mul(up, LABEL_GAP)), right, up, height)
    r_text = max(0.5 * TEXT_STROKE * height, weight(label_tier, *[p for p, _ in strokes]))
    for j, (points, closed) in enumerate(strokes):
        put("labels", f"{name}/0:{value}/{j:02d}", label_tier, points, r_text, closed=closed,
            reveal=[reveal(p) for p in points] if reveal else None)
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


def _clean(tagged, closed):
    out = []
    for p, v in tagged:
        if not out or _dist(p, out[-1][0]) > 1e-9:
            out.append((p, v))
    if closed and len(out) > 2 and _dist(out[0][0], out[-1][0]) < 1e-9:
        out.pop()
    return out


def _split(tagged):
    """Break an open polyline where a mitre would spike."""
    points = [p for p, _ in tagged]
    parts, current = [], [tagged[0]]
    for i in range(1, len(points) - 1):
        current.append(tagged[i])
        t_in = _unit(_sub(points[i], points[i - 1]))
        t_out = _unit(_sub(points[i + 1], points[i]))
        if _dot(t_in, t_out) < MITRE_LIMIT:
            parts.append(current)
            current = [tagged[i]]
    current.append(tagged[-1])
    return parts + [current]


def tube(points, radius, closed=False, sides=SIDES, values=None):
    """Mitred prism around a planar polyline: (verts, faces), caps on open ends.

    With per-point `values`, returns (verts, faces, per-vertex values taken from each ring)."""
    tagged = _clean(list(zip(points, values if values is not None else [0.0] * len(points))), closed)
    pieces = [tagged] if closed else _split(tagged)
    verts, faces, out = [], [], []
    for piece in pieces:
        n = len(piece)
        if n < 2:
            continue
        pts = [p for p, _ in piece]
        normal = plane_normal(pts + pts[:1] if closed else pts)
        count = n if closed else n - 1
        tangents = [_unit(_sub(pts[(i + 1) % n], pts[i])) for i in range(count)]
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
                verts.append(_add(pts[i], o))
                out.append(piece[i][1])
        for i in range(count):
            a, b = base + i * sides, base + ((i + 1) % n) * sides
            for k in range(sides):
                k1 = (k + 1) % sides
                faces.append((a + k, a + k1, b + k1, b + k))
        if not closed:
            faces.append(tuple(base + k for k in reversed(range(sides))))
            last = base + (n - 1) * sides
            faces.append(tuple(last + k for k in range(sides)))
    return (verts, faces, out) if values is not None else (verts, faces)


def mesh_arrays(lines):
    """Concatenate tubes: verts, faces, tier and stable line id per face, reveal per vertex or None."""
    verts, faces, tiers, ids, reveal = [], [], [], [], []
    revealing = any("reveal" in line for line in lines)
    for line in lines:
        values = line.get("reveal", [STATIC_REVEAL] * len(line["points"]))
        v, f, r = tube(line["points"], line["radius"], line["closed"], values=values)
        base = len(verts)
        verts.extend(v)
        reveal.extend(r)
        faces.extend(tuple(base + i for i in face) for face in f)
        tiers.extend([TIER_ID[line["tier"]]] * len(f))
        ids.extend([zlib.crc32(line["base"].encode()) & 0x7FFFFFFF] * len(f))
    return verts, faces, tiers, ids, (reveal if revealing else None)
