"""10 · Spatial drawing for the drawing stage: one gesture.

A barely visible point appears on the floor at the back foot of the stone end of the island.
From there one pen draws the island in a single walk: the foot line comes toward the glass,
the stone end rises, the countertop edge runs around and closes at the corner where the end
meets the front edge (the main junction). Then one dimension develops beside that corner, the
height of the countertop surface over the floor, computed in millimetres from the geometry
(920 for spec.continuity).

The walk is planned in pure Python. The island is a graph of connected segments; the walk is
an Euler trail (no edge drawn twice) from a floor node to the main junction, its start chosen by
visibility through the camera of core.contract and its loop direction by how much of the pen
the 16:9 frame and the 390x844 cover crop of the player see. The pen moves along the walk
parameterised by arc length: a steady pace in screen pixels while visible, fast while a post or
the shell pane hides it, continuous speed throughout and a smooth stop at the main junction.

Lines and digits are Blender curves in metres: bevelled poly splines, no meshes, no fonts, no
screen overlays. The pen is the bevel end factor of the walk's spline, mapped to spline length
and keyed on every source frame, so forward, backward and repeated frames show the same picture.
The sofa, the table, the grid axes and the niche light line stay as quiet static context.
Nothing is created outside the drawing stage: not in home, at the hold on 288 or after it.
"""
import importlib.util
import json
import math
import os
import sys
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
# Hero ornament and hold of the player crop when the spec has no continuity (round-1 base).
HERO_FALLBACK = (3.40, 2.38, 1.34)

# The island as unit 06 builds it in finish: a stone top and a stone end on +x, every stone
# edge with a 4 mm arris. The walk rounds its corners with the same radius, so a corner of the
# drawing lies on the rounded corner of the future slab and the bevel keeps its width in a turn.
ARRIS = 0.004
FILLET_STEPS = 4
SOFA_BACK_DEPTH = 0.26  # assumption: no task fixes the depth of the back

# Unit 02's post section, what hides the pen: (half width, y from, y to) of the cap, the core
# through the glass, the inner stop and the tube, from the street face to the back.
POST_SECTION = ((0.0425, -0.070, -0.0204), (0.0325, -0.018, 0.0204), (0.0425, 0.0204, 0.0304),
                (0.0325, 0.0304, 0.140))

# Three weights. Pen: on-screen width in pixels in a 1920 px wide frame. Ink: radiance after
# the exposure of the pass.
REF_WIDTH, REF_HEIGHT = 1920, 1080
TIER_PX = {"w1": 3.2, "w2": 2.0, "w3": 1.5}
INK_WEIGHT = {"w1": 1.0, "w2": 0.45, "w3": 0.25}
GROUP_INK = {"gesture": "w1", "value": "w1", "ticks": "w2", "dimension": "w3",
             "furniture": "w2", "axes": "w3", "services": "w3"}
GROUP_PEN = {"gesture": "w1", "value": "w1", "ticks": "w1", "dimension": "w3",
             "furniture": "w2", "axes": "w3", "services": "w3"}
GROUPS = tuple(GROUP_INK)
OFFSET = (0.003, 0.006)  # centreline distance from a visible plane
CLEARANCE = 0.0015  # surface gap kept by a tube lying on a plane
R_MIN = 0.0015
R_LYING = OFFSET[1] - CLEARANCE
BEVEL_RESOLUTION = 1  # round profile of the bevel, as the pilot's lines

# Line types in metres along the line: on, off, on, off...
AXIS = (0.50, 0.09, 0.09, 0.09)  # dash-dot
HIDDEN = (0.16, 0.06)  # dashed
AXIS_GAP = 0.10  # axes stop under the soffit
NICHE_RISE = 0.04  # light line on the far wall inside the strip seen under the soffit

# The walk. Its end is the corner where the stone end meets the front edge of the countertop.
T_CLOSE = 110.0  # source frame at which the countertop edge closes at the main junction
START_MARGIN = 4.0  # px a start point keeps from a post or a pane edge when it appears
STEP = 0.125  # frames per integration step; integer frames lie on the grid
TAU = 1.5  # frames, two-stage inertia of the pen: speed and acceleration stay continuous
HIDDEN_SPEED = 0.45  # metres per frame while a post or the shell pane hides the pen
MAX_SPEED = 0.60  # metres per frame on edges that run into depth
HIDE_BAND = 12.0  # px of cover before the pen speeds up
LOOK_AHEAD = 5.0  # frames: the pen slows before a corner or a coming into view it will reach
STOP_FRAMES = 8.0  # the smooth stop at the main junction
PACE_RANGE = (5.0, 600.0)  # px per frame searched for the visible pace
FALLBACK_START = 73.0  # start frame when core.contract cannot be loaded
# The one dimension develops as the walk closes: its lines from three frames before the pen comes
# to rest (it has covered 99 % by then), the value written by two frames after (112), so the
# 390x844 crop shows the whole dimension for 20 frames and 16:9 for 44.
DIM_DELAY = (-3.0, 0.5)
VALUE_DELAY = (-1.5, 2.0)
# Dimension line left of the stone end, under the countertop overhang in the plane of the front:
# a dark ground under the stone, and clear of the sofa, whose left end in perspective covers the
# strip right of the stone end on 110-118.
DIM_OFFSET = -0.14
EXT_GAP = 0.02  # extension lines start this far from the object
EXTEND = 0.04  # extension lines pass the dimension line by this much
OVERSHOOT = 0.02  # the dimension line passes its upper tick
TICK = 0.06
LABEL_GAP = 0.025  # value left of its vertical line, reading upward (GOST 2.307)
TEXT_H = 0.09  # digit height: 32 px at 1920 near the stone end
TEXT_STROKE = 0.10  # stroke width over digit height, GOST 2.304 type B

# Player crop for phones (unit 11, round 4, cropPositionAt and fitFrame): 16:9 cover in a
# 390x844 viewport, object-position x from 43 % at frame 1 to the ornament at the hold.
PHONE = (390, 844)
CROP_START = 0.43

INK = (1.0, 0.86, 0.69)  # warm white emission, scene linear
INK_ALBEDO = (0.80, 0.72, 0.60)
INK_STRENGTH = 5.5  # start balance: about 1.0 after the round-1 drawing exposure -2.45
EXPOSURE_REF = -2.45  # exposure of the round-1 pilot, used when ctx brings none


def continuity(spec):
    """spec.continuity where present, the round-2 numbers otherwise."""
    merged = dict(CONTINUITY)
    merged.update(spec.get("continuity") or {})
    return merged


def ctx_value(ctx, key, default=None):
    """ctx[key] for a mapping, ctx.key for an object, default when neither has it."""
    try:
        return ctx[key]
    except (KeyError, TypeError, IndexError):
        return getattr(ctx, key, default)


def ink_strength(weight, exposure=EXPOSURE_REF):
    """Emission that lands near INK_WEIGHT[weight] after the exposure of the pass."""
    return INK_STRENGTH * 2.0 ** (EXPOSURE_REF - exposure) * INK_WEIGHT[weight]


def smoothstep(t):
    t = min(1.0, max(0.0, t))
    return t * t * (3.0 - 2.0 * t)


def smootherstep(t):
    """0 to 1 with zero speed and zero acceleration at both ends."""
    t = min(1.0, max(0.0, t))
    return t * t * t * (t * (6.0 * t - 15.0) + 10.0)


# ---------------------------------------------------------------- build

def build(ctx):
    """Create the drawing for the drawing stage only. Returns the created objects."""
    if ctx_value(ctx, "stage") != STAGE:
        return []
    bpy, spec, collection = (ctx_value(ctx, k) for k in ("bpy", "spec", "collection"))
    if bpy is None or spec is None or collection is None:
        return []  # nothing to build into: create nothing rather than half a drawing
    exposure = ctx_value(ctx, "exposure")
    exposure = EXPOSURE_REF if exposure is None else exposure
    materials = {weight: ink_material(bpy, weight, exposure) for weight in TIER_PX}
    objects = []
    for group, part in plan(spec)["groups"].items():
        if part["splines"]:
            objects.append(curve_object(bpy, collection, group, part, materials[GROUP_INK[group]]))
    return objects


def curve_object(bpy, collection, group, part, material):
    """One bevelled poly-spline curve in metres; a keyed group draws by its bevel end factor."""
    data = bpy.data.curves.new(PREFIX + group, "CURVE")
    data.dimensions = "3D"
    data.bevel_depth = part["bevel"]
    data.bevel_resolution = BEVEL_RESOLUTION
    data.use_fill_caps = True
    data.materials.append(material)
    for line in part["splines"]:
        spline = data.splines.new("POLY")
        spline.points.add(len(line["points"]) - 1)
        spline.points.foreach_set("co", [c for p in line["points"] for c in (p[0], p[1], p[2], 1.0)])
        spline.points.foreach_set("radius", [r / part["bevel"] for r in line["radii"]])
        spline.use_cyclic_u = bool(line.get("closed"))
    obj = bpy.data.objects.new(PREFIX + "drawing_" + group, data)
    obj["10_group"] = group
    obj["10_weight"] = GROUP_INK[group]
    obj["10_splines"] = [stable_id(line["key"]) for line in part["splines"]]  # spline order -> stable id
    # A drawing aid: seen by the camera and through glass, but casts and bounces nothing.
    for flag in ("visible_diffuse", "visible_glossy", "visible_shadow", "visible_volume_scatter"):
        if hasattr(obj, flag):
            setattr(obj, flag, False)
    collection.objects.link(obj)
    if part["keys"]:
        # The factor runs along each spline's length; a key on every source frame makes the
        # picture a pure function of the frame. Hidden in render until anything is drawn.
        data.bevel_factor_mapping_end = "SPLINE"
        for frame, value in part["keys"]:
            data.bevel_factor_end = value
            data.keyframe_insert(data_path="bevel_factor_end", frame=frame)
            obj.hide_render = value <= 0.0
            obj.keyframe_insert(data_path="hide_render", frame=frame)
    return obj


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
    links.new(add.outputs[0], out.inputs["Surface"])  # the pen is geometry: no transparency gate
    for node, location in ((out, (320, 0)), (add, (120, 0)), (diffuse, (-120, 140)), (glow, (-120, -60))):
        node.location = location
    try:
        mat.cycles.emission_sampling = "NONE"  # thin strips are not light sources
    except (AttributeError, TypeError):
        pass


# ---------------------------------------------------------------- vectors

def _add(a, b):
    return (a[0] + b[0], a[1] + b[1], a[2] + b[2])


def _sub(a, b):
    return (a[0] - b[0], a[1] - b[1], a[2] - b[2])


def _mul(a, s):
    return (a[0] * s, a[1] * s, a[2] * s)


def _dot(a, b):
    return a[0] * b[0] + a[1] * b[1] + a[2] * b[2]


def _unit(a):
    return _mul(a, 1.0 / math.sqrt(_dot(a, a)))


def _dist(a, b):
    return math.sqrt(_dot(_sub(a, b), _sub(a, b)))


# ---------------------------------------------------------------- camera

def contract_module():
    """core.contract as the caller loaded it (proof.py, tests), else from this repository."""
    mod = sys.modules.get("contract")
    if mod is not None and all(hasattr(mod, k) for k in ("pose", "spans", "SPEC")):
        return mod
    here = globals().get("__file__")
    if not here:
        return None
    path = os.path.join(os.path.dirname(os.path.abspath(here)), os.pardir, os.pardir, "core", "contract.py")
    if not os.path.isfile(path):
        return None
    try:
        loader = importlib.util.spec_from_file_location("unit10_contract", path)
        mod = importlib.util.module_from_spec(loader)
        loader.loader.exec_module(mod)
    except Exception:  # an unreadable contract leaves the camera-free timing
        return None
    return mod


class View:
    """The camera of core.contract: projection at 1920x1080, posts, the drawing pane, the phone crop."""

    def __init__(self, spec, contract):
        self.spec, self.contract = spec, contract
        cam = spec["camera"]
        self.k = cam["lens"] / cam["sensor"]
        self.aspect = REF_WIDTH / REF_HEIGHT
        self._bands, self._panes, self._end = {}, {}, None

    def project(self, f, p):
        """(u, v, depth): image fractions from the top left, depth along the view axis."""
        x, y, z, shift = self.contract.pose(f)
        d = p[1] - y
        if d <= 1e-9:
            return None
        s = self.k / d
        return 0.5 - shift + (p[0] - x) * s, 0.5 - (p[2] - z) * s * self.aspect, d

    def bands(self, f):
        if f not in self._bands:
            out = []
            for edge in self.spec["panes"]["edges"]:
                us = [self.project(f, (edge + side * half, y, 1.0))[0]
                      for half, y0, y1 in POST_SECTION for y in (y0, y1) for side in (-1, 1)]
                out.append((min(us), max(us)))
            self._bands[f] = tuple(out)
        return self._bands[f]

    def pane(self, f, state=STAGE):
        key = (f, state)
        if key not in self._panes:
            self._panes[key] = self.contract.spans(f).get(state)
        return self._panes[key]

    def margin(self, f, p, state=STAGE):
        """Signed distance in px at 1920 to the edge of what the camera shows of `state`:
        positive inside the pane and the frame and clear of every post."""
        uvd = self.project(f, p)
        span = self.pane(f, state)
        if uvd is None or span is None:
            return -math.inf
        u, v, _ = uvd
        m = min(u - span[0], span[1] - u, u, 1.0 - u) * REF_WIDTH
        m = min(m, v * REF_HEIGHT, (1.0 - v) * REF_HEIGHT)
        for lo, hi in self.bands(f):
            if lo <= u <= hi:
                m = min(m, -min(u - lo, hi - u) * REF_WIDTH)
            elif m > 0:
                m = min(m, (lo - u if u < lo else u - hi) * REF_WIDTH)
        return m

    def visible(self, f, p, state=STAGE):
        return self.margin(f, p, state) >= 0.0

    def crop(self, f, viewport=PHONE):
        """Image-width fractions shown by a 16:9 cover crop in `viewport` (unit 11's player)."""
        w, h = viewport
        fh = max(w / self.aspect, h)
        fw = fh * self.aspect
        if fw - w < 0.5:
            return 0.0, 1.0
        c = continuity(self.spec)
        hold = c.get("marks", {}).get("hold", self.spec["frames"])
        if self._end is None:
            uvd = self.project(hold, tuple(c.get("hero", {}).get("center", HERO_FALLBACK)))
            self._end = min(1.0, max(0.0, (uvd[0] * fw - w / 2) / (fw - w)))
        p = CROP_START + (self._end - CROP_START) * smootherstep((min(f, hold) - 1) / (hold - 1))
        left = (w - fw) * p
        return -left / fw, (w - left) / fw

    def in_crop(self, f, p, viewport=PHONE):
        uvd = self.project(f, p)
        lo, hi = self.crop(f, viewport)
        return uvd is not None and lo <= uvd[0] <= hi and self.visible(f, p)

    def first_clear(self, p, margin=START_MARGIN, frames=None):
        """First frame (on the integration grid) at which p is shown with `margin` px to spare."""
        last = frames or self.spec["frames"]
        f = 1.0
        while f <= last:
            if self.margin(f, p) >= margin:
                return f
            f += STEP
        return None

    def px_per_metre(self, f, p, direction):
        """Screen pixels at 1920 per metre of travel from p along `direction` (camera held)."""
        a, b = self.project(f, p), self.project(f, _add(p, _mul(direction, 0.01)))
        if a is None or b is None:
            return 0.0
        return math.hypot((b[0] - a[0]) * REF_WIDTH, (b[1] - a[1]) * REF_HEIGHT) / 0.01


# ---------------------------------------------------------------- the island as a graph

def island_graph(spec):
    """Nodes (points on real surfaces) and edges of the island that the walk draws.

    The stone end stands on +x (unit 06): its foot runs along the floor, its front edge rises
    to the countertop, and the countertop edge is a closed loop. The main junction is the
    corner where the stone end meets the front edge of the countertop."""
    isl = continuity(spec)["island"]
    (x0, x1), (y0, y1), top = isl["x"], isl["y"], isl["top_z"]
    floor = spec["room"]["z"][0]
    nodes = {
        "foot-back": (x1, y1, floor), "foot-front": (x1, y0, floor),
        "junction": (x1, y0, top), "top-back-end": (x1, y1, top),
        "top-free-front": (x0, y0, top), "top-free-back": (x0, y1, top),
    }
    edges = [
        ("foot-back", "foot-front", "foot"),  # the island's line on the floor
        ("foot-front", "junction", "rise"),  # the stone end rises to the surface
        ("junction", "top-free-front", "front"),  # the countertop edge, a closed loop
        ("top-free-front", "top-free-back", "free-end"),
        ("top-free-back", "top-back-end", "back"),
        ("top-back-end", "junction", "side"),
    ]
    return nodes, edges, "junction"


def euler_walks(nodes, edges, start, end):
    """Every walk start -> end that draws each edge once after the fewest metres are doubled.

    Route inspection on a small graph: the nodes whose parity is wrong for a walk from start to
    end are paired by shortest paths, those paths are doubled (the returns the walk cannot
    avoid), then every Euler trail of the multigraph is listed. Returns (walks, doubled metres);
    a walk is a list of (from, to, kind)."""
    length = {k: _dist(nodes[a], nodes[b]) for a, b, k in edges}
    degree = {n: 0 for n in nodes}
    for a, b, _ in edges:
        degree[a] += 1
        degree[b] += 1
    odd = {n for n, d in degree.items() if d % 2}
    need = sorted(odd ^ ({start, end} if start != end else set()))
    # shortest paths over the edges (Floyd-Warshall with path recovery)
    names = sorted(nodes)
    dist = {(a, b): (0.0 if a == b else math.inf) for a in names for b in names}
    via = {}
    for a, b, k in edges:
        for p, q in ((a, b), (b, a)):
            if length[k] < dist[(p, q)]:
                dist[(p, q)], via[(p, q)] = length[k], [(p, q, k)]
    for m in names:
        for a in names:
            for b in names:
                if dist[(a, m)] + dist[(m, b)] < dist[(a, b)] - 1e-12:
                    dist[(a, b)] = dist[(a, m)] + dist[(m, b)]
                    via[(a, b)] = via[(a, m)] + via[(m, b)]
    best = (math.inf, [])

    def pair(rest, cost, chosen):
        nonlocal best
        if not rest:
            if cost < best[0] - 1e-12:
                best = (cost, list(chosen))
            return
        a = rest[0]
        for b in rest[1:]:
            if dist[(a, b)] < math.inf:
                pair([n for n in rest[1:] if n != b], cost + dist[(a, b)], chosen + [(a, b)])
    pair(need, 0.0, [])
    if best[0] == math.inf and need:
        return [], math.inf
    multi = [(a, b, k) for a, b, k in edges]
    for a, b in best[1]:
        multi += [(p, q, k) for p, q, k in via[(a, b)]]
    walks, seen = [], set()

    def step(at, used, walk):
        if len(walk) == len(multi):
            key = tuple((p, q) for p, q, _ in walk)
            if at == end and key not in seen:
                seen.add(key)
                walks.append(list(walk))
            return
        for i, (a, b, k) in enumerate(multi):
            if i in used or at not in (a, b):
                continue
            nxt = b if at == a else a
            step(nxt, used | {i}, walk + [(at, nxt, k)])
    step(start, frozenset(), [])
    return walks, best[0]


def lift(radius):
    """Centreline offset of a tube lying on a visible plane."""
    return min(OFFSET[1], max(OFFSET[0], radius + CLEARANCE))


def pen_radius(spec, tier, p, lying=False):
    """Tube radius that gives the tier's pixel width at the depth of p (camera of the spec)."""
    cam = spec["camera"]
    focal = REF_WIDTH * cam["lens"] / cam["sensor"]
    radius = max(R_MIN, 0.5 * TIER_PX[tier] * (p[1] - cam["y"]) / focal)
    return min(radius, R_LYING) if lying else radius


def fillet(a, b, c, radius, steps=FILLET_STEPS):
    """Points of the arc of `radius` that rounds the corner b between a-b and b-c."""
    d1, d2 = _unit(_sub(b, a)), _unit(_sub(c, b))
    cos = max(-1.0, min(1.0, _dot(d1, d2)))
    turn = math.acos(cos)
    if turn < 1e-6 or turn > math.radians(170):
        return [b]
    t = min(radius * math.tan(turn / 2), 0.45 * _dist(a, b), 0.45 * _dist(b, c))
    r = t / math.tan(turn / 2)
    p1 = _sub(b, _mul(d1, t))
    inward = _unit(_sub(d2, _mul(d1, cos)))
    centre = _add(p1, _mul(inward, r))
    spoke = _sub(p1, centre)
    return [_add(centre, _add(_mul(spoke, math.cos(turn * i / steps)), _mul(d1, r * math.sin(turn * i / steps))))
            for i in range(steps + 1)]


def walk_route(spec, nodes, walk):
    """Polyline in metres of a walk: floor nodes lifted by the pen offset, corners rounded with
    the arris radius, one pen radius per point for a constant width on screen."""
    floor = spec["room"]["z"][0]
    names = [walk[0][0]] + [q for _, q, _ in walk]
    tier = GROUP_PEN["gesture"]
    r_floor = pen_radius(spec, tier, nodes[names[0]], lying=True)
    pts = [(p[0], p[1], floor + lift(r_floor)) if p[2] <= floor + 1e-9 else p for p in (nodes[n] for n in names)]
    points = [pts[0]]
    for a, b, c in zip(pts, pts[1:], pts[2:]):
        points += fillet(a, b, c, ARRIS)
    points.append(pts[-1])
    lying = [p[2] <= floor + OFFSET[1] + 1e-9 for p in points]
    radii = [pen_radius(spec, tier, p, lying=f) for p, f in zip(points, lying)]
    cum = [0.0]
    for a, b in zip(points, points[1:]):
        cum.append(cum[-1] + _dist(a, b))
    corners, s = [0.0], 0.0
    for p, q, _ in walk:
        s += _dist(nodes[p], nodes[q])
        corners.append(s)
    scale = cum[-1] / corners[-1]  # fillets shorten the walk by a few millimetres
    return {"names": names, "points": points, "radii": radii, "lying": lying, "cum": cum,
            "length": cum[-1], "corners": [c * scale for c in corners], "walk": walk}


def route_at(route, s):
    """Point and unit tangent at arc length s along the route."""
    cum, pts = route["cum"], route["points"]
    s = min(max(s, 0.0), cum[-1])
    lo, hi = 0, len(cum) - 1
    while hi - lo > 1:
        mid = (lo + hi) // 2
        if cum[mid] <= s:
            lo = mid
        else:
            hi = mid
    a, b = pts[lo], pts[hi]
    seg = cum[hi] - cum[lo]
    t = 0.0 if seg <= 0 else (s - cum[lo]) / seg
    return _add(a, _mul(_sub(b, a), t)), _unit(_sub(b, a)) if seg > 0 else (1.0, 0.0, 0.0)


# ---------------------------------------------------------------- the pen in time

def _quintic(s0, v0, a0, s1, duration):
    """Position over [0, duration] from (s0, v0, a0) to (s1, 0, 0): the smooth stop."""
    d = s1 - s0

    def at(t):
        x = min(1.0, max(0.0, t / duration))
        h10 = x - 6 * x ** 3 + 8 * x ** 4 - 3 * x ** 5
        h20 = 0.5 * x * x - 1.5 * x ** 3 + 1.5 * x ** 4 - 0.5 * x ** 5
        h01 = 10 * x ** 3 - 15 * x ** 4 + 6 * x ** 5
        return s0 + v0 * duration * h10 + a0 * duration * duration * h20 + d * h01
    return at


def allowed_speed(view, route, f, s, pace):
    """Speed the pen may have at arc length s on frame f: `pace` px per frame on screen while
    shown (capped at MAX_SPEED metres per frame), HIDDEN_SPEED once covered by HIDE_BAND px."""
    p, tangent = route_at(route, s)
    cover = smoothstep(-view.margin(f, p) / HIDE_BAND)
    shown = min(MAX_SPEED, pace / max(view.px_per_metre(f, p, tangent), 1e-6))
    return shown + (HIDDEN_SPEED - shown) * cover


def pen_run(view, route, t0, pace):
    """Integrate the pen from t0 at `pace` px per frame. Returns samples [(frame, s)] on the
    STEP grid up to the end of the smooth stop at the main junction.

    The target speed is the lowest speed allowed (allowed_speed) over the stretch the pen
    covers in the next LOOK_AHEAD frames, so it slows before a corner that turns toward the
    camera and before it comes out from behind a post, and speeds up only where everything
    ahead stays covered. Two first-order stages of inertia (TAU) follow the target, so speed
    and acceleration are continuous along the length. When the rest of the walk fits into a
    stop of STOP_FRAMES at the present speed, a quintic brings the pen to rest on the junction
    with zero speed and zero acceleration."""
    total = route["length"]
    f, s, v, w = t0, 0.0, 0.0, 0.0
    out = [(f, s)]
    alpha = 1.0 - math.exp(-STEP / TAU)
    for _ in range(int(400 / STEP)):
        reach = max(v, 0.05) * LOOK_AHEAD
        target = min(allowed_speed(view, route, f + k * LOOK_AHEAD / 4, s + k * reach / 4, pace) for k in range(5))
        if total - s <= 0.5 * v * STOP_FRAMES and v > 0.0:
            # A pen still gathering speed enters the stop without it: the stop only slows down.
            stop = _quintic(s, v, min(0.0, (w - v) / TAU), total, STOP_FRAMES)
            n = int(round(STOP_FRAMES / STEP))
            out += [(f + i * STEP, stop(i * STEP)) for i in range(1, n + 1)]
            return out
        w += (target - w) * alpha
        v += (w - v) * alpha
        s = min(s + v * STEP, total)
        f += STEP
        out.append((f, s))
    return out


def _settle(samples, total):
    """The last sample lands exactly on the junction, so the factor reaches exactly 1."""
    return samples[:-1] + [(samples[-1][0], total)] if abs(samples[-1][1] - total) < 1e-9 else samples


def solve_pace(view, route, t0, t_close=T_CLOSE):
    """Visible pace (px per frame) that brings the pen to rest on the junction at t_close."""
    lo, hi = PACE_RANGE
    if pen_run(view, route, t0, hi)[-1][0] > t_close:
        return hi
    if pen_run(view, route, t0, lo)[-1][0] <= t_close:
        return lo
    for _ in range(32):
        mid = 0.5 * (lo + hi)
        if pen_run(view, route, t0, mid)[-1][0] > t_close:
            lo = mid
        else:
            hi = mid
        if hi - lo < 1e-3:
            break
    return hi


def camera_free_run(route, t0, t_close=T_CLOSE):
    """Without core.contract: smootherstep in time from t0 to t_close, the same smooth stop."""
    n = int(round((t_close - t0) / STEP))
    return [(t0 + i * STEP, route["length"] * smootherstep(i / n)) for i in range(n + 1)]


def progress(samples, frame):
    """Arc length drawn at `frame` from the run samples (constant before and after)."""
    if frame <= samples[0][0]:
        return 0.0
    if frame >= samples[-1][0]:
        return samples[-1][1]
    i = int((frame - samples[0][0]) / STEP)
    (fa, sa), (fb, sb) = samples[i], samples[min(i + 1, len(samples) - 1)]
    return sa if fb == fa else sa + (sb - sa) * (frame - fa) / (fb - fa)


def run_metrics(view, route, samples):
    """How much of its run the viewer sees: share of samples with the pen tip shown in 16:9 and
    in the phone crop, fastest shown tip in px per frame against the scene."""
    shown = phone = 0
    peak = 0.0
    for (fa, sa), (fb, sb) in zip(samples, samples[1:]):
        p, _ = route_at(route, sb)
        if view.visible(fb, p):
            shown += 1
            q, _ = route_at(route, sa)
            a, b = view.project(fb, q), view.project(fb, p)
            peak = max(peak, math.hypot((b[0] - a[0]) * REF_WIDTH, (b[1] - a[1]) * REF_HEIGHT) / (fb - fa))
            phone += view.in_crop(fb, p)
    n = max(1, len(samples) - 1)
    return {"shown": shown / n, "phone": phone / n, "peak_px": peak}


def choose_walk(spec, view):
    """Candidates: every floor node as a start, every walk with the fewest doubled metres to the
    main junction. A start needs to be clearly shown before the walk can close; among the walks
    the fewest doubled metres win, then the largest share of the pen seen in 16:9 plus the phone
    crop, then the slowest shown pen."""
    nodes, edges, end = island_graph(spec)
    floor = spec["room"]["z"][0]
    table = []
    for start in sorted(n for n, p in nodes.items() if p[2] <= floor + 1e-9):
        walks, doubled = euler_walks(nodes, edges, start, end)
        for walk in walks:
            route = walk_route(spec, nodes, walk)
            row = {"start": start, "walk": [k for _, _, k in walk], "doubled": doubled, "route": route}
            if view is None:
                row.update(t0=FALLBACK_START, pace=None, samples=camera_free_run(route, FALLBACK_START),
                           shown=None, phone=None, peak_px=None)
            else:
                t0 = view.first_clear(route["points"][0], frames=T_CLOSE - STOP_FRAMES)
                if t0 is None:
                    continue
                pace = solve_pace(view, route, t0)
                samples = _settle(pen_run(view, route, t0, pace), route["length"])
                if samples[-1][1] < route["length"]:  # never reached the junction: time it without the camera
                    samples = camera_free_run(route, t0)
                row.update(t0=t0, pace=pace, samples=samples, **run_metrics(view, route, samples))
            table.append(row)
    if not table:
        raise ValueError("no walk of the island can start on a visible floor point")

    def rank(row):
        late = max(0.0, row["samples"][-1][0] - T_CLOSE)
        seen = 0.0 if row["shown"] is None else row["shown"] + row["phone"]
        return (round(row["doubled"], 6), round(late, 3), -round(seen, 6), row["peak_px"] or 0.0, row["walk"])
    table.sort(key=rank)
    return table[0], table


# ---------------------------------------------------------------- plan

_PLANS = {}


def plan(spec):
    """Deterministic plan (cached per spec): the chosen walk, its run and every group of curves."""
    key = json.dumps(spec, sort_keys=True, default=str)
    if key not in _PLANS:
        contract = contract_module()
        view = View(spec, contract) if contract is not None else None
        _PLANS[key] = _plan(spec, view)
    return _PLANS[key]


def _plan(spec, view):
    try:
        best, table = choose_walk(spec, view)
    except ValueError:  # the camera never shows a floor node in time: the walk keeps its timing without it
        best, table = choose_walk(spec, None)
        view = None
    route, samples = best["route"], best["samples"]
    groups = {g: {"splines": [], "keys": None} for g in GROUPS}
    closed = samples[-1][0]
    first, last = int(math.floor(samples[0][0])), int(math.ceil(closed)) + 1
    gesture_keys = [(f, min(1.0, progress(samples, f) / route["length"])) for f in range(first, last + 1)]
    groups["gesture"].update(splines=[{"key": "island/walk", "points": route["points"], "radii": route["radii"],
                                       "lying": route["lying"]}], keys=gesture_keys)
    dimension(spec, groups, closed)
    context(spec, groups)
    for part in groups.values():
        radii = [r for line in part["splines"] for r in line["radii"]]
        part["bevel"] = max(radii) if radii else 0.0
    return {"groups": groups, "route": route, "samples": samples, "choice": best, "table": table,
            "closed": closed, "camera": view is not None}


def eased_keys(f0, f1):
    """Factor 0 -> 1 between source frames f0 and f1 (smootherstep), a key on every frame."""
    return [(f, smootherstep((f - f0) / (f1 - f0))) for f in range(int(math.floor(f0)) - 1, int(math.ceil(f1)) + 2)]


def dimension(spec, groups, closed):
    """The one dimension: the height of the countertop surface over the floor, measured on the
    rise the pen has just drawn, in the plane of the front, under the overhang left of the end."""
    nodes, edges, _ = island_graph(spec)
    rise = next((a, b) for a, b, k in edges if k == "rise")
    foot, top_p = nodes[rise[0]], nodes[rise[1]]
    value = "%d" % round(_dist(foot, top_p) * 1000)
    x1, y0 = top_p[0], top_p[1]
    floor, top = foot[2], top_p[2]
    xl = x1 + DIM_OFFSET
    r3 = pen_radius(spec, GROUP_PEN["dimension"], top_p)
    low = floor + lift(min(r3, R_LYING))
    side = 1.0 if xl > x1 else -1.0
    # On the floor an extension line from the foot of the rise; at the top the drawn front edge of
    # the countertop is the extension line, so none is added over it.
    lines = [
        ("dim/ext-floor", [(x1 + side * EXT_GAP, y0, low), (xl + side * EXTEND, y0, low)], True),
        ("dim/line", [(xl, y0, top + OVERSHOOT), (xl, y0, low)], False),
    ]
    for key, pts, lying in lines:
        radius = min(r3, R_LYING) if lying else r3
        groups["dimension"]["splines"].append({"key": key, "points": pts, "radii": [radius] * 2, "lying": [lying] * 2})
    slash = _unit((1.0, 0.0, 1.0))
    r_tick = pen_radius(spec, GROUP_PEN["ticks"], top_p)
    foot_tick = (xl, y0, floor + r_tick + CLEARANCE)  # rises from the floor line, clear of the floor
    half = _mul(slash, TICK / 2)
    ticks = [("dim/tick-top", [_sub((xl, y0, top), half), _add((xl, y0, top), half)]),
             ("dim/tick-floor", [foot_tick, _add(foot_tick, half)])]  # half a tick: above the floor
    for key, pts in ticks:
        groups["ticks"]["splines"].append({"key": key, "points": pts, "radii": [r_tick] * 2, "lying": [False] * 2})
    keys = eased_keys(closed + DIM_DELAY[0], closed + DIM_DELAY[1])
    groups["dimension"]["keys"] = groups["ticks"]["keys"] = keys
    # The value reads upward, left of its line (GOST 2.307 for a vertical dimension line).
    centre = (xl - LABEL_GAP, y0, 0.5 * (floor + top))
    strokes = text(value, centre, (0.0, 0.0, 1.0), (-1.0, 0.0, 0.0), TEXT_H)
    pen_r = max(pen_radius(spec, GROUP_PEN["value"], p) for pts, _ in strokes for p in pts)
    r_text = max(0.5 * TEXT_STROKE * TEXT_H, pen_r)
    chars = [ch for ch in value for _ in GLYPHS[ch]]
    for j, ((pts, closed_glyph), ch) in enumerate(zip(strokes, chars)):
        pts = pts + (pts[:1] if closed_glyph else [])  # a closed glyph returns to its start
        groups["value"]["splines"].append({"key": f"value/{value}/{j:02d}", "char": ch, "points": pts,
                                           "radii": [r_text] * len(pts), "lying": [False] * len(pts)})
    groups["value"]["keys"] = eased_keys(closed + VALUE_DELAY[0], closed + VALUE_DELAY[1])
    groups["value"]["text"] = value


def context(spec, groups):
    """Static quiet context: sofa and table envelopes, grid axes on the far wall, niche light."""
    c, room = continuity(spec), spec["room"]

    def put(group, key, points, lying=False, closed=False, pattern=None, anchor=0.0):
        radius = max(pen_radius(spec, GROUP_PEN[group], p, lying) for p in points)
        if lying:
            points = onto_room(spec, points, lift(radius))
        pieces = dashed(points + points[:1] if closed else points, pattern, anchor) if pattern else [points]
        for i, piece in enumerate(pieces):
            groups[group]["splines"].append({"key": key if len(pieces) == 1 else f"{key}/{i:03d}", "points": piece,
                                             "radii": [radius] * len(piece), "lying": [lying] * len(piece),
                                             "closed": closed and not pattern})

    sofa = c["sofa"]
    sx, sy, seat, back = sofa["x"], sofa["y"], sofa["seat_z"], sofa["back_z"]
    inner_y = sy[1] - SOFA_BACK_DEPTH
    rs = pen_radius(spec, GROUP_PEN["furniture"], (0.0, sy[1], 0.0))
    fl = room["z"][0] + lift(rs)
    for i, x in enumerate(sx):
        put("furniture", f"sofa/end{i}", [(x, sy[0], fl), (x, sy[0], seat), (x, inner_y, seat),
                                          (x, inner_y, back), (x, sy[1], back), (x, sy[1], fl)])
    for name, y, z in (("seat", sy[0], seat), ("back", inner_y, back), ("rear", sy[1], back)):
        put("furniture", f"sofa/{name}", [(sx[0], y, z), (sx[1], y, z)])
    table = c["table"]
    put("furniture", "table/top", rounded_rect(table["center_xy"], table["size_xy"], table["corner_radius"],
                                               table["top_z"]), closed=True)
    wall_y = room["y"][1]
    axis_top = c["soffit_z"] - AXIS_GAP
    for x in spec["panes"]["edges"]:
        if room["x"][0] < x < room["x"][1]:
            put("axes", f"axis/{x:+.2f}", [(x, wall_y, room["z"][0]), (x, wall_y, axis_top)], lying=True,
                pattern=AXIS, anchor=0.0)
    z = c["soffit_z"] + NICHE_RISE
    put("services", "light-line", [(room["x"][0] + 0.1, wall_y, z), (room["x"][1] - 0.1, wall_y, z)],
        lying=True, pattern=HIDDEN, anchor=-room["x"][0] - 0.1)


def drawing(spec):
    """{group: [spline]} of the plan; every spline has key, points in metres and radii."""
    return {g: part["splines"] for g, part in plan(spec)["groups"].items()}


def stable_id(key):
    return zlib.crc32(key.encode()) & 0x7FFFFFFF


# ---------------------------------------------------------------- geometry helpers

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


def pen_position(spec, frame):
    """Where the pen tip is at a source frame: a pure function, the same forward and backward."""
    p = plan(spec)
    return route_at(p["route"], progress(p["samples"], frame))[0]
