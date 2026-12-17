"""Unit 02 - facade and glazing.

A stick-built aluminium facade on the plane y=0: a mullion on every axis of
spec.panes.edges, an insulated glass unit in every bay, EPDM gaskets, sill and
head frames recessed into the slabs with a drained rebate and weep slots, and
an external sill flashing with a drip. The geometry is plain Python data, so it
can be checked without Blender; build(ctx) only turns it into meshes.

Glass geometry follows the glass shader (optics.py traces both, round 5):
"optical" gives every pane one open face on spec.continuity.glass_y, -0.012
and +0.012, with the normal to the street, for a shader that describes a whole
pane per surface (material 07): a ray into the room meets exactly two optical
surfaces. "film" gives every pane a closed 0.4 mm slab on the same plane, for a
shader that describes one air/glass interface (a refracting Principled or Glass
BSDF, as in the pilot palette): every entry is paired with an exit, so nothing
bends, magnifies or traps light, and the 12 mm close-up clip never cuts a pane
on a rendered frame. build(ctx) picks the mode from the glass material.
"section" keeps the closed 8 | 16 | 8 mm panes for checks of the section,
edges, drainage and gaskets.

Metres. X along the facade, Y into the room (street at y<0), Z up. The glass
unit is centred on y=0. The mullion nose, 65 mm wide, crosses that plane, so
the stage boundary from core.contract.screen_x always falls on opaque metal.
The facade is identical in every stage and uses no random numbers.
"""
import math

PREFIX = "02_"
CORE_WIDTH = 0.065   # task 02: opaque core on every axis
CLEAR = 0.0002       # gap between separate parts: no shared or coincident faces
LIP_SEGMENTS = 6     # half circle of a gasket lip, see NOTES.md
EDGE_DESIGNS = {
    # Corner of the cap between the street face and its side: size along both (m), flat rib between
    # groove and corner (m), vertex angles of the quarter turn (deg). Two angles make one flat facet.
    # Round 4: one flat 45 degree facet across the 6 x 6 mm corner of round 3, 8.5 mm wide. It
    # mirrors light that rakes along the facade as a steady band of 2.2-3.6 px at 960 in the
    # crossings, where R6 drew a line of 0.25 px, and stays dark under frontal light and the car;
    # one strip per side instead of 20 (NOTES.md, Round 4).
    "facet": (0.006, 0.001, (0, 90)),
    # Round 5: the same facet with a 2.4 mm edge break where it meets the side face. The break
    # bisects that 135 degree edge (normal 67.5 degrees off the street), so a frontal view
    # mirrors the lit room through the next pane in it: one narrow light line along the post
    # (NOTES.md, Round 5). Fourth value: width of the break (m).
    "facet_break": (0.006, 0.001, (0, 90), 0.0024),
    # Round 3: R6 with even 5 degree strips and 2 degree support strips at both ends. The shading
    # normal turns at one rate across the round, without the weak spots of the wide 12-15 degree
    # strips, and the weakest car highlight is twice as wide, so 8 samples per pixel flicker less
    # (NOTES.md, Round 3). The rib gives up the extra millimetre: street face 61 mm, cap 85 mm.
    "satin": (0.006, 0.001, (0, 2) + tuple(range(5, 86, 5)) + (88, 90)),
    "satin_r2": (0.005, 0.002, (0, 3, 15, 30, 45, 60, 75, 87, 90)),   # round 2, kept for the comparison
    "chamfer": (0.005, 0.002, (0, 90)),                                 # flat 45 degree facet of round 1
}
EDGE_MODES = tuple(EDGE_DESIGNS)
EDGE_DEFAULT = "facet_break"                             # what build(ctx) renders
CAP_EDGE, CAP_RIB, EDGE_ANGLES = EDGE_DESIGNS[EDGE_DEFAULT][:3]
EDGE_BREAK = EDGE_DESIGNS["facet_break"][3]              # width of the round 5 edge break (m)
CAP_GROOVE = 0.005   # 90 degree V groove: two facets, darkened by a double reflection
GASKET_REVEAL = 0.006  # outer gasket beyond the 85 mm cap: >= 2 px at 960 on the near side, and on
                       # both sides in a frontal view; an oblique view hides the far one behind the cap
GLASS_Y = (-0.012, 0.012)  # optical planes when the spec has no continuity.glass_y
GLASS_MODES = ("optical", "film", "section")
FILM = 0.0004        # glass="film": both interfaces of a pane, 0.2 mm either side of its plane
GLASS_FOR = {"panel": "optical", "interface": "film"}    # shader model -> geometry, see glass_model
REFRACTING = ("BSDF_GLASS", "BSDF_REFRACTION")


def section(spec):
    """Section dimensions in metres, derived from the shot spec."""
    floor, ceiling = spec["room"]["z"]
    cont = spec.get("continuity") or {}
    soffit = cont.get("soffit_z", ceiling)           # 05 ceiling at the facade; old spec: room top
    gy = tuple(cont.get("glass_y", GLASS_Y))
    s = {"floor": floor, "ceiling": ceiling, "soffit": soffit, "mirror": floor + soffit, "glass_y": gy}
    s["core"] = CORE_WIDTH / 2
    s["post"] = spec["panes"]["post_width"] / 2
    pane, gasket = 0.008, 0.004                          # IGU 8 | 16 | 8 around the optical planes
    cavity = gy[1] - gy[0] - pane
    if not 0.008 <= cavity <= 0.03:
        raise ValueError("continuity.glass_y leaves a %.1f mm cavity" % (cavity * 1000))
    s.update(pane=pane, cavity=cavity, gasket=gasket, lip=gasket / 2, seal=0.012)
    s["glass_out"] = (gy[0] - pane / 2, gy[0] + pane / 2)
    s["glass_in"] = (gy[1] - pane / 2, gy[1] + pane / 2)
    s["gasket_out"] = (s["glass_out"][0] - CLEAR - gasket, s["glass_out"][0] - CLEAR)
    s["gasket_in"] = (s["glass_in"][1] + CLEAR, s["glass_in"][1] + CLEAR + gasket)
    s["cap_in"] = s["gasket_out"][0] - CLEAR             # inner face of the pressure cap
    s["stop"] = s["gasket_in"][1] + CLEAR                # face of the inner glazing stop
    s["stop_back"] = s["stop"] + 0.010
    s["nose"] = s["cap_in"] + 0.0024                     # isolator gap between nose and cap
    s["cap_face"] = -0.070
    s["back"] = 0.140
    s["glass_edge"] = s["core"] + 0.0015                 # edge clearance to the core
    s["lip_end"] = s["post"] + GASKET_REVEAL             # outer limit of the gasket lips
    s["gasket_span"] = (s["core"] + 0.0005, s["lip_end"] - s["lip"])   # foot, lip centre
    # Vertical section: frames recessed below the floor and above the ceiling.
    s["daylight"] = floor - 0.003
    s["glass_bottom"] = s["daylight"] - 0.022
    s["block"] = (s["glass_bottom"] - CLEAR - 0.005, s["glass_bottom"] - CLEAR)
    s["pocket"] = s["block"][0] - CLEAR
    s["rebate"] = (s["glass_out"][1], s["pocket"] - 0.006)  # drained groove, open to the outside
    s["frame_bottom"] = floor - 0.100
    s["frame_back_top"] = floor - 0.040
    s["sill_cap_face"] = -0.045
    s["sill_cap_bottom"] = s["daylight"] - 0.059
    s["weep"] = {"length": 0.030, "height": 0.006, "end": 0.15, "pitch": 0.60}
    yf = (s["cap_in"] + s["nose"]) / 2
    zb = s["sill_cap_bottom"] - 0.002
    yc, slope = -0.102, 0.10
    zc = zb - slope * (yf - yc)
    s["flashing"] = {"thickness": 0.0015,
                     "line": [(yf, floor - 0.040), (yf, zb), (yc, zc), (yc - 0.0025, zc - 0.0157)]}
    return s


# 2D profiles. A loop is counter-clockwise in its own (p, q) plane.

def _ccw(loop):
    area = sum(x0 * y1 - x1 * y0 for (x0, y0), (x1, y1) in zip(loop, loop[1:] + loop[:1]))
    return list(loop) if area > 0 else list(reversed(loop))


def _chamfer(loop, cuts):
    """Replace corner k by two points cuts[k] metres along its adjacent edges."""
    out = []
    for k, (x, y) in enumerate(loop):
        c = cuts.get(k)
        if not c:
            out.append((x, y))
            continue
        for nx, ny in (loop[k - 1], loop[(k + 1) % len(loop)]):
            d = math.hypot(nx - x, ny - y)
            out.append((x + (nx - x) * c / d, y + (ny - y) * c / d))
    return out


def _rect(p0, p1, q0, q1):
    return [(p0, q0), (p1, q0), (p1, q1), (p0, q1)]


def _mirror(loop, m):
    return _ccw([(y, m - z) for y, z in loop])


def mullion_profile(s):
    """Mullion body in (u, y), u = x - axis: nose through the glass plane, inner stop, tube."""
    c, p = s["core"], s["post"]
    yn, yl, yb, yk = s["nose"], s["stop"], s["stop_back"], s["back"]
    loop = [(c, yn), (c, yl), (p, yl), (p, yb), (c, yb), (c, yk),
            (-c, yk), (-c, yb), (-p, yb), (-p, yl), (-c, yl), (-c, yn)]
    return _chamfer(loop, {0: .001, 2: .001, 3: .001, 5: .003, 6: .003, 8: .001, 9: .001, 11: .001})


def _cap(s, edge=EDGE_DEFAULT):
    """Pressure cap in (u, y): loop and one label per edge, edge k runs from point k to k + 1.

    Across the 85 mm street face: a V groove, a 1 mm rib and a 6 x 6 mm corner
    on each side, then the side face toward the bay. Round 4 corner: one flat
    45 degree facet ("facet"), so the whole strip keeps one normal and mirrors
    one direction along the facade. Round 5 default ("facet_break"): the same
    facet with a 2.4 mm break ("break") where it meets the side face. A corner of
    several strips is a round ("edge", smooth shaded); EDGE_DESIGNS keeps the
    round 4 facet, the R6 round of round 3, the round 2 edge and the chamfer of
    round 1 for the comparisons in NOTES.md.
    """
    if edge not in EDGE_DESIGNS:
        raise ValueError("edge must be one of %s" % (EDGE_MODES,))
    r, rib, angles = EDGE_DESIGNS[edge][:3]
    brk = EDGE_DESIGNS[edge][3] if len(EDGE_DESIGNS[edge]) > 3 else 0.0
    p, f, i, w = s["post"], s["cap_face"], s["cap_in"], CAP_GROOVE
    g1 = p - r - rib
    g0 = g1 - w
    half = [(g0, f), ((g0 + g1) / 2, f + w / 2), (g1, f), (p - r, f)]
    tags = ["groove", "groove", "rib"]
    for a in angles[1:]:
        t = math.radians(a)
        half.append((p - r + r * math.sin(t), f + r - r * math.cos(t)))
    tags += ["facet" if len(angles) == 2 else "edge"] * (len(angles) - 1)
    if brk:
        # equal cuts c along the facet and the side: the break bisects the corner, width 1.848 c
        (u0, y0), (u1, y1) = half[-2], half[-1]
        c = brk / math.sqrt(0.5 + (1 + math.sqrt(0.5)) ** 2)
        d = math.hypot(u1 - u0, y1 - y0)
        half[-1] = (u1 - (u1 - u0) * c / d, y1 - (y1 - y0) * c / d)
        half.append((u1, y1 + c))
        tags.append("break")
    half += [(p, i - 0.001), (p - 0.001, i)]
    tags += ["side", "corner"]
    loop = half + [(-u, y) for u, y in reversed(half)]
    labels = tags + ["back"] + tags[::-1] + ["face"]
    return loop, labels


def cap_profile(s, edge=EDGE_DEFAULT):
    return _cap(s, edge)[0]


def gasket_profile(s, band):
    """Gasket in (a, b): a runs from the foot to a rounded lip, b across the band."""
    a0, ac = s["gasket_span"]
    b0, b1 = band
    r, bc = s["lip"], (b0 + b1) / 2
    loop = [(a0, b0)]
    for k in range(LIP_SEGMENTS + 1):
        t = math.pi * (k / LIP_SEGMENTS - 0.5)
        loop.append((ac + r * math.cos(t), bc + r * math.sin(t)))
    return loop + [(a0, b1)]


def sill_profile(s, drain=True):
    """Sill body in (y, z): rebate, inner stop and a tube under the floor finish."""
    yn, yl, yb, yk = s["nose"], s["stop"], s["stop_back"], s["back"]
    zb, zt, zd, zp = s["frame_bottom"], s["frame_back_top"], s["daylight"], s["pocket"]
    loop = [(yn, zb), (yk, zb), (yk, zt), (yb, zt), (yb, zd), (yl, zd), (yl, zp)]
    if drain:
        yr, zr = s["rebate"]
        loop += [(yr, zp), (yr, zr), (yn, zr)]
    else:
        loop += [(yn, zp)]
    return _chamfer(loop, {0: .001, 1: .003, 2: .002, 4: .001, 5: .001})


SILL_CAP_NOTCH = [7, 0, 1, 2]   # profile indices around a weep slot, counter-clockwise


def sill_cap_profile(s, weep=True):
    f, i, zd, zb = s["sill_cap_face"], s["cap_in"], s["daylight"], s["sill_cap_bottom"]
    if not weep:
        return _chamfer([(f, zb), (i, zb), (i, zd), (f, zd)], {2: .001, 3: .002})
    zn = zb + s["weep"]["height"]
    return _chamfer([(f, zb), (i, zb), (i, zn), (i, zd), (f, zd), (f, zn)], {3: .001, 4: .002})


def weep_slots(s, x0, x1):
    w = s["weep"]
    span = x1 - x0 - 2 * w["end"]
    n = max(2, math.ceil(span / w["pitch"] - 1e-9) + 1)
    centres = [x0 + w["end"] + span * k / (n - 1) for k in range(n)]
    return [(c - w["length"] / 2, c + w["length"] / 2) for c in centres]


def _offset(line, half):
    """Closed outline of a bent sheet of thickness 2*half along a polyline."""
    def normal(p, q):
        dx, dy = q[0] - p[0], q[1] - p[1]
        d = math.hypot(dx, dy)
        return -dy / d, dx / d
    left, right = [], []
    for k, (x, y) in enumerate(line):
        ns = ([normal(line[k - 1], line[k])] if k else []) + \
             ([normal(line[k], line[k + 1])] if k < len(line) - 1 else [])
        nx, ny = sum(n[0] for n in ns), sum(n[1] for n in ns)
        d = math.hypot(nx, ny)
        nx, ny = nx / d, ny / d
        m = half / (nx * ns[0][0] + ny * ns[0][1])          # mitred corner
        left.append((x + nx * m, y + ny * m))
        right.append((x - nx * m, y - ny * m))
    return _ccw(left + right[::-1])


# Closed meshes. place(p, q, s) maps profile and extrusion coordinates to
# (x, y, z) and must be right-handed, so faces point outwards.

def _prism(loop, s0, s1, place):
    n = len(loop)
    verts = [place(p, q, s0) for p, q in loop] + [place(p, q, s1) for p, q in loop]
    faces = [tuple(range(n - 1, -1, -1)), tuple(range(n, 2 * n))]
    faces += [(k, (k + 1) % n, n + (k + 1) % n, n + k) for k in range(n)]
    return verts, faces


def _notched_prism(loop, notch, cuts, s0, s1, place):
    """Prism with slots: inside each cut the loop skips the inner points of `notch`."""
    n = len(loop)
    skip = set(notch[1:-1])
    short = [k for k in range(n) if k not in skip]
    stations = [s0] + [v for cut in cuts for v in cut] + [s1]
    assert all(a < b for a, b in zip(stations, stations[1:])), "slots overlap or leave the bar"
    verts = [place(p, q, st) for st in stations for p, q in loop]
    faces = [tuple(range(n - 1, -1, -1)), tuple(len(verts) - n + k for k in range(n))]
    for j in range(len(stations) - 1):
        ring = short if j % 2 else list(range(n))
        a, b = j * n, (j + 1) * n
        faces += [(a + k, a + m, b + m, b + k) for k, m in zip(ring, ring[1:] + ring[:1])]
        if j:
            step = [j * n + k for k in notch]
            faces.append(tuple(step if j % 2 else step[::-1]))
    return verts, faces


def _ring(outer, inner, s0, s1, place):
    """Rectangular frame between two corresponding counter-clockwise loops."""
    verts = [place(p, q, st) for st in (s0, s1) for p, q in outer + inner]
    o0, i0, o1, i1 = 0, 4, 8, 12
    faces = []
    for k in range(4):
        m = (k + 1) % 4
        faces += [(o1 + k, o1 + m, i1 + m, i1 + k), (o0 + k, i0 + k, i0 + m, o0 + m),
                  (o0 + k, o0 + m, o1 + m, o1 + k), (i0 + m, i0 + k, i1 + k, i1 + m)]
    return verts, faces


def _plane(x0, x1, y, z0, z1):
    """One open quad in the plane y, counter-clockwise from the street: normal -Y."""
    return [(x0, y, z0), (x1, y, z0), (x1, y, z1), (x0, y, z1)], [(0, 1, 2, 3)]


def _part(name, obj, pivot, role, material, orient, mesh, smooth=None, labels=None, closed=True):
    verts, faces = mesh
    return {"name": name, "object": obj, "pivot": pivot, "role": role,
            "material": material, "orient": orient, "verts": verts, "faces": faces,
            "smooth": list(smooth) if smooth else [False] * len(faces),
            "labels": labels, "closed": closed}


def _post(s, i, e, edge=EDGE_DEFAULT):
    obj, pivot, m = "%spost%d" % (PREFIX, i), (e, 0.0, 0.0), s["mirror"]

    def place(u, y, z):
        return (e + u, y, z)

    zb, cb = s["frame_bottom"], s["sill_cap_bottom"]
    gb = s["daylight"] - (s["gasket_span"][1] - s["gasket_span"][0])
    loop, labels = _cap(s, edge)
    side = ["end", "end"] + labels
    parts = [_part(obj + "_core", obj + "_core", pivot, "core", "aluminum", "v",
                   _prism(mullion_profile(s), zb, m - zb, place)),
             _part(obj + "_cap", obj + "_cap", pivot, "cap", "aluminum", "v",
                   _prism(loop, cb, m - cb, place),
                   smooth=[t == "edge" for t in side], labels=side)]
    for side, tag in ((1, "r"), (-1, "l")):
        for band, face in ((s["gasket_out"], "out"), (s["gasket_in"], "in")):
            loop = _ccw([(side * a, b) for a, b in gasket_profile(s, band)])
            parts.append(_part("%s_gasket_%s_%s" % (obj, face, tag), obj + "_gaskets", pivot,
                               "gasket", "rubber", "v", _prism(loop, gb, m - gb, place)))
    return parts


def _along(y, z, x):
    return (x, y, z)


def _across(z, x, y):
    return (x, y, z)


def _bay(s, i, a, b, glass="optical"):
    obj, pivot, m = "%sbay%d" % (PREFIX, i), ((a + b) / 2, 0.0, 0.0), s["mirror"]
    x0, x1 = a + s["glass_edge"], b - s["glass_edge"]
    gb, gt = s["glass_bottom"], m - s["glass_bottom"]
    parts = []
    for tag, y, (y0, y1) in zip(("out", "in"), s["glass_y"], (s["glass_out"], s["glass_in"])):
        name = obj + "_glass_" + tag
        if glass == "section":
            parts.append(_part(name, name, pivot, "glass", "glass", "v",
                               _prism(_rect(y0, y1, gb, gt), x0, x1, _along)))
        elif glass == "film":
            parts.append(_part(name, name, pivot, "glass", "glass", "film",
                               _prism(_rect(y - FILM / 2, y + FILM / 2, gb, gt), x0, x1, _along)))
        else:
            parts.append(_part(name, name, pivot, "glass", "glass", "plane",
                               _plane(x0, x1, y, gb, gt), closed=False))
    inset, w = 0.0005, 0.0005 + s["seal"]
    parts.append(_part(obj + "_edge_seal", obj + "_edge_seal", pivot, "seal", "rubber", "ring",
                       _ring(_rect(gb + inset, gt - inset, x0 + inset, x1 - inset),
                             _rect(gb + w, gt - w, x0 + w, x1 - w),
                             s["glass_out"][1] + CLEAR, s["glass_in"][0] - CLEAR, _across)))
    quarter = (x1 - x0) / 4
    for k, xc in enumerate((x0 + quarter, x1 - quarter)):
        parts.append(_part("%s_setting_block_%d" % (obj, k), obj + "_setting_blocks", pivot, "block",
                           "rubber", "h", _prism(_rect(s["glass_out"][0], s["glass_in"][1], *s["block"]),
                                                 xc - 0.05, xc + 0.05, _along)))
    fx0, fx1 = a + s["post"] + 0.0005, b - s["post"] - 0.0005
    gx0, gx1 = a + s["lip_end"] + CLEAR, b - s["lip_end"] - CLEAR
    sill_gaskets = []
    for band, face in ((s["gasket_out"], "out"), (s["gasket_in"], "in")):
        loop = _ccw([(bb, s["daylight"] - s["gasket_span"][1] + aa) for aa, bb in gasket_profile(s, band)])
        sill_gaskets.append((face, loop))
    parts += [
        _part(obj + "_sill", obj + "_sill", pivot, "sill", "aluminum", "h",
              _prism(sill_profile(s), fx0, fx1, _along)),
        _part(obj + "_sill_cap", obj + "_sill_cap", pivot, "sill_cap", "aluminum", "h",
              _notched_prism(sill_cap_profile(s), SILL_CAP_NOTCH, weep_slots(s, fx0, fx1), fx0, fx1, _along)),
        _part(obj + "_head", obj + "_head", pivot, "head", "aluminum", "h",
              _prism(_mirror(sill_profile(s, drain=False), m), fx0, fx1, _along)),
        _part(obj + "_head_cap", obj + "_head_cap", pivot, "head_cap", "aluminum", "h",
              _prism(_mirror(sill_cap_profile(s, weep=False), m), fx0, fx1, _along))]
    for face, loop in sill_gaskets:
        parts.append(_part("%s_sill_gasket_%s" % (obj, face), obj + "_sill_gaskets", pivot, "gasket",
                           "rubber", "h", _prism(loop, gx0, gx1, _along)))
        parts.append(_part("%s_head_gasket_%s" % (obj, face), obj + "_head_gaskets", pivot, "gasket",
                           "rubber", "h", _prism(_mirror(loop, m), gx0, gx1, _along)))
    return parts


def facade_parts(spec, glass="optical", edge=EDGE_DEFAULT):
    """Every part of the facade in world coordinates.

    glass="optical": two open planes per bay, for a shader that is a whole pane (unit 07).
    glass="film": two closed 0.4 mm slabs on the same planes, for a refracting interface shader.
    glass="section": closed 8 | 16 | 8 mm panes, every part a closed solid.
    edge: the cap corner that build(ctx) renders is EDGE_DEFAULT; "satin" (round 3),
    "satin_r2" and "chamfer" only reproduce the variants compared in NOTES.md.
    """
    if glass not in GLASS_MODES:
        raise ValueError("glass must be one of %s" % (GLASS_MODES,))
    s = section(spec)
    edges = spec["panes"]["edges"]
    parts = []
    for i, e in enumerate(edges):
        parts += _post(s, i, e, edge)
    for i, (a, b) in enumerate(zip(edges, edges[1:])):
        parts += _bay(s, i, a, b, glass)
    f = s["flashing"]
    parts.append(_part(PREFIX + "sill_flashing", PREFIX + "sill_flashing", (0.0, 0.0, 0.0), "flashing",
                       "aluminum", "h", _prism(_offset(f["line"], f["thickness"] / 2),
                                               edges[0] - s["post"], edges[-1] + s["post"], _along)))
    return parts


def _box_uv(points):
    """World-space box projection in metres, by the dominant axis of the face normal."""
    n = [0.0, 0.0, 0.0]
    for (x0, y0, z0), (x1, y1, z1) in zip(points, points[1:] + points[:1]):
        n[0] += (y0 - y1) * (z0 + z1)
        n[1] += (z0 - z1) * (x0 + x1)
        n[2] += (x0 - x1) * (y0 + y1)
    n = [abs(c) for c in n]
    a, b = ((1, 2), (0, 2), (0, 1))[n.index(max(n))]
    return [(p[a], p[b]) for p in points]


def _rubber(bpy):
    """EPDM for gaskets, blocks and edge seals; spec.materials has no rubber yet."""
    name = PREFIX + "epdm"
    mat = bpy.data.materials.get(name)
    if mat is not None:
        return mat
    mat = bpy.data.materials.new(name)
    mat.diffuse_color = (0.02, 0.02, 0.022, 1.0)
    mat.roughness = 0.6
    if getattr(mat, "node_tree", None) is None:
        mat.use_nodes = True
    tree = mat.node_tree
    if tree is None:
        return mat
    bsdf = next((nd for nd in tree.nodes if nd.type == "BSDF_PRINCIPLED"), None)
    if bsdf is None:
        bsdf = tree.nodes.new("ShaderNodeBsdfPrincipled")
        out = next((nd for nd in tree.nodes if nd.type == "OUTPUT_MATERIAL"), None) \
            or tree.nodes.new("ShaderNodeOutputMaterial")
        tree.links.new(bsdf.outputs["BSDF"], out.inputs["Surface"])
    for key, value in (("Base Color", (0.016, 0.016, 0.018, 1.0)), ("Roughness", 0.55), ("IOR", 1.5)):
        socket = bsdf.inputs.get(key)
        if socket is not None:
            socket.default_value = value
    return mat


def glass_model(material):
    """How the glass shader spends one surface: "panel" (a whole pane) or "interface".

    material["motion_glass"] = "panel" | "interface" decides when present. Otherwise a
    refracting BSDF in the node tree (Glass, Refraction, Principled with transmission) is
    one air/glass interface; anything else, a missing tree included, counts as a whole
    pane, the unit 07 thin glass that the open planes were made for.
    """
    get = getattr(material, "get", None)
    tag = get("motion_glass") if callable(get) else None
    if tag in GLASS_FOR:
        return tag
    tree = getattr(material, "node_tree", None)
    if tree is None or not getattr(material, "use_nodes", True):
        return "panel"
    for node in getattr(tree, "nodes", ()):
        kind = getattr(node, "type", "")
        if kind in REFRACTING:
            return "interface"
        if kind == "BSDF_PRINCIPLED":
            inputs = getattr(node, "inputs", {})
            weight = inputs.get("Transmission Weight") or inputs.get("Transmission")
            if weight is not None and (getattr(weight, "is_linked", False)
                                       or (getattr(weight, "default_value", 0) or 0) > 0):
                return "interface"
    return "panel"


def build(ctx, glass=None):
    """Link the facade to ctx["collection"].

    glass=None follows glass_model(ctx["materials"]["glass"]): "optical" for a whole-pane
    shader, "film" for an interface shader. glass="section" is for checks, not for the render.
    """
    bpy, spec = ctx["bpy"], ctx["spec"]
    if ctx["stage"] not in spec["panes"]["states"]:
        raise ValueError("unknown stage %r" % (ctx["stage"],))
    lib = ctx["materials"]
    mats = {"aluminum": lib["aluminum"], "glass": lib["glass"],
            "rubber": lib.get("rubber") or _rubber(bpy)}
    if glass is None:
        glass = GLASS_FOR[glass_model(lib["glass"])]
    groups = {}
    for part in facade_parts(spec, glass):
        groups.setdefault(part["object"], []).append(part)
    made = []
    for name, parts in groups.items():
        px, py, pz = parts[0]["pivot"]
        verts, faces, uvs, smooth = [], [], [], []
        for part in parts:
            base = len(verts)
            verts += [(x - px, y - py, z - pz) for x, y, z in part["verts"]]
            smooth += part["smooth"]
            for face in part["faces"]:
                faces.append(tuple(base + k for k in face))
                for u, v in _box_uv([part["verts"][k] for k in face]):
                    uvs += (u, v)
        mesh = bpy.data.meshes.new(name)
        mesh.from_pydata(verts, [], faces)
        mesh.polygons.foreach_set("use_smooth", smooth)
        layer = mesh.uv_layers.new(name="UVMap")
        if getattr(layer, "uv", None) is not None:
            layer.uv.foreach_set("vector", uvs)
        else:
            layer.data.foreach_set("uv", uvs)
        mesh.materials.append(mats[parts[0]["material"]])
        mesh.update()
        obj = bpy.data.objects.new(name, mesh)
        obj.location = (px, py, pz)
        obj["unit"] = "02"
        obj["role"] = parts[0]["role"]
        if parts[0]["role"] == "glass":
            obj["glass"] = glass
        ctx["collection"].objects.link(obj)
        made.append(obj)
    return made
