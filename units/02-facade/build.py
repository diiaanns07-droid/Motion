"""Unit 02 - facade and glazing.

A stick-built aluminium facade on the plane y=0: a mullion on every axis of
spec.panes.edges, an insulated glass unit with two panes in every bay, EPDM
gaskets, sill and head frames recessed into the slabs with a drained rebate
and weep slots, and an external sill flashing with a drip. The geometry is
plain Python data, so it can be checked without Blender; build(ctx) only turns
it into meshes.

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


def section(spec):
    """Section dimensions in metres, derived from the shot spec."""
    floor, ceiling = spec["room"]["z"]
    s = {"floor": floor, "ceiling": ceiling, "mirror": floor + ceiling}
    s["core"] = CORE_WIDTH / 2
    s["post"] = spec["panes"]["post_width"] / 2
    pane, cavity, gasket = 0.008, 0.016, 0.004          # IGU 8 | 16 | 8
    s.update(pane=pane, cavity=cavity, gasket=gasket, lip=gasket / 2, seal=0.012)
    s["glass_out"] = (-cavity / 2 - pane, -cavity / 2)
    s["glass_in"] = (cavity / 2, cavity / 2 + pane)
    s["gasket_out"] = (s["glass_out"][0] - CLEAR - gasket, s["glass_out"][0] - CLEAR)
    s["gasket_in"] = (s["glass_in"][1] + CLEAR, s["glass_in"][1] + CLEAR + gasket)
    s["cap_in"] = s["gasket_out"][0] - CLEAR             # inner face of the pressure cap
    s["stop"] = s["gasket_in"][1] + CLEAR                # face of the inner glazing stop
    s["stop_back"] = s["stop"] + 0.010
    s["nose"] = s["cap_in"] + 0.0024                     # isolator gap between nose and cap
    s["cap_face"] = -0.070
    s["back"] = 0.140
    s["glass_edge"] = s["core"] + 0.0015                 # edge clearance to the core
    s["gasket_span"] = (s["core"] + 0.0005, s["post"])   # foot, lip centre on the cap edge
    # Vertical section: frames recessed below the floor and above the ceiling.
    s["daylight"] = floor - 0.003
    s["glass_bottom"] = s["daylight"] - 0.022
    s["block"] = (s["glass_bottom"] - CLEAR - 0.005, s["glass_bottom"] - CLEAR)
    s["pocket"] = s["block"][0] - CLEAR
    s["rebate"] = (-cavity / 2, s["pocket"] - 0.006)     # drained groove, open to the outside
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


def cap_profile(s):
    p, f, i = s["post"], s["cap_face"], s["cap_in"]
    return _chamfer(_rect(-p, p, f, i), {0: .003, 1: .003, 2: .001, 3: .001})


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


def _part(name, obj, pivot, role, material, orient, mesh):
    verts, faces = mesh
    return {"name": name, "object": obj, "pivot": pivot, "role": role,
            "material": material, "orient": orient, "verts": verts, "faces": faces}


def _post(s, i, e):
    obj, pivot, m = "%spost%d" % (PREFIX, i), (e, 0.0, 0.0), s["mirror"]

    def place(u, y, z):
        return (e + u, y, z)

    zb, cb = s["frame_bottom"], s["sill_cap_bottom"]
    gb = s["daylight"] - (s["post"] - s["gasket_span"][0])
    parts = [_part(obj + "_core", obj + "_core", pivot, "core", "aluminum", "v",
                   _prism(mullion_profile(s), zb, m - zb, place)),
             _part(obj + "_cap", obj + "_cap", pivot, "cap", "aluminum", "v",
                   _prism(cap_profile(s), cb, m - cb, place))]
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


def _bay(s, i, a, b):
    obj, pivot, m = "%sbay%d" % (PREFIX, i), ((a + b) / 2, 0.0, 0.0), s["mirror"]
    x0, x1 = a + s["glass_edge"], b - s["glass_edge"]
    gb, gt = s["glass_bottom"], m - s["glass_bottom"]
    parts = []
    for tag, (y0, y1) in (("out", s["glass_out"]), ("in", s["glass_in"])):
        parts.append(_part(obj + "_glass_" + tag, obj + "_glass_" + tag, pivot, "glass", "glass", "v",
                           _prism(_rect(y0, y1, gb, gt), x0, x1, _along)))
    inset, w = 0.0005, 0.0005 + s["seal"]
    half = s["cavity"] / 2 - CLEAR
    parts.append(_part(obj + "_edge_seal", obj + "_edge_seal", pivot, "seal", "rubber", "ring",
                       _ring(_rect(gb + inset, gt - inset, x0 + inset, x1 - inset),
                             _rect(gb + w, gt - w, x0 + w, x1 - w), -half, half, _across)))
    quarter = (x1 - x0) / 4
    for k, xc in enumerate((x0 + quarter, x1 - quarter)):
        parts.append(_part("%s_setting_block_%d" % (obj, k), obj + "_setting_blocks", pivot, "block",
                           "rubber", "h", _prism(_rect(s["glass_out"][0], s["glass_in"][1], *s["block"]),
                                                 xc - 0.05, xc + 0.05, _along)))
    fx0, fx1 = a + s["post"] + 0.0005, b - s["post"] - 0.0005
    gx0, gx1 = a + s["post"] + s["lip"] + CLEAR, b - s["post"] - s["lip"] - CLEAR
    sill_gaskets = []
    for band, face in ((s["gasket_out"], "out"), (s["gasket_in"], "in")):
        loop = _ccw([(bb, s["daylight"] - s["post"] + aa) for aa, bb in gasket_profile(s, band)])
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


def facade_parts(spec):
    """Every closed part of the facade, in world coordinates."""
    s = section(spec)
    edges = spec["panes"]["edges"]
    parts = []
    for i, e in enumerate(edges):
        parts += _post(s, i, e)
    for i, (a, b) in enumerate(zip(edges, edges[1:])):
        parts += _bay(s, i, a, b)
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


def build(ctx):
    bpy, spec = ctx["bpy"], ctx["spec"]
    if ctx["stage"] not in spec["panes"]["states"]:
        raise ValueError("unknown stage %r" % (ctx["stage"],))
    lib = ctx["materials"]
    mats = {"aluminum": lib["aluminum"], "glass": lib["glass"],
            "rubber": lib.get("rubber") or _rubber(bpy)}
    groups = {}
    for part in facade_parts(spec):
        groups.setdefault(part["object"], []).append(part)
    made = []
    for name, parts in groups.items():
        px, py, pz = parts[0]["pivot"]
        verts, faces, uvs = [], [], []
        for part in parts:
            base = len(verts)
            verts += [(x - px, y - py, z - pz) for x, y, z in part["verts"]]
            for face in part["faces"]:
                faces.append(tuple(base + k for k in face))
                for u, v in _box_uv([part["verts"][k] for k in face]):
                    uvs += (u, v)
        mesh = bpy.data.meshes.new(name)
        mesh.from_pydata(verts, [], faces)
        mesh.polygons.foreach_set("use_smooth", [False] * len(faces))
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
        ctx["collection"].objects.link(obj)
        made.append(obj)
    return made
