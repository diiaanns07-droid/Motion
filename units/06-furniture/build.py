"""06 · Furniture group: soft low sofa with welted seams, coffee table, stone island and
three asymmetric household details.

Geometry is generated in plain Python (no bpy, no mathutils) so it can be measured
without Blender; build(ctx) only turns the plan into meshes through the data API.
Units are metres, X along the facade, Y into the room, Z up, floor at z = 0.
"""
import math
import random
import zlib

PREFIX = "06_"
STAGES = ("shell", "drawing", "finish", "home")

# Tessellation follows the hard-surface guide: an inscribed n-gon of projected radius
# r px deviates by r*(1-cos(pi/n)). Segment counts keep that below MAX_ERROR at
# DELIVERY_WIDTH for an inspection distance CLOSEUP, about three times closer than the
# nearest camera position of the shot (>= 3.4 m to the table, >= 4.9 m to the island).
DELIVERY_WIDTH = 1920
CLOSEUP = 1.2
MAX_ERROR = 0.25
LENS, SENSOR = 32.0, 36.0

# Zones from tasks/06-furniture.md and the tree strip kept free for unit 09.
ISLAND_ZONE = ((-3.5, -0.9), (3.0, 4.3))
SOFA_ZONE = ((-0.6, 2.45), (3.0, 4.65))
TABLE_TARGET = (1.2, 2.0)
TREE_STRIP_X = 2.7


def arc_segments(radius, angle, distance=CLOSEUP, width=DELIVERY_WIDTH,
                 max_error=MAX_ERROR, lens=LENS, sensor=SENSOR):
    """Segments for an arc so the projected radial error stays below max_error pixels."""
    r_px = radius * width * lens / sensor / distance
    if r_px <= max_error:
        return 1
    n_full = math.pi / math.acos(1.0 - max_error / r_px)
    return max(1, math.ceil(n_full * abs(angle) / (2.0 * math.pi) - 1e-9))


# ---------------------------------------------------------------- small vector helpers
def _sub(a, b):
    return (a[0] - b[0], a[1] - b[1], a[2] - b[2])


def _add(a, b):
    return (a[0] + b[0], a[1] + b[1], a[2] + b[2])


def _mul(a, s):
    return (a[0] * s, a[1] * s, a[2] * s)


def _dot(a, b):
    return a[0] * b[0] + a[1] * b[1] + a[2] * b[2]


def _cross(a, b):
    return (a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0])


def _unit(a):
    length = math.sqrt(_dot(a, a))
    return (a[0] / length, a[1] / length, a[2] / length)


def _unit2(x, y):
    length = math.hypot(x, y)
    return (x / length, y / length)


def rotation(rx=0.0, ry=0.0, rz=0.0):
    """Matrix of a Blender 'XYZ' Euler: X is applied first, then Y, then Z."""
    cx, sx, cy, sy, cz, sz = (math.cos(rx), math.sin(rx), math.cos(ry), math.sin(ry),
                              math.cos(rz), math.sin(rz))
    return ((cz * cy, cz * sy * sx - sz * cx, cz * sy * cx + sz * sx),
            (sz * cy, sz * sy * sx + cz * cx, sz * sy * cx - cz * sx),
            (-sy, cy * sx, cy * cx))


def _apply(m, v):
    return (m[0][0] * v[0] + m[0][1] * v[1] + m[0][2] * v[2],
            m[1][0] * v[0] + m[1][1] * v[1] + m[1][2] * v[2],
            m[2][0] * v[0] + m[2][1] * v[1] + m[2][2] * v[2])


def _transpose(m):
    return tuple(tuple(m[j][i] for j in range(3)) for i in range(3))


def _matmul(a, b):
    return tuple(tuple(sum(a[i][k] * b[k][j] for k in range(3)) for j in range(3)) for i in range(3))


# ---------------------------------------------------------------- 2D profiles (h, z)
def fillet_profile(points, radii, distance=CLOSEUP):
    """Open polyline in the (h, z) half plane, solid on the left of the travel direction.

    Interior corners receive tangent fillets of the given radius. A fillet that does not
    fit between its neighbours raises instead of collapsing silently (bevel clamp).
    Returns (h, z, nh, nz) samples with outward unit normals.
    """
    n = len(points)
    seg = [(points[i + 1][0] - points[i][0], points[i + 1][1] - points[i][1]) for i in range(n - 1)]
    length = [math.hypot(*s) for s in seg]
    direction = [_unit2(*s) for s in seg]
    turn = [0.0] * n
    tangent = [0.0] * n
    for i in range(1, n - 1):
        d1, d2 = direction[i - 1], direction[i]
        turn[i] = math.atan2(d1[0] * d2[1] - d1[1] * d2[0], d1[0] * d2[0] + d1[1] * d2[1])
        if radii[i] > 0 and abs(turn[i]) > 1e-12:
            tangent[i] = radii[i] * math.tan(abs(turn[i]) / 2)
    for i in range(n - 1):
        if tangent[i] + tangent[i + 1] > length[i] + 1e-12:
            raise ValueError("fillet radius too large for profile segment %d" % i)

    def right(d):
        return (d[1], -d[0])

    out = [(points[0][0], points[0][1]) + right(direction[0])]
    for i in range(1, n - 1):
        px, pz = points[i]
        d1, d2 = direction[i - 1], direction[i]
        if tangent[i] == 0.0:
            a, b = right(d1), right(d2)
            out.append((px, pz) + _unit2(a[0] + b[0], a[1] + b[1]))
            continue
        r, th = radii[i], turn[i]
        side = 1.0 if th > 0 else -1.0
        t1 = (px - d1[0] * tangent[i], pz - d1[1] * tangent[i])
        centre = (t1[0] - d1[1] * r * side, t1[1] + d1[0] * r * side)
        a0 = math.atan2(t1[1] - centre[1], t1[0] - centre[0])
        k = max(2, arc_segments(r, abs(th), distance))
        for j in range(k + 1):
            a = a0 + th * j / k
            ca, sa = math.cos(a), math.sin(a)
            out.append((centre[0] + r * ca, centre[1] + r * sa, side * ca, side * sa))
    out.append((points[-1][0], points[-1][1]) + right(direction[-1]))
    clean = [out[0]]
    for p in out[1:]:
        if math.hypot(p[0] - clean[-1][0], p[1] - clean[-1][1]) > 1e-9:
            clean.append(p)
    return clean


def bezier(p0, t0, p1, t1, count, handle=0.42):
    """Cubic from p0 leaving along t0 to p1 arriving along t1; excludes p0, includes p1."""
    chord = math.hypot(p1[0] - p0[0], p1[1] - p0[1]) * handle
    a = (p0[0] + t0[0] * chord, p0[1] + t0[1] * chord)
    b = (p1[0] - t1[0] * chord, p1[1] - t1[1] * chord)
    pts = []
    for i in range(1, count + 1):
        u = i / count
        w = (1 - u) ** 3, 3 * u * (1 - u) ** 2, 3 * u * u * (1 - u), u ** 3
        pts.append((w[0] * p0[0] + w[1] * a[0] + w[2] * b[0] + w[3] * p1[0],
                    w[0] * p0[1] + w[1] * a[1] + w[2] * b[1] + w[3] * p1[1]))
    return pts


def with_normals(points):
    """Attach outward normals to a soft profile from neighbouring chords."""
    out = []
    n = len(points)
    for i, (h, z) in enumerate(points):
        a = points[max(i - 1, 0)]
        b = points[min(i + 1, n - 1)]
        nh, nz = _unit2(b[1] - a[1], -(b[0] - a[0]))
        out.append((h, z, nh, nz))
    return out


# ---------------------------------------------------------------- rings and sweeps
_CORNERS = ((1, 1, 0.0), (-1, 1, 0.5 * math.pi), (-1, -1, math.pi), (1, -1, 1.5 * math.pi))
_EDGE_NORMALS = ((0.0, 1.0), (-1.0, 0.0), (0.0, -1.0), (1.0, 0.0))


def ring_template(spine, m, q):
    """Counter-clockwise sampling of a rounded rectangle with corner centres (+-sx, +-sy)."""
    sx, sy = spine
    qx = q[0] if sx > 1e-12 else 0
    qy = q[1] if sy > 1e-12 else 0
    template = []
    for c, (_, _, a0) in enumerate(_CORNERS):
        for j in range(m + 1):
            a = a0 + 0.5 * math.pi * j / m
            template.append((c, None, (math.cos(a), math.sin(a))))
        count = qx if c % 2 == 0 else qy
        for i in range(1, count + 1):
            template.append((c, i / (count + 1), _EDGE_NORMALS[c]))
    return template


def ring_points(spine, template, h, z):
    """Offset h > 0 rounds the corners with radius h; h <= 0 insets the spine rectangle."""
    sx, sy = spine
    inset = min(max(0.0, -h), min(sx, sy))
    radius = max(0.0, h)
    centres = [(cx * (sx - inset), cy * (sy - inset)) for cx, cy, _ in _CORNERS]
    pts, dirs = [], []
    for c, frac, d in template:
        if frac is None:
            x, y = centres[c][0] + radius * d[0], centres[c][1] + radius * d[1]
        else:
            a, b = centres[c], centres[(c + 1) % 4]
            x = a[0] + (b[0] - a[0]) * frac + radius * d[0]
            y = a[1] + (b[1] - a[1]) * frac + radius * d[1]
        pts.append((x, y, z))
        dirs.append(d)
    return pts, dirs


def sweep(spine, profile, m=None, q=(0, 0), displace=None, closed=False, distance=CLOSEUP):
    """Sweep an (h, z, nh, nz) profile around a rounded rectangle.

    The profile runs from the bottom axis outward, up and back to the top axis, so the
    surface closes on the collapsed spine segment without n-gons. A closed profile that
    never reaches the axis gives a ring-shaped solid (an open tube with rounded rims).
    displace(r, j, point, plan_dir) may move the vertex of profile sample r and ring
    position j. Returns welded vertices, faces and analytic vertex normals.
    """
    if m is None:
        m = max(2, arc_segments(max(max(p[0] for p in profile), 1e-4), 0.5 * math.pi, distance))
    template = ring_template(spine, m, q)
    k = len(template)
    verts, normals, faces = [], [], []
    for r, (h, z, nh, nz) in enumerate(profile):
        pts, dirs = ring_points(spine, template, h, z)
        if displace:
            pts = [displace(r, j, p, d) for j, (p, d) in enumerate(zip(pts, dirs))]
        verts.extend(pts)
        normals.extend((nh * d[0], nh * d[1], nz) for d in dirs)
    rows = len(profile) if closed else len(profile) - 1
    for r in range(rows):
        a, b = r * k, ((r + 1) % len(profile)) * k
        for j in range(k):
            jn = (j + 1) % k
            faces.append((a + j, a + jn, b + jn, b + j))
    return weld(verts, faces, normals)


def ring_lengths(spine, template, h):
    """Cumulative arc length of each template position along the ring at offset h."""
    pts, _ = ring_points(spine, template, h, 0.0)
    acc, out = 0.0, []
    for i, p in enumerate(pts):
        if i:
            acc += math.dist(p, pts[i - 1])
        out.append(acc)
    return out, acc + math.dist(pts[0], pts[-1])


def tube(path, hints, radius, sides, closed=True):
    """Tube along a path; hints give the frame's normal direction per point.

    radius is a number, an (along hint, across) pair for an elliptical strap, or a
    function of the path index returning either form (tapered roots)."""
    count = len(path)
    verts, normals, faces = [], [], []
    for i, p in enumerate(path):
        if closed:
            a, b = path[i - 1], path[(i + 1) % count]
        else:
            a, b = path[max(i - 1, 0)], path[min(i + 1, count - 1)]
        t = _unit(_sub(b, a))
        h = hints[i]
        nrm = _unit(_sub(h, _mul(t, _dot(h, t))))
        bin_ = _cross(t, nrm)
        r = radius(i) if callable(radius) else radius
        ra, rb = (r, r) if isinstance(r, (int, float)) else r
        for j in range(sides):
            a_ = 2.0 * math.pi * j / sides
            ca, sa = math.cos(a_), math.sin(a_)
            verts.append(_add(p, _add(_mul(nrm, ra * ca), _mul(bin_, rb * sa))))
            normals.append(_unit(_add(_mul(nrm, ca / ra), _mul(bin_, sa / rb))))
    rings = count if closed else count - 1
    for i in range(rings):
        a, b = i * sides, ((i + 1) % count) * sides
        for j in range(sides):
            jn = (j + 1) % sides
            faces.append((a + j, a + jn, b + jn, b + j))
    if not closed:
        # Flat caps share the rim so the tube stays a closed solid; open ends are meant
        # to be buried in the part they join.
        faces.append(tuple(range(sides))[::-1])
        faces.append(tuple(range((count - 1) * sides, count * sides)))
    return verts, faces, normals


# ---------------------------------------------------------------- mesh utilities
def weld(verts, faces, normals=None, tol=1e-7):
    """Merge coincident vertices and drop faces that collapse below three corners."""
    index, new_verts, new_normals, remap = {}, [], [], []
    for i, v in enumerate(verts):
        key = (round(v[0] / tol), round(v[1] / tol), round(v[2] / tol))
        if key not in index:
            index[key] = len(new_verts)
            new_verts.append(v)
            if normals is not None:
                new_normals.append(normals[i])
        remap.append(index[key])
    new_faces = []
    for f in faces:
        g = []
        for i in f:
            j = remap[i]
            if not g or g[-1] != j:
                g.append(j)
        while len(g) > 1 and g[0] == g[-1]:
            g.pop()
        if len(g) >= 3 and len(set(g)) == len(g):
            new_faces.append(tuple(g))
    return new_verts, new_faces, (new_normals if normals is not None else None)


def transform(mesh, rot=None, loc=(0.0, 0.0, 0.0), pre=(0.0, 0.0, 0.0)):
    """Translate by pre, rotate by the 3x3 matrix rot, then translate by loc."""
    verts, faces, normals = mesh
    m = rot or ((1, 0, 0), (0, 1, 0), (0, 0, 1))
    out_v = [_add(_apply(m, _add(v, pre)), loc) for v in verts]
    out_n = [_apply(m, n) for n in normals] if normals is not None else None
    return out_v, list(faces), out_n


def merge(meshes):
    verts, faces, normals = [], [], []
    has_normals = all(m[2] is not None for m in meshes)
    for v, f, n in meshes:
        base = len(verts)
        verts.extend(v)
        faces.extend(tuple(i + base for i in face) for face in f)
        if has_normals:
            normals.extend(n)
    return verts, faces, (normals if has_normals else None)


def bounds(verts):
    xs, ys, zs = zip(*verts)
    return (min(xs), min(ys), min(zs)), (max(xs), max(ys), max(zs))


def _rng(seed, name):
    return random.Random(seed * 1000003 + zlib.crc32(name.encode("utf8")))


# ---------------------------------------------------------------- soft sections
def _spaced(a, b, count, ease):
    """count samples from a (excluded) to b (included); ease > 1 packs them toward b."""
    return [a + (b - a) * (1.0 - (1.0 - i / count) ** ease) for i in range(1, count + 1)]


def cushion_section(rho, e_max, height, seam_bottom=True, seam_top=True, bulge=0.008,
                    roll_bottom=(0.026, 0.018), roll_top=(0.05, 0.03), crown=0.012, plateau=8):
    """Box cushion: flat bottom panel, bulging boxing strip and crowned top panel.

    The plan outline at the seams is the spine offset by rho. Seams are deliberate
    kinks of the section (welt lines); without a seam the joints are tangent. The top
    plateau stays flat here: its crown is a smooth (x, y) bump applied after the sweep,
    so the inset rings do not print diagonal ridges. Returns the (h, z) section, the
    seam sample indices and the bump description.
    """
    zb = roll_bottom[1]
    zt = height - crown - roll_top[1]
    span = zt - zb
    slope = bulge * math.pi / span
    up_out = _unit2(slope, 1.0)
    up_in = _unit2(-slope, 1.0)
    pts = [(-e_max, 0.0)]
    edge_b = rho - roll_bottom[0]
    pts += [(h, 0.0) for h in _spaced(-e_max, edge_b, 6, 2.2)]
    arrive = _unit2(0.62, 0.78) if seam_bottom else up_out
    pts += bezier(pts[-1], (1.0, 0.0), (rho, zb), arrive, 6)
    seams = [len(pts) - 1] if seam_bottom else []
    for i in range(1, 9):
        u = i / 8
        pts.append((rho + bulge * math.sin(math.pi * u), zb + span * u))
    if seam_top:
        seams.append(len(pts) - 1)
    leave = _unit2(-0.55, 0.84) if seam_top else up_in
    edge_t = rho - roll_top[0]
    pts += bezier(pts[-1], leave, (edge_t, zt + roll_top[1]), (-1.0, 0.0), 8)
    width = edge_t + e_max
    level = plateau_z = zt + roll_top[1]
    for i in range(1, plateau + 1):
        # Dense near the roll; with more rings (near seat) the middle is sampled evenly too.
        u = i / plateau
        f = 1.0 - math.cos(0.5 * math.pi * u) if plateau <= 8 else 0.5 * (1.0 - math.cos(0.5 * math.pi * u)) + 0.5 * u
        pts.append((edge_t - width * min(1.0, f), plateau_z))
    return pts, seams, dict(edge=edge_t, level=level, crown=crown, power=4.0)


def pillow_section(rho, e_max, thickness, softness=0.055, rings=12):
    """Knife-edge scatter cushion: two crowned panels meeting at one welted seam (h = rho).

    Rings are packed toward the seam where the panels rise steeply; pillow_shape then
    replaces the heights with a smooth function of (x, y)."""
    depth = rho + e_max
    norm = 1.0 - math.exp(-depth / softness)

    def lift(d):
        return 0.5 * thickness * (1.0 - math.exp(-d / softness)) / norm

    ds = [depth * (i / rings) ** 1.8 for i in range(rings + 1)]
    lower = [(rho - d, -lift(d)) for d in reversed(ds)]
    upper = [(rho - d, lift(d)) for d in ds[1:]]
    return lower + upper, [len(lower) - 1]


def bump_height(bump, x, y):
    u = min(1.0, abs(x) / bump["a"])
    w = min(1.0, abs(y) / bump["b"])
    return bump["crown"] * (1.0 - u ** bump["power"]) * (1.0 - w ** bump["power"])


def pillow_shape(half, thickness, rng, style="stuffed", chop=0.0, face=None):
    """Round 2 scatter cushion. 'dome' only rounds the panels; 'stuffed' also pulls the
    sides in between the corners (the fill tightens the cover), gives every corner its
    own reach and curl, and can add one soft chop dent in the middle of the upper edge.

    face (round 3) = dict(bulge, back, creases, heights): the wide front panel (+z) bulges
    out while the back pressed on the cushion flattens; shallow creases run from one
    corner; corner tips sit at slightly different heights. The seam follows all of it.

    Round 4 keys, all optional: fold = one heavy fold low on the front panel where the
    cushion sits on the seat (valley, the fill bulging below it and the bottom edge
    sagging, strongest on the contact side); chop_at moves the chop off centre for an
    asymmetric top; press flattens the back panel where it leans on the back cushion."""
    corners = [(rng.uniform(-0.012, 0.016), rng.uniform(-0.018, 0.018)) for _ in range(4)]
    pull = 0.075 if style == "stuffed" else 0.0

    def creases(x, y):
        out = 0.0
        cx, cy = face["corner"][0] * half, face["corner"][1] * half
        for ang in face["creases"]:
            dx, dy = math.cos(math.radians(ang)), math.sin(math.radians(ang))
            along = (x - cx) * dx + (y - cy) * dy
            if 0.0 < along < face["length"]:
                across = -(x - cx) * dy + (y - cy) * dx
                fade = (1.0 - along / face["length"]) ** 1.5 * min(1.0, along / 0.02)
                out += face["depth"] * fade * math.exp(-0.5 * (across / face["width"]) ** 2)
        return out

    def warp(v):
        x, y, z = v
        u, w = x / half, y / half
        au, aw = min(1.0, abs(u)), min(1.0, abs(w))
        g = ((1.0 - au ** 2.2) * (1.0 - aw ** 2.2)) ** 0.62
        if face and z > 1e-12:
            g = face["bulge"] * ((1.0 - au ** 2.0) * (1.0 - aw ** 2.0)) ** 0.5
        elif face and z < -1e-12:
            g = face["back"] * ((1.0 - au ** 2.4) * (1.0 - aw ** 2.4)) ** 0.75
            if face.get("press"):
                t = min(1.0, max(0.0, (w + 0.1) / 0.8))
                g *= 1.0 - face["press"] * t * t * (3.0 - 2.0 * t)
        nz = 0.0 if abs(z) < 1e-12 else math.copysign(0.5 * thickness * g, z)
        fold = face.get("fold") if face else None
        if fold:
            # Weight toward the contact side of the lower edge (tanh: smooth, never zero).
            side = 0.5 + 0.5 * math.tanh(1.5 * u * fold["side"])
            if z > 1e-12:
                valley = math.exp(-0.5 * ((w - fold["at"]) / fold["width"]) ** 2)
                belly = math.exp(-0.5 * ((w - fold["at"] + 0.22) / 0.10) ** 2) * (1.0 - aw ** 6)
                nz += side * (fold["belly"] * belly - fold["depth"] * valley)
            y -= fold["droop"] * side * max(0.0, -w) ** 2 * half / 0.2
        if face:
            if z > 1e-12:
                nz -= creases(x, y)
            # The crease root pulls the seam a little toward the middle.
            cx, cy = face["corner"][0] * half, face["corner"][1] * half
            root = math.exp(-0.5 * (math.hypot(x - cx, y - cy) / 0.03) ** 2)
            x -= face["corner"][0] * 0.002 * root
            y -= face["corner"][1] * 0.002 * root
        if style == "stuffed":
            x -= math.copysign(pull * half * (1.0 - aw * aw) * au ** 3, x)
            y -= math.copysign(pull * half * (1.0 - au * au) * aw ** 3, y)
            quadrant = (0 if x >= 0 else 1) + (0 if y >= 0 else 2)
            reach, curl = corners[quadrant]
            c = (au * aw) ** 3
            x += math.copysign(reach * c, x)
            y += math.copysign(reach * c, y)
            nz += curl * c
            if face:
                y += face["heights"][quadrant] * c
            if chop:
                at = face.get("chop_at", 0.0) if face else 0.0
                k = math.exp(-((u - at) / 0.2) ** 2) * min(1.0, max(0.0, (w - 0.25) / 0.75)) ** 2
                y -= chop * half * k
                nz *= 1.0 - 0.45 * k
        return (x, y, nz)
    return warp


def solid_info(spine, section, rot=None, loc=(0.0, 0.0, 0.0), pre=(0.0, 0.0, 0.0), bump=None):
    return dict(spine=spine, section=[(p[0], p[1]) for p in section], rot=rot, loc=loc, pre=pre,
                bump=bump)


def soft_block(spine, section, seams, plan_m, q, rot=None, loc=(0.0, 0.0, 0.0),
               pre=(0.0, 0.0, 0.0), welt=0.0042, warp=None, bump=None, pucker=None):
    """Sweep a soft section; returns (body mesh, welt meshes, solid description).

    pucker = dict(amp, wave, width, phase) gathers the cloth along every seam: a row of
    shallow dimples whose spacing divides the seam length, fading within `width` of the
    seam in the section, so the welt reads as sewn under slight tension."""
    template = ring_template(spine, plan_m, q)
    seams_info = []
    for s in seams:
        h, z = section[s]
        a, b = section[s - 1], section[s + 1]
        n1 = _unit2(h - a[0], z - a[1])
        n2 = _unit2(h - b[0], z - b[1])
        # The cord sits proud along the bisector of the seam kink.
        bis = _unit2(n1[0] + n2[0], n1[1] + n2[1])
        lengths, total = ring_lengths(spine, template, h)
        seams_info.append((h, z, bis, lengths, total))

    def gather(info, j):
        if not pucker:
            return 0.0
        waves = max(3, round(info[4] / pucker["wave"]))
        return pucker["amp"] * (0.5 + 0.5 * math.cos(2.0 * math.pi * waves * info[3][j] / info[4]
                                                     + pucker["phase"]))

    def displace(r, j, p, d):
        h, z = section[r]
        out = p
        for info in seams_info:
            dist = math.hypot(h - info[0], z - info[1])
            if dist < 3.0 * pucker["width"]:
                a = -gather(info, j) * math.exp(-(dist / pucker["width"]) ** 2)
                out = _add(out, (a * info[2][0] * d[0], a * info[2][0] * d[1], a * info[2][1]))
        return out

    body = sweep(spine, with_normals(section), m=plan_m, q=q,
                 displace=displace if pucker and seams_info else None)
    if bump:
        bump = dict(bump, a=spine[0] + bump["edge"], b=spine[1] + bump["edge"])
        level = bump["level"] - 1e-9
        shaped = [(v[0], v[1], v[2] + bump_height(bump, v[0], v[1])) if v[2] >= level else v
                  for v in body[0]]
        body = (shaped, body[1], None)
    if warp:
        body = ([warp(v) for v in body[0]], body[1], None)
    welts = []
    for info in seams_info:
        h, z, bis, _, _ = info
        off = 0.55 * welt
        pts, dirs = ring_points(spine, template, h + bis[0] * off, z + bis[1] * off)
        pts = [_add(p, _mul((bis[0] * d[0], bis[0] * d[1], bis[1]), -gather(info, j)))
               for j, (p, d) in enumerate(zip(pts, dirs))]
        pts = [warp(p) for p in pts] if warp else pts
        hints = [(d[0], d[1], 0.0) for d in dirs]
        path, keep = [], []
        for p, hint in zip(pts, hints):
            if not path or math.dist(p, path[-1]) > 1e-6:
                path.append(p)
                keep.append(hint)
        if math.dist(path[0], path[-1]) < 1e-6:
            path.pop()
            keep.pop()
        welts.append(tube(path, keep, welt, 10))
    mesh = transform(body, rot, loc, pre)
    welts = [transform((v, f, None), rot, loc, pre) for v, f, _ in welts]
    return mesh, welts, solid_info(spine, section, rot, loc, pre, bump)


def hard_box(lo, hi, r, plan_r=None, q=(0, 0)):
    """World-aligned box between lo and hi with edge radius r and plan corner radius."""
    plan_r = r if plan_r is None else plan_r
    hx, hy = 0.5 * (hi[0] - lo[0]), 0.5 * (hi[1] - lo[1])
    spine = (hx - plan_r, hy - plan_r)
    e = min(spine)
    section = fillet_profile([(-e, lo[2]), (plan_r, lo[2]), (plan_r, hi[2]), (-e, hi[2])],
                             [0.0, r, r, 0.0])
    centre = (0.5 * (lo[0] + hi[0]), 0.5 * (lo[1] + hi[1]), 0.0)
    mesh = transform(sweep(spine, section, q=q), loc=centre)
    return mesh, solid_info(spine, section, loc=centre)


def inside(solid, p):
    """Depth of point p inside a swept solid (0 when outside), measured in its section."""
    local = _sub(p, solid["loc"])
    if solid["rot"] is not None:
        local = _apply(_transpose(solid["rot"]), local)
    local = _sub(local, solid["pre"])
    sx, sy = solid["spine"]
    dx, dy = abs(local[0]) - sx, abs(local[1]) - sy
    if dx > 0 or dy > 0:
        h = math.hypot(max(dx, 0.0), max(dy, 0.0))
    else:
        h = max(dx, dy)
    z = local[2]
    bump = solid.get("bump")
    if bump and h <= bump["edge"] and z >= bump["level"]:
        top = bump["level"] + bump_height(bump, local[0], local[1])
        return top - z if z < top else 0.0
    poly = solid["section"]
    crossing = False
    for (h1, z1), (h2, z2) in zip(poly, poly[1:] + poly[:1]):
        if (z1 > z) != (z2 > z) and h < h1 + (z - z1) * (h2 - h1) / (z2 - z1):
            crossing = not crossing
    if not crossing:
        return 0.0
    best = float("inf")
    for (h1, z1), (h2, z2) in zip(poly, poly[1:]):
        vx, vz = h2 - h1, z2 - z1
        t = max(0.0, min(1.0, ((h - h1) * vx + (z - z1) * vz) / (vx * vx + vz * vz or 1.0)))
        best = min(best, math.hypot(h - h1 - t * vx, z - z1 - t * vz))
    return best


def resample(path, step):
    """Uniformly resample a 2D polyline with normals [(x, z, nx, nz)] by arc length."""
    pts = [(p[0], p[1]) for p in path]
    acc = [0.0]
    for a, b in zip(pts, pts[1:]):
        acc.append(acc[-1] + math.hypot(b[0] - a[0], b[1] - a[1]))
    total = acc[-1]
    count = max(2, math.ceil(total / step) + 1)
    out, k = [], 0
    for i in range(count):
        s = total * i / (count - 1)
        while k < len(acc) - 2 and acc[k + 1] < s:
            k += 1
        u = 0.0 if acc[k + 1] == acc[k] else (s - acc[k]) / (acc[k + 1] - acc[k])
        a, b = path[k], path[k + 1]
        n = _unit2(a[2] + (b[2] - a[2]) * u, a[3] + (b[3] - a[3]) * u)
        out.append((a[0] + (b[0] - a[0]) * u, a[1] + (b[1] - a[1]) * u, n[0], n[1], s))
    return out


def drape(silhouette, radii, offset, y_range, thickness, folds, step=0.012, columns=48):
    """Folded throw as a closed slab following a support silhouette in the x-z plane.

    silhouette runs with the support on its right. folds(s, y, frac, x, z, nz) returns an
    outward displacement >= 0 so the cloth never moves into the support; folds.ends gives
    the start and end arc length of each column, which slants the fold edge and the hem.
    """
    base = fillet_profile(silhouette, radii)
    # Outward is the left of the travel direction: the negated profile normal.
    path = [(x - nx * offset, z - nz * offset, -nx, -nz) for x, z, nx, nz in base]
    path = resample(path, step)
    total = path[-1][4]
    rows = len(path)
    y0, y1 = y_range

    def at(s):
        s = min(max(s, 0.0), total)
        i = min(int(s / total * (rows - 1)), rows - 2)
        a, b = path[i], path[i + 1]
        u = 0.0 if b[4] == a[4] else (s - a[4]) / (b[4] - a[4])
        n = _unit2(a[2] + (b[2] - a[2]) * u, a[3] + (b[3] - a[3]) * u)
        return a[0] + (b[0] - a[0]) * u, a[1] + (b[1] - a[1]) * u, n[0], n[1]

    top, bottom = [], []
    for j in range(columns + 1):
        frac = j / columns
        y = y0 + (y1 - y0) * frac
        s0, s1 = folds.ends(frac, total)
        for i in range(rows):
            s = s0 + (s1 - s0) * i / (rows - 1)
            x, z, nx, nz = at(s)
            w = folds(s, y, frac, x, z, nz)
            top.append((x + nx * (w + 0.5 * thickness), y, z + nz * (w + 0.5 * thickness)))
            bottom.append((x + nx * (w - 0.5 * thickness), y, z + nz * (w - 0.5 * thickness)))
    verts = top + bottom
    off = len(top)

    def t(i, j):
        return j * rows + i

    faces = []
    for j in range(columns):
        for i in range(rows - 1):
            a, b, c, d = t(i, j), t(i + 1, j), t(i + 1, j + 1), t(i, j + 1)
            faces.append((a, b, c, d))
            faces.append((off + d, off + c, off + b, off + a))
    for i in range(rows - 1):
        for j, flip in ((0, False), (columns, True)):
            q = (t(i, j), off + t(i, j), off + t(i + 1, j), t(i + 1, j))
            faces.append(q[::-1] if flip else q)
    for j in range(columns):
        for i, flip in ((0, True), (rows - 1, False)):
            q = (t(i, j), off + t(i, j), off + t(i, j + 1), t(i, j + 1))
            faces.append(q[::-1] if flip else q)
    return verts, faces, None


def _stadium_sheet(mid, normal, across, thick, rows, cols, ends=4, uv=None):
    """Closed soft sheet: a stadium section (two faces and two half-round edges) swept over a
    rows x cols grid of mid points, closed at both ends by fans. thick(i) may taper.
    uv(i, j) gives fibre coordinates; edges take their column's value, caps the mean."""
    verts, uvs = [], []
    ring = None
    for i in range(rows):
        if uv:
            uvs.extend(uv(i, j) for j in range(cols))
            uvs.extend(uv(i, cols - 1) for _ in range(1, ends))
            uvs.extend(uv(i, j) for j in range(cols - 1, -1, -1))
            uvs.extend(uv(i, 0) for _ in range(1, ends))
        t = 0.5 * thick(i)
        pts = []
        for j in range(cols):
            m, n = mid(i, j), normal(i, j)
            pts.append(_add(m, _mul(n, t)))
        mb, nb, ab = mid(i, cols - 1), normal(i, cols - 1), across
        for k in range(1, ends):
            a = math.pi * k / ends
            pts.append(_add(mb, _add(_mul(nb, t * math.cos(a)), _mul(ab, t * math.sin(a)))))
        for j in range(cols - 1, -1, -1):
            m, n = mid(i, j), normal(i, j)
            pts.append(_sub(m, _mul(n, t)))
        mf, nf = mid(i, 0), normal(i, 0)
        for k in range(1, ends):
            a = math.pi * k / ends
            pts.append(_add(mf, _add(_mul(nf, -t * math.cos(a)), _mul(across, -t * math.sin(a)))))
        ring = len(pts)
        verts.extend(pts)
    faces = []
    for i in range(rows - 1):
        a, b = i * ring, (i + 1) * ring
        for j in range(ring):
            jn = (j + 1) % ring
            faces.append((a + j, b + j, b + jn, a + jn))
    for i, first in ((0, True), (rows - 1, False)):
        base = i * ring
        centre = [sum(verts[base + j][k] for j in range(ring)) / ring for k in range(3)]
        verts.append(tuple(centre))
        if uv:
            uvs.append(tuple(sum(t[k] for t in uvs[base:base + ring]) / ring for k in range(2)))
        c = len(verts) - 1
        for j in range(ring):
            jn = (j + 1) % ring
            faces.append((c, base + j, base + jn) if first else (c, base + jn, base + j))
    if uv:
        return (verts, faces, None), uvs
    return verts, faces, None


def throw_layers(silhouette, radii, clear, y_range, layer, gap, folds, stagger=0.007, step=0.014,
                 cols=33):
    """Round 3 throw: the blanket folded in two. Two soft layers with half-round edges lie
    over the support; at the front the upper layer stops `stagger` short, so the double
    edge reads; at the back a rounded fold joins them. folds() moves both layers together."""
    base = fillet_profile(silhouette, radii)
    path = resample([(x, z, -nx, -nz) for x, z, nx, nz in base], step)
    total = path[-1][4]
    rows = len(path)
    y0, y1 = y_range

    def at(s):
        s = min(max(s, 0.0), total)
        i = min(int(s / total * (rows - 1)), rows - 2)
        a, b = path[i], path[i + 1]
        u = 0.0 if b[4] == a[4] else (s - a[4]) / (b[4] - a[4])
        n = _unit2(a[2] + (b[2] - a[2]) * u, a[3] + (b[3] - a[3]) * u)
        return a[0] + (b[0] - a[0]) * u, a[1] + (b[1] - a[1]) * u, n[0], n[1]

    def sample(j, i, front):
        frac = j / (cols - 1)
        y = (front + (y1 - front) * frac)
        share = (y - y0) / (y1 - y0)
        s0, s1 = folds.ends(share, total)
        s = s0 + (s1 - s0) * i / (rows - 1)
        x, z, nx, nz = at(s)
        lift, dy = folds.edge_wave(s, share)
        # (point, normal, outward offset, fibre coordinates across and along the cloth)
        return x, y + dy, z, nx, nz, folds(s, y, share, x, z, nz) + lift, y - y0, s

    grid = {}
    for name, offset, front in (("under", clear + 0.5 * layer, y0),
                                ("over", clear + 1.5 * layer + gap, y0 + stagger)):
        cells = [[sample(j, i, front) for j in range(cols)] for i in range(rows)]
        grid[name] = (cells, offset)

    def taper(i):
        e = min(i, rows - 1 - i) / 3.0
        return layer * (0.45 + 0.55 * min(1.0, e) ** 0.5)

    meshes, uvs = [], []
    for name in ("under", "over"):
        cells, offset = grid[name]

        def mid(i, j, cells=cells, offset=offset):
            x, y, z, nx, nz, w = cells[i][j][:6]
            return (x + nx * (offset + w), y, z + nz * (offset + w))

        def normal(i, j, cells=cells):
            return (cells[i][j][3], 0.0, cells[i][j][4])

        def fibre(i, j, cells=cells):
            return (cells[i][j][6], cells[i][j][7])

        mesh, uv = _stadium_sheet(mid, normal, (0.0, 1.0, 0.0), taper, rows, cols, uv=fibre)
        meshes.append(mesh)
        uvs.extend(uv)
    # Rounded fold along the back edge covering both layers.
    cells, _ = grid["under"]
    radius = layer + 0.5 * gap
    fold_path, hints = [], []
    for i in range(rows):
        x, y, z, nx, nz, w = cells[i][cols - 1][:6]
        o = clear + layer + 0.5 * gap + w
        fold_path.append((x + nx * o, y1 - 0.35 * radius, z + nz * o))
        hints.append((nx, 0.0, nz))
    fold = tube(fold_path, hints, lambda i: max(0.45, min(1.0, min(i, rows - 1 - i) / 3.0)) ** 0.5 * radius,
                10, closed=False)
    meshes.append((fold[0], fold[1], None))
    for i in range(rows):
        uvs.extend([(y1 - y0, cells[i][cols - 1][7])] * 10)
    hem = []
    cells, offset = grid["over"]
    for j in range(cols):
        x, y, z, nx, nz, w = cells[rows - 1][j][:6]
        hem.append((x + nx * (offset + w + 0.5 * layer), y, z + nz * (offset + w + 0.5 * layer)))
    probe = []
    cells, offset = grid["under"]
    for i in range(rows):
        for j in range(0, cols, 2):
            x, y, z, nx, nz, w = cells[i][j][:6]
            o = offset + w - 0.5 * taper(i)
            probe.append(((x + nx * o, y, z + nz * o), (nx, 0.0, nz)))
    return merge(meshes), hem, probe, uvs


# ---------------------------------------------------------------- control dimensions
OVERLAP = 0.0005  # contact pieces interpenetrate slightly instead of sharing coplanar faces

ISLAND = dict(x=ISLAND_ZONE[0], y=ISLAND_ZONE[1], height=0.92, slab=0.06, panel=0.06,
              joint=0.002, overhang=0.30, back_set=0.03, end_overhang=0.03, kick=0.10,
              kick_set=0.07, boards=4, board_gap=0.004, board_t=0.02, board_reveal=0.003,
              stone_r=0.004, oak_r=0.0015)

SOFA = dict(x=(-0.58, 2.38), y=(3.02, 4.40), plinth=0.07, plinth_set=0.045, arm_w=0.23,
            arm_top=0.52, deck_top=0.20, rail_front=4.232, rail_top=0.56, seat_back=4.195,
            seat_t=0.175, cushion_gap=0.008, back_t=0.20, back_h=0.36, back_tilt=13.0,
            back_front=3.995, back_base=0.36)

TABLE = dict(centre=TABLE_TARGET, half=(0.58, 0.34), plan_r=0.24, top=0.40, thick=0.04,
             legs=(0.40, 0.17), leg_r=(0.017, 0.022), foot_r=0.020, foot_h=0.014)

# Visible front edge of the coffee table: round 1 (A) against round 2 (B), see NOTES Round 2.
# (arris radius, undercut height); B keeps 40 mm but shows a 19 mm vertical band, not 7 mm.
TABLE_EDGE = {"A": (0.010, 0.022), "B": (0.005, 0.016)}
TABLE_EDGE_STYLE = "B"
HIDDEN = 3.4  # m, nearest camera distance to parts that stay under the table top


def _density(spine, rho, spacing=0.045):
    m = max(4, arc_segments(rho + 0.01, 0.5 * math.pi))
    q = (max(0, math.ceil(2 * spine[0] / spacing) - 1), max(0, math.ceil(2 * spine[1] / spacing) - 1))
    return m, q


def _part(parts, name, group, material, mesh, **kw):
    v, f, n = mesh
    rec = dict(name=PREFIX + name, object=PREFIX + kw.pop("obj", name), group=group,
               material=material, verts=v, faces=f, normals=n)
    rec.update(dict(floor=False, support=None, soft=False, solid=None, color=None, welt=False))
    rec.update(kw)
    parts.append(rec)
    return rec


def _translate(mesh, d):
    v, f, n = mesh
    return [_add(p, d) for p in v], f, n


# ---------------------------------------------------------------- island (finish + home)
def island_parts(parts):
    d = ISLAND
    (x0, x1), (y0, y1), top = d["x"], d["y"], d["height"]
    inner = x1 - d["panel"] - d["joint"]          # slab end and carcass end, 2 mm joint
    under = top - d["slab"]
    cy0 = y0 + d["overhang"] + d["board_t"]       # carcass front behind the seating overhang
    cy1 = y1 - d["back_set"]
    cx0 = x0 + d["end_overhang"]
    mesh, solid = hard_box((x0, y0, under), (inner, y1, top), d["stone_r"])
    _part(parts, "island_top", "island", "stone", mesh, solid=solid, support=PREFIX + "island_carcass")
    mesh, solid = hard_box((x1 - d["panel"], y0, 0.0), (x1, y1, top), d["stone_r"])
    _part(parts, "island_waterfall", "island", "stone", mesh, solid=solid, floor=True)
    mesh, solid = hard_box((cx0, cy0, d["kick"]), (inner, cy1, under + OVERLAP), d["oak_r"])
    _part(parts, "island_carcass", "island", "oak", mesh, solid=solid, support=PREFIX + "island_kick")
    count, gap = d["boards"], d["board_gap"]
    width = (inner - cx0 - (count - 1) * gap) / count
    for i in range(count):
        bx = cx0 + i * (width + gap)
        mesh, solid = hard_box((bx, y0 + d["overhang"], d["kick"] + 0.003),
                               (bx + width, cy0 + OVERLAP, under - d["board_reveal"]), d["oak_r"])
        _part(parts, "island_front_%d" % (i + 1), "island", "oak", mesh, obj="island_fronts",
              solid=solid, mount=PREFIX + "island_carcass")
    ks = d["kick_set"]
    mesh, solid = hard_box((cx0 + ks, cy0 + ks, 0.0), (inner - ks, cy1 - ks, d["kick"] + OVERLAP), 0.002)
    _part(parts, "island_kick", "island", "aluminum", mesh, solid=solid, floor=True)


# ---------------------------------------------------------------- sofa (home)
def _seat_dent(cx, cy, depth, sigma, seam_z, height):
    def warp(v):
        w = min(1.0, max(0.0, (v[2] - seam_z) / (height - seam_z)))
        g = math.exp(-((v[0] - cx) ** 2 + (v[1] - cy) ** 2) / (2.0 * sigma * sigma))
        return (v[0], v[1], v[2] - depth * g * w)
    return warp


def _sag(depth, a, b, height):
    """Compress one seat: the top sinks most at the front middle, the base stays flat."""
    def warp(v):
        across = max(0.0, 1.0 - (v[0] / a) ** 2)
        front = min(1.0, max(0.25, 0.55 - 0.45 * v[1] / b))
        return (v[0], v[1], v[2] - depth * across * front * max(0.0, v[2]) / height)
    return warp


def _imprint(cx, cy, depth, spread, angle, seam_z, height, front_sag, front_y, edge=0.16):
    """Round 3 load print on the near seat: an oval hollow turned by `angle`, deeper at its
    back end (skew along the long axis), plus the front roll pressed down in front of it,
    so the cushion's front edge line dips where somebody sat. The base stays flat."""
    ca, sa = math.cos(angle), math.sin(angle)

    def warp(v):
        x, y, z = v
        a = (x - cx) * ca + (y - cy) * sa
        b = -(x - cx) * sa + (y - cy) * ca
        skew = 1.0 + 0.45 * math.tanh(a / 0.10)
        g = math.exp(-0.5 * ((a / spread[0]) ** 2 + (b / spread[1]) ** 2)) * skew / 1.45
        top = min(1.0, max(0.0, (z - seam_z) / (height - seam_z)))
        lift = max(0.0, z) / height
        front = min(1.0, max(0.0, (front_y - y) / 0.12))
        sag = front_sag * math.exp(-0.5 * ((x - cx) / edge) ** 2) * front * lift
        return (x, y, z - depth * g * top - sag)
    return warp


def _slump(sag, belly, a, half_h, thick):
    """Under-filled back cushion: the top edge drops in the middle, the face bellies out."""
    def warp(v):
        across = max(0.0, 1.0 - (v[0] / a) ** 2)
        t = min(1.0, max(0.0, (v[1] + half_h) / (2.0 * half_h)))
        return (v[0], v[1] - sag * across * t ** 3,
                v[2] + belly * across * math.sin(math.pi * t) * max(0.0, v[2]) / thick)
    return warp


def _chain(*warps):
    warps = [w for w in warps if w]
    if not warps:
        return None

    def warp(v):
        for w in warps:
            v = w(v)
        return v
    return warp


PUCKER = dict(amp=0.0022, wave=0.075, width=0.018, phase=0.0)


def _soft(parts, name, lo, hi, rho, seams, material="textile", support=None, obj=None, warp=None,
          rot=None, spacing=0.045, pucker=PUCKER, **section):
    """Axis-aligned soft block between lo and hi (before bulge and crown)."""
    spine = (0.5 * (hi[0] - lo[0]) - rho, 0.5 * (hi[1] - lo[1]) - rho)
    sec, idx, bump = cushion_section(rho, min(spine), hi[2] - lo[2], seam_bottom=seams[0],
                                     seam_top=seams[1], **section)
    m, q = _density(spine, rho, spacing)
    centre = (0.5 * (lo[0] + hi[0]), 0.5 * (lo[1] + hi[1]), lo[2])
    body, welts, solid = soft_block(spine, sec, idx, m, q, rot=rot, loc=centre, warp=warp, bump=bump,
                                    pucker=pucker)
    rec = _part(parts, name, "sofa", material, body, soft=True, solid=solid, support=support,
                obj=obj or name)
    if welts:
        _part(parts, name + "_welt", "sofa", material, merge(welts), soft=True, welt=True,
              mount=rec["name"])
    return rec


def press(mesh, solid, allowance=0.008, keep=0.15):
    """Flatten a soft part onto the seat below: whatever sinks deeper than allowance is
    squeezed to a contact patch, so a leaning cushion compresses instead of clipping."""
    out = []
    for v in mesh[0]:
        top = top_height(solid, v[0], v[1])
        if top is not None and v[2] < top - allowance:
            floor = top - allowance
            v = (v[0], v[1], floor + (v[2] - floor) * keep)
        out.append(v)
    return out, mesh[1], mesh[2]


def slide(meshes, solid, target, direction=(0.0, 1.0, 0.0), reach=0.08):
    """Shift soft meshes along direction until they press target metres into solid."""
    probe = [v for m in meshes for v in m[0][::3]]

    def depth(t):
        return max(inside(solid, _add(v, _mul(direction, t))) for v in probe)

    lo, hi = -reach, reach
    if depth(lo) > target or depth(hi) < target:
        raise ValueError("contact bracket does not contain the target depth")
    for _ in range(30):
        mid = 0.5 * (lo + hi)
        if depth(mid) < target:
            lo = mid
        else:
            hi = mid
    return _mul(direction, hi)


# Round 3: load print on seat R, local metres from its centre (x right, y toward the back).
IMPRINT = dict(centre=(-0.13, -0.10), depth=0.026, spread=(0.12, 0.08), angle=28.0, front_sag=0.007)


# Round 2: one silhouette, uneven filling. L back is over-stuffed, R back is softer, leans
# further and slumps; the left seat section has sunk where somebody usually sits.
BACKS = {"L": dict(tilt=13.0, crown=0.026, bulge=0.012, roll_top=(0.05, 0.034), sag=0.0, belly=0.0),
         "R": dict(tilt=15.5, crown=0.011, bulge=0.006, roll_top=(0.045, 0.026), sag=0.014, belly=0.006)}


def sofa_parts(parts):
    d = SOFA
    (x0, x1), (y0, y1), base = d["x"], d["y"], d["plinth"]
    s = d["plinth_set"]
    mesh, solid = hard_box((x0 + s, y0 + s, 0.0), (x1 - s, y1 - 0.04, base + OVERLAP), 0.004, plan_r=0.012)
    _part(parts, "sofa_plinth", "sofa", "oak", mesh, solid=solid, floor=True)
    plinth = PREFIX + "sofa_plinth"
    aw = d["arm_w"]
    for side, (a0, a1) in (("L", (x0, x0 + aw)), ("R", (x1 - aw, x1))):
        _soft(parts, "sofa_arm_" + side, (a0, y0, base), (a1, y1, d["arm_top"]), 0.05, (False, True),
              support=plinth, bulge=0.010, roll_bottom=(0.024, 0.022), roll_top=(0.042, 0.026),
              crown=0.014, pucker=dict(PUCKER, phase=1.3 if side == "L" else 0.4))
    ix0, ix1 = x0 + aw + 0.004, x1 - aw - 0.004
    # Deck and rail are almost hidden: coarser rings, same silhouette.
    _soft(parts, "sofa_deck", (ix0, y0, base), (ix1, d["rail_front"] - 0.004, d["deck_top"]), 0.03,
          (False, True), support=plinth, bulge=0.004, roll_bottom=(0.015, 0.012),
          roll_top=(0.025, 0.012), crown=0.006, spacing=0.07)
    _soft(parts, "sofa_back_rail", (ix0, d["rail_front"], base), (ix1, y1, d["rail_top"]), 0.03,
          (False, False), support=plinth, bulge=0.004, roll_bottom=(0.015, 0.012),
          roll_top=(0.04, 0.03), crown=0.008, spacing=0.09, pucker=None)
    width = 0.5 * (ix1 - ix0 - d["cushion_gap"])
    seat_lo = d["deck_top"] - 0.004
    # Fuller edges: more boxing bulge and a deeper bottom roll that tucks into the deck,
    # which leaves a shadowed wedge at the contact instead of a ruled line.
    section = dict(bulge=0.013, roll_bottom=(0.034, 0.022), roll_top=(0.056, 0.034), crown=0.016)
    seam_z = d["seat_t"] - section["crown"] - section["roll_top"][1]
    seats = {}
    for side, (a0, a1) in (("L", (ix0, ix0 + width)), ("R", (ix1 - width, ix1))):
        rot = None
        lo, hi = (a0, y0, seat_lo), (a1, d["seat_back"], seat_lo + d["seat_t"])
        a, b = 0.5 * (a1 - a0), 0.5 * (hi[1] - lo[1])
        if side == "L":
            # The section somebody uses: a sitting hollow and a sunk front middle.
            warp = _chain(_seat_dent(-0.15, -0.16, 0.016, 0.17, seam_z, d["seat_t"]),
                          _sag(0.012, a, b, d["seat_t"]))
        else:
            # The right seat has been pulled forward a few millimetres and turned slightly.
            lo, hi = (a0, y0 - 0.002, seat_lo), (a1, d["seat_back"] - 0.002, seat_lo + d["seat_t"])
            rot = rotation(rz=math.radians(0.35))
            # Round 3: the seat nearest the camera keeps one asymmetric load print.
            warp = _imprint(*IMPRINT["centre"], IMPRINT["depth"], IMPRINT["spread"],
                            math.radians(IMPRINT["angle"]), seam_z, d["seat_t"],
                            IMPRINT["front_sag"], -b + 0.12) if IMPRINT else None
        near = side == "R" and IMPRINT
        seats[side] = _soft(parts, "sofa_seat_" + side, lo, hi, 0.06, (True, True),
                            support=PREFIX + "sofa_deck", warp=warp, rot=rot,
                            pucker=dict(PUCKER, phase=2.1 if side == "L" else 0.0),
                            spacing=0.035 if near else 0.045,
                            **dict(section, plateau=16 if near else 8))
    rail = next(p for p in parts if p["name"] == PREFIX + "sofa_back_rail")["solid"]
    t, h, rho = d["back_t"], d["back_h"], 0.06
    backs = {}
    for side, (a0, a1) in (("L", (ix0, ix0 + width)), ("R", (ix1 - width, ix1))):
        cfg = BACKS[side]
        rot = rotation(rx=math.radians(90.0 - cfg["tilt"]))
        spine = (0.5 * (a1 - a0) - rho, 0.5 * h - rho)
        sec, idx, bump = cushion_section(rho, min(spine), t, bulge=cfg["bulge"], roll_bottom=(0.03, 0.02),
                                         roll_top=cfg["roll_top"], crown=cfg["crown"])
        m, q = _density(spine, rho)
        warp = _slump(cfg["sag"], cfg["belly"], spine[0] + rho, 0.5 * h, t) if cfg["sag"] else None
        loc = (0.5 * (a0 + a1), d["back_front"], d["back_base"] - 0.005)
        body, welts, solid = soft_block(spine, sec, idx, m, q, rot=rot, loc=loc, pre=(0.0, 0.5 * h, -t),
                                        bump=bump, warp=warp, pucker=dict(PUCKER, phase=0.7 * len(backs)))
        # Each back is slid onto the rail until it presses 6 mm into it, then its lower
        # edge is squeezed onto the seat it stands on.
        shift = slide([body] + welts, rail, 0.006)
        seat = seats[side]["solid"]
        body = press(_translate(body, shift), seat)
        welts = [press(_translate(w, shift), seat) for w in welts]
        solid["loc"] = _add(solid["loc"], shift)
        rec = _part(parts, "sofa_back_" + side, "sofa", "textile", body, soft=True, solid=solid,
                    leans=[seats[side]["name"], PREFIX + "sofa_back_rail"])
        _part(parts, "sofa_back_%s_welt" % side, "sofa", "textile", merge(welts), soft=True,
              welt=True, mount=rec["name"])
        backs[side] = rec
    return dict(seats=seats, backs=backs)


# ---------------------------------------------------------------- coffee table (home)
def table_parts(parts):
    d = TABLE
    (cx, cy), (hx, hy), pr = d["centre"], d["half"], d["plan_r"]
    top, z0 = d["top"], d["top"] - d["thick"]
    spine = (hx - pr, hy - pr)
    e = min(spine)
    # Eased top arris over a vertical band; the undercut below makes the slab read thin
    # from the camera height. Every corner is filleted so highlights stay soft.
    arris, under = TABLE_EDGE[TABLE_EDGE_STYLE]
    sec = fillet_profile([(-e, z0), (pr - under, z0), (pr, z0 + under), (pr, top), (-e, top)],
                         [0.0, 0.0015, 0.0015, arris, 0.0])
    mesh = transform(sweep(spine, sec), loc=(cx, cy, 0.0))
    legs = []
    (lx, ly), (r0, r1) = d["legs"], d["leg_r"]
    fr, fh = d["foot_r"], d["foot_h"]
    for i, (sx, sy) in enumerate(((-1, -1), (1, -1), (1, 1), (-1, 1)), 1):
        p = (cx + sx * lx, cy + sy * ly, 0.0)
        leg = fillet_profile([(0.0, 0.006), (r0, 0.006), (r1, z0 + OVERLAP), (0.0, z0 + OVERLAP)],
                             [0.0, 0.002, 0.003, 0.0], HIDDEN)
        foot = fillet_profile([(0.0, 0.0), (fr, 0.0), (fr, fh), (0.0, fh)], [0.0, 0.002, 0.0015, 0.0], HIDDEN)
        _part(parts, "table_foot_%d" % i, "table", "aluminum",
              transform(sweep((0.0, 0.0), foot, distance=HIDDEN), loc=p),
              obj="table_legs", floor=True, solid=solid_info((0.0, 0.0), foot, loc=p))
        rec = _part(parts, "table_leg_%d" % i, "table", "oak",
                    transform(sweep((0.0, 0.0), leg, distance=HIDDEN), loc=p),
                    obj="table_legs", mount=PREFIX + "table_foot_%d" % i,
                    solid=solid_info((0.0, 0.0), leg, loc=p))
        legs.append(rec["name"])
    return _part(parts, "table_top", "table", "oak", mesh, support=legs,
                 solid=solid_info(spine, sec, loc=(cx, cy, 0.0)))


# ---------------------------------------------------------------- household details (home)
def top_height(solid, x, y):
    """World z of the upper face of a soft sweep at (x, y), or None beyond its top seam."""
    local = _sub((x, y, 0.0), solid["loc"])
    if solid["rot"] is not None:
        local = _apply(_transpose(solid["rot"]), local)
    local = _sub(local, solid["pre"])
    sx, sy = solid["spine"]
    dx, dy = abs(local[0]) - sx, abs(local[1]) - sy
    h = math.hypot(max(dx, 0.0), max(dy, 0.0)) if (dx > 0 or dy > 0) else max(dx, dy)
    bump = solid.get("bump")
    if bump and h <= bump["edge"]:
        return bump["level"] + bump_height(bump, local[0], local[1]) + solid["loc"][2] + solid["pre"][2]
    sec = solid["section"]
    start = max(range(len(sec)), key=lambda i: (sec[i][0], -i)) + 1
    top = sec[start - 1:]
    for (h1, z1), (h2, z2) in zip(top, top[1:]):
        if h2 <= h <= h1 and h1 > h2:
            z = z1 + (z2 - z1) * (h - h1) / (h2 - h1)
            return z + solid["loc"][2] + solid["pre"][2]
    return None


class Folds:
    """Outward cloth displacement for the throw: conform to the seat, gravity folds below.

    style "waves" is the round 1 sine (five equal folds); "gravity" (round 2) gathers the
    hanging part into three folds that start at the welt; "short" (round 3) keeps the bend
    over the welt taut and lets only two short folds of different width form near the hem.
    A fold takes up cloth, so the hem rises above it."""

    def __init__(self, rng, seat, seat_z, s_corner, hem, start_slant, width, style="gravity", edge=None):
        self.seat, self.seat_z, self.style, self.width, self.edge = seat, seat_z, style, width, edge
        self.s_corner, self.hem, self.start_slant = s_corner, hem, start_slant
        self.phase = rng.uniform(0.0, 2.0 * math.pi)
        self.phase2 = rng.uniform(0.0, 2.0 * math.pi)
        self.wave = rng.uniform(0.115, 0.135)
        # (centre as share of the width, half width m, depth m)
        self.folds = [(0.15 + rng.uniform(-0.02, 0.02), 0.045, 0.015),
                      (0.45 + rng.uniform(-0.03, 0.03), 0.080, 0.024),
                      (0.78 + rng.uniform(-0.02, 0.02), 0.110, 0.031)]
        if style == "short":
            self.folds = [(0.30 + rng.uniform(-0.02, 0.02), 0.042, 0.016),
                          (0.68 + rng.uniform(-0.02, 0.02), 0.095, 0.024)]

    def edge_wave(self, s, share):
        """Round 4: one large wave of the visible front edge. It crests where the cloth
        leaves the seat for the arm, carries over the arm and dies out down the hanging
        part; it lifts the edge band off the support and swings it slightly forward. Both
        layers take the same offset, so thickness and fibre direction stay as they were."""
        e = self.edge
        if not e:
            return 0.0, 0.0
        if s <= e["crest"]:
            env = math.exp(-0.5 * ((s - e["crest"]) / e["rise"]) ** 2)
        else:
            env = math.exp(-(s - e["crest"]) / e["fall"])
        if s > self.s_corner:
            env *= math.exp(-(s - self.s_corner) / e["hang"])
        band = max(0.0, 1.0 - share / e["reach"]) ** 2
        return e["lift"] * env * band, -e["shift"] * env * band

    def gathered(self, y, hang):
        if self.style == "short":
            # Taut over the bend, folds only in the lower 45 % of the drop.
            hang = max(0.0, (hang - 0.55) / 0.45)
        out = 0.0
        for share, half, depth in self.folds:
            t = (y - share * self.width) / (half * (0.6 + 0.4 * hang))
            if abs(t) < 1.0:
                out += depth * hang ** 1.2 * (1.0 - t * t) ** 2
        return out

    def ends(self, frac, total):
        self.total = total
        end = total - self.hem(frac)
        if self.style in ("gravity", "short"):
            # A fold uses cloth: the hem rises by about the depth of the fold above it.
            end -= 1.2 * self.gathered(frac * self.width, 1.0)
        return self.start_slant * frac, end

    def __call__(self, s, y, frac, x, z, nz):
        lift = 0.0
        if s < self.s_corner and nz > 0.9999 and z < self.seat_z + 0.05:
            surf = top_height(self.seat, x, y)
            if surf is not None:
                lift = max(0.0, surf - self.seat_z)
        ripple = 0.003 * 0.5 * (1.0 + math.sin(2.0 * math.pi * y / 0.19 + self.phase2))
        hang = min(1.0, max(0.0, (s - self.s_corner) / 0.30))
        if self.style == "short":
            # Short folds follow each column's own drop, so they reach the hem everywhere.
            end = self.ends(frac, self.total)[1]
            hang = min(1.0, max(0.0, (s - self.s_corner) / max(end - self.s_corner, 1e-6)))
            # Loose cloth ripples only where it lies on the seat; over the arm it is pulled taut.
            on_seat = nz > 0.9999 and z < self.seat_z + 0.05
            ripple = ripple if on_seat else 0.0
        if self.style == "waves":
            fold = 0.5 * (1.0 + math.sin(2.0 * math.pi * y / self.wave + self.phase
                                         + 2.6 * (s - self.s_corner)))
            return lift + (1.0 - hang ** 1.4) * ripple + (0.0015 + 0.021 * hang ** 1.4) * fold
        return lift + (1.0 - hang) * ripple + self.gathered(frac * self.width, hang)


def wrap_corner(p_in, centre, radius, p_out):
    """Corner point whose fillet of `radius` coincides with a circle (welt cord) that lies on
    the right of the path p_in -> corner -> p_out, so the cloth rolls over the cord."""
    def tangent(p, sign):
        dx, dy = centre[0] - p[0], centre[1] - p[1]
        d = math.hypot(dx, dy)
        a = math.atan2(dy, dx) + sign * math.asin(radius / d)
        return math.cos(a), math.sin(a)

    u1 = tangent(p_in, 1.0)
    u3 = tangent(p_out, -1.0)
    det = u1[0] * (-u3[1]) + u3[0] * u1[1]
    t = ((p_out[0] - p_in[0]) * (-u3[1]) + u3[0] * (p_out[1] - p_in[1])) / det
    return (p_in[0] + u1[0] * t, p_in[1] + u1[1] * t)


def _welt_centre(parts, name, side, y_range):
    """Outermost centre-line point (x, z) of a welt cord on one side of an arm."""
    v = next(p for p in parts if p["name"] == name)["verts"]
    rings = [[sum(v[i + j][k] for j in range(10)) / 10 for k in range(3)] for i in range(0, len(v), 10)]
    near = [c for c in rings if y_range[0] <= c[1] <= y_range[1]]
    pick = max(near, key=lambda c: c[0]) if side > 0 else min(near, key=lambda c: c[0])
    return (pick[0], max(c[2] for c in near))


THROW_STYLE = "short"  # "gravity" is round 2, "waves" round 1 (comparisons in NOTES)
# Round 4: one large wave of the front edge band (front 36 % of the width); None = round 3.
THROW_WAVE = dict(lift=0.028, shift=0.030, reach=0.36, rise=0.13, fall=0.40, hang=0.12)
THROW_LAYERS = True    # False rebuilds the round 2 single slab for the before/after check


def throw_parts(parts, seed, sofa):
    """Folded throw over the right arm. It rests on the seat crown, rolls over the inner cord,
    crosses the arm top and breaks over the outer cord in one wide taut bend that touches
    the cord, then drops along the bulging boxing into two short uneven folds."""
    d = SOFA
    rng = _rng(seed, "throw")
    a0, a1 = d["x"][1] - d["arm_w"], d["x"][1]
    seat = sofa["seats"]["R"]["solid"]
    arm = next(p for p in parts if p["name"] == PREFIX + "sofa_arm_R")["solid"]
    y_range = (3.16, 3.78)
    seat_z = 0.356
    thickness, clear, cord = 0.016, 0.0015, 0.0042
    welt_in = _welt_centre(parts, PREFIX + "sofa_arm_R_welt", -1, y_range)
    welt_out = _welt_centre(parts, PREFIX + "sofa_arm_R_welt", 1, y_range)
    sx, rho = arm["spine"][0], d["arm_w"] / 2 - arm["spine"][0]
    bulge = 0.010
    face_in, face_out = arm["loc"][0] - sx - rho - bulge, arm["loc"][0] + sx + rho + bulge
    mid_z = arm["loc"][2] + 0.5 * (d["arm_top"] - d["plinth"])
    top = d["arm_top"]
    rise = (face_in + 0.0012, seat_z)
    shoulder_in = (a0 + 0.045, top)
    contact = (face_out, mid_z)
    if THROW_STYLE == "short":
        # One wide bend (R 40 mm) whose arc passes 0.5 mm outside the outer cord.
        bend = 0.040
        drop = (welt_out[0] + cord, welt_out[1])
        lean = (contact[0] - drop[0]) / (contact[1] - drop[1])
        corner = (drop[0] + lean * (top - drop[1]), top)
        centre = (corner[0] - bend, top - bend)
        if math.dist(centre, welt_out) > bend - cord + 0.001:
            raise ValueError("throw bend does not clear the outer welt")
        silhouette = [(1.66, seat_z), rise, wrap_corner(rise, welt_in, cord, shoulder_in), shoulder_in,
                      corner, contact, (face_out, 0.06)]
        radii = [0.0, 0.016, cord, 0.025, bend, 0.05, 0.0]
    else:
        shoulder_out = (a1 - 0.045, top)
        silhouette = [(1.66, seat_z), rise, wrap_corner(rise, welt_in, cord, shoulder_in), shoulder_in,
                      shoulder_out, wrap_corner(shoulder_out, welt_out, cord, contact), contact,
                      (face_out, 0.06)]
        radii = [0.0, 0.016, cord, 0.025, 0.025, cord, 0.05, 0.0]
    base = fillet_profile(silhouette, radii)
    acc, s_corner = 0.0, 0.0
    for a, b in zip(base, base[1:]):
        acc += math.hypot(b[0] - a[0], b[1] - a[1])
        # The hanging part starts where the path has rolled over the outer cord.
        if b[0] > arm["loc"][0] and b[1] <= welt_out[1] + 0.002 and s_corner == 0.0:
            s_corner = acc
    width = y_range[1] - y_range[0]
    # Arc length where the cloth leaves the seat for the arm: crest of the edge wave.
    acc, crest = 0.0, 0.0
    for a, b in zip(base, base[1:]):
        if b[1] > seat_z + 0.005:
            break
        acc += math.hypot(b[0] - a[0], b[1] - a[1])
        crest = acc
    edge = dict(THROW_WAVE, crest=crest) if THROW_WAVE and THROW_LAYERS else None
    folds = Folds(rng, seat, seat_z, s_corner, lambda f: 0.20 + 0.07 * f - 0.06, 0.06, width,
                  THROW_STYLE, edge)
    colour = (0.20, 0.068, 0.036, 1.0)
    drapes = [sofa["seats"]["R"]["name"], PREFIX + "sofa_arm_R"]
    if not THROW_LAYERS:
        mesh = drape(silhouette, radii, 0.5 * thickness + clear, y_range, thickness, folds)
        rows = len(mesh[0]) // 2 // 49
        _part(parts, "throw", "detail", PREFIX + "fabric", mesh, soft=True, color=colour,
              drapes=drapes, grid=(rows, 48))
        return
    layer, gap = 0.0072, 0.0006
    mesh, hem, probe, uvs = throw_layers(silhouette, radii, clear, y_range, layer, gap, folds)
    _part(parts, "throw", "detail", PREFIX + "fabric", mesh, soft=True, color=colour, drapes=drapes,
          hem=hem, probe=probe, layers=(layer, gap), uv=uvs, wave=edge)


def _book(parts, name, size, centre, yaw, z, cover):
    w, dp, h = size
    rot = rotation(rz=math.radians(yaw))
    board = 0.0025
    pieces = []
    for lo, hi in (((-w / 2, -dp / 2, 0.0), (w / 2, dp / 2, board)),
                   ((-w / 2, -dp / 2, h - board), (w / 2, dp / 2, h)),
                   ((-w / 2, -dp / 2, 0.0), (-w / 2 + board, dp / 2, h))):
        pieces.append(hard_box(lo, hi, 0.0008)[0])
    cover_mesh = transform(merge(pieces), rot, (centre[0], centre[1], z))
    block = hard_box((-w / 2 + board - OVERLAP, -dp / 2 + 0.003, board - OVERLAP),
                     (w / 2 - 0.003, dp / 2 - 0.003, h - board + OVERLAP), 0.0006)[0]
    block = transform(block, rot, (centre[0], centre[1], z))
    rec = _part(parts, name, "detail", PREFIX + "fabric", cover_mesh, color=cover, obj=name)
    _part(parts, name + "_pages", "detail", PREFIX + "paper", block, obj=name, mount=rec["name"])
    rec["frame"] = (rot, (centre[0], centre[1], z), size)
    return rec


def _book_point(book, u, v, w):
    rot, loc, _ = book["frame"]
    return _add(_apply(rot, (u, v, w)), loc)


def bookmark(parts, top_book, under_book, table_z):
    """Ribbon marker: leaves the tail of the top book between the pages, drops over the
    edge of the book below and lies on the table toward the camera, slightly curled."""
    w2, d2, h2 = top_book["frame"][2]
    exit_ = _book_point(top_book, 0.03, -0.5 * d2 - 0.0012, 0.5 * h2)
    inside_ = _book_point(top_book, 0.03, -0.5 * d2 + 0.02, 0.5 * h2)
    rot1, loc1, (w1, d1, h1) = under_book["frame"]
    # Front edge of the lower book under the ribbon: solve its local u for this world x.
    u = (exit_[0] - loc1[0] + 0.5 * d1 * rot1[0][1]) / rot1[0][0]
    edge = _book_point(under_book, u, -0.5 * d1, h1)
    lip = (exit_[0], edge[1] - 0.0007, edge[2] + 0.0003)
    foot = (exit_[0] - 0.002, edge[1] - 0.0009, table_z + 0.0003)
    path2 = [(inside_[1], inside_[2]), (exit_[1], exit_[2]), (lip[1], lip[2] + 0.004), (lip[1], foot[2]),
             (foot[1] - 0.045, foot[2])]
    prof = fillet_profile(path2, [0.0, 0.004, 0.003, 0.004, 0.0], 0.6)
    # Only the run lying on the table curls sideways, so the strap stays flat on the
    # surfaces and on the vertical drop (its wide side faces the camera there).
    run = [p for p in prof if abs(p[1] - foot[2]) < 1e-9]
    start = run[0][0] if run else prof[-1][0]
    pts = []
    for yy, zz, _, _ in prof:
        f = max(0.0, (start - yy) / 0.045) if abs(zz - foot[2]) < 1e-9 else 0.0
        pts.append((exit_[0] - 0.004 * f - 0.010 * f * f, yy, zz))
    extra = [(pts[-1][0] - 0.010 * (k / 4.0) ** 2, pts[-1][1] - 0.006 * k, foot[2]) for k in range(1, 3)]
    pts += extra
    ribbon = tube(pts, [(1.0, 0.0, 0.0)] * len(pts), (0.003, 0.0002), 8, closed=False)
    return _part(parts, "bookmark", "detail", PREFIX + "fabric", (ribbon[0], ribbon[1], None),
                 color=(0.20, 0.022, 0.018, 1.0), soft=True, mount=top_book["name"])


def _handle_radius(count):
    """Flat ceramic strap, 12.4 x 7.6 mm, thickening toward both roots in the wall."""
    def radius(i):
        f = i / (count - 1)
        grow = 1.0 + 0.35 * max(0.0, 1.0 - min(f, 1.0 - f) / 0.18) ** 2
        return (0.0062 * grow, 0.0038 * grow)
    return radius


def books_and_mug(parts, table):
    top = TABLE["top"]
    b1 = _book(parts, "book_1", (0.29, 0.235, 0.030), (1.40, 2.09), 8.0, top - 0.0003,
               (0.030, 0.052, 0.060, 1.0))
    b1["support"] = table["name"]
    b2 = _book(parts, "book_2", (0.235, 0.165, 0.022), (1.43, 2.07), -6.5, top + 0.030 - 0.0006,
               (0.34, 0.20, 0.07, 1.0))
    b2["support"] = b1["name"]
    bookmark(parts, b2, b1, top)
    # Turned mug: recessed foot ring, rounded rim, inner fillet; the handle roots in the wall.
    body = fillet_profile([(0.0, 0.002), (0.031, 0.002), (0.034, 0.0), (0.039, 0.0), (0.041, 0.006),
                           (0.041, 0.094), (0.0365, 0.094), (0.0365, 0.009), (0.0, 0.009)],
                          [0.0, 0.001, 0.0008, 0.0008, 0.002, 0.0018, 0.0018, 0.006, 0.0])
    # Round 2 handle: an open D with a thumb rest, a flat strap section and swollen roots,
    # turned so its opening faces the camera. Both ends start mid-wall (36.5..41 mm).
    loop = fillet_profile([(0.0385, 0.075), (0.059, 0.083), (0.072, 0.071), (0.073, 0.041),
                           (0.061, 0.026), (0.0385, 0.022)], [0.0, 0.010, 0.014, 0.014, 0.010, 0.0])
    path = [(p[0], 0.0, p[1]) for p in loop]
    handle = tube(path, [(0.0, 1.0, 0.0)] * len(path), _handle_radius(len(path)), 14, closed=False)
    rot = rotation(rz=math.radians(-12.0))
    loc = (1.60, 1.84, top - 0.0003)
    mug = merge([sweep((0.0, 0.0), body), handle])
    _part(parts, "mug", "detail", PREFIX + "glaze", transform(mug, rot, loc), support=table["name"],
          solid=solid_info((0.0, 0.0), body, rot=rot, loc=loc))


def settle(verts, floor_z, solid, squish, y_free=-0.4, y_deep=0.4):
    """Drop a soft part onto floor_z, then slide it along +y until it presses squish metres
    into the solid it leans on (bisection on the measured section depth)."""
    tz = floor_z - min(v[2] for v in verts)
    probe = verts[::3]

    def depth(ty):
        return max(inside(solid, (v[0], v[1] + ty, v[2] + tz)) for v in probe)

    lo, hi = y_free, y_deep
    if depth(lo) > 0.0 or depth(hi) < squish:
        raise ValueError("settle bracket does not contain the contact")
    for _ in range(30):
        mid = 0.5 * (lo + hi)
        if depth(mid) < squish:
            lo = mid
        else:
            hi = mid
    return (0.0, hi, tz)


PILLOW_STYLE = "stuffed"  # "dome" is the compared alternative, see NOTES Round 2
# Round 3, the near light pillow B only: corner (+x, -y) is its lower outer corner.
# heights: per-corner tip shift along the pillow's height, quadrants (+,+) (-,+) (+,-) (-,-).
PILLOW_FACE_R3 = dict(bulge=1.22, back=0.82, corner=(1.0, -1.0), creases=(112.0, 150.0), depth=0.005,
                      width=0.008, length=0.19, heights=(0.007, -0.004, -0.006, 0.003))
# Round 4, same pillow: heavy low fold on the contact side (+x, the lowest corner after the
# roll), chop moved left and tips at clearly different heights, back pressed by the cushion.
PILLOW_FACE = dict(PILLOW_FACE_R3, heights=(0.008, -0.012, -0.006, 0.003), chop_at=-0.28, press=0.22,
                   fold=dict(at=-0.60, width=0.09, depth=0.010, belly=0.009, droop=0.008, side=1.0))


def pillow_parts(parts, seed, sofa):
    """Two scatter cushions of different size, turned and leaning unevenly."""
    rng = _rng(seed, "pillows")
    specs = (("pillow_A", "L", 0.48, 0.150, 0.62, 21.0, 9.0, 7.0, (0.050, 0.056, 0.031, 1.0)),
             ("pillow_B", "R", 0.40, 0.130, 1.66, 30.0, -22.0, -14.0, (0.40, 0.33, 0.24, 1.0)))
    for name, side, size, thick, x, lean, yaw, roll, colour in specs:
        rho = 0.035
        spine = (0.5 * size - rho, 0.5 * size - rho)
        sec, idx = pillow_section(rho, min(spine), thick)
        m, q = _density(spine, rho, spacing=0.04)
        rot = _matmul(rotation(rz=math.radians(yaw + rng.uniform(-0.5, 0.5))),
                      _matmul(rotation(rx=math.radians(90.0 - lean)), rotation(rz=math.radians(roll))))
        shape = pillow_shape(0.5 * size, thick, _rng(seed, name + "_shape"), PILLOW_STYLE,
                             chop=0.12 if name == "pillow_B" and PILLOW_STYLE == "stuffed" else 0.0,
                             face=PILLOW_FACE if name == "pillow_B" and PILLOW_STYLE == "stuffed" else None)
        body, welts, _ = soft_block(spine, sec, idx, m, q, rot=rot, loc=(x, 3.9, 0.6), warp=shape,
                                    pucker=dict(PUCKER, amp=0.0012, wave=0.06, phase=1.0))
        back = sofa["backs"][side]
        seat_z = top_height(sofa["seats"][side]["solid"], x, 3.9)
        every = merge([body] + [(w[0], w[1], None) for w in welts])
        delta = settle(every[0], seat_z - 0.008, back["solid"], 0.006)
        body = _translate(body, delta)
        welts = [_translate(w, delta) for w in welts]
        rec = _part(parts, name, "detail", PREFIX + "fabric", body, soft=True,
                    color=colour, leans=[sofa["seats"][side]["name"], back["name"]])
        _part(parts, name + "_welt", "detail", PREFIX + "fabric", merge(welts), soft=True, welt=True,
              color=colour, mount=rec["name"], obj=name)


# ---------------------------------------------------------------- round 2: console, relief, lamp
WALL_Y = 5.60
CONSOLE = dict(x=(0.12, 3.18), y=(5.02, 5.58), z=(0.22, 0.56), plan_r=0.018, edge_r=0.003,
               groove=(0.07, 0.006, 0.008), chamfer=0.016)


def console_parts(parts):
    """Built-in dark oak console on the back wall, identical in finish and home: one thin
    shadow groove 70 mm under the top and a milled 16 mm chamfer along the lower edge."""
    d = CONSOLE
    (x0, x1), (y0, y1), (z0, z1) = d["x"], d["y"], d["z"]
    pr, c = d["plan_r"], d["chamfer"]
    # The plan radius exceeds chamfer and groove depth, so every profile ring keeps round
    # corners and the analytic normals stay valid around the plan corners.
    assert pr > c and pr > d["groove"][2]
    spine = (0.5 * (x1 - x0) - pr, 0.5 * (y1 - y0) - pr)
    e, height = min(spine), z1 - z0
    gz, gh, gd = d["groove"]
    g0, g1 = height - gz - 0.5 * gh, height - gz + 0.5 * gh
    sec = fillet_profile([(-e, 0.0), (pr - c, 0.0), (pr, c), (pr, g0), (pr - gd, g0), (pr - gd, g1),
                          (pr, g1), (pr, height), (-e, height)],
                         [0.0, 0.002, 0.002, 0.0008, 0.0008, 0.0008, 0.0008, d["edge_r"], 0.0])
    centre = (0.5 * (x0 + x1), 0.5 * (y0 + y1), z0)
    mesh = transform(sweep(spine, sec), loc=centre)
    _part(parts, "console", "console", "oak", mesh, solid=solid_info(spine, sec, loc=centre),
          wall=WALL_Y)


# Wall relief, home only: matte planes stepped off the wall plus one muted bronze disc.
# (object, colour, centre x z, width height, corner radius, thickness, back face off the wall,
#  in-plane turn in degrees)
RELIEF_PLANES = (
    ("relief_linen", (0.40, 0.355, 0.28, 1.0), (0.98, 1.70), (1.02, 1.30), 0.030, 0.012, 0.010, 0.0),
    ("relief_charcoal", (0.032, 0.030, 0.029, 1.0), (1.62, 1.66), (0.34, 1.20), 0.170, 0.012, 0.026, 0.0),
    ("relief_clay", (0.30, 0.105, 0.05, 1.0), (1.22, 1.215), (0.86, 0.42), 0.210, 0.014, 0.040, -6.0),
    ("relief_charcoal", (0.032, 0.030, 0.029, 1.0), (2.08, 1.82), (0.05, 1.00), 0.025, 0.010, 0.018, 0.0),
)
# Round 3: layers stepped 4..18 mm apart (was up to 54 mm off the wall) so every plane casts a
# tight contact shadow on the one behind; each still stands on hidden pins.
RELIEF_DISC = dict(centre=(0.86, 1.92), radius=0.13, thick=0.012, back=0.030)
# Hidden standoffs: (x, z, back face off the wall of the part they carry, wall side)
RELIEF_PINS = ((0.65, 1.25, 0.010, None), (1.30, 1.25, 0.010, None), (0.65, 2.15, 0.010, None),
               (1.30, 2.15, 0.010, None), (1.62, 1.30, 0.026, None), (1.62, 2.02, 0.026, None),
               (2.08, 1.55, 0.018, None), (2.08, 2.10, 0.018, None),
               (1.00, 1.22, 0.040, 0.022), (1.40, 1.22, 0.040, 0.022), (0.86, 1.92, 0.030, 0.022))


def _wall_slab(centre, size, plan_r, thick, back, turn, edge=0.0025):
    w, h = size
    spine = (0.5 * w - plan_r, 0.5 * h - plan_r)
    e = min(spine)
    sec = fillet_profile([(-e, 0.0), (plan_r, 0.0), (plan_r, thick), (-e, thick)], [0.0, edge, edge, 0.0])
    rot = _matmul(rotation(rx=0.5 * math.pi), rotation(rz=math.radians(turn)))
    return transform(sweep(spine, sec), rot, (centre[0], WALL_Y - back, centre[1]))


def relief_parts(parts):
    for name, colour, centre, size, plan_r, thick, back, turn in RELIEF_PLANES:
        _part(parts, name + ("_bar" if size[0] < 0.1 else ""), "relief", PREFIX + "matte",
              _wall_slab(centre, size, plan_r, thick, back, turn), obj=name, color=colour, wall=WALL_Y)
    d = RELIEF_DISC
    _part(parts, "relief_disc", "relief", PREFIX + "bronze",
          _wall_slab(d["centre"], (2 * d["radius"],) * 2, d["radius"], d["thick"], d["back"], 0.0, 0.003),
          wall=WALL_Y)
    pins = []
    for x, z, back, front_of in RELIEF_PINS:
        # From the back of the part it carries to the wall (0.2 mm short) or to the plane behind.
        near = WALL_Y - back - OVERLAP
        far = WALL_Y - 0.0002 if front_of is None else WALL_Y - front_of + OVERLAP
        sec = fillet_profile([(0.0, 0.0), (0.02, 0.0), (0.02, far - near), (0.0, far - near)],
                             [0.0, 0.001, 0.001, 0.0], HIDDEN)
        pin = sweep((0.0, 0.0), sec, distance=HIDDEN)
        pins.append(transform(pin, rotation(rx=-0.5 * math.pi), (x, near, z)))
    _part(parts, "relief_pins", "relief", PREFIX + "matte", merge(pins), obj="relief_charcoal",
          color=RELIEF_PLANES[1][1], wall=WALL_Y)


LAMP = dict(centre=(2.64, 4.40), base=(0.058, 0.028), stem=0.008,
            cup=(0.058, 0.0555, 1.382, 1.396, 1.414), tube=(0.055, 0.0025, 1.85), socket=1.50)


def lamp_parts(parts):
    """Floor lamp body only: steel puck on the floor, slim stem, and a cup holder fixed to
    the stem in which the open opal tube stands (its rim rests on the cup floor, 0.5 mm of
    side play), centred near (2.64, 4.40, 1.63). The light belongs to unit 08; x <= 2.70."""
    d = LAMP
    cx, cy = d["centre"]
    (br, bh), sr = d["base"], d["stem"]
    co, ci, c0, floor, c1 = d["cup"]
    ro, wall, t1 = d["tube"]
    t0 = floor - OVERLAP
    base = fillet_profile([(0.0, 0.0), (br, 0.0), (br, bh), (0.0, bh)], [0.0, 0.002, 0.004, 0.0])
    stem = fillet_profile([(0.0, bh - OVERLAP), (sr, bh - OVERLAP), (sr, d["socket"]), (0.0, d["socket"])],
                          [0.0, 0.001, 0.003, 0.0])
    cup = fillet_profile([(0.0, c0), (co, c0), (co, c1), (ci, c1), (ci, floor), (0.0, floor)],
                         [0.0, 0.002, 0.0012, 0.0006, 0.001, 0.0])
    at = (cx, cy, 0.0)
    rec = _part(parts, "lamp_base", "lamp", "aluminum", transform(sweep((0.0, 0.0), base), loc=at),
                obj="lamp_body", floor=True, solid=solid_info((0.0, 0.0), base, loc=at))
    _part(parts, "lamp_stem", "lamp", "aluminum", transform(sweep((0.0, 0.0), stem), loc=at),
          obj="lamp_body", mount=rec["name"])
    _part(parts, "lamp_cup", "lamp", "aluminum", transform(sweep((0.0, 0.0), cup), loc=at),
          obj="lamp_body", mount=PREFIX + "lamp_stem", solid=solid_info((0.0, 0.0), cup, loc=at))
    ri, r = ro - wall, 0.5 * wall - 1e-4
    mid = 0.5 * (t0 + t1)
    loop = fillet_profile([(ro, mid), (ro, t1), (ri, t1), (ri, t0), (ro, t0), (ro, mid - 0.01)],
                          [0.0, r, r, r, r, 0.0])
    _part(parts, "lamp_diffuser", "lamp", PREFIX + "opal",
          transform(sweep((0.0, 0.0), loop[:-1], closed=True), loc=at), mount=PREFIX + "lamp_cup",
          ring=True, seat=(t0, ro))


# ---------------------------------------------------------------- plan
def plan(stage, seed=1729):
    """Every part for a stage. shell and drawing get nothing; finish the island and the
    console; home adds the sofa group, table, details, wall relief and floor lamp body."""
    if stage not in STAGES:
        raise ValueError("unknown stage %r" % (stage,))
    parts = []
    if stage in ("finish", "home"):
        island_parts(parts)
        console_parts(parts)
    if stage == "home":
        sofa = sofa_parts(parts)
        table = table_parts(parts)
        throw_parts(parts, seed, sofa)
        books_and_mug(parts, table)
        pillow_parts(parts, seed, sofa)
        relief_parts(parts)
        lamp_parts(parts)
    return parts


# ---------------------------------------------------------------- Blender adapter
# Accent surfaces the shared library does not cover. Values are scene-linear socket values
# (dielectrics, roughness from the highlight size); no image textures.
ACCENTS = {
    PREFIX + "fabric": dict(base=(0.30, 0.25, 0.20), roughness=0.90, sheen=0.55,
                            sheen_roughness=0.38, object_color=True),
    PREFIX + "paper": dict(base=(0.50, 0.46, 0.38), roughness=0.86),
    PREFIX + "glaze": dict(base=(0.56, 0.52, 0.45), roughness=0.40, coat=1.0, coat_roughness=0.06),
    # Round 2. Matte relief planes take burnt clay, charcoal or linen from the object colour.
    PREFIX + "matte": dict(base=(0.30, 0.25, 0.20), roughness=0.92, object_color=True),
    # Muted brushed bronze: metallic, base luminance 0.15 against 0.56 for a polished gold.
    PREFIX + "bronze": dict(base=(0.23, 0.15, 0.08), roughness=0.42, metallic=1.0),
    # Milky opal diffuser: a translucent lobe mixed with a soft dielectric, no emission here.
    PREFIX + "opal": dict(base=(0.86, 0.84, 0.80), roughness=0.35, translucent=(0.92, 0.90, 0.86), mix=0.55),
}


def _accent(bpy, name):
    mat = bpy.data.materials.get(name)
    if mat is not None:
        return mat
    spec = ACCENTS[name]
    mat = bpy.data.materials.new(name)
    mat.diffuse_color = tuple(spec["base"]) + (1.0,)
    if hasattr(mat, "use_nodes"):
        try:
            mat.use_nodes = True
        except (AttributeError, TypeError):
            pass
    tree = mat.node_tree
    nodes, links = tree.nodes, tree.links
    bsdf = next((n for n in nodes if n.type == "BSDF_PRINCIPLED"), None)
    if bsdf is None:
        bsdf = nodes.new("ShaderNodeBsdfPrincipled")
        out = next((n for n in nodes if n.type == "OUTPUT_MATERIAL"), None)
        out = out or nodes.new("ShaderNodeOutputMaterial")
        links.new(bsdf.outputs["BSDF"], out.inputs["Surface"])

    def put(key, value):
        socket = bsdf.inputs.get(key)
        if socket is not None:
            socket.default_value = value

    put("Base Color", tuple(spec["base"]) + (1.0,))
    put("Metallic", spec.get("metallic", 0.0))
    put("Roughness", spec["roughness"])
    if "sheen" in spec:
        put("Sheen Weight", spec["sheen"])
        put("Sheen Roughness", spec["sheen_roughness"])
    if "coat" in spec:
        put("Coat Weight", spec["coat"])
        put("Coat Roughness", spec["coat_roughness"])
    if spec.get("object_color"):
        info = nodes.new("ShaderNodeObjectInfo")
        info.location = (bsdf.location[0] - 260, bsdf.location[1])
        links.new(info.outputs["Color"], bsdf.inputs["Base Color"])
    if "translucent" in spec:
        out = next((n for n in nodes if n.type == "OUTPUT_MATERIAL"), None)
        out = out or nodes.new("ShaderNodeOutputMaterial")
        lobe = nodes.new("ShaderNodeBsdfTranslucent")
        lobe.inputs["Color"].default_value = tuple(spec["translucent"]) + (1.0,)
        mix = nodes.new("ShaderNodeMixShader")
        mix.inputs["Fac"].default_value = spec["mix"]
        links.new(bsdf.outputs["BSDF"], mix.inputs[1])
        links.new(lobe.outputs["BSDF"], mix.inputs[2])
        links.new(mix.outputs["Shader"], out.inputs["Surface"])
    return mat


def box_uvs(verts, faces):
    """Per-corner box projection in metres, chosen by each face's dominant axis."""
    uvs = []
    for f in faces:
        nx = ny = nz = 0.0
        for i in range(len(f)):
            a, b = verts[f[i]], verts[f[(i + 1) % len(f)]]
            nx += (a[1] - b[1]) * (a[2] + b[2])
            ny += (a[2] - b[2]) * (a[0] + b[0])
            nz += (a[0] - b[0]) * (a[1] + b[1])
        ax = max(range(3), key=lambda k: abs((nx, ny, nz)[k]))
        u, v = ((1, 2), (0, 2), (0, 1))[ax]
        for i in f:
            uvs.extend((verts[i][u], verts[i][v]))
    return uvs


def _smooth(mesh):
    if hasattr(mesh, "shade_smooth"):
        mesh.shade_smooth()
    else:
        mesh.polygons.foreach_set("use_smooth", [True] * len(mesh.polygons))


def make_object(bpy, collection, name, group, library):
    """One object per plan entry name; its pivot sits at the bottom centre of its bounds."""
    verts, faces, normals, index, slots = [], [], [], [], []
    custom = all(p["normals"] is not None and not p["soft"] for p in group)
    for p in group:
        if p["material"] not in slots:
            slots.append(p["material"])
        base = len(verts)
        verts.extend(p["verts"])
        faces.extend(tuple(i + base for i in f) for f in p["faces"])
        index.extend([slots.index(p["material"])] * len(p["faces"]))
        if custom:
            normals.extend(p["normals"])
    lo, hi = bounds(verts)
    origin = (0.5 * (lo[0] + hi[0]), 0.5 * (lo[1] + hi[1]), lo[2])
    local = [_sub(v, origin) for v in verts]
    mesh = bpy.data.meshes.new(name)
    mesh.from_pydata(local, [], faces)
    for key in slots:
        mesh.materials.append(_accent(bpy, key) if key.startswith(PREFIX) else library.get(key))
    mesh.polygons.foreach_set("material_index", index)
    uv = mesh.uv_layers.new(name="UVMap")
    if all(p.get("uv") for p in group):
        # Fibre coordinates in metres (across, along the cloth), one pair per corner.
        per_vertex = [c for p in group for c in p["uv"]]
        uv.data.foreach_set("uv", [c for f in faces for i in f for c in per_vertex[i]])
    else:
        uv.data.foreach_set("uv", box_uvs(local, faces))
    _smooth(mesh)
    changed = mesh.validate(verbose=False)
    obj = bpy.data.objects.new(name, mesh)
    obj.location = origin
    colours = [p["color"] for p in group if p["color"] is not None]
    if colours:
        obj.color = colours[0]
    if custom:
        # Analytic normals keep every flat face flat and blend only across the fillets.
        try:
            if changed or len(mesh.vertices) != len(local):
                raise ValueError("mesh changed during validation")
            mesh.normals_split_custom_set_from_vertices(normals)
        except (AttributeError, RuntimeError, TypeError, ValueError):
            mod = obj.modifiers.new(PREFIX + "weighted_normal", "WEIGHTED_NORMAL")
            mod.keep_sharp = True
    mesh.update()
    collection.objects.link(obj)
    return obj


def _check_room(parts, spec):
    room = spec.get("room") if spec else None
    if not room:
        return
    for p in parts:
        lo, hi = bounds(p["verts"])
        for k, axis in enumerate("xyz"):
            a, b = room[axis]
            if lo[k] < a - 1e-6 or hi[k] > b + 1e-6:
                raise ValueError("%s leaves the room along %s" % (p["name"], axis))


def _check_continuity(spec):
    """Round 2 fixes the round 1 sizes in spec.continuity; an old spec has no such block.
    Refuse to build silently different furniture if the shared numbers move."""
    c = (spec or {}).get("continuity")
    if not c:
        return
    pairs = []
    if "sofa" in c:
        pairs += [(c["sofa"]["x"], SOFA["x"]), (c["sofa"]["y"], SOFA["y"])]
    if "island" in c:
        pairs += [(c["island"]["x"], ISLAND["x"]), (c["island"]["y"], ISLAND["y"]),
                  ([c["island"].get("top_z", ISLAND["height"])], [ISLAND["height"]])]
    if "table" in c:
        t = c["table"]
        pairs += [(t["center_xy"], TABLE["centre"]), (t["size_xy"], [2 * h for h in TABLE["half"]]),
                  ([t["top_z"]], [TABLE["top"]]), ([t.get("corner_radius", TABLE["plan_r"])], [TABLE["plan_r"]])]
    for shared, own in pairs:
        if any(abs(a - b) > 0.005 for a, b in zip(shared, own)):
            raise ValueError("spec.continuity %s differs from unit 06 %s" % (shared, own))
    tree = c.get("tree")
    if tree and tree["center"][0] - tree["radius"] < TREE_STRIP_X:
        raise ValueError("tree footprint reaches the furniture strip")


def build(ctx):
    """Create the furniture for ctx['stage'] inside ctx['collection'] and return the objects."""
    stage = ctx["stage"]
    if stage not in STAGES:
        raise ValueError("unknown stage %r" % (stage,))
    if stage in ("shell", "drawing"):
        return []
    spec = ctx.get("spec") or {}
    _check_continuity(spec)
    parts = plan(stage, spec.get("seed", 1729))
    _check_room(parts, spec)
    grouped = {}
    for p in parts:
        grouped.setdefault(p["object"], []).append(p)
    library = dict(ctx.get("materials") or {})
    return [make_object(ctx["bpy"], ctx["collection"], name, group, library)
            for name, group in grouped.items()]
