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
def fillet_profile(points, radii):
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
        k = max(2, arc_segments(r, abs(th)))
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


def sweep(spine, profile, m=None, q=(0, 0)):
    """Sweep an (h, z, nh, nz) profile around a rounded rectangle.

    The profile runs from the bottom axis outward, up and back to the top axis, so the
    surface closes on the collapsed spine segment without n-gons. Returns welded
    vertices, faces and analytic vertex normals.
    """
    if m is None:
        m = max(2, arc_segments(max(max(p[0] for p in profile), 1e-4), 0.5 * math.pi))
    template = ring_template(spine, m, q)
    k = len(template)
    verts, normals, faces = [], [], []
    for h, z, nh, nz in profile:
        pts, dirs = ring_points(spine, template, h, z)
        verts.extend(pts)
        normals.extend((nh * d[0], nh * d[1], nz) for d in dirs)
    for r in range(len(profile) - 1):
        a, b = r * k, (r + 1) * k
        for j in range(k):
            jn = (j + 1) % k
            faces.append((a + j, a + jn, b + jn, b + j))
    return weld(verts, faces, normals)


def tube(path, hints, radius, sides, closed=True):
    """Circular tube along a path; hints give the frame's normal direction per point."""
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
        for j in range(sides):
            a_ = 2.0 * math.pi * j / sides
            d = _add(_mul(nrm, math.cos(a_)), _mul(bin_, math.sin(a_)))
            verts.append(_add(p, _mul(d, radius)))
            normals.append(d)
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
                    roll_bottom=(0.026, 0.018), roll_top=(0.05, 0.03), crown=0.012):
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
    plateau = zt + roll_top[1]
    pts += bezier(pts[-1], leave, (edge_t, plateau), (-1.0, 0.0), 8)
    width = edge_t + e_max
    for i in range(1, 9):
        pts.append((edge_t - width * min(1.0, 1.0 - math.cos(0.5 * math.pi * i / 8)), plateau))
    return pts, seams, dict(edge=edge_t, level=plateau, crown=crown, power=4.0)


def pillow_section(rho, e_max, thickness, softness=0.055, rings=12):
    """Knife-edge scatter cushion: two crowned panels meeting at one welted seam (h = rho).

    Rings are packed toward the seam where the panels rise steeply; pillow_panels then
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


def pillow_panels(half, thickness, power=2.6, soft=0.5):
    """Panel height ((1-|u|^p)(1-|w|^p))^soft: steep at the seam, flat in the middle."""
    def warp(v):
        if abs(v[2]) < 1e-12:
            return v
        u, w = min(1.0, abs(v[0]) / half), min(1.0, abs(v[1]) / half)
        g = ((1.0 - u ** power) * (1.0 - w ** power)) ** soft
        return (v[0], v[1], math.copysign(0.5 * thickness * g, v[2]))
    return warp


def solid_info(spine, section, rot=None, loc=(0.0, 0.0, 0.0), pre=(0.0, 0.0, 0.0), bump=None):
    return dict(spine=spine, section=[(p[0], p[1]) for p in section], rot=rot, loc=loc, pre=pre,
                bump=bump)


def soft_block(spine, section, seams, plan_m, q, rot=None, loc=(0.0, 0.0, 0.0),
               pre=(0.0, 0.0, 0.0), welt=0.0042, warp=None, bump=None):
    """Sweep a soft section; returns (body mesh, welt meshes, solid description)."""
    body = sweep(spine, with_normals(section), m=plan_m, q=q)
    if bump:
        bump = dict(bump, a=spine[0] + bump["edge"], b=spine[1] + bump["edge"])
        level = bump["level"] - 1e-9
        shaped = [(v[0], v[1], v[2] + bump_height(bump, v[0], v[1])) if v[2] >= level else v
                  for v in body[0]]
        body = (shaped, body[1], None)
    if warp:
        body = ([warp(v) for v in body[0]], body[1], None)
    welts = []
    for s in seams:
        h, z = section[s]
        a, b = section[s - 1], section[s + 1]
        n1 = _unit2(h - a[0], z - a[1])
        n2 = _unit2(h - b[0], z - b[1])
        # Push the cord out along the bisector of the seam kink so it sits proud.
        bis = _unit2(n1[0] + n2[0], n1[1] + n2[1])
        off = 0.55 * welt
        template = ring_template(spine, plan_m, q)
        pts, dirs = ring_points(spine, template, h + bis[0] * off, z + bis[1] * off)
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


def _soft(parts, name, lo, hi, rho, seams, material="textile", support=None, obj=None, warp=None,
          rot=None, **section):
    """Axis-aligned soft block between lo and hi (before bulge and crown)."""
    spine = (0.5 * (hi[0] - lo[0]) - rho, 0.5 * (hi[1] - lo[1]) - rho)
    sec, idx, bump = cushion_section(rho, min(spine), hi[2] - lo[2], seam_bottom=seams[0],
                                     seam_top=seams[1], **section)
    m, q = _density(spine, rho)
    centre = (0.5 * (lo[0] + hi[0]), 0.5 * (lo[1] + hi[1]), lo[2])
    body, welts, solid = soft_block(spine, sec, idx, m, q, rot=rot, loc=centre, warp=warp, bump=bump)
    rec = _part(parts, name, "sofa", material, body, soft=True, solid=solid, support=support,
                obj=obj or name)
    if welts:
        _part(parts, name + "_welt", "sofa", material, merge(welts), soft=True, welt=True,
              mount=rec["name"])
    return rec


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
              support=plinth, bulge=0.006, roll_bottom=(0.022, 0.02), roll_top=(0.035, 0.022), crown=0.010)
    ix0, ix1 = x0 + aw + 0.004, x1 - aw - 0.004
    _soft(parts, "sofa_deck", (ix0, y0, base), (ix1, d["rail_front"] - 0.004, d["deck_top"]), 0.03,
          (False, True), support=plinth, bulge=0.004, roll_bottom=(0.015, 0.012),
          roll_top=(0.025, 0.012), crown=0.006)
    _soft(parts, "sofa_back_rail", (ix0, d["rail_front"], base), (ix1, y1, d["rail_top"]), 0.03,
          (False, False), support=plinth, bulge=0.004, roll_bottom=(0.015, 0.012),
          roll_top=(0.04, 0.03), crown=0.008)
    width = 0.5 * (ix1 - ix0 - d["cushion_gap"])
    seat_lo = d["deck_top"] - 0.004
    section = dict(bulge=0.008, roll_bottom=(0.026, 0.018), roll_top=(0.05, 0.03), crown=0.012)
    seam_z = d["seat_t"] - section["crown"] - section["roll_top"][1]
    seats = {}
    for side, (a0, a1) in (("L", (ix0, ix0 + width)), ("R", (ix1 - width, ix1))):
        warp = rot = None
        lo, hi = (a0, y0, seat_lo), (a1, d["seat_back"], seat_lo + d["seat_t"])
        if side == "L":
            # Lived-in: a shallow sitting hollow toward the front of the left seat.
            warp = _seat_dent(-0.15, -0.16, 0.011, 0.17, seam_z, d["seat_t"])
        else:
            # The right seat has been pulled forward a few millimetres and turned slightly.
            lo, hi = (a0, y0 - 0.004, seat_lo), (a1, d["seat_back"] - 0.004, seat_lo + d["seat_t"])
            rot = rotation(rz=math.radians(0.5))
        seats[side] = _soft(parts, "sofa_seat_" + side, lo, hi, 0.06, (True, True),
                            support=PREFIX + "sofa_deck", warp=warp, rot=rot, **section)
    tilt = math.radians(90.0 - d["back_tilt"])
    rot = rotation(rx=tilt)
    t, h, rho = d["back_t"], d["back_h"], 0.06
    backs = {}
    for side, (a0, a1) in (("L", (ix0, ix0 + width)), ("R", (ix1 - width, ix1))):
        spine = (0.5 * (a1 - a0) - rho, 0.5 * h - rho)
        sec, idx, bump = cushion_section(rho, min(spine), t, bulge=0.006, roll_bottom=(0.03, 0.02),
                                         roll_top=(0.045, 0.028), crown=0.012)
        m, q = _density(spine, rho)
        loc = (0.5 * (a0 + a1), d["back_front"], d["back_base"])
        body, welts, solid = soft_block(spine, sec, idx, m, q, rot=rot, loc=loc, pre=(0.0, 0.5 * h, -t),
                                        bump=bump)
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
    # Eased top arris, a short vertical band and a 22 mm undercut that makes the slab
    # read thin from the camera height; every corner is filleted so highlights stay soft.
    sec = fillet_profile([(-e, z0), (pr - 0.022, z0), (pr, z0 + 0.022), (pr, top), (-e, top)],
                         [0.0, 0.0015, 0.0015, 0.010, 0.0])
    mesh = transform(sweep(spine, sec), loc=(cx, cy, 0.0))
    legs = []
    (lx, ly), (r0, r1) = d["legs"], d["leg_r"]
    fr, fh = d["foot_r"], d["foot_h"]
    for i, (sx, sy) in enumerate(((-1, -1), (1, -1), (1, 1), (-1, 1)), 1):
        p = (cx + sx * lx, cy + sy * ly, 0.0)
        leg = fillet_profile([(0.0, 0.006), (r0, 0.006), (r1, z0 + OVERLAP), (0.0, z0 + OVERLAP)],
                             [0.0, 0.002, 0.003, 0.0])
        foot = fillet_profile([(0.0, 0.0), (fr, 0.0), (fr, fh), (0.0, fh)], [0.0, 0.002, 0.0015, 0.0])
        _part(parts, "table_foot_%d" % i, "table", "aluminum", transform(sweep((0.0, 0.0), foot), loc=p),
              obj="table_legs", floor=True, solid=solid_info((0.0, 0.0), foot, loc=p))
        rec = _part(parts, "table_leg_%d" % i, "table", "oak", transform(sweep((0.0, 0.0), leg), loc=p),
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
    """Outward cloth displacement for the throw: conform to the seat, gravity folds below."""

    def __init__(self, rng, seat, seat_z, s_corner, hem, start_slant):
        self.seat, self.seat_z = seat, seat_z
        self.s_corner, self.hem, self.start_slant = s_corner, hem, start_slant
        self.phase = rng.uniform(0.0, 2.0 * math.pi)
        self.phase2 = rng.uniform(0.0, 2.0 * math.pi)
        self.wave = rng.uniform(0.115, 0.135)

    def ends(self, frac, total):
        return self.start_slant * frac, total - self.hem(frac)

    def __call__(self, s, y, frac, x, z, nz):
        lift = 0.0
        if s < self.s_corner and nz > 0.9999 and z < self.seat_z + 0.05:
            surf = top_height(self.seat, x, y)
            if surf is not None:
                lift = max(0.0, surf - self.seat_z)
        ripple = 0.003 * 0.5 * (1.0 + math.sin(2.0 * math.pi * y / 0.19 + self.phase2))
        hang = min(1.0, max(0.0, (s - self.s_corner) / 0.32)) ** 1.4
        fold = 0.5 * (1.0 + math.sin(2.0 * math.pi * y / self.wave + self.phase + 2.6 * (s - self.s_corner)))
        return lift + (1.0 - hang) * ripple + (0.0015 + 0.021 * hang) * fold


def throw_parts(parts, seed, sofa):
    """Folded throw over the right arm: front fold edge slanted on the seat, uneven hem."""
    d = SOFA
    rng = _rng(seed, "throw")
    a0, a1 = d["x"][1] - d["arm_w"], d["x"][1]
    seat = sofa["seats"]["R"]["solid"]
    seat_z = 0.356
    thickness, clear = 0.016, 0.004
    # Lies on the seat (lifted onto its crown by Folds), turns up close to the inner face of
    # the arm, over the rolled top and down the outer face; 4 mm air under the inner layer.
    # Each top corner is two bends: clear of the welt cord, then along the rolled top panel.
    inner, outer, top, shoulder = a0 - 0.007, a1 + 0.009, d["arm_top"] + 0.001, 0.497
    silhouette = [(1.66, seat_z), (inner, seat_z), (inner, shoulder), (a0 + 0.04, top),
                  (a1 - 0.04, top), (outer, shoulder), (outer, 0.08)]
    radii = [0.0, 0.018, 0.008, 0.03, 0.03, 0.008, 0.0]
    # Arc length where the silhouette turns down the outer face of the arm.
    base = fillet_profile(silhouette, radii)
    acc, s_corner = 0.0, 0.0
    for a, b in zip(base, base[1:]):
        acc += math.hypot(b[0] - a[0], b[1] - a[1])
        if b[0] >= outer - 1e-9 and s_corner == 0.0:
            s_corner = acc
    folds = Folds(rng, seat, seat_z, s_corner, lambda f: 0.20 + 0.07 * f - 0.08, 0.06)
    mesh = drape(silhouette, radii, 0.5 * thickness + clear, (3.16, 3.78), thickness, folds)
    _part(parts, "throw", "detail", PREFIX + "fabric", mesh, soft=True, color=(0.20, 0.068, 0.036, 1.0),
          drapes=[sofa["seats"]["R"]["name"], PREFIX + "sofa_arm_R"])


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
    return rec


def books_and_mug(parts, table):
    top = TABLE["top"]
    b1 = _book(parts, "book_1", (0.29, 0.235, 0.030), (1.40, 2.09), 8.0, top - 0.0003,
               (0.030, 0.052, 0.060, 1.0))
    b1["support"] = table["name"]
    b2 = _book(parts, "book_2", (0.235, 0.165, 0.022), (1.43, 2.07), -6.5, top + 0.030 - 0.0006,
               (0.34, 0.20, 0.07, 1.0))
    b2["support"] = b1["name"]
    # Turned mug: recessed foot ring, rounded rim, inner fillet; the handle roots in the wall.
    body = fillet_profile([(0.0, 0.002), (0.031, 0.002), (0.034, 0.0), (0.039, 0.0), (0.041, 0.006),
                           (0.041, 0.094), (0.0365, 0.094), (0.0365, 0.009), (0.0, 0.009)],
                          [0.0, 0.001, 0.0008, 0.0008, 0.002, 0.0018, 0.0018, 0.006, 0.0])
    # Both ends start mid-wall (wall 36.5..41 mm) so the capped tube never shows inside.
    loop = fillet_profile([(0.0385, 0.073), (0.060, 0.080), (0.074, 0.062), (0.073, 0.036),
                           (0.058, 0.024), (0.0385, 0.022)], [0.0, 0.012, 0.012, 0.012, 0.012, 0.0])
    path = [(p[0], 0.0, p[1]) for p in loop]
    handle = tube(path, [(0.0, 1.0, 0.0)] * len(path), 0.0055, 12, closed=False)
    rot = rotation(rz=math.radians(-35.0))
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
        body, welts, _ = soft_block(spine, sec, idx, m, q, rot=rot, loc=(x, 3.9, 0.6),
                                    warp=pillow_panels(0.5 * size, thick))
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


# ---------------------------------------------------------------- plan
def plan(stage, seed=1729):
    """Every part for a stage. shell and drawing get nothing; finish only the island."""
    if stage not in STAGES:
        raise ValueError("unknown stage %r" % (stage,))
    parts = []
    if stage in ("finish", "home"):
        island_parts(parts)
    if stage == "home":
        sofa = sofa_parts(parts)
        table = table_parts(parts)
        throw_parts(parts, seed, sofa)
        books_and_mug(parts, table)
        pillow_parts(parts, seed, sofa)
    return parts


# ---------------------------------------------------------------- Blender adapter
# Accent surfaces the shared library does not cover. Values are scene-linear socket values
# (dielectrics, roughness from the highlight size); no image textures.
ACCENTS = {
    PREFIX + "fabric": dict(base=(0.30, 0.25, 0.20), roughness=0.90, sheen=0.55,
                            sheen_roughness=0.38, object_color=True),
    PREFIX + "paper": dict(base=(0.50, 0.46, 0.38), roughness=0.86),
    PREFIX + "glaze": dict(base=(0.56, 0.52, 0.45), roughness=0.40, coat=1.0, coat_roughness=0.06),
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
    put("Metallic", 0.0)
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


def build(ctx):
    """Create the furniture for ctx['stage'] inside ctx['collection'] and return the objects."""
    stage = ctx["stage"]
    if stage not in STAGES:
        raise ValueError("unknown stage %r" % (stage,))
    if stage in ("shell", "drawing"):
        return []
    spec = ctx.get("spec") or {}
    parts = plan(stage, spec.get("seed", 1729))
    _check_room(parts, spec)
    grouped = {}
    for p in parts:
        grouped.setdefault(p["object"], []).append(p)
    library = dict(ctx.get("materials") or {})
    return [make_object(ctx["bpy"], ctx["collection"], name, group, library)
            for name, group in grouped.items()]
