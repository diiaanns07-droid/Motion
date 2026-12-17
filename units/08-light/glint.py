"""Round 5 · light on the metal of the gold ball, by the law of reflection (no Blender).

The camera of every frame comes from core/extension.py (the brief's formula on an
old base, through lightcheck.camera_any). For each lamp of a plan the solver finds,
for every patch of the emitter, the point of the ball that mirrors it into the lens
(the specular point: the normal bisects the directions to the eye and to the patch),
so it knows which solid angles of the source the viewer sees in which part of the
disc. The disc is measured in angle from the line of sight to the ball centre:
rho = 1 on the silhouette whatever the frame; y_n points up the picture.

Zones of the disc (the integrator's gold relief sits on the front of the ball):
* ``core``  rho <= 0.55, the central 55 % of the disc radius;
* ``upper`` y_n >= 1/3, the upper third of the body;
* ``band``  0.86 <= rho <= 0.98 below the upper third: where a narrow grazing
  reflection may run along the outer rim.

Every number is calculated; a render (closeup_render.py) is the visual check.
Run:  python units/08-light/glint.py
"""
import importlib.util
import math
import sys
from pathlib import Path

sys.dont_write_bytecode = True
UNIT = Path(__file__).resolve().parent


def _load(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


check = _load("lightcheck_08_glint", UNIT / "lightcheck.py")
light = check.light
SPEC = check.SPEC
CONT = check.CONT
HERO = tuple(CONT["hero"]["center"])
RADIUS = float(CONT["hero"]["radius"])

CORE = 0.55                     # protected central disc, fraction of the disc radius
UPPER = 1.0 / 3.0               # protected upper third of the body (y_n >= 1/3)
BAND = (0.86, 0.98)             # rim band for the grazing reflection
FRAMES = (279, 288, 342, 343, 352, 372, 384, 408, 432)
WEIGHTS = {279: 0.5, 288: 0.5, 342: 0.5, 343: 1.0, 352: 1.0, 372: 1.0, 384: 2.0, 408: 2.0, 432: 4.0}
TARGET_ARC = 60.0               # degrees of rim the glint should cover at full close-up
TARGET_WIDTH = 0.05             # radial width (rho) of a narrow glint


def sub(a, b):
    return (a[0] - b[0], a[1] - b[1], a[2] - b[2])


def add(a, b):
    return (a[0] + b[0], a[1] + b[1], a[2] + b[2])


def scale(a, k):
    return (a[0] * k, a[1] * k, a[2] * k)


def dot(a, b):
    return a[0] * b[0] + a[1] * b[1] + a[2] * b[2]


def cross(a, b):
    return (a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0])


def unit(a):
    n = math.sqrt(dot(a, a))
    return (a[0] / n, a[1] / n, a[2] / n)


# ---------------------------------------------------------------- the disc of one frame

class Disc:
    """Camera geometry of one frame around the ball."""

    def __init__(self, frame, centre=HERO, radius=RADIUS):
        self.frame = frame
        self.eye, self.forward, self.right, self.up, self.shift, self.lens = check.camera_any(frame)
        self.c, self.r = centre, radius
        self.d = math.dist(self.eye, centre)
        self.w = unit(sub(centre, self.eye))                   # line of sight to the ball centre
        self.alpha = math.asin(radius / self.d)                # angular radius of the silhouette
        rp = sub(self.right, scale(self.w, dot(self.right, self.w)))
        self.ex = unit(rp)                                     # disc "right"
        self.ey = cross(self.ex, self.w)                       # disc "up" (camera up, square to w)
        self.centre_px = check.project_px(frame, centre)
        self.radius_px = check.WIDTH * self.lens / check.CAM["sensor"] * math.tan(self.alpha)

    def coords(self, p):
        """(x_n, y_n, rho, phi_deg) of a world point seen from the eye."""
        v = unit(sub(p, self.eye))
        a = math.acos(max(-1.0, min(1.0, dot(v, self.w))))
        t = sub(v, scale(self.w, dot(v, self.w)))
        n = math.sqrt(dot(t, t))
        if n < 1e-15:
            return 0.0, 0.0, 0.0, 0.0
        phi = math.atan2(dot(t, self.ey), dot(t, self.ex))
        rho = a / self.alpha
        return rho * math.cos(phi), rho * math.sin(phi), rho, math.degrees(phi) % 360.0

    def ray(self, xn, yn):
        """Unit view ray through disc coordinates (x_n, y_n)."""
        rho = math.hypot(xn, yn)
        a = rho * self.alpha
        phi = math.atan2(yn, xn)
        side = add(scale(self.ex, math.cos(phi)), scale(self.ey, math.sin(phi)))
        return unit(add(scale(self.w, math.cos(a)), scale(side, math.sin(a))))

    def reflect(self, d):
        """Hit point, normal and mirror direction of a view ray, or None if it misses."""
        off = sub(self.eye, self.c)
        b = dot(d, off)
        disc = b * b - dot(off, off) + self.r * self.r
        if disc < 0:
            return None
        t = -b - math.sqrt(disc)
        if t <= 0:
            return None
        p = add(self.eye, scale(d, t))
        n = unit(sub(p, self.c))
        return p, n, sub(d, scale(n, 2 * dot(d, n)))

    def px(self, p):
        return check.project_px(self.frame, p)


def zone(xn, yn, rho=None):
    """'core+upper', 'core', 'upper', 'band' or 'ring' for a point of the disc."""
    rho = math.hypot(xn, yn) if rho is None else rho
    core, upper = rho <= CORE, yn >= UPPER
    if core and upper:
        return "core+upper"
    if core:
        return "core"
    if upper:
        return "upper"
    if BAND[0] <= rho <= BAND[1]:
        return "band"
    return "ring"


ZONE_WEIGHT = {"core+upper": 2.0, "core": 1.0, "upper": 1.0, "band": 0.0, "ring": 0.0}


def specular_point(disc, q, iters=60):
    """Point and normal of the ball that mirror q into the eye, or None if q is not seen.

    Fixed point of n = unit(unit(eye - p) + unit(q - p)), p = c + r n; it contracts
    by about r / distance per step, so a few dozen steps reach machine precision."""
    c, r, eye = disc.c, disc.r, disc.eye
    n = unit(add(unit(sub(eye, c)), unit(sub(q, c))))
    for _ in range(iters):
        p = add(c, scale(n, r))
        m = unit(add(unit(sub(eye, p)), unit(sub(q, p))))
        if dot(sub(m, n), sub(m, n)) < 1e-26:
            n = m
            break
        n = m
    p = add(c, scale(n, r))
    if dot(n, sub(eye, p)) <= 0 or dot(n, sub(q, p)) <= 0:
        return None
    return p, n


# ---------------------------------------------------------------- emitters as patches

def _quad_solid_angle(p, corners):
    """Solid angle of a planar quad seen from p (two Van Oosterom-Strackee triangles)."""
    total = 0.0
    for tri in ((corners[0], corners[1], corners[2]), (corners[0], corners[2], corners[3])):
        a, b, c = (sub(v, p) for v in tri)
        la, lb, lc = (math.sqrt(dot(v, v)) for v in (a, b, c))
        num = dot(a, cross(b, c))
        den = la * lb * lc + dot(a, b) * lc + dot(a, c) * lb + dot(b, c) * la
        total += 2.0 * math.atan2(abs(num), den)
    return total


def patches(item, nu=None, nv=None):
    """[(centre, corners, emission weight function)] covering one emitter."""
    if item["type"] == "AREA":
        src = check.Area(item)
        sx, sy = item["size"]
        nu = nu or max(2, min(48, int(math.ceil(sx / 0.02))))
        nv = nv or max(2, min(24, int(math.ceil(sy / 0.02))))
        out = []
        for i in range(nu):
            for j in range(nv):
                u0, u1 = sx * (i / nu - 0.5), sx * ((i + 1) / nu - 0.5)
                v0, v1 = sy * (j / nv - 0.5), sy * ((j + 1) / nv - 0.5)
                corners = [src.point(u, v) for u, v in ((u0, v0), (u1, v0), (u1, v1), (u0, v1))]
                out.append((src.point(0.5 * (u0 + u1), 0.5 * (v0 + v1)), corners))
        return out
    # Spot or point: a disc of the lamp radius facing the ball.
    c, r = item["location"], item["radius"]
    w = unit(sub(HERO, c))
    a = unit(cross(w, (0.0, 0.0, 1.0) if abs(w[2]) < 0.9 else (1.0, 0.0, 0.0)))
    b = cross(w, a)
    out = []
    n = nu or 6
    for i in range(n):
        for j in range(n):
            u0, u1 = r * (2 * i / n - 1), r * (2 * (i + 1) / n - 1)
            v0, v1 = r * (2 * j / n - 1), r * (2 * (j + 1) / n - 1)
            mid = (0.5 * (u0 + u1), 0.5 * (v0 + v1))
            if mid[0] ** 2 + mid[1] ** 2 > r * r:
                continue
            corners = [add(c, add(scale(a, u), scale(b, v))) for u, v in ((u0, v0), (u1, v0), (u1, v1), (u0, v1))]
            out.append((add(c, add(scale(a, mid[0]), scale(b, mid[1]))), corners))
    return out


def emission(item, q, toward):
    """Relative radiance a patch at q sends toward a point (spread or spot cone)."""
    d = sub(toward, q)
    dist = math.sqrt(dot(d, d))
    if item["type"] == "AREA":
        cos_e = dot(d, item["direction"]) / dist
        if cos_e <= 0:
            return 0.0
        return check.spread_profile(item["spread"])(cos_e)
    if item["type"] == "SPOT":
        return check.Bulb(item).mask(dot(d, item["direction"]) / dist)
    return 1.0


def crown_blocks(p, q, step=0.03):
    """True if the segment p -> q runs through the crown model of 09 for more than 6 cm."""
    return _inside_length(p, q, step) > 0.06


def _inside_length(p, q, step):
    d = sub(q, p)
    length = math.sqrt(dot(d, d))
    d = scale(d, 1.0 / length)
    inside, t = 0.0, step / 2
    while t < length:
        if check._inside_crown(add(p, scale(d, t))):
            inside += step
        t += step
    return inside


def soffit_blocks(p, q):
    return check.blocked(p, q, check.boxes("home")[:1])


# ---------------------------------------------------------------- what the ball shows of one lamp

def footprint(frame, item, nu=None, nv=None, occlusion=True):
    """Patches of one lamp mirrored by the ball in one frame.

    Returns dict(rows=[(x_n, y_n, rho, phi, zone, solid_angle, emission, blocked)],
    total, by zone (solid angle, sr), lit (solid angle times emission), centroid)."""
    disc = Disc(frame)
    rows = []
    for q, corners in patches(item, nu, nv):
        hit = specular_point(disc, q)
        if hit is None:
            continue
        p, n = hit
        e = emission(item, q, p)
        if e <= 0:
            continue
        xn, yn, rho, phi = disc.coords(p)
        omega = _quad_solid_angle(p, corners)
        block = False
        if occlusion and item.get("use_shadow", True):
            block = soffit_blocks(q, p) or crown_blocks(p, q)
        rows.append((xn, yn, rho, phi, zone(xn, yn, rho), omega, e, block))
    return summarise(disc, rows)


def summarise(disc, rows):
    by_zone = {k: 0.0 for k in ZONE_WEIGHT}
    lit_zone = {k: 0.0 for k in ZONE_WEIGHT}
    total = lit = sx = sy = 0.0
    for xn, yn, rho, phi, z, omega, e, block in rows:
        total += omega
        by_zone[z] += omega
        if block:
            continue
        lit_zone[z] += omega * e
        lit += omega * e
        sx += omega * e * xn
        sy += omega * e * yn
    out = dict(frame=disc.frame, rows=rows, total=total, by_zone=by_zone, lit=lit, lit_zone=lit_zone,
               blocked=sum(r[5] for r in rows if r[7]) / total if total else 0.0)
    if lit > 0:
        cx, cy = sx / lit, sy / lit
        out["centroid"] = (cx, cy, math.hypot(cx, cy), math.degrees(math.atan2(cy, cx)) % 360.0)
        out["centroid_px"] = (disc.centre_px[0] + cx * disc.radius_px, disc.centre_px[1] - cy * disc.radius_px)
        peak = max(r[6] for r in rows if not r[7])
        lit_rows = [r for r in rows if not r[7] and r[6] >= 0.25 * peak]
        if lit_rows:
            phis = _unwrap([r[3] for r in lit_rows], out["centroid"][3])
            rhos = sorted(r[2] for r in lit_rows)
            out["arc_deg"] = max(phis) - min(phis)
            out["width_rho"] = rhos[-1] - rhos[0]
            out["rho_range"] = (rhos[0], rhos[-1])
    out["protected"] = sum(lit_zone[k] * ZONE_WEIGHT[k] for k in lit_zone) / lit if lit else 0.0
    out["in_band"] = lit_zone["band"] / lit if lit else 0.0
    return out


def _unwrap(phis, ref):
    return [ref + ((p - ref + 180.0) % 360.0 - 180.0) for p in phis]


def plan_report(plan_items, frames=FRAMES):
    """Every glossy-visible lamp of a plan against the zones, per frame."""
    out = []
    for item in plan_items:
        if not item["visible_glossy"]:
            continue
        for f in frames:
            fp = footprint(f, item)
            if fp["total"] <= 0:
                continue
            out.append(dict(name=item["name"], frame=f, total_sr=fp["total"], lit_sr=fp["lit"],
                            core_sr=fp["by_zone"]["core"] + fp["by_zone"]["core+upper"],
                            upper_sr=fp["by_zone"]["upper"] + fp["by_zone"]["core+upper"],
                            band_sr=fp["by_zone"]["band"], protected=fp["protected"], in_band=fp["in_band"],
                            blocked=fp["blocked"], centroid=fp.get("centroid"), centroid_px=fp.get("centroid_px"),
                            arc=fp.get("arc_deg"), width=fp.get("width_rho")))
    return out


def zone_solid_angles(frame, n=161):
    """Solid angle of reflected directions per zone (forward sampling of the disc)."""
    disc = Disc(frame)
    h = 2.0 / (n - 1)
    out = {k: 0.0 for k in ZONE_WEIGHT}
    for j in range(n):
        for i in range(n):
            xn, yn = -1 + i * h, -1 + j * h
            if math.hypot(xn, yn) > 1 - 1e-9:
                continue
            a = disc.reflect(disc.ray(xn, yn))
            b = disc.reflect(disc.ray(xn + 1e-4, yn))
            c = disc.reflect(disc.ray(xn, yn + 1e-4))
            if not (a and b and c):
                continue
            jac = cross(scale(sub(b[2], a[2]), 1e4), scale(sub(c[2], a[2]), 1e4))
            out[zone(xn, yn)] += math.sqrt(dot(jac, jac)) * h * h
    return out


# ---------------------------------------------------------------- the narrow rim light

def rim_pose(frame, xn, yn, distance, roll_deg=0.0):
    """Centre, emission direction and long axis of a strip seen at disc point (x_n, y_n).

    The strip sits on the mirror ray of that point, faces the ball centre, and its long
    axis follows the rim (the change of the mirror ray along the disc azimuth), turned by
    roll_deg about the line to the ball."""
    disc = Disc(frame)
    hit = disc.reflect(disc.ray(xn, yn))
    if hit is None:
        raise ValueError("disc point outside the ball")
    p, n, r = hit
    centre = add(p, scale(unit(r), distance))
    rho, phi = math.hypot(xn, yn), math.atan2(yn, xn)
    eps = 1e-3
    q = disc.reflect(disc.ray(rho * math.cos(phi + eps), rho * math.sin(phi + eps)))[2]
    tangent = sub(unit(q), unit(r))
    direction = unit(sub(HERO, centre))
    axis = unit(sub(tangent, scale(direction, dot(tangent, direction))))
    if roll_deg:
        side = cross(direction, axis)
        a = math.radians(roll_deg)
        axis = add(scale(axis, math.cos(a)), scale(side, math.sin(a)))
    return centre, direction, axis


def rim_item(centre, direction, axis, length, width, spread_deg, energy, kelvin=4300.0, name="08_ball_rim"):
    """A plan item for the strip; the long side (size X) lies along ``axis``."""
    return light.make_light(name, ("home",), "AREA", kelvin, energy, centre, "08_mirror",
                            "narrow grazing reflection along the outer rim of the ball",
                            "strip softbox seen only by mirror rays", direction=direction,
                            x_hint=axis, size=(length, width), spread=spread_deg, diffuse=False,
                            glossy=True, shadow=True)


def placement_penalty(item):
    """Physical limits: in the room, under the soffit, clear of the crown and furniture."""
    src = check.Area(item)
    pen = 0.0
    room = SPEC["room"]
    soffit = CONT["soffit_z"] - light.CLEARANCE
    for q in src.samples():
        pen += max(0.0, room["x"][0] + 0.1 - q[0]) + max(0.0, q[0] - room["x"][1] + 0.1)
        pen += max(0.0, room["y"][0] + 0.3 - q[1]) + max(0.0, q[1] - room["y"][1] + 0.1)
        pen += max(0.0, 0.05 - q[2]) + max(0.0, q[2] - soffit)
        tr = CONT["tree"]
        (cx, cy, _), h, r = tr["center"], tr["height"], tr["radius"]
        if q[2] < h:
            gap = math.hypot(q[0] - cx, q[1] - cy) - r * (1 - max(q[2], 0.0) / h) - 0.12
            pen += max(0.0, -gap)
        for _, lo, hi in check.boxes("home")[1:]:
            if all(lo[k] - 0.05 < q[k] < hi[k] + 0.05 for k in range(3)):
                pen += 0.5
    return pen


def error(item, frames=FRAMES, nu=None, nv=None, detail=False):
    """One error function for every candidate (lower is better).

    Per frame, weighted toward the full close-up: share of the mirrored light in the
    protected zones (x50, core and upper third doubled where they overlap), share
    outside the rim band (x10), share blocked by soffit or crown (x10), missing glint
    (x30). At 432: arc length against 60 degrees and radial width against 0.05.
    Plus physical placement (x20)."""
    parts = dict(protected=0.0, outside_band=0.0, blocked=0.0, missing=0.0, arc=0.0, width=0.0, placement=0.0)
    rows = {}
    for f in frames:
        fp = footprint(f, item, nu, nv)
        w = WEIGHTS.get(f, 1.0)
        rows[f] = fp
        if fp["lit"] <= 0:
            parts["missing"] += 30.0 * w
            continue
        parts["protected"] += 50.0 * w * fp["protected"]
        parts["outside_band"] += 10.0 * w * (1.0 - fp["in_band"])
        parts["blocked"] += 10.0 * w * fp["blocked"]
        if f == frames[-1] and "arc_deg" in fp:
            parts["arc"] += ((fp["arc_deg"] - TARGET_ARC) / 20.0) ** 2
            parts["width"] += max(0.0, fp["width_rho"] - TARGET_WIDTH) * 40.0
    parts["placement"] = 20.0 * placement_penalty(item)
    total = sum(parts.values())
    return (total, parts, rows) if detail else total


def nelder_mead(fun, x0, steps, iters=120, tol=1e-4):
    """Small deterministic Nelder-Mead (no randomness, standard coefficients)."""
    pts = [list(x0)]
    for i, s in enumerate(steps):
        x = list(x0)
        x[i] += s
        pts.append(x)
    vals = [fun(p) for p in pts]
    for _ in range(iters):
        order = sorted(range(len(pts)), key=lambda k: vals[k])
        pts, vals = [pts[k] for k in order], [vals[k] for k in order]
        if abs(vals[-1] - vals[0]) < tol:
            break
        n = len(pts) - 1
        cen = [sum(p[i] for p in pts[:-1]) / n for i in range(len(x0))]
        refl = [cen[i] + (cen[i] - pts[-1][i]) for i in range(len(x0))]
        fr = fun(refl)
        if fr < vals[0]:
            exp = [cen[i] + 2 * (cen[i] - pts[-1][i]) for i in range(len(x0))]
            fe = fun(exp)
            pts[-1], vals[-1] = (exp, fe) if fe < fr else (refl, fr)
        elif fr < vals[-2]:
            pts[-1], vals[-1] = refl, fr
        else:
            con = [cen[i] + 0.5 * (pts[-1][i] - cen[i]) for i in range(len(x0))]
            fc = fun(con)
            if fc < vals[-1]:
                pts[-1], vals[-1] = con, fc
            else:
                for k in range(1, len(pts)):
                    pts[k] = [pts[0][i] + 0.5 * (pts[k][i] - pts[0][i]) for i in range(len(x0))]
                    vals[k] = fun(pts[k])
    best = min(range(len(pts)), key=lambda k: vals[k])
    return pts[best], vals[best]


# ---------------------------------------------------------------- three candidates, one error function

RIM_WIDTH = 0.025               # narrow side of the strip (m)
RIM_FRAME = 432                 # the pose is laid out on the full close-up
FAMILIES = {                    # start: (phi_deg on the 432 disc, rho, distance m, roll deg, length m)
    "A left rim": (195.0, 0.92, 1.0, 0.0, 0.6),
    "B lower rim": (265.0, 0.92, 0.8, 0.0, 0.6),
    "C right rim": (335.0, 0.92, 1.0, 0.0, 0.6),
}
SECTOR = 35.0                   # each family keeps its glint within +-35 deg of its start
STEPS = (12.0, 0.03, 0.25, 15.0, 0.15)


def spread_for(length, distance, end_level=0.3):
    """Spread (deg) that keeps the whole ball inside the soft-box cone of both strip ends.

    Cycles' spread falls off linearly in tan(angle) to zero at half the spread
    (measured in Blender 5.2.5, see closeup_render.py); the far edge of the ball seen
    from a strip end then keeps ``end_level`` of the axial radiance."""
    end = math.atan2(0.5 * length + RADIUS, distance)
    return min(180.0, 2.0 * math.degrees(math.atan(math.tan(end) / (1.0 - end_level))))


def candidate(params, energy=1.0, around=None):
    phi, rho, distance, roll, length = params
    if around is not None:
        phi = around + max(-SECTOR, min(SECTOR, (phi - around + 180.0) % 360.0 - 180.0))
    rho = min(max(rho, 0.6), 0.995)
    distance = max(distance, 0.25)
    length = min(max(length, 0.05), 1.5)
    xn, yn = rho * math.cos(math.radians(phi)), rho * math.sin(math.radians(phi))
    centre, direction, axis = rim_pose(RIM_FRAME, xn, yn, distance, roll)
    return rim_item(centre, direction, axis, length, RIM_WIDTH, spread_for(length, distance), energy)


def optimise(families=FAMILIES, iters=60, nu=24, nv=2):
    """Each family optimised by Nelder-Mead on the same error function; sorted by error."""
    out = []
    for name, x0 in families.items():
        x, e = nelder_mead(lambda p: error(candidate(p, around=x0[0]), nu=nu, nv=nv), x0, STEPS, iters=iters)
        item = candidate(x, around=x0[0])
        total, parts, rows = error(item, detail=True)
        out.append(dict(name=name, params=tuple(x), error=total, parts=parts, item=item, rows=rows))
    return sorted(out, key=lambda r: r["error"])


# ---------------------------------------------------------------- acceptance helpers

def relief_violations(items, frames=FRAMES, limit=0.0):
    """Glossy-visible lamps whose lit mirror image reaches the protected zones:
    [(name, frame, protected share, core sr, upper sr)]."""
    out = []
    for row in plan_report(items, frames):
        if row["lit_sr"] > 0 and row["protected"] > limit:
            out.append((row["name"], row["frame"], row["protected"], row["core_sr"], row["upper_sr"]))
    return out


def aimed_lamp(xn=0.0, yn=0.2, frame=RIM_FRAME, distance=1.0, size=0.3, energy=5.0):
    """A test lamp placed on the mirror ray of disc point (x_n, y_n), facing the ball: its
    image lands right there. The default sits in the centre of the relief."""
    disc = Disc(frame)
    p, n, r = disc.reflect(disc.ray(xn, yn))
    centre = add(p, scale(unit(r), distance))
    return light.make_light("08_test_aimed", ("home",), "AREA", 4000.0, energy, centre, "08_test",
                            "test lamp aimed into the relief", "acceptance test only",
                            target=HERO, size=(size, size), diffuse=False)


def trajectory(item, frames=FRAMES):
    """Centroid of one lamp's mirror image per frame: (frame, px, py, rho, phi) or None."""
    out = []
    for f in frames:
        fp = footprint(f, item)
        if "centroid" in fp:
            out.append((f, *fp["centroid_px"], fp["centroid"][2], fp["centroid"][3]))
        else:
            out.append((f, None, None, None, None))
    return out


def report(plan_names=("r3", "r4", "r5")):
    lines = ["## Round 5 · mirror images of the lamps on the gold ball (calculated, law of reflection)",
             f"Zones: core rho <= {CORE}, upper third y_n >= {UPPER:.3f}, rim band {BAND[0]}-{BAND[1]} below it. "
             "Solid angles in millisteradians as seen from the specular points; 'protected' is the lit share "
             "in core or upper third (overlap counted twice).", "",
             "| plan | lamp | frame | lamp msr | core msr | upper msr | band msr | protected | blocked | "
             "centroid px | rho | phi° | arc° | width rho |", "|---|---|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for plan in plan_names:
        for r in plan_report(check.PLANS[plan]("home", SPEC)):
            c, px = r["centroid"], r["centroid_px"]
            lines.append(f"| {plan} | {r['name']} | {r['frame']} | {r['total_sr'] * 1e3:.2f} | {r['core_sr'] * 1e3:.2f} | "
                         f"{r['upper_sr'] * 1e3:.2f} | {r['band_sr'] * 1e3:.2f} | {r['protected']:.2f} | "
                         f"{r['blocked']:.0%} | " + (f"({px[0]:.0f}, {px[1]:.0f}) | {c[2]:.3f} | {c[3]:.0f} | "
                                                     if c else "— | — | — | ")
                         + (f"{r['arc']:.0f} | {r['width']:.3f} |" if r["arc"] is not None else "— | — |"))
    lines.append("")
    zs = {f: zone_solid_angles(f, n=81) for f in (279, 432)}
    lines.append("Reflected solid angle per zone (sr): " + "; ".join(
        f"{f}: " + ", ".join(f"{k} {v:.2f}" for k, v in z.items()) for f, z in zs.items()))
    lines.append("")
    lines.append("## Round 5 · three candidates for the rim strip, one error function")
    lines.append("| candidate | error | protected | outside band | blocked | missing | arc | width | placement | "
                 "centre (m) | size (m) | spread° | 432 centroid rho / phi° | arc° |")
    lines.append("|---|---|---|---|---|---|---|---|---|---|---|---|---|---|")
    for r in optimise():
        it, p = r["item"], r["parts"]
        fp = r["rows"][432]
        cen = fp.get("centroid")
        lines.append(f"| {r['name']} | {r['error']:.3f} | " + " | ".join(f"{p[k]:.2f}" for k in (
            "protected", "outside_band", "blocked", "missing", "arc", "width", "placement")) +
            f" | ({', '.join(f'{v:.3f}' for v in it['location'])}) | {it['size'][0]:.3f}×{it['size'][1]:.3f} | "
            f"{math.degrees(it['spread']):.1f} | " + (f"{cen[2]:.3f} / {cen[3]:.0f} | {fp.get('arc_deg', 0):.0f} |"
                                                       if cen else "— | — |"))
    return "\n".join(lines)


# ---------------------------------------------------------------- scoring a rendered PNG

def disc_pixels(frame, width=None, height=None):
    """[(px, py, rho, y_n)] for every pixel centre inside the ball, by the angular disc of Disc."""
    width, height = width or check.WIDTH, height or check.HEIGHT
    disc = Disc(frame)
    k = width / check.WIDTH
    cx, cy = disc.centre_px[0] * k, disc.centre_px[1] * k
    reach = disc.radius_px * k * 1.08 + 2
    eye, forward, right, up, shift, lens = check.camera_any(frame)
    s = check.CAM["sensor"] / lens
    out = []
    for py in range(max(0, int(cy - reach)), min(height, int(cy + reach) + 1)):
        for px in range(max(0, int(cx - reach)), min(width, int(cx + reach) + 1)):
            u, v = (px + 0.5) / width, (py + 0.5) / height
            d = unit(tuple(f + s * ((u - 0.5 + shift) * r + (0.5 - v) * w * height / width)
                           for f, r, w in zip(forward, right, up)))
            a = math.acos(max(-1.0, min(1.0, dot(d, disc.w))))
            rho = a / disc.alpha
            if rho > 1.0:
                continue
            t = sub(d, scale(disc.w, dot(d, disc.w)))
            n = math.sqrt(dot(t, t))
            yn = rho * dot(t, disc.ey) / n if n > 1e-15 else 0.0
            out.append((px, py, rho, yn))
    return out


def score_png(path, frame):
    """Round-5 measures of a rendered frame (8-bit PNG, any 16:9 size): centre and upper
    medians, clipped share in the ball mask and in the protected zones, brightest rim-band
    pixels (the glint) and their centroid. Grey uses the ITU-R 601 weights of --score."""
    width, height, rows = check.read_png(path)
    pix = disc_pixels(frame, width, height)
    grey = {(px, py): check.grey(rows[py][px]) for px, py, _, _ in pix}
    ball = [grey[(px, py)] for px, py, _, _ in pix]
    core = [grey[(px, py)] for px, py, rho, yn in pix if rho <= CORE]
    upper = [grey[(px, py)] for px, py, rho, yn in pix if yn >= UPPER]
    prot = [grey[(px, py)] for px, py, rho, yn in pix if rho <= CORE or yn >= UPPER]
    band = [(px, py, rho, yn) for px, py, rho, yn in pix if BAND[0] <= rho <= 1.0 and yn < UPPER]
    med = lambda v: sorted(v)[len(v) // 2] if v else None
    out = dict(frame=frame, ball_px=len(ball), centre_median=med(core), upper_median=med(upper),
               ball_median=med(ball), ball_clipped=sum(g >= 250 for g in ball) / max(1, len(ball)),
               protected_clipped=sum(g >= 250 for g in prot) / max(1, len(prot)),
               peak=max(ball) if ball else None)
    if band:
        values = sorted(grey[(px, py)] for px, py, _, _ in band)
        top = values[int(0.97 * (len(values) - 1))]
        hot = [(px, py, rho, yn) for px, py, rho, yn in band if grey[(px, py)] >= max(top, 1)]
        if hot:
            out["glint_px"] = (sum(h[0] + 0.5 for h in hot) / len(hot), sum(h[1] + 0.5 for h in hot) / len(hot))
            out["glint_rho"] = sum(h[2] for h in hot) / len(hot)
            out["glint_peak"] = max(grey[(h[0], h[1])] for h in hot)
    return out


def round5_commands(out="build/round5-08", seed=None):
    """Commands for the coordinator's assembly (core/proof.py of main), then the scores."""
    seed = SPEC.get("seed", 1729) if seed is None else seed
    base = ("blender -b --factory-startup --disable-autoexec --python-exit-code 1 -P core/proof.py -- "
            "--device CPU --units 5 6 7 8 9 --width 960 --samples 8")
    expr = f'"import bpy; bpy.context.scene.cycles.seed = {seed}"'
    render = "blender -b --factory-startup --disable-autoexec --python-exit-code 1"
    late = (342, 343, 352, 372, 384, 408, 432)
    return [
        f"{base} --frames 279 288 --out {out} --save --skip-render",
        f"{base} --closeup --frames {' '.join(map(str, late))} --out {out} --save --skip-render",
        f"{render} {out}/home.blend --python-expr {expr} -o //seed{seed}/#### -F PNG -f 279 -f 288",
        f"{render} {out}/closeup.blend --python-expr {expr} -o //seed{seed}/#### -F PNG " +
        " ".join(f"-f {f}" for f in late),
        f"python units/08-light/glint.py --score " + " ".join(f"{out}/seed{seed}/{f:04d}.png" for f in FRAMES),
    ]


def main(argv):
    if argv[:1] == ["--score"]:
        for path in argv[1:]:
            digits = "".join(ch for ch in Path(path).stem if ch.isdigit())
            res = score_png(path, int(digits))
            print(path + ": " + ", ".join(f"{k} {v:.3f}" if isinstance(v, float) else f"{k} {v}"
                                          for k, v in res.items()))
        return 0
    if argv[:1] == ["--commands"]:
        print("\n".join(round5_commands()))
        return 0
    print(report())
    print("")
    print("## Round 5 · predicted rim glint centre per frame (calculated, 960x540)")
    rim = {i["name"]: i for i in light.plan("home", SPEC)}["08_ball_rim"]
    for f, px, py, rho, phi in trajectory(rim):
        print(f"- {f}: ({px:.1f}, {py:.1f}) px, rho {rho:.3f}, phi {phi:.0f}°, power {light.energy_at(rim, f):.3f} W")
    print("")
    print("## Round 5 · commands for the assembly")
    for c in round5_commands():
        print(f"- `{c}`")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))


# ---------------------------------------------------------------- the warm curvature gradient

def warm_pose(phi=210.0, rho=0.72, distance=0.9, size=(0.45, 0.45), spread=50.0, tilt=-12.0, frame=RIM_FRAME):
    """Centre, emission direction and long axis of a warm panel mirrored at (rho, phi).

    The panel faces the ball, then turns by ``tilt`` degrees about its rim-wise axis; with
    a soft-box spread the edge mirrored nearer the rim faces the ball more squarely, so the
    reflection brightens toward the rim: a gradient that follows the curvature."""
    xn, yn = rho * math.cos(math.radians(phi)), rho * math.sin(math.radians(phi))
    centre, direction, axis = rim_pose(frame, xn, yn, distance)
    radial = cross(direction, axis)
    a = math.radians(tilt)
    turned = unit(add(scale(direction, math.cos(a)), scale(radial, math.sin(a))))
    axis = unit(sub(axis, scale(turned, dot(axis, turned))))
    return centre, turned, axis


def gradient(fp, split=None):
    """Mean emission of the inner and outer halves of a footprint (by rho), lit patches only."""
    rows = [r for r in fp["rows"] if not r[7] and r[6] > 0]
    if not rows:
        return None
    rhos = sorted(r[2] for r in rows)
    split = split if split is not None else rhos[len(rhos) // 2]
    inner = [r[6] for r in rows if r[2] < split]
    outer = [r[6] for r in rows if r[2] >= split]
    return (sum(inner) / len(inner) if inner else 0.0, sum(outer) / len(outer) if outer else 0.0)
