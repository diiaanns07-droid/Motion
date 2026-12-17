"""Offline evidence for unit 08, without Blender. Every number here is calculated.

* Projection from core/contract.py: which surfaces each stage shows in its own
  pane and whether an emitter could ever reach the lens.
* Room geometry of spec["continuity"] (soffit 2.80 up to y=5.20, niche to 3.10)
  plus the furniture boxes agreed in the round-2 reviews. Segments from every
  lamp to its target surface are tested against it, for the round-1 plan (the
  old erroneous case) and for the current plan.
* Direct light with those shadows (area lights by graded Gauss-Legendre
  quadrature with the Cycles spread profile, spots and points as cone-masked
  spheres) plus an integrating-sphere bounce.
* Matte levels and highlights (mirror ball, glossy planes) after the single
  assembly exposure, compared with AgX white.
* The proof scene of the integrator (core/proof.py) is read with ast, never run,
  for its look and the palette it hands to units without 07.

Run:  python units/08-light/lightcheck.py
"""
import ast
import importlib.util
import math
import sys
from pathlib import Path

sys.dont_write_bytecode = True
UNIT = Path(__file__).resolve().parent
ROOT = UNIT.parents[1]


def _load(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


contract = _load("contract_08", ROOT / "core" / "contract.py")
light = _load("light_08", UNIT / "build.py")
SPEC = contract.SPEC
STATES = tuple(SPEC["panes"]["states"])
CONT = light.continuity(SPEC)
EXPOSURE = float(CONT["exposure_ev"])          # one exposure for every stage
CAM = SPEC["camera"]
SENSOR_H = CAM["sensor"] * 9 / 16
FRAMES = tuple(range(1, SPEC["frames"] + 1))
PREVIEW = FRAMES[::SPEC["preview_step"]]
ROOM = SPEC["room"]
ROOM_TOP = float(ROOM["z"][1])
SOFFIT = float(CONT["soffit_z"])
COVE_Y = float(CONT["cove_start_y"])

MIDDLE_GREY = 0.18
AGX_WHITE_LOW = MIDDLE_GREY * 2 ** 4.026069   # most conservative AgX log ceiling
AGX_WHITE = MIDDLE_GREY * 2 ** 6.5            # assumed Blender AgX/Filmic white
AREA_NORM = {"kernel": 0.25, "physical": 1 / math.pi}   # radiance = k * P / A
LIMIT_DESIGN = 2.0                             # max matte channel after exposure
GLASS_REFLECTANCE = 0.08
WHITE_CARD = (0.85, 0.85, 0.85)
GREY_CARD = (0.18, 0.18, 0.18)
GOLD_F0 = (1.0, 0.71, 0.29)                    # linear Rec.709 reflectance of gold
DIFFUSER_RADIUS = 0.17                         # assumed size of the 06 lamp diffuser
RELIEF_ALBEDO = (0.25, 0.18, 0.13)             # burnt clay, charcoal and linen planes of 06
GL3 = ((-0.7745966692414834, 0.5555555555555556), (0.0, 0.8888888888888888),
       (0.7745966692414834, 0.5555555555555556))


def sub(a, b):
    return (a[0] - b[0], a[1] - b[1], a[2] - b[2])


def dot(a, b):
    return a[0] * b[0] + a[1] * b[1] + a[2] * b[2]


def norm(v):
    n = math.sqrt(dot(v, v))
    return (v[0] / n, v[1] / n, v[2] / n)


# ---------------------------------------------------------------- proof scene

FALLBACK_PALETTE = {"concrete": (0.275, 0.26, 0.225), "oak": (0.142, 0.061, 0.019),
                    "stone": (0.105, 0.084, 0.063), "parquet": (0.142, 0.061, 0.019),
                    "aluminum": (0.038, 0.049, 0.063), "textile": (0.55, 0.405, 0.265),
                    "glass": (0.95, 0.98, 1.0)}


def read_harness(path=ROOT / "core" / "proof.py"):
    """Look, unit exposure and palette of the proof scene, parsed with ast (not run)."""
    out = dict(source="fallback", look="AgX - Medium High Contrast", palette=dict(FALLBACK_PALETTE),
               units_exposure=None)
    try:
        tree = ast.parse(path.read_text(encoding="utf8"))
    except (OSError, SyntaxError, ValueError):
        return out
    colours, names = {}, {}
    for node in ast.walk(tree):
        if isinstance(node, ast.Assign) and len(node.targets) == 1:
            target, value = node.targets[0], node.value
            if isinstance(target, ast.Attribute) and target.attr == "look" and isinstance(value, ast.Constant):
                out["look"] = value.value
            elif isinstance(target, ast.Attribute) and target.attr == "exposure":
                # Round 2: units share continuity.exposure_ev; round 1: a per-stage dict.
                out["units_exposure"] = "continuity" if isinstance(value, ast.IfExp) else "per stage"
            elif isinstance(target, ast.Name) and isinstance(value, ast.Call) \
                    and getattr(value.func, "id", "") == "material" and len(value.args) > 1:
                try:
                    colours[target.id] = tuple(float(c) for c in ast.literal_eval(value.args[1]))
                except (ValueError, TypeError):
                    pass
        if isinstance(node, ast.FunctionDef) and node.name == "palette":
            for item in ast.walk(node):
                if isinstance(item, ast.Return) and isinstance(item.value, ast.Call):
                    names = {kw.arg: kw.value.id for kw in item.value.keywords if isinstance(kw.value, ast.Name)}
    palette = {key: colours[var] for key, var in names.items() if var in colours}
    if set(SPEC["materials"]) <= set(palette):
        out.update(source="core/proof.py", palette=palette)
    return out


HARNESS = read_harness()


def albedo_sets(palette):
    """Design albedos (linear Rec.709) per stage and surface: proof palette and light finishes."""
    concrete = palette["concrete"]
    needles = (0.03, 0.07, 0.035)
    bare = {k: concrete for k in ("far wall", "floor", "ceiling", "side wall")}
    proof = {"far wall": palette["stone"], "veneer": palette["oak"], "floor": palette["parquet"],
             "ceiling": concrete, "side wall": palette["stone"], "island": palette["stone"],
             "table": palette["stone"], "seat": palette["textile"], "console": palette["oak"],
             "relief": RELIEF_ALBEDO, "tree": needles}
    light_finish = {"far wall": (0.60, 0.57, 0.52), "veneer": (0.45, 0.30, 0.17),
                    "floor": (0.38, 0.25, 0.14), "ceiling": (0.75, 0.74, 0.72),
                    "side wall": (0.60, 0.57, 0.52), "island": (0.62, 0.60, 0.56),
                    "table": (0.60, 0.57, 0.52), "seat": (0.55, 0.40, 0.27),
                    "console": (0.30, 0.18, 0.09), "relief": (0.40, 0.30, 0.22), "tree": needles}
    sets = {"harness": {}, "light": {}}
    for stage in STATES:
        warm = stage in light.WARM_STAGES
        sets["harness"][stage] = proof if warm else bare
        sets["light"][stage] = light_finish if warm else {k: (0.36, 0.35, 0.33) for k in bare}
    return sets


ALBEDO = albedo_sets(HARNESS["palette"])


def rho_avg(stage, palette="harness"):
    """Area-weighted mean reflectance of the room, glazing included."""
    a, lum = ALBEDO[palette][stage], light.luminance
    (x0, x1), (y0, y1), (z0, z1) = ROOM["x"], ROOM["y"], ROOM["z"]
    w, d, h = x1 - x0, y1 - y0, z1 - z0
    edges = SPEC["panes"]["edges"]
    glass = (edges[-1] - edges[0]) * h
    stone_end = CONT["stone_x"][1]
    share = (x1 - stone_end) / w if "veneer" in a else 0.0
    parts = [(w * d, lum(a["floor"])), (w * d, lum(a["ceiling"])),
             (w * h * (1 - share), lum(a["far wall"])), (w * h * share, lum(a.get("veneer", a["far wall"]))),
             (2 * d * h + w * h - glass, lum(a["side wall"])), (glass, GLASS_REFLECTANCE)]
    return sum(area * r for area, r in parts) / sum(area for area, _ in parts)


# ---------------------------------------------------------------- geometry

def boxes(stage):
    """Axis-aligned occluders (name, low corner, high corner) of the room in ``stage``."""
    c = CONT
    out = [("soffit slab", (ROOM["x"][0], ROOM["y"][0] - 1.0, SOFFIT), (ROOM["x"][1], COVE_Y, ROOM_TOP + 0.3))]
    if stage in light.WARM_STAGES:
        k = light.CONSOLE
        out.append(("console", (k["x"][0], k["y"][0], k["z"][0]), (k["x"][1], k["y"][1], k["z"][1])))
        i = c["island"]
        out.append(("island", (i["x"][0], i["y"][0], 0.0), (i["x"][1], i["y"][1], i["top_z"])))
    if stage == "home":
        s = c["sofa"]
        out.append(("sofa seat", (s["x"][0], s["y"][0], 0.0), (s["x"][1], s["y"][1], s["seat_z"])))
        out.append(("sofa back", (s["x"][0], s["y"][1] - 0.30, s["seat_z"]), (s["x"][1], s["y"][1], s["back_z"])))
        t = c["table"]
        (tx, ty), (tw, td) = t["center_xy"], t["size_xy"]
        out.append(("table top", (tx - tw / 2, ty - td / 2, t["top_z"] - 0.04), (tx + tw / 2, ty + td / 2, t["top_z"])))
    return out


def segment_box(p, q, lo, hi):
    """True when the open segment p-q passes through the interior of the box."""
    t0, t1 = 0.0, 1.0
    for i in range(3):
        d = q[i] - p[i]
        if abs(d) < 1e-12:
            if p[i] <= lo[i] or p[i] >= hi[i]:
                return False
            continue
        a, b = (lo[i] - p[i]) / d, (hi[i] - p[i]) / d
        if a > b:
            a, b = b, a
        t0, t1 = max(t0, a), min(t1, b)
        if t1 - t0 <= 1e-6:
            return False
    return t1 > 1e-6 and t0 < 1 - 1e-6


def inside_box(p, lo, hi):
    return all(lo[i] < p[i] < hi[i] for i in range(3))


def blocked(p, q, occluders):
    return any(segment_box(p, q, lo, hi) for _, lo, hi in occluders)


def hits_sphere(p, q, centre, radius):
    d = sub(q, p)
    f = sub(p, centre)
    a, b, c = dot(d, d), 2 * dot(f, d), dot(f, f) - radius * radius
    if c < 0:
        return True                                   # starts inside the sphere
    disc = b * b - 4 * a * c
    if disc < 0:
        return False
    s = math.sqrt(disc)
    return any(0 < t < 1 for t in ((-b - s) / (2 * a), (-b + s) / (2 * a)))


# ---------------------------------------------------------------- camera

POSES = {f: contract.pose(f) for f in FRAMES}


def project(frame, p):
    """Normalised (u, v) on the sensor, v up; None when behind the lens."""
    x, y, z, shift = POSES[frame]
    depth = p[1] - y
    if depth <= 1e-6:
        return None
    return (0.5 - shift + (p[0] - x) / depth * CAM["lens"] / CAM["sensor"],
            0.5 + (p[2] - z) / depth * CAM["lens"] / SENSOR_H)


def camera_point(frame):
    x, y, z, _ = POSES[frame]
    return (x, y, z)


def ceiling_blocks(cam, q):
    """True when the soffit slab (y < 5.20, z 2.80-3.10) hides q from cam."""
    return segment_box(cam, q, *boxes("shell")[0][1:])


def stage_at(frame, p):
    """Stage whose screen strip shows p in this frame, or None if outside the frame."""
    uv = project(frame, p)
    if not uv or not (0 <= uv[0] <= 1 and 0 <= uv[1] <= 1):
        return None
    for stage, (a, b) in contract.spans(frame).items():
        if a <= uv[0] < b:
            return stage
    return None


STAGE_SPANS = {s: [] for s in STATES}
for _f in PREVIEW:
    for _s, (_a, _b) in contract.spans(_f).items():
        STAGE_SPANS[_s].append((_f, _a, _b))


def visible_in(stage, p, occluders=None):
    """p projects inside the stage strip on a preview frame and nothing hides it."""
    occluders = boxes(stage) if occluders is None else occluders
    for f, a, b in STAGE_SPANS[stage]:
        uv = project(f, p)
        if uv and a <= uv[0] < b and 0.0 <= uv[1] <= 1.0 and not blocked(camera_point(f), p, occluders):
            return True
    return False


# ---------------------------------------------------------------- receivers

def _steps(lo, hi, step):
    n = max(1, int(round((hi - lo) / step)))
    return [lo + (hi - lo) * i / n for i in range(n + 1)]


def receivers(stage):
    """(group, point, normal) samples on the surfaces of ``stage``."""
    c = CONT
    (x0, x1), y1 = ROOM["x"], ROOM["y"][1]
    out = []
    far_z = sorted(set(_steps(2.40, SOFFIT + 0.08, 0.04) + _steps(0.05, 2.40, 0.15)))
    for x in _steps(x0 + 0.05, x1 - 0.05, 0.25):
        for z in far_z:
            out.append(("far wall", (x, y1, z), (0.0, -1.0, 0.0)))
        for y in _steps(2.5, y1 - 0.05, 0.25):
            out.append(("floor", (x, y, 0.0), (0.0, 0.0, 1.0)))
            if y < COVE_Y:
                out.append(("ceiling", (x, y, SOFFIT), (0.0, 0.0, -1.0)))
    for side, nx in ((x0, 1.0), (x1, -1.0)):
        for y in _steps(0.3, y1 - 0.05, 0.35):
            for z in _steps(0.05, SOFFIT - 0.02, 0.2):
                out.append(("side wall", (side, y, z), (nx, 0.0, 0.0)))
    if stage in light.WARM_STAGES:
        i = c["island"]
        for x in _steps(i["x"][0] + 0.05, i["x"][1] - 0.05, 0.25):
            for y in _steps(i["y"][0] + 0.05, i["y"][1] - 0.05, 0.2):
                out.append(("island", (x, y, i["top_z"]), (0.0, 0.0, 1.0)))
        k = light.CONSOLE
        for x in _steps(k["x"][0] + 0.05, k["x"][1] - 0.05, 0.25):
            out.append(("console", (x, 0.5 * (k["y"][0] + k["y"][1]), k["z"][1]), (0.0, 0.0, 1.0)))
    if stage == "home":
        t = c["table"]
        (tx, ty), (tw, td) = t["center_xy"], t["size_xy"]
        for x in _steps(tx - tw / 2 + 0.05, tx + tw / 2 - 0.05, 0.15):
            for y in _steps(ty - td / 2 + 0.05, ty + td / 2 - 0.05, 0.145):
                out.append(("table", (x, y, t["top_z"]), (0.0, 0.0, 1.0)))
        s = c["sofa"]
        for x in _steps(s["x"][0] + 0.10, s["x"][1] - 0.10, 0.2):
            for y in _steps(s["y"][0] + 0.10, s["y"][1] - 0.40, 0.2):
                out.append(("seat", (x, y, s["seat_z"]), (0.0, 0.0, 1.0)))
        r = light.RELIEF
        for x in _steps(r["x"][0] + 0.05, r["x"][1] - 0.05, 0.15):
            for z in _steps(r["z"][0] + 0.05, r["z"][1] - 0.05, 0.12):
                out.append(("relief", (x, y1 - 0.06, z), (0.0, -1.0, 0.0)))
        tr = c["tree"]
        (cx, cy, _), height, radius = tr["center"], tr["height"], tr["radius"]
        for z in _steps(0.35, height - 0.25, 0.2):
            rz = radius * (1 - z / height)
            for a in range(-60, 61, 30):
                ang = math.radians(a)                 # right side, facing the curtain
                out.append(("tree", (cx + rz * math.cos(ang), cy + rz * math.sin(ang), z),
                            (math.cos(ang), math.sin(ang), 0.0)))
    return out


def surface_of(stage, group, p):
    """Albedo key: in finish/home the far wall is stone left of continuity.stone_x, veneer right."""
    if stage in light.WARM_STAGES and group == "far wall" and p[0] >= CONT["stone_x"][1]:
        return "veneer"
    return group


# ---------------------------------------------------------------- sources

def _nodes(a, b, c, h):
    """Gauss-Legendre nodes on [a, b], graded around c with length scale h."""
    cuts = {a, b}
    for k in (0.0, 0.25, 0.5, 1.0, 2.0, 4.0, 8.0, 16.0, 32.0):
        for s in (c - k * h, c + k * h):
            if a < s < b:
                cuts.add(s)
    cuts = sorted(cuts)
    nodes = []
    for lo, hi in zip(cuts, cuts[1:]):
        mid, half = 0.5 * (lo + hi), 0.5 * (hi - lo)
        nodes.extend((mid + half * t, w * half) for t, w in GL3)
    return nodes


def spread_profile(spread):
    """Cycles soft-box spread: f(cos_e) with power-preserving normalisation."""
    if spread >= math.pi - 1e-6:
        return lambda cos_e: 1.0
    angle = 0.5 * (math.pi - spread)
    tan_s = math.tan(angle)
    k = 2.0 / (2.0 + (2.0 * angle - math.pi) * tan_s)

    def f(cos_e):
        tan_e = math.sqrt(max(0.0, 1.0 - cos_e * cos_e)) / cos_e
        return max((1.0 - tan_s * tan_e) * k, 0.0)
    return f


class Area:
    """Rectangle light; irradiance is computed at unit radiance and scaled by norm."""

    def __init__(self, item):
        self.item = item
        self.c = item["location"]
        self.ex, self.ey, _ = light.axes(item["direction"], item.get("x_hint", (1.0, 0.0, 0.0)))
        self.n = item["direction"]
        self.sx, self.sy = item["size"]
        self.disk = item.get("shape") == "DISK"
        if self.disk:                      # a disk integrates as the square of equal area
            self.disk_r = 0.5 * self.sx
            self.sx = self.sy = self.sx * math.sqrt(math.pi) / 2
        self.profile = spread_profile(item["spread"])
        self.shadow = item.get("use_shadow", True)

    def radiance(self, norm="kernel"):
        return AREA_NORM[norm] * self.item["energy"] / (self.sx * self.sy)

    def flux(self, norm="kernel"):
        return math.pi * self.radiance(norm) * self.sx * self.sy

    def point(self, u, v):
        return tuple(self.c[i] + u * self.ex[i] + v * self.ey[i] for i in range(3))

    def samples(self):
        return [self.point(u * self.sx / 2, v * self.sy / 2) for u in (-1, -0.5, 0, 0.5, 1) for v in (-1, 0, 1)]

    def emits_to(self, q, p=None):
        d = sub(q, p or self.c)
        cos_e = dot(d, self.n) / math.sqrt(dot(d, d))
        return cos_e > 0 and self.profile(cos_e) > 0

    def unit_irradiance(self, p, n, occluders):
        """Irradiance at unit radiance (multiply by radiance(norm))."""
        rel = sub(p, self.c)
        pn = dot(rel, self.n)
        if pn <= 1e-6:
            return 0.0
        pu, pv = dot(rel, self.ex), dot(rel, self.ey)
        cu = min(max(pu, -self.sx / 2), self.sx / 2)
        cv = min(max(pv, -self.sy / 2), self.sy / 2)
        h = math.sqrt(pn * pn + (pu - cu) ** 2 + (pv - cv) ** 2)
        occ = occluders if self.shadow else ()
        total = 0.0
        for v, wv in _nodes(-self.sy / 2, self.sy / 2, cv, h):
            for u, wu in _nodes(-self.sx / 2, self.sx / 2, cu, h):
                s = (self.c[0] + u * self.ex[0] + v * self.ey[0], self.c[1] + u * self.ex[1] + v * self.ey[1],
                     self.c[2] + u * self.ex[2] + v * self.ey[2])
                d = sub(p, s)
                d2 = dot(d, d)
                dist = math.sqrt(d2)
                cos_e = dot(d, self.n) / dist
                cos_r = -dot(d, n) / dist
                if cos_e > 0 and cos_r > 0 and not (occ and blocked(s, p, occ)):
                    total += wu * wv * self.profile(cos_e) * cos_e * cos_r / d2
        return total

    def irradiance(self, p, n, occluders=(), norm="kernel"):
        return self.radiance(norm) * self.unit_irradiance(p, n, occluders)


def smoothstep(t):
    t = min(max(t, 0.0), 1.0)
    return t * t * (3.0 - 2.0 * t)


class Bulb:
    """Spot or point light as a small sphere; spots are masked by their cone."""

    def __init__(self, item):
        self.item = item
        self.c = item["location"]
        self.axis = item["direction"]
        self.r = item["radius"]
        self.spot = item["type"] == "SPOT"
        self.shadow = item.get("use_shadow", True)
        self.intensity = item["energy"] / (4 * math.pi)       # Blender spot = point power
        if self.spot:
            self.cos_half = math.cos(item["spot_size"] / 2)
            self.smooth = (1.0 - self.cos_half) * item["spot_blend"]
            steps, half = 400, item["spot_size"] / 2
            solid = sum(self.mask(math.cos(half * (i + 0.5) / steps)) * math.sin(half * (i + 0.5) / steps)
                        for i in range(steps)) * half / steps * 2 * math.pi
        else:
            solid = 4 * math.pi
        self._flux = self.intensity * solid

    def flux(self, norm="kernel"):
        return self._flux

    def radiance(self, norm="kernel"):
        return self.item["energy"] / (4 * math.pi ** 2 * self.r ** 2)

    def mask(self, cos_a):
        if not self.spot:
            return 1.0
        if cos_a <= self.cos_half:
            return 0.0
        if self.smooth <= 0:
            return 1.0
        return smoothstep((cos_a - self.cos_half) / self.smooth)

    def samples(self):
        r = self.r
        return [self.c] + [tuple(self.c[i] + s * r * (i == k) for i in range(3)) for k in range(3) for s in (-1, 1)]

    def emits_to(self, q, p=None):
        d = sub(q, self.c)
        return self.mask(dot(d, self.axis) / math.sqrt(dot(d, d))) > 0

    def unit_irradiance(self, p, n, occluders):
        d = sub(p, self.c)
        d2 = dot(d, d)
        dist = math.sqrt(d2)
        cos_r = -dot(d, n) / dist
        if cos_r <= 0:
            return 0.0
        if self.shadow and occluders and blocked(self.c, p, occluders):
            return 0.0
        return self.intensity * self.mask(dot(d, self.axis) / dist) * cos_r / d2

    def irradiance(self, p, n, occluders=(), norm="kernel"):
        return self.unit_irradiance(p, n, occluders)


def source(item):
    return Area(item) if item["type"] == "AREA" else Bulb(item)


def legacy_plan(stage, spec=None):
    """Round-1 plan (commit f134de0): the case the round-2 review found blocked."""
    t15, t10 = math.radians(15.0), math.radians(10.0)
    items = [
        light.make_light("08_fill_terrace", STATES, "AREA", 12000, 400, (0.0, 0.40, 1.55), "08_fill",
                         "cold fill", "round 1", direction=(0.0, math.cos(t15), -math.sin(t15)),
                         size=(9.5, 2.6), spread=150.0),
        light.make_light("08_cove_niche", light.WARM_STAGES, "AREA", 3000, 110, (0.0, 5.45, 2.98), "08_warm",
                         "cove", "round 1", direction=(0.0, math.sin(t10), -math.cos(t10)),
                         size=(11.7, 0.08), spread=140.0),
        light.make_light("08_spot_veneer", light.WARM_STAGES, "SPOT", 2700, 650, (1.5, 4.40, 2.90), "08_warm",
                         "veneer", "round 1", target=(1.5, 5.6, 1.0), radius=0.08, cone=50.0, blend=1.0),
        light.make_light("08_spot_table", ("home",), "SPOT", 2400, 300, (1.2, 2.0, 2.90), "08_warm",
                         "table", "round 1", target=(1.2, 2.0, 0.42), radius=0.05, cone=40.0, blend=0.75),
    ]
    if stage not in STATES:
        raise ValueError(stage)
    return [i for i in items if stage in i["stages"]]


def round2_plan(stage, spec=None):
    """Round-2 plan (commit 2b4b3ac): the darker home the round-3 review measured."""
    if stage not in STATES:
        raise ValueError(stage)
    keep = ("08_site_pendant_a", "08_site_pendant_b", "08_cove_niche", "08_spot_veneer",
            "08_console_glow", "08_spot_table")
    items = [i for i in light.light_configs(SPEC) if i["name"] in keep]
    d = light.heading(30.0, 6.0)
    items.append(light.make_light(
        "08_fill_terrace", STATES, "AREA", 12000, 125, (-5.40, 3.25, SOFFIT - 0.10 - 1.15 * math.cos(math.radians(6.0))),
        "08_fill", "raking fill", "round 2", direction=d, x_hint=light.horizontal(30.0), size=(2.2, 2.3),
        spread=60.0, glossy=False))
    items.append(light.make_light(
        "08_lamp_glow", ("home",), "POINT", 2400, 55, light.LAMP_GLOW, "08_warm", "lamp", "round 2",
        radius=0.04, shadow=False, transmission=True))
    items.append(light.make_light(
        "08_relief_side", ("home",), "AREA", 2700, 40, (3.00, 5.12, 1.72), "08_warm", "relief", "round 2",
        direction=light.heading(165.0), x_hint=light.horizontal(165.0), size=(0.30, 1.20), spread=80.0,
        glossy=False))
    items.append(light.make_light(
        "08_tree_rim", ("home",), "SPOT", 3000, 120, (5.30, 3.00, 1.90), "08_warm", "rim", "round 2",
        target=(3.90, 3.05, 1.25), radius=0.06, cone=70.0, blend=0.9, glossy=False))
    return [i for i in items if stage in i["stages"]]


PROBE_WARM = (1.0, 0.52, 0.215)        # WARM colour of core/proof.py


def _harness_area(name, stages, loc, at, power, rgb, width, height=None, glossy=True):
    """An area lamp as core/proof.py lamp() makes it; a disk becomes an equal-area square."""
    if height is None:
        width = height = width * math.sqrt(math.pi) / 2
    return light.make_light(name, stages, "AREA", 2700.0, power, loc, "probe", "temporary lamp",
                            "review probe", target=at, size=(width, height), glossy=glossy, rgb=rgb)


def probe_plan(stage, spec=None):
    """Reconstruction of the round-3 review probe: round 2 plus its temporary lamps, made
    the way the harness lamp() makes lights (area, spread 180 degrees). Powers, the
    evening rectangle and the key and rim positions are from the brief; the disk sizes
    follow the pilot tree lamps and the fabric light the pilot reading light; the raking
    and warm-return geometry is an assumption. Independent of the current plan."""
    items = round2_plan(stage, spec)
    if stage in light.WARM_STAGES:
        items.append(_harness_area("probe_evening", light.WARM_STAGES, (0.0, 0.37, 1.38), (0.0, 4.04, 0.83), 228.0,
                                   (0.49, 0.69, 1.0), 8.72, 2.27, glossy=False))
        rake = dict(next(i for i in round2_plan(stage, spec) if i["name"] == "08_fill_terrace"))
        rake.update(name="probe_stone_rake", energy=69.0)
        items.append(rake)
        items.append(_harness_area("probe_warm_return", light.WARM_STAGES, (0.0, 1.30, 2.30), (0.0, 3.60, 0.60),
                                   63.0, PROBE_WARM, 4.0, 1.0))
    if stage == "home":
        items.append(_harness_area("probe_fabric", ("home",), (0.93, 1.45, 2.2), (0.81, 3.42, 0.25), 61.0,
                                   PROBE_WARM, 1.65))
        items.append(_harness_area("probe_tree_key", ("home",), (2.08, 1.54, 2.57), (3.65, 2.76, 1.2), 83.0,
                                   PROBE_WARM, 0.75))
        items.append(_harness_area("probe_tree_rim", ("home",), (4.61, 3.61, 2.53), (3.65, 2.76, 1.2), 74.0,
                                   PROBE_WARM, 0.55))
    return items


ROUND4_LAMPS = ("08_tree_cold", "08_tree_warm", "08_tree_floor", "08_ball_glint")
ROUND5_LAMPS = ("08_ball_rim", "08_ball_warm", "08_needle_tips")


def _before_round5(stage, spec=None):
    """The current plan without the round-5 lamps, tree lamps back in their old 08_warm group."""
    return [dict(i, group="08_warm") if i["group"] == "08_tree" else dict(i)
            for i in light.plan(stage, spec or SPEC) if i["name"] not in ROUND5_LAMPS]


def round3_plan(stage, spec=None):
    """Round-3 plan (commit b576087): crown key spot, 18 W fabric light, no crown disks or glint."""
    items = [i for i in _before_round5(stage, spec) if i["name"] not in ROUND4_LAMPS]
    if stage != "home":
        return items
    for i in items:
        if i["name"] == "08_fabric_soft":
            i["energy"] = 18.0
    key = light.make_light("08_tree_key", ("home",), "SPOT", 3000, 260, (2.08, 1.54, 2.57), "08_warm", "key",
                           "round 3", target=(3.65, 2.75, 1.35), radius=0.08, cone=50.0, blend=0.8)
    rim = next(n for n, i in enumerate(items) if i["name"] == "08_tree_rim")
    return items[:rim] + [key] + items[rim:]


def round4_plan(stage, spec=None):
    """Round-4 plan (commit 5d67e14): the round-5 lamps out, the 0.14 m ball glint disk back
    in, aimed at the ball centre, keyed 3 / 14 / 4 W at 269 / 288 / 342 and visible to
    diffuse and glossy rays (its point fell on the relief, its swell lit the tree)."""
    items = _before_round5(stage, spec)
    if stage != "home":
        return items
    keys = ((269, 3.0), (288, 14.0), (342, 4.0))
    glint = light.make_light("08_ball_glint", ("home",), "AREA", 3000.0, 14.0, (3.90, 1.55, 2.07), "08_warm",
                             "point reflection on the gold ball", "small hidden disk aimed at the ball; its slow "
                             "swell around the hold draws the eye to the ball", target=tuple(CONT["hero"]["center"]),
                             size=(0.14, 0.14), shape="DISK", keys=keys)
    rim = next(n for n, i in enumerate(items) if i["name"] == "08_tree_rim")
    return items[:rim] + [glint] + items[rim:]


CURRENT = "r5"
PLANS = {"r1": legacy_plan, "r2": round2_plan, "r3": round3_plan, "r4": round4_plan, "r5": light.plan,
         "probe": probe_plan}


def matte_items(plan, stage):
    """Lamps that light matte surfaces (round 5: a mirror-only lamp has diffuse off)."""
    return [i for i in PLANS[plan](stage, SPEC) if i.get("visible_diffuse", True)]
HOLD = 288


def at_frame(plan, frame):
    """Name of ``plan`` with every animated light at its power on ``frame`` (registered once)."""
    if "@" in plan:
        return plan
    name = f"{plan}@{frame}"
    if name not in PLANS:
        base = PLANS[plan]
        PLANS[name] = lambda stage, spec=None: [dict(i, energy=light.energy_at(i, frame)) if i.get("keys") else i
                                                for i in base(stage, spec)]
    return name


def bounce(stage, srcs, palette="harness", norm="kernel"):
    """Integrating-sphere estimate of the mean indirect irradiance, per channel."""
    rho = rho_avg(stage, palette)
    (x0, x1), (y0, y1), (z0, z1) = ROOM["x"], ROOM["y"], ROOM["z"]
    area = 2 * ((x1 - x0) * (y1 - y0) + (x1 - x0) * (z1 - z0) + (y1 - y0) * (z1 - z0))
    k = rho / (area * (1.0 - rho))
    occ = boxes(stage)
    free = [1.0 - sum(any(inside_box(p, lo, hi) for _, lo, hi in occ) for p in s.samples()) / len(s.samples())
            for s in srcs]
    return tuple(sum(f * s.flux(norm) * s.item["color"][i] for f, s in zip(free, srcs)) * k for i in range(3))


# ---------------------------------------------------------------- matte estimates

_VISIBLE, _TABLES, _ROWS = {}, {}, {}


def visible_samples(stage):
    if stage not in _VISIBLE:
        occ = boxes(stage)
        _VISIBLE[stage] = [r for r in receivers(stage) if visible_in(stage, r[1], occ)]
    return _VISIBLE[stage]


def unit_table(stage, plan=CURRENT, samples=None):
    """(sources, rows of (group, point, unit irradiance per source))."""
    key = (stage, plan)
    if samples is None and key in _TABLES:
        return _TABLES[key]
    srcs = [source(item) for item in matte_items(plan, stage)]
    occ = boxes(stage)
    rows = [(g, p, [s.unit_irradiance(p, n, occ) for s in srcs])
            for g, p, n in (samples if samples is not None else visible_samples(stage))]
    if samples is None:
        _TABLES[key] = (srcs, rows)
    return srcs, rows


def estimate(stage, plan=CURRENT, norm="kernel", palette="harness", card=None, samples=None):
    """Scene-linear RGB at exposure 0: [(group, surface, point, rgb)]."""
    key = (stage, plan, norm, palette, card)
    if samples is None and key in _ROWS:
        return _ROWS[key]
    srcs, table = unit_table(stage, plan, samples)
    scale = [s.radiance(norm) if isinstance(s, Area) else 1.0 for s in srcs]
    ind = bounce(stage, srcs, palette, norm)
    rows = []
    for group, p, unit in table:
        surface = surface_of(stage, group, p)
        albedo = card or ALBEDO[palette][stage][surface]
        rgb = [ind[i] + sum(e * k * s.item["color"][i] for e, k, s in zip(unit, scale, srcs)) for i in range(3)]
        rows.append((group, surface, p, tuple(albedo[i] * rgb[i] / math.pi for i in range(3))))
    if samples is None:
        _ROWS[key] = rows
    return rows


def stats(rows, surface=None, exposure=EXPOSURE):
    gain = 2.0 ** exposure
    rgb = [tuple(c * gain for c in r[3]) for r in rows if surface is None or r[1] == surface]
    if not rgb:
        return None
    lum = sorted(light.luminance(c) for c in rgb)
    return dict(n=len(lum), mean=sum(lum) / len(lum), median=lum[len(lum) // 2],
                p95=lum[int(0.95 * (len(lum) - 1))], max=lum[-1], max_channel=max(max(c) for c in rgb),
                red_blue=sum(c[0] for c in rgb) / sum(c[2] for c in rgb))


def ev(value):
    return math.log2(max(value, 1e-9) / MIDDLE_GREY)


def max_channel(stage, exposure=EXPOSURE, **kwargs):
    return max(max(r[3]) for r in estimate(stage, **kwargs)) * 2.0 ** exposure


def warm_share(stage, group="far wall", plan=CURRENT):
    """Share of direct luminous irradiance from sources at or below 3000 K."""
    srcs, table = unit_table(stage, plan)
    scale = [s.radiance() if isinstance(s, Area) else 1.0 for s in srcs]
    warm = total = 0.0
    for g, p, unit in table:
        if g != group:
            continue
        for e, k, s in zip(unit, scale, srcs):
            part = e * k * light.luminance(s.item["color"])
            total += part
            warm += part if s.item["kelvin"] <= light.WARM_KELVIN[1] else 0.0
    return warm / total if total else 0.0


def probe(stage, point, normal, plan=CURRENT, palette="harness", card=None):
    """Luminance after exposure at one point of a surface."""
    rgb = estimate(stage, plan, palette=palette, card=card, samples=[("probe", point, normal)])[0][3]
    return light.luminance(rgb) * 2.0 ** EXPOSURE


# ---------------------------------------------------------------- room boundaries

def first_boundary(origin, d):
    """Name of the room boundary a ray from ``origin`` along ``d`` meets first."""
    (x0, x1), (y0, y1) = ROOM["x"], ROOM["y"]
    edges = SPEC["panes"]["edges"]
    hits = []
    for axis, plane, name in ((0, x0, "side wall"), (0, x1, "side wall"), (1, y1, "far wall"),
                              (2, 0.0, "floor"), (1, y0, "glazing")):
        if abs(d[axis]) < 1e-12:
            continue
        t = (plane - origin[axis]) / d[axis]
        if t > 1e-9:
            hits.append((t, name))
    ceiling = ROOM_TOP if origin[1] >= COVE_Y else SOFFIT
    if d[2] > 1e-12:
        hits.append(((ceiling - origin[2]) / d[2], "ceiling"))
    t, name = min(hits)
    if name == "glazing":
        x = origin[0] + t * d[0]
        if not edges[0] <= x <= edges[-1]:
            return "facade wall"
    return name


def glazing_share(item, samples=6000):
    """Share of a lamp's emitted flux whose first room boundary is the glazing.

    Directions are drawn with a fixed seed: cone-masked for spots, cosine and
    spread weighted for area lights, uniform for points.
    """
    import random
    rnd = random.Random(1729)
    src = source(item)
    ex, ey, ez = light.axes(item["direction"], item.get("x_hint", (1.0, 0.0, 0.0)))
    axis = item["direction"]
    total = hit = 0.0
    emit = src.samples()
    for i in range(samples):
        u, v = rnd.random(), rnd.random()
        if item["type"] == "AREA":
            ct = math.sqrt(u)
            weight = src.profile(ct)
        elif item["type"] == "SPOT":
            ct = 1.0 - u * (1.0 - src.cos_half)
            weight = src.mask(ct)
        else:
            ct = 1.0 - 2.0 * u
            weight = 1.0
        st = math.sqrt(max(0.0, 1.0 - ct * ct))
        phi = 2 * math.pi * v
        d = tuple(ct * axis[k] + st * (math.cos(phi) * ex[k] + math.sin(phi) * ey[k]) for k in range(3))
        total += weight
        if weight and first_boundary(emit[i % len(emit)], d) == "glazing":
            hit += weight
    return hit / total if total else 0.0


# ---------------------------------------------------------------- light paths

def targets(item, stage):
    """Points of the surface each lamp is meant to light."""
    c, name, y1 = CONT, item["name"], ROOM["y"][1]
    if name == "08_fill_terrace":
        return [(x, y1, z) for x in (-5.0, -3.0, -1.0, 1.0) for z in (0.4, 1.4, 2.4)] + \
               [(x, y, 0.0) for x in (-4.0, -1.0, 2.0) for y in (3.0, 4.5)]
    if name.startswith("08_site_pendant"):
        x, y, _ = item["location"]
        return [(x + dx, y + dy, 0.0) for dx in (-0.5, 0.0, 0.5) for dy in (-0.5, 0.0, 0.5)]
    if name == "08_cove_niche":
        return [(x, y1, z) for x in (-5.0, -2.0, 0.0, 2.0, 5.0) for z in (1.6, 2.2, 2.7)]
    if name == "08_spot_veneer":
        tx, _, tz = c["veneer_target"]
        return [(tx + dx, y1, tz + dz) for dx in (-0.4, 0.0, 0.4) for dz in (0.0, 0.4, 0.8)]
    if name == "08_console_glow":
        k = light.CONSOLE
        return [(x, y, 0.0) for x in (0.4, 1.65, 2.9) for y in (5.15, 5.45)] + \
               [(x, y1, 0.1) for x in (0.4, 1.65, 2.9)]
    if name == "08_spot_table":
        tx, ty = c["table"]["center_xy"]
        return [(tx + dx, ty + dy, c["table"]["top_z"]) for dx in (-0.4, 0.0, 0.4) for dy in (-0.2, 0.0, 0.2)]
    if name == "08_lamp_glow":
        return [(x, y1 - 0.06, z) for x in (1.7, 2.1) for z in (1.3, 1.9)] + \
               [(x, y, c["sofa"]["seat_z"]) for x in (1.7, 2.2) for y in (3.3, 3.8)]
    if name == "08_relief_side":
        r = light.RELIEF
        return [(x, y1 - 0.06, z) for x in (r["x"][0] + 0.1, 1.3, r["x"][1] - 0.1) for z in (1.1, 1.7, 2.3)]
    if name == "08_tree_floor":
        return [(x, y, 0.0) for x in (2.8, 3.4, 4.0) for y in (0.9, 1.5, 2.1)]
    if name == "08_ball_glint":
        hx, hy, hz = c["hero"]["center"]
        return [(hx, hy, hz)] + [(hx + dx, hy + 0.25, hz + dz) for dx in (-0.15, 0.15) for dz in (-0.15, 0.15)]
    if name in ("08_tree_rim", "08_tree_key", "08_tree_cold", "08_tree_warm"):
        (cx, cy, _), h, rad = c["tree"]["center"], c["tree"]["height"], c["tree"]["radius"]
        lx, ly, _ = item["location"]
        facing = math.atan2(ly - cy, lx - cx)                 # side of the crown that faces the lamp
        return [(cx + rad * (1 - z / h) * math.cos(facing + a), cy + rad * (1 - z / h) * math.sin(facing + a), z)
                for z in (0.6, 1.2, 1.8) for a in (-0.5, 0.0, 0.5)] + \
               ([tuple(c["hero"]["center"])] if name == "08_tree_key" else [])
    if name == "08_fill_evening":
        s, t = c["sofa"], c["tree"]
        return [(x, y, 0.0) for x in (-4.0, -1.5, 1.0, 3.0) for y in (1.0, 2.5)] + \
               [(x, s["y"][0] + 0.3, s["seat_z"]) for x in (0.0, 1.0, 2.0)] + \
               [(t["center"][0] - 0.3, t["center"][1] - 0.4, z) for z in (0.8, 1.4)] + \
               [(x, c["island"]["y"][0], 0.6) for x in (-3.0, -1.5)]
    if name in ("08_warm_return", "08_fabric_soft"):
        s = c["sofa"]
        tx, ty = c["table"]["center_xy"]
        seat = [(x, y, s["seat_z"]) for x in (s["x"][0] + 0.3, 0.9, s["x"][1] - 0.3) for y in (3.3, 3.8)]
        back = [(x, s["y"][1] - 0.30, s["seat_z"] + 0.2) for x in (0.0, 0.9, 1.8)]
        return seat + back + ([(tx + dx, ty, c["table"]["top_z"]) for dx in (-0.3, 0.3)]
                              if name == "08_warm_return" else [])
    return []


def path_report(plan=CURRENT):
    """Per stage and lamp: emitter samples inside geometry, top clearance and blocked share."""
    out = []
    for stage in STATES:
        occ = boxes(stage)
        for item in PLANS[plan](stage, SPEC):
            src = source(item)
            emit = src.samples()
            top = max(p[2] for p in emit)
            inside = sum(any(inside_box(p, lo, hi) for _, lo, hi in occ) for p in emit)
            pairs = [(p, q) for p in emit for q in targets(item, stage) if src.emits_to(q, p)]
            shell = [b for b in occ if b[0] == "soffit slab"]
            furniture = [b for b in occ if b[0] != "soffit slab"]
            hit = sum(blocked(p, q, shell) for p, q in pairs) if src.shadow else 0
            shade = sum(blocked(p, q, furniture) for p, q in pairs) if src.shadow else 0
            lamp = None
            if item["name"] == "08_lamp_glow":
                lamp = sum(hits_sphere(p, q, light.LAMP_GLOW, DIFFUSER_RADIUS) for p, q in pairs) / max(1, len(pairs))
            under = top <= SOFFIT - light.CLEARANCE + 1e-9 or min(p[1] for p in emit) >= COVE_Y
            out.append(dict(stage=stage, name=item["name"], top=top, under_soffit=under,
                            inside=inside / len(emit), blocked=hit / max(1, len(pairs)),
                            shaded=shade / max(1, len(pairs)), pairs=len(pairs), diffuser=lamp))
    return out


# ---------------------------------------------------------------- highlights

def emitter_visibility(item, stage):
    """Camera path over frames 1-288: frames where a lamp sample is in the frame,
    in sight (no occluder), emitting toward the lens, and both."""
    src = source(item)
    occ = boxes(stage)
    cover = item["name"] == "08_lamp_glow"                 # sits inside the 06 diffuser
    count = dict(in_frame=0, in_sight=0, emits=0, unobstructed=0)
    for f in FRAMES:
        cam = camera_point(f)
        inside = [q for q in src.samples() if (lambda uv: bool(uv) and 0 <= uv[0] <= 1 and 0 <= uv[1] <= 1)(project(f, q))]
        if not inside:
            continue
        count["in_frame"] += 1
        clear = [q for q in inside if not blocked(cam, q, occ) and
                 not (cover and hits_sphere(cam, q, light.LAMP_GLOW, DIFFUSER_RADIUS))]
        count["in_sight"] += bool(clear)
        lit = [q for q in inside if src.emits_to(cam, q)]
        count["emits"] += bool(lit)
        count["unobstructed"] += any(q in clear for q in lit)
    return count


def ball_highlights(frames=(250, 279, 288), plan=CURRENT):
    """Mirror highlights of every home lamp on the hero ball, after exposure."""
    hero = CONT["hero"]
    centre, radius = tuple(hero["center"]), hero["radius"]
    occ = boxes("home")
    gain = 2.0 ** EXPOSURE
    out = []
    for item in PLANS[plan]("home", SPEC):
        src = source(item)
        entry = dict(name=item["name"], glossy=item["visible_glossy"], seen=False, frames=[], radiance=0.0)
        to_light = sub(src.c, centre)
        dist = math.sqrt(dot(to_light, to_light))
        seen = src.emits_to(centre) and not blocked(src.c, centre, [b for b in occ if b[0] == "soffit slab"])
        if isinstance(src, Area):
            cos_e = abs(dot(norm(to_light), src.n))
            angular = math.sqrt(src.sx * src.sy * max(cos_e, 1e-3)) / dist
            l_e = src.radiance()
        else:
            angular = 2 * src.r / dist
            l_e = src.radiance()
        entry.update(seen=bool(seen and item["visible_glossy"]), angular_deg=math.degrees(angular),
                     radiance=l_e * light.luminance(tuple(GOLD_F0[i] * src.item["color"][i] for i in range(3))) * gain)
        if entry["seen"]:
            for f in frames:
                if stage_at(f, centre) != "home":
                    continue
                cam = camera_point(f)
                h = norm(tuple(a + b for a, b in zip(norm(to_light), norm(sub(cam, centre)))))
                spot = tuple(centre[i] + radius * h[i] for i in range(3))
                uv = project(f, spot)
                entry["frames"].append((f, round(uv[0], 4), round(uv[1], 4)))
        entry["point"] = entry["seen"] and entry["angular_deg"] < 6 and entry["radiance"] > 1.0
        out.append(entry)
    return out


GLOSSY = {  # surface: (stages, plane axis, plane coordinate, bounds, GGX roughness, F0)
    "island top": (light.WARM_STAGES, 2, lambda: CONT["island"]["top_z"],
                   lambda p: CONT["island"]["x"][0] <= p[0] <= CONT["island"]["x"][1] and
                   CONT["island"]["y"][0] <= p[1] <= CONT["island"]["y"][1], 0.25, 0.04),
    "parquet": (light.WARM_STAGES, 2, lambda: 0.0, lambda p: 2.6 <= p[1] <= ROOM["y"][1], 0.40, 0.04),
    "console top": (light.WARM_STAGES, 2, lambda: light.CONSOLE["z"][1],
                    lambda p: light.CONSOLE["x"][0] <= p[0] <= light.CONSOLE["x"][1] and
                    light.CONSOLE["y"][0] <= p[1] <= light.CONSOLE["y"][1], 0.40, 0.04),
    "veneer wall": (light.WARM_STAGES, 1, lambda: ROOM["y"][1],
                    lambda p: p[0] >= CONT["stone_x"][1] and light.CONSOLE["z"][1] < p[2] < SOFFIT, 0.40, 0.04),
    "concrete floor": (light.BARE_STAGES, 2, lambda: 0.0, lambda p: 2.6 <= p[1] <= ROOM["y"][1], 0.55, 0.04),
    "concrete wall": (light.BARE_STAGES, 1, lambda: ROOM["y"][1], lambda p: 0.0 < p[2] < SOFFIT, 0.55, 0.04),
}


def plane_highlights(plan=CURRENT):
    """Peak specular luminance after exposure that each lamp throws to the lens via a
    glossy plane (GGX peak estimate, capped by the mirror limit)."""
    out = []
    gain = 2.0 ** EXPOSURE
    for name, (stages, axis, coord, bounds, rough, f0) in GLOSSY.items():
        c0 = coord()
        for stage in stages:
            occ = boxes(stage)
            for item in PLANS[plan](stage, SPEC):
                if not item["visible_glossy"]:
                    continue
                src = source(item)
                side = 1.0 if axis == 2 else -1.0             # floor-like planes face +z, the wall faces -y
                if (src.c[axis] - c0) * side <= 0:
                    continue
                best = 0.0
                for f, a, b in STAGE_SPANS[stage]:
                    cam = camera_point(f)
                    mirror = list(src.c)
                    mirror[axis] = 2 * c0 - src.c[axis]
                    t = (cam[axis] - c0) / (cam[axis] - mirror[axis])
                    hit = tuple(cam[i] + t * (mirror[i] - cam[i]) for i in range(3))
                    uv = project(f, hit)
                    if not (uv and a <= uv[0] < b and 0 <= uv[1] <= 1 and bounds(hit)):
                        continue
                    if blocked(cam, hit, occ) or not src.emits_to(hit) or blocked(src.c, hit, occ):
                        continue
                    d = sub(src.c, hit)
                    dist = math.sqrt(dot(d, d))
                    cos_l = abs(d[axis]) / dist
                    if isinstance(src, Area):
                        cos_e = abs(dot(norm(d), src.n))
                        solid, mask = src.sx * src.sy * max(cos_e, 1e-3) / dist ** 2, src.profile(max(cos_e, 1e-3))
                    else:
                        solid = math.pi * src.r ** 2 / dist ** 2
                        mask = src.mask(dot(norm(sub(hit, src.c)), src.axis))
                    alpha = rough * rough
                    peak = min(1.0, solid / (4 * math.pi * alpha * alpha * max(cos_l, 0.05)))
                    best = max(best, src.radiance() * mask * f0 * peak * light.luminance(src.item["color"]) * gain)
                if best > 0:
                    out.append(dict(surface=name, stage=stage, name=item["name"], peak=best))
    return out


def visible_emitters():
    """Construction bulbs are meant to be seen: projected size and radiance after exposure."""
    rgb = light.kelvin_rgb(light.SITE["kelvin"])
    strength = light.SITE["bulb_strength"]
    out = []
    for x, y, z in light.SITE_PENDANTS:
        px = 0.0
        for f in FRAMES:
            if stage_at(f, (x, y, z)) in light.BARE_STAGES:
                px = max(px, 2 * light.SITE["bulb_radius"] * CAM["lens"] / CAM["sensor"] * 1920 / (y - POSES[f][1]))
        out.append(dict(at=(x, y, z), diameter_px_1920=px,
                        max_channel=strength * max(rgb) * 2.0 ** EXPOSURE,
                        luminance=strength * light.luminance(rgb) * 2.0 ** EXPOSURE))
    return out


# ---------------------------------------------------------------- frame comparison

PATCHES = {
    "wall": ((1.5, ROOM["y"][1], 1.6), (0.0, -1.0, 0.0), "veneer"),
    "seat": ((0.9, 3.55, CONT["sofa"]["seat_z"]), (0.0, 0.0, 1.0), "seat"),
    "table": ((CONT["table"]["center_xy"][0], CONT["table"]["center_xy"][1], CONT["table"]["top_z"]),
              (0.0, 0.0, 1.0), "table"),
}
COMPARE_FRAMES = (115, 173, 250, 279)


def frame_comparison():
    """Same world patches in the four review frames, round 1 vs round 2."""
    out = []
    for f in COMPARE_FRAMES:
        for name, (p, n, surface) in PATCHES.items():
            stage = stage_at(f, p)
            row = dict(frame=f, patch=name, stage=stage)
            if stage:
                present = stage == "home" or name == "wall"
                for plan in ("r1", "r2", "r3", "r4"):
                    row[plan + "_grey"] = probe(stage, p, n, at_frame(plan, f), card=GREY_CARD)
                    if present:
                        key = surface if stage in light.WARM_STAGES else "far wall"
                        row[plan + "_proof"] = probe(stage, p, n, at_frame(plan, f), card=ALBEDO["harness"][stage].get(key))
                        row[plan + "_light"] = probe(stage, p, n, at_frame(plan, f), card=ALBEDO["light"][stage].get(key))
            out.append(row)
    return out


# ---------------------------------------------------------------- variants

def frontal_fill():
    """Variant F1: the round-1 terrace fill lowered to a 2.72 top edge (review start probe)."""
    t15 = math.radians(15.0)
    half = 1.3 * math.cos(t15)
    return light.make_light("08_fill_terrace", STATES, "AREA", 12000, 400, (0.0, 0.40, 2.72 - half), "08_fill",
                            "frontal fill", "variant", direction=(0.0, math.cos(t15), -math.sin(t15)),
                            size=(9.5, 2.6), spread=150.0)


def fill_variants(stage="shell", palette="harness", rib=0.09):
    """Frontal (F1) vs raking (F2) cold fill on the visible far wall of ``stage``:
    mean luminance after exposure, irradiance-weighted incidence and the shadow a
    90 mm rib of 05 casts along the wall (texture read)."""
    occ = boxes(stage)
    walls = [(g, p, n) for g, p, n in visible_samples(stage) if g == "far wall" and p[2] < SOFFIT]
    out = {}
    for label, item in (("F1 frontal", frontal_fill()), ("F2 raking", light.plan(stage, SPEC)[0])):
        src = source(item)
        ind = bounce(stage, [src], palette)
        lum = weight = angle = shadow = 0.0
        for g, p, n in walls:
            e = src.irradiance(p, n, occ)
            albedo = ALBEDO[palette][stage][surface_of(stage, g, p)]
            rgb = [albedo[i] * (e * src.item["color"][i] + ind[i]) / math.pi for i in range(3)]
            lum += light.luminance(rgb) * 2.0 ** EXPOSURE
            d = norm(sub(p, src.c))
            inc = math.acos(min(1.0, max(-1.0, -dot(d, n))))
            weight += e
            angle += e * inc
            shadow += e * rib * math.tan(min(inc, math.radians(85.0)))
        out[label] = dict(mean=lum / len(walls), incidence=math.degrees(angle / weight), rib_shadow=shadow / weight)
    return out


def contributions(stage, point, normal, card, plan=CURRENT, palette="harness"):
    """Luminance after exposure at one point, split by lamp (direct) plus bounce."""
    srcs = [source(item) for item in matte_items(plan, stage)]
    occ = boxes(stage)
    gain = 2.0 ** EXPOSURE
    out = {s.item["name"]: card_lum(card, s.item["color"], s.irradiance(point, normal, occ)) * gain for s in srcs}
    out["bounce"] = card_lum(card, (1.0, 1.0, 1.0), 0.0, bounce(stage, srcs, palette)) * gain
    return out


def card_lum(card, colour, irradiance, extra=(0.0, 0.0, 0.0)):
    return light.luminance(tuple(card[i] * (irradiance * colour[i] + extra[i]) / math.pi for i in range(3)))


def spot_variants():
    """Veneer and table spots at the review start probe (335/177 W) and at the round-1
    powers (650/300 W), both at z = soffit - clearance - radius = 2.735."""
    c = CONT
    tx, ty = c["table"]["center_xy"]
    vx = light.VENEER["xy"][0]
    probes = {
        "veneer head (finish, 173)": ("finish", (vx, ROOM["y"][1], 1.7), (0.0, -1.0, 0.0), "veneer"),
        "veneer left of the cone (finish, 173)": ("finish", (vx - 0.9, ROOM["y"][1], 1.7), (0.0, -1.0, 0.0), "veneer"),
        "veneer right of the cone (finish, 173)": ("finish", (vx + 0.9, ROOM["y"][1], 1.7), (0.0, -1.0, 0.0), "veneer"),
        "table top (home, 279)": ("home", (tx, ty, c["table"]["top_z"]), (0.0, 0.0, 1.0), "table"),
        "floor beside table (home, 279)": ("home", (tx + 1.0, ty + 0.2, 0.0), (0.0, 0.0, 1.0), "floor"),
    }
    base = {"08_spot_veneer": light.VENEER["energy"], "08_spot_table": light.TABLE["energy"]}
    alt = {"08_spot_veneer": 650.0, "08_spot_table": 300.0}
    out = {}
    for name, (stage, p, n, surface) in probes.items():
        for palette in ("harness", "light"):
            part = contributions(stage, p, n, ALBEDO[palette][stage][surface], palette=palette)
            a = sum(part.values())
            b = a + sum(part.get(k, 0.0) * (alt[k] / base[k] - 1.0) for k in alt)
            out[(name, palette)] = (a, b)
    return out


# ---------------------------------------------------------------- round 3: camera 1-432

CLOSEUP = dict(start=(3.98, -1.86, 1.43), end=(3.465, 1.842, 1.36), arc=(-0.30, 0.09), lens_end=51.0,
               hold=288, last=432)                      # brief fallback when core/extension.py is absent
REGIONS_279 = dict(tree=(560, 657, 238, 429), ball=(554, 289, 14), sofa=(101, 352, 396, 467))
DEEP = 0.005          # scene-linear luminance after exposure treated as a deep shadow (proxy of grey < 12)
WIDTH, HEIGHT = 960, 540
DUSK = (0.12 * 0.31, 0.24 * 0.31, 0.49 * 0.31)       # proof world "Dusk": colour x strength
LOCAL_ACCENT = (0.47, 0.47)                          # area kept free in the 432 reflection


def _extension():
    path = ROOT / "core" / "extension.py"
    if not path.exists():
        return None
    sys.path.insert(0, str(ROOT / "core"))
    try:
        return _load("extension_08", path)
    except (ImportError, KeyError):
        return None
    finally:
        sys.path.remove(str(ROOT / "core"))


EXTENSION = _extension()


def _cross(a, b):
    return (a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0])


def closeup_fallback(frame):
    """Camera of the continuation from the round-3 brief: eye, forward, shift, lens."""
    c, hero = CLOSEUP, tuple(CONT["hero"]["center"])
    x, y, z, shift0 = contract.pose(c["hold"])
    start = (x, y, z)
    t = (frame - c["hold"]) / (c["last"] - c["hold"])
    u = t ** 3 * (10 - 15 * t + 6 * t * t)
    d0, d1 = math.dist(start, hero), math.dist(c["end"], hero)
    p = (d0 - d0 * (d1 / d0) ** u) / (d0 - d1)
    bend = math.sin(math.pi * p) ** 2
    base = tuple(a + (b - a) * p for a, b in zip(start, c["end"]))
    eye = (base[0] + c["arc"][0] * bend, base[1], base[2] + c["arc"][1] * bend)
    k = 1 - (1 - u) ** 4
    to_hero = norm(sub(hero, eye))
    forward = norm(tuple((1 - k) * a + k * b for a, b in zip((0.0, 1.0, 0.0), to_hero)))
    return eye, forward, shift0 * (1 - k), CAM["lens"] + (c["lens_end"] - CAM["lens"]) * u


def camera_any(frame):
    """(eye, forward, right, up, shift, lens) for frames 1-432 of the film."""
    if frame <= CLOSEUP["hold"]:
        x, y, z, shift = contract.pose(frame)
        return (x, y, z), (0.0, 1.0, 0.0), (1.0, 0.0, 0.0), (0.0, 0.0, 1.0), shift, CAM["lens"]
    if EXTENSION is not None:
        eye, forward, shift, lens, _ = EXTENSION.camera_at(frame)
    else:
        eye, forward, shift, lens = closeup_fallback(frame)
    right = norm(_cross(forward, (0.0, 0.0, 1.0)))
    return eye, forward, right, _cross(right, forward), shift, lens


def project_px(frame, p):
    """Pixel position (960x540, from the top left) of a world point, or None behind the lens."""
    eye, forward, right, up, shift, lens = camera_any(frame)
    d = sub(p, eye)
    depth = dot(forward, d)
    if depth <= 1e-6:
        return None
    scale = lens / (CAM["sensor"] * depth)
    return ((0.5 - shift + dot(right, d) * scale) * WIDTH, (0.5 - dot(up, d) * scale * 16 / 9) * HEIGHT)


def pixel_ray(frame, px, py):
    """Unit view ray through the centre of a pixel."""
    eye, forward, right, up, shift, lens = camera_any(frame)
    u, v = (px + 0.5) / WIDTH, (py + 0.5) / HEIGHT
    s = CAM["sensor"] / lens
    return eye, norm(tuple(f + s * ((u - 0.5 + shift) * r + (0.5 - v) * w * 9 / 16)
                           for f, r, w in zip(forward, right, up)))


def sphere_hit(origin, d, centre, radius):
    off = sub(origin, centre)
    b = dot(d, off)
    disc = b * b - dot(off, off) + radius * radius
    if disc < 0:
        return None
    t = -b - math.sqrt(disc)
    return t if t > 1e-9 else None


def _cone_hit(origin, d):
    """First hit of a ray with the solid cone standing for the crown (home)."""
    tr = CONT["tree"]
    (cx, cy, _), h, r = tr["center"], tr["height"], tr["radius"]
    best = None
    for i in range(1, 400):
        t = i * 0.02
        p = tuple(origin[k] + t * d[k] for k in range(3))
        if 0.25 < p[2] < h and math.hypot(p[0] - cx, p[1] - cy) < r * (1 - p[2] / h):
            best = t
            break
    if best is None:
        return None
    p = tuple(origin[k] + best * d[k] for k in range(3))
    a = math.atan2(p[1] - cy, p[0] - cx)
    return best, p, norm((math.cos(a), math.sin(a), r / h))


def trace_room(stage, origin, d):
    """(kind, point, normal, surface) of the first surface a ray meets in the room model."""
    (x0, x1), (y0, y1) = ROOM["x"], ROOM["y"]
    hits = []
    for axis, plane, n, kind in ((0, x0, (1, 0, 0), "side wall"), (0, x1, (-1, 0, 0), "side wall"),
                                 (1, y1, (0, -1, 0), "far wall"), (2, 0.0, (0, 0, 1), "floor"),
                                 (1, y0, (0, 1, 0), "glazing")):
        if abs(d[axis]) > 1e-12:
            t = (plane - origin[axis]) / d[axis]
            if t > 1e-6:
                hits.append((t, kind, n))
    if d[2] > 1e-12:
        t = (SOFFIT - origin[2]) / d[2]
        p = tuple(origin[k] + t * d[k] for k in range(3))
        if p[1] < COVE_Y:
            hits.append((t, "ceiling", (0, 0, -1)))
        else:
            hits.append(((ROOM_TOP - origin[2]) / d[2], "ceiling", (0, 0, -1)))
    for name, lo, hi in boxes(stage)[1:]:
        t0, t1, n0 = 0.0, 1e9, None
        for k in range(3):
            if abs(d[k]) < 1e-12:
                if not lo[k] < origin[k] < hi[k]:
                    t0 = 2e9
                continue
            a, b = (lo[k] - origin[k]) / d[k], (hi[k] - origin[k]) / d[k]
            n = tuple((-1.0 if d[k] > 0 else 1.0) if i == k else 0.0 for i in range(3))
            if a > b:
                a, b = b, a
            if a > t0:
                t0, n0 = a, n
            t1 = min(t1, b)
        if n0 and t0 < t1 and t0 > 1e-6:
            hits.append((t0, name, n0))
    if stage == "home":
        cone = _cone_hit(origin, d)
        if cone:
            hits.append((cone[0], "tree", cone[2]))
    t, kind, n = min(hits)
    p = tuple(origin[k] + t * d[k] for k in range(3))
    if kind == "glazing":
        edges = SPEC["panes"]["edges"]
        if edges[0] <= p[0] <= edges[-1] and 0.0 < p[2] < SOFFIT:
            return "window", p, n, None
        kind = "side wall"
    surface = {"sofa seat": "seat", "sofa back": "seat", "table top": "table", "console": "console",
               "island": "island", "tree": "tree"}.get(kind, kind)
    return kind, p, n, surface


_SEEN = {}


def seen_luminance(stage, kind, p, n, surface, plan=CURRENT, palette="harness"):
    """Luminance after exposure of what a reflected ray meets (cached on an 8 cm grid)."""
    if kind == "window":
        return light.luminance(DUSK) * 2.0 ** EXPOSURE
    key = (stage, plan, palette, kind, tuple(round(c / 0.08) for c in p))
    if key not in _SEEN:
        if surface == "far wall" and stage in light.WARM_STAGES and p[0] >= CONT["stone_x"][1]:
            surface = "veneer"
        albedo = ALBEDO[palette][stage].get(surface, ALBEDO[palette][stage]["side wall"])
        _SEEN[key] = probe(stage, p, n, plan, palette, card=albedo)
    return _SEEN[key]


def mirror_sources(stage, origin, d, plan=CURRENT):
    """Lamps a reflected ray meets directly (only those visible to glossy rays)."""
    out = []
    for item in PLANS[plan](stage, SPEC):
        if not item["visible_glossy"]:
            continue
        src = source(item)
        if isinstance(src, Bulb):
            t = sphere_hit(origin, d, src.c, src.r)
            if t is not None and src.emits_to(origin):
                out.append((t, item["name"], src.radiance() * src.mask(dot(norm(sub(origin, src.c)), src.axis))))
        else:
            denom = dot(d, src.n)
            if abs(denom) < 1e-9:
                continue
            t = dot(sub(src.c, origin), src.n) / denom
            if t <= 0:
                continue
            p = tuple(origin[k] + t * d[k] for k in range(3))
            rel = sub(p, src.c)
            inside = (math.sqrt(dot(rel, rel)) <= src.disk_r if src.disk else
                      abs(dot(rel, src.ex)) <= src.sx / 2 and abs(dot(rel, src.ey)) <= src.sy / 2)
            if inside and denom < 0:
                out.append((t, item["name"], src.radiance()))
    return out


def ball_view(frame, plan=CURRENT, palette="harness", step=1, radius_px=None):
    """Mirror-ball pixels of one frame: [(px, py, luminance, what, lamp)] after exposure."""
    plan = at_frame(plan, frame)
    hero = tuple(CONT["hero"]["center"])
    r = CONT["hero"]["radius"]
    centre = project_px(frame, hero)
    edge = project_px(frame, tuple(hero[i] + (r if i == 2 else 0.0) for i in range(3)))
    disc = abs(centre[1] - edge[1])
    reach = radius_px if radius_px is not None else disc
    gold = light.luminance(GOLD_F0)
    out = []
    for py in range(int(centre[1] - reach), int(centre[1] + reach) + 1, step):
        for px in range(int(centre[0] - reach), int(centre[0] + reach) + 1, step):
            if (px - centre[0]) ** 2 + (py - centre[1]) ** 2 > reach * reach:
                continue
            eye, d = pixel_ray(frame, px, py)
            t = sphere_hit(eye, d, hero, r)
            if t is None:
                continue
            hit = tuple(eye[k] + t * d[k] for k in range(3))
            n = norm(sub(hit, hero))
            refl = norm(tuple(d[k] - 2 * dot(d, n) * n[k] for k in range(3)))
            kind, p, sn, surface = trace_room("home", hit, refl)
            lamps = [m for m in mirror_sources("home", hit, refl, plan) if m[0] < math.dist(hit, p)]
            if lamps:
                t_l, name, l_e = min(lamps)
                out.append((px, py, gold * l_e * 2.0 ** EXPOSURE, "lamp", name))
            else:
                out.append((px, py, gold * seen_luminance("home", kind, p, sn, surface, plan, palette),
                            kind, None))
    return out


CROWN_SIGMA = 3.0       # extinction of the needle cloud (1/m), chosen a priori, not fitted
CROWN_LOW = 0.25        # lowest branches


def _inside_crown(p):
    tr = CONT["tree"]
    (cx, cy, _), h, r = tr["center"], tr["height"], tr["radius"]
    return CROWN_LOW < p[2] < h and math.hypot(p[0] - cx, p[1] - cy) < r * (1 - p[2] / h)


def _crown_span(origin, d, step=0.01):
    """First (entry, exit) distances of a ray inside the crown, by marching its bounding cylinder."""
    tr = CONT["tree"]
    (cx, cy, _), h, r = tr["center"], tr["height"], tr["radius"]
    ox, oy = origin[0] - cx, origin[1] - cy
    a = d[0] ** 2 + d[1] ** 2
    if a < 1e-12:
        return None
    b = 2 * (ox * d[0] + oy * d[1])
    c = ox * ox + oy * oy - r * r
    disc = b * b - 4 * a * c
    if disc <= 0:
        return None
    t0, t1 = max(0.0, (-b - math.sqrt(disc)) / (2 * a)), (-b + math.sqrt(disc)) / (2 * a)
    entry = None
    t = t0
    while t <= t1:
        inside = _inside_crown(tuple(origin[k] + t * d[k] for k in range(3)))
        if inside and entry is None:
            entry = t
        elif not inside and entry is not None:
            return entry, t
        t += step
    return (entry, t1) if entry is not None else None


def _crown_path(p, target, step=0.02):
    """Length of the segment p -> target that runs inside the crown."""
    d = sub(target, p)
    length = math.sqrt(dot(d, d))
    d = tuple(c / length for c in d)
    inside, t = 0.0, step / 2
    while t < length:
        if _inside_crown(tuple(p[k] + t * d[k] for k in range(3))):
            inside += step
        elif t > 2.0:
            break
        t += step
    return inside


CROWN_SHOOT = 0.08      # shoot size setting the width of the canopy hot spot (m), chosen a priori


def _shared_gap(p, lamp, eye):
    """Optical depth the lamp path shares with the line of sight (Kuusk hot spot): a lamp near
    the camera reaches the needles the camera sees through the same gaps."""
    d_lamp, d_eye = _crown_path(p, lamp), _crown_path(p, eye)
    overlap = min(d_lamp, d_eye)
    if overlap <= 0:
        return 0.0
    half = 0.5 * math.acos(max(-1.0, min(1.0, dot(norm(sub(lamp, p)), norm(sub(eye, p))))))
    if half < 1e-6:
        return CROWN_SIGMA * overlap
    k = 2.0 * math.sin(half) / CROWN_SHOOT
    return CROWN_SIGMA * (1.0 - math.exp(-k * overlap)) / k


def needle_luminance(p, plan=CURRENT, palette="harness", toward=None, hotspot=False):
    """Luminance after exposure of a needle at p inside the crown: every lamp attenuated by the
    needle cloud on its way in, random needle orientation (mean cosine 0.5). With ``hotspot``
    the attenuation of each lamp is conditioned on the camera seeing the needle (round 4)."""
    srcs = [source(item) for item in matte_items(plan, "home")]
    albedo = ALBEDO[palette]["home"]["tree"]
    occ = boxes("home")[:1]
    rgb = [0.0, 0.0, 0.0]
    for s in srcs:
        to = sub(s.c, p)
        n = norm(to)
        e = s.irradiance(p, n, occ)
        if e <= 0:
            continue
        tau = CROWN_SIGMA * _crown_path(p, s.c)
        if hotspot and toward is not None:
            tau -= _shared_gap(p, s.c, toward)
        e *= 0.5 * math.exp(-tau)
        for i in range(3):
            rgb[i] += e * s.item["color"][i]
    ind = bounce("home", srcs, palette)
    depth = 0.0 if toward is None else _crown_path(p, toward)
    rgb = [albedo[i] * (rgb[i] + ind[i] * math.exp(-CROWN_SIGMA * depth)) / math.pi for i in range(3)]
    return light.luminance(rgb) * 2.0 ** EXPOSURE


def crown_view(frame=279, plan=CURRENT, palette="harness", step=4, region=None, hotspot=False):
    """Pixels of the tree region: each ray meets a needle at a stratified exponential depth
    or passes through a gap to the room behind (deterministic, no random seed needed)."""
    plan = at_frame(plan, frame)
    x0, x1, y0, y1 = region or REGIONS_279["tree"]
    hero = tuple(CONT["hero"]["center"])
    golden = (math.sqrt(5) - 1) / 2
    out, i = [], 0
    for py in range(y0, y1 + 1, step):
        for px in range(x0, x1 + 1, step):
            i += 1
            eye, d = pixel_ray(frame, px, py)
            if sphere_hit(eye, d, hero, CONT["hero"]["radius"]) is not None:
                continue                                      # the ball is measured on its own
            span = _crown_span(eye, d)
            q = (i * golden) % 1.0
            depth = -math.log(1.0 - q) / CROWN_SIGMA
            if span and depth < span[1] - span[0]:
                p = tuple(eye[k] + (span[0] + depth) * d[k] for k in range(3))
                out.append(needle_luminance(p, plan, palette, toward=eye, hotspot=hotspot))
            else:
                start = tuple(eye[k] + ((span[1] + 0.01) if span else 0.0) * d[k] for k in range(3))
                kind, hit, n, surface = trace_room("home", start, d)
                if kind == "tree":
                    kind, hit, n, surface = "side wall", hit, n, "side wall"
                out.append(seen_luminance("home", kind, hit, n, surface, plan, palette))
    return out


def region_proxies(plan=CURRENT, palette="harness", frame=279, tree_step=4, ball_step=2):
    """Calculated stand-ins for the three review regions of frame 279 (not pixels)."""
    plan = at_frame(plan, frame)
    occ_tree = crown_view(frame, plan, palette, step=tree_step)
    s = CONT["sofa"]
    sx0, sx1, sy0, sy1 = REGIONS_279["sofa"]
    sofa = []
    for i in range(25):
        x = s["x"][0] + (s["x"][1] - s["x"][0]) * (i + 0.5) / 25
        for j in range(6):
            for p, n in (((x, s["y"][0] + 0.05 + j * 0.15, s["seat_z"]), (0.0, 0.0, 1.0)),
                         ((x, s["y"][0], 0.05 + j * 0.06), (0.0, -1.0, 0.0)),
                         ((x, s["y"][1] - 0.30, s["seat_z"] + 0.03 + j * 0.05), (0.0, -1.0, 0.0))):
                pix = project_px(frame, p)
                if pix and sx0 <= pix[0] <= sx1 and sy0 <= pix[1] <= sy1:
                    sofa.append(probe("home", p, n, plan, palette, card=ALBEDO[palette]["home"]["seat"]))
    bx, by, br = REGIONS_279["ball"]
    ball = sorted(v[2] for v in ball_view(frame, plan, palette, step=ball_step, radius_px=br))
    occ_tree.sort()
    sofa.sort()
    return dict(tree_deep=sum(v < DEEP for v in occ_tree) / len(occ_tree), tree_median=occ_tree[len(occ_tree) // 2],
                tree_n=len(occ_tree), sofa_median=sofa[len(sofa) // 2], sofa_n=len(sofa),
                ball_median=ball[len(ball) // 2], ball_n=len(ball))


def closeup_audit(frames=(279, 288, 342, 352, 432), plan=CURRENT, step=None):
    """What the gold ball shows: share of window, lamps seen and their size, after exposure."""
    out = []
    for f in frames:
        hero = tuple(CONT["hero"]["center"])
        centre = project_px(f, hero)
        edge = project_px(f, tuple(hero[i] + (CONT["hero"]["radius"] if i == 2 else 0.0) for i in range(3)))
        disc = abs(centre[1] - edge[1])
        pix = ball_view(f, plan, step=step or max(1, int(disc / 6)))
        lamps = {}
        for px, py, lum, what, name in pix:
            if what == "lamp":
                lamps.setdefault(name, []).append((px, py, lum))
        area = (step or max(1, int(disc / 6))) ** 2
        out.append(dict(frame=f, disc_px=disc, centre=centre, samples=len(pix),
                        window=sum(1 for p in pix if p[3] == "window") / len(pix),
                        lamps={k: dict(px=len(v) * area, peak=max(x[2] for x in v),
                                       at=(sum(x[0] for x in v) / len(v) / WIDTH, sum(x[1] for x in v) / len(v) / HEIGHT))
                               for k, v in lamps.items()},
                        brightest=max(p[2] for p in pix)))
    return out


def key_highlight(frame, plan=CURRENT):
    """Analytic mirror highlight of every glossy-visible point lamp or small disk on the ball:
    (name, u, v) from the top left."""
    hero = tuple(CONT["hero"]["center"])
    r = CONT["hero"]["radius"]
    eye = camera_any(frame)[0]
    out = []
    for item in PLANS[plan]("home", SPEC):
        if not item["visible_glossy"] or (item["type"] == "AREA" and item.get("shape") != "DISK"):
            continue
        src = source(item)
        if not src.emits_to(hero) or blocked(src.c, hero, boxes("home")[:1]):
            continue
        h = norm(tuple(a + b for a, b in zip(norm(sub(src.c, hero)), norm(sub(eye, hero)))))
        pix = project_px(frame, tuple(hero[i] + r * h[i] for i in range(3)))
        out.append((item["name"], pix[0] / WIDTH, pix[1] / HEIGHT))
    return out


AUDIT_FRAMES = (115, 173, 279, 288, 342, 352, 432)


def frame_audit(frames=AUDIT_FRAMES, plan=CURRENT, stride=1):
    """Per frame: deep-shadow and clipped shares of the visible matte samples, lamps the
    soffit hides from the lens, lamps facing the lens (before ray-visibility flags) and
    light paths cut by the soffit or niche (path_report)."""
    paths = {(r["stage"], r["name"]): r for r in path_report(plan)}
    out = []
    for f in frames:
        if f <= CLOSEUP["hold"]:
            spans = contract.spans(f)
        else:
            spans = {"home": (0.0, 1.0)}
        rows, hidden, seen, cuts, mirror = [], {}, {}, {}, {}
        plan_f = at_frame(plan, f)
        for stage, (a, b) in spans.items():
            occ = boxes(stage)
            eye = camera_any(f)[0]
            for g, p, n in receivers(stage)[::stride]:
                pix = project_px(f, p)
                if not pix or not (a * WIDTH <= pix[0] < b * WIDTH and 0 <= pix[1] <= HEIGHT):
                    continue
                if dot(n, sub(eye, p)) <= 0 or blocked(eye, p, occ):
                    continue
                rows.append(probe(stage, p, n, plan_f, card=ALBEDO["harness"][stage][surface_of(stage, g, p)]))
            for item in PLANS[plan_f](stage, SPEC):
                src = source(item)
                cover = item["name"] == "08_lamp_glow"             # inside the 06 diffuser
                pts = [q for q in src.samples() if (lambda px: px and 0 <= px[0] <= WIDTH and 0 <= px[1] <= HEIGHT)(project_px(f, q))]
                if pts:
                    facing = any(src.emits_to(eye, q) and not blocked(eye, q, occ) and
                                 not (cover and hits_sphere(eye, q, light.LAMP_GLOW, DIFFUSER_RADIUS))
                                 for q in pts)
                    if not item.get("visible_diffuse", True):
                        # Round 5: a mirror-only strip faces the ball, so it faces the lens too;
                        # camera and transmission visibility are off (checked by the tests).
                        mirror[item["name"]] = facing
                        continue
                    hidden[item["name"]] = all(blocked(eye, q, occ[:1]) for q in pts)
                    seen[item["name"]] = facing
                cut = paths.get((stage, item["name"]))
                if cut and cut["blocked"] > 0:
                    cuts[item["name"]] = cut["blocked"]
        out.append(dict(frame=f, stages=list(spans), n=len(rows),
                        deep=sum(v < DEEP for v in rows) / max(1, len(rows)),
                        clipped=sum(v > AGX_WHITE_LOW for v in rows) / max(1, len(rows)),
                        median=sorted(rows)[len(rows) // 2] if rows else None,
                        brightest=max(rows) if rows else None,
                        soffit_hidden=sorted(k for k, v in hidden.items() if v),
                        facing_lens=sorted(k for k, v in seen.items() if v),
                        mirror_only_in_frame=sorted(k for k, v in mirror.items() if v),
                        paths_cut=cuts))
    return out


def plafond_luminance(transmission=0.5, plan=CURRENT):
    """Luminance after exposure of the 06 diffuser lit by the lamp bulb inside it."""
    item = next((i for i in PLANS[plan]("home", SPEC) if i["name"] == "08_lamp_glow"), None)
    if item is None:
        return 0.0
    area = 4 * math.pi * DIFFUSER_RADIUS ** 2
    return transmission * item["energy"] / (math.pi * area) * light.luminance(item["color"]) * 2.0 ** EXPOSURE


def relief_hotspot(plan=CURRENT):
    """Peak over median of the relief luminance (proof palette): how hot the side light is."""
    st = stats(estimate("home", plan), "relief")
    return st["max"] / st["median"]


_GLAZING = {}


def flux_table(plan=CURRENT):
    """Per stage and lamp: power, emitted flux, share leaving free of geometry, share that
    reaches the glazing first and share of light paths the soffit or niche cuts."""
    paths = {(r["stage"], r["name"]): r for r in path_report(plan)}
    out = []
    for stage in STATES:
        occ = boxes(stage)
        for item in PLANS[plan](stage, SPEC):
            src = source(item)
            key = (item["name"], item["location"], item["direction"], item["type"])
            if key not in _GLAZING:
                _GLAZING[key] = glazing_share(item, samples=2000)
            free = 1.0 - sum(any(inside_box(p, lo, hi) for _, lo, hi in occ) for p in src.samples()) / len(src.samples())
            out.append(dict(stage=stage, name=item["name"], type=item["type"], energy=item["energy"],
                            kelvin=item["kelvin"], flux=src.flux(), luminous=src.flux() * light.luminance(item["color"]),
                            free=free, glazing=_GLAZING[key], cut=paths[(stage, item["name"])]["blocked"]))
    return out


def highlight_size(frame, plan=CURRENT):
    """Radius in pixels of each glossy point lamp's mirror image on the ball (R * r / 2D)."""
    hero = tuple(CONT["hero"]["center"])
    r = CONT["hero"]["radius"]
    centre = project_px(frame, hero)
    edge = project_px(frame, tuple(hero[i] + (r if i == 2 else 0.0) for i in range(3)))
    disc = abs(centre[1] - edge[1])
    seen = {name for name, _, _ in key_highlight(frame, plan)}
    return {item["name"]: disc * (item["size"][0] / 2 if item["type"] == "AREA" else item["radius"])
            / (2 * math.dist(item["location"], hero))
            for item in PLANS[plan]("home", SPEC) if item["name"] in seen}


SOFT_COMBOS = {                     # label: lamps of the current plan left out (None: round 2)
    "S0 round 2": None,
    "S1 evening front + raking 69 W": ("08_warm_return",),
    "S2 raking 69 W + warm return": ("08_fill_evening",),
    "S1+S2 (chosen)": (),
}
STONE_PROBE = ((-2.0, ROOM["y"][1], 1.4), (0.0, -1.0, 0.0))   # stone wall seen in finish (173)


def soft_light_variants(tree_step=6, base=CURRENT):
    """The review's two soft-light combinations on the frame-279 regions, the warm share
    of the far wall and the raking share on the stone of finish (calculated)."""
    out = {}
    for label, drop in SOFT_COMBOS.items():
        name = "r2"
        if drop is not None:
            name = f"soft:{base}:" + ",".join(drop)
            PLANS[name] = lambda stage, spec=None, drop=drop: [i for i in PLANS[base](stage, spec)
                                                               if i["name"] not in drop]
        row = region_proxies(name, tree_step=tree_step)
        row.update(warm_finish=warm_share("finish", plan=name), warm_home=warm_share("home", plan=name))
        part = contributions("finish", *STONE_PROBE, ALBEDO["harness"]["finish"]["far wall"], plan=name)
        row.update(stone=sum(part.values()), stone_rake=part.get("08_fill_terrace", 0.0) / sum(part.values()))
        out[label] = row
    return out


# ---------------------------------------------------------------- round 4: the ball out of the shadow

ROUND4_PNG = {   # the coordinator's measurements of their renders, recomputed one way (not runs of this tool)
    "r2": dict(tree_below_12=0.786, ball_median=15),
    "r3": dict(tree_below_12=0.567, ball_median=42, sofa_median=121),
}
ROUND4_TARGET = dict(tree_below_12=(0.37, 0.45), ball_median=(60, 75), sofa_median=121)


def variant_a(stage, spec=None):
    """Round-4 variant A: the round-3 key and rim made stronger, same glint, no crown disks."""
    items = [dict(i) for i in round4_plan(stage, spec or SPEC)
             if i["name"] not in ("08_tree_cold", "08_tree_warm", "08_tree_floor")]
    if stage != "home":
        return items
    out = []
    for i in items:
        if i["name"] == "08_tree_rim":
            out.append(light.make_light("08_tree_key", ("home",), "SPOT", 3000, 320, (2.08, 1.54, 2.57), "08_warm",
                                        "key", "variant A", target=(3.85, 2.70, 1.25), radius=0.08, cone=70.0,
                                        blend=0.8, glossy=False))
            i = dict(i, energy=380.0)
        out.append(i)
    return out


PLANS["A"] = variant_a


def crown_dark_threshold(step=4):
    """Luminance threshold that turns the crown model into the review's share of grey < 12,
    fitted on the two renders closest to round 4 (round 3 and the probe): their geometric mean."""
    shares = {"r3": ROUND4_PNG["r3"]["tree_below_12"], "probe": 0.44}
    out = {}
    for plan, share in shares.items():
        v = sorted(crown_view(279, plan, step=step, hotspot=True))
        out[plan] = v[int(share * (len(v) - 1))]
    out["T"] = math.sqrt(out["r3"] * out["probe"])
    return out


def ball_split(frame, plan=CURRENT, radius_px=14, step=1):
    """Median of the ball circle and of its part that is not window or lamp (what this unit lights)."""
    pix = ball_view(frame, plan, step=step, radius_px=radius_px)
    every = sorted(v[2] for v in pix)
    room = sorted(v[2] for v in pix if v[3] not in ("window", "lamp"))
    return dict(median=every[len(every) // 2], room_median=room[len(room) // 2] if room else None,
                window=sum(v[3] == "window" for v in pix) / len(pix))


def needle_fill_variants(threshold=None, step=4, frame=279):
    """Variant A (key and rim) against variant B (cold soft disk, warm return, floor pool) at 279."""
    T = threshold or crown_dark_threshold(step)["T"]
    out = {}
    for label, plan in (("round 3", "r3"), ("A key 320 W cone 70, rim 380 W", "A"), ("B chosen", CURRENT)):
        tree = sorted(crown_view(frame, plan, step=step, hotspot=True))
        ball = ball_split(frame, plan)
        name = at_frame(plan, frame)
        out[label] = dict(tree_median=tree[len(tree) // 2], dark_share=sum(v < T for v in tree) / len(tree),
                          ball_median=ball["median"], ball_room=ball["room_median"],
                          sofa=region_proxies(plan, tree_step=8, ball_step=4)["sofa_median"],
                          wall=probe("home", *PATCHES["wall"][:2], name, card=GREY_CARD),
                          warm=warm_share("home", plan=plan))
    return out


def glint_curve(plan=CURRENT, frames=range(1, CLOSEUP["last"] + 1)):
    """(frame, watts) of every animated light of home over the 60 fps timeline."""
    out = {}
    for item in PLANS[plan]("home", SPEC):
        if item.get("keys"):
            out[item["name"]] = [(f, light.energy_at(item, f)) for f in frames]
    return out


# ---------------------------------------------------------------- round 3: rendered frame score

def read_png(path):
    """(width, height, rows of RGB tuples) of an 8-bit RGB or RGBA PNG, standard library only."""
    import struct
    import zlib
    data = Path(path).read_bytes()
    if data[:8] != b"\x89PNG\r\n\x1a\n":
        raise ValueError("not a PNG file")
    pos, chunks, header = 8, [], None
    while pos < len(data):
        size, kind = struct.unpack(">I4s", data[pos:pos + 8])
        body = data[pos + 8:pos + 8 + size]
        pos += 12 + size
        if kind == b"IHDR":
            header = struct.unpack(">IIBBBBB", body)
        elif kind == b"IDAT":
            chunks.append(body)
        elif kind == b"IEND":
            break
    width, height, depth, colour, _, _, interlace = header
    if depth != 8 or colour not in (2, 6) or interlace:
        raise ValueError("only 8-bit RGB/RGBA non-interlaced PNG is supported")
    bpp = 3 if colour == 2 else 4
    raw = zlib.decompress(b"".join(chunks))
    stride = width * bpp
    prev = bytearray(stride)
    rows = []
    for y in range(height):
        f = raw[y * (stride + 1)]
        line = bytearray(raw[y * (stride + 1) + 1:(y + 1) * (stride + 1)])
        for i in range(stride):
            a = line[i - bpp] if i >= bpp else 0
            b = prev[i]
            c = prev[i - bpp] if i >= bpp else 0
            if f == 1:
                line[i] = (line[i] + a) & 255
            elif f == 2:
                line[i] = (line[i] + b) & 255
            elif f == 3:
                line[i] = (line[i] + (a + b) // 2) & 255
            elif f == 4:
                p = a + b - c
                pa, pb, pc = abs(p - a), abs(p - b), abs(p - c)
                line[i] = (line[i] + (a if pa <= pb and pa <= pc else b if pb <= pc else c)) & 255
        rows.append([tuple(line[x * bpp:x * bpp + 3]) for x in range(width)])
        prev = line
    return width, height, rows


def grey(rgb):
    """8-bit grey as an image library's L conversion computes it (ITU-R 601 weights)."""
    r, g, b = rgb
    return (r * 19595 + g * 38470 + b * 7471 + 0x8000) >> 16


def frame_regions(frame):
    """Review regions of frame 279; for any other frame the inner 80 % of the projected ball."""
    if frame == 279:
        return dict(REGIONS_279)
    hero = tuple(CONT["hero"]["center"])
    r = CONT["hero"]["radius"]
    centre = project_px(frame, hero)
    edge = project_px(frame, tuple(hero[i] + (r if i == 2 else 0.0) for i in range(3)))
    if centre is None or edge is None:
        return {}
    return dict(ball=(round(centre[0]), round(centre[1]), max(1, int(0.8 * abs(centre[1] - edge[1])))))


def score_frame(path, regions=None, frame=None):
    """Measure a rendered 960x540 frame: the review regions (tree share of grey < 12, ball
    and sofa medians), clipped share inside the ball and over the frame."""
    if regions is None:
        if frame is None:
            digits = "".join(ch for ch in Path(path).stem if ch.isdigit())
            frame = int(digits) if digits else 279
        regions = frame_regions(frame)
    width, height, rows = read_png(path)
    if (width, height) != (WIDTH, HEIGHT):
        raise ValueError(f"expected {WIDTH}x{HEIGHT}, got {width}x{height}")
    out = {}
    if "tree" in regions:
        x0, x1, y0, y1 = regions["tree"]
        tree = [grey(rows[y][x]) for y in range(y0, y1 + 1) for x in range(x0, x1 + 1)]
        out["tree_below_12"] = sum(v < 12 for v in tree) / len(tree)
    if "ball" in regions:
        cx, cy, r = regions["ball"]
        ball = sorted(grey(rows[y][x]) for y in range(max(0, cy - r), min(height, cy + r + 1))
                      for x in range(max(0, cx - r), min(width, cx + r + 1)) if (x - cx) ** 2 + (y - cy) ** 2 <= r * r)
        out.update(ball_median=ball[len(ball) // 2], ball_clipped=sum(v >= 250 for v in ball) / len(ball))
    if "sofa" in regions:
        x0, x1, y0, y1 = regions["sofa"]
        sofa = sorted(grey(rows[y][x]) for y in range(y0, y1 + 1) for x in range(x0, x1 + 1))
        out["sofa_median"] = sofa[len(sofa) // 2]
    every = [grey(px) for row in rows for px in row]
    out.update(frame_below_12=sum(v < 12 for v in every) / len(every),
               frame_clipped=sum(v >= 250 for v in every) / len(every))
    return out


# ---------------------------------------------------------------- report

def _fmt(v):
    return "—" if v is None else f"{v:.3f}"


REVIEW_PNG = {   # the coordinator's measurements of their renders (not runs of this tool)
    "r2": dict(tree_below_12=0.801, ball_median=21, sofa_median=28),
    "probe": dict(tree_below_12=0.44, ball_median=68, sofa_median=127),
}
BLENDER = ("blender -b --factory-startup --disable-autoexec --python-exit-code 1 -P core/proof.py -- "
           "--device CPU --units 5 6 7 8 9 --width 960 --samples 8")


def render_commands(out="build/round4-08", seed=None):
    """Exact commands: build and save the assembly, render it at the spec seed, score the frames."""
    seed = SPEC.get("seed", 1729) if seed is None else seed
    expr = f'"import bpy; bpy.context.scene.cycles.seed = {seed}"'
    render = "blender -b --factory-startup --disable-autoexec --python-exit-code 1"
    return [
        f"{BLENDER} --frames 115 173 279 288 --out {out} --save --skip-render",
        f"{BLENDER} --closeup --frames 342 352 432 --out {out} --save --skip-render",
        f"{render} {out}/drawing.blend --python-expr {expr} -o //seed{seed}/#### -F PNG -f 115",
        f"{render} {out}/finish.blend --python-expr {expr} -o //seed{seed}/#### -F PNG -f 173",
        f"{render} {out}/home.blend --python-expr {expr} -o //seed{seed}/#### -F PNG -f 279 -f 288",
        f"{render} {out}/closeup.blend --python-expr {expr} -o //seed{seed}/#### -F PNG -f 342 -f 352 -f 432",
        f"python units/08-light/lightcheck.py --score " + " ".join(
            f"{out}/seed{seed}/{f:04d}.png" for f in (279, 288, 342, 352, 432)),
    ]


def round3_report(lines):
    lines.append("## Round 3 · frame-279 regions (calculated proxies at the single exposure, not pixels)")
    lines.append(f"Tree: share of crown rays below {DEEP} (proxy of grey < 12) and median; sofa and ball "
                 "(r = 14 px) medians; ΔEV against the reconstruction of the review probe.")
    lines.append("| plan | tree deep | tree median | sofa median | ball median | ΔEV tree / sofa / ball vs probe |")
    lines.append("|---|---|---|---|---|---|")
    rows = {plan: region_proxies(plan, tree_step=6) for plan in ("r2", "probe", "r3")}
    ref = rows["probe"]
    for plan, r in rows.items():
        d = [math.log2(r[k] / ref[k]) for k in ("tree_median", "sofa_median", "ball_median")]
        lines.append(f"| {plan} | {r['tree_deep']:.1%} | {r['tree_median']:.4f} | {r['sofa_median']:.3f} | "
                     f"{r['ball_median']:.4f} | {d[0]:+.2f} / {d[1]:+.2f} / {d[2]:+.2f} |")
    lines.append("")
    lines.append("Review PNG measurements (their renders at 960×540, quoted, not run here): " + "; ".join(
        f"{k}: tree <12 {v['tree_below_12']:.1%}, ball {v['ball_median']}, sofa {v['sofa_median']}"
        for k, v in REVIEW_PNG.items()) + ".")
    lines.append("")
    lines.append("## Round 3 · the two soft-light combinations (calculated)")
    lines.append("| combination | tree deep | tree median | sofa | ball | warm share finish / home | "
                 "stone (finish) | raking share on stone |")
    lines.append("|---|---|---|---|---|---|---|---|")
    for label, r in soft_light_variants(base="r3").items():
        lines.append(f"| {label} | {r['tree_deep']:.1%} | {r['tree_median']:.4f} | {r['sofa_median']:.3f} | "
                     f"{r['ball_median']:.4f} | {r['warm_finish']:.0%} / {r['warm_home']:.0%} | {r['stone']:.3f} | "
                     f"{r['stone_rake']:.0%} |")
    lines.append("")
    lines.append("## Round 3 · flux per lamp (calculated; area kernel 0.25·P/A, spot and point P/4π per sr)")
    lines.append("| stage | lamp | type | K | power W | emitted flux W | luminous share | free of geometry | "
                 "to glazing first | paths cut by soffit |")
    lines.append("|---|---|---|---|---|---|---|---|---|---|")
    for r in flux_table():
        lines.append(f"| {r['stage']} | {r['name']} | {r['type']} | {r['kelvin']:.0f} | {r['energy']:.0f} | "
                     f"{r['flux']:.1f} | {r['luminous']:.1f} | {r['free']:.0%} | {r['glazing']:.1%} | {r['cut']:.0%} |")
    lines.append("")
    lines.append("## Round 3 · commands for a real render")
    lines.append("core/proof.py keeps the animated seed off but leaves the Cycles seed at its default; spec "
                 f"seed is {SPEC.get('seed')}. Save the scene, then render it with that seed:")
    for cmd in render_commands():
        lines.append(f"- `{cmd}`")
    lines.append("")


def round4_report(lines):
    cal = crown_dark_threshold()
    lines.append("## Round 4 · two needle fills at frame 279 (calculated proxies, not pixels)")
    lines.append(f"Crown model with the canopy hot spot (shoot {CROWN_SHOOT} m). Dark share = crown rays below "
                 f"{cal['T']:.4f}, the threshold that gives the measured share of grey < 12 for round 3 "
                 f"({cal['r3']:.4f}) and the probe ({cal['probe']:.4f}), geometric mean. Ball: median of the 14 px "
                 "circle and of its room part (no window, no lamp).")
    lines.append("| variant | crown median | dark share (estimate) | ball median | ball room part | sofa | wall (grey card) | warm share home |")
    lines.append("|---|---|---|---|---|---|---|---|")
    for label, r in needle_fill_variants(threshold=cal["T"]).items():
        lines.append(f"| {label} | {r['tree_median']:.4f} | {r['dark_share']:.1%} | {r['ball_median']:.4f} | "
                     f"{r['ball_room']:.4f} | {r['sofa']:.3f} | {r['wall']:.3f} | {r['warm']:.0%} |")
    lines.append("")
    lines.append("Coordinator PNG measurements (their renders, recomputed one way; not run here): " + "; ".join(
        f"{k}: tree < 12 {v['tree_below_12']:.1%}, ball {v['ball_median']}" + (f", sofa {v['sofa_median']}" if "sofa_median" in v else "")
        for k, v in ROUND4_PNG.items()) + f". Targets: tree {ROUND4_TARGET['tree_below_12'][0]:.0%}-"
        f"{ROUND4_TARGET['tree_below_12'][1]:.0%}, ball {ROUND4_TARGET['ball_median'][0]}-{ROUND4_TARGET['ball_median'][1]}, "
        f"sofa about {ROUND4_TARGET['sofa_median']}.")
    lines.append("")
    lines.append("## Round 4 · the light movement on the ball (08_ball_glint, keyed per frame)")
    for name, curve in glint_curve().items():
        values = dict(curve)
        lines.append(f"- {name}: " + ", ".join(f"{f}: {values[f]:.2f} W" for f in (1, 269, 279, 287, 288, 289, 300, 320, 342, 343, 352, 432)))
        steps = [abs(b[1] - a[1]) for a, b in zip(curve, curve[1:])]
        lines.append(f"  largest change between frames {max(steps):.2f} W; 287/288/289 = {values[287]:.3f} / "
                     f"{values[288]:.3f} / {values[289]:.3f} W; constant from 342 to 432 and before 269.")
    lines.append("")
    lines.append("## Round 4 · the gold ball, round 3 → round 4 (calculated mirror reflection)")
    lines.append("| plan | frame | disc px | median | room part | window share | lamps reflected | point highlight (u, v) | radius px |")
    lines.append("|---|---|---|---|---|---|---|---|---|")
    for plan in ("r3", CURRENT):
        for r in closeup_audit(plan=plan):
            reach = max(1, int(r["disc_px"] * 0.8))
            split = ball_split(r["frame"], plan, radius_px=reach, step=max(1, reach // 14))
            keys = key_highlight(r["frame"], plan)
            size = highlight_size(r["frame"], plan)
            hl = "; ".join(f"{n} ({u:.3f}, {v:.3f})" for n, u, v in keys) or "none"
            sz = "; ".join(f"{s:.1f}" for s in size.values()) or "—"
            lamps = ", ".join(f"{k} {v['px']} px" for k, v in r["lamps"].items()) or "none"
            lines.append(f"| {plan} | {r['frame']} | {r['disc_px']:.0f} | {split['median']:.4f} | {_fmt(split['room_median'])} | "
                         f"{r['window']:.0%} | {lamps} | {hl} | {sz} |")
    for n, u, v in key_highlight(CLOSEUP["last"]):
        lines.append(f"- frame 432: {n} sits {math.hypot((u - LOCAL_ACCENT[0]) * WIDTH, (v - LOCAL_ACCENT[1]) * HEIGHT):.0f}"
                     f" px from the free accent area at {LOCAL_ACCENT}.")
    lines.append(f"- camera for 289-432: {'core/extension.py' if EXTENSION else 'brief fallback (no core/extension.py)'}.")
    lines.append("")
    lines.append(f"## Round 4 · frames {', '.join(map(str, AUDIT_FRAMES))}, round 3 → round 4 (calculated, matte samples in view)")
    lines.append("| plan | frame | stages | samples | deep share | clipped share | median | brightest | "
                 "hidden by soffit | facing lens | paths cut by soffit/niche |")
    lines.append("|---|---|---|---|---|---|---|---|---|---|---|")
    for plan in ("r3", CURRENT):
        for r in frame_audit(plan=plan):
            cut = ", ".join(f"{k} {v:.0%}" for k, v in r["paths_cut"].items()) or "none"
            lines.append(f"| {plan} | {r['frame']} | {', '.join(r['stages'])} | {r['n']} | {r['deep']:.1%} | "
                         f"{r['clipped']:.1%} | {_fmt(r['median'])} | {_fmt(r['brightest'])} | "
                         f"{', '.join(r['soffit_hidden']) or 'none'} | {', '.join(r['facing_lens']) or 'none'} | {cut} |")
    lines.append("")
    lines.append("## Round 4 · plafond and relief (calculated)")
    for plan in ("r3", CURRENT):
        lines.append(f"- {plan}: 06 diffuser luminance {plafond_luminance(plan=plan):.2f} after exposure "
                     f"(AgX white {AGX_WHITE_LOW:.2f} conservative); relief peak/median {relief_hotspot(plan):.2f}")
    lines.append("")


def report():
    lines = [f"## Assembly: exposure {EXPOSURE:+.2f} EV for every stage; proof look {HARNESS['look']}; "
             f"palette from {HARNESS['source']} (units exposure in proof.py: {HARNESS['units_exposure']})", ""]
    round4_report(lines)
    round3_report(lines)
    lines.append("## Lamp paths against the soffit, niche and furniture (calculated)")
    lines.append("| plan | stage | lamp | top z | under soffit | samples inside geometry | "
                 "blocked by soffit/niche | shaded by furniture |")
    lines.append("|---|---|---|---|---|---|---|---|")
    for plan in ("r1", "r2", "r3", "r4"):
        for row in path_report(plan):
            extra = f" (closed diffuser would trap {row['diffuser']:.0%}; shadows off)" if row["diffuser"] else ""
            lines.append(f"| {plan} | {row['stage']} | {row['name']} | {row['top']:.3f} | {row['under_soffit']} | "
                         f"{row['inside']:.0%} | {row['blocked']:.0%}{extra} | {row['shaded']:.0%} |")
    lines.append("")
    lines.append("## Sources (current plan)")
    lines.append("| name | type | stages | K | energy W | size / cone | location | aim | glossy | shadow |")
    lines.append("|---|---|---|---|---|---|---|---|---|---|")
    for item in light.light_configs(SPEC):
        if item["type"] == "AREA" and item.get("shape") == "DISK":
            shape = f"disk {item['size'][0]:.2f} m, spread {math.degrees(item['spread']):.0f}°"
        elif item["type"] == "AREA":
            shape = f"{item['size'][0]:.2f}×{item['size'][1]:.2f} m, spread {math.degrees(item['spread']):.0f}°"
        elif item["type"] == "SPOT":
            shape = f"cone {math.degrees(item['spot_size']):.0f}°, blend {item['spot_blend']:.2f}, r {item['radius']:.3f} m"
        else:
            shape = f"point, r {item['radius']:.3f} m"
        power = ("→".join(f"{w:g}" for _, w in item["keys"]) + " (keyed " +
                 "-".join(str(f) for f, _ in item["keys"]) + ")") if item.get("keys") else f"{item['energy']:.0f}"
        lines.append("| %s | %s | %s | %d | %s | %s | (%s) | (%s) | %s | %s |" % (
            item["name"], item["type"], ", ".join(item["stages"]), item["kelvin"], power, shape,
            ", ".join(f"{v:.3f}" for v in item["location"]), ", ".join(f"{v:.3f}" for v in item["direction"]),
            item["visible_glossy"], item["use_shadow"]))
    lines.append("")
    lines.append("## Emitters on the camera path (frames 1-288, before ray-visibility flags; "
                 f"the lamp counts the 06 diffuser as a {DIFFUSER_RADIUS:.2f} m sphere)")
    lines.append("| stage | lamp | in frame | in sight | emits to lens | both |")
    lines.append("|---|---|---|---|---|---|")
    for stage in STATES:
        for item in light.plan(stage, SPEC):
            v = emitter_visibility(item, stage)
            lines.append(f"| {stage} | {item['name']} | {v['in_frame']} | {v['in_sight']} | {v['emits']} | {v['unobstructed']} |")
    for bulb in visible_emitters():
        lines.append(f"- visible bulb at {bulb['at']}: up to {bulb['diameter_px_1920']:.1f} px wide at 1920, "
                     f"luminance {bulb['luminance']:.2f}, max channel {bulb['max_channel']:.2f} after exposure")
    lines.append("")
    for palette, title in (("harness", "proof palette"), ("light", "light finishes")):
        lines.append(f"## Matte luminance after {EXPOSURE:+.2f} EV, {title} (calculated, kernel area norm)")
        lines.append("| stage | surface | n | mean | p95 | max | max channel | R/B | mean EV | r3 mean |")
        lines.append("|---|---|---|---|---|---|---|---|---|---|")
        for stage in STATES:
            rows, old = estimate(stage, at_frame(CURRENT, 279), palette=palette), estimate(stage, "r3", palette=palette)
            for surface in ("far wall", "veneer", "floor", "ceiling", "side wall", "island", "console",
                            "seat", "table", "relief", "tree", None):
                st = stats(rows, surface)
                if st:
                    before = stats(old, surface)
                    lines.append("| %s | %s | %d | %.3f | %.3f | %.3f | %.3f | %.2f | %+.2f | %s |" % (
                        stage, surface or "all visible", st["n"], st["mean"], st["p95"], st["max"],
                        st["max_channel"], st["red_blue"], ev(st["mean"]), _fmt(before and before["mean"])))
        lines.append("")
    lines.append("Warm share of direct light on the far wall: " + ", ".join(
        f"{s} {warm_share(s):.0%}" for s in STATES) + ".")
    lines.append("")
    lines.append("## Highlights after the single exposure (calculated)")
    for h in ball_highlights():
        state = "point" if h["point"] else ("soft" if h["seen"] else "not reflected")
        lines.append(f"- ball · {h['name']}: {state}; glossy={h['glossy']}; source {h['angular_deg']:.1f}° wide; "
                     f"reflected luminance {h['radiance']:.2f}; highlight UV {h['frames']}")
    planes = plane_highlights()
    for h in planes:
        lines.append(f"- {h['surface']} · {h['stage']} · {h['name']}: peak specular luminance {h['peak']:.3f}")
    if not planes:
        lines.append("- glossy planes: no lamp reflection reaches the lens")
    lines.append("")
    lines.append("## Variant comparisons on the same patches (calculated, after exposure)")
    for stage in light.BARE_STAGES:
        for label, v in fill_variants(stage).items():
            lines.append(f"- {stage} far wall · {label}: mean {v['mean']:.3f}, incidence {v['incidence']:.0f}°, "
                         f"90 mm rib shadow {v['rib_shadow'] * 1000:.0f} mm")
    for (name, palette), (a, b) in spot_variants().items():
        lines.append(f"- {name} · {palette}: 335/177 W → {a:.3f}; 650/300 W → {b:.3f}")
    lines.append("")
    lines.append("## Same patches in frames 115, 173, 250, 279 (calculated luminance after exposure)")
    lines.append("| frame | patch | stage | grey card r1 → r2 → r3 → r4 | proof palette r1 → r2 → r3 → r4 | "
                 "light finishes r1 → r2 → r3 → r4 |")
    lines.append("|---|---|---|---|---|---|")
    for row in frame_comparison():
        cells = [" → ".join(_fmt(row.get(f"{plan}_{kind}")) for plan in ("r1", "r2", "r3", "r4"))
                 for kind in ("grey", "proof", "light")]
        lines.append(f"| {row['frame']} | {row['patch']} | {row['stage'] or 'out of frame'} | " + " | ".join(cells) + " |")
    lines.append("")
    lines.append(f"## Clipping margins (max matte channel; AgX white {AGX_WHITE_LOW:.2f} conservative, "
                 f"{AGX_WHITE:.1f} assumed)")
    for stage in STATES:
        lines.append(f"- {stage}: proof {max_channel(stage):.2f}; light finishes {max_channel(stage, palette='light'):.2f}"
                     f" / {max_channel(stage, palette='light', norm='physical'):.2f}; white card "
                     f"{max_channel(stage, palette='light', norm='physical', card=WHITE_CARD):.2f} (kernel / physical)")
    return "\n".join(lines)


def main(argv):
    if argv[:1] == ["--score"]:
        if len(argv) < 2:
            print("usage: lightcheck.py --score FRAME.png [FRAME.png ...]")
            return 2
        for path in argv[1:]:
            score = score_frame(path)
            print(path + ": " + ", ".join(f"{k} {v:.1%}" if isinstance(v, float) else f"{k} {v}"
                                          for k, v in score.items()))
        return 0
    print(report())
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
