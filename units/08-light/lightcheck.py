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


PLANS = {"r1": legacy_plan, "r2": light.plan}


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


def unit_table(stage, plan="r2", samples=None):
    """(sources, rows of (group, point, unit irradiance per source))."""
    key = (stage, plan)
    if samples is None and key in _TABLES:
        return _TABLES[key]
    srcs = [source(item) for item in PLANS[plan](stage, SPEC)]
    occ = boxes(stage)
    rows = [(g, p, [s.unit_irradiance(p, n, occ) for s in srcs])
            for g, p, n in (samples if samples is not None else visible_samples(stage))]
    if samples is None:
        _TABLES[key] = (srcs, rows)
    return srcs, rows


def estimate(stage, plan="r2", norm="kernel", palette="harness", card=None, samples=None):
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


def warm_share(stage, group="far wall", plan="r2"):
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


def probe(stage, point, normal, plan="r2", palette="harness", card=None):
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
    if name == "08_tree_rim":
        (cx, cy, _), h, rad = c["tree"]["center"], c["tree"]["height"], c["tree"]["radius"]
        return [(cx + rad * (1 - z / h) * math.cos(a), cy + rad * (1 - z / h) * math.sin(a), z)
                for z in (0.6, 1.2, 1.8) for a in (0.0, 0.6)]
    return []


def path_report(plan="r2"):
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


def ball_highlights(frames=(250, 279, 288)):
    """Mirror highlights of every home lamp on the hero ball, after exposure."""
    hero = CONT["hero"]
    centre, radius = tuple(hero["center"]), hero["radius"]
    occ = boxes("home")
    gain = 2.0 ** EXPOSURE
    out = []
    for item in light.plan("home", SPEC):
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


def plane_highlights(plan="r2"):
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
                for plan in ("r1", "r2"):
                    row[plan + "_grey"] = probe(stage, p, n, plan, card=GREY_CARD)
                    if present:
                        key = surface if stage in light.WARM_STAGES else "far wall"
                        row[plan + "_proof"] = probe(stage, p, n, plan, card=ALBEDO["harness"][stage].get(key))
                        row[plan + "_light"] = probe(stage, p, n, plan, card=ALBEDO["light"][stage].get(key))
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


def contributions(stage, point, normal, card, plan="r2", palette="harness"):
    """Luminance after exposure at one point, split by lamp (direct) plus bounce."""
    srcs = [source(item) for item in PLANS[plan](stage, SPEC)]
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


# ---------------------------------------------------------------- report

def _fmt(v):
    return "—" if v is None else f"{v:.3f}"


def report():
    lines = [f"## Assembly: exposure {EXPOSURE:+.2f} EV for every stage; proof look {HARNESS['look']}; "
             f"palette from {HARNESS['source']} (units exposure in proof.py: {HARNESS['units_exposure']})", ""]
    lines.append("## Lamp paths against the soffit, niche and furniture (calculated)")
    lines.append("| plan | stage | lamp | top z | under soffit | samples inside geometry | "
                 "blocked by soffit/niche | shaded by furniture |")
    lines.append("|---|---|---|---|---|---|---|---|")
    for plan in ("r1", "r2"):
        for row in path_report(plan):
            extra = f" (closed diffuser would trap {row['diffuser']:.0%}; shadows off)" if row["diffuser"] else ""
            lines.append(f"| {plan} | {row['stage']} | {row['name']} | {row['top']:.3f} | {row['under_soffit']} | "
                         f"{row['inside']:.0%} | {row['blocked']:.0%}{extra} | {row['shaded']:.0%} |")
    lines.append("")
    lines.append("## Sources (round 2)")
    lines.append("| name | type | stages | K | energy W | size / cone | location | aim | glossy | shadow |")
    lines.append("|---|---|---|---|---|---|---|---|---|---|")
    for item in light.light_configs(SPEC):
        if item["type"] == "AREA":
            shape = f"{item['size'][0]:.2f}×{item['size'][1]:.2f} m, spread {math.degrees(item['spread']):.0f}°"
        elif item["type"] == "SPOT":
            shape = f"cone {math.degrees(item['spot_size']):.0f}°, blend {item['spot_blend']:.2f}, r {item['radius']:.3f} m"
        else:
            shape = f"point, r {item['radius']:.3f} m"
        lines.append("| %s | %s | %s | %d | %.0f | %s | (%s) | (%s) | %s | %s |" % (
            item["name"], item["type"], ", ".join(item["stages"]), item["kelvin"], item["energy"], shape,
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
        lines.append("| stage | surface | n | mean | p95 | max | max channel | R/B | mean EV | r1 mean |")
        lines.append("|---|---|---|---|---|---|---|---|---|---|")
        for stage in STATES:
            rows, old = estimate(stage, "r2", palette=palette), estimate(stage, "r1", palette=palette)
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
    lines.append("| frame | patch | stage | grey card r1 → r2 | proof palette r1 → r2 | light finishes r1 → r2 |")
    lines.append("|---|---|---|---|---|---|")
    for row in frame_comparison():
        lines.append("| %d | %s | %s | %s → %s | %s → %s | %s → %s |" % (
            row["frame"], row["patch"], row["stage"] or "out of frame",
            _fmt(row.get("r1_grey")), _fmt(row.get("r2_grey")), _fmt(row.get("r1_proof")),
            _fmt(row.get("r2_proof")), _fmt(row.get("r1_light")), _fmt(row.get("r2_light"))))
    lines.append("")
    lines.append(f"## Clipping margins (max matte channel; AgX white {AGX_WHITE_LOW:.2f} conservative, "
                 f"{AGX_WHITE:.1f} assumed)")
    for stage in STATES:
        lines.append(f"- {stage}: proof {max_channel(stage):.2f}; light finishes {max_channel(stage, palette='light'):.2f}"
                     f" / {max_channel(stage, palette='light', norm='physical'):.2f}; white card "
                     f"{max_channel(stage, palette='light', norm='physical', card=WHITE_CARD):.2f} (kernel / physical)")
    return "\n".join(lines)


if __name__ == "__main__":
    print(report())
