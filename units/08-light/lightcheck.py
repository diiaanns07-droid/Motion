"""Offline evidence for unit 08, without Blender.

* Projection from core/contract.py: whether an emitter could ever face the lens,
  and which room surfaces each stage shows through its own pane.
* The proof scene of the integrator (core/proof.py) is read with ast, never run:
  its stage exposures, AgX look and the palette it hands to units without 07.
* Direct light of every source of build.plan(): area lights by graded
  Gauss-Legendre quadrature with the Cycles spread profile, spots as cone-masked
  point sources, plus an integrating-sphere estimate of the bounce.
* Scene-linear estimates after the stage exposure, compared with AgX white.

These numbers are a test bench for the plan, not a render. Run:

    python units/08-light/lightcheck.py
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
CAM = SPEC["camera"]
SENSOR_H = CAM["sensor"] * 9 / 16          # 16:9, horizontal sensor fit
FRAMES = tuple(range(1, SPEC["frames"] + 1))
PREVIEW = FRAMES[::SPEC["preview_step"]]   # odd frames, as the preview takes them

MIDDLE_GREY = 0.18
AGX_WHITE_LOW = MIDDLE_GREY * 2 ** 4.026069   # most conservative AgX log ceiling
AGX_WHITE = MIDDLE_GREY * 2 ** 6.5            # assumed Blender AgX/Filmic white
AREA_NORM = {"kernel": 0.25, "physical": 1 / math.pi}   # radiance = k * P / A
LIMIT_DESIGN = 2.0                             # max channel after exposure
GLASS_REFLECTANCE = 0.08
WHITE_CARD = (0.85, 0.85, 0.85)
VENEER_PANEL_X = (-0.6, 2.6)   # assumed veneer panels behind the sofa (tasks/06)

GL4 = ((-0.8611363115940526, 0.3478548451374538), (-0.3399810435848563, 0.6521451548625461),
       (0.3399810435848563, 0.6521451548625461), (0.8611363115940526, 0.3478548451374538))


def sub(a, b):
    return (a[0] - b[0], a[1] - b[1], a[2] - b[2])


def dot(a, b):
    return a[0] * b[0] + a[1] * b[1] + a[2] * b[2]


# ---------------------------------------------------------------- proof scene

FALLBACK_HARNESS = dict(
    source="fallback copy of core/proof.py", look="AgX - Medium High Contrast",
    exposure={"shell": -1.65, "drawing": -2.45, "finish": -1.05, "home": -0.85},
    palette={"concrete": (0.275, 0.26, 0.225), "oak": (0.142, 0.061, 0.019),
             "stone": (0.105, 0.084, 0.063), "parquet": (0.142, 0.061, 0.019),
             "aluminum": (0.038, 0.049, 0.063), "textile": (0.55, 0.405, 0.265),
             "glass": (0.95, 0.98, 1.0)})


def read_harness(path=ROOT / "core" / "proof.py"):
    """Stage exposures, look and unit palette of the proof scene, parsed with ast."""
    try:
        tree = ast.parse(path.read_text(encoding="utf8"))
    except (OSError, SyntaxError, ValueError):
        return dict(FALLBACK_HARNESS)
    exposure, look, colours, names = None, None, {}, {}
    for node in ast.walk(tree):
        if isinstance(node, ast.Assign) and len(node.targets) == 1:
            target, value = node.targets[0], node.value
            if isinstance(target, ast.Attribute) and target.attr == "exposure" \
                    and isinstance(value, ast.Subscript) and isinstance(value.value, ast.Dict):
                try:
                    exposure = {ast.literal_eval(k): float(ast.literal_eval(v))
                                for k, v in zip(value.value.keys, value.value.values)}
                except ValueError:
                    exposure = None
            elif isinstance(target, ast.Attribute) and target.attr == "look" \
                    and isinstance(value, ast.Constant):
                look = value.value
            elif isinstance(target, ast.Name) and isinstance(value, ast.Call) \
                    and getattr(value.func, "id", "") == "material" and len(value.args) > 1:
                try:
                    colours[target.id] = tuple(float(c) for c in ast.literal_eval(value.args[1]))
                except (ValueError, TypeError):
                    pass
        if isinstance(node, ast.FunctionDef) and node.name == "palette":
            for item in ast.walk(node):
                if isinstance(item, ast.Return) and isinstance(item.value, ast.Call):
                    names = {kw.arg: kw.value.id for kw in item.value.keywords
                             if isinstance(kw.value, ast.Name)}
    palette = {key: colours[var] for key, var in names.items() if var in colours}
    if not exposure or set(exposure) != set(STATES) or not set(SPEC["materials"]) <= set(palette):
        return dict(FALLBACK_HARNESS)
    return dict(source="core/proof.py", look=look, exposure=exposure, palette=palette)


HARNESS = read_harness()
EXPOSURE = HARNESS["exposure"]


def albedo_sets(palette):
    """Design albedos (linear Rec.709) per stage and surface."""
    concrete = palette["concrete"]
    bare = {"far wall": concrete, "floor": concrete, "ceiling": concrete, "side wall": concrete}
    harness = {"far wall": palette["stone"], "veneer": palette["oak"], "floor": palette["parquet"],
               "ceiling": concrete, "side wall": palette["stone"], "island": palette["stone"],
               "table": palette["stone"]}
    light_bare = {k: (0.36, 0.35, 0.33) for k in bare}
    light_finish = {"far wall": (0.60, 0.57, 0.52), "veneer": (0.45, 0.30, 0.17),
                    "floor": (0.38, 0.25, 0.14), "ceiling": (0.75, 0.74, 0.72),
                    "side wall": (0.60, 0.57, 0.52), "island": (0.62, 0.60, 0.56),
                    "table": (0.60, 0.57, 0.52)}
    sets = {"harness": {}, "light": {}}
    for stage in STATES:
        warm = stage in light.WARM_STAGES
        sets["harness"][stage] = harness if warm else bare
        sets["light"][stage] = light_finish if warm else light_bare
    return sets


ALBEDO = albedo_sets(HARNESS["palette"])


def rho_avg(stage, palette="harness"):
    """Area-weighted mean reflectance of the room, glazing included."""
    a, lum = ALBEDO[palette][stage], light.luminance
    (x0, x1), (y0, y1), (z0, z1) = SPEC["room"]["x"], SPEC["room"]["y"], SPEC["room"]["z"]
    w, d, h = x1 - x0, y1 - y0, z1 - z0
    edges = SPEC["panes"]["edges"]
    glass = (edges[-1] - edges[0]) * h
    share = (VENEER_PANEL_X[1] - VENEER_PANEL_X[0]) / w if "veneer" in a else 0.0
    parts = [(w * d, lum(a["floor"])), (w * d, lum(a["ceiling"])),
             (w * h * (1 - share), lum(a["far wall"])), (w * h * share, lum(a.get("veneer", a["far wall"]))),
             (2 * d * h + w * h - glass, lum(a["side wall"])), (glass, GLASS_REFLECTANCE)]
    return sum(area * r for area, r in parts) / sum(area for area, _ in parts)


# ---------------------------------------------------------------- camera

POSES = {f: contract.pose(f) for f in FRAMES}


def project(frame, p):
    """Normalised (u, v) on the sensor, v up; None when behind the lens."""
    x, y, z, shift = POSES[frame]
    depth = p[1] - y
    if depth <= 1e-6:
        return None
    u = 0.5 - shift + (p[0] - x) / depth * CAM["lens"] / CAM["sensor"]
    v = 0.5 + (p[2] - z) / depth * CAM["lens"] / SENSOR_H
    return u, v


def camera_point(frame):
    x, y, z, _ = POSES[frame]
    return (x, y, z)


def ceiling_blocks(cam, q):
    """True when the ceiling (z = line z for y < line y) cuts the segment cam-q.

    This is the lip of the niche that unit 05 keeps behind the ceiling line.
    """
    ceil_y, ceil_z = light.CEILING_LINE
    if q[2] <= ceil_z or cam[2] >= ceil_z:
        return False
    t = (ceil_z - cam[2]) / (q[2] - cam[2])
    return cam[1] + t * (q[1] - cam[1]) < ceil_y


STAGE_SPANS = {s: [] for s in STATES}
for _f in PREVIEW:
    for _s, (_a, _b) in contract.spans(_f).items():
        STAGE_SPANS[_s].append((_f, _a, _b))


def visible_in(stage, p):
    """True when p projects inside the stage's own screen strip on a preview frame
    and the ceiling line does not hide it."""
    for f, a, b in STAGE_SPANS[stage]:
        uv = project(f, p)
        if uv and a <= uv[0] < b and 0.0 <= uv[1] <= 1.0 and not ceiling_blocks(camera_point(f), p):
            return True
    return False


# ---------------------------------------------------------------- receivers

def _steps(lo, hi, step):
    n = max(1, int(round((hi - lo) / step)))
    return [lo + (hi - lo) * i / n for i in range(n + 1)]


def receivers():
    """(group, point, normal) samples on the room surfaces the camera can show."""
    (x0, x1), (_, y1) = SPEC["room"]["x"], SPEC["room"]["y"]
    ceil_y, ceil_z = light.CEILING_LINE
    out = []
    # Up to 3 cm inside the niche: the part of the far wall seen through its opening.
    far_z = sorted(set(_steps(2.60, ceil_z + 0.03, 0.03) + _steps(0.05, 2.60, 0.15)))
    for x in _steps(x0 + 0.05, x1 - 0.05, 0.25):
        for z in far_z:
            out.append(("far wall", (x, y1, z), (0.0, -1.0, 0.0)))
        for y in _steps(2.5, y1 - 0.05, 0.25):
            out.append(("floor", (x, y, 0.0), (0.0, 0.0, 1.0)))
            if y < ceil_y:
                out.append(("ceiling", (x, y, ceil_z), (0.0, 0.0, -1.0)))
    for side, nx in ((x0, 1.0), (x1, -1.0)):
        for y in _steps(0.3, y1 - 0.05, 0.35):
            for z in _steps(0.05, ceil_z - 0.02, 0.2):
                out.append(("side wall", (side, y, z), (nx, 0.0, 0.0)))
    tx, ty = light.TABLE_XY
    tz = light.TABLE["target"][2]
    for r in (0.0, 0.15, 0.3, 0.45):
        for k in range(1 if r == 0 else 8):
            a = 2 * math.pi * k / 8
            out.append(("table", (tx + r * math.cos(a), ty + r * math.sin(a), tz), (0.0, 0.0, 1.0)))
    for x in _steps(-3.45, -0.95, 0.25):
        for y in _steps(3.05, 4.25, 0.2):
            out.append(("island", (x, y, 0.90), (0.0, 0.0, 1.0)))
    return out


def surface_of(stage, group, p):
    """Albedo key for a sample; veneer panels are assumed on the far wall behind the sofa."""
    if stage in light.WARM_STAGES and group == "far wall":
        if VENEER_PANEL_X[0] <= p[0] <= VENEER_PANEL_X[1]:
            return "veneer"
    if group == "table" and stage != "home":
        return None
    if group == "island" and stage not in light.WARM_STAGES:
        return None
    return group


# ---------------------------------------------------------------- sources

def _nodes(a, b, c, h):
    """Gauss-Legendre nodes on [a, b], graded around c with length scale h."""
    cuts = {a, b}
    for k in (0.0, 0.25, 0.5, 1.0, 2.0, 4.0, 8.0, 16.0, 32.0, 64.0):
        for s in (c - k * h, c + k * h):
            if a < s < b:
                cuts.add(s)
    cuts = sorted(cuts)
    nodes = []
    for lo, hi in zip(cuts, cuts[1:]):
        mid, half = 0.5 * (lo + hi), 0.5 * (hi - lo)
        nodes.extend((mid + half * t, w * half) for t, w in GL4)
    return nodes


def spread_profile(spread):
    """Cycles soft-box spread: returns f(cos_e) with power-preserving normalisation."""
    if spread >= math.pi - 1e-6:
        return lambda cos_e: 1.0
    angle = 0.5 * (math.pi - spread)
    tan_s = math.tan(angle)
    norm = 2.0 / (2.0 + (2.0 * angle - math.pi) * tan_s)

    def f(cos_e):
        tan_e = math.sqrt(max(0.0, 1.0 - cos_e * cos_e)) / cos_e
        return max((1.0 - tan_s * tan_e) * norm, 0.0)
    return f


class Area:
    def __init__(self, item, norm):
        self.item = item
        self.c = item["location"]
        self.ex, self.ey, _ = light.axes(item["direction"])
        self.n = item["direction"]
        self.sx, self.sy = item["size"]
        self.radiance = AREA_NORM[norm] * item["energy"] / (self.sx * self.sy)
        self.profile = spread_profile(item["spread"])
        self.flux = math.pi * self.radiance * self.sx * self.sy

    def point(self, u, v):
        return tuple(self.c[i] + u * self.ex[i] + v * self.ey[i] for i in range(3))

    def irradiance(self, p, n):
        rel = sub(p, self.c)
        pn = dot(rel, self.n)
        if pn <= 1e-6:
            return 0.0
        pu, pv = dot(rel, self.ex), dot(rel, self.ey)
        cu = min(max(pu, -self.sx / 2), self.sx / 2)
        cv = min(max(pv, -self.sy / 2), self.sy / 2)
        h = math.sqrt(pn * pn + (pu - cu) ** 2 + (pv - cv) ** 2)
        total = 0.0
        for v, wv in _nodes(-self.sy / 2, self.sy / 2, cv, h):
            for u, wu in _nodes(-self.sx / 2, self.sx / 2, cu, h):
                d = (rel[0] - u * self.ex[0] - v * self.ey[0],
                     rel[1] - u * self.ex[1] - v * self.ey[1],
                     rel[2] - u * self.ex[2] - v * self.ey[2])
                d2 = dot(d, d)
                dist = math.sqrt(d2)
                cos_e = dot(d, self.n) / dist
                cos_r = -dot(d, n) / dist
                if cos_e > 0 and cos_r > 0:
                    total += wu * wv * self.profile(cos_e) * cos_e * cos_r / d2
        return self.radiance * total


def smoothstep(t):
    t = min(max(t, 0.0), 1.0)
    return t * t * (3.0 - 2.0 * t)


class Spot:
    def __init__(self, item, norm=None):
        self.item = item
        self.c = item["location"]
        self.axis = item["direction"]
        self.cos_half = math.cos(item["spot_size"] / 2)
        self.smooth = (1.0 - self.cos_half) * item["spot_blend"]
        self.intensity = item["energy"] / (4 * math.pi)   # Blender spot = point power
        steps, half = 400, item["spot_size"] / 2
        solid = sum(self.mask(math.cos(half * (i + 0.5) / steps)) * math.sin(half * (i + 0.5) / steps)
                    for i in range(steps)) * half / steps * 2 * math.pi
        self.flux = self.intensity * solid

    def mask(self, cos_a):
        if cos_a <= self.cos_half:
            return 0.0
        if self.smooth <= 0:
            return 1.0
        return smoothstep((cos_a - self.cos_half) / self.smooth)

    def irradiance(self, p, n):
        d = sub(p, self.c)
        d2 = dot(d, d)
        dist = math.sqrt(d2)
        cos_r = -dot(d, n) / dist
        if cos_r <= 0:
            return 0.0
        return self.intensity * self.mask(dot(d, self.axis) / dist) * cos_r / d2


def sources(stage, norm="kernel"):
    return [(Area if item["type"] == "AREA" else Spot)(item, norm) for item in light.plan(stage, SPEC)]


def room_area():
    (x0, x1), (y0, y1), (z0, z1) = SPEC["room"]["x"], SPEC["room"]["y"], SPEC["room"]["z"]
    w, d, h = x1 - x0, y1 - y0, z1 - z0
    return 2 * (w * d + w * h + d * h)


def bounce(stage, srcs, palette="harness"):
    """Integrating-sphere estimate of the mean indirect irradiance, per channel."""
    rho = rho_avg(stage, palette)
    k = rho / (room_area() * (1.0 - rho))
    return tuple(sum(s.flux * s.item["color"][i] for s in srcs) * k for i in range(3))


# ---------------------------------------------------------------- estimates

_VISIBLE = {}
_IRRADIANCE = {}
_ESTIMATES = {}


def visible_samples(stage):
    if stage not in _VISIBLE:
        _VISIBLE[stage] = [r for r in receivers() if visible_in(stage, r[1])]
    return _VISIBLE[stage]


def irradiance_table(stage, norm="kernel", samples=None):
    """(sources, [(group, point, [irradiance per source])]) for the given samples
    or, by default, for the surfaces the stage shows in its pane (cached)."""
    key = (stage, norm)
    if samples is None and key in _IRRADIANCE:
        return _IRRADIANCE[key]
    srcs = sources(stage, norm)
    rows = [(group, p, [s.irradiance(p, n) for s in srcs])
            for group, p, n in (samples if samples is not None else visible_samples(stage))]
    if samples is None:
        _IRRADIANCE[key] = (srcs, rows)
    return srcs, rows


def estimate(stage, norm="kernel", card=None, samples=None, palette="harness"):
    """Scene-linear RGB at exposure 0 of each sample: [(group, surface, point, rgb)]."""
    key = (stage, norm, card, palette)
    if samples is None and key in _ESTIMATES:
        return _ESTIMATES[key]
    srcs, table = irradiance_table(stage, norm, samples)
    ind = bounce(stage, srcs, palette)
    rows = []
    for group, p, irr in table:
        surface = surface_of(stage, group, p)
        if surface is None:
            continue
        albedo = card or ALBEDO[palette][stage][surface]
        rgb = [ind[i] + sum(e * s.item["color"][i] for e, s in zip(irr, srcs)) for i in range(3)]
        rows.append((group, surface, p, tuple(albedo[i] * rgb[i] / math.pi for i in range(3))))
    if samples is None:
        _ESTIMATES[key] = rows
    return rows


def warm_share(stage, group="far wall"):
    """Share of direct luminous irradiance from sources at or below the warm limit."""
    srcs, table = irradiance_table(stage)
    warm = total = 0.0
    for g, p, irr in table:
        if g != group or surface_of(stage, g, p) is None:
            continue
        for e, s in zip(irr, srcs):
            part = e * light.luminance(s.item["color"])
            total += part
            warm += part if s.item["kelvin"] <= light.WARM_KELVIN[1] else 0.0
    return warm / total if total else 0.0


def stats(rows, surface=None, exposure=0.0):
    """Luminance statistics after ``exposure`` (EV) for one surface or all rows."""
    gain = 2.0 ** exposure
    rgb = [tuple(c * gain for c in r[3]) for r in rows if surface is None or r[1] == surface]
    if not rgb:
        return None
    lum = sorted(light.luminance(c) for c in rgb)
    red = sum(c[0] for c in rgb) / len(rgb)
    blue = sum(c[2] for c in rgb) / len(rgb)
    return dict(n=len(lum), mean=sum(lum) / len(lum), median=lum[len(lum) // 2],
                p95=lum[int(0.95 * (len(lum) - 1))], max=lum[-1],
                max_channel=max(max(c) for c in rgb), red_blue=red / blue)


def ev(value):
    return math.log2(max(value, 1e-9) / MIDDLE_GREY)


def max_channel(stage, exposure, **kwargs):
    return max(max(r[3]) for r in estimate(stage, **kwargs)) * 2.0 ** exposure


# ---------------------------------------------------------------- emitters

def emitter_visibility(item):
    """Camera-path evidence for one light over frames 1-288.

    in_frame:     frames with any emitter sample inside the frame;
    in_sight:     ... with a sample the ceiling line does not hide;
    emits:        ... with a sample that sends light toward the lens (one-sided
                  area light with its spread profile, or inside the spot cone);
    unobstructed: ... with a sample that does both.
    ``unobstructed`` is what the camera could show even with ray visibility on.
    """
    count = dict(in_frame=0, in_sight=0, emits=0, unobstructed=0)
    cover = px = 0.0
    if item["type"] == "AREA":
        src = Area(item, "kernel")
        grid = [src.point(u * src.sx / 2, v * src.sy / 2)
                for u in (-1, -0.75, -0.5, -0.25, 0, 0.25, 0.5, 0.75, 1) for v in (-1, 0, 1)]
        corners = [src.point(u * src.sx / 2, v * src.sy / 2) for u, v in ((-1, -1), (1, -1), (1, 1), (-1, 1))]

        def emits(cam, q):
            d = sub(cam, q)
            cos_e = dot(d, src.n) / math.sqrt(dot(d, d))
            return cos_e > 0 and src.profile(cos_e) > 0
    else:
        src = Spot(item)
        grid, corners = [src.c], None

        def emits(cam, q):
            d = sub(cam, q)
            return src.mask(dot(d, src.axis) / math.sqrt(dot(d, d))) > 0

    def in_frame(f, q):
        uv = project(f, q)
        return bool(uv) and 0 <= uv[0] <= 1 and 0 <= uv[1] <= 1

    for f in FRAMES:
        cam = camera_point(f)
        inside = [q for q in grid if in_frame(f, q)]
        if not inside:
            continue
        count["in_frame"] += 1
        count["in_sight"] += any(not ceiling_blocks(cam, q) for q in inside)
        lit = [q for q in inside if emits(cam, q)]
        count["emits"] += bool(lit)
        clear = [q for q in lit if not ceiling_blocks(cam, q)]
        count["unobstructed"] += bool(clear)
        if corners and clear:
            quad = [project(f, q) for q in corners]
            if all(quad):
                area = 0.5 * abs(sum(quad[i][0] * quad[i - 1][1] - quad[i - 1][0] * quad[i][1] for i in range(4)))
                cover = max(cover, min(area, 1.0) * len(clear) / len(grid))
        if item["type"] == "SPOT":
            px = max(px, item["radius"] * CAM["lens"] / CAM["sensor"] * 1920 / (src.c[1] - POSES[f][1]))
    return dict(count, cover=cover, radius_px_1920=px)


def emitter_radiance(item):
    if item["type"] == "AREA":
        return {k: AREA_NORM[k] * item["energy"] / (item["size"][0] * item["size"][1]) for k in AREA_NORM}
    return {"sphere": item["energy"] / (4 * math.pi ** 2 * item["radius"] ** 2)}


# ---------------------------------------------------------------- report

def _table(lines, palette):
    lines.append("| stage | exposure | surface | n | mean | median | p95 | max | max channel | R/B | mean EV |")
    lines.append("|---|---|---|---|---|---|---|---|---|---|---|")
    for stage in STATES:
        rows = estimate(stage, palette=palette)
        for surface in ("far wall", "veneer", "floor", "ceiling", "side wall", "island", "table", None):
            st = stats(rows, surface, EXPOSURE[stage])
            if st:
                lines.append("| %s | %+.2f | %s | %d | %.3f | %.3f | %.3f | %.3f | %.3f | %.2f | %+.2f |" % (
                    stage, EXPOSURE[stage], surface or "all visible", st["n"], st["mean"], st["median"],
                    st["p95"], st["max"], st["max_channel"], st["red_blue"], ev(st["mean"])))


def report():
    lines = []
    seen = {}
    for stage in STATES:
        for item in light.plan(stage, SPEC):
            seen.setdefault(item["name"], (item, []))[1].append(stage)
    lines.append("## Proof scene read from %s" % HARNESS["source"])
    lines.append("Look %s; stage exposures %s; mean reflectance with this palette %s." % (
        HARNESS["look"], ", ".join(f"{s} {EXPOSURE[s]:+.2f}" for s in STATES),
        ", ".join(f"{s} {rho_avg(s):.2f}" for s in STATES)))
    lines.append("")
    lines.append("## Sources")
    lines.append("| name | type | stages | K | RGB (max=1) | energy W | size / cone | location | aim |")
    lines.append("|---|---|---|---|---|---|---|---|---|")
    for name, (item, stages) in seen.items():
        if item["type"] == "AREA":
            shape = f"{item['size'][0]:.2f}×{item['size'][1]:.2f} m, spread {math.degrees(item['spread']):.0f}°"
        else:
            shape = (f"cone {math.degrees(item['spot_size']):.0f}°, blend {item['spot_blend']:.2f}, "
                     f"radius {item['radius']:.2f} m")
        lines.append("| %s | %s | %s | %d | %s | %.0f | %s | (%s) | (%s) |" % (
            name, item["type"], ", ".join(stages), item["kelvin"],
            ", ".join(f"{c:.3f}" for c in item["color"]), item["energy"], shape,
            ", ".join(f"{c:.3f}" for c in item["location"]),
            ", ".join(f"{c:.3f}" for c in item["direction"])))
    lines.append("")
    lines.append("## Emitters seen from the camera path (frames 1-288)")
    lines.append("Frames counted before ray visibility; build() also sets visible_camera and "
                 "visible_transmission to False.")
    lines.append("")
    lines.append("| name | in frame | not behind ceiling line | emits toward lens | both | frame cover | emitter radiance |")
    lines.append("|---|---|---|---|---|---|---|")
    for name, (item, _) in seen.items():
        vis = emitter_visibility(item)
        rad = ", ".join(f"{k} {v:.1f}" for k, v in emitter_radiance(item).items())
        extra = f" (sphere {vis['radius_px_1920']:.0f} px at 1920 if shown)" if item["type"] == "SPOT" else ""
        lines.append(f"| {name} | {vis['in_frame']} | {vis['in_sight']} | {vis['emits']} | {vis['unobstructed']} | "
                     f"{vis['cover']:.4f}{extra} | {rad} |")
    lines.append("")
    lines.append("## Luminance after the stage exposure, proof palette (kernel area norm)")
    _table(lines, "harness")
    lines.append("")
    lines.append("## Luminance after the stage exposure, light finishes (sensitivity)")
    _table(lines, "light")
    lines.append("")
    lines.append("Warm share of direct light on the far wall: " + ", ".join(
        f"{s} {warm_share(s):.0%}" for s in STATES) + ".")
    lines.append("")
    lines.append("## Clipping margins (max channel; AgX white %.2f conservative, %.1f assumed)" % (
        AGX_WHITE_LOW, AGX_WHITE))
    for stage in STATES:
        e = EXPOSURE[stage]
        parts = [
            "proof palette %.2f" % max_channel(stage, e),
            "light finishes %.2f / %.2f" % (max_channel(stage, e, palette="light"),
                                             max_channel(stage, e, norm="physical", palette="light")),
            "light finishes at exposure 0: %.2f / %.2f" % (
                max_channel(stage, 0.0, palette="light"),
                max_channel(stage, 0.0, norm="physical", palette="light")),
            "white card 0.85 at exposure 0: %.2f" % max_channel(stage, 0.0, norm="physical", card=WHITE_CARD,
                                                                 palette="light"),
        ]
        lines.append(f"- {stage}: " + "; ".join(parts) + " (kernel / physical area norm)")
    return "\n".join(lines)


if __name__ == "__main__":
    print(report())
