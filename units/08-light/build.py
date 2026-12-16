"""08 · Light and exposure.

Motivated architectural lighting for one stage of the shot:

* ``08_fill_terrace`` cold twilight fill entering from the terrace, identical in
  every stage (same object, same values) so the panes stay continuous;
* ``08_cove_niche`` hidden linear light in the ceiling niche along the far wall,
  just behind the ceiling line y=5.40, z=2.94 (finish, home);
* ``08_spot_veneer`` soft warm scallop on the veneer of the far wall (finish, home);
* ``08_spot_table`` local warm pool on the coffee table (home only).

``build(ctx)`` creates light objects only, links them to ``ctx["collection"]`` and
never touches the camera, world, exposure, colour management, render settings,
devices or other collections. Everything else in this file is pure Python, so the
plan can be checked without Blender (see lightcheck.py and test_light.py).
"""
import math

STATES = ("shell", "drawing", "finish", "home")
WARM_STAGES = ("finish", "home")
CEILING_LINE = (5.40, 2.94)   # y, z of the ceiling line given by tasks/08-light.md
TABLE_XY = (1.2, 2.0)         # coffee table centre from tasks/06-furniture.md
WARM_KELVIN = (2400.0, 3000.0)
FALLBACK_SPEC = {
    "room": {"x": [-6, 6], "y": [0, 5.6], "z": [0, 3.1]},
    "panes": {"edges": [-4.8, -2.4, 0, 2.4, 4.8],
              "states": list(STATES)},
}

# Power is Blender radiant watts for the listed colour (max channel = 1), chosen
# from target radiance, not from electrical ratings. Balanced for the stage
# exposures and palette of the integrator's proof scene (core/proof.py): warm
# sources give more than half of the direct light on the far wall in finish and
# home; clipping is checked there and at exposure 0 with light finishes.
# The fill leans 15° down like sky light over the terrace; its 150° spread keeps
# every ray inside the room half-space, away from the glazing.
FILL = dict(kelvin=12000.0, energy=400.0, y=0.40, z=(0.25, 2.85), inset=0.05,
            tilt=15.0, spread=150.0)
# The strip sits inside the niche: 5 cm behind and 4 cm above the ceiling line,
# so the lip hides it from the terrace while the wash starts at the line.
COVE = dict(kelvin=3000.0, energy=110.0, width=0.08, back=0.05, rise=0.04,
            end_gap=0.15, tilt=10.0, spread=140.0)
VENEER = dict(kelvin=2700.0, energy=650.0, radius=0.08, spot=50.0, blend=1.0,
              source=(1.5, 4.40, 2.90), target=(1.5, 5.6, 1.00))
TABLE = dict(kelvin=2400.0, energy=300.0, radius=0.05, spot=40.0, blend=0.75,
             source=(TABLE_XY[0], TABLE_XY[1], 2.90),
             target=(TABLE_XY[0], TABLE_XY[1], 0.42))


# ---------------------------------------------------------------- colour

def _cmf(nm):
    """CIE 1931 2° colour matching functions, multi-lobe fit (Wyman et al. 2013)."""
    def g(x, mu, t1, t2):
        t = t1 if x < mu else t2
        return math.exp(-0.5 * (t * (x - mu)) ** 2)
    x = (1.056 * g(nm, 599.8, 0.0264, 0.0323) + 0.362 * g(nm, 442.0, 0.0624, 0.0374)
         - 0.065 * g(nm, 501.1, 0.0490, 0.0382))
    y = 0.821 * g(nm, 568.8, 0.0213, 0.0247) + 0.286 * g(nm, 530.9, 0.0613, 0.0322)
    z = 1.217 * g(nm, 437.0, 0.0845, 0.0278) + 0.681 * g(nm, 459.0, 0.0385, 0.0725)
    return x, y, z


def kelvin_xyz(kelvin):
    """Planckian radiator integrated against the CMFs, normalised to Y = 1."""
    c2 = 1.4387769e-2
    acc = [0.0, 0.0, 0.0]
    for nm in range(360, 831):
        lam = nm * 1e-9
        b = 1.0 / (lam ** 5 * math.expm1(c2 / (lam * kelvin)))
        for i, w in enumerate(_cmf(nm)):
            acc[i] += b * w
    return acc[0] / acc[1], 1.0, acc[2] / acc[1]


def kelvin_rgb(kelvin):
    """Scene-linear Rec.709 (Blender's default working space), max channel = 1."""
    x, y, z = kelvin_xyz(kelvin)
    rgb = (3.2404542 * x - 1.5371385 * y - 0.4985314 * z,
           -0.9692660 * x + 1.8760108 * y + 0.0415560 * z,
           0.0556434 * x - 0.2040259 * y + 1.0572252 * z)
    if min(rgb) <= 0:
        raise ValueError(f"{kelvin} K is outside the Rec.709 gamut")
    top = max(rgb)
    return tuple(round(c / top, 5) for c in rgb)


def luminance(rgb):
    return 0.2126 * rgb[0] + 0.7152 * rgb[1] + 0.0722 * rgb[2]


# ---------------------------------------------------------------- orientation

def _norm(v):
    n = math.sqrt(sum(c * c for c in v))
    return tuple(c / n for c in v)


def _cross(a, b):
    return (a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0])


def _dot(a, b):
    return sum(p * q for p, q in zip(a, b))


def axes(direction, x_hint=(1.0, 0.0, 0.0)):
    """Local X, Y, Z in world space for a light that emits along ``direction``.

    Blender lights emit along local -Z; area size is along local X and Y.
    """
    z = _norm(tuple(-c for c in direction))
    x = tuple(h - _dot(x_hint, z) * c for h, c in zip(x_hint, z))
    if math.sqrt(_dot(x, x)) < 1e-6:
        return axes(direction, (0.0, 1.0, 0.0))
    x = _norm(x)
    return x, _cross(z, x), z


def quaternion(direction, x_hint=(1.0, 0.0, 0.0)):
    """(w, x, y, z) rotation whose columns are axes(direction, x_hint)."""
    (m00, m10, m20), (m01, m11, m21), (m02, m12, m22) = axes(direction, x_hint)
    tr = m00 + m11 + m22
    if tr > 0:
        s = math.sqrt(tr + 1.0) * 2
        q = (0.25 * s, (m21 - m12) / s, (m02 - m20) / s, (m10 - m01) / s)
    elif m00 > m11 and m00 > m22:
        s = math.sqrt(1.0 + m00 - m11 - m22) * 2
        q = ((m21 - m12) / s, 0.25 * s, (m01 + m10) / s, (m02 + m20) / s)
    elif m11 > m22:
        s = math.sqrt(1.0 + m11 - m00 - m22) * 2
        q = ((m02 - m20) / s, (m01 + m10) / s, 0.25 * s, (m12 + m21) / s)
    else:
        s = math.sqrt(1.0 + m22 - m00 - m11) * 2
        q = ((m10 - m01) / s, (m02 + m20) / s, (m12 + m21) / s, 0.25 * s)
    return tuple(round(c, 9) for c in q)


def rotate(q, v):
    """Rotate vector v by unit quaternion q = (w, x, y, z)."""
    w, x, y, z = q
    u = (x, y, z)
    t = tuple(2 * c for c in _cross(u, v))
    c2 = _cross(u, t)
    return tuple(v[i] + w * t[i] + c2[i] for i in range(3))


# ---------------------------------------------------------------- plan

def _spot(name, role, motivation, group, cfg):
    direction = _norm(tuple(t - s for s, t in zip(cfg["source"], cfg["target"])))
    return dict(name=name, role=role, motivation=motivation, group=group, type="SPOT",
                kelvin=cfg["kelvin"], color=kelvin_rgb(cfg["kelvin"]), energy=cfg["energy"],
                location=tuple(cfg["source"]), direction=direction,
                quaternion=quaternion(direction), radius=cfg["radius"],
                spot_size=math.radians(cfg["spot"]), spot_blend=cfg["blend"])


def plan(stage, spec=None):
    """Pure description of every light of ``stage``; deterministic, no bpy."""
    if stage not in STATES:
        raise ValueError(f"Unknown stage {stage!r}; expected one of {STATES}")
    spec = spec or FALLBACK_SPEC
    room, edges = spec["room"], spec["panes"]["edges"]
    lights = []

    width = edges[-1] - edges[0] - 2 * FILL["inset"]
    tilt = math.radians(FILL["tilt"])
    direction = (0.0, math.cos(tilt), -math.sin(tilt))
    lights.append(dict(
        name="08_fill_terrace", role="cold fill from the terrace",
        motivation="blue-hour sky and snow bounce through the glazing",
        group="08_fill", type="AREA", kelvin=FILL["kelvin"], color=kelvin_rgb(FILL["kelvin"]),
        energy=FILL["energy"],
        location=(0.5 * (edges[0] + edges[-1]), FILL["y"], 0.5 * sum(FILL["z"])),
        direction=direction, quaternion=quaternion(direction),
        size=(width, FILL["z"][1] - FILL["z"][0]), spread=math.radians(FILL["spread"])))

    if stage in WARM_STAGES:
        tilt = math.radians(COVE["tilt"])
        direction = (0.0, math.sin(tilt), -math.cos(tilt))
        ceiling_y, ceiling_z = CEILING_LINE
        length = room["x"][1] - room["x"][0] - 2 * COVE["end_gap"]
        lights.append(dict(
            name="08_cove_niche", role="hidden light in the ceiling niche",
            motivation="linear LED behind the ceiling line, grazing the far wall",
            group="08_warm", type="AREA", kelvin=COVE["kelvin"], color=kelvin_rgb(COVE["kelvin"]),
            energy=COVE["energy"],
            location=(0.5 * (room["x"][0] + room["x"][1]), ceiling_y + COVE["back"],
                      ceiling_z + COVE["rise"]),
            direction=direction, quaternion=quaternion(direction),
            size=(length, COVE["width"]), spread=math.radians(COVE["spread"])))
        lights.append(_spot(
            "08_spot_veneer", "soft spot on the veneer grain",
            "recessed adjustable downlight 1.2 m from the far wall",
            "08_warm", VENEER))

    if stage == "home":
        lights.append(_spot(
            "08_spot_table", "local light of the coffee table",
            "recessed downlight above the table, outside the frame",
            "08_warm", TABLE))
    return lights


# ---------------------------------------------------------------- Blender

def _optional(target, attr, value, skipped):
    if hasattr(target, attr):
        setattr(target, attr, value)
    else:
        skipped.append(attr)


def build(ctx):
    """Create the lights of ctx["stage"]. Returns a small report dictionary."""
    bpy = ctx["bpy"]
    stage = ctx["stage"]
    collection = ctx["collection"]
    report = dict(stage=stage, objects=[], skipped=[])
    for item in plan(stage, ctx.get("spec")):
        light = bpy.data.lights.new(item["name"], item["type"])
        light.energy = item["energy"]
        light.color = item["color"]
        light.use_shadow = True
        if item["type"] == "AREA":
            light.shape = "RECTANGLE"
            light.size, light.size_y = item["size"]
            _optional(light, "spread", item["spread"], report["skipped"])
        else:
            light.spot_size = item["spot_size"]
            light.spot_blend = item["spot_blend"]
            if hasattr(light, "shadow_soft_size"):
                light.shadow_soft_size = item["radius"]
            else:
                _optional(light, "radius", item["radius"], report["skipped"])
        obj = bpy.data.objects.new(item["name"], light)
        collection.objects.link(obj)
        obj.location = item["location"]
        obj.rotation_mode = "QUATERNION"
        obj.rotation_quaternion = item["quaternion"]
        # Concealed sources: never seen directly or through the facade glass,
        # still lighting diffuse and glossy surfaces.
        for attr in ("visible_camera", "visible_transmission"):
            _optional(obj, attr, False, report["skipped"])
        _optional(obj, "lightgroup", item["group"], report["skipped"])
        obj["08_role"] = item["role"]
        obj["08_kelvin"] = item["kelvin"]
        report["objects"].append(obj.name)
    report["skipped"] = sorted(set(report["skipped"]))
    return report
