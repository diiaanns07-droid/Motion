"""08 · Light and exposure.

Motivated architectural lighting for one stage of the shot. Every lamp sits in the
real room of spec["continuity"] (soffit 2.80 up to the niche at y=5.20, niche open
to 3.10); a compact reserve covers bases without it. Round 3 opens the room
volume in finish and home with soft light instead of a higher exposure.

* ``08_fill_terrace`` cold raking fill from the left end of the terrace (all
  stages; dimmer in finish and home where the evening fill joins it);
* ``08_fill_evening`` large cold soft fill from the facade, the evening outside,
  kept cooler than the room and never seen in reflections (finish, home);
* ``08_site_pendant_*`` two plain construction pendants in shell and drawing:
  ceiling mount, cord, socket, small warm bulb and a narrow soft downlight;
* ``08_cove_niche`` hidden strip in the niche at continuity.cove_yz (finish, home);
* ``08_spot_veneer`` soft scallop fading into the veneer (finish, home);
* ``08_console_glow`` hidden strip under the built-in console of 06 (finish, home);
* ``08_warm_return`` soft warm return of the room's own light (finish, home);
* ``08_spot_table`` local pool on the coffee table (home);
* ``08_lamp_glow`` dim source inside the floor-lamp diffuser of 06 (home);
* ``08_relief_side`` soft side light along the relief of 06 (home);
* ``08_fabric_soft`` soft warm light on the sofa fabric (home);
* ``08_tree_cold`` broad soft cold light on the crown from the window side (home);
* ``08_tree_warm`` warmer narrow return toward the crown centre (home);
* ``08_tree_floor`` warm return over the tree corner: a soft pool on the floor in
  front of the tree, the surface that sets the median of the ball reflection (home);
* ``08_tree_rim`` back light from the curtain side separating the branches (home);
* ``08_ball_rim`` round 5: narrow strip seen only by mirror rays, a grazing reflection
  along the outer rim of the gold ball, away from the relief on its front. It
  replaces the round-4 ``08_ball_glint``, whose point fell on the relief and whose
  diffuse light swelled on the tree; its power is keyed per frame so the rim glint
  keeps one level on screen from the hold to the full close-up (home);
* ``08_ball_warm`` round 5: warm panel seen only by mirror rays; its soft-box falloff
  lays a warm gradient on the lower left of the ball, brighter toward the rim, inside
  the rim glint and outside the relief (home);
* ``08_needle_tips`` round 5: static cool disk where the round-4 glint stood, glossy
  off: it keeps that glint's light on the nearest needles, cooler than the tree and
  without the pulse (home).

Round 5 splits each lamp's work with Cycles ray visibility: mirror rays only
(diffuse, volume, camera and transmission off) or matte light only (glossy off).
Light groups follow the split: 08_mirror (what the ball mirrors from this unit),
08_tree (light on the tree), 08_warm (the room), 08_fill (the evening outside).
glint.py places the strip and the warm panel by the law of reflection from the camera
of every frame.

``build(ctx)`` creates only these lights and the pendant fixtures, links them to
``ctx["collection"]`` and never touches the camera, world, exposure, colour
management, render settings or other collections. Everything else is pure Python,
so the plan can be checked without Blender (lightcheck.py, test_light.py).
"""
import math

STATES = ("shell", "drawing", "finish", "home")
BARE_STAGES = ("shell", "drawing")
WARM_STAGES = ("finish", "home")
WARM_KELVIN = (2400.0, 3000.0)
CLEARANCE = 0.015     # free gap between the top of a lamp and the soffit
FILL_GAP = 0.10       # the area fill keeps its top edge 10 cm under the soffit

# Compact reserve for a spec without the continuity block (round-1 bases).
CONTINUITY = {
    "exposure_ev": -1.05, "soffit_z": 2.80, "cove_start_y": 5.20, "cove_yz": [5.40, 2.94],
    "stone_x": [-6.0, -0.72], "veneer_target": [1.50, 5.6, 1.00],
    "island": {"x": [-3.5, -0.9], "y": [3.0, 4.3], "top_z": 0.92},
    "sofa": {"x": [-0.58, 2.38], "y": [3.02, 4.40], "seat_z": 0.37, "back_z": 0.70},
    "table": {"center_xy": [1.2, 2.0], "size_xy": [1.16, 0.68], "top_z": 0.40, "corner_radius": 0.24},
    "tree": {"center": [3.65, 2.75, 0], "height": 2.36, "radius": 0.82},
    "hero": {"center": [3.40, 2.38, 1.34], "radius": 0.085},
}
CEILING_LINE = tuple(CONTINUITY["cove_yz"])         # round-1 names kept for callers
TABLE_XY = tuple(CONTINUITY["table"]["center_xy"])
FALLBACK_SPEC = {
    "room": {"x": [-6, 6], "y": [0, 5.6], "z": [0, 3.1]},
    "panes": {"edges": [-4.8, -2.4, 0, 2.4, 4.8], "states": list(STATES)},
}
# Agreed with the round-2 reviews of 06 and 08 (not part of continuity).
CONSOLE = {"x": (0.12, 3.18), "y": (5.02, 5.58), "z": (0.22, 0.56)}
RELIEF = {"x": (0.40, 2.25), "z": (0.98, 2.47)}
LAMP_GLOW = (2.64, 4.40, 1.63)
SITE_PENDANTS = ((-4.05, 3.96, 2.04), (-1.70, 3.96, 2.04))

# Power is Blender radiant watts for the listed colour (max channel = 1), chosen
# from target radiance at the single assembly exposure, not from lamp ratings.
# Round 3 starts from the local probe of the review and keeps what reads better.
FILL = dict(kelvin=12000.0, energy=125.0, warm_energy=69.0, center=(-5.40, 3.25), yaw=30.0,
            pitch=6.0, width=2.2, height=2.30, spread=60.0)
EVENING = dict(rgb=(0.49, 0.69, 1.0), kelvin=11300.0, energy=228.0, location=(0.0, 0.37, 1.38),
               target=(0.0, 4.04, 0.83), width=8.72, height=2.27)
# Warm return and fabric light keep to the floor and the seat (narrow spread) so the
# far wall, the relief and the veneer scallop keep their own light.
WARM_RETURN = dict(kelvin=2700.0, energy=63.0, location=(0.0, 1.30, 2.30), target=(0.0, 3.20, 0.0),
                   width=3.0, height=1.0, spread=70.0)
FABRIC = dict(kelvin=2700.0, energy=17.0, location=(0.90, 1.55, 1.75), target=(0.90, 3.60, 0.37),
              width=1.6, height=0.9, spread=50.0)
# Round 4: the crown is filled by two soft disks instead of the round-3 key spot,
# whose reflection competed with the ball glint. Broad soft light near the line of
# sight reaches the gaps the camera sees. The gold ball mirrors the ceiling, the
# floor in front of the tree, the window and the curtain; the floor sets the median
# of its 14 px circle at frame 279, so a soft warm pool there lifts the ball without
# a reflected panel. The review's 51 W and 44 W were starting values for its probe;
# with the floor pool, the rim and the glint these powers give the crown level.
TREE_COLD = dict(kelvin=8000.0, energy=14.0, location=(4.35, 1.40, 2.11), target=(3.70, 2.69, 1.16),
                 diameter=1.22, spread=180.0)
TREE_WARM = dict(kelvin=2700.0, energy=8.0, location=(2.72, 1.67, 2.05), target=(3.65, 2.75, 1.18),
                 diameter=0.40, spread=180.0)
TREE_FLOOR = dict(kelvin=2700.0, energy=36.0, location=(3.50, 1.30, 2.40), target=(3.40, 1.60, 0.0),
                  width=1.6, height=1.0, spread=90.0)
# Round 5 · the close-up of the gold ball. The integrator's relief sits on the front of
# the ball: no lamp may be mirrored into the central 55 % of the disc or the upper third
# of the body (glint.py, law of reflection). glint.optimise() places a narrow strip so its
# mirror image runs along the left rim (rho 0.86-0.98) in every frame 279-432 ("A left
# rim" of three candidates). It is seen by mirror rays only, so its keys never move the
# room. Radiance is P / (pi * A) times the spread profile (both measured in Blender 5.2.5).
# Keys: (frame, W) at 60 fps, smoothstep between them, flat at each key and constant
# outside, like the round-4 glint; they hold the glint level on screen while the camera
# closes in (a sub-pixel line at the hold, a resolved line at 432). Rendered in the local
# check (closeup_render.py, AgX -1.05): grey peak about 125 at 288 for 0.23 W and 195 at
# 432 for 0.065 W, linear in power and far from the AgX clip at scene value 12, hence
# 0.50 W at the hold and 0.14 W from the glass on.
BALL_RIM = dict(kelvin=3000.0, location=(2.722, 2.795, 1.156), direction=(0.831, -0.509, 0.225),
                x_hint=(0.263, 0.002, -0.965), size=(0.773, 0.025), spread=81.4,
                keys=((269, 0.10), (288, 0.50), (342, 0.14)))
# Warm curvature gradient: glint.warm_pose(phi=212, rho=0.72, distance=0.9, size=(1.0, 0.45),
# spread=60, tilt=-16). Mirrored at rho 0.65-0.80, phi 188-236 on the 432 disc, never in
# the protected zones; peak radiance toward the ball 3.0 W/(m2 sr) (grey about 144 at 2.0).
BALL_WARM = dict(kelvin=2700.0, energy=0.40, location=(2.616, 2.135, 0.841), direction=(0.848, -0.022, 0.529),
                 x_hint=(0.53, 0.032, -0.847), size=(1.0, 0.45), spread=60.0)
# The round-4 glint lit the crown around the ball too (8.9 W of 3000 K at 279): the same
# place keeps that light, static and cooler, with the same luminous power, glossy off.
NEEDLE_TIPS = dict(kelvin=6500.0, energy=5.3, location=(3.90, 1.55, 2.07), diameter=0.14, spread=180.0)
SITE = dict(kelvin=2700.0, energy=130.0, cone=60.0, blend=0.9, radius=0.012,
            bulb_radius=0.03, bulb_strength=5.5, socket=(0.018, 0.055),
            cord_radius=0.0035, mount=(0.035, 0.02))
COVE = dict(kelvin=3000.0, energy=110.0, width=0.08, end_gap=0.15, tilt=10.0, spread=140.0)
VENEER = dict(kelvin=2700.0, energy=335.0, radius=0.05, cone=50.0, blend=1.0, xy=(1.5, 4.40))
CONSOLE_GLOW = dict(kelvin=3000.0, energy=6.0, inset=0.06, back=0.08, drop=0.008,
                    width=0.025, tilt=15.0, spread=120.0)
TABLE = dict(kelvin=2400.0, energy=177.0, radius=0.05, cone=40.0, blend=0.75)
LAMP = dict(kelvin=2400.0, energy=12.0, radius=0.04)
# Raking along the relief from 2 m beyond its right end: the near end gets the
# grazing edge of the beam, the far end its axis, so the gradient stays gentle.
RELIEF_SIDE = dict(kelvin=2700.0, energy=120.0, location=(4.30, 5.00, 1.75), yaw=170.0,
                   width=0.80, height=1.60, spread=60.0)
TREE_RIM = dict(kelvin=3000.0, energy=330.0, location=(4.61, 3.61, 2.53),
                target=(3.95, 2.70, 1.20), radius=0.12, cone=50.0, blend=0.85)   # right half of the crown
MATERIALS = {
    "site_black": dict(base=(0.02, 0.02, 0.022), roughness=0.55),
    "site_bulb": dict(base=(0.9, 0.85, 0.75), roughness=0.2, kelvin=SITE["kelvin"],
                      strength=SITE["bulb_strength"]),
}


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


def heading(yaw, pitch=0.0):
    """Unit direction: yaw from +X toward +Y, pitch downward, both in degrees."""
    a, p = math.radians(yaw), math.radians(pitch)
    return (math.cos(p) * math.cos(a), math.cos(p) * math.sin(a), -math.sin(p))


def horizontal(yaw):
    """Horizontal unit vector at right angles to ``heading(yaw)``."""
    a = math.radians(yaw)
    return (-math.sin(a), math.cos(a), 0.0)


# ---------------------------------------------------------------- plan

def continuity(spec=None):
    """Continuity values from the spec, completed by the compact reserve."""
    merged = dict(CONTINUITY)
    merged.update((spec or {}).get("continuity", {}))
    return merged


def make_light(name, stages, kind, kelvin, energy, location, group, role, motivation,
               direction=None, target=None, x_hint=(1.0, 0.0, 0.0), size=None, spread=180.0,
               radius=None, cone=None, blend=None, glossy=True, shadow=True, transmission=False,
               rgb=None, shape="RECTANGLE", keys=None, diffuse=True):
    """One light description. Angles in degrees; stored in radians like Blender.

    ``rgb`` overrides the Planckian colour (the evening sky is off the locus);
    ``kelvin`` then records its correlated colour temperature. An area light may be a
    ``DISK`` (size = (diameter, diameter)). ``keys`` are (frame, watts) pairs of an
    animated power; ``energy`` then holds the power at the hold frame. ``diffuse`` and
    ``glossy`` are the Cycles ray visibilities that split a lamp's work: diffuse=False
    lights nothing and is only seen in mirrors; glossy=False lights matte surfaces
    without a mirror image.
    """
    if target is not None:
        direction = _norm(tuple(t - s for s, t in zip(location, target)))
    direction = _norm(direction or (0.0, 0.0, -1.0))
    item = dict(name=name, stages=tuple(stages), type=kind, kelvin=float(kelvin),
                color=tuple(rgb) if rgb else kelvin_rgb(kelvin), energy=float(energy), location=tuple(location),
                direction=direction, x_hint=tuple(x_hint), quaternion=quaternion(direction, x_hint),
                group=group, role=role, motivation=motivation, visible_glossy=glossy, use_shadow=shadow,
                visible_transmission=transmission, visible_diffuse=diffuse)
    if keys:
        item["keys"] = tuple((int(f), float(w)) for f, w in sorted(keys))
    if kind == "AREA":
        item.update(size=tuple(size), spread=math.radians(spread), shape=shape)
    else:
        item.update(radius=radius)
        if kind == "SPOT":
            item.update(spot_size=math.radians(cone), spot_blend=blend)
    return item


def smoothstep(t):
    t = min(max(t, 0.0), 1.0)
    return t * t * (3.0 - 2.0 * t)


def energy_at(item, frame):
    """Power of a light at a frame of the 60 fps timeline (1-432); static lights return energy."""
    keys = item.get("keys")
    if not keys:
        return item["energy"]
    if frame <= keys[0][0]:
        return keys[0][1]
    for (f0, w0), (f1, w1) in zip(keys, keys[1:]):
        if frame <= f1:
            return w0 + (w1 - w0) * smoothstep((frame - f0) / (f1 - f0))
    return keys[-1][1]


def light_configs(spec=None):
    """Every light of the shot, each tagged with the stages that use it."""
    spec = spec or FALLBACK_SPEC
    c, room = continuity(spec), spec["room"]
    soffit = c["soffit_z"]
    under = soffit - CLEARANCE                    # highest point a lamp may reach
    lights = []

    d = heading(FILL["yaw"], FILL["pitch"])
    half = 0.5 * FILL["height"] * math.cos(math.radians(FILL["pitch"]))
    for stages, energy in ((BARE_STAGES, FILL["energy"]), (WARM_STAGES, FILL["warm_energy"])):
        lights.append(make_light(
            "08_fill_terrace", stages, "AREA", FILL["kelvin"], energy,
            (FILL["center"][0], FILL["center"][1], soffit - FILL_GAP - half), "08_fill",
            "cold raking fill", "blue-hour light from the left end of the terrace glazing",
            direction=d, x_hint=horizontal(FILL["yaw"]), size=(FILL["width"], FILL["height"]),
            spread=FILL["spread"], glossy=False))
    lights.append(make_light(
        "08_fill_evening", WARM_STAGES, "AREA", EVENING["kelvin"], EVENING["energy"], EVENING["location"],
        "08_fill", "cold soft fill from the facade", "the evening sky through the glazing, cooler than the room",
        target=EVENING["target"], size=(EVENING["width"], EVENING["height"]), glossy=False, rgb=EVENING["rgb"]))

    for tag, (x, y, z) in zip("ab", SITE_PENDANTS):
        lights.append(make_light(
            f"08_site_pendant_{tag}", BARE_STAGES, "SPOT", SITE["kelvin"], SITE["energy"],
            (x, y, z), "08_warm", "construction pendant",
            "small bulb on a cord from a ceiling mount", direction=(0.0, 0.0, -1.0),
            radius=SITE["radius"], cone=SITE["cone"], blend=SITE["blend"]))

    cove_y, cove_z = c["cove_yz"]
    tilt = math.radians(COVE["tilt"])
    lights.append(make_light(
        "08_cove_niche", WARM_STAGES, "AREA", COVE["kelvin"], COVE["energy"],
        (0.5 * (room["x"][0] + room["x"][1]), cove_y, cove_z), "08_warm",
        "hidden light in the ceiling niche", "linear LED behind the soffit edge, grazing the far wall",
        direction=(0.0, math.sin(tilt), -math.cos(tilt)),
        size=(room["x"][1] - room["x"][0] - 2 * COVE["end_gap"], COVE["width"]), spread=COVE["spread"]))

    vx, vy = VENEER["xy"]
    lights.append(make_light(
        "08_spot_veneer", WARM_STAGES, "SPOT", VENEER["kelvin"], VENEER["energy"],
        (vx, vy, under - VENEER["radius"]), "08_warm", "soft spot fading into the veneer",
        "recessed adjustable downlight 1.2 m from the far wall", target=tuple(c["veneer_target"]),
        radius=VENEER["radius"], cone=VENEER["cone"], blend=VENEER["blend"]))

    tilt = math.radians(CONSOLE_GLOW["tilt"])
    lights.append(make_light(
        "08_console_glow", WARM_STAGES, "AREA", CONSOLE_GLOW["kelvin"], CONSOLE_GLOW["energy"],
        (0.5 * sum(CONSOLE["x"]), CONSOLE["y"][0] + CONSOLE_GLOW["back"],
         CONSOLE["z"][0] - CONSOLE_GLOW["drop"]), "08_warm",
        "hidden strip under the console", "LED behind the milled bottom edge of the console",
        direction=(0.0, math.sin(tilt), -math.cos(tilt)),
        size=(CONSOLE["x"][1] - CONSOLE["x"][0] - 2 * CONSOLE_GLOW["inset"], CONSOLE_GLOW["width"]),
        spread=CONSOLE_GLOW["spread"]))

    lights.append(make_light(
        "08_warm_return", WARM_STAGES, "AREA", WARM_RETURN["kelvin"], WARM_RETURN["energy"],
        WARM_RETURN["location"], "08_warm", "warm return", "the room's own warm light returned from "
        "the ceiling onto the floor and the seat", target=WARM_RETURN["target"],
        size=(WARM_RETURN["width"], WARM_RETURN["height"]),
        spread=WARM_RETURN["spread"], glossy=False))

    tx, ty = c["table"]["center_xy"]
    lights.append(make_light(
        "08_spot_table", ("home",), "SPOT", TABLE["kelvin"], TABLE["energy"],
        (tx, ty, under - TABLE["radius"]), "08_warm", "local light of the coffee table",
        "recessed downlight above the table, outside the frame", target=(tx, ty, c["table"]["top_z"]),
        radius=TABLE["radius"], cone=TABLE["cone"], blend=TABLE["blend"]))

    lights.append(make_light(
        "08_lamp_glow", ("home",), "POINT", LAMP["kelvin"], LAMP["energy"], LAMP_GLOW, "08_warm",
        "glow of the floor lamp", "dim bulb inside the milky diffuser of 06; shadows off so the "
        "diffuser does not trap it, seen only through the diffuser", radius=LAMP["radius"],
        shadow=False, transmission=True, glossy=False))

    lights.append(make_light(
        "08_relief_side", ("home",), "AREA", RELIEF_SIDE["kelvin"], RELIEF_SIDE["energy"],
        RELIEF_SIDE["location"], "08_warm", "soft side light on the relief",
        "concealed wash from the right end of the far wall, raking along the relief",
        direction=heading(RELIEF_SIDE["yaw"]),
        x_hint=horizontal(RELIEF_SIDE["yaw"]), size=(RELIEF_SIDE["width"], RELIEF_SIDE["height"]),
        spread=RELIEF_SIDE["spread"], glossy=False))

    lights.append(make_light(
        "08_fabric_soft", ("home",), "AREA", FABRIC["kelvin"], FABRIC["energy"], FABRIC["location"],
        "08_warm", "soft light on the sofa fabric", "warm light of the room falling on the seat",
        target=FABRIC["target"], size=(FABRIC["width"], FABRIC["height"]), spread=FABRIC["spread"],
        glossy=False))

    for key, name, role, motivation in (
            (TREE_COLD, "08_tree_cold", "broad soft cold light on the crown",
             "evening light from the right pane of the facade"),
            (TREE_WARM, "08_tree_warm", "warmer narrow return toward the crown centre",
             "the room's warm light coming back onto the branches")):
        d = key["diameter"]
        lights.append(make_light(
            name, ("home",), "AREA", key["kelvin"], key["energy"], key["location"], "08_tree", role, motivation,
            target=key["target"], size=(d, d), spread=key["spread"], glossy=False, shape="DISK"))

    lights.append(make_light(
        "08_tree_floor", ("home",), "AREA", TREE_FLOOR["kelvin"], TREE_FLOOR["energy"], TREE_FLOOR["location"],
        "08_tree", "warm return over the tree corner", "the room's warm light pooling on the floor and the "
        "presents in front of the tree", target=TREE_FLOOR["target"], size=(TREE_FLOOR["width"], TREE_FLOOR["height"]),
        spread=TREE_FLOOR["spread"], glossy=False))

    d = NEEDLE_TIPS["diameter"]
    lights.append(make_light(
        "08_needle_tips", ("home",), "AREA", NEEDLE_TIPS["kelvin"], NEEDLE_TIPS["energy"], NEEDLE_TIPS["location"],
        "08_tree", "cool light on the tips of the nearest needles", "the evening from the right pane reaching "
        "the branches around the ball; static, so the room never pulses", target=tuple(c["hero"]["center"]),
        size=(d, d), spread=NEEDLE_TIPS["spread"], glossy=False, shape="DISK"))

    hold = dict(BALL_RIM["keys"]).get(288, BALL_RIM["keys"][-1][1])
    lights.append(make_light(
        "08_ball_rim", ("home",), "AREA", BALL_RIM["kelvin"], hold, BALL_RIM["location"], "08_mirror",
        "narrow grazing reflection along the outer rim of the gold ball",
        "strip softbox seen only by mirror rays; lights nothing in the room",
        direction=BALL_RIM["direction"], x_hint=BALL_RIM["x_hint"], size=BALL_RIM["size"],
        spread=BALL_RIM["spread"], keys=BALL_RIM["keys"], diffuse=False))
    lights.append(make_light(
        "08_ball_warm", ("home",), "AREA", BALL_WARM["kelvin"], BALL_WARM["energy"], BALL_WARM["location"],
        "08_mirror", "warm gradient along the curvature of the gold ball",
        "warm soft box seen only by mirror rays, tilted so the reflection brightens toward the rim",
        direction=BALL_WARM["direction"], x_hint=BALL_WARM["x_hint"], size=BALL_WARM["size"],
        spread=BALL_WARM["spread"], diffuse=False))

    lights.append(make_light(
        "08_tree_rim", ("home",), "SPOT", TREE_RIM["kelvin"], TREE_RIM["energy"],
        TREE_RIM["location"], "08_tree", "back light on the branches",
        "light from the curtain side separating branches from the wall", target=TREE_RIM["target"],
        radius=TREE_RIM["radius"], cone=TREE_RIM["cone"], blend=TREE_RIM["blend"], glossy=False))
    return lights


def plan(stage, spec=None):
    """Pure description of every light of ``stage``; deterministic, no bpy."""
    if stage not in STATES:
        raise ValueError(f"Unknown stage {stage!r}; expected one of {STATES}")
    return [item for item in light_configs(spec) if stage in item["stages"]]


# ---------------------------------------------------------------- fixtures

def cylinder(center, z0, z1, radius, segments=12):
    """Closed cylinder along Z: (vertices, faces)."""
    cx, cy = center
    ring = [(cx + radius * math.cos(2 * math.pi * i / segments),
             cy + radius * math.sin(2 * math.pi * i / segments)) for i in range(segments)]
    verts = [(x, y, z0) for x, y in ring] + [(x, y, z1) for x, y in ring]
    faces = [(i, (i + 1) % segments, segments + (i + 1) % segments, segments + i) for i in range(segments)]
    faces.append(tuple(reversed(range(segments))))
    faces.append(tuple(range(segments, 2 * segments)))
    return verts, faces


def sphere(center, radius, rings=8, segments=12):
    """UV sphere with poles: (vertices, faces)."""
    cx, cy, cz = center
    verts = [(cx, cy, cz - radius)]
    for r in range(1, rings):
        a = math.pi * r / rings - math.pi / 2
        for s in range(segments):
            b = 2 * math.pi * s / segments
            verts.append((cx + radius * math.cos(a) * math.cos(b),
                          cy + radius * math.cos(a) * math.sin(b), cz + radius * math.sin(a)))
    verts.append((cx, cy, cz + radius))
    top = len(verts) - 1
    faces = [(0, 1 + (s + 1) % segments, 1 + s) for s in range(segments)]
    for r in range(rings - 2):
        a0, a1 = 1 + r * segments, 1 + (r + 1) * segments
        for s in range(segments):
            faces.append((a0 + s, a0 + (s + 1) % segments, a1 + (s + 1) % segments, a1 + s))
    last = 1 + (rings - 2) * segments
    faces.extend((last + s, last + (s + 1) % segments, top) for s in range(segments))
    return verts, faces


def fixtures(stage, spec=None):
    """Mesh parts of the construction pendants (shell and drawing only)."""
    if stage not in STATES:
        raise ValueError(f"Unknown stage {stage!r}")
    if stage not in BARE_STAGES:
        return []
    soffit = continuity(spec or FALLBACK_SPEC)["soffit_z"]
    bulb_r, (sock_r, sock_h) = SITE["bulb_radius"], SITE["socket"]
    mount_r, mount_h = SITE["mount"]
    parts = []
    for tag, (x, y, z) in zip("ab", SITE_PENDANTS):
        sock0 = z + 0.6 * bulb_r
        sock1 = sock0 + sock_h
        for part, geo, material, smooth, shadow in (
                # 1 mm under the soffit so the mount never shares a face with 05.
                ("mount", cylinder((x, y), soffit - 0.001 - mount_h, soffit - 0.001, mount_r), "site_black",
                 False, True),
                ("cord", cylinder((x, y), sock1, soffit - 0.001 - mount_h, SITE["cord_radius"], 8), "site_black",
                 True, True),
                ("socket", cylinder((x, y), sock0, sock1, sock_r), "site_black", True, True),
                ("bulb", sphere((x, y, z), bulb_r), "site_bulb", True, False)):
            parts.append(dict(name=f"08_site_{part}_{tag}", vertices=geo[0], faces=geo[1],
                              material=material, smooth=smooth, cast_shadow=shadow,
                              role=f"construction pendant {tag}: {part}"))
    return parts


# ---------------------------------------------------------------- Blender

def _optional(target, attr, value, skipped):
    if hasattr(target, attr):
        setattr(target, attr, value)
    else:
        skipped.append(attr)


def _input(node, names, value, skipped):
    for name in names:
        socket = node.inputs.get(name)
        if socket is not None:
            socket.default_value = value
            return
    skipped.append("/".join(names))


def _material(bpy, key, skipped):
    name = "08_" + key
    mat = bpy.data.materials.get(name)
    if mat is not None:
        return mat
    cfg = MATERIALS[key]
    mat = bpy.data.materials.new(name)
    mat.diffuse_color = (*cfg["base"], 1.0)
    if hasattr(mat, "use_nodes"):
        mat.use_nodes = True
    tree = getattr(mat, "node_tree", None)
    node = tree.nodes.get("Principled BSDF") if tree is not None else None
    if node is None:
        skipped.append(name + " shader")
        return mat
    _input(node, ("Base Color",), (*cfg["base"], 1.0), skipped)
    _input(node, ("Roughness",), cfg["roughness"], skipped)
    if "kelvin" in cfg:
        _input(node, ("Emission Color", "Emission"), (*kelvin_rgb(cfg["kelvin"]), 1.0), skipped)
        _input(node, ("Emission Strength",), cfg["strength"], skipped)
    return mat


def build(ctx):
    """Create the lights and fixtures of ctx["stage"]. Returns a small report."""
    bpy = ctx["bpy"]
    stage = ctx["stage"]
    spec = ctx.get("spec")
    collection = ctx["collection"]
    report = dict(stage=stage, objects=[], skipped=[], exposure=ctx.get("exposure"), animated=[])
    create_lights(bpy, collection, plan(stage, spec), report)
    for part in fixtures(stage, spec):
        mesh = bpy.data.meshes.new(part["name"])
        mesh.from_pydata(part["vertices"], [], part["faces"])
        if hasattr(mesh, "update"):
            mesh.update()
        mesh.materials.append(_material(bpy, part["material"], report["skipped"]))
        if part["smooth"]:
            for polygon in mesh.polygons:
                polygon.use_smooth = True
        obj = bpy.data.objects.new(part["name"], mesh)
        collection.objects.link(obj)
        if not part["cast_shadow"]:
            # The bulb glows around its own downlight; it must not shade it.
            _optional(obj, "visible_shadow", False, report["skipped"])
        obj["08_role"] = part["role"]
        report["objects"].append(obj.name)
    report["skipped"] = sorted(set(report["skipped"]))
    return report


def create_lights(bpy, collection, items, report):
    """Light objects for plan items, linked to ``collection``. build() uses it for its own
    plan; the local render check (closeup_render.py) compares plans through the same
    code path. Returns the objects in plan order."""
    report.setdefault("animated", [])
    made = []
    for item in items:
        light = bpy.data.lights.new(item["name"], item["type"])
        light.energy = item["energy"]
        light.color = item["color"]
        light.use_shadow = item["use_shadow"]
        if item["type"] == "AREA":
            light.shape = item.get("shape", "RECTANGLE")
            light.size, light.size_y = item["size"]
            _optional(light, "spread", item["spread"], report["skipped"])
        else:
            if item["type"] == "SPOT":
                light.spot_size = item["spot_size"]
                light.spot_blend = item["spot_blend"]
            if hasattr(light, "shadow_soft_size"):
                light.shadow_soft_size = item["radius"]
            else:
                _optional(light, "radius", item["radius"], report["skipped"])
        if item.get("keys"):
            # One key per frame: exact power on every rendered frame, whatever the
            # interpolation preferences; constant outside the keyed span.
            if hasattr(light, "keyframe_insert"):
                first, last = item["keys"][0][0], item["keys"][-1][0]
                for frame in range(first, last + 1):
                    light.energy = energy_at(item, frame)
                    light.keyframe_insert(data_path="energy", frame=frame)
                light.energy = item["energy"]
                report["animated"].append(item["name"])
            else:
                report["skipped"].append("energy keys")
        obj = bpy.data.objects.new(item["name"], light)
        collection.objects.link(obj)
        obj.location = item["location"]
        obj.rotation_mode = "QUATERNION"
        obj.rotation_quaternion = item["quaternion"]
        # Concealed sources: never seen directly or through the facade glass. The
        # lamp bulb stays visible to transmission so a frosted diffuser can glow.
        _optional(obj, "visible_camera", False, report["skipped"])
        if not item["visible_transmission"]:
            _optional(obj, "visible_transmission", False, report["skipped"])
        if not item["visible_glossy"]:
            _optional(obj, "visible_glossy", False, report["skipped"])
        if not item.get("visible_diffuse", True):
            # Mirror rays only: no light on any matte surface, in a volume or through glass.
            _optional(obj, "visible_diffuse", False, report["skipped"])
            _optional(obj, "visible_volume_scatter", False, report["skipped"])
        _optional(obj, "lightgroup", item["group"], report["skipped"])
        obj["08_role"] = item["role"]
        obj["08_kelvin"] = item["kelvin"]
        report["objects"].append(obj.name)
        made.append(obj)
    return made
