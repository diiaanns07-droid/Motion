"""04 · Street and headlight reflection.

An evening street behind the terrace camera: low warm lanterns on both sidewalks and
one car whose pair of headlamps slides across the glass reflection. The street is the
same in every stage, and the drive is keyed on absolute contract frames, so the
reflection keeps moving across the pane boundaries when the four stage renders are
combined.

The upper half is pure Python (timing, geometry, colour, road fields) and is tested
without Blender. build(ctx) turns it into data-blocks through ctx["bpy"]; it does not
import bpy, touch the camera, world, render settings or other collections, and uses no
bpy.ops. Round 2: the drive is read from spec["continuity"]["street"] when present (the
same values stay here as the fallback for the first-round base), the headlamps wrap
round the corner with a thin edge strip, and the road is wet with darker wheel ruts.
Round 3: the two keys run on linearly through the 289-432 close-up; lanterns are moved
so none shows in the gold sphere near (0.47, 0.47) at frame 432. Round 4: the near-mirror
puddle and the packed-snow ruts of round 3 are gone; the carriageway carries a thin water
film whose roughness eases from the far lanes to the near curb, so the near headlamp is
drawn out into one soft trail that widens and dims toward the camera, and a few dry spots
on its path interrupt it between the acceptance frames. Lamp power is unchanged.
"""
import math

PREFIX = "04_"
DOMAIN_Y = (-55.0, -8.0)  # task limits of the street, y < 0 is outside the glass

# Tunable values. World metres: X along the facade, Y away from the glass into the
# room, Z up, room floor z=0. Powers are Blender radiant watts, not electrical ratings.
# Keys listed in STREET_KEYS are overwritten by spec["continuity"]["street"].
PARAMS = {
    "street_x": (-150.0, 150.0),
    "road_y": (-26.0, -12.0),      # carriageway: four 3.5 m lanes, centre line y=-19
    "walk_far_y": -30.0,           # far sidewalk -30..-26, snow strip -55..-30
    "street_end_y": -55.0,         # where the ground hands over to the city (unit 03)
    "road_z": -0.45,               # street height: carriageway surface below the terrace floor
    "curb": 0.15,                  # sidewalks and snow strip stand this much above the road
    "speed_kmh": 20.0,             # constant drive speed
    "direction": 1,                # +1 drives toward +X, -1 toward -X
    "lane_y": -24.25,              # lane centre of the car
    "car_x_frame1": -15.5,         # car centre on frame 1 (contract time t=0)
    "headlamp_style": "wrap",      # "wrap": corner diffuser and edge strip; "box": first round
    "headlamp_kelvin": 5000.0,
    "headlamp_radiance": 40.0,     # diffuser core, the direct glint
    "strip_radiance": 120.0,       # thin light guide along the upper edge, read from the side
    "beam_power_w": 150.0,         # spot power as Blender defines it (point-light equivalent)
    "beam_size_deg": 55.0,
    "beam_blend": 0.7,
    "beam_tilt_deg": 1.5,          # downward aim: the beam grazes the wet road
    "tail_radiance": 4.0,
    "lamp_kelvin": 2200.0,
    "lamp_power_w": 6.0,           # point light inside each lantern globe
    "lamp_globe_radiance": 3.0,    # quieter visible globe, still 2200 K
    "lamp_height": 3.8,            # pole height above the sidewalk
    "lamp_spacing": 20.0,
    "lamp_x0": -7.0,               # near-side lanterns at lamp_x0 + k*spacing
    "lamp_far_x0": 10.0,           # far-side lanterns at lamp_far_x0 + k*lamp_far_spacing; None for
    "lamp_far_spacing": 26.0,      # the first-round half-spacing stagger. Keeps the ball zone free.
    "lamp_x_limit": 62.0,
    "lamp_y": (-11.4, -26.6),      # near and far sidewalk, 0.6 m behind each curb
}
STREET_KEYS = ("car_x_frame1", "speed_kmh", "direction", "lane_y", "road_z", "curb", "street_end_y")

# Wet winter carriageway, round 4. A thin water film whose roughness eases from "far" on the
# far lanes to "near" at the near curb (film_y), with a slow +-uneven/2 drift from the coarse
# noise: the headlamp seen in it is drawn out into one soft trail, sharper under the lamp and
# wider and dimmer toward the camera. Wheel ruts are darker and slightly glossier, never a
# mirror (rut_min). Dry spots have ragged edges and the matte, lighter asphalt; the slush
# margin at the curbs and the fine aggregate stay as in round 2. World metres.
ROAD = {
    "rut_core": 0.10, "rut_edge": 0.28, "rut_wobble": 0.16,
    "snow_margin": 0.42, "snow_jitter": 0.50, "snow_soft": 0.05,
    "albedo": {"film": 0.042, "rut": 0.020, "snow": 0.55, "dry": 0.065, "grain": 0.02},
    "roughness": {"far": 0.18, "near": 0.30, "rut_drop": 0.04, "rut_min": 0.16, "snow": 0.85,
                  "dry": 0.62, "grain": 0.08},
    "film_y": (-19.5, -12.5),      # "far" up to this y, easing to "near" from the second y
    "uneven": 0.10,                # film roughness drifts by +-0.05 with the coarse edge noise
    "ior": 1.33,                   # water film
    "edge_scale": 0.35,            # ragged edges and the slow drift, noise per metre
    "grain_scale": 18.0,           # aggregate, noise per metre
    "bump": 0.15, "bump_dry": 0.25,  # aggregate relief on the film and on the dry spots
    # Dry spots (x, y, half length along X, half width along Y) on the path of the near
    # headlamp's image in the road. The trail is cut near frames 100, 127, 158, 188 (its dim
    # end), 221, 250 (its middle) and 266, and is whole at 115, 173, 199, 207 and 279.
    "dry_spots": ((-3.45, -15.2, 0.35, 0.60), (-1.45, -16.4, 0.35, 0.70), (0.95, -14.2, 0.35, 0.60),
                  (3.25, -13.35, 0.30, 0.50), (6.05, -17.3, 0.45, 0.80), (7.75, -15.0, 0.40, 0.60),
                  (9.50, -18.2, 0.40, 0.70)),
    "dry_soft": 0.15,              # edge softness, in spot radii
    "dry_jitter": (0.12, 0.24),    # fine (aggregate) and coarse raggedness of the edge, in radii
}

# Car in its own frame: origin on the road under the car centre, +X forward, +Y left.
WHEEL_RADIUS = 0.32
WHEEL_HALF_WIDTH = 0.11
WHEEL_LOCAL = ((1.35, 0.78, 0.32), (1.35, -0.78, 0.32), (-1.35, 0.78, 0.32), (-1.35, -0.78, 0.32))
WHEEL_NAMES = ("FL", "FR", "RL", "RR")
HEADLAMP_HALF = (0.075, 0.2025, 0.06)       # first-round lens box ("box" style)
HEADLAMP_LOCAL = ((2.21, 0.7025, 0.68), (2.21, -0.7025, 0.68))
# "wrap" style, left side in plan (x, y); the right side is mirrored. The diffuser covers
# the front corner and returns 0.15 m along the fender; the 14 mm strip runs along its
# upper edge and on back to x=1.55, so from the side it reads as a line behind the glint.
# Inner edges sit 1-7 cm inside the body, outer faces stand 0.5-1.7 cm proud of it.
DIFFUSER_PLAN = ((2.200, 0.480), (2.292, 0.480), (2.292, 0.872), (2.252, 0.912),
                 (2.100, 0.912), (2.100, 0.880), (2.200, 0.880))
DIFFUSER_Z = (0.62, 0.74)
STRIP_PLAN = ((2.200, 0.500), (2.297, 0.500), (2.297, 0.876), (2.256, 0.917),
              (1.550, 0.917), (1.550, 0.885), (2.200, 0.885))
STRIP_Z = (0.744, 0.758)
GLINT_LOCAL = ((2.272, 0.892, 0.68), (2.272, -0.892, 0.68))  # diffuser chamfer at mid height
BEAM_LOCAL = ((2.32, 0.7025, 0.68), (2.32, -0.7025, 0.68))
TAILLAMP_HALF = (0.045, 0.18, 0.05)
TAILLAMP_LOCAL = ((-2.245, 0.70, 0.81), (-2.245, -0.70, 0.81))
BODY_HALF_WIDTH = 0.90
CABIN_HALF_WIDTH = 0.76
GLOBE_RADIUS = 0.16
LIGHT_RADIUS_LAMP = 0.08
LIGHT_RADIUS_BEAM = 0.03


def _arch(xc, radius=0.40, centre_z=0.32, sill=0.30, steps=6):
    """Wheel arch on the lower body edge, traversed from rear to front."""
    pts = [(xc - radius, sill)]
    for i in range(steps + 1):
        a = math.pi * (1 - i / steps)
        pts.append((xc + radius * math.cos(a), centre_z + radius * math.sin(a)))
    pts.append((xc + radius, sill))
    return pts


BODY_PROFILE = ([(-2.22, 0.30)] + _arch(-1.35) + _arch(1.35) +
                [(2.20, 0.30), (2.27, 0.42), (2.29, 0.60), (2.22, 0.76), (1.30, 0.92),
                 (-1.50, 0.96), (-2.18, 0.92), (-2.27, 0.74), (-2.25, 0.45)])
CABIN_PROFILE = [(-1.52, 0.93), (1.32, 0.89), (0.30, 1.42), (-0.80, 1.45)]
CABIN_GLASS_EDGES = (1, 3)  # windscreen c1->c2 and rear window c3->c0


# --------------------------------------------------------------------------- timing

def settings(overrides=None, spec=None):
    """PARAMS, then spec["continuity"]["street"] when the spec has it, then local
    overrides (kept for tests), validated against the street domain."""
    p = dict(PARAMS)
    street = ((spec or {}).get("continuity") or {}).get("street") or {}
    p.update({key: street[key] for key in STREET_KEYS if key in street})
    if overrides:
        unknown = set(overrides).difference(p)
        if unknown:
            raise KeyError(f"unknown 04 parameters {sorted(unknown)}")
        p.update(overrides)
    lo, hi = p["street_end_y"], DOMAIN_Y[1]
    road_lo, road_hi = p["road_y"]
    if not DOMAIN_Y[0] <= lo < p["walk_far_y"] < road_lo < road_hi < hi:
        raise ValueError("street bands must stay inside y=-55..-8")
    if "first_front_y" in street and not street["first_front_y"] < lo:
        raise ValueError("street must end before the first city facades")
    if p["headlamp_style"] not in ("wrap", "box"):
        raise ValueError("headlamp_style is 'wrap' or 'box'")
    if not road_lo + 1.0 <= p["lane_y"] <= road_hi - 1.0:
        raise ValueError("car lane must stay on the carriageway")
    if not all(lo <= y <= hi for y in p["lamp_y"]):
        raise ValueError("lanterns must stand inside the street domain")
    if p["direction"] not in (1, -1) or p["speed_kmh"] <= 0:
        raise ValueError("direction is +1 or -1 and speed must be positive")
    for key in ("road_z", "curb", "lamp_height", "lamp_spacing"):
        if not math.isfinite(p[key]):
            raise ValueError(f"{key} must be finite")
    return p


def frame_time(frame, spec):
    """Contract time: frame 1 is t=0, always counted at the source rate (60 fps)."""
    return (frame - 1) / spec["fps"]


def car_speed(p):
    return p["speed_kmh"] / 3.6


def car_origin(frame, p, spec):
    """Same arithmetic as core.contract.car_origin, so both give identical floats."""
    dt = (frame - 1) / spec["fps"]
    return (p["car_x_frame1"] + p["direction"] * p["speed_kmh"] * dt / 3.6, p["lane_y"], p["road_z"])


def car_x(frame, p, spec):
    return car_origin(frame, p, spec)[0]


def car_heading(p):
    return 0.0 if p["direction"] > 0 else math.pi


def car_to_world(local, frame, p, spec):
    x, y, z = car_origin(frame, p, spec)
    c, s = math.cos(car_heading(p)), math.sin(car_heading(p))
    lx, ly, lz = local
    return (x + c * lx - s * ly, y + s * lx + c * ly, z + lz)


def headlamp_local(p):
    """Reference point of each headlamp: box centre, or the wrapped diffuser's chamfer."""
    return HEADLAMP_LOCAL if p["headlamp_style"] == "box" else GLINT_LOCAL


def headlamps(frame, p, spec):
    """World reference points of the left (+Y local) and right headlamps."""
    return [car_to_world(loc, frame, p, spec) for loc in headlamp_local(p)]


def wheel_angle(frame, p, spec):
    """Rolling without slip: arc length equals distance driven."""
    return car_speed(p) * frame_time(frame, spec) / WHEEL_RADIUS


def lamp_sites(p):
    """(x, y, z_base) of every lantern. Near row from lamp_x0 every lamp_spacing; far row
    from lamp_far_x0 every lamp_far_spacing (first round: half a spacing after the near row)."""
    sites = []
    z = p["road_z"] + p["curb"]
    far_spacing = p.get("lamp_far_spacing") or p["lamp_spacing"]
    far_start = p.get("lamp_far_x0")
    if far_start is None:
        far_start = p["lamp_x0"] + p["lamp_spacing"] / 2
    for (start, spacing), y in zip(((p["lamp_x0"], p["lamp_spacing"]), (far_start, far_spacing)), p["lamp_y"]):
        k_lo = math.ceil((-p["lamp_x_limit"] - start) / spacing)
        k_hi = math.floor((p["lamp_x_limit"] - start) / spacing)
        sites += [(start + k * spacing, y, z) for k in range(k_lo, k_hi + 1)]
    return sites


def kelvin_rgb(kelvin):
    """Linear Rec.709 colour of a Planckian radiator, largest channel 1.

    CIE 1931 chromaticity from the Kim et al. cubic fit (1667-25000 K)."""
    t = min(25000.0, max(1667.0, float(kelvin)))
    if t <= 4000:
        x = -0.2661239e9 / t**3 - 0.2343589e6 / t**2 + 0.8776956e3 / t + 0.179910
    else:
        x = -3.0258469e9 / t**3 + 2.1070379e6 / t**2 + 0.2226347e3 / t + 0.240390
    if t <= 2222:
        y = -1.1063814 * x**3 - 1.34811020 * x**2 + 2.18555832 * x - 0.20219683
    elif t <= 4000:
        y = -0.9549476 * x**3 - 1.37418593 * x**2 + 2.09137015 * x - 0.16748867
    else:
        y = 3.0817580 * x**3 - 5.87338670 * x**2 + 3.75112997 * x - 0.37001483
    X, Y, Z = x / y, 1.0, (1.0 - x - y) / y
    rgb = (3.2404542 * X - 1.5371385 * Y - 0.4985314 * Z,
           -0.9692660 * X + 1.8760108 * Y + 0.0415560 * Z,
           0.0556434 * X - 0.2040259 * Y + 1.0572252 * Z)
    rgb = [max(0.0, c) for c in rgb]
    peak = max(rgb)
    return tuple(c / peak for c in rgb)


def _ease(x):
    """Smoothstep on 0..1, the interpolation of an EASE colour ramp between two stops."""
    x = min(1.0, max(0.0, x))
    return x * x * (3.0 - 2.0 * x)


def _dry_spots(x, y, edge_noise, grain_noise, r):
    """1 inside a dry spot, 0 on the water film, a ragged soft edge between. Same operations,
    in the same order, as the shader nodes."""
    fine, coarse = r["dry_jitter"]
    jit = grain_noise * fine + (edge_noise * coarse + -(fine + coarse) / 2)
    s = 1.0 / (2 * r["dry_soft"])
    dry = 0.0
    for sx, sy, ax, ay in r["dry_spots"]:
        dx = (x - sx) * (1.0 / ax)
        dy = (y - sy) * (1.0 / ay)
        q = math.sqrt(dx * dx + dy * dy) + jit
        dry = max(dry, 1.0 - _ease(q * s + (0.5 - s)))
    return dry


def road_fields(y, edge_noise, grain_noise, p, x=None):
    """Wheel rut, curb slush, film gradient, dry spot, albedo and roughness of the carriageway
    at world (x, y) in metres. Without x the dry spots are left out.

    edge_noise and grain_noise are the 0..1 noise values the shader samples at the same
    world position (scales ROAD["edge_scale"], ROAD["grain_scale"] per metre). The ruts sit
    where tyres run, the car's track half-width either side of every lane centre. film is 1
    on the far lanes and 0 at the near curb."""
    road_lo, road_hi = p["road_y"]
    lane = (road_hi - road_lo) / 4
    track = WHEEL_LOCAL[0][1]
    r = ROAD
    k, a = r["roughness"], r["albedo"]
    u = math.fmod(y - road_lo, lane)
    d = abs(abs(u - lane / 2) - track) + edge_noise * r["rut_wobble"] - r["rut_wobble"] / 2
    wet = 1.0 - _ease((d - r["rut_core"]) / (r["rut_edge"] - r["rut_core"]))
    curb = min(y - road_lo, road_hi - y)
    margin = edge_noise * r["snow_jitter"] + r["snow_margin"] - r["snow_jitter"] / 2
    snow = 1.0 - _ease((curb - margin) / (2 * r["snow_soft"]) + 0.5)
    far_y, near_y = r["film_y"]
    inv = 1.0 / (near_y - far_y)
    film = 1.0 - _ease(y * inv + -far_y * inv)
    base = film * (k["far"] - k["near"]) + k["near"]
    base = edge_noise * r["uneven"] + (base + -r["uneven"] / 2)
    rut = max(base - k["rut_drop"], k["rut_min"])
    dry = 0.0 if x is None else _dry_spots(x, y, edge_noise, grain_noise, r)

    def layered(c, film_value, rut_value):
        v = wet * (rut_value - film_value) + film_value
        v = snow * (c["snow"] - v) + v
        v = dry * (c["dry"] - v) + v
        return (grain_noise * c["grain"] + v) + -c["grain"] / 2

    albedo, rough = layered(a, a["film"], a["rut"]), layered(k, base, rut)
    return dict(wet=wet, snow=snow, film=film, dry=dry, albedo=albedo, roughness=min(1.0, max(0.0, rough)))


# ------------------------------------------------------------------------- geometry
# Builders return (vertices, faces, slots): one material slot index per face, outward
# winding, closed solids unless stated otherwise.

def _signed_area(profile):
    return 0.5 * sum(a[0] * b[1] - b[0] * a[1] for a, b in zip(profile, profile[1:] + profile[:1]))


def prism_y(profile, half_width, side_slot=0, strip_slots=None, centre=(0.0, 0.0, 0.0)):
    """Extrude an (x, z) outline symmetrically along Y. strip_slots maps edge index to slot."""
    pts = list(profile) if _signed_area(list(profile)) > 0 else list(reversed(profile))
    if strip_slots and pts != list(profile):
        raise ValueError("give strip slots for a counter-clockwise outline")
    n = len(pts)
    cx, cy, cz = centre
    verts = [(cx + x, cy + half_width, cz + z) for x, z in pts]
    verts += [(cx + x, cy - half_width, cz + z) for x, z in pts]
    faces = [tuple(reversed(range(n))), tuple(range(n, 2 * n))]
    slots = [side_slot, side_slot]
    for i in range(n):
        j = (i + 1) % n
        faces.append((i, j, n + j, n + i))
        slots.append((strip_slots or {}).get(i, 0))
    return verts, faces, slots


def box(centre, half, slot=0):
    cx, cy, cz = centre
    hx, hy, hz = half
    verts = [(cx + sx * hx, cy + sy * hy, cz + sz * hz)
             for sx in (-1, 1) for sy in (-1, 1) for sz in (-1, 1)]
    faces = [(0, 1, 3, 2), (4, 6, 7, 5), (0, 4, 5, 1), (2, 3, 7, 6), (0, 2, 6, 4), (1, 5, 7, 3)]
    return verts, faces, [slot] * 6


def extrude_z(ring, z0, z1, slot=0):
    """Vertical prism over a plan outline (x, y); any winding, faces come out outward."""
    ring = list(ring) if _signed_area(list(ring)) > 0 else list(reversed(ring))
    verts = [(x, y, z0) for x, y in ring] + [(x, y, z1) for x, y in ring]
    n = len(ring)
    faces = [tuple(reversed(range(n))), tuple(range(n, 2 * n))]
    faces += [(i, (i + 1) % n, n + (i + 1) % n, n + i) for i in range(n)]
    return verts, faces, [slot] * len(faces)


def cylinder_z(radius, z0, z1, segments, centre=(0.0, 0.0), slot=0):
    cx, cy = centre
    ring = [(cx + radius * math.cos(2 * math.pi * i / segments),
             cy + radius * math.sin(2 * math.pi * i / segments)) for i in range(segments)]
    return extrude_z(ring, z0, z1, slot)


def headlamp_parts(side, origin=(0.0, 0.0, 0.0)):
    """Wrapped diffuser and edge strip of one headlamp in car space, minus origin.
    side=+1 is the left (+Y) lamp, -1 the right one."""
    ox, oy, oz = origin

    def part(plan, zs):
        ring = [(x - ox, side * y - oy) for x, y in plan]
        return extrude_z(ring, zs[0] - oz, zs[1] - oz)

    return part(DIFFUSER_PLAN, DIFFUSER_Z), part(STRIP_PLAN, STRIP_Z)


def uv_sphere(radius, centre, rings=10, segments=16, slot=0):
    cx, cy, cz = centre
    verts = [(cx, cy, cz + radius)]
    for i in range(1, rings):
        phi = math.pi * i / rings
        for j in range(segments):
            th = 2 * math.pi * j / segments
            verts.append((cx + radius * math.sin(phi) * math.cos(th),
                          cy + radius * math.sin(phi) * math.sin(th), cz + radius * math.cos(phi)))
    verts.append((cx, cy, cz - radius))
    bottom = len(verts) - 1

    def ring(i, j):
        return 1 + (i - 1) * segments + j % segments

    faces = [(0, ring(1, j), ring(1, j + 1)) for j in range(segments)]
    for i in range(1, rings - 1):
        faces += [(ring(i, j), ring(i + 1, j), ring(i + 1, j + 1), ring(i, j + 1)) for j in range(segments)]
    faces += [(bottom, ring(rings - 1, j + 1), ring(rings - 1, j)) for j in range(segments)]
    return verts, faces, [slot] * len(faces)


def wheel(radius=WHEEL_RADIUS, hub=0.20, half_width=WHEEL_HALF_WIDTH, segments=20):
    """Tyre (slot 0) with flat hubs (slot 1), axle along Y, centred on the origin."""
    outer = [(radius * math.cos(2 * math.pi * i / segments), radius * math.sin(2 * math.pi * i / segments))
             for i in range(segments)]
    inner = [(hub / radius * x, hub / radius * z) for x, z in outer]
    n = segments
    verts = [(x, half_width, z) for x, z in outer] + [(x, -half_width, z) for x, z in outer]
    verts += [(x, half_width, z) for x, z in inner] + [(x, -half_width, z) for x, z in inner]
    lo, li, ro, ri = 0, 2 * n, n, 3 * n  # left outer, left inner, right outer, right inner
    faces, slots = [], []
    for i in range(n):
        j = (i + 1) % n
        faces.append((lo + i, lo + j, ro + j, ro + i)); slots.append(0)       # tread
        faces.append((lo + j, lo + i, li + i, li + j)); slots.append(0)       # left sidewall
        faces.append((ro + i, ro + j, ri + j, ri + i)); slots.append(0)       # right sidewall
    faces.append(tuple(li + i for i in reversed(range(n)))); slots.append(1)
    faces.append(tuple(ri + i for i in range(n))); slots.append(1)
    return verts, faces, slots


def slab(x0, x1, ys, z0, z1, top_slots, side_slot=0):
    """Closed slab over x0..x1, z0..z1 whose top is split at the ascending y breaks."""
    n = len(ys)
    verts = [(x, y, z) for x in (x0, x1) for y in ys for z in (z0, z1)]

    def v(xi, k, zi):
        return xi * 2 * n + 2 * k + zi

    faces, slots = [], []
    for k in range(n - 1):
        faces.append((v(0, k, 1), v(1, k, 1), v(1, k + 1, 1), v(0, k + 1, 1))); slots.append(top_slots[k])
        faces.append((v(0, k, 0), v(0, k + 1, 0), v(1, k + 1, 0), v(1, k, 0))); slots.append(side_slot)
    faces.append((v(0, 0, 0), v(1, 0, 0), v(1, 0, 1), v(0, 0, 1))); slots.append(side_slot)
    faces.append((v(0, n - 1, 0), v(0, n - 1, 1), v(1, n - 1, 1), v(1, n - 1, 0))); slots.append(side_slot)
    ccw_yz = [v(0, k, 0) for k in range(n)] + [v(0, k, 1) for k in reversed(range(n))]
    faces.append(tuple(reversed(ccw_yz))); slots.append(side_slot)
    faces.append(tuple(i + 2 * n for i in ccw_yz)); slots.append(side_slot)
    return verts, faces, slots


def quad_xy(x0, x1, y0, y1, z, slot=0):
    """Single upward-facing quad (open surface)."""
    return [(x0, y0, z), (x1, y0, z), (x1, y1, z), (x0, y1, z)], [(0, 1, 2, 3)], [slot]


def merge(*parts):
    verts, faces, slots = [], [], []
    for pv, pf, ps in parts:
        base = len(verts)
        verts += pv
        faces += [tuple(base + i for i in f) for f in pf]
        slots += ps
    return verts, faces, slots


def side_faces(geometry, axis):
    """Smooth-shading flags: quads whose normal is perpendicular to the axis (cylinder sides).
    Caps, hubs and sidewalls stay flat, so smooth sides do not bend their normals."""
    verts, faces, _ = geometry
    flags = []
    for face in faces:
        n = [0.0, 0.0, 0.0]
        for i, j in zip(face, face[1:] + face[:1]):
            (x1, y1, z1), (x2, y2, z2) = verts[i], verts[j]
            n[0] += (y1 - y2) * (z1 + z2)
            n[1] += (z1 - z2) * (x1 + x2)
            n[2] += (x1 - x2) * (y1 + y2)
        length = math.sqrt(sum(c * c for c in n)) or 1.0
        flags.append(len(face) == 4 and abs(n[axis]) / length < 0.5)
    return flags


def pivoted(geometry):
    """Geometry relative to the centre of its footprint at its lowest point, plus that pivot,
    so static street objects keep their origin on the street rather than at the glass."""
    verts, faces, slots = geometry
    xs, ys, zs = zip(*verts)
    pivot = ((min(xs) + max(xs)) / 2, (min(ys) + max(ys)) / 2, min(zs))
    local = [(x - pivot[0], y - pivot[1], z - pivot[2]) for x, y, z in verts]
    return (local, faces, slots), pivot


def car_body():
    """Body (slot 0 paint) and a narrower cabin with glass sides and screens (slot 1)."""
    body = prism_y(BODY_PROFILE, BODY_HALF_WIDTH)
    glass = {i: 1 for i in CABIN_GLASS_EDGES}
    cabin = prism_y(CABIN_PROFILE, CABIN_HALF_WIDTH, side_slot=1, strip_slots=glass)
    return merge(body, cabin)


def road_surface(p):
    """Asphalt (slot 0) and markings (slot 1) 5 mm above it: open surfaces facing up."""
    x0, x1 = p["street_x"]
    y_lo, y_hi = p["road_y"]
    z = p["road_z"]
    parts = [quad_xy(x0, x1, y_lo, y_hi, z)]
    mid = (y_lo + y_hi) / 2
    for y in (mid - 0.10, mid + 0.10):  # double centre line
        parts.append(quad_xy(x0, x1, y - 0.06, y + 0.06, z + 0.005, 1))
    lane = (y_hi - y_lo) / 4
    for y in (y_lo + lane, y_hi - lane):  # dashed lane lines, 3 m dash and 6 m gap
        x = x0
        while x + 3.0 <= x1:
            parts.append(quad_xy(x, x + 3.0, y - 0.06, y + 0.06, z + 0.005, 1))
            x += 9.0
    return merge(*parts)


def lantern_parts(p):
    """Merged poles, globes and caps of all lanterns, plus the light centres."""
    h = p["lamp_height"]
    poles, globes, caps, centres = [], [], [], []
    for x, y, z in lamp_sites(p):
        poles.append(cylinder_z(0.055, z, z + h, 12, (x, y)))
        globes.append(uv_sphere(GLOBE_RADIUS, (x, y, z + h + GLOBE_RADIUS)))
        caps.append(cylinder_z(0.20, z + h + 0.30, z + h + 0.36, 16, (x, y)))
        centres.append((x, y, z + h + GLOBE_RADIUS))
    return merge(*poles), merge(*globes), merge(*caps), centres


# --------------------------------------------------------------------------- Blender

def _new_material(bpy, name):
    mat = bpy.data.materials.new(name)
    if getattr(mat, "node_tree", None) is None:  # 4.x needs use_nodes, 5.x always has a tree
        mat.use_nodes = True
    tree = mat.node_tree
    for node in list(tree.nodes):
        tree.nodes.remove(node)
    return mat, tree


def _set_input(node, names, value):
    for name in names:
        socket = node.inputs.get(name)
        if socket is not None:
            socket.default_value = value
            return True
    return False


def _principled(bpy, name, rgb, roughness, metallic=0.0, coat=0.0):
    mat, tree = _new_material(bpy, name)
    out = tree.nodes.new("ShaderNodeOutputMaterial")
    bsdf = tree.nodes.new("ShaderNodeBsdfPrincipled")
    bsdf.inputs["Base Color"].default_value = (*rgb, 1.0)
    bsdf.inputs["Roughness"].default_value = roughness
    bsdf.inputs["Metallic"].default_value = metallic
    if coat:
        _set_input(bsdf, ("Coat Weight", "Clearcoat"), coat)
        _set_input(bsdf, ("Coat Roughness", "Clearcoat Roughness"), 0.04)
    tree.links.new(bsdf.outputs["BSDF"], out.inputs["Surface"])
    mat.diffuse_color = (*rgb, 1.0)
    return mat, tree, bsdf


def _emission(bpy, name, rgb, strength):
    mat, tree = _new_material(bpy, name)
    out = tree.nodes.new("ShaderNodeOutputMaterial")
    emit = tree.nodes.new("ShaderNodeEmission")
    emit.inputs["Color"].default_value = (*rgb, 1.0)
    emit.inputs["Strength"].default_value = strength
    tree.links.new(emit.outputs["Emission"], out.inputs["Surface"])
    mat.diffuse_color = (*rgb, 1.0)
    return mat


def _math(tree, operation, a, b=None, c=None, clamp=False):
    """Math node output; numbers become socket defaults, sockets are linked."""
    node = tree.nodes.new("ShaderNodeMath")
    node.operation = operation
    node.use_clamp = clamp
    for socket, value in zip(node.inputs, (a, b, c)):
        if isinstance(value, (int, float)):
            socket.default_value = float(value)
        elif value is not None:
            tree.links.new(value, socket)
    return node.outputs[0]


def _fall(tree, fac):
    """1 where fac <= 0, easing to 0 where fac >= 1 (EASE colour ramp, smoothstep)."""
    node = tree.nodes.new("ShaderNodeValToRGB")
    node.color_ramp.interpolation = "EASE"
    first, last = node.color_ramp.elements
    first.position, first.color = 0.0, (1.0, 1.0, 1.0, 1.0)
    last.position, last.color = 1.0, (0.0, 0.0, 0.0, 1.0)
    tree.links.new(fac, node.inputs["Fac"])
    return node.outputs["Color"]


def _noise(tree, vector, scale, detail, label):
    node = tree.nodes.new("ShaderNodeTexNoise")
    node.label = label
    node.inputs["Scale"].default_value = scale
    node.inputs["Detail"].default_value = detail
    tree.links.new(vector, node.inputs["Vector"])
    return node.outputs["Fac"]


def _asphalt(bpy, p):
    """Wet carriageway: road_fields() as nodes. World position, so the pattern is fixed in
    metres whatever the pivot: the water film's roughness gradient and slow drift, darker
    slightly glossier ruts, ragged slush at the curbs, dry spots, and aggregate bump that a
    grazing beam picks out, a little stronger on the dry spots."""
    r = ROAD
    k, a = r["roughness"], r["albedo"]
    road_lo, road_hi = p["road_y"]
    lane = (road_hi - road_lo) / 4
    mat, tree, bsdf = _principled(bpy, PREFIX + "asphalt", (a["film"],) * 3, k["near"])
    _set_input(bsdf, ("IOR",), r["ior"])
    geo = tree.nodes.new("ShaderNodeNewGeometry")
    xyz = tree.nodes.new("ShaderNodeSeparateXYZ")
    tree.links.new(geo.outputs["Position"], xyz.inputs["Vector"])
    edge = _noise(tree, geo.outputs["Position"], r["edge_scale"], 2.0, "04 edge noise")
    grain = _noise(tree, geo.outputs["Position"], r["grain_scale"], 6.0, "04 grain noise")
    x, y = xyz.outputs["X"], xyz.outputs["Y"]
    from_lo = _math(tree, "SUBTRACT", y, road_lo)
    centre = _math(tree, "SUBTRACT", _math(tree, "MODULO", from_lo, lane), lane / 2)
    d = _math(tree, "ABSOLUTE", _math(tree, "SUBTRACT", _math(tree, "ABSOLUTE", centre), WHEEL_LOCAL[0][1]))
    d = _math(tree, "ADD", d, _math(tree, "MULTIPLY_ADD", edge, r["rut_wobble"], -r["rut_wobble"] / 2))
    span = r["rut_edge"] - r["rut_core"]
    wet = _fall(tree, _math(tree, "MULTIPLY_ADD", d, 1.0 / span, -r["rut_core"] / span))
    curb = _math(tree, "MINIMUM", from_lo, _math(tree, "SUBTRACT", road_hi, y))
    margin = _math(tree, "MULTIPLY_ADD", edge, r["snow_jitter"], r["snow_margin"] - r["snow_jitter"] / 2)
    snow = _fall(tree, _math(tree, "MULTIPLY_ADD", _math(tree, "SUBTRACT", curb, margin),
                             1.0 / (2 * r["snow_soft"]), 0.5))
    far_y, near_y = r["film_y"]
    inv = 1.0 / (near_y - far_y)
    film = _fall(tree, _math(tree, "MULTIPLY_ADD", y, inv, -far_y * inv))
    base = _math(tree, "MULTIPLY_ADD", film, k["far"] - k["near"], k["near"])
    base = _math(tree, "MULTIPLY_ADD", edge, r["uneven"], _math(tree, "ADD", base, -r["uneven"] / 2))
    rut = _math(tree, "MAXIMUM", _math(tree, "SUBTRACT", base, k["rut_drop"]), k["rut_min"])
    fine, coarse = r["dry_jitter"]
    jit = _math(tree, "MULTIPLY_ADD", grain, fine, _math(tree, "MULTIPLY_ADD", edge, coarse, -(fine + coarse) / 2))
    s = 1.0 / (2 * r["dry_soft"])
    dry = None
    for sx, sy, ax, ay in r["dry_spots"]:
        dx = _math(tree, "MULTIPLY", _math(tree, "SUBTRACT", x, sx), 1.0 / ax)
        dy = _math(tree, "MULTIPLY", _math(tree, "SUBTRACT", y, sy), 1.0 / ay)
        q = _math(tree, "SQRT", _math(tree, "ADD", _math(tree, "MULTIPLY", dx, dx), _math(tree, "MULTIPLY", dy, dy)))
        spot = _fall(tree, _math(tree, "MULTIPLY_ADD", _math(tree, "ADD", q, jit), s, 0.5 - s))
        dry = spot if dry is None else _math(tree, "MAXIMUM", dry, spot)

    def layered(c, film_value, rut_value, clamp):
        if isinstance(film_value, float):
            v = _math(tree, "MULTIPLY_ADD", wet, rut_value - film_value, film_value)
        else:
            v = _math(tree, "MULTIPLY_ADD", wet, _math(tree, "SUBTRACT", rut_value, film_value), film_value)
        v = _math(tree, "MULTIPLY_ADD", snow, _math(tree, "SUBTRACT", c["snow"], v), v)
        v = _math(tree, "MULTIPLY_ADD", dry, _math(tree, "SUBTRACT", c["dry"], v), v)
        return _math(tree, "ADD", _math(tree, "MULTIPLY_ADD", grain, c["grain"], v), -c["grain"] / 2, clamp=clamp)

    tree.links.new(layered(a, a["film"], a["rut"], False), bsdf.inputs["Base Color"])
    tree.links.new(layered(k, base, rut, True), bsdf.inputs["Roughness"])
    bump = tree.nodes.new("ShaderNodeBump")
    tree.links.new(_math(tree, "MULTIPLY_ADD", dry, r["bump_dry"] - r["bump"], r["bump"]), bump.inputs["Strength"])
    bump.inputs["Distance"].default_value = 0.004
    tree.links.new(grain, bump.inputs["Height"])
    tree.links.new(bump.outputs["Normal"], bsdf.inputs["Normal"])
    return mat


def _materials(bpy, p, library):
    mats = {}
    if p["headlamp_style"] == "wrap":
        mats["strip"] = _emission(bpy, PREFIX + "headlamp_strip", kelvin_rgb(p["headlamp_kelvin"]),
                                  p["strip_radiance"])
    return mats | {
        "asphalt": _asphalt(bpy, p),
        "marking": _principled(bpy, PREFIX + "marking", (0.55, 0.55, 0.52), 0.6)[0],
        "snow": _principled(bpy, PREFIX + "snow", (0.62, 0.65, 0.70), 0.85)[0],
        "paint": _principled(bpy, PREFIX + "car_paint", (0.025, 0.03, 0.038), 0.32, 0.5, 1.0)[0],
        "tyre": _principled(bpy, PREFIX + "tyre", (0.018, 0.018, 0.018), 0.85)[0],
        "headlamp": _emission(bpy, PREFIX + "headlamp", kelvin_rgb(p["headlamp_kelvin"]), p["headlamp_radiance"]),
        "taillamp": _emission(bpy, PREFIX + "taillamp", (1.0, 0.03, 0.02), p["tail_radiance"]),
        "globe": _emission(bpy, PREFIX + "lamp_globe", kelvin_rgb(p["lamp_kelvin"]), p["lamp_globe_radiance"]),
        "concrete": library["concrete"],
        "aluminum": library["aluminum"],
        "glass": library["glass"],
    }


def _mesh(bpy, name, geometry, materials, smooth=None):
    """smooth: optional per-face flags; faces are flat-shaded otherwise."""
    verts, faces, slots = geometry
    mesh = bpy.data.meshes.new(name)
    mesh.from_pydata(verts, [], faces)
    mesh.polygons.foreach_set("material_index", slots)
    if smooth is not None and any(smooth):
        try:
            mesh.polygons.foreach_set("use_smooth", list(smooth))
        except (AttributeError, TypeError, RuntimeError):
            pass  # shading only; geometry and materials are already complete
    for mat in materials:
        mesh.materials.append(mat)
    mesh.update()
    return mesh


def _object(ctx, name, data, location=(0.0, 0.0, 0.0), rotation=(0.0, 0.0, 0.0), parent=None):
    obj = ctx["bpy"].data.objects.new(name, data)
    ctx["collection"].objects.link(obj)
    obj.location = location
    obj.rotation_euler = rotation
    if parent is not None:
        obj.parent = parent
    return obj


def _light(bpy, name, kind, energy, rgb, radius, size=None, blend=None):
    light = bpy.data.lights.new(name, type=kind)
    light.energy = energy
    light.color = rgb
    light.shadow_soft_size = radius
    if kind == "SPOT":
        light.spot_size = size
        light.spot_blend = blend
    return light


def _fcurves(idblock):
    """F-curves of the assigned action: channelbag of the slot in 4.4+/5.x, else legacy."""
    anim = idblock.animation_data
    if anim is None or anim.action is None:
        return []
    slot = getattr(anim, "action_slot", None)
    if slot is not None:
        try:
            from bpy_extras import anim_utils
        except ImportError:
            anim_utils = None
        getter = getattr(anim_utils, "action_get_channelbag_for_slot", None)
        bag = getter(anim.action, slot) if getter else None
        if bag is not None:
            return list(bag.fcurves)
    legacy = getattr(anim.action, "fcurves", None)
    return list(legacy) if legacy is not None else []


def _key_linear(obj, data_path, keys, index=-1):
    """Key (frame, value) pairs, then make every curve linear with linear extrapolation,
    so any frame, forward, backward or between samples, evaluates the same straight line."""
    for frame, value in keys:
        if index < 0:
            setattr(obj, data_path, value)
        else:
            getattr(obj, data_path)[index] = value
        obj.keyframe_insert(data_path=data_path, index=index, frame=frame)
    curves = _fcurves(obj)
    if not curves:
        raise RuntimeError(f"{obj.name}: keyed curves not found, motion would not be linear")
    for curve in curves:
        for point in curve.keyframe_points:
            point.interpolation = "LINEAR"
        curve.extrapolation = "LINEAR"
        curve.update()


def _static(ctx, name, geometry, materials, smooth=None):
    local, pivot = pivoted(geometry)
    return _object(ctx, name, _mesh(ctx["bpy"], name, local, materials, smooth), pivot)


def _build_ground(ctx, p, mats):
    x0, x1 = p["street_x"]
    road_lo, road_hi = p["road_y"]
    lo, hi = DOMAIN_Y
    z0, z1 = p["road_z"], p["road_z"] + p["curb"]
    _static(ctx, PREFIX + "road", road_surface(p), [mats["asphalt"], mats["marking"]])
    _static(ctx, PREFIX + "walk_near", slab(x0, x1, [road_hi, hi], z0, z1, [0]), [mats["concrete"]])
    far = slab(x0, x1, [lo, p["walk_far_y"], road_lo], z0, z1, [1, 0])
    _static(ctx, PREFIX + "walk_far", far, [mats["concrete"], mats["snow"]])


def _build_lanterns(ctx, p, mats):
    bpy = ctx["bpy"]
    poles, globes, caps, centres = lantern_parts(p)
    _static(ctx, PREFIX + "lamp_poles", poles, [mats["aluminum"]], side_faces(poles, 2))
    globe = _static(ctx, PREFIX + "lamp_globes", globes, [mats["globe"]], [True] * len(globes[1]))
    globe.visible_shadow = False  # diffuser glows but lets the light inside it pass
    _static(ctx, PREFIX + "lamp_caps", caps, [mats["aluminum"]], side_faces(caps, 2))
    light = _light(bpy, PREFIX + "lamp_light", "POINT", p["lamp_power_w"], kelvin_rgb(p["lamp_kelvin"]),
                   LIGHT_RADIUS_LAMP)
    for i, centre in enumerate(centres):
        _object(ctx, f"{PREFIX}lamp_light_{i:02d}", light, centre)


def _car_materials(bpy, p, library):
    """The car's own materials for a district route (round 5); the old film keeps _materials()."""
    mats = {}
    if p["headlamp_style"] == "wrap":
        mats["strip"] = _emission(bpy, PREFIX + "headlamp_strip", kelvin_rgb(p["headlamp_kelvin"]),
                                  p["strip_radiance"])
    return mats | {
        "paint": _principled(bpy, PREFIX + "car_paint", (0.025, 0.03, 0.038), 0.32, 0.5, 1.0)[0],
        "tyre": _principled(bpy, PREFIX + "tyre", (0.018, 0.018, 0.018), 0.85)[0],
        "headlamp": _emission(bpy, PREFIX + "headlamp", kelvin_rgb(p["headlamp_kelvin"]), p["headlamp_radiance"]),
        "taillamp": _emission(bpy, PREFIX + "taillamp", (1.0, 0.03, 0.02), p["tail_radiance"]),
        "aluminum": library["aluminum"],
        "glass": library["glass"],
    }


def _build_car(ctx, p, mats, keys=None):
    """The one car. Without keys it drives the old film's straight line (two linear keys on the
    root and on each wheel). keys (round 5, district route) holds per-frame (frame, value) lists
    for "location", "rotation_euler" and every wheel tag, plus custom "props" for the root."""
    bpy, spec = ctx["bpy"], ctx["spec"]
    first, last = 1, spec["frames"]
    if keys is None:
        root = _object(ctx, PREFIX + "car", None, car_origin(first, p, spec), (0.0, 0.0, car_heading(p)))
    else:
        root = _object(ctx, PREFIX + "car", None, keys["location"][0][1], keys["rotation_euler"][0][1])
    root.empty_display_type = "ARROWS"
    root.empty_display_size = 1.0
    root[PREFIX + "speed_kmh"] = float(p["speed_kmh"])
    if keys is None:
        root[PREFIX + "road_z"] = float(p["road_z"])
        _key_linear(root, "location", [(f, car_origin(f, p, spec)) for f in (first, last)])
    else:
        for key, value in keys["props"].items():
            root[PREFIX + key] = value
        _key_linear(root, "location", keys["location"])
        _key_linear(root, "rotation_euler", keys["rotation_euler"])

    _object(ctx, PREFIX + "car_body", _mesh(bpy, PREFIX + "car_body", car_body(), [mats["paint"], mats["glass"]]),
            parent=root)
    rim = wheel()
    tyre = _mesh(bpy, PREFIX + "wheel", rim, [mats["tyre"], mats["aluminum"]], side_faces(rim, 1))
    for tag, loc in zip(WHEEL_NAMES, WHEEL_LOCAL):
        w = _object(ctx, f"{PREFIX}wheel_{tag}", tyre, loc, parent=root)
        turns = [(f, wheel_angle(f, p, spec)) for f in (first, last)] if keys is None else keys[tag]
        _key_linear(w, "rotation_euler", turns, index=1)

    wrap = p["headlamp_style"] == "wrap"
    lens = None if wrap else _mesh(bpy, PREFIX + "headlamp", box((0.0, 0.0, 0.0), HEADLAMP_HALF), [mats["headlamp"]])
    tail = _mesh(bpy, PREFIX + "taillamp", box((0.0, 0.0, 0.0), TAILLAMP_HALF), [mats["taillamp"]])
    beam = _light(bpy, PREFIX + "headlight_beam", "SPOT", p["beam_power_w"], kelvin_rgb(p["headlamp_kelvin"]),
                  LIGHT_RADIUS_BEAM, math.radians(p["beam_size_deg"]), p["beam_blend"])
    aim = (0.0, -math.pi / 2 + math.radians(p["beam_tilt_deg"]), 0.0)  # spot -Z turned to +X, tilted down
    for sign, side, lens_loc, tail_loc, beam_loc in zip((1, -1), "LR", headlamp_local(p), TAILLAMP_LOCAL,
                                                        BEAM_LOCAL):
        if wrap:  # direct glint, thin edge strip: two emitters, each with its own strength
            diffuser, strip = headlamp_parts(sign, lens_loc)
            name = f"{PREFIX}headlamp_{side}"
            _object(ctx, name, _mesh(bpy, name, diffuser, [mats["headlamp"]]), lens_loc, parent=root)
            name = f"{PREFIX}headlamp_strip_{side}"
            _object(ctx, name, _mesh(bpy, name, strip, [mats["strip"]]), lens_loc, parent=root)
        else:
            _object(ctx, f"{PREFIX}headlamp_{side}", lens, lens_loc, parent=root)
        _object(ctx, f"{PREFIX}taillamp_{side}", tail, tail_loc, parent=root)
        _object(ctx, f"{PREFIX}headlight_beam_{side}", beam, beam_loc, aim, parent=root)
    return root


def _roads():
    """roads.py of this unit (round 5), loaded by file path like the unit itself."""
    import importlib.util
    from pathlib import Path
    loader = importlib.util.spec_from_file_location("unit04_roads", Path(__file__).with_name("roads.py"))
    module = importlib.util.module_from_spec(loader)
    loader.loader.exec_module(module)
    return module


def build(ctx, overrides=None):
    """Street, lanterns and the keyed car. Identical in every stage by construction.

    With ctx["district"] (round 5, city shots) the room street is not built: the district roads
    come from roads.build_roads() in the district's own x-east, y-north system, for the widths in
    the optional ctx["road_widths"]. A car is added only along an explicit ctx["car_route"]; there
    is no random traffic. Without a district nothing changes."""
    spec = ctx["spec"]
    if ctx["stage"] not in spec["panes"]["states"]:
        raise ValueError(f"unknown stage {ctx['stage']!r}")
    if ctx.get("district") is not None:
        return _roads().build_roads(ctx, ctx["district"], ctx.get("road_widths"), ctx.get("car_route"), overrides)
    p = settings(overrides, spec)
    render = ctx["scene"].render
    scene_fps = render.fps / render.fps_base
    if abs(scene_fps - spec["fps"]) > 1e-6:
        print(f"04-street: scene runs at {scene_fps:g} fps, drive stays keyed on contract frames "
              f"at {spec['fps']} fps")
    mats = _materials(ctx["bpy"], p, ctx["materials"])
    _build_ground(ctx, p, mats)
    _build_lanterns(ctx, p, mats)
    _build_car(ctx, p, mats)
