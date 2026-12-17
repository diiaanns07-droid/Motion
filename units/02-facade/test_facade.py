"""Offline tests for unit 02. Run: python units/02-facade/test_facade.py

Closed solids (section mode, 8 | 16 | 8 mm panes) and the open optical planes
of the rendering mode are tested separately. The camera tests check the
rounded mask edge at 960 and 1920 px in all 288 frames, cast control rays
through every open bay, measure the cap edge, groove and gasket in pixels and
compare the satin edge with the flat chamfer it replaced. Round 3 adds the
car highlight on the cap edge against the round 2 edge, the close-up camera
through both optical planes with clip_start 0.012 in both directions, and the
facade seen from the room in the mirror ball. Round 4 replaces the R6 round of
the cap corner by one flat 45 degree facet and compares both in the same frames,
camera, roughness and sampling: what every visible strip mirrors in 76-86,
139-150 and 202-213, the facet width, raking and frontal light, the outline
and mask boundaries, the close-up 340-345 and the ball at 432. These are
measurements of the geometry and the contract camera, not a render.
"""
import ast
import bisect
import copy
import itertools
import math
import random
import sys
import unittest
from collections import Counter
from pathlib import Path

sys.dont_write_bytecode = True
sys.path.insert(0, str(Path(__file__).resolve().parent))
import qa  # noqa: E402
from contract import screen_x, spans  # noqa: E402

SPEC = qa.SPEC
EDGES = SPEC["panes"]["edges"]
STATES = SPEC["panes"]["states"]
FRAMES = range(1, SPEC["frames"] + 1)
WIDTHS = (960, 1920)
ASPECT = 16 / 9
CROSSINGS = ((81, 82), (144, 145), (207, 208))
OPAQUE = {"core", "cap", "gasket", "seal"}
BUILD = qa.load_build()
SECTION = BUILD.section(SPEC)
PARTS = BUILD.facade_parts(SPEC)                      # optical planes: what build(ctx) renders
SECTION_PARTS = BUILD.facade_parts(SPEC, "section")   # every part a closed solid
PLANES = [p for p in PARTS if not p["closed"]]
SOLIDS = [qa.Solid(p) for p in PARTS]
SECTION_SOLIDS = [qa.Solid(p) for p in SECTION_PARTS]
Z_SLICE = 1.4321                                      # no vertex at this height
PLAN = qa.Plan(PARTS, Z_SLICE)
STREET = (SPEC.get("continuity") or {}).get("street") or {   # values of main 2d59ba5 for an older spec
    "car_x_frame1": -15.5, "speed_kmh": 20.0, "direction": 1, "lane_y": -24.25, "road_z": -0.45}
METRICS = {}
CORNER = ("edge", "facet")   # cap corner labels: strips of a round ("edge") or one flat facet
BEFORE = "satin"            # round 3 corner, the reference of round 4
R4 = "facet"                # round 4 corner, the reference of round 5 (EdgeBreak)
_DESIGNS = {}


def design(edge):
    """Parts and plan of an edge design at Z_SLICE; the default design is the build itself."""
    if edge == BUILD.EDGE_DEFAULT:
        return PARTS, PLAN
    if edge not in _DESIGNS:
        parts = BUILD.facade_parts(SPEC, edge=edge)
        _DESIGNS[edge] = (parts, qa.Plan(parts, Z_SLICE))
    return _DESIGNS[edge]


def by_role(parts, *roles):
    return [p for p in parts if p["role"] in roles]


def post_parts(parts, i):
    return [p for p in parts if p["object"].startswith("02_post%d_" % i)]


def slice_loop(loop, y):
    """Intervals of a closed 2D loop (u, y) on the line y = const."""
    xs = []
    for (u0, y0), (u1, y1) in zip(loop, loop[1:] + loop[:1]):
        if (y0 - y) * (y1 - y) < 0:
            xs.append(u0 + (y - y0) * (u1 - u0) / (y1 - y0))
    xs.sort()
    return list(zip(xs[::2], xs[1::2]))


def scene_near(solids, x0, x1):
    return qa.Scene([s for s in solids if s.lo[0] <= x1 and s.hi[0] >= x0])


def px_per_metre(width):
    """Pixels per metre on the glass plane at the farthest camera distance."""
    return LENS / (-min(qa.contract.pose(f)[1] for f in FRAMES) * SENSOR) * width


LENS, SENSOR = SPEC["camera"]["lens"], SPEC["camera"]["sensor"]


def car(frame):
    dt = (frame - 1) / SPEC["fps"]
    return (STREET["car_x_frame1"] + STREET["direction"] * STREET["speed_kmh"] * dt / 3.6, STREET["lane_y"])


def label(hits):
    """What a column shows first: a cap element, a gasket, or glass and what lies behind it."""
    _, _, seg = hits[0]
    part, fi = seg[2], seg[3]
    if part["role"] == "cap":
        return "cap " + part["labels"][fi]
    if part["role"] == "glass":
        behind = [h[2][2]["role"] for h in hits if h[2][2]["role"] != "glass"]
        return "glass>" + (behind[0] if behind else "room")
    return part["role"]


def visible(frame, e, plan=PLAN, half=0.1):
    """Visible share of the image width of every element around post e, by side of the axis."""
    x, y, _, _ = qa.contract.pose(frame)
    out = {}
    for x0, x1, hits in plan.intervals((x, y), e - half, e + half, extra=(e,)):
        a, b = max(0.0, qa.screen(frame, x0, 1)), min(1.0, qa.screen(frame, x1, 1))
        if b > a and hits:
            key = ("L" if x1 <= e else "R", label(hits))
            out[key] = out.get(key, 0.0) + b - a
    return out


def opaque_runs(frame, e, plan=PLAN):
    """Extent in xi around the axis where the first hit is opaque, and where the path ends on it."""
    x, y, _, _ = qa.contract.pose(frame)
    iv = plan.intervals((x, y), e - 0.15, e + 0.15, extra=(e,))
    k = next(i for i, (x0, _, _) in enumerate(iv) if x0 == e)
    runs = []
    for test in (lambda h: bool(h) and qa.classify(h)[0] in OPAQUE,
                 lambda h: bool(h) and qa.classify(h)[2] in OPAQUE):
        assert test(iv[k - 1][2]) and test(iv[k][2]), (frame, e)
        lo, hi = k - 1, k
        while lo > 0 and test(iv[lo - 1][2]):
            lo -= 1
        while hi < len(iv) - 1 and test(iv[hi + 1][2]):
            hi += 1
        assert 0 < lo and hi < len(iv) - 1, "opaque run reaches the analysis window"
        runs.append((iv[lo][0], iv[hi][1]))
    return runs


LOBE = math.radians(1.5)   # half-vector tolerance of a 3 degree reflected lobe; GGX at roughness 0.29 ~ 3 deg


def shading_normal(cap, normals, fi, P):
    """Shading normal in plan at point P of side face fi, interpolated between its corners."""
    face = cap["faces"][fi]
    A, B = cap["verts"][face[0]], cap["verts"][face[1]]
    u = math.dist(A[:2], P) / math.dist(A[:2], B[:2])
    na, nb = normals[fi][0], normals[fi][1]
    return qa.unit(((1 - u) * na[0] + u * nb[0], (1 - u) * na[1] + u * nb[1], 0.0))


def mirror_point(frame, cap, normals, fi, cam, target, iv):
    """Where side face fi mirrors `target` into the camera: (tag, side, column at 1920) if that
    point is the first visible surface. Smooth faces are solved exactly, flat ones within LOBE."""
    face = cap["faces"][fi]
    A, B = cap["verts"][face[0]], cap["verts"][face[1]]
    mid = ((A[0] + B[0]) / 2, (A[1] + B[1]) / 2)
    d = qa.unit((mid[0] - cam[0], mid[1] - cam[1], 0.0))
    t = qa.unit((target[0] - mid[0], target[1] - mid[1], 0.0))
    need = qa.unit((t[0] - d[0], t[1] - d[1], 0.0))
    na, nb = normals[fi][0], normals[fi][1]
    if cap["smooth"][fi]:
        def cross(a, b):
            return a[0] * b[1] - a[1] * b[0]
        den = cross(need, na) - cross(need, nb)
        s = cross(need, na) / den if abs(den) > 1e-15 else -1.0
        n = ((1 - s) * na[0] + s * nb[0], (1 - s) * na[1] + s * nb[1])
        if not 0 <= s <= 1 or n[0] * need[0] + n[1] * need[1] <= 0:
            return None
    elif math.acos(max(-1.0, min(1.0, qa.dot(na, need)))) > LOBE:
        return None
    else:
        s = 0.5
    P = (A[0] + s * (B[0] - A[0]), A[1] + s * (B[1] - A[1]))
    xi = cam[0] + (P[0] - cam[0]) * -cam[1] / (P[1] - cam[1])
    if not 0 <= qa.screen(frame, xi, 1) <= 1:
        return None
    hits = next((h for x0, x1, h in iv if x0 <= xi <= x1), None)
    if hits and hits[0][2][2] is cap and hits[0][2][3] == fi:
        return cap["labels"][fi], "L" if P[0] < cap["pivot"][0] else "R", qa.screen(frame, xi, 1920)
    return None


def edge_study(edge):
    """Car glints on the street face of every cap, and the directions its visible corner reflects."""
    parts, plan = design(edge)
    glints, fans, cosines = {}, [], []
    for cap in by_role(parts, "cap"):
        e, normals = cap["pivot"][0], qa.corner_normals(cap)
        for f in FRAMES:
            cam = qa.contract.pose(f)[:2]
            if qa.screen(f, e + 0.06, 1) < 0 or qa.screen(f, e - 0.06, 1) > 1:
                continue
            iv = plan.intervals(cam, e - 0.1, e + 0.1)
            sides = {}
            for x0, x1, hits in iv:
                if hits and 0 <= qa.screen(f, (x0 + x1) / 2, 1) <= 1:
                    _, P, seg = hits[0]
                    if seg[2] is cap and cap["labels"][seg[3]] in CORNER:
                        n = shading_normal(cap, normals, seg[3], P)
                        d = qa.unit((P[0] - cam[0], P[1] - cam[1], 0.0))
                        dn = qa.dot(d, n)
                        r = (d[0] - 2 * dn * n[0], d[1] - 2 * dn * n[1])
                        sides.setdefault(P[0] < e, []).append((math.degrees(math.atan2(r[0], -r[1])), -dn))
            for vals in sides.values():
                fans.append(max(v[0] for v in vals) - min(v[0] for v in vals))
                cosines.append(min(v[1] for v in vals))
            for fi, tag in enumerate(cap["labels"]):
                if tag in CORNER + ("rib", "face"):
                    hit = mirror_point(f, cap, normals, fi, cam, car(f), iv)
                    if hit:
                        glints.setdefault((e, f), set()).add(hit)
    return glints, fans, cosines


GGX_ALPHA = 0.29 ** 2    # aluminium roughness 0.29 in core/proof.py (units mode); GGX alpha = roughness^2
HEADLIGHT = 0.6          # m above the road: the passing car as a point source


def ggx(cos_h):
    """GGX normal distribution relative to its peak."""
    k = cos_h * cos_h * (GGX_ALPHA ** 2 - 1) + 1
    return (GGX_ALPHA ** 2 / k) ** 2


SEEDS = tuple(range(1729, 1735))   # seed 1729 of the brief and five more for a stable statistic


def corner_sampler(parts, plan, frame, e, width, toward=None, shadow=False):
    """(value, first column, last column): value(col) is the highlight, relative to its GGX peak,
    on the corner of the cap around post e at the sub-pixel column col of the image row at camera
    height. toward(p) is the unit vector from p to the light, the passing car's headlights when
    None; with shadow the light must reach p in plan past every other part. Visibility is exact
    (plan analysis), every sample takes the hit of its own ray, shading normals are Blender's
    split normals interpolated across each strip."""
    cap = next(p for p in by_role(parts, "cap") if p["pivot"][0] == e)
    normals = qa.corner_normals(cap)
    x, y, z, shift = qa.contract.pose(frame)
    if toward is None:
        cx, cy = car(frame)
        light = (cx, cy, STREET["road_z"] + HEADLIGHT)

        def toward(p):
            return qa.unit(qa.sub(light, p))
    iv = plan.intervals((x, y), e - 0.1, e + 0.1)
    starts = [a for a, _, _ in iv]

    def value(col):
        xi = x + (col / width - 0.5 + shift) * -y * SENSOR / LENS
        k = bisect.bisect_right(starts, xi) - 1
        if k < 0 or xi > iv[k][1] or not iv[k][2]:
            return 0.0
        seg = iv[k][2][0][2]
        if seg[2] is not cap or cap["labels"][seg[3]] not in CORNER:
            return 0.0
        (ax, ay), (bx, by) = seg[0], seg[1]          # the hit of this sample's own ray, not of the
        dx, dy, ex, ey = xi - x, -y, bx - ax, by - ay   # interval's middle ray
        t = ((ax - x) * ey - (ay - y) * ex) / (dx * ey - dy * ex)
        px, py = x + t * dx, y + t * dy
        n = shading_normal(cap, normals, seg[3], (px, py))
        p = (px, py, z)
        v, l = qa.unit(qa.sub((x, y, z), p)), toward(p)
        if qa.dot(n, v) <= 0:
            return 0.0
        if shadow and (qa.dot(n, l) <= 0 or plan.ray((px, py), qa.unit((l[0], l[1], 0.0)), (cap, seg[3]))):
            return 0.0
        return ggx(max(-1.0, min(1.0, qa.dot(n, qa.unit((v[0] + l[0], v[1] + l[1], v[2] + l[2]))))))
    lo, hi = int(qa.screen(frame, e - 0.06, width)), int(qa.screen(frame, e + 0.06, width)) + 1
    return value, lo, hi


def highlight(parts, plan, frame, e, width, sub=48, spp=8, seeds=SEEDS, toward=None, shadow=False):
    """The highlight on the visible cap corner around post e along the image row at camera
    height, in pixels at peak intensity: (reference from `sub` stratified samples per pixel,
    [estimate from `spp` jittered samples per pixel for each seed]); the pattern of a pixel is
    the same in every frame, as Cycles samples with use_animated_seed off. The light is the
    passing car unless `toward` is given (corner_sampler)."""
    value, lo, hi = corner_sampler(parts, plan, frame, e, width, toward, shadow)
    ref, est = 0.0, [0.0] * len(seeds)
    for c in range(lo, hi + 1):
        ref += sum(value(c + (k + 0.5) / sub) for k in range(sub)) / sub
        for i, seed in enumerate(seeds):
            rng = random.Random(seed * 100003 + c)
            est[i] += sum(value(c + (k + rng.random()) / spp) for k in range(spp)) / spp
    return ref, est


def crossing_windows():
    """(post, frames) around 81-82, 144-145 and 207-208: the post nearest the image centre."""
    for pair in CROSSINGS:
        e = min(EDGES[1:-1], key=lambda x: abs(screen_x(pair[0], x) - 0.5))
        yield e, range(pair[0] - 6, pair[1] + 7)


def flicker(edge, width):
    """Same frames, camera, car and sampling for an edge design: the largest second difference of
    the reference highlight relative to its value (a jump the geometry itself makes), the rms of
    the frame-to-frame change of the 8-sample error (flicker of the estimate) with its 95th
    percentile, the weakest highlight, and the reference at the crossing frames."""
    parts, plan = design(edge)
    floor = 0.1 * width / 960
    jump, steps, low, rows = (0.0, 0), [], math.inf, {}
    for e, frames in crossing_windows():
        energy = {f: highlight(parts, plan, f, e, width) for f in frames}
        ref = {f: energy[f][0] for f in frames}
        for f in frames[1:-1]:
            a, b, c = ref[f - 1], ref[f], ref[f + 1]
            if min(a, b, c) >= floor:
                jump = max(jump, (abs(c - 2 * b + a) / b, f))
        kept = [f for f in frames if ref[f] >= floor]
        low = min([low] + [ref[f] for f in kept])
        for k in range(len(SEEDS)):
            errors = [energy[f][1][k] / ref[f] - 1 for f in kept]
            steps += [abs(b - a) for a, b in zip(errors, errors[1:])]
        rows.update({f: ref[f] for f in frames if f in sum(CROSSINGS, ())})
    steps.sort()
    return jump, math.sqrt(sum(x * x for x in steps) / len(steps)), steps[int(0.95 * len(steps))], low, rows


def first_hits(plan, cam, e):
    """Merged runs (xi0, xi1, role, label, side) of what a camera in plan sees first around post e."""
    runs = []
    for x0, x1, hits in plan.intervals(cam, e - 0.1, e + 0.1):
        if not hits:
            continue
        _, (px, _), seg = hits[0]
        part = seg[2]
        key = (part["role"], part["labels"][seg[3]] if part["labels"] else "", "L" if px < e else "R")
        if runs and runs[-1][2:] == key and abs(runs[-1][1] - x0) < 1e-12:
            runs[-1] = (runs[-1][0], x1) + key
        else:
            runs.append((x0, x1) + key)
    return runs


CLOSED = [s for s in SOLIDS if s.part["closed"]]
CLOSE = range(qa.HOLD, qa.LAST + 1)
CROSS = range(336, 350)
FACADE_Y = (-0.12, 0.2)      # every part of 02 lies within y -0.106..0.140
CORNERS = {"centre": (0.5, 0.5), "top left": (0.0, 0.0), "top right": (1.0, 0.0),
           "bottom left": (0.0, 1.0), "bottom right": (1.0, 1.0)}


def closeup_rays(frame):
    """Rays of the close-up whose direction has a unit component along the axis: centre, the four
    image corners, the ball centre and 8 points of its outline."""
    eye, forward = qa.closeup_camera(frame)[:2]
    rays = {name: qa.closeup_ray(frame, u, v)[1] for name, (u, v) in CORNERS.items()}
    for k, p in enumerate([qa.HERO] + qa.silhouette(eye)):
        d = qa.sub(p, eye)
        depth = qa.dot(forward, d)
        rays["ball" if k == 0 else "ball outline %d" % k] = (d[0] / depth, d[1] / depth, d[2] / depth)
    return eye, rays


def plane_states(eye, d):
    """Depth and state of both glass lines on a camera ray: behind the eye, clipped (closer than
    clip_start) or seen; a seen plane also names the quad it meets."""
    out = []
    for y in SECTION["glass_y"]:
        t = (y - eye[1]) / d[1] if d[1] else -math.inf
        state = "behind" if t <= 0 else "clipped" if t < qa.CLOSEUP_CLIP else "seen"
        quad = None
        if t > 0:
            x, z = eye[0] + t * d[0], eye[2] + t * d[2]
            quad = next((p["name"] for p in PLANES if p["verts"][0][1] == y
                         and p["verts"][0][0] <= x <= p["verts"][1][0] and p["verts"][0][2] <= z <= p["verts"][2][2]),
                        None)
        out.append((y, t, state, quad))
    return out


GROUPS = {"profile": {"core", "cap"}, "gasket/seal": {"gasket", "seal"},
          "frames": {"sill", "sill_cap", "head", "head_cap", "block", "flashing"}}


def solid_gap(p, q, roles=None):
    """Nearest closed part of 02 (of the given roles) to segment pq: (distance, role)."""
    best, role = math.inf, None
    for S in CLOSED:
        if roles and S.role not in roles:
            continue
        g = qa.segment_gap(p, q, S, best)
        if g < best:
            best, role = g, S.role
    return best, role


def zone_segment(eye, d):
    """Part of a camera ray beyond the near clip that lies in the facade zone, or None."""
    t0 = qa.CLOSEUP_CLIP
    ts = sorted((y - eye[1]) / d[1] for y in FACADE_Y) if d[1] else (-math.inf, math.inf)
    a, b = max(t0, ts[0]), ts[1]
    if b <= a:
        return None
    return tuple(eye[i] + a * d[i] for i in range(3)), tuple(eye[i] + b * d[i] for i in range(3))


def through_planes(eye, target, eta, ys):
    """Direction from the eye that reaches `target` when the optical planes ys (those beyond the
    near clip) bend the ray like a refractive shader at a front face (eta = 1 / n, entering):
    a model of the image shift a non-thin glass would add; eta 1 is the thin record for 07.
    Newton's method on the slopes of the first segment."""
    def miss(a, b):
        o, d = eye, qa.unit((a, 1.0, b))
        for y in ys:
            t = (y - o[1]) / d[1]
            o = (o[0] + t * d[0], y, o[2] + t * d[2])
            d = qa.refract(d, (0.0, -1.0, 0.0), eta)
        t = (target[1] - o[1]) / d[1]
        return o[0] + t * d[0] - target[0], o[2] + t * d[2] - target[2]
    a, b = ((target[i] - eye[i]) / (target[1] - eye[1]) for i in (0, 2))
    for _ in range(40):
        fx, fz = miss(a, b)
        if math.hypot(fx, fz) < 1e-13:
            break
        h = 1e-7
        (ax, az), (bx, bz) = miss(a + h, b), miss(a, b + h)
        j11, j21, j12, j22 = (ax - fx) / h, (az - fz) / h, (bx - fx) / h, (bz - fz) / h
        det = j11 * j22 - j12 * j21
        a, b = a - (fx * j22 - fz * j12) / det, b - (j11 * fz - j21 * fx) / det
    return qa.unit((a, 1.0, b))


# Round 4: the cap corner. The R6 round of round 3 (BEFORE) against the flat 45 degree facet that
# replaces it, in the same frames, camera, roughness and sampling.

RAKE = 85.0           # deg from -Y: a light that rakes along the facade, 5 deg in front of its plane
PROBE = (81, 144, 208)


def windows():
    """(post, frames) of the task: 76-86, 139-150 and 202-213 with the post each one crosses."""
    for frames in (range(76, 87), range(139, 151), range(202, 214)):
        mid = frames[len(frames) // 2]
        yield min(EDGES[1:-1], key=lambda x: abs(screen_x(mid, x) - 0.5)), frames


def near_side(frame, e):
    return "L" if qa.contract.pose(frame)[0] < e else "R"


def from_azimuth(deg):
    """toward(p) of a distant horizontal light at deg from -Y (the street), positive toward +X."""
    a = math.radians(deg)
    d = (math.sin(a), -math.cos(a), 0.0)
    return lambda p: d


def mirror_class(plan, P, r, own):
    """What the mirror direction r of a metal strip at P meets first in plan: 'room' through a pane
    at a plate reflectance below 0.3 (the view beside the post), 'pane' at grazing incidence (the
    street mirrored by the next pane), 'facade' (an opaque part of 02) or 'street'."""
    hit = plan.ray(P, r, own)
    if hit is None:
        return "street" if r[1] < 0 else "room"
    if hit[1][2]["role"] == "glass":
        return "room" if qa.plate(abs(r[1]) / math.hypot(r[0], r[1])) < 0.3 else "pane"
    return "facade"


def outline(edge, frame, e, width=960):
    """What every visible element around post e shows at the camera row: {(side, label, class): px}.
    Metal strips by mirror_class of their mirror direction (smooth strips in pieces of 1/20 px),
    gaskets and seals 'black', glass 'through', the mullion core 'core'."""
    parts, plan = design(edge)
    x, y, _, _ = qa.contract.pose(frame)
    axis, normals, out = qa.screen(frame, e, width), {}, {}
    for x0, x1, hits in plan.intervals((x, y), e - 0.1, e + 0.1, extra=(e,)):
        c0, c1 = qa.screen(frame, x0, width), qa.screen(frame, x1, width)
        if not hits or c1 <= 0 or c0 >= width:
            continue
        seg = hits[0][2]
        part, fi = seg[2], seg[3]
        side = "L" if c0 + c1 < 2 * axis else "R"
        if part["role"] != "cap":
            cls = {"glass": "through", "gasket": "black", "seal": "black"}.get(part["role"], part["role"])
            key = (side, label(hits), cls)
            out[key] = out.get(key, 0.0) + c1 - c0
            continue
        if id(part) not in normals:
            normals[id(part)] = qa.corner_normals(part)
        pieces = max(1, math.ceil((c1 - c0) * 20)) if part["smooth"][fi] else 1
        (ax, ay), (bx, by) = seg[0], seg[1]
        for k in range(pieces):
            xi = x0 + (x1 - x0) * (k + 0.5) / pieces
            dx, dy, ex, ey = xi - x, -y, bx - ax, by - ay
            t = ((ax - x) * ey - (ay - y) * ex) / (dx * ey - dy * ex)
            P = (x + t * dx, y + t * dy)
            n = shading_normal(part, normals[id(part)], fi, P)
            d = qa.unit((dx, dy, 0.0))
            dn = qa.dot(d, n)
            r = (d[0] - 2 * dn * n[0], d[1] - 2 * dn * n[1])
            key = (side, "cap " + part["labels"][fi], mirror_class(plan, P, r, (part, fi)))
            out[key] = out.get(key, 0.0) + (c1 - c0) / pieces
    return out


def facet_mirror(frame, e, edge=None, tag="facet"):
    """Per side of the cap at post e (default design unless edge): (mirror direction of the middle of
    the `tag` strip in deg from -Y, what it meets, width across the line of sight in mm) or None when
    the strip faces away."""
    parts, plan = design(edge or BUILD.EDGE_DEFAULT)
    cap = next(p for p in by_role(parts, "cap") if p["pivot"][0] == e)
    x, y, _, _ = qa.contract.pose(frame)
    out = {}
    for fi, label in enumerate(cap["labels"]):
        if label != tag:
            continue
        A, B = (cap["verts"][k] for k in cap["faces"][fi][:2])
        M = ((A[0] + B[0]) / 2, (A[1] + B[1]) / 2)
        n = qa.unit(qa.newell([cap["verts"][k] for k in cap["faces"][fi]]))
        d = qa.unit((M[0] - x, M[1] - y, 0.0))
        dn = qa.dot(d, n)
        side = "L" if M[0] < e else "R"
        if dn >= 0:
            out[side] = None
            continue
        r = (d[0] - 2 * dn * n[0], d[1] - 2 * dn * n[1])
        out[side] = (math.degrees(math.atan2(r[0], -r[1])), mirror_class(plan, M, r, (cap, fi)),
                     abs((B[0] - A[0]) * d[1] - (B[1] - A[1]) * d[0]) * 1000)
    return out


def corner_light(edge, frame, e, toward, width=960, sub=48):
    """Reference profile of a light on the cap corner: (energy in px at peak intensity, width in px
    over half of its own maximum, maximum relative to the GGX peak)."""
    parts, plan = design(edge)
    value, lo, hi = corner_sampler(parts, plan, frame, e, width, toward, shadow=True)
    vals = [value(c + (k + 0.5) / sub) for c in range(lo, hi + 1) for k in range(sub)]
    top = max(vals)
    return sum(vals) / sub, (sum(1 for v in vals if v >= top / 2) / sub if top > 0 else 0.0), top


def rake_flicker(edge, width=960):
    """Raking light from the side the window starts on, fixed per window; 8 jittered samples per
    pixel, seeds 1729-1734, fixed pattern: rms and 95th percentile of the frame-to-frame change of
    the error relative to the reference, frames with less than 0.1 px of highlight left out."""
    parts, plan = design(edge)
    steps = []
    for e, frames in windows():
        toward = from_azimuth(math.copysign(RAKE, qa.contract.pose(frames[0])[0] - e))
        energy = {f: highlight(parts, plan, f, e, width, toward=toward, shadow=True) for f in frames}
        kept = [f for f in frames if energy[f][0] >= 0.1 * width / 960]
        for k in range(len(SEEDS)):
            errors = [energy[f][1][k] / energy[f][0] - 1 for f in kept]
            steps += [abs(b - a) for a, b in zip(errors, errors[1:])]
    steps.sort()
    return math.sqrt(sum(x * x for x in steps) / len(steps)), steps[int(0.95 * len(steps))]


def point_gap(p, S, best=math.inf):
    """Distance from point p to a solid, or `best` if that is smaller."""
    box = math.sqrt(sum(max(S.lo[i] - p[i], p[i] - S.hi[i], 0.0) ** 2 for i in range(3)))
    if box >= best:
        return best
    for a, e1, e2, _ in S.tris:
        b, c = (a[0] + e1[0], a[1] + e1[1], a[2] + e1[2]), (a[0] + e2[0], a[1] + e2[1], a[2] + e2[2])
        best = min(best, qa._point_tri(p, a, b, c))
    return best


def ball_view(f, scene, step=3):
    """Every `step`-th pixel at 960 of the mirror ball whose mirror ray comes back to the glazed
    area of the facade: (ball samples, [(pixel, end)]), end 'street' through both planes of a bay
    or the role of the part of 02 it meets (the method of test_ball_reflection_from_the_room)."""
    x0, x1 = EDGES[0], EDGES[-1]
    z0, z1 = SECTION["glass_bottom"], SECTION["mirror"] - SECTION["glass_bottom"]
    cu, cv, depth = qa.closeup_project(f, qa.HERO)
    lens = qa.closeup_camera(f)[3]
    r_px = 960 * lens / SENSOR * qa.HERO_R / math.sqrt(depth * depth - qa.HERO_R ** 2) + 2
    total, out = 0, []
    for i in range(int(cu * 960 - r_px), int(cu * 960 + r_px) + 1, step):
        for j in range(int(cv * 540 - r_px), int(cv * 540 + r_px) + 1, step):
            ray = qa.mirror_ray(f, (i + 0.5) / 960, (j + 0.5) / 540)
            if ray is None:
                continue
            total += 1
            p, r = ray
            if r[1] >= 0:
                continue
            t = -p[1] / r[1]
            x, z = p[0] + t * r[0], p[2] + t * r[2]
            if x0 <= x <= x1 and z0 <= z <= z1:
                end = scene.trace(p, r)[0]
                out.append(((i + 0.5, j + 0.5), "street" if end == "miss" else end))
    return total, out


class ClosedParts(unittest.TestCase):
    """Section mode: every part, the 8 | 16 | 8 mm panes included, is a closed solid."""

    def test_posts_on_axes(self):
        widths = []
        for i, e in enumerate(EDGES):
            parts = post_parts(SECTION_PARTS, i)
            self.assertEqual(sorted(p["role"] for p in parts), ["cap", "core"] + ["gasket"] * 4)
            for p in parts:
                self.assertEqual(p["pivot"], (e, 0.0, 0.0))
                if p["role"] != "gasket":
                    xs = [v[0] for v in p["verts"]]
                    self.assertAlmostEqual((min(xs) + max(xs)) / 2, e, delta=1e-12)
            xs = [v[0] for p in parts for v in p["verts"]]
            self.assertAlmostEqual(min(xs) + max(xs), 2 * e, delta=1e-12)
            core = next(p for p in parts if p["role"] == "core")
            zs = [v[2] for v in core["verts"]]
            self.assertLess(min(zs), SECTION["floor"])
            self.assertGreater(max(zs), SECTION["soffit"])
            cap = next(p for p in parts if p["role"] == "cap")
            widths.append(max(v[0] for v in cap["verts"]) - min(v[0] for v in cap["verts"]))
        self.assertTrue(all(abs(w - SPEC["panes"]["post_width"]) < 1e-12 for w in widths))
        cut = slice_loop(BUILD.mullion_profile(SECTION), 0.0)
        self.assertEqual(len(cut), 1)
        self.assertAlmostEqual(cut[0][0], -0.0325, delta=1e-12)
        self.assertAlmostEqual(cut[0][1], 0.0325, delta=1e-12)
        METRICS["core at y=0"] = "%.1f mm" % ((cut[0][1] - cut[0][0]) * 1000)
        METRICS["post outline"] = "cap %.1f mm, gasket lips to %.1f mm" % (
            widths[0] * 1000, 2 * SECTION["lip_end"] * 1000)

    def test_panes_8_16_8_around_glass_y(self):
        glass = by_role(SECTION_PARTS, "glass")
        self.assertEqual(len(glass), 2 * (len(EDGES) - 1))
        for i, (a, b) in enumerate(zip(EDGES, EDGES[1:])):
            pair = sorted((p for p in glass if p["object"].startswith("02_bay%d_" % i)),
                          key=lambda p: p["verts"][0][1])
            self.assertEqual(len(pair), 2)
            for p, centre in zip(pair, SECTION["glass_y"]):
                ys = [v[1] for v in p["verts"]]
                self.assertAlmostEqual(max(ys) - min(ys), 0.008, delta=1e-12)
                self.assertAlmostEqual((max(ys) + min(ys)) / 2, centre, delta=1e-12)
                xs = [v[0] for v in p["verts"]]
                self.assertGreater(min(xs), a + SECTION["core"])
                self.assertLess(max(xs), b - SECTION["core"])
                for f in p["faces"]:
                    n = qa.unit(qa.newell([p["verts"][k] for k in f]))
                    self.assertAlmostEqual(max(abs(c) for c in n), 1.0, delta=1e-12)
            out, inn = ([v[1] for v in p["verts"]] for p in pair)
            self.assertAlmostEqual(min(inn) - max(out), 0.016, delta=1e-12)
        METRICS["section glass"] = "2 x 8 mm around y = %+.3f / %+.3f, cavity 16 mm" % SECTION["glass_y"]

    def test_meshes_closed_outward_planar(self):
        tris = 0
        self.assertTrue(all(p["closed"] for p in SECTION_PARTS))
        for p in SECTION_PARTS:
            r = qa.mesh_report(p["verts"], p["faces"])
            tris += r["tris"]
            self.assertEqual((r["bad_edges"], r["loose"], r["doubled"]), (0, 0, 0), p["name"])
            self.assertGreater(r["volume"], 0, p["name"])
            self.assertLess(r["planarity"], 1e-9, p["name"])
            self.assertGreater(r["min_area"], 1e-10, p["name"])
        METRICS["section parts / objects / triangles"] = "%d / %d / %d" % (
            len(SECTION_PARTS), len({p["object"] for p in SECTION_PARTS}), tris)

    def test_parts_separate_without_coincident_faces(self):
        near = [(A, B) for A, B in itertools.combinations(SECTION_SOLIDS, 2) if qa.boxes_near(A, B, 0.002)]
        self.assertEqual([(A.name, B.name) for A, B in near if qa.coincident_faces(A, B)], [])
        self.assertEqual([(A.name, B.name) for A, B in near if qa.intersecting(A, B)], [])
        gaps = {}
        for A, B in near:
            key = tuple(sorted((A.role, B.role)))
            gaps[key] = min(gaps.get(key, 1.0), qa.clearance(A, B))
        smallest = min(gaps.values())
        self.assertGreaterEqual(smallest, 0.0002 - 1e-9)
        METRICS["section pairs checked"] = len(near)
        METRICS["section min gap"] = "%.2f mm, glass to core %.2f mm" % (
            smallest * 1000, gaps[("core", "glass")] * 1000)

    def test_limits_snow_and_room(self):
        for parts in (PARTS, SECTION_PARTS):
            xs, ys, zs = ([v[i] for p in parts for v in p["verts"]] for i in range(3))
            self.assertGreater(min(ys), -0.12)
            self.assertLess(max(ys), SPEC["room"]["y"][1])
            self.assertGreater(min(xs), SPEC["room"]["x"][0])
            self.assertLess(max(xs), SPEC["room"]["x"][1])
        METRICS["extent"] = "x %.4f..%.4f, y %.4f..%.4f, z %.3f..%.3f m" % (
            min(xs), max(xs), min(ys), max(ys), min(zs), max(zs))

    def test_deterministic(self):
        self.assertEqual(BUILD.facade_parts(SPEC), PARTS)
        self.assertEqual(BUILD.facade_parts(SPEC, "section"), SECTION_PARTS)

    def test_section_no_path_around_the_panes(self):
        """Exact plan analysis of the closed panes, every post and frame: a ray reaches the room
        only through the four wide faces of one unit, never past or through a pane edge."""
        plan, paths, intervals = qa.Plan(SECTION_PARTS, Z_SLICE), Counter(), 0
        for f in FRAMES:
            x, y, _, _ = qa.contract.pose(f)
            for e in EDGES:
                if qa.screen(f, e + 0.1, 1) < 0 or qa.screen(f, e - 0.1, 1) > 1:
                    continue
                for x0, x1, hits in plan.intervals((x, y), e - 0.1, e + 0.1):
                    faces = []
                    for _, _, (a, b, part, fi) in hits:
                        if part["role"] != "glass":
                            break
                        faces.append((part["name"], "wide" if abs(a[1] - b[1]) < 1e-12 else "edge"))
                    else:
                        self.assertEqual([k for _, k in faces], ["wide"] * 4, (f, e, x0, x1))
                        names = [n for n, _ in faces]
                        self.assertEqual((names[0], names[2]), (names[1], names[3]))
                        self.assertEqual(names[0].replace("_out", "_in"), names[2])
                    paths["room" if len(faces) == len(hits) else "profile"] += 1
                    intervals += 1
        self.assertGreater(paths["room"], 0)
        METRICS["section paths"] = "%d elementary intervals: %d to the room, all through 4 wide faces, " \
                                   "0 past or through a pane edge" % (intervals, paths["room"])

    def test_section_refraction_without_double_darkening(self):
        """Closed panes with real refraction: four interfaces, parallel exit, no dark doubling."""
        counts, t_min, deviation = Counter(), 1.0, 0.0
        for f in range(1, SPEC["frames"] + 1, 24):
            for i, j in itertools.product(range(16), range(9)):
                o, d = qa.camera_ray(f, (i + 0.5) / 16, (j + 0.5) / 9, ASPECT)
                xs = [o[0] + (y - o[1]) / d[1] * d[0] for y in (-0.12, 0.2)]
                end, events, out = scene_near(SECTION_SOLIDS, min(xs) - 0.05, max(xs) + 0.05).trace(o, d)
                counts[len(events)] += 1
                self.assertLessEqual(len(events), 4)
                if len(events) == 4:
                    self.assertEqual([ev[1] for ev in events], [True, False, True, False])
                    names = [ev[0] for ev in events]
                    self.assertEqual((names[0], names[2]), (names[1], names[3]))
                    self.assertEqual(names[0].replace("_out", "_in"), names[2])
                    t_min = min(t_min, (1 - qa.fresnel(events[0][2])) ** 4)
                    deviation = max(deviation, math.acos(min(1.0, qa.dot(d, out))))
        self.assertGreater(counts[4], 0)
        self.assertGreaterEqual(t_min, 0.80)
        self.assertLess(deviation, 1e-7)
        METRICS["section rays by interface count"] = dict(sorted(counts.items()))
        METRICS["section 4-interface transmittance"] = ">= %.3f, direction change %.1e rad" % (t_min, deviation)


class OpticalPlanes(unittest.TestCase):
    """Rendering mode: one intentionally open face per pane on continuity.glass_y."""

    def test_two_open_planes_per_bay(self):
        self.assertEqual(len(PLANES), 2 * (len(EDGES) - 1))
        self.assertEqual(by_role(PARTS, "glass"), PLANES)
        glass_faces = 0
        for i, (a, b) in enumerate(zip(EDGES, EDGES[1:])):
            pair = [p for p in PLANES if p["object"].startswith("02_bay%d_" % i)]
            self.assertEqual([p["name"][-3:] for p in pair], ["out", "_in"])
            for p, y in zip(pair, SECTION["glass_y"]):
                glass_faces += len(p["faces"])
                self.assertEqual((len(p["verts"]), len(p["faces"])), (4, 1))
                self.assertEqual(len(qa.open_edges(p["faces"])), 4)
                pts = [p["verts"][k] for k in p["faces"][0]]
                self.assertEqual(qa.unit(qa.newell(pts)), (0.0, -1.0, 0.0))
                self.assertEqual({v[1] for v in p["verts"]}, {y})
                xs, zs = [v[0] for v in p["verts"]], [v[2] for v in p["verts"]]
                self.assertAlmostEqual(min(xs), a + SECTION["glass_edge"], delta=1e-12)
                self.assertAlmostEqual(max(xs), b - SECTION["glass_edge"], delta=1e-12)
                self.assertAlmostEqual(min(zs), SECTION["glass_bottom"], delta=1e-12)
                self.assertAlmostEqual(max(zs), SECTION["mirror"] - SECTION["glass_bottom"], delta=1e-12)
        self.assertEqual(glass_faces, len(PLANES))
        rest = [p for p in PARTS if p["role"] != "glass"]
        self.assertEqual(rest, [p for p in SECTION_PARTS if p["role"] != "glass"])
        self.assertTrue(all(p["closed"] for p in rest))
        METRICS["optical glass"] = "%d single quads at y = %+.3f / %+.3f, normal -Y, 0 other glass faces" % (
            len(PLANES), *SECTION["glass_y"])

    def test_planes_clear_of_closed_parts(self):
        gaps = {}
        for P in (s for s in SOLIDS if not s.part["closed"]):
            for S in SOLIDS:
                if S.part["closed"] and qa.boxes_near(P, S, 0.002):
                    self.assertFalse(qa.crosses(P, S), (P.name, S.name))
                    self.assertFalse(any(qa.inside(v, S) for v in P.verts), (P.name, S.name))
                    gaps[S.role] = min(gaps.get(S.role, 1.0), qa.clearance(P, S))
        self.assertGreaterEqual(min(gaps.values()), 0.0002 - 1e-9)
        METRICS["plane clearance"] = ", ".join("%s %s%.2f mm" % (k, ">= " if v >= 0.002 - 1e-12 else "", v * 1000)
                                               for k, v in sorted(gaps.items()))

    def test_uv_and_split_normals_of_the_planes(self):
        for p in PLANES:
            face = p["faces"][0]
            uv = BUILD._box_uv([p["verts"][k] for k in face])
            self.assertEqual(uv, [(p["verts"][k][0], p["verts"][k][2]) for k in face])
            self.assertEqual(qa.corner_normals(p), [[(0.0, -1.0, 0.0)] * 4])
        METRICS["plane UV / split normals"] = "UV = (x, z) in metres; 4 corners (0, -1, 0)"

    def test_reproduce_double_response(self):
        """Round 1 issue: closed panes give 4 glass faces per ray, 07 answers each as a pane."""
        rows = []
        for f in (115, 279):
            for parts in (SECTION_SOLIDS, SOLIDS):
                faces, room, refl = Counter(), 0, []
                for i, j in itertools.product(range(32), range(18)):
                    o, d = qa.camera_ray(f, (i + 0.5) / 32, (j + 0.5) / 18, ASPECT)
                    xs = [o[0] + (y - o[1]) / d[1] * d[0] for y in (-0.12, 0.2)]
                    scene = scene_near(parts, min(xs) - 0.05, max(xs) + 0.05)
                    hits, p = [], o
                    while True:
                        h = scene.first(p, d)
                        if h is None or h[1].role != "glass":
                            break
                        hits.append(abs(qa.dot(d, h[2])))
                        p = tuple(p[k] + (h[0] + 1e-7) * d[k] for k in range(3))
                    if h is None:
                        room += 1
                        faces[len(hits)] += 1
                        refl.append(qa.stack(qa.plate(hits[0]), len(hits)))
                self.assertEqual(len(faces), 1)
                count = next(iter(faces))
                self.assertEqual(count, 4 if parts is SECTION_SOLIDS else 2)
                r = sum(refl) / len(refl)
                rows.append("%d %s: %d room rays x %d faces, R %.3f, R/T %.3f" % (
                    f, "closed" if count == 4 else "planes", room, count, r, r / (1 - r)))
        METRICS["07 response per room ray (thin-plate model, n=1.52)"] = "; ".join(rows)

    def test_build_has_no_duplicate_wide_faces(self):
        """Every glass face lies on glass_y: nothing parallel at +-4 mm to render or reflect twice."""
        planes = Counter()
        for p in PARTS:
            if p["role"] == "glass":
                for f in p["faces"]:
                    planes[round(p["verts"][f[0]][1], 9)] += 1
        self.assertEqual(sorted(planes), sorted(SECTION["glass_y"]))


class Camera(unittest.TestCase):
    def test_mask_axes_match_post_centres(self):
        worst, seen = 0.0, Counter()
        for f in FRAMES:
            cam_z = qa.contract.pose(f)[2]
            cuts = sorted(a for a, _ in spans(f).values())[1:]
            inside = [screen_x(f, e) for e in EDGES[1:-1] if 0 < screen_x(f, e) < 1]
            self.assertEqual(cuts, sorted(inside))
            for e in EDGES:
                axis = screen_x(f, e)
                for z in (cam_z, 0.84, 2.0):
                    self.assertLess(abs(qa.project(f, (e, 0.0, z), ASPECT)[0] - axis) * 3840, 1e-6)
                if e in (EDGES[0], EDGES[-1]):
                    self.assertFalse(0 <= axis <= 1)
                    continue
                if 0 < axis < 1:
                    for W in WIDTHS:
                        worst = max(worst, abs(round(W * axis) - W * axis))
                        seen[W] += 1
        self.assertLessEqual(worst, 0.5)
        METRICS["mask edges round(W*screen_x)"] = "%s axis-frames; |edge - axis| <= %.3f px" % (
            dict(seen), worst)

    def test_mask_edge_on_opaque_profile(self):
        """Exact plan visibility, all 288 frames: opaque columns on both sides of the rounded edge."""
        for z in (0.75, 2.15):
            self.assertEqual(qa.Plan(PARTS, z).signature(), PLAN.signature())
        least, pairs = {}, {}
        for f in FRAMES:
            for e in EDGES[1:-1]:
                axis = screen_x(f, e)
                if not 0 < axis < 1:
                    continue
                runs = opaque_runs(f, e)
                for W in WIDTHS:
                    edge = round(W * axis)
                    for tag, (lo, hi) in zip(("first hit opaque", "path ends on profile"), runs):
                        m = min(edge - qa.screen(f, lo, W), qa.screen(f, hi, W) - edge)
                        key = (W, tag)
                        least[key] = min(least.get(key, (math.inf,)), (m, f, e))
                        for pair in CROSSINGS:
                            if f in pair:
                                pairs[key + (pair,)] = min(pairs.get(key + (pair,), math.inf), m)
        for (W, tag), (m, f, e) in sorted(least.items()):
            core_px = SECTION["core"] * px_per_metre(W)
            self.assertGreaterEqual(m, core_px, (W, tag, f, e))
            METRICS["margin %d px, %s" % (W, tag)] = "min %.1f px (frame %d, post %+.1f); %s" % (
                m, f, e, ", ".join("%d-%d: %.1f" % (pair + (pairs[(W, tag, pair)],)) for pair in CROSSINGS))

    def test_mask_edge_3d_spot_check(self):
        """Full 3D rays at pixel centres of the crossing frames agree with the plan analysis."""
        checked = 0
        for pair in CROSSINGS:
            for f in pair:
                e = min(EDGES[1:-1], key=lambda x: abs(screen_x(f, x) - 0.5))
                scene = scene_near(SOLIDS, e - 0.3, e + 0.3)
                first = opaque_runs(f, e)[0]
                for W in WIDTHS:
                    H = W * 9 // 16
                    lo, hi = qa.screen(f, first[0], W), qa.screen(f, first[1], W)
                    for sy in (0.5 / H, 0.5, 1 - 0.5 / H):
                        run = []
                        for c in range(math.floor(lo) - 2, math.ceil(hi) + 2):
                            o, d = qa.camera_ray(f, (c + 0.5) / W, sy, ASPECT)
                            hit = scene.first(o, d)
                            if hit and hit[1].role in OPAQUE:
                                run.append(c)
                            checked += 1
                        self.assertEqual(run, list(range(run[0], run[-1] + 1)))
                        self.assertLessEqual(abs(run[0] - lo), 1.0)
                        self.assertLessEqual(abs(run[-1] + 1 - hi), 1.0)
        METRICS["3D spot check of the mask margin"] = "%d pixel rays, frames %s, 3 rows" % (
            checked, ", ".join("%d-%d" % p for p in CROSSINGS))

    def test_control_rays_through_open_bays(self):
        """Rays from the camera poses through the centre and the daylight edges of every bay."""
        stats, rays = Counter(), 0
        lip = SECTION["lip_end"]
        scenes = {i: scene_near(SOLIDS, a - 0.2, b + 0.2) for i, (a, b) in enumerate(zip(EDGES, EDGES[1:]))}
        for f in FRAMES:
            x, y, z, _ = qa.contract.pose(f)
            for i, (a, b) in enumerate(zip(EDGES, EDGES[1:])):
                targets = {"centre": (a + b) / 2, "edge": a + lip + 0.001, "edge ": b - lip - 0.001,
                           "lip": a + lip - 0.001, "lip ": b - lip + 0.001}
                for name, xt in targets.items():
                    for sy in (0.05, 0.5, 0.95):
                        zt = z + (0.5 - sy) * SENSOR / (ASPECT * LENS) * -y
                        sx = qa.project(f, (xt, 0.0, zt), ASPECT)[0]
                        if not 0 <= sx <= 1:
                            continue
                        o = (x, y, z)
                        d = qa.unit(qa.sub((xt, 0.0, zt), o))
                        end, events, _ = scenes[i].trace(o, d)
                        planes = [ev[0] for ev in events]
                        self.assertTrue(all(ev[1] is None for ev in events))
                        if end == "miss":
                            self.assertEqual(planes, ["02_bay%d_glass_out" % i, "02_bay%d_glass_in" % i])
                        else:
                            self.assertIn(end, OPAQUE)
                            self.assertLessEqual(len(planes), 2)
                        if name == "centre":
                            self.assertEqual(end, "miss")
                        stats["%s %s %d" % (name.strip(), "room" if end == "miss" else end, len(planes))] += 1
                        rays += 1
        gaps = 0
        for f in FRAMES:
            x, y, _, _ = qa.contract.pose(f)
            for e in EDGES:
                if qa.screen(f, e + 0.1, 1) < 0 or qa.screen(f, e - 0.1, 1) > 1:
                    continue
                for x0, x1, hits in PLAN.intervals((x, y), e - 0.1, e + 0.1):
                    first, planes, end = qa.classify(hits) if hits else ("room", 0, "room")
                    gaps += end == "room" and planes != 2
        self.assertEqual(gaps, 0)
        METRICS["control rays"] = "%d rays: %s" % (rays, dict(sorted(stats.items())))
        METRICS["transparent gaps through the profile"] = "0 (exact plan analysis, every post, 288 frames)"

    def test_no_horizontal_band_in_view(self):
        W, H = 1920, 1080
        closest = math.inf
        for f in FRAMES:
            for p in by_role(PARTS, "sill", "sill_cap", "head", "head_cap", "block", "flashing", "gasket"):
                if p["orient"] != "h":
                    continue
                sy = [qa.project(f, v, ASPECT)[1] for v in p["verts"]]
                below, above = min(sy) > 1, max(sy) < 0
                self.assertTrue(below or above, (f, p["name"]))
                closest = min(closest, (min(sy) - 1) * H if below else -max(sy) * H)
        METRICS["horizontal members outside the frame"] = "all frames, nearest %.0f px from the edge at %dx%d" % (
            closest, W, H)

    def test_review_frames(self):
        review, lines = {1, SPEC["frames"]}, []
        for i, e in enumerate(EDGES):
            pts = [v for p in post_parts(PARTS, i) for v in p["verts"]]
            seen = [f for f in FRAMES
                    if min(qa.project(f, v, ASPECT)[0] for v in pts) < 1 and max(qa.project(f, v, ASPECT)[0] for v in pts) > 0]
            axis = [f for f in FRAMES if 0 <= screen_x(f, e) <= 1]
            if seen:
                review.update((seen[0], seen[-1]))
                lines.append("x=%+.1f profile %d-%d, axis %s" % (
                    e, seen[0], seen[-1], "%d-%d" % (axis[0], axis[-1]) if axis else "never"))
            else:
                lines.append("x=%+.1f never in frame" % e)
        depth = min(qa.project(f, v, ASPECT)[2] for f in FRAMES for p in PARTS for v in p["verts"])
        self.assertGreater(depth, 0.1)
        METRICS["nearest depth from camera"] = "%.3f m" % depth
        METRICS["posts in frame"] = "; ".join(lines)
        METRICS["review frames"] = sorted(review)


class CapEdge(unittest.TestCase):
    """The street face of the cap: corner (round 4: one flat facet; the R6 round of round 3 stays
    as the design "satin"), V groove, gasket; 85 mm cap, 65 mm core."""

    def test_widths_kept(self):
        loop, labels = BUILD._cap(SECTION)
        us = [u for u, _ in loop]
        self.assertAlmostEqual(max(us) - min(us), 0.085, delta=1e-12)
        self.assertEqual(len(loop), len(labels))
        core = slice_loop(BUILD.mullion_profile(SECTION), 0.0)
        self.assertEqual(core, [(-0.0325, 0.0325)])
        groove = [loop[k] for k, t in enumerate(labels) if t == "groove"]
        self.assertTrue(all(abs(u) > SECTION["core"] - 0.003 for u, _ in groove))
        facet = [math.dist(loop[k], loop[(k + 1) % len(loop)]) for k, t in enumerate(labels) if t == "facet"]
        self.assertEqual(len(facet), 2)
        METRICS["cap street face"] = ("85 mm: face %.0f, V groove %.0f x %.1f deep, rib %.0f, corner %.0f x %.0f "
                                      "as one 45 deg facet %.2f wide, gasket %.0f beyond the cap (mm)") % (
            2 * min(abs(u) for u, _ in groove) * 1000, BUILD.CAP_GROOVE * 1000, BUILD.CAP_GROOVE * 500,
            BUILD.CAP_RIB * 1000, BUILD.CAP_EDGE * 1000, BUILD.CAP_EDGE * 1000, facet[0] * 1000,
            BUILD.GASKET_REVEAL * 1000)

    def test_satin_edge_split_normals(self):
        """Blender corner normals of the round 3 corner (R6, the design "satin"): flat street face
        and rib split from the smooth round."""
        cap = next(p for p in design("satin")[0] if p["role"] == "cap")
        e = cap["pivot"][0]
        normals = qa.corner_normals(cap)
        edge = [k for k, t in enumerate(cap["labels"]) if t == "edge"]
        self.assertEqual([k for k, s in enumerate(cap["smooth"]) if s], edge)
        radius, _, angles = BUILD.EDGE_DESIGNS["satin"]
        self.assertEqual(len(edge), 2 * (len(angles) - 1))
        mids = [(a + b) / 2 for a, b in zip(angles, angles[1:])]
        expect = [mids[0]] + [(a + b) / 2 for a, b in zip(mids, mids[1:])] + [mids[-1]]
        worst, steps = 0.0, []
        for fi, (face, tag) in enumerate(zip(cap["faces"], cap["labels"])):
            fn = qa.unit(qa.newell([cap["verts"][k] for k in face]))
            for vk, n in zip(face, normals[fi]):
                if tag != "edge":
                    self.assertEqual(n, fn)
                    continue
                u, y = cap["verts"][vk][0] - e, cap["verts"][vk][1]
                cu = math.copysign(SECTION["post"] - radius, u)
                a = math.degrees(math.atan2(abs(u - cu), SECTION["cap_face"] + radius - y))
                j = min(range(len(angles)), key=lambda i: abs(angles[i] - a))
                self.assertAlmostEqual(a, angles[j], delta=1e-9)
                shade = math.degrees(math.atan2(abs(n[0]), -n[1]))
                worst = max(worst, abs(shade - expect[j]))
                if j in (0, len(angles) - 1):
                    steps.append(abs(shade - angles[j]))
        self.assertLess(worst, 1e-6)
        self.assertLessEqual(max(steps), (angles[1] - angles[0]) / 2 + 1e-9)
        self.assertEqual(expect, sorted(expect))
        front = [n for fi, t in enumerate(cap["labels"]) if t in ("face", "rib") for n in normals[fi]]
        self.assertTrue(all(n == (0.0, -1.0, 0.0) for n in front))
        rates = {}
        for edge in ("satin_r2", "satin"):
            a = BUILD.EDGE_DESIGNS[edge][2]
            m = [(x + y) / 2 for x, y in zip(a, a[1:])]
            v = [m[0]] + [(x + y) / 2 for x, y in zip(m, m[1:])] + [m[-1]]
            inner = [(v[k + 1] - v[k]) / (a[k + 1] - a[k]) for k in range(len(a) - 1) if 3 <= a[k] and a[k + 1] <= 87]
            rates[edge] = (min(inner), max(inner))
        self.assertGreaterEqual(rates["satin"][0], 0.9)       # one turn rate within 10 % from 5 to 85 deg
        self.assertLessEqual(rates["satin"][1], 1.0 + 1e-12)
        METRICS["cap split normals, round 3 R6"] = ("face and rib corners (0, -1, 0); round of %d smooth strips per side, "
                                        "shading %s deg, step to the flat neighbours %.1f deg; shading turn per "
                                        "degree of arc between the support strips %.3f..%.3f (round 2: %.3f..%.3f)") % (
            len(angles) - 1, "/".join("%g" % round(x, 2) for x in expect), max(steps),
            *rates["satin"], *rates["satin_r2"])

    def test_edge_groove_gasket_at_960(self):
        rows, least = [], {}
        for pair in CROSSINGS:
            for f in pair:
                e = min(EDGES[1:-1], key=lambda x: abs(screen_x(f, x) - 0.5))
                near = "L" if qa.contract.pose(f)[0] < e else "R"
                seen = visible(f, e)
                for side in ("L", "R"):
                    w = {k: seen.get((side, k), 0.0) * 960 for k in ("cap groove", "cap rib", "gasket")}
                    w["corner"] = sum(seen.get((side, "cap " + t), 0.0) for t in CORNER) * 960
                    role = "near" if side == near else "far"
                    for k, v in w.items():
                        least[(role, k)] = min(least.get((role, k), math.inf), v)
                    if f in (81, 144):
                        rows.append("%d %s: corner %.1f, groove %.1f, gasket %.1f" % (
                            f, role, w["corner"], w["cap groove"], w["gasket"]))
        for role in ("near", "far"):
            self.assertGreaterEqual(least[(role, "corner")], 2.0)
            self.assertGreaterEqual(least[(role, "cap groove")], 2.0)
        self.assertGreaterEqual(least[("near", "gasket")], 2.0)
        far_frontal = min(visible(f, 0)[(side, "gasket")] for f in (144, 145) for side in "LR") * 960
        self.assertGreaterEqual(far_frontal, 2.0)
        METRICS["px at 960, crossing frames"] = "; ".join(rows) + (
            "; minimum near/far: corner %.1f/%.1f, groove %.1f/%.1f, gasket %.1f/%.1f, rib %.1f" % (
                least[("near", "corner")], least[("far", "corner")], least[("near", "cap groove")],
                least[("far", "cap groove")], least[("near", "gasket")], least[("far", "gasket")],
                least[("near", "cap rib")]))

    def test_satin_against_flat_chamfer(self):
        """Same frames, camera and source: where the cap mirrors the passing car to the camera,
        and how wide a fan of directions the visible edge reflects."""
        counts = {}
        for edge in BUILD.EDGE_MODES:
            glints, fans, cosines = edge_study(edge)
            counts[edge] = sum(1 for hits in glints.values() if any(h[0] in CORNER for h in hits))
            runs, slide = [], 0.0
            for e in EDGES:
                frames = sorted(f for ee, f in glints if ee == e)
                if not frames:
                    continue
                if edge == "satin":
                    self.assertLessEqual(max(b - a for a, b in zip(frames, frames[1:] + frames[-1:])), 2)
                tags = []
                for f in frames:
                    on_edge = sorted(h for h in glints[(e, f)] if h[0] in CORNER)
                    kind = "facet " if len(BUILD.EDGE_DESIGNS[edge][2]) == 2 else "round "
                    tags.append((f, kind + on_edge[0][1] if on_edge else "face"))
                    for h in on_edge:
                        for g in glints.get((e, f - 1), ()):
                            if g[:2] == h[:2]:
                                axis = 1920 * (screen_x(f, e) - screen_x(f - 1, e))
                                slide = max(slide, abs(h[2] - g[2] - axis))
                groups = [list(g) for _, g in itertools.groupby(tags, key=lambda x: x[1])]
                runs.append("post %+.1f: %s" % (e, ", ".join("%s %d-%d" % (g[0][1], g[0][0], g[-1][0]) for g in groups)))
            fan, cos_i = sorted(fans)[len(fans) // 2], sorted(cosines)[len(cosines) // 2]
            text = "car glint on the edge in %d post-frames; fan of reflected directions median %.0f deg, " \
                   "min cos_i median %.2f" % (counts[edge], fan, cos_i)
            if edge == "satin":
                self.assertLess(slide, 3.0)
                self.assertGreater(fan, 90.0)
                text += "; slides <= %.1f px/frame against the post at 1920" % slide
            METRICS["edge variant %s" % edge] = text + "; " + "; ".join(runs)
        self.assertGreater(counts["satin"], 150)
        self.assertGreater(counts["satin"], counts["chamfer"])
        self.assertEqual(counts[BUILD.EDGE_DEFAULT], 0)     # round 4: the facet never mirrors the car

    def test_highlight_without_flicker(self):
        """Round 3, task 2. Same frames, camera, car, roughness and sampling for both edges: the car
        highlight on the cap edge in 81-82, 144-145, 207-208 and six frames either side. The
        reference has no short jump on either edge; at 8 samples per pixel with a fixed pattern the
        narrow highlight of the round 2 edge (R5, strips 3/12/15 deg) flickers from frame to frame,
        the round 3 edge (R6, even 5 deg strips) keeps it wider and steadier."""
        result = {(edge, W): flicker(edge, W) for edge in ("satin_r2", "satin") for W in WIDTHS}
        for W in WIDTHS:
            old, new = result[("satin_r2", W)], result[("satin", W)]
            for jump, *_ in (old, new):
                self.assertLess(jump[0], 0.25)                # no short jump in the reference
            self.assertGreater(old[1], 0.1)                   # the 8-sample flicker reproduces
            self.assertLess(new[1], 0.8 * old[1])
            self.assertLess(new[2], 0.8 * old[2])
            self.assertGreater(new[3], 1.8 * old[3])
            for name, (jump, rms, p95, low, rows) in (("round 2", old), ("round 3", new)):
                METRICS["car highlight %d px, %s edge" % (W, name)] = (
                    "reference: largest jump %.2f (frame %d), weakest %.3f px, at %s; 8 samples, seeds %d-%d: "
                    "frame-to-frame change of the error rms %.2f, 95th percentile %.2f") % (
                    jump[0], jump[1], low, ", ".join("%d %.2f" % (f, rows[f]) for f in sorted(rows)),
                    SEEDS[0], SEEDS[-1], rms, p95)

    def test_reverse_pass_mirrors_the_order(self):
        """Backwards the highlights come in mirrored order: every frame is a function of the frame
        alone (no history, fixed sampling pattern), and the section is mirror symmetric, so a camera
        on the other side of a post meets the same faces in mirrored order."""
        e, frames = next(crossing_windows())
        rake = from_azimuth(math.copysign(RAKE, qa.contract.pose(frames[0])[0] - e))
        for edge, toward in ((BEFORE, None), (BUILD.EDGE_DEFAULT, rake)):   # round 3: the car on R6;
            parts, plan = design(edge)                                       # round 4: raking light on the facet
            kw = {"toward": toward, "shadow": toward is not None}
            forward = [highlight(parts, plan, f, e, 960, **kw) for f in frames]
            backward = [highlight(parts, qa.Plan(parts, Z_SLICE), f, e, 960, **kw) for f in reversed(frames)]
            self.assertEqual(backward, forward[::-1])
            self.assertGreater(min(ref for ref, _ in forward), 0.1)
            odd = [f for f in frames if f % 2]
            self.assertEqual([highlight(parts, plan, f, e, 960, **kw) for f in reversed(odd)],
                             [forward[frames.index(f)] for f in reversed(odd)])
        loop, labels = BUILD._cap(SECTION)
        self.assertEqual(sorted((round(u, 12), round(y, 12)) for u, y in loop),
                         sorted((round(-u, 12), round(y, 12)) for u, y in loop))
        n = len(loop)
        self.assertTrue(all(labels[k] == labels[n - 2 - k] for k in range(n - 1)))   # edge k mirrors to n-2-k
        checked = 0
        for pair in CROSSINGS:
            for f in pair:
                x, y, _, _ = qa.contract.pose(f)
                for post in EDGES[1:-1]:
                    if not -0.2 < screen_x(f, post) < 1.2:
                        continue
                    a = first_hits(PLAN, (x, y), post)
                    b = first_hits(PLAN, (2 * post - x, y), post)
                    mirrored = [(2 * post - x1, 2 * post - x0, role, tag, "L" if side == "R" else "R")
                                for x0, x1, role, tag, side in reversed(b)]
                    self.assertEqual([r[2:] for r in a], [r[2:] for r in mirrored], (f, post))
                    self.assertLess(max(abs(p - q) for r, m in zip(a, mirrored) for p, q in zip(r[:2], m[:2])), 1e-9)
                    checked += 1
        METRICS["reverse pass"] = ("car highlight on R6 and raking light on the facet, %d-%d at post %+.1f, "
                                   "recomputed backwards and at 30 fps: identical; mirrored camera at %d "
                                   "post-frames: same faces in mirrored order") % (frames[0], frames[-1], e, checked)

    def test_no_painted_stripe(self):
        for p in by_role(PARTS, "cap", "core"):
            self.assertEqual(p["material"], "aluminum")
        self.assertEqual({p["material"] for p in PARTS}, {"aluminum", "glass", "rubber"})


class Closeup(unittest.TestCase):
    """Round 3: the optional close-up 289..432 (home only) through both optical planes with
    clip_start 0.012, the joint with the main film, and the facade in the mirror ball."""

    def test_camera_source(self):
        """core/extension.py where the base has it, the formula of the round 3 brief otherwise:
        both give the same move and the ball positions the brief lists."""
        x, y, z, shift = qa.contract.pose(qa.HOLD)
        self.assertEqual(qa.closeup_camera(qa.HOLD), ((x, y, z), (0.0, 1.0, 0.0), shift, LENS))
        eye, forward, shift, lens = qa.closeup_camera(qa.LAST)
        self.assertLess(math.dist(eye, qa.CONT["closeup"]["end_xyz"]), 1e-12)
        self.assertAlmostEqual(lens, qa.CONT["closeup"]["end_lens_mm"], delta=1e-12)
        self.assertAlmostEqual(shift, 0.0, delta=1e-12)
        listed = {279: (0.57699, 0.53509), 288: (0.56547, 0.53354), 352: (0.52440, 0.51641), 432: (0.5, 0.5)}
        for f, uv in listed.items():
            got = qa.project(f, qa.HERO, ASPECT)[:2] if f < qa.HOLD else qa.closeup_project(f, qa.HERO)[:2]
            self.assertLess(max(abs(a - b) for a, b in zip(got, uv)), 6e-6, f)
        worst, rays = 0.0, 0
        if qa.EXTENSION is not None:
            for k in range(8 * (qa.LAST - qa.HOLD) + 1):
                f = qa.HOLD + k / 8
                a, b = qa.brief_camera(f), qa.EXTENSION.camera_at(f)
                worst = max(worst, math.dist(a[0], b[0]), math.dist(a[1], b[1]), abs(a[2] - b[2]), abs(a[3] - b[3]) / 1000)
            for f in (352, 384, 432):
                for u, v in itertools.product((0.44, 0.47, 0.5, 0.53, 0.56), repeat=2):
                    a, b = qa.mirror_ray(f, u, v), qa.EXTENSION.reflection_ray(f, u, v)
                    self.assertEqual(a is None, b is None)
                    if a:
                        worst = max(worst, math.dist(a[0], b[0]), math.dist(a[1], b[1]))
                        rays += 1
            self.assertLess(worst, 1e-9)
        METRICS["close-up camera"] = ("core/extension.py, the brief's formula agrees to %.1e at 1/8 frame steps "
                                      "and %d mirror rays" % (worst, rays) if qa.EXTENSION else
                                      "formula of the round 3 brief (this base has no core/extension.py)") + \
            "; ball at " + ", ".join("%d (%.5f, %.5f)" % ((f,) + uv) for f, uv in listed.items())

    def test_eight_optical_faces(self):
        """Main part: 8 optical faces, two per bay, each in view in some frame of 1..288; the
        close-up looks through bay 3 only, and never through a third face."""
        self.assertEqual(sum(len(p["faces"]) for p in PLANES), 8)
        self.assertEqual(Counter(p["object"][:7] for p in PLANES), Counter({"02_bay%d" % i: 2 for i in range(4)}))

        def in_view(f, plane, closeup):
            uv = [qa.closeup_project(f, v) if closeup else qa.project(f, v, ASPECT) for v in plane["verts"]]
            if min(d for _, _, d in uv) <= (qa.CLOSEUP_CLIP if closeup else 0.04):
                return False
            return min(u for u, _, _ in uv) < 1 and max(u for u, _, _ in uv) > 0 and \
                min(v for _, v, _ in uv) < 1 and max(v for _, v, _ in uv) > 0
        main = {p["name"]: [f for f in FRAMES if in_view(f, p, False)] for p in PLANES}
        self.assertTrue(all(main.values()))
        close = {p["name"] for p in PLANES for f in range(qa.HOLD, 343) if in_view(f, p, True)}
        self.assertEqual(close, {"02_bay3_glass_out", "02_bay3_glass_in"})
        METRICS["optical faces in view"] = "main part: %s; close-up 288-342: %s" % (
            ", ".join("%s %d-%d" % (k[3:], v[0], v[-1]) for k, v in main.items()), ", ".join(sorted(close)))

    def test_crossing_336_349(self):
        """Task 1. Signed distance from the eye to y = -0.012 and +0.012, the depth at which every test
        ray meets each plane against clip_start 0.012, the plane count per ray, the nearest solid,
        and the fractional moments at which the near clip takes each plane."""
        clip, (y_out, y_in) = qa.CLOSEUP_CLIP, SECTION["glass_y"]
        rows, sequence, margin, gaps = [], [], (math.inf,), (math.inf,)
        for f in CROSS:
            eye, rays = closeup_rays(f)
            states = {name: plane_states(eye, d) for name, d in rays.items()}
            counts = {name: sum(st == "seen" for _, _, st, _ in v) for name, v in states.items()}
            self.assertEqual(len(set(counts.values())), 1, (f, counts))    # no plane partly clipped
            for v in states.values():
                seen = [q for _, _, st, q in v if st == "seen"]
                self.assertTrue(all(seen))
                if len(seen) == 2:
                    self.assertEqual(seen[0].replace("_out", "_in"), seen[1])
                for _, t, _, _ in v:
                    if t > 0:
                        margin = min(margin, (abs(t - clip), f))
            near = {}
            for name in ("centre", "top left", "top right", "bottom left", "bottom right", "ball"):
                seg = zone_segment(eye, rays[name])
                for group, roles in GROUPS.items():
                    if seg:
                        g = solid_gap(*seg, roles)
                        near[group] = min(near.get(group, math.inf), g[0])
                        gaps = min(gaps, (g[0], f, g[1], name))
            depth = {y: [v[k][1] for v in states.values()] for k, y in enumerate((y_out, y_in))}
            text = []
            for k, y in enumerate((y_out, y_in)):
                st = {v[k][2] for v in states.values()}
                self.assertEqual(len(st), 1)
                text.append("%+.1f mm, %s" % ((y - eye[1]) * 1000, st.pop() if min(depth[y]) <= 0 else
                            "depth %.1f..%.1f %s" % (min(depth[y]) * 1000, max(depth[y]) * 1000,
                                                     next(v[k][2] for v in states.values()))))
            sequence.append(counts["centre"])
            rows.append("%d: eye y %+.1f mm, to -0.012 %s, to +0.012 %s, %d planes on all %d rays%s" % (
                f, eye[1] * 1000, text[0], text[1], counts["centre"], len(rays),
                ", gap " + " / ".join("%s %.3f m" % (k, v) for k, v in near.items()) if near else
                ", the rays leave the facade zone"))
        self.assertEqual(sequence, [2] * 6 + [1] + [0] * 7)
        self.assertLess(qa.closeup_camera(342)[0][1], y_out)          # the brief: the eye crosses both
        self.assertGreater(qa.closeup_camera(343)[0][1], y_in)        # planes between 342 and 343
        self.assertGreaterEqual(margin[0], 0.002)
        self.assertGreater(gaps[0], 0.5)

        def corner_depth(f, y, pick):
            eye = qa.closeup_camera(f)[0]
            return pick((y - eye[1]) / qa.closeup_ray(f, u, v)[1][1] for u, v in itertools.product((0, 1), repeat=2))

        def root(g, lo, hi):
            for _ in range(60):
                mid = (lo + hi) / 2
                lo, hi = (mid, hi) if g(mid) > 0 else (lo, mid)
            return (lo + hi) / 2
        moments = []
        for y in (y_out, y_in):
            passed = root(lambda f: y - qa.closeup_camera(f)[0][1], CROSS[0], CROSS[-1])
            first = root(lambda f: corner_depth(f, y, min) - clip, CROSS[0], passed)
            whole = root(lambda f: corner_depth(f, y, max) - clip, CROSS[0], passed)
            self.assertLess(first, whole)
            self.assertEqual(math.floor(first), math.floor(whole))       # the band holds no rendered frame
            self.assertNotEqual(first, math.floor(first))
            moments.append("%+.3f: first pixel clipped at %.4f, whole plane at %.4f (%.2f ms), eye passes at %.4f" % (
                y, first, whole, (whole - first) / SPEC["fps"] * 1000, passed))
        METRICS["crossing 336-349, clip_start %.3f" % clip] = "; ".join(rows)
        METRICS["near clip moments (frames, 60 fps)"] = "; ".join(moments) + (
            "; smallest |depth - clip_start| on a rendered frame %.1f mm (frame %d); 30 fps preview 341 -> 343: "
            "2 -> 0 planes" % (margin[0] * 1000, margin[1]))
        METRICS["crossing gap to solids"] = ("min %.3f m, frame %d, %s on the %s ray; no ray of 336-349 meets a "
                                             "profile end, gasket, seal or frame" % gaps)

    def test_no_profile_in_the_closeup(self):
        """Nearest part of 02 to the close-up frame, 288..432 forwards and backwards, at 960 and 1920."""
        def gaps(f):
            """Exact gap in image widths; the projected bounding box of a part orders the parts and
            skips those that cannot come closer than the best so far."""
            eye, forward = qa.closeup_camera(f)[:2]
            order = []
            for S in CLOSED:
                box = list(itertools.product(*zip(S.lo, S.hi)))
                depths = [qa.dot(forward, qa.sub(v, eye)) for v in box]
                if max(depths) < qa.CLOSEUP_CLIP:
                    continue
                bound = 0.0
                if min(depths) > qa.CLOSEUP_CLIP:
                    uv = [qa.closeup_project(f, v) for v in box]
                    us, vs = [a for a, _, _ in uv], [b / ASPECT for _, b, _ in uv]
                    bound = math.hypot(max(0.0, min(us) - 1, -max(us)), max(0.0, min(vs) - 1 / ASPECT, -max(vs)))
                order.append((bound, S.name, S))
            best = (math.inf, None)
            for bound, name, S in sorted(order, key=lambda o: o[:2]):
                if bound >= best[0]:
                    break
                best = min(best, (qa.frame_gap(f, S, 1.0), name))
            return best
        forward = [gaps(f) for f in CLOSE]
        backward = [gaps(f) for f in reversed(CLOSE)]
        self.assertEqual(backward, forward[::-1])
        worst = min((g, f, name) for f, (g, name) in zip(CLOSE, forward))
        self.assertGreater(worst[0] * 960, 1.0)        # beyond the 0.75 px reach of the 1.5 px pixel filter
        clear = next(f for f, (g, _) in zip(CLOSE, forward) if g == math.inf)
        self.assertTrue(all(g == math.inf for g, _ in forward[clear - qa.HOLD:]))
        METRICS["02 parts outside the close-up frame"] = (
            "worst frame %d: %s %.1f px at 960, %.1f px at 1920; %s; from %d every part is behind the near clip") % (
            worst[1], worst[2], worst[0] * 960, worst[0] * 1920,
            ", ".join("%d %.0f/%.0f" % (f, forward[f - qa.HOLD][0] * 960, forward[f - qa.HOLD][0] * 1920)
                      for f in (289, 300, 320, 336) if forward[f - qa.HOLD][0] < math.inf), clear)

    def test_joint_both_ways(self):
        """288 | 289 and 342 | 343 walked forwards and backwards at 60 fps, 30 fps and 1/8 frame steps:
        the close-up starts on the main film's camera and the plane count only steps 2 -> 1 -> 0."""
        x, y, z, shift = qa.contract.pose(qa.HOLD)
        corners = [v for p in PLANES if p["object"].startswith("02_bay3_") for v in p["verts"]]
        for v in corners + [qa.HERO]:
            a, b = qa.project(qa.HOLD, v, ASPECT), qa.closeup_project(qa.HOLD, v)
            self.assertLess(max(abs(a[0] - b[0]), abs(a[1] - b[1])), 1e-12)
        move = max(math.hypot((qa.closeup_project(qa.HOLD + 1, v)[0] - qa.closeup_project(qa.HOLD, v)[0]) * 1920,
                              (qa.closeup_project(qa.HOLD + 1, v)[1] - qa.closeup_project(qa.HOLD, v)[1]) * 1080)
                   for v in corners + [qa.HERO])
        self.assertLess(move, 0.05)

        def count(f):
            eye, rays = closeup_rays(f)
            got = {sum(st == "seen" for _, _, st, _ in plane_states(eye, d)) for d in rays.values()}
            self.assertEqual(len(got), 1, f)
            return got.pop()
        steps = [qa.HOLD + k / 8 for k in range(8 * (qa.LAST - qa.HOLD) + 1)]
        ahead = [count(f) for f in steps]
        back = [count(f) for f in reversed(steps)]
        self.assertEqual(back, ahead[::-1])
        self.assertEqual(ahead, sorted(ahead, reverse=True))
        self.assertEqual((ahead[0], ahead[-1]), (2, 0))
        odd = [count(f) for f in CLOSE if f % 2]
        self.assertEqual(odd, sorted(odd, reverse=True))
        changes = [steps[k] for k in range(1, len(steps)) if ahead[k] != ahead[k - 1]]
        METRICS["joint 288 | 289 and the crossing, both ways"] = (
            "close-up at 288 = main film camera (image identical to 1e-12); 288 -> 289 moves the glass corners and "
            "the ball %.4f px at 1920; plane count %s at 1/8 frame steps, changes at %s, reversed exactly backwards; "
            "30 fps: %s" % (move, "2 -> 1 -> 0", ", ".join("%g" % c for c in changes),
                            " ".join("%d:%d" % (f, c) for f, c in zip([f for f in CLOSE if f % 2], odd) if 337 <= f <= 345)))

    def test_ball_reflection_from_the_room(self):
        """Task 3. Rays leaving the mirror ball at 384 and 432 that come back to the facade meet the
        inner side of the window: the glass must pass them to the street through both planes of one
        bay, the posts must be where they are in every other frame (one static mesh, no keys)."""
        scene = qa.Scene(SOLIDS)
        allowed = {"core", "cap", "gasket", "seal", "head", "head_cap", "sill", "sill_cap", "block", "flashing"}
        x0, x1 = EDGES[0], EDGES[-1]
        z0, z1 = SECTION["glass_bottom"], SECTION["mirror"] - SECTION["glass_bottom"]
        summary, accent = [], None
        for f in (384, 432):
            cu, cv, depth = qa.closeup_project(f, qa.HERO)
            lens = qa.closeup_camera(f)[3]
            r_px = 960 * lens / SENSOR * qa.HERO_R / math.sqrt(depth * depth - qa.HERO_R ** 2) + 2
            tally, cosines, ends = Counter(), [], Counter()
            solid_px = []
            for i in range(int(cu * 960 - r_px), int(cu * 960 + r_px) + 1, 3):
                for j in range(int(cv * 540 - r_px), int(cv * 540 + r_px) + 1, 3):
                    u, v = (i + 0.5) / 960, (j + 0.5) / 540
                    ray = qa.mirror_ray(f, u, v)
                    if ray is None:
                        continue
                    tally["ball"] += 1
                    p, r = ray
                    if r[1] >= 0:
                        tally["room"] += 1
                        continue
                    t = -p[1] / r[1]
                    x, z = p[0] + t * r[0], p[2] + t * r[2]
                    if not (x0 <= x <= x1 and z0 <= z <= z1):
                        tally["beyond the glazed area"] += 1
                        continue
                    tally["facade"] += 1
                    end, events, out = scene.trace(p, r)
                    names = [ev[0] for ev in events]
                    self.assertTrue(all(ev[1] is None for ev in events))
                    self.assertLessEqual(len(names), 2)
                    if end == "miss":
                        self.assertEqual(len(names), 2, (f, u, v))
                        self.assertTrue(names[0].endswith("_glass_in") and names[1] == names[0][:-2] + "out")
                        self.assertEqual(out, r)
                        ends["street"] += 1
                    else:
                        self.assertIn(end, allowed)
                        ends[end] += 1
                        solid_px.append((i + 0.5, j + 0.5))
                    cosines += [ev[2] for ev in events]
            share = {n: sum(1 for c in cosines if math.sqrt(1 - c * c) > 1 / n) / len(cosines) for n in (1.5, 1.52)}
            double = {n: sum(1 for c in cosines if math.sqrt(1 - c * c) > 1 / n ** 2) / len(cosines) for n in (1.5, 1.52)}
            self.assertGreater(ends["street"], 0.6 * tally["facade"])
            if f == 432:
                ax, ay = 0.47 * 960, 0.47 * 540
                accent = min(math.hypot(a - ax, b - ay) for a, b in solid_px)
                self.assertGreater(accent, 12.0)
            summary.append(("%d: %d ball samples (every 3rd px at 960): room %.0f %%, outside the glazed area %.0f %%, "
                            "facade %.0f %% = street through 2 planes %.0f %% + %s; incidence on the planes up to "
                            "%.1f deg; a refractive pane would turn back %.0f %% (n 1.5) / %.0f %% (n 1.52) at the "
                            "first back face and %.0f / %.0f %% by the second") % (
                f, tally["ball"], 100 * tally["room"] / tally["ball"],
                100 * tally["beyond the glazed area"] / tally["ball"], 100 * tally["facade"] / tally["ball"],
                100 * ends["street"] / tally["facade"],
                " ".join("%s %.1f %%" % (k, 100 * n / tally["facade"]) for k, n in ends.most_common() if k != "street"),
                math.degrees(math.acos(min(cosines))), 100 * share[1.5], 100 * share[1.52],
                100 * double[1.5], 100 * double[1.52]))
        METRICS["facade in the ball"] = "; ".join(summary) + (
            "; 432: nearest 02 part in the reflection %.0f px from (0.47, 0.47) at 960" % accent)

    def test_refraction_record_for_07(self):
        """The image shift a refractive, not thin, shader on the optical planes would add to the ball
        while the camera passes them; geometry alone moves the ball smoothly."""
        rows, path = {}, []
        for f in (279, 288) + tuple(CROSS):
            if f <= qa.HOLD:
                x, y, z, shift = qa.contract.pose(f)
                eye, forward, right, up, lens, clip = (x, y, z), (0.0, 1.0, 0.0), (1.0, 0.0, 0.0), (0.0, 0.0, 1.0), LENS, 0.04
            else:
                (eye, forward, right, up, shift, lens), clip = qa.closeup_basis(f), qa.CLOSEUP_CLIP
            ys = [y for y in SECTION["glass_y"] if (y - eye[1]) / forward[1] >= clip]
            pos = {}
            for name, eta in (("thin", 1.0), ("refractive", 1 / 1.5)):
                d = through_planes(eye, qa.HERO, eta, ys)
                k = lens / (SENSOR * qa.dot(forward, d))
                pos[name] = ((0.5 - shift + qa.dot(right, d) * k) * 1920, (0.5 - qa.dot(up, d) * k * ASPECT) * 1080)
            rows[f] = (math.dist(pos["thin"], pos["refractive"]), len(ys))
            expected = qa.project(f, qa.HERO, ASPECT) if f <= qa.HOLD else qa.closeup_project(f, qa.HERO)
            self.assertLess(math.dist(pos["thin"], (expected[0] * 1920, expected[1] * 1080)), 1e-6)
            if f in CROSS:
                path.append(pos["thin"])
        bend = max(math.dist((2 * b[0] - a[0], 2 * b[1] - a[1]), c) for a, b, c in zip(path, path[1:], path[2:]))
        self.assertLess(bend, 0.5)
        self.assertEqual([rows[f][1] for f in (341, 342, 343)], [2, 1, 0])
        self.assertGreater(rows[342][0] - rows[343][0], 20.0)
        METRICS["record for 07, ball image shift by a refractive pane (px at 1920, planes)"] = (
            "%s; thin record 0 px, ball path second difference in 336-349 <= %.2f px" % (
                ", ".join("%d %.1f (%d)" % ((f,) + rows[f]) for f in (279, 288, 336, 340, 341, 342, 343)), bend))


class Facet(unittest.TestCase):
    """Round 4: one flat 45 degree facet in the 6 x 6 mm corner of the cap against the R6 round of
    round 3, same frames, camera, roughness 0.29 and sampling. Geometry and optics at the camera
    row, 960 px wide (1920 in brackets); a calculation, not a render. Round 5 keeps these checks on
    the round 4 design (R4); EdgeBreak measures the 2.4 mm break that build(ctx) now adds to it."""

    def test_facet_in_the_existing_corner(self):
        """The facet is the chord of the R6 quarter round: same points outside the corner, same
        envelope, centre and core, material only taken off; one flat strip per side, metric UV."""
        new, labels = BUILD._cap(SECTION, R4)
        old, old_labels = BUILD._cap(SECTION, BEFORE)
        self.assertTrue(set(new) <= set(old))
        removed = [q for q in old if q not in set(new)]
        self.assertEqual(len(removed), 2 * (len(BUILD.EDGE_DESIGNS[BEFORE][2]) - 2))
        for k in (0, 1):
            self.assertEqual((min(q[k] for q in new), max(q[k] for q in new)),
                             (min(q[k] for q in old), max(q[k] for q in old)))
        facets = [(new[k], new[(k + 1) % len(new)]) for k, t in enumerate(labels) if t == "facet"]
        self.assertEqual(len(facets), 2)
        size = BUILD.CAP_EDGE
        for a, b in facets:
            self.assertAlmostEqual(abs(b[0] - a[0]), size, delta=1e-12)
            self.assertAlmostEqual(abs(b[1] - a[1]), size, delta=1e-12)
            self.assertIn(a, old)
            self.assertIn(b, old)
            out = (math.copysign(math.sqrt(0.5), a[0] + b[0]), -math.sqrt(0.5))     # outward normal
            for q in removed:
                if (q[0] > 0) == (a[0] > 0):
                    self.assertGreater((q[0] - a[0]) * out[0] + (q[1] - a[1]) * out[1], 0.0)

        def area(loop):
            return abs(sum(p[0] * q[1] - q[0] * p[1] for p, q in zip(loop, loop[1:] + loop[:1]))) / 2
        taken = (area(old) - area(new)) * 1e6                   # mm2, both corners
        segment = 2 * (math.pi / 4 - 0.5) * (size * 1000) ** 2     # two circular segments of R6
        self.assertTrue(0.99 * segment < taken < segment)
        core = slice_loop(BUILD.mullion_profile(SECTION), 0.0)
        self.assertEqual(core, [(-BUILD.CORE_WIDTH / 2, BUILD.CORE_WIDTH / 2)])
        strips = {}
        for cap in by_role(design(R4)[0], "cap"):
            self.assertFalse(any(cap["smooth"]))
            normals = qa.corner_normals(cap)
            faces = [fi for fi, t in enumerate(cap["labels"]) if t == "facet"]
            self.assertEqual(len(faces), 2)
            for fi in faces:
                for n in normals[fi]:
                    self.assertAlmostEqual(abs(n[0]), math.sqrt(0.5), delta=1e-12)
                    self.assertAlmostEqual(n[1], -math.sqrt(0.5), delta=1e-12)
                    self.assertEqual(n[2], 0.0)
                pts = [cap["verts"][k] for k in cap["faces"][fi]]
                for (u, v), q in zip(BUILD._box_uv(pts), pts):
                    self.assertTrue(u in q and v in q and q.index(u) != q.index(v))   # metres, no scale
            strips[cap["name"]] = len(cap["faces"])
        before = {p["name"]: len(p["faces"]) for p in design(BEFORE)[0] if p["role"] == "cap"}
        METRICS["round 4 facet"] = ("one flat 45 deg facet per side from (+-%.1f, %.1f) to (+-%.1f, %.1f) mm, "
                                    "%.3f mm wide, the chord of R6: %.1f mm2 taken off per cap, envelope, centre, "
                                    "85/65 mm and every point outside the corner unchanged; cap %d faces (round 3: "
                                    "%d), no smooth face, facet normals (+-0.7071, -0.7071, 0) on every corner; "
                                    "box UV in metres") % (
            abs(facets[0][0][0]) * 1000, facets[0][0][1] * 1000, abs(facets[0][1][0]) * 1000, facets[0][1][1] * 1000,
            math.dist(*facets[0]) * 1000, taken, max(strips.values()), max(before.values()))

    def test_facet_width_at_81_144_208(self):
        """Width of the facet on screen in 76-86, 139-150, 202-213: the visible share of the image width
        equals its projection across the line of sight (nothing covers it) and stays at least 2 px at 960
        on both sides."""
        rows, least = [], {}
        for e, frames in windows():
            for f in frames:
                seen, mirror = visible(f, e, design(R4)[1]), facet_mirror(f, e, R4)
                for side in "LR":
                    role = "near" if side == near_side(f, e) else "far"
                    px = seen.get((side, "cap facet"), 0.0) * 960
                    least[role] = min(least.get(role, math.inf), px)
                    angle, what, mm = mirror[side]
                    xs = [qa.screen(f, xi, 960) for xi in self.facet_xi(f, e, side)]
                    self.assertAlmostEqual(px, abs(xs[1] - xs[0]), delta=1e-9)
                    if f in PROBE:
                        rows.append("%d %s: %.2f mm across the view, %.2f px (%.2f)" % (f, role, mm, px, 2 * px))
        self.assertGreaterEqual(least["near"], 2.0)
        self.assertGreaterEqual(least["far"], 2.0)
        METRICS["round 4 facet width (8.485 mm on the profile)"] = "; ".join(rows) + (
            "; 76-86, 139-150, 202-213: at least %.2f px near, %.2f px far at 960" % (least["near"], least["far"]))

    @staticmethod
    def facet_xi(frame, e, side):
        """The glass-line coordinates of both ends of the facet on one side of post e."""
        cap = next(p for p in by_role(design(R4)[0], "cap") if p["pivot"][0] == e)
        x, y, _, _ = qa.contract.pose(frame)
        for fi, tag in enumerate(cap["labels"]):
            A, B = (cap["verts"][k] for k in cap["faces"][fi][:2])
            if tag == "facet" and (A[0] < e) == (side == "L"):
                return [x + (q[0] - x) * -y / (q[1] - y) for q in (A, B)]
        raise AssertionError(side)

    def test_outline_against_the_wall(self):
        """Where the black silhouette meets the wall. Beside the post the camera sees the room through
        the pane. The outline is black on both designs: gaskets and the side face, which mirrors its own
        gasket. R6 adds strips that mirror the room through the pane, the very view beside the post, so
        the edge of the silhouette dissolves into the wall. The facet mirrors one direction along the
        facade, the street or the next pane at grazing incidence, and nothing of the room."""
        rows, room, black, angles = [], {}, {}, []
        for e, frames in windows():
            for f in frames:
                mirror = facet_mirror(f, e, R4)
                for edge in (BEFORE, R4):
                    seen = outline(edge, f, e)
                    for side in "LR":
                        role = "near" if side == near_side(f, e) else "far"
                        corner = {}
                        for (sd, lab, cls), v in seen.items():
                            if sd == side and lab[4:] in CORNER:
                                corner[cls] = corner.get(cls, 0.0) + v
                        dark = sum(v for (sd, lab, cls), v in seen.items() if sd == side and
                                   (cls == "black" or (lab == "cap side" and cls == "facade")))
                        key = (edge, role)
                        room[key] = room.get(key, []) + [corner.get("room", 0.0)]
                        black.setdefault((f, role), []).append(dark)
                        if edge == R4:
                            self.assertEqual(set(corner), {mirror[side][1]})
                            angles.append(abs(mirror[side][0]))
                        if f in PROBE:
                            rows.append("%d %s %s: black %.2f px, corner %s" % (
                                f, role, "R6" if edge == BEFORE else "facet", dark,
                                ", ".join("%s %.2f" % kv for kv in sorted(corner.items()))))
        for (f, role), (a, b) in black.items():        # far side: the facet uncovers a sliver more gasket
            self.assertAlmostEqual(a, b, delta=1e-9 if role == "near" else 0.12)
        for role in ("near", "far"):
            self.assertGreater(min(room[(BEFORE, role)]), 0.2)
            self.assertEqual(max(room[(R4, role)]), 0.0)
        self.assertLess(max(abs(a - 90) for a in angles), 15.0)
        METRICS["round 4 where the silhouette meets the wall (px at 960)"] = "; ".join(rows) + (
            "; R6 corner mirroring the room: near %.2f-%.2f, far %.2f-%.2f px; facet: 0 px, its mirror "
            "direction %.1f-%.1f deg from the street normal (along the facade)") % (
            min(room[(BEFORE, "near")]), max(room[(BEFORE, "near")]), min(room[(BEFORE, "far")]),
            max(room[(BEFORE, "far")]), min(angles), max(angles))

    def test_raking_light_and_calm_front(self):
        """A light raking along the facade, 5 deg in front of its plane, from the near side: R6 mirrors
        it in a line far under a pixel, the facet in a band as wide as the facet. Frontal light, lights
        30 deg off to either side, a lamp at the camera and the passing car: the facet stays dark, R6
        always shows its line. Then the 8-sample estimate of the raking highlight frame to frame."""
        rake, calm = {}, {}
        for e, frames in windows():
            for f in frames:
                sign = -1.0 if near_side(f, e) == "L" else 1.0
                cam = qa.contract.pose(f)[:3]
                lights = {"rake": from_azimuth(sign * RAKE), "front": from_azimuth(0.0),
                          "30 near": from_azimuth(sign * 30.0), "30 far": from_azimuth(-sign * 30.0),
                          "camera": lambda p, c=cam: qa.unit(qa.sub(c, p)), "car": None}
                for edge in (BEFORE, R4):
                    for name, toward in lights.items():
                        got = corner_light(edge, f, e, toward)
                        if name == "rake":
                            rake.setdefault(edge, []).append((f,) + got)
                        else:
                            calm.setdefault((edge, name), []).append(got[0])
        new, old = rake[R4], rake[BEFORE]
        self.assertGreaterEqual(min(r[2] for r in new), 2.0)            # band over half its maximum
        self.assertGreaterEqual(min(r[1] for r in new), 1.0)            # energy, px at peak intensity
        self.assertLess(max(r[2] for r in old), 0.5)
        for name in ("front", "30 near", "30 far", "camera", "car"):
            self.assertLess(max(calm[(R4, name)]), 0.02, name)   # GGX tail only
            self.assertGreater(min(calm[(BEFORE, name)]), 0.15, name)
        jitter = {edge: rake_flicker(edge) for edge in (BEFORE, R4)}
        self.assertLess(jitter[R4][0], 0.5 * jitter[BEFORE][0])
        probe = {edge: {r[0]: r for r in rows} for edge, rows in rake.items()}
        METRICS["round 4 raking light %+.0f deg from the near side (px at 960)" % RAKE] = "; ".join(
            "%d: R6 line %.2f px wide, energy %.2f; facet band %.2f px, energy %.2f, %.2f of the peak" % (
                f, probe[BEFORE][f][2], probe[BEFORE][f][1], probe[R4][f][2],
                probe[R4][f][1], probe[R4][f][3]) for f in PROBE) + (
            "; all window frames: facet band >= %.2f px, energy >= %.2f; R6 line <= %.2f px" % (
                min(r[2] for r in new), min(r[1] for r in new), max(r[2] for r in old)))
        METRICS["round 4 calm in front (corner energy, px at peak intensity, max over the windows)"] = "; ".join(
            "%s: facet %.4f, R6 %.2f-%.2f" % (name, max(calm[(R4, name)]),
                                             min(calm[(BEFORE, name)]), max(calm[(BEFORE, name)]))
            for name in ("front", "30 near", "30 far", "camera", "car"))
        METRICS["round 4 raking highlight at 8 samples, seeds %d-%d" % (SEEDS[0], SEEDS[-1])] = (
            "frame-to-frame change of the error rms %.3f, 95th percentile %.3f (R6: %.3f, %.3f)" % (
                jitter[R4] + jitter[BEFORE]))

    def test_boundaries_against_round_3(self):
        """Outline (first hit opaque) and the end of a pixel's path on the profile against round 3 in
        76-86, 139-150, 202-213 and the crossing frames: the near side keeps its gasket and side face,
        the far side loses at most the sagitta of the round seen edge-on; the boundary of the street
        face and the mask edge on the axis do not move."""
        worst, frames_seen = {}, 0
        frames = [(e, f) for e, fs in windows() for f in fs] + [
            (min(EDGES[1:-1], key=lambda x: abs(screen_x(f, x) - 0.5)), f) for pair in CROSSINGS for f in pair]
        for e, f in frames:
            frames_seen += 1
            a, b = opaque_runs(f, e, design(BEFORE)[1]), opaque_runs(f, e, design(R4)[1])
            near = near_side(f, e)
            for k, what in enumerate(("outline", "path end")):
                for j, side in enumerate("LR"):
                    d = abs(qa.screen(f, b[k][j], 960) - qa.screen(f, a[k][j], 960))
                    key = (what, "near" if side == near else "far")
                    worst[key] = max(worst.get(key, (0.0, 0)), (d, f))
            cam = qa.contract.pose(f)[:2]
            ribs = []
            for plan in (design(BEFORE)[1], design(R4)[1]):
                runs = first_hits(plan, cam, e)
                ribs.append(sorted(r[0] if r[4] == "L" else r[1] for r in runs if r[3] == "rib"))
            self.assertEqual(len(ribs[0]), len(ribs[1]))
            for p, q in zip(*ribs):
                self.assertAlmostEqual(p, q, delta=1e-12)
            for W in WIDTHS:
                edge = round(W * screen_x(f, e))
                for lo, hi in (a[0], b[0]):
                    self.assertTrue(qa.screen(f, lo, W) < edge < qa.screen(f, hi, W), (f, W))
        for what in ("outline", "path end"):
            self.assertLess(worst[(what, "near")][0], 1e-9)
            self.assertLess(worst[(what, "far")][0], 0.12)
        METRICS["round 4 boundaries against round 3 (px at 960, %d post-frames)" % frames_seen] = ", ".join(
            "%s %s %.3f (frame %d)" % (what, side, *worst[(what, side)])
            for what in ("outline", "path end") for side in ("near", "far")) + (
            "; street face to corner boundary 0 px; mask edges round(W * screen_x) unchanged, inside the outline")

    def test_closeup_340_345_and_ball_432(self):
        """The facet only takes metal off the cap. 340-345: the eye keeps its clearance to every post and
        the posts stay out of the frame; 342 -> 343 -> 342 at 1/8 frame steps meets the same two planes
        of bay 3 and no other face; at 432 the ball shows the facade as before and keeps (0.47, 0.47)
        clear."""
        before = [qa.Solid(p) for p in design(BEFORE)[0]]
        rows = []
        for f in range(340, 346):
            eye = qa.closeup_camera(f)[0]
            got = []
            for solids in (before, SOLIDS):
                posts = [S for S in solids if S.role in ("core", "cap", "gasket", "seal")]
                best = math.inf
                for S in posts:
                    best = point_gap(eye, S, best)
                frame = min(qa.frame_gap(f, S, 960) for S in posts)
                got.append((best, frame))
            self.assertGreaterEqual(got[1][0], got[0][0] - 1e-12)
            self.assertGreaterEqual(got[1][1], got[0][1])
            self.assertGreater(got[1][0], 0.5)
            self.assertGreater(got[1][1], 1.0)
            rows.append("%d: eye to the nearest post %.3f m (round 3 %.3f), post %s" % (
                f, got[1][0], got[0][0], "behind the near clip" if got[1][1] == math.inf else
                "%.0f px outside the frame" % got[1][1]))
        path = [342 + k / 8 for k in range(9)]
        walk = path + path[-2::-1]
        states = []
        for f in walk:
            eye, rays = closeup_rays(f)
            seen = {tuple(q for _, _, st, q in plane_states(eye, d) if st == "seen") for d in rays.values()}
            self.assertEqual(len(seen), 1, f)
            states.append(seen.pop())
        self.assertEqual(states, states[::-1])
        counts = [len(q) for q in states[:len(path)]]
        self.assertEqual(counts, sorted(counts, reverse=True))
        self.assertEqual((counts[0], counts[-1]), (1, 0))
        self.assertTrue({q for st in states for q in st} <= {"02_bay3_glass_out", "02_bay3_glass_in"})
        self.assertEqual(sum(len(p["faces"]) for p in PLANES), 8)
        ball = {}
        for name, solids in (("round 3", before), ("facet", SOLIDS)):
            total, ends = ball_view(qa.LAST, qa.Scene(solids))
            solid = [px for px, end in ends if end != "street"]
            accent = min(math.hypot(u - 0.47 * 960, v - 0.47 * 540) for u, v in solid) if solid else math.inf
            ball[name] = (total, Counter(end for _, end in ends), accent)
            self.assertGreater(accent, 12.0)
        self.assertEqual(ball["facet"][0], ball["round 3"][0])
        self.assertLessEqual(ball["facet"][1]["cap"], ball["round 3"][1]["cap"])
        METRICS["round 4 close-up 340-345"] = "; ".join(rows)
        METRICS["round 4 crossing 342 -> 343 -> 342 (1/8 frame)"] = (
            "planes seen %s, then back the same way; only 02_bay3_glass_out/in, 8 optical faces in all" % (
                " -> ".join(str(c) for c in counts)))
        METRICS["round 4 ball at 432 (every 3rd px at 960)"] = "; ".join(
            "%s: %d samples, %s, nearest 02 part %.0f px from (0.47, 0.47)" % (
                name, total, " ".join("%s %d" % kv for kv in sorted(ends.items())), accent)
            for name, (total, ends, accent) in ball.items())


class EdgeBreak(unittest.TestCase):
    """Round 5: a 2.4 mm break where the round 4 facet meets the side face (EDGE_DEFAULT). It bisects
    that 135 degree edge, so around the post crossings it mirrors the lit room through the next pane:
    one narrow light line along each side of the cap. Geometry and the plan at the camera row, widths
    at 960 and 1920; a calculation, not a render."""

    def test_break_profile(self):
        new, labels = BUILD._cap(SECTION)
        old, _ = BUILD._cap(SECTION, R4)
        breaks = [(new[k], new[(k + 1) % len(new)]) for k, t in enumerate(labels) if t == "break"]
        self.assertEqual(len(breaks), 2)
        c = BUILD.EDGE_BREAK / math.sqrt(0.5 + (1 + math.sqrt(0.5)) ** 2)     # cut along facet and side
        for a, b in breaks:
            self.assertAlmostEqual(math.dist(a, b), BUILD.EDGE_BREAK, delta=1e-12)
            n = ((b[1] - a[1]) / BUILD.EDGE_BREAK, -(b[0] - a[0]) / BUILD.EDGE_BREAK)     # outward (ccw loop)
            self.assertAlmostEqual(abs(n[0]), math.sin(math.radians(67.5)), delta=1e-12)
            self.assertAlmostEqual(n[1], -math.cos(math.radians(67.5)), delta=1e-12)
        for k in (0, 1):
            self.assertEqual((min(q[k] for q in new), max(q[k] for q in new)),
                             (min(q[k] for q in old), max(q[k] for q in old)))

        def area(loop):
            return abs(sum(p[0] * q[1] - q[0] * p[1] for p, q in zip(loop, loop[1:] + loop[:1]))) / 2
        taken = (area(old) - area(new)) * 1e6
        self.assertAlmostEqual(taken, c * c * math.sin(math.radians(135)) * 1e6, delta=1e-6)    # two corners
        facet = [math.dist(new[k], new[(k + 1) % len(new)]) for k, t in enumerate(labels) if t == "facet"]
        self.assertAlmostEqual(facet[0], math.sqrt(2) * BUILD.CAP_EDGE - c, delta=1e-12)
        for cap in by_role(PARTS, "cap"):
            self.assertFalse(any(cap["smooth"]))
            self.assertEqual(cap["labels"].count("break"), 2)
        METRICS["round 5 edge break"] = ("%.1f mm wide, normal (+-%.4f, %.4f): bisects the facet/side edge, cut %.2f mm "
                                         "along both; facet %.2f mm (round 4 %.2f); %.2f mm2 off per cap; envelope "
                                         "unchanged; flat shaded") % (
            BUILD.EDGE_BREAK * 1000, math.sin(math.radians(67.5)), -math.cos(math.radians(67.5)), c * 1000,
            facet[0] * 1000, math.sqrt(2) * BUILD.CAP_EDGE * 1000, taken)

    def test_break_line_at_the_posts(self):
        """Width of the light line on screen in 76-86, 139-150, 202-213 at 960 and 1920, and what it mirrors."""
        rows, least, most, seen_by = [], {}, {}, Counter()
        for e, frames in windows():
            for f in frames:
                seen, mirror = visible(f, e), facet_mirror(f, e, tag="break")
                for side in "LR":
                    role = "near" if side == near_side(f, e) else "far"
                    px = seen.get((side, "cap break"), 0.0) * 960
                    least[role] = min(least.get(role, math.inf), px)
                    most[role] = max(most.get(role, 0.0), px)
                    if mirror.get(side):
                        seen_by[mirror[side][1]] += 1
                    if f in PROBE:
                        rows.append("%d %s %.2f px (%.2f), mirrors %s" % (
                            f, role, px, 2 * px, mirror[side][1] if mirror.get(side) else "-"))
        self.assertGreater(least["near"], 0.45)       # about one pixel at 1920 on the near side
        self.assertGreater(least["far"], 0.15)        # the far side turns away: a hairline
        self.assertLess(most["near"], 1.6)            # a line, not a second facet
        self.assertEqual(seen_by.get("street", 0), 0)
        METRICS["round 5 break line (px at 960, 1920 in brackets)"] = "; ".join(rows) + (
            "; 76-86, 139-150, 202-213: near %.2f-%.2f px, far %.2f-%.2f px at 960; mirrors %s" % (
                least["near"], most["near"], least["far"], most["far"], dict(seen_by)))

    def test_what_the_break_costs(self):
        """Against the round 4 facet: the outline moves by less than 0.3 px at 960 and the facet keeps
        at least 1.8 px on the far side (round 4: 2.19)."""
        worst, far = {}, math.inf
        for e, frames in windows():
            for f in frames:
                a, b = opaque_runs(f, e, design(R4)[1]), opaque_runs(f, e, PLAN)
                near = near_side(f, e)
                for j, side in enumerate("LR"):
                    d = abs(qa.screen(f, b[0][j], 960) - qa.screen(f, a[0][j], 960))
                    key = "near" if side == near else "far"
                    worst[key] = max(worst.get(key, 0.0), d)
                    if side != near:
                        far = min(far, visible(f, e).get((side, "cap facet"), 0.0) * 960)
        self.assertLess(worst["near"], 0.3)
        self.assertLess(worst["far"], 0.3)
        self.assertGreater(far, 1.8)
        METRICS["round 5 break against round 4 (px at 960)"] = "outline near %.3f, far %.3f; facet far >= %.2f" % (
            worst["near"], worst["far"], far)


class Interfaces(unittest.TestCase):
    """Joints with unit 05: floor z=0, soffit continuity.soffit_z (old spec: room top)."""

    def test_head_at_the_soffit(self):
        soffit = (SPEC.get("continuity") or {}).get("soffit_z", SPEC["room"]["z"][1])
        self.assertEqual(SECTION["soffit"], soffit)
        heads = by_role(PARTS, "head")
        self.assertAlmostEqual(min(v[2] for p in heads for v in p["verts"]), soffit + 0.003, delta=1e-12)
        glass_top = max(v[2] for p in PLANES for v in p["verts"])
        self.assertAlmostEqual(glass_top, soffit + 0.025, delta=1e-12)
        for z in (SECTION["floor"], soffit):
            for p in PARTS:
                for f in p["faces"]:
                    self.assertFalse(all(abs(p["verts"][k][2] - z) < 1e-9 for k in f), (p["name"], z))
        top, bottom, reach = -math.inf, math.inf, math.inf
        for f in FRAMES:
            x, y, z, _ = qa.contract.pose(f)
            slope = SENSOR / (2 * ASPECT * LENS)
            for yy in (-0.07, 0.0, 0.14):
                top = max(top, z + slope * (yy - y))
                bottom = min(bottom, z - slope * (yy - y))
            reach = min(reach, y + (soffit - z) / slope)
        self.assertLess(top, soffit - 0.5)
        self.assertGreater(bottom, SECTION["floor"] + 0.5)
        above = [v for p in PARTS for v in p["verts"] if v[2] > soffit]
        box = [(min(v[i] for v in above), max(v[i] for v in above)) for i in range(3)]
        METRICS["05 joint"] = ("soffit %.2f: daylight to %.3f, glass to %.3f; frame at the facade z %.2f..%.2f; "
                               "soffit seen through the glass from y >= %.2f m; 02 above the soffit: "
                               "x %.3f..%.3f, y %.3f..%.3f, z %.3f..%.3f") % (
            soffit, soffit + 0.003, glass_top, bottom, top, reach, *box[0], *box[1], *box[2])

    def test_visible_unit_edges(self):
        worst = Counter()
        for f in FRAMES:
            for e in EDGES[1:-1]:
                for (side, tag), share in visible(f, e).items():
                    if tag.startswith("glass>") and tag != "glass>room":
                        for W in WIDTHS:
                            worst[(tag, W)] = max(worst[(tag, W)], share * W)
        self.assertGreater(worst[("glass>seal", 960)], 0.0)
        METRICS["seen through the outer plane (max px 960/1920)"] = ", ".join(
            "%s %.1f/%.1f" % (tag[6:], worst[(tag, 960)], worst[(tag, 1920)])
            for tag in sorted({t for t, _ in worst}))


class Build(unittest.TestCase):
    def run_build(self, stage, bpy=None, extra=None, spec=SPEC, **kw):
        bpy = bpy or qa.FakeBpy()
        mats = {name: type("Material", (), {"name": name})() for name in spec["materials"]}
        mats.update(extra or {})
        coll = qa.FakeCollection()
        ctx = dict(bpy=bpy, scene=qa.Untouchable(), collection=coll, stage=stage, spec=spec,
                   materials=mats, lots=spec["example_lots"], root=qa.ROOT, exposure=-1.05)
        made = BUILD.build(ctx, **kw)
        return bpy, coll, made, mats

    def check(self, parts, coll, made, mats, bpy):
        groups = {}
        for p in parts:
            groups.setdefault(p["object"], []).append(p)
        self.assertEqual(coll.linked, made)
        self.assertEqual(len(made), len(groups))
        snap = []
        for obj in made:
            group = groups[obj.name]
            mesh = obj.data
            self.assertTrue(obj.name.startswith("02_") and mesh.name == obj.name)
            self.assertEqual(obj.location, group[0]["pivot"])
            self.assertEqual((obj["unit"], obj["role"]), ("02", group[0]["role"]))
            world = [tuple(a + b for a, b in zip(v, obj.location)) for v in mesh.verts]
            expect = [v for p in group for v in p["verts"]]
            self.assertEqual(len(world), len(expect))
            self.assertTrue(all(math.dist(a, b) < 1e-12 for a, b in zip(world, expect)))
            self.assertEqual(mesh.polygons.values["use_smooth"], [s for p in group for s in p["smooth"]])
            self.assertEqual(mesh.uv_layers[0].uv.values[0], "vector")
            self.assertEqual(len(mesh.uv_layers[0].uv.values[1]), 2 * sum(len(f) for f in mesh.faces))
            expected = {"glass": mats["glass"], "aluminum": mats["aluminum"]}.get(
                group[0]["material"], bpy.data.materials.get("02_epdm"))
            self.assertIs(mesh.materials[0], expected)
            self.assertTrue(mesh.updated)
            snap.append((obj.name, mesh.verts, mesh.faces, obj.location))
        return snap

    def test_build_with_stub_every_stage(self):
        snapshots = []
        for stage in STATES:
            bpy, coll, made, mats = self.run_build(stage)
            snapshots.append(self.check(PARTS, coll, made, mats, bpy))
            self.assertEqual(list(bpy.data.materials), ["02_epdm"])
            planes = [o for o in made if o["role"] == "glass"]
            self.assertTrue(planes and all(len(o.data.faces) == 1 for o in planes))
        self.assertTrue(all(s == snapshots[0] for s in snapshots))
        bpy, coll, made, mats = self.run_build("home", glass="section")
        self.check(SECTION_PARTS, coll, made, mats, bpy)
        self.assertTrue(all(len(o.data.faces) == 6 for o in made if o["role"] == "glass"))
        epdm = bpy.data.materials["02_epdm"]
        self.assertEqual(epdm.node_tree.nodes[0].inputs["Roughness"].default_value, 0.55)
        METRICS["build(ctx) with bpy stand-in"] = "%d objects per stage, identical in %s; glass='section' builds" % (
            len(made), ", ".join(STATES))

    def test_material_reuse_and_fallbacks(self):
        bpy = self.run_build("shell")[0]
        self.run_build("home", bpy=bpy)
        self.assertEqual(list(bpy.data.materials), ["02_epdm"])
        rubber = type("Material", (), {"name": "rubber"})()
        bpy, _, made, _ = self.run_build("finish", extra={"rubber": rubber})
        self.assertEqual(list(bpy.data.materials), [])
        self.assertIn(rubber, [o.data.materials[0] for o in made])
        bpy = self.run_build("drawing", bpy=qa.FakeBpy("empty"))[0]
        tree = bpy.data.materials["02_epdm"].node_tree
        self.assertEqual(sorted(n.type for n in tree.nodes), ["BSDF_PRINCIPLED", "OUTPUT_MATERIAL"])
        self.assertEqual(len(tree.links), 1)
        with self.assertRaises(ValueError):
            self.run_build("night")
        with self.assertRaises(ValueError):
            self.run_build("home", glass="both")

    def test_old_and_new_spec(self):
        """An older spec without continuity builds as in round 1; the round 2 values move the head."""
        old = copy.deepcopy(SPEC)
        old.pop("continuity", None)
        s = BUILD.section(old)
        self.assertEqual((s["glass_y"], s["mirror"]), ((-0.012, 0.012), old["room"]["z"][1]))
        bpy, coll, made, mats = self.run_build("shell", spec=old)
        self.assertEqual(len(made), len({p["object"] for p in PARTS}))
        new = copy.deepcopy(old)
        new["continuity"] = {"glass_y": [-0.012, 0.012], "soffit_z": 2.8}
        s = BUILD.section(new)
        self.assertEqual((s["glass_y"], s["mirror"]), ((-0.012, 0.012), 2.8))
        bad = copy.deepcopy(new)
        bad["continuity"]["glass_y"] = [-0.004, 0.004]
        with self.assertRaises(ValueError):
            BUILD.section(bad)

    def test_source_rules(self):
        src = (qa.HERE / "build.py").read_text(encoding="utf8")
        tree = ast.parse(src)
        imports = {a.name for n in ast.walk(tree) if isinstance(n, (ast.Import, ast.ImportFrom)) for a in n.names}
        attrs = {n.attr for n in ast.walk(tree) if isinstance(n, ast.Attribute)}
        names = {n.id for n in ast.walk(tree) if isinstance(n, ast.Name)}
        keys = {n.slice.value for n in ast.walk(tree)
                if isinstance(n, ast.Subscript) and isinstance(n.slice, ast.Constant)}
        self.assertEqual(imports, {"math"})
        self.assertFalse(attrs & {"ops", "context", "render", "world", "frame_set", "scene", "view_layer",
                                  "collections", "unlink", "remove", "view_settings"})
        # Round 3: the facade is one static mesh in every frame and state: no keys, drivers, frame
        # handlers or per-frame visibility, so nothing can hide it or move a sash by frame number.
        self.assertFalse(attrs & {"keyframe_insert", "driver_add", "animation_data", "animation_data_create",
                                  "hide_render", "hide_viewport", "visible_camera", "visible_glossy",
                                  "visible_transmission", "frame_current", "handlers", "frame_change_pre"})
        self.assertFalse(names & {"open", "exec", "eval", "__import__", "random"})
        self.assertFalse(keys & {"scene", "exposure"})
        self.assertIn('ctx["collection"].objects.link', src)


def tearDownModule():
    print("\n--- unit 02 metrics ---")
    for key, value in METRICS.items():
        print("%s: %s" % (key, value))


if __name__ == "__main__":
    unittest.main(verbosity=2)
