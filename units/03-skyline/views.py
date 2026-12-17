"""Two views of one city (round 3): the flat glazing and the gold ornament.

View 1 is the contract camera mirrored in the pane y=0 at 960x540 (measure.py raster), with
the opaque posts blanked. View 2 is the close-up camera of spec.continuity (frames 289-432):
every pixel of the ornament sends core.extension.reflection_ray (the same formulas below when
that file is absent on the first-round base) out through the glazing, past the posts, into
a panorama of the city drawn from the ornament centre in painter's order, so the first row
hides what stands behind it. Pixel corners are traced too and the panorama energy under each
pixel footprint is integrated, so windows smaller than a pixel still count by energy.

Everything here is an estimate: no Blender, no glass material, no tree branches.

    python units/03-skyline/views.py                       # this module, layout at 01 scale
    python units/03-skyline/views.py --module build/03-skyline/build_r2.py
    python units/03-skyline/views.py --hero-rule full      # A/B: round-two darkening, same city
    python units/03-skyline/views.py --drawing             # openings on the drawing lines, 110-122
    python units/03-skyline/views.py --cues                # round 4: the two depth groups, before/after
"""
import argparse
import math
import statistics
import sys
import time
from array import array
from pathlib import Path

sys.dont_write_bytecode = True
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import measure                                    # noqa: E402  (sibling tool, same folder)

SPEC, contract = measure.SPEC, measure.contract
CONT = SPEC.get("continuity", {})
HERO = tuple(CONT.get("hero", measure.HERO)["center"])
HERO_R = float(CONT.get("hero", measure.HERO)["radius"])
MARKS = {"hold": 288, "closeup_last": 432}
MARKS.update(CONT.get("marks", {}))
CLOSEUP = {"end_xyz": (3.465, 1.842, 1.36), "end_lens_mm": 51.0, "arc_xz": (-0.30, 0.09)}
CLOSEUP.update(CONT.get("closeup", {}))
GLASS_TOP = float(CONT.get("soffit_z", 2.80))       # glazing height seen from inside
FLAT_FRAMES = (115, 173, 250, 279)
BALL_FRAMES = (372, 408, 432)
W, H = 960, 540
SPOT = (0.47, 0.47)                                # free spot for the coordinator at 432
SPOT_R = 0.012                                     # radius in frame widths (build.SPOT_R)
EYE_BAND = 0.02                                    # eye-level band: +-11 px in view 1, +-1.1 deg in view 2
TRANS, BALL_R = 0.85, 0.8                          # two panes in transmission, gold mirror
CELL = 0.002                                       # panorama cell in tangent units
PAN = (-3.6, 0.7, -0.6, 0.75)                      # a0, a1, b0, b1 of the panorama plane


def _dot(a, b):
    return a[0] * b[0] + a[1] * b[1] + a[2] * b[2]


def _unit(v):
    n = math.sqrt(_dot(v, v))
    return (v[0] / n, v[1] / n, v[2] / n)


def _cross(a, b):
    return (a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0])


def camera_at(frame):
    """Eye, forward, shift and lens: the formulas of round three (core/extension.py)."""
    hold, last = MARKS["hold"], MARKS["closeup_last"]
    x, y, z, shift = contract.pose(min(frame, hold))
    lens = SPEC["camera"]["lens"]
    if frame <= hold:
        return (x, y, z), (0.0, 1.0, 0.0), shift, lens
    start, end = (x, y, z), tuple(CLOSEUP["end_xyz"])
    t = (frame - hold) / (last - hold)
    u = t * t * t * (10 + t * (6 * t - 15))
    d0, d1 = math.dist(start, HERO), math.dist(end, HERO)
    p = (d0 - d0 * math.exp(math.log(d1 / d0) * u)) / (d0 - d1)
    bend = math.sin(math.pi * p) ** 2
    dx, dz = CLOSEUP["arc_xz"]
    eye = tuple(a + (b - a) * p for a, b in zip(start, end))
    eye = (eye[0] + dx * bend, eye[1], eye[2] + dz * bend)
    blend = 1 - (1 - u) ** 4
    look = _unit(tuple(h - e for h, e in zip(HERO, eye)))
    forward = _unit(tuple(a + (b - a) * blend for a, b in zip((0.0, 1.0, 0.0), look)))
    return eye, forward, shift * (1 - blend), lens + (CLOSEUP["end_lens_mm"] - lens) * u


def project_uv(frame, point):
    eye, forward, shift, lens = camera_at(frame)
    right = _unit(_cross(forward, (0.0, 0.0, 1.0)))
    up = _cross(right, forward)
    delta = tuple(p - e for p, e in zip(point, eye))
    scale = lens / (SPEC["camera"]["sensor"] * _dot(forward, delta))
    return 0.5 - shift + _dot(right, delta) * scale, 0.5 - _dot(up, delta) * scale * 16 / 9


def reflection_ray(frame, u, v, basis=None):
    """Hit point and reflected direction on the perfect sphere, or None off the sphere."""
    eye, forward, shift, lens = basis or camera_at(frame)
    right = _unit(_cross(forward, (0.0, 0.0, 1.0)))
    up = _cross(right, forward)
    s = SPEC["camera"]["sensor"] / lens
    inc = _unit(tuple(a + s * ((u - 0.5 + shift) * b + (0.5 - v) * c * 9 / 16)
                      for a, b, c in zip(forward, right, up)))
    off = tuple(e - h for e, h in zip(eye, HERO))
    b = _dot(inc, off)
    disc = b * b - _dot(off, off) + HERO_R ** 2
    if disc < 0 or b >= 0:
        return None
    k = -b - math.sqrt(disc)
    hit = tuple(e + k * d for e, d in zip(eye, inc))
    n = _unit(tuple(p - h for p, h in zip(hit, HERO)))
    dn = _dot(inc, n)
    return hit, tuple(d - 2 * dn * x for d, x in zip(inc, n))


def through_glass(hit, d):
    """Exit point on the pane y=0, or 'room', 'frame' or 'post'."""
    if d[1] >= -1e-9:
        return "room"
    t = -hit[1] / d[1]
    gx, gz = hit[0] + t * d[0], hit[2] + t * d[2]
    edges, half = SPEC["panes"]["edges"], 0.5 * SPEC["panes"]["post_width"]
    if not (edges[0] + half < gx < edges[-1] - half and 0.0 < gz < GLASS_TOP):
        return "frame"
    if any(abs(gx - e) < half for e in edges):
        return "post"
    return (gx, 0.0, gz)


KIT = 1 << 30                                      # owner flag of a roof kit face


class Panorama:
    """The city seen from the ornament centre through a pinhole facing -Y."""

    def __init__(self, sky, city, radiance, tags=None):
        a0, a1, b0, b1 = PAN
        self.w, self.h = int(round((a1 - a0) / CELL)), int(round((b1 - b0) / CELL))
        self.code = [bytearray(self.w) for _ in range(self.h)]
        self.ids = [array("I", bytes(4 * self.w)) for _ in range(self.h)]
        horizon = (b1 - 0.0) / CELL
        sky_l = 0.2126 * measure.SKY[0] + 0.7152 * measure.SKY[1] + 0.0722 * measure.SKY[2]
        self.bg = [[sky_l if j < horizon else measure.SNOW * sky_l] * self.w for j in range(self.h)]
        self.win = [[0.0] * self.w for _ in range(self.h)]
        self.registry, self.energy = [], {}
        self.owner = [array("I", bytes(4 * self.w)) for _ in range(self.h)]   # volume + 1, kit marked
        self.tags = tags or {}                       # id(window) -> group number, nearer cells overwrite
        self.tagmap = [bytearray(self.w) for _ in range(self.h)]
        self.volumes, self._owner = [], 0
        order = [(b.origin[1] + v.y1, b, vi, v) for b in city.buildings for vi, v in enumerate(b.volumes)]
        for b in city.buildings:
            for item in b.roof:
                kind, cx, cy, z, q = item
                hx, hy = sky.ROOF_KIT[kind] if q % 2 == 0 else sky.ROOF_KIT[kind][::-1]
                order.append((b.origin[1] + cy + hy, b, -1, (kind, cx, hx, cy + hy, z)))
        order.sort(key=lambda t: (t[0], t[2]))
        for _, b, vi, v in order:
            ox, oy, oz = b.origin
            if vi < 0:                              # roof kit: its face towards the ornament
                kind, cx, hx, y, z = v
                top = max(p[2] for p in sky.kit_mesh(kind)[0].verts)
                self.volumes.append((b, -1, HERO[1] - oy - y))
                self._owner = len(self.volumes) | KIT
                self.fill([(ox + cx - hx, oy + y, oz + z), (ox + cx + hx, oy + y, oz + z),
                           (ox + cx + hx, oy + y, oz + z + top), (ox + cx - hx, oy + y, oz + z + top)], 0, 1, 0.0, 0.0)
                continue
            haze = sky._haze_light(b) if hasattr(sky, "_haze_light") else None
            for side in ("left", "right", "front"):
                if side == "left" and not HERO[0] < ox + v.x0:
                    continue
                if side == "right" and not HERO[0] > ox + v.x1:
                    continue
                fr = sky._frame(v, side)

                def world(s, z, fr=fr):
                    lx, ly, lz = sky._pt(fr, s, z)
                    return lx + ox, ly + oy, lz + oz
                length = fr[3]
                wall = 0.0
                if haze:
                    c = haze(sky._pt(fr, 0.5 * length, 0.5 * (v.z0 + v.z1)))
                    wall = 0.2126 * c[0] + 0.7152 * c[1] + 0.0722 * c[2]
                self.volumes.append((b, vi, HERO[1] - oy - v.y1))
                self._owner = len(self.volumes)
                self.fill([world(s, z) for s, z in ((0, v.z0), (length, v.z0), (length, v.z1), (0, v.z1))],
                          0, 1, wall, 0.0)
                normal = abs(HERO[0] - (ox + (v.x0 if side == "left" else v.x1))) if side != "front" else \
                    HERO[1] - (oy + v.y1)
                for w in b.windows:
                    if w.vol != vi or w.side != side:
                        continue
                    self.registry.append((b, w))
                    wid = len(self.registry) + 1
                    tag = self.tags.get(id(w), 0)
                    self.fill([world(s, z) for s, z in ((w.s0, w.z0), (w.s1, w.z0), (w.s1, w.z1), (w.s0, w.z1))],
                              0, wid, 0.0, 0.0, tag)
                    total = 0.0
                    for a0_, a1_, c0, c1, lum in self.pieces(sky, w, world, normal, radiance):
                        d = measure.delta(TRANS * BALL_R * lum, 1.0, 0.0) if lum else 0.0
                        self.fill([world(s, z) for s, z in ((a0_, c0), (a1_, c0), (a1_, c1), (a0_, c1))],
                                  2 if d >= measure.VISIBLE else 1, wid, 0.0, lum, tag)
                        total += lum * (a1_ - a0_) * (c1 - c0)
                    self.energy[wid] = total
        self.sat_bg, self.sat_win = self._integral(self.bg), self._integral(self.win)
        self.sat_tag = {t: self._integral([[x if g == t else 0.0 for x, g in zip(row, marks)]
                                           for row, marks in zip(self.win, self.tagmap)])
                        for t in sorted(set(self.tags.values()))}

    def plane(self, p):
        depth = HERO[1] - p[1]
        a, b = (p[0] - HERO[0]) / depth, (p[2] - HERO[2]) / depth
        return (a - PAN[0]) / CELL, (PAN[3] - b) / CELL

    def fill(self, corners, code, wid, bg, win, tag=0):
        pts = [self.plane(p) for p in corners]
        ys = [p[1] for p in pts]
        j0, j1 = max(0, math.ceil(min(ys) - 0.5)), min(self.h, math.floor(max(ys) - 0.5) + 1)
        count = 0
        for j in range(j0, j1):
            yc, xs = j + 0.5, []
            for k in range(len(pts)):
                (xa, ya), (xb, yb) = pts[k], pts[(k + 1) % len(pts)]
                if (ya <= yc < yb) or (yb <= yc < ya):
                    xs.append(xa + (yc - ya) * (xb - xa) / (yb - ya))
            if len(xs) < 2:
                continue
            i0, i1 = max(0, math.ceil(min(xs) - 0.5)), min(self.w, math.floor(max(xs) - 0.5) + 1)
            if i1 > i0:
                self.code[j][i0:i1] = bytes((code,)) * (i1 - i0)
                self.ids[j][i0:i1] = array("I", (wid,)) * (i1 - i0)
                self.owner[j][i0:i1] = array("I", (self._owner,)) * (i1 - i0)
                self.bg[j][i0:i1] = [bg] * (i1 - i0)
                self.win[j][i0:i1] = [win] * (i1 - i0)
                self.tagmap[j][i0:i1] = bytes((tag,)) * (i1 - i0)
                count += i1 - i0
        return count

    @staticmethod
    def pieces(sky, w, world, normal, radiance):
        """Lit parts of an opening seen from the ornament (ceiling bands from its height)."""
        def ceiling(s0, s1, depth):
            slope = (world(0.5 * (s0 + s1), w.z1)[2] - HERO[2]) / max(normal, 1e-6)
            z_star = w.rz1 - slope * (w.reveal + depth)
            return min(1.0, max(0.0, (w.z1 - max(w.z0, z_star)) / (w.z1 - w.z0)))
        return measure.opening_pieces(sky, w, radiance, ceiling)

    def _integral(self, layer):
        sat = [[0.0] * (self.w + 1) for _ in range(self.h + 1)]
        for j in range(self.h):
            row, above, cur = layer[j], sat[j], sat[j + 1]
            acc = 0.0
            for i in range(self.w):
                acc += row[i]
                cur[i + 1] = above[i + 1] + acc
        return sat

    def mean(self, x0, y0, x1, y1, tags=False):
        """Mean background and mean window light under a pixel footprint (energy preserving);
        with tags, the mean light of every tagged group follows."""
        x0, x1 = max(0, min(self.w, int(math.floor(x0)))), max(0, min(self.w, int(math.ceil(x1))))
        y0, y1 = max(0, min(self.h, int(math.floor(y0)))), max(0, min(self.h, int(math.ceil(y1))))
        if x1 <= x0 or y1 <= y0:
            return None
        area = (x1 - x0) * (y1 - y0)
        sats = [self.sat_bg, self.sat_win] + ([self.sat_tag[t] for t in sorted(self.sat_tag)] if tags else [])
        return tuple((s[y1][x1] - s[y0][x1] - s[y1][x0] + s[y0][x0]) / area for s in sats)

    def visible(self):
        """Window ids seen from the ornament through the glazing (posts and frame excluded)."""
        out = set()
        edges, half = SPEC["panes"]["edges"], 0.5 * SPEC["panes"]["post_width"]
        for j in range(self.h):
            b = PAN[3] - (j + 0.5) * CELL
            gz = HERO[2] + b * HERO[1]
            if not 0.0 < gz < GLASS_TOP:
                continue
            ids = self.ids[j]
            for i in range(self.w):
                wid = ids[i]
                if wid < 2:
                    continue
                gx = HERO[0] + (PAN[0] + (i + 0.5) * CELL) * HERO[1]
                if edges[0] + half < gx < edges[-1] - half and all(abs(gx - e) >= half for e in edges):
                    out.add(wid)
        return out


def skyline(pan, frame=None):
    """Roof silhouette against the sky as the ornament sees it through the glazing.

    Per panorama column inside the clear glazing: the top elevation of the city and what
    forms it (a parapet or a roof kit, near or far plane). Steps and flat runs are given in
    pixels of the ornament on the last close-up frame (magnification at its centre)."""
    frame = frame or MARKS["closeup_last"]
    eye = camera_at(frame)[0]
    r_px = math.tan(math.asin(HERO_R / math.dist(eye, HERO))) * camera_at(frame)[3] / SPEC["camera"]["sensor"] * W
    px_per_cell = 0.5 * r_px * CELL                     # px per radian at the centre x radians per cell
    edges, half = SPEC["panes"]["edges"], 0.5 * SPEC["panes"]["post_width"]
    b_top = (GLASS_TOP - HERO[2]) / HERO[1]
    j_glass = max(0, int(math.ceil((PAN[3] - b_top) / CELL)))
    tops = []
    for i in range(pan.w):
        gx = HERO[0] + (PAN[0] + (i + 0.5) * CELL) * HERO[1]
        if not (edges[0] + half < gx < edges[-1] - half) or any(abs(gx - e) < half for e in edges):
            tops.append(None)
            continue
        for j in range(j_glass, pan.h):
            if pan.ids[j][i]:
                tops.append((j, pan.owner[j][i]))
                break
        else:
            tops.append(None)
    cols = [t for t in tops if t]
    if not cols:
        return {}
    kit = sum(1 for _, o in cols if o & KIT)
    near = sum(1 for _, o in cols if pan.volumes[(o & ~KIT) - 1][2] < 160.0)
    steps, flat, run = 0, 0, 0
    for a, c in zip(tops, tops[1:]):
        if a and c and abs(a[0] - c[0]) * px_per_cell < 0.5:
            run += 1
            flat = max(flat, run)
        else:
            run = 0
            if a and c:
                steps += 1
    clipped = sum(1 for j, _ in cols if j == j_glass)
    return dict(columns=len(cols), from_kit=round(kit / len(cols), 3), from_near=round(near / len(cols), 3),
                steps=steps, longest_flat_px=round(flat * px_per_cell, 1),
                at_glass_top=round(clipped / len(cols), 3),
                mean_elevation_deg=round(math.degrees(math.atan(statistics.mean(PAN[3] - (j + 0.5) * CELL
                                                                                for j, _ in cols))), 2))


def ball_frame(pan, frame, spot=False):
    """Ornament pixels of one close-up frame: city energy, bright groups, the free spot."""
    basis = camera_at(frame)
    cu, cv = project_uv(frame, HERO)
    eye = basis[0]
    radius = math.asin(HERO_R / math.dist(eye, HERO))
    r_px = math.tan(radius) * basis[3] / SPEC["camera"]["sensor"] * W
    i0, i1 = max(0, int(cu * W - r_px) - 2), min(W, int(cu * W + r_px) + 3)
    j0, j1 = max(0, int(cv * H - r_px) - 2), min(H, int(cv * H + r_px) + 3)
    corners = {}
    for j in range(j0, j1 + 1):
        for i in range(i0, i1 + 1):
            ray = reflection_ray(frame, i / W, j / H, basis)
            if ray:
                d = ray[1]
                corners[(i, j)] = pan.plane((HERO[0] + d[0], HERO[1] + d[1], HERO[2] + d[2])) if d[1] < -1e-6 else None
    bright, lit, city, energy, kinds = set(), 0, 0, 0.0, {}
    eye_band = set()
    k_exp = 2.0 ** measure.EXPOSURE * TRANS * BALL_R
    for j in range(j0, j1):
        for i in range(i0, i1):
            ray = reflection_ray(frame, (i + 0.5) / W, (j + 0.5) / H, basis)
            if not ray:
                continue
            exit_ = through_glass(*ray)
            if isinstance(exit_, str):
                kinds[exit_] = kinds.get(exit_, 0) + 1
                continue
            quad = [corners.get(c) for c in ((i, j), (i + 1, j), (i, j + 1), (i + 1, j + 1))]
            quad = [q for q in quad if q]
            if not quad:
                continue
            m = pan.mean(min(q[0] for q in quad), min(q[1] for q in quad),
                         max(q[0] for q in quad) + 1e-9, max(q[1] for q in quad) + 1e-9)
            if m is None:
                continue
            city += 1
            energy += m[1]
            d = measure.agx(k_exp * (m[0] + m[1])) - measure.agx(k_exp * m[0])
            if d >= measure.VISIBLE:
                bright.add((i, j))
                if abs(ray[1][2]) < EYE_BAND:
                    eye_band.add((i, j))
            if d >= 0.01:
                lit += 1
    groups = _components(bright)
    largest = max(groups, key=len) if groups else []
    eye_groups = _components(eye_band)
    out = dict(frame=frame, ball_px=round(r_px, 1), city_px=city, energy=round(energy, 3), bright_px=len(bright),
               lit_px=lit, largest_group_px=len(largest), groups=len(groups), blocked=kinds,
               largest_group_box=_box(largest), eye_band_bright_px=len(eye_band),
               eye_band_widest_px=max((_box(g)[0] for g in eye_groups), default=0))
    if spot:
        sx, sy, sr = SPOT[0] * W, SPOT[1] * H, SPOT_R * W
        out["spot_bright_px"] = sum(1 for i, j in bright if (i + 0.5 - sx) ** 2 + (j + 0.5 - sy) ** 2 <= sr * sr)
    return out


def _components(pixels):
    seen, groups = set(), []
    for p in pixels:
        if p in seen:
            continue
        stack, group = [p], []
        seen.add(p)
        while stack:
            i, j = stack.pop()
            group.append((i, j))
            for q in ((i + 1, j), (i - 1, j), (i, j + 1), (i, j - 1), (i + 1, j + 1), (i - 1, j - 1),
                      (i + 1, j - 1), (i - 1, j + 1)):
                if q in pixels and q not in seen:
                    seen.add(q)
                    stack.append(q)
        groups.append(group)
    return groups


def _box(group):
    if not group:
        return (0, 0)
    return (max(i for i, _ in group) - min(i for i, _ in group) + 1, max(j for _, j in group) - min(j for _, j in group) + 1)


def flat_frames(sky, city, radiance, frames=FLAT_FRAMES):
    """View 1 at 960x540 with posts: visible windows and bright groups per frame."""
    measure.WIDTH, measure.HEIGHT = W, H
    measure.GAP = 2
    rows, seen = [], {}
    for f in frames:
        keep = {}
        row = measure.measure_frame(sky, city, f, radiance, posts=True, keep=keep)
        raster, registry = keep["raster"], keep["registry"]
        ids = set()
        for line in raster.ids:
            ids.update(line)
        visible = [registry[i - 2] for i in ids if i > 1]
        bright = {(i, j) for j, line in enumerate(raster.code) for i, c in enumerate(line) if c == 2}
        groups = _components(bright)
        largest = max(groups, key=len) if groups else []
        for w in visible:
            seen[id(w)] = w
        band = int(EYE_BAND * W)
        eye = {(i, j) for i, j in bright if abs(j + 0.5 - 0.5 * H) <= band}
        rows.append(dict(frame=f, visible=len(visible), dark_share=round(sum(w.state == "dark" for w in visible) /
                                                                             max(1, len(visible)), 3),
                         largest_group_px=len(largest), largest_group_box=_box(largest),
                         bright_px=len(bright), longest_run_px=row["bright_run_px"], centre=row["centre_band_share"],
                         eye_band_bright_px=len(eye), eye_band_widest_px=max((_box(g)[0] for g in _components(eye)),
                                                                             default=0),
                         top15_lit_windows=row["top15_lit_windows"],
                         halo_bright_px=row["halo_bright_px"], halo_lit_px=row["halo_lit_px"]))
    return rows, seen


def analyse(sky, city, radiance, ball_frames=BALL_FRAMES, stability=range(408, 433)):
    t0 = time.time()
    flat, seen1 = flat_frames(sky, city, radiance)
    pan = Panorama(sky, city, radiance)
    v2 = {id(pan.registry[i - 2][1]): pan.registry[i - 2][1] for i in pan.visible()}
    only2 = [w for k, w in v2.items() if k not in seen1]
    both = [w for k, w in v2.items() if k in seen1]
    ball = [ball_frame(pan, f, spot=(f == MARKS["closeup_last"])) for f in ball_frames]
    steady = [ball_frame(pan, f) for f in stability]
    jumps = []
    for a, b in zip(steady, steady[1:]):
        jumps.append(abs(b["energy"] / max(1, b["city_px"]) - a["energy"] / max(1, a["city_px"])) /
                     max(1e-9, a["energy"] / max(1, a["city_px"])))
    rules = {}
    for name, group in (("view1", seen1.values()), ("view2", v2.values())):
        for w in group:
            key = getattr(w, "rule", "") or ("merged" if getattr(w, "energy", None) is not None else "")
            if key:
                rules.setdefault(name, {}).setdefault(key, [0, 0])[w.state != "dark"] += 1
    summary = dict(view1_windows=len(seen1), view2_windows=len(v2), both=len(both), only_view2=len(only2),
                   only_view2_lit=sum(w.state != "dark" for w in only2),
                   lit_view1=sum(w.state != "dark" for w in seen1.values()),
                   lit_view2=sum(w.state != "dark" for w in v2.values()),
                   rules_dark_lit=rules, staged_in_both=sum(1 for w in both if getattr(w, "rule", "") == "stage"),
                   dark_share_view1=round(sum(w.state == "dark" for w in seen1.values()) / max(1, len(seen1)), 3),
                   dark_share_view2=round(sum(w.state == "dark" for w in v2.values()) / max(1, len(v2)), 3),
                   stability_max_step=round(max(jumps), 4) if jumps else None,
                   stability_bright_px=(min(r["bright_px"] for r in steady), max(r["bright_px"] for r in steady)),
                   skyline=skyline(pan), seconds=round(time.time() - t0, 1))
    return summary, flat, ball, steady


def cue_frame(pan, frame):
    """Round 4: footprint, energy and relative intensity of every tagged group in the
    ornament on one frame. Relative intensity: mean window light over the group pixels
    divided by the median window light of the other lit city pixels (scene-linear, the
    same frame and panorama); delta: display difference over the pixel's own background."""
    basis = camera_at(frame)
    cu, cv = project_uv(frame, HERO)
    r_px = math.tan(math.asin(HERO_R / math.dist(basis[0], HERO))) * basis[3] / SPEC["camera"]["sensor"] * W
    i0, i1 = max(0, int(cu * W - r_px) - 2), min(W, int(cu * W + r_px) + 3)
    j0, j1 = max(0, int(cv * H - r_px) - 2), min(H, int(cv * H + r_px) + 3)
    corners = {}
    for j in range(j0, j1 + 1):
        for i in range(i0, i1 + 1):
            ray = reflection_ray(frame, i / W, j / H, basis)
            if ray and ray[1][1] < -1e-6:
                d = ray[1]
                corners[(i, j)] = pan.plane((HERO[0] + d[0], HERO[1] + d[1], HERO[2] + d[2]))
    k_exp = 2.0 ** measure.EXPOSURE * TRANS * BALL_R
    tags = sorted(pan.sat_tag)
    groups, others = {t: [] for t in tags}, []
    for j in range(j0, j1):
        for i in range(i0, i1):
            ray = reflection_ray(frame, (i + 0.5) / W, (j + 0.5) / H, basis)
            if not ray or isinstance(through_glass(*ray), str):
                continue
            quad = [corners.get(c) for c in ((i, j), (i + 1, j), (i, j + 1), (i + 1, j + 1))]
            quad = [q for q in quad if q]
            if not quad:
                continue
            m = pan.mean(min(q[0] for q in quad), min(q[1] for q in quad),
                         max(q[0] for q in quad) + 1e-9, max(q[1] for q in quad) + 1e-9, tags=True)
            if m is None:
                continue
            bg, win, own = m[0], m[1], m[2:]
            delta = measure.agx(k_exp * (bg + win)) - measure.agx(k_exp * bg)
            for t, x in zip(tags, own):
                if x > 1e-9:
                    groups[t].append((i, j, x, delta))
            rest = win - sum(own)
            if rest > 1e-6:
                others.append(rest)
    median = statistics.median(others) if others else 0.0
    out = {}
    for t, px in groups.items():
        if not px:
            out[t] = dict(px=0)
            continue
        light = [x for _, _, x, _ in px]
        out[t] = dict(px=len(px), box=_box([(i, j) for i, j, _, _ in px]), energy=round(sum(light), 4),
                      mean=round(statistics.mean(light), 4), rel=round(statistics.mean(light) / median, 2) if median else None,
                      peak_delta=round(max(d for *_, d in px), 3))
    return out, round(median, 4), round(r_px, 1)


def cue_report(sky, lots, radiance):
    """Round 4 acceptance numbers: the two depth groups before and after the cue pass, in the
    ornament on the cue frames and in the flat reflection on 115 and 279...288."""
    viewer = sky.make_viewer(SPEC, measure.ROOT)
    view = sky.view_range(SPEC, measure.ROOT)
    after = sky.plan_city(lots, SPEC["seed"], view, viewer=viewer)
    keep = sky._depth_cues
    sky._depth_cues = lambda *a, **k: []
    try:
        before = sky.plan_city(lots, SPEC["seed"], view, viewer=viewer)
    finally:
        sky._depth_cues = keep
    key = lambda b, w: (str(b.id), w.vol, w.side, w.floor, w.col, round(w.s0, 4), w.kind)
    groups = {}
    for b in after.buildings:
        for w in b.windows:
            if getattr(w, "rule", "") == "cue":
                groups.setdefault(2 if w.kind == "stair" else 1, []).append((b, w))
    rows = {"report": [line for line in after.report if line.startswith("cue")]}
    if not groups:
        return rows
    old = {key(b, w): (b, w) for b in before.buildings for w in b.windows}
    for name, city, pick in (("before", before, lambda b, w: old[key(b, w)]), ("after", after, lambda b, w: (b, w))):
        tags = {id(pick(b, w)[1]): t for t, members in groups.items() for b, w in members}
        pan = Panorama(sky, city, radiance, tags)
        for f in getattr(sky, "CUE_FRAMES", (384, 408, 420, 432)):
            stats, median, r_px = cue_frame(pan, f)
            rows.setdefault("ball", []).append((name, f, r_px, median, stats))
        for t, members in groups.items():
            ws = [pick(b, w) for b, w in members]
            rows.setdefault("light", []).append((name, t, [(round(w.kelvin), round(w.power, 2), w.state, w.style,
                                                            round(getattr(w, "share", 0.0), 2), round(w.depth, 2))
                                                           for _, w in ws]))
        rows.setdefault("faces", []).append((name, city.faces, {str(b.id): sky.estimate_faces(b) for b in
                                                                {id(b): b for t in groups for b, _ in groups[t]}.values()}))
    halo, label = sky._halo_samples(viewer), sky.label_box(viewer)
    measure.WIDTH, measure.HEIGHT = W, H
    for t, members in groups.items():
        for b, w in members:
            corners = sky._window_corners(b, w)
            sizes = {}
            for f in (115, 279, 288):
                uv = [viewer.project(f, c) for c in corners[:4]]
                sizes[f] = (round((max(u for u, _ in uv) - min(u for u, _ in uv)) * W, 1),
                            round((max(v for _, v in uv) - min(v for _, v in uv)) * H, 1))
            near_halo = min(math.hypot(min(max(u, min(p[0] for p in uvs)), max(p[0] for p in uvs)) - u,
                                       (min(max(v, min(p[1] for p in uvs)), max(p[1] for p in uvs)) - v) / (16 / 9)) / rad
                            for f, u, v, rad in halo if 279 <= f <= 288
                            for uvs in [[viewer.project(f, c) for c in corners[:4]]])
            rows.setdefault("flat", []).append(dict(group=t, lot=b.id, kind=w.kind, floor=w.floor,
                                                    centre=tuple(round(x, 2) for x in corners[4]),
                                                    distance=round(math.dist(corners[4], HERO), 1),
                                                    mirrored_depth=round(-corners[4][1] - contract.pose(115)[1], 1),
                                                    px_960=sizes, on_label_115=sky._on_label(viewer, label, corners[:4]),
                                                    halo_279_288_radii=round(near_halo, 2)))
    for name, city in (("before", before), ("after", after)):
        for f in (279, 288):
            row = measure.measure_frame(sky, city, f, radiance, posts=True)
            rows.setdefault("halo", []).append((name, f, row["halo_bright_px"], row["halo_lit_px"]))
    return rows


def full_darkening(sky):
    """Round-two hero rule on a round-three module: every group projected inside the halo
    disk on any frame 1...288 goes dark (the A/B reference of round three)."""
    def rule(buildings, viewer, seed=0):
        aspect, samples = 16.0 / 9.0, []
        for f in range(1, viewer.frames + 1):
            u, v = viewer.project(f, viewer.hero, mirror=False)
            rad = sky.HERO_HALO * viewer.hero_r * viewer.k / (viewer.hero[1] - viewer.poses[f - 1][1])
            if -rad < u < 1.0 + rad:
                samples.append((f, u, v, rad))
        count = 0
        for b in buildings:
            marked = []
            for w in b.windows:
                if w.state == "dark":
                    continue
                corners = sky._window_corners(b, w)[:4]
                for f, u, v, rad in samples:
                    uv = [viewer.project(f, c) for c in corners]
                    us, vs = [p[0] for p in uv], [p[1] for p in uv]
                    du = max(min(us) - u, 0.0, u - max(us))
                    dv = max(min(vs) - v, 0.0, v - max(vs)) / aspect
                    if du * du + dv * dv <= rad * rad:
                        marked.append(w)
                        break
            for x in sky._groups(b, marked):
                count += x.state != "dark"
                sky._dark(x)
                x.rule = "hero"
        return count, count
    sky._hero_calm = rule


def drawing_report(sky, city, viewer, radiance):
    """Lit openings that the flat reflection shows on the island outline or the stone cheek
    inside the drawing pane while the drawing is read, with their display delta at 115."""
    lines = sky.drawing_lines(viewer)
    names = ["stone cheek"] + ["island"] * (len(lines) - 1)
    boxes, rows = sky._boxes(city.buildings), {}
    lo, hi = getattr(sky, "DRAWING_READ", (110, 122))
    for f in range(lo, hi + 1):
        span = contract.spans(f).get("drawing")
        if not span:
            continue
        segs = [(viewer.project(f, p, False), viewer.project(f, q, False)) for p, q in lines]
        for b in city.buildings:
            for w in b.windows:
                if w.state == "dark" and getattr(w, "rule", "") != "drawing":
                    continue
                corners = sky._window_corners(b, w)
                uv = [viewer.project(f, p) for p in corners[:4]]
                box = (max(min(p[0] for p in uv) - 2 / W, span[0]), min(p[1] for p in uv) - 2 / H,
                       min(max(p[0] for p in uv) + 2 / W, span[1]), max(p[1] for p in uv) + 2 / H)
                hit = [n for n, (p, q) in zip(names, segs) if box[0] < box[2] and sky._segment_box(p, q, box)]
                if hit and any(sky._seen_flat(viewer, f, p, boxes, (id(b), w.vol)) for p in corners):
                    row = rows.setdefault(id(w), [b, w, set(), []])
                    row[2].update(hit)
                    row[3].append(f)
    out = []
    for b, w, hit, frames in rows.values():
        quad = [measure.project(115, p, True) for p in sky._window_corners(b, w)[:4]]
        light = radiance * w.power * w.fade * measure.GLOW.get(w.style, 0.6) if w.state != "dark" else 0.0
        refl = measure.reflectance(115, sky._window_corners(b, w)[4])
        out.append(dict(lot=b.id, kind=w.kind, floor=w.floor, side=w.side, frames=(min(frames), max(frames)),
                        lines=sorted(hit), rule=getattr(w, "rule", "") or "-", power=round(w.power, 2),
                        uv115=(round(sum(p[0] for p in quad) / 4 / measure.WIDTH, 3),
                               round(sum(p[1] for p in quad) / 4 / measure.HEIGHT, 3)),
                        delta115=round(measure.delta(light, refl), 3)))
    return sorted(out, key=lambda r: (str(r["lot"]), r["floor"], r["uv115"]))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--module", type=Path, default=HERE / "build.py")
    parser.add_argument("--lots", choices=("wide", "example"), default="wide")
    parser.add_argument("--radiance", type=float)
    parser.add_argument("--hero-rule", choices=("module", "full"), default="module",
                        help="full: round-two darkening behind the hero on this module (A/B)")
    parser.add_argument("--drawing", action="store_true", help="only list openings on the drawing lines")
    parser.add_argument("--cues", action="store_true", help="round 4: the two depth groups before and after")
    args = parser.parse_args()
    sky = measure.load(args.module, "skyline_views_" + args.module.stem)
    if args.hero_rule == "full":
        full_darkening(sky)
    if args.cues:
        lots = measure.wide_layout() if args.lots == "wide" else SPEC["example_lots"]
        radiance = sky.WINDOW_RADIANCE if args.radiance is None else args.radiance
        print("estimate | module %s | lots %s | radiance %g | %dx%d | EV %g | seed %d | cue frames %s"
              % (args.module.name, args.lots, radiance, W, H, measure.EXPOSURE, SPEC["seed"],
                 getattr(sky, "CUE_FRAMES", None)))
        for name, rows in cue_report(sky, lots, radiance).items():
            for row in rows:
                print(name, row)
        return
    lots = measure.wide_layout() if args.lots == "wide" else SPEC["example_lots"]
    t0 = time.time()
    if hasattr(sky, "make_viewer"):
        city = sky.plan_city(lots, SPEC["seed"], sky.view_range(SPEC, measure.ROOT),
                             viewer=sky.make_viewer(SPEC, measure.ROOT))
    else:
        city = sky.plan_city(lots, SPEC["seed"], sky.view_range(SPEC, measure.ROOT))
    plan_s = time.time() - t0
    radiance = sky.WINDOW_RADIANCE if args.radiance is None else args.radiance
    for line in city.report:
        if line.split(":")[0] in ("hero", "spot", "stage", "drawing", "merge"):
            print("plan", line)
    if args.drawing:
        measure.WIDTH, measure.HEIGHT = W, H
        for row in drawing_report(sky, city, sky.make_viewer(SPEC, measure.ROOT), radiance):
            print("drawing", row)
        return
    summary, flat, ball, steady = analyse(sky, city, radiance)
    print("estimate | module %s | lots %s | radiance %g | %dx%d | EV %g | seed %d | plan %.2f s"
          % (args.module.name, args.lots, radiance, W, H, measure.EXPOSURE, SPEC["seed"], plan_s))
    print("summary", summary)
    for row in flat:
        print("view1", row)
    for row in ball:
        print("view2", row)


if __name__ == "__main__":
    main()
