"""Screen-space estimate of the city reflected in the glass, for comparing variants.

No Blender and no real glass. Windows are projected with the contract camera through the
mirror y=0, reflected by LAYERS glass layers (Schlick, F0=0.04) and shown through an AgX Base
fit at the shot exposure over an assumed dark interior. Every number here is an estimate.

    python units/03-skyline/measure.py                         # this module, layout at 01 scale
    python units/03-skyline/measure.py --lots example --radiance 0.36
    git show e3aaf52:units/03-skyline/build.py > build/03-skyline/build_r1.py
    python units/03-skyline/measure.py --module build/03-skyline/build_r1.py --radiance 4.0
"""
import argparse
import importlib.util
import math
import random
import re
import statistics
import sys
from array import array
from pathlib import Path

sys.dont_write_bytecode = True
HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
FRAMES = (1, 115, 173, 250, 279)
WIDTH, HEIGHT = 1920, 1080
EXPOSURE = -1.05        # spec.continuity.exposure_ev, the unit assembly of core/proof.py
LAYERS = 2              # spec.continuity.glass_y: two optical layers, one response each
BACKGROUND = 0.03       # assumed scene-linear interior behind the reflection (dark concrete)
VISIBLE = 0.04          # display delta that reads as a light rectangle over that interior
GAP = 3                 # px at 1920: mullions this thin merge after downscaling to 960
HALO = 3.0              # dark disk around continuity.hero, in ball radii
GLOW = {"ceiling": 0.7, "lamp": 0.6, "tv": 0.35, "shop": 0.9, "curtain": 0.8,
        "strip": 0.75, "partition": 0.55, "amber": 0.6, "kitchen": 0.7, "side": 0.8}
SIDE_OPEN, SIDE_DIM = 0.45, 0.2  # side partition: the open part of the room, the part behind it


def load(path, name):
    spec = importlib.util.spec_from_file_location(name, str(path))
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


contract = load(ROOT / "core" / "contract.py", "contract_measure_03")
SPEC = contract.SPEC
HERO = SPEC.get("continuity", {}).get("hero", {"center": [3.40, 2.38, 1.34], "radius": 0.085})


def wide_layout(seed=7):
    """About 70 lots in six rows at the scale described for unit 01: street wall at y=-58,
    cross streets, rows as wide as the reflected view, low front row and rare towers."""
    r = random.Random(seed)
    lots, front = [], -58.0
    for row in range(6):
        depth = r.choice((26, 30, 34))
        reach = 4 + 0.69 * (abs(front - depth) + 1.86) * 1.125 * 1.15 + 12
        x = -reach
        while x < reach:
            end = min(reach, x + r.choice((64, 72, 80, 88)))
            while x < end - 10 - 2 * row:
                w = min(r.uniform(10 + 2 * row, 26 + 4 * row), end - x)
                if w < 8:
                    break
                tall = r.random() < (0.0, 0.06, 0.1, 0.14, 0.16, 0.12)[row]
                h = r.uniform(62, 104) if tall else (15, 22, 30, 38, 46, 54)[row] * r.uniform(0.7, 1.3)
                d = depth * r.uniform(0.55, 1.0)
                lots.append(dict(id=10000 * (row + 1) + len(lots), x=round(x + w / 2, 1), y=front - d / 2,
                                 width=round(w), depth=round(d), height=round(h)))
                x += w + r.uniform(1, 3)
            x = end + r.choice((14, 16, 18))
        front -= depth + r.choice((16, 20, 24))
    return lots


def project(frame, point, mirror=False):
    """Pixel position, origin top left; the same formula as core.contract.project."""
    x, y, z, shift = contract.pose(frame)
    px, py, pz = point
    depth = (-py if mirror else py) - y
    scale = SPEC["camera"]["lens"] / (depth * SPEC["camera"]["sensor"])
    return (0.5 - shift + (px - x) * scale) * WIDTH, (0.5 - (pz - z) * scale * 16 / 9) * HEIGHT


def agx(v):
    """AgX Base display value for scene-linear luminance (polynomial fit of the default curve)."""
    t = min(1.0, max(0.0, (math.log2(max(v, 1e-10)) + 12.47393) / 16.5))
    t2 = t * t
    t4 = t2 * t2
    return 15.5 * t4 * t2 - 40.14 * t4 * t + 31.96 * t4 - 6.868 * t2 * t + 0.4298 * t2 + 0.1191 * t - 0.00232


def reflectance(frame, point):
    """Glass layers at the angle between the camera ray and the pane normal (Schlick)."""
    x, y, z, _ = contract.pose(frame)
    dx, dy, dz = point[0] - x, -point[1] - y, point[2] - z
    c = dy / math.sqrt(dx * dx + dy * dy + dz * dz)
    return LAYERS * (0.04 + 0.96 * (1.0 - c) ** 5)


def delta(lum, refl, background=None):
    background = BACKGROUND if background is None else background
    k = 2.0 ** EXPOSURE
    return agx(k * (background + refl * lum)) - agx(k * background)


SKY = (0.037, 0.074, 0.152)     # world of core/proof.py: (0.12, 0.24, 0.49) x 0.31
SNOW = 0.45                      # ground albedo under that sky


def display(rgb, refl):
    """8-bit display colour of the reflection over the assumed interior (per-channel AgX fit)."""
    k = 2.0 ** EXPOSURE
    return bytes(max(0, min(255, int(round(255 * agx(k * (BACKGROUND + refl * c)))))) for c in rgb)


class Raster:
    """Code buffer (0 dark, 1 lit but faint, 2 reads as light), window ids and a schematic colour."""

    def __init__(self, sky_rgb, ground_rgb):
        horizon = HEIGHT // 2
        self.code = [bytearray(WIDTH) for _ in range(HEIGHT)]
        self.ids = [array("I", bytes(4 * WIDTH)) for _ in range(HEIGHT)]
        self.rgb = [bytearray((sky_rgb if j < horizon else ground_rgb) * WIDTH) for j in range(HEIGHT)]

    def poly(self, pts, code, wid, colour=b"\x00\x00\x00"):
        ys = [p[1] for p in pts]
        j0, j1 = max(0, math.ceil(min(ys) - 0.5)), min(HEIGHT, math.floor(max(ys) - 0.5) + 1)
        if j1 <= j0 or max(p[0] for p in pts) < 0 or min(p[0] for p in pts) > WIDTH:
            return
        n = len(pts)
        for j in range(j0, j1):
            yc = j + 0.5
            xs = []
            for k in range(n):
                (xa, ya), (xb, yb) = pts[k], pts[(k + 1) % n]
                if (ya <= yc < yb) or (yb <= yc < ya):
                    xs.append(xa + (yc - ya) * (xb - xa) / (yb - ya))
            if len(xs) < 2:
                continue
            i0, i1 = max(0, math.ceil(min(xs) - 0.5)), min(WIDTH, math.floor(max(xs) - 0.5) + 1)
            if i1 > i0:
                self.code[j][i0:i1] = bytes((code,)) * (i1 - i0)
                self.ids[j][i0:i1] = array("I", (wid,)) * (i1 - i0)
                self.rgb[j][3 * i0:3 * i1] = colour * (i1 - i0)

    def save(self, path):
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(b"P6 %d %d 255\n" % (WIDTH, HEIGHT) + b"".join(bytes(row) for row in self.rgb))


def ceiling_fraction(frame, point, normal_dist, w, depth):
    """Share of the opening height through which the lit ceiling is seen from the camera."""
    z_cam = contract.pose(frame)[2]
    slope = (point[2] - z_cam) / max(normal_dist, 1e-6)
    z_star = w.rz1 - slope * (w.reveal + depth)
    return min(1.0, max(0.0, (w.z1 - max(w.z0, z_star)) / (w.z1 - w.z0)))


def lum(c):
    return 0.2126 * c[0] + 0.7152 * c[1] + 0.0722 * c[2]


def colour(sky, w):
    """Window colour of luminance 1: the module's own function when it has one."""
    if getattr(w, "energy", None) is not None:          # merged cell of round three
        y = lum(w.energy)
        return tuple(c / y for c in w.energy) if y else (1.0, 1.0, 1.0)
    if hasattr(sky, "window_rgb"):
        rgb = sky.window_rgb(w)
        scale = w.power * getattr(w, "fade", 1.0)
        return tuple(c / scale for c in rgb) if scale else (1.0, 1.0, 1.0)
    return sky.kelvin_rgb(w.kelvin, w.tint)


def opening_pieces(sky, w, radiance, ceiling):
    """Lit parts of one opening as (s0, s1, z0, z1, scene luminance before the glass);
    ceiling(s0, s1, depth) gives the share of the opening height showing the lit ceiling
    from the viewpoint. A merged cell of round three is one flat piece with its own light."""
    if w.state == "dark":
        return []
    if getattr(w, "energy", None) is not None:
        return [(w.s0, w.s1, w.z0, w.z1, radiance * w.power)]
    light = radiance * w.power * getattr(w, "fade", 1.0)
    style = w.style
    s0, s1, z0, z1 = w.s0, w.s1, w.z0, w.z1
    out = []
    share = getattr(w, "share", 0.0)
    if share and (style == "side" or w.state != "curtain"):
        cut = s0 + abs(share) * (s1 - s0) if share > 0 else s1 - abs(share) * (s1 - s0)
        part = (s0, cut) if share > 0 else (cut, s1)
        s0, s1 = (cut, s1) if share > 0 else (s0, cut)
        if style == "side":            # the room behind the partition, then the open part
            out.append((part[0], part[1], z0, z1, light * SIDE_DIM * GLOW["side"]))
            out.append((s0, s1, z0, z1, light * SIDE_OPEN))
        else:
            out.append((part[0], part[1], z0, z1, light * GLOW["curtain"]))
    if style in ("strip", "partition", "side"):
        depth = getattr(sky, "PARTITION_DEPTH", 0.7) if style == "partition" else w.depth
        f = ceiling(s0, s1, depth)
        if f > 0:
            out.append((s0, s1, z1 - f * (z1 - z0), z1, light * GLOW[style]))
    else:
        out.append((s0, s1, z0, z1, light * GLOW.get(style, 0.6)))
    return out


def pieces(sky, b, w, frame, radiance, world, normal_dist):
    """Lit parts of one opening seen from the contract camera."""
    return opening_pieces(sky, w, radiance, lambda s0, s1, depth: ceiling_fraction(
        frame, world(0.5 * (s0 + s1), w.z1), normal_dist, w, depth))


def post_columns(frame):
    """Pixel columns hidden by the opaque posts in the glass plane (spec.panes.post_width)."""
    x, y, _, shift = contract.pose(frame)
    half = 0.5 * SPEC["panes"]["post_width"] * SPEC["camera"]["lens"] / (-y * SPEC["camera"]["sensor"]) * WIDTH
    out = []
    for edge in SPEC["panes"]["edges"]:
        centre = contract.screen_x(frame, edge) * WIDTH
        i0, i1 = max(0, int(math.floor(centre - half))), min(WIDTH, int(math.ceil(centre + half)))
        if i1 > i0:
            out.append((i0, i1))
    return out


def measure_frame(sky, city, frame, radiance, image=None, posts=False, keep=None):
    """Metrics of one frame; posts=True blanks the columns behind the posts, keep collects
    the raster and the window registry for the two-view analysis."""
    cam = contract.pose(frame)
    refl0 = LAYERS * 0.04
    facade_rgb = display((0.0, 0.0, 0.0), refl0)
    raster, registry = Raster(display(SKY, refl0), display(tuple(SNOW * c for c in SKY), refl0)), []
    order = sorted(((b.origin[1] + v.y1, b, vi, v) for b in city.buildings for vi, v in enumerate(b.volumes)),
                   key=lambda t: t[0])
    sizes, deltas = {}, {}
    for _, b, vi, v in order:
        ox, oy, oz = b.origin
        for side in ("left", "right", "front"):
            if side == "left" and not cam[0] < ox + v.x0:
                continue
            if side == "right" and not cam[0] > ox + v.x1:
                continue
            fr = sky._frame(v, side)

            def world(s, z, fr=fr):
                lx, ly, lz = sky._pt(fr, s, z)
                return lx + ox, ly + oy, lz + oz
            length = fr[3]
            outline = [project(frame, world(s, z), True) for s, z in ((0, v.z0), (length, v.z0),
                                                                       (length, v.z1), (0, v.z1))]
            if max(p[0] for p in outline) < 0 or min(p[0] for p in outline) > WIDTH:
                continue
            raster.poly(outline, 0, 1, facade_rgb)
            normal = abs(cam[0] - (ox + (v.x0 if side == "left" else v.x1))) if side != "front" else \
                -(oy + v.y1) - cam[1]
            for w in b.windows:
                if w.vol != vi or w.side != side:
                    continue
                quad = [project(frame, world(s, z), True) for s, z in ((w.s0, w.z0), (w.s1, w.z0),
                                                                        (w.s1, w.z1), (w.s0, w.z1))]
                if max(p[0] for p in quad) < 0 or min(p[0] for p in quad) > WIDTH:
                    continue
                if max(p[1] for p in quad) < 0 or min(p[1] for p in quad) > HEIGHT:
                    continue
                registry.append(w)
                wid = len(registry) + 1
                raster.poly(quad, 0, wid, facade_rgb)
                xs, ys = [p[0] for p in quad], [p[1] for p in quad]
                sizes[wid] = (max(xs) - min(xs), max(ys) - min(ys))
                best = 0.0
                tint = colour(sky, w) if w.state != "dark" else (0.0, 0.0, 0.0)
                for a0, a1, c0, c1, lum in pieces(sky, b, w, frame, radiance, world, normal):
                    centre = world(0.5 * (a0 + a1), 0.5 * (c0 + c1))
                    refl = reflectance(frame, centre)
                    d = delta(lum, refl)
                    best = max(best, d)
                    part = [project(frame, world(s, z), True) for s, z in ((a0, c0), (a1, c0), (a1, c1), (a0, c1))]
                    raster.poly(part, 2 if d >= VISIBLE else 1, wid, display(tuple(lum * c for c in tint), refl))
                if w.state != "dark":
                    deltas[wid] = best
    if posts:
        for i0, i1 in post_columns(frame):
            for j in range(HEIGHT):
                raster.code[j][i0:i1] = bytes(i1 - i0)
                raster.ids[j][i0:i1] = array("I", bytes(4 * (i1 - i0)))
                raster.rgb[j][3 * i0:3 * i1] = bytes(3 * (i1 - i0))
    if keep is not None:
        keep.update(raster=raster, registry=registry)
    if image is not None:
        raster.save(image)
    visible = set()
    for row in raster.ids:
        visible.update(row)
    lit = [wid for wid in visible if wid > 1 and registry[wid - 2].state != "dark"]
    widths = sorted(sizes[wid][0] for wid in lit) or [0.0]
    heights = sorted(sizes[wid][1] for wid in lit) or [0.0]

    def longest(pattern):
        best = (0, 0, 0)
        for j, row in enumerate(raster.code):
            for m in pattern.finditer(row):
                if m.end() - m.start() > best[0]:
                    best = (m.end() - m.start(), j, len(set(raster.ids[j][m.start():m.end()]) - {0, 1}))
        return best
    gap = b"{1,%d}" % GAP
    bright = longest(re.compile(rb"\x02+(?:[\x00\x01]" + gap + rb"\x02+)*"))
    lit_run = longest(re.compile(rb"[\x01\x02]+(?:\x00" + gap + rb"[\x01\x02]+)*"))
    band = lambda a, b_: sum(row.count(2) for row in raster.code[int(a * HEIGHT):int(b_ * HEIGHT)]) / \
        (WIDTH * (int(b_ * HEIGHT) - int(a * HEIGHT)))
    top_ids = set()
    for j in range(int(0.15 * HEIGHT)):
        top_ids.update(i for i, c in zip(raster.ids[j], raster.code[j]) if c)
    hx, hy = project(frame, HERO["center"])
    hr = HALO * HERO["radius"] * SPEC["camera"]["lens"] / ((HERO["center"][1] - cam[1]) * SPEC["camera"]["sensor"]) * WIDTH
    halo = halo_lit = None
    if -hr < hx < WIDTH + hr:
        halo = halo_lit = 0
        for j in range(max(0, int(hy - hr)), min(HEIGHT, int(hy + hr) + 1)):
            dy = j + 0.5 - hy
            half = math.sqrt(max(0.0, hr * hr - dy * dy))
            i0, i1 = max(0, int(hx - half)), min(WIDTH, int(hx + half) + 1)
            halo += raster.code[j][i0:i1].count(2)
            halo_lit += i1 - i0 - raster.code[j][i0:i1].count(0) if i1 > i0 else 0
    return dict(frame=frame, visible_lit=len(lit),
                win_px=(round(statistics.median(widths), 1), round(statistics.median(heights), 1)),
                win_px_p90=(round(widths[int(0.9 * (len(widths) - 1))], 1), round(heights[int(0.9 * (len(heights) - 1))], 1)),
                win_px_max=(round(widths[-1], 1), round(heights[-1], 1)),
                bright_run_px=bright[0], bright_run_windows=bright[2], bright_run_row=round(bright[1] / HEIGHT, 3),
                lit_run_px=lit_run[0], lit_run_windows=lit_run[2],
                bright_share=round(band(0, 1), 4), centre_band_share=round(band(0.35, 0.65), 4),
                top15_lit_windows=len(top_ids), top15_share=round(band(0, 0.15), 4),
                median_delta=round(statistics.median(deltas.values()), 3) if deltas else 0.0,
                halo_bright_px=halo, halo_lit_px=halo_lit)


def far_line(sky, city, radiance):
    """Window-to-facade display contrast and window saturation by mirrored depth (no frame)."""
    bins = {"<100 m": [], "100-200 m": [], ">200 m": []}
    refl = LAYERS * 0.04
    for b in city.buildings:
        haze = sky._haze_light(b) if hasattr(sky, "_haze_light") else None
        for w in b.windows:
            if w.state == "dark":
                continue
            v = b.volumes[w.vol]
            fr = sky._frame(v, w.side)
            local = sky._pt(fr, 0.5 * (w.s0 + w.s1), 0.5 * (w.z0 + w.z1))
            depth = -(local[1] + b.origin[1]) + 1.8
            tint = colour(sky, w)
            if getattr(w, "energy", None) is not None:
                rgb = tuple(radiance * c for c in w.energy)
            else:
                rgb = tuple(radiance * w.power * getattr(w, "fade", 1.0) * GLOW.get(w.style, 0.6) * c for c in tint)
            wall = haze(local) if haze else (0.0, 0.0, 0.0)
            contrast = delta(lum(rgb), refl, BACKGROUND + refl * lum(wall))
            sat = (max(tint) - min(tint)) / max(tint)
            key = "<100 m" if depth < 100 else "100-200 m" if depth < 200 else ">200 m"
            bins[key].append((contrast, sat))
    return {k: (len(v), round(statistics.median(c for c, _ in v), 3) if v else None,
                round(statistics.median(s for _, s in v), 3) if v else None) for k, v in bins.items()}


def run(module_path, lots_name, radiance, frames, image_dir=None):
    sky = load(module_path, "skyline_measure_" + Path(module_path).stem)
    lots = wide_layout() if lots_name == "wide" else SPEC["example_lots"]
    if hasattr(sky, "make_viewer"):
        city = sky.plan_city(lots, SPEC["seed"], sky.view_range(SPEC, ROOT), viewer=sky.make_viewer(SPEC, ROOT))
    else:
        city = sky.plan_city(lots, SPEC["seed"], sky.view_range(SPEC, ROOT))
    if radiance is None:
        radiance = sky.WINDOW_RADIANCE
    rows = [dict(far_line=far_line(sky, city, radiance))]
    for f in frames:
        image = None if image_dir is None else image_dir / ("%s_%s_%g_f%03d.ppm" % (Path(module_path).stem, lots_name,
                                                                                    radiance, f))
        rows.append(measure_frame(sky, city, f, radiance, image))
    return radiance, rows


def main():
    global LAYERS, BACKGROUND
    parser = argparse.ArgumentParser()
    parser.add_argument("--module", type=Path, default=HERE / "build.py")
    parser.add_argument("--lots", choices=("wide", "example"), default="wide")
    parser.add_argument("--radiance", type=float)
    parser.add_argument("--layers", type=int, default=LAYERS)
    parser.add_argument("--background", type=float, default=BACKGROUND)
    parser.add_argument("--image", action="store_true", help="schematic PPM per frame in build/03-skyline/")
    parser.add_argument("--frames", type=int, nargs="+", default=list(FRAMES))
    args = parser.parse_args()
    LAYERS, BACKGROUND = args.layers, args.background
    radiance, rows = run(args.module, args.lots, args.radiance, args.frames,
                         ROOT / "build" / "03-skyline" if args.image else None)
    print("estimate | module %s | lots %s | radiance %g | layers %d | EV %g | background %g | %dx%d"
          % (args.module.name, args.lots, radiance, LAYERS, EXPOSURE, BACKGROUND, WIDTH, HEIGHT))
    for row in rows:
        print(row)


if __name__ == "__main__":
    main()
