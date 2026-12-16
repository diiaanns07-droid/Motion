"""Reflected view of the city for unit 01: exact nearest-first visibility per screen column.

    python units/01-layout/view.py            # round 1 against round 2, review frames and 288 frames

The camera has zero roll and yaw, so a screen column is a vertical plane through the mirrored
camera, and every lot box crosses it in one depth interval. Its visible part is the near edge
of that interval, from the roof edge down to the ground. Every box stands on the ground and
rises above the camera, so a farther box shows only where it rises above all nearer ones:
sorting by entry depth and stacking gives the exact view of the column, the nearest house
first. Roofs lie above the camera and appear only as the silhouette edge. Screen coordinates
follow core.contract.project: u by width, v by height, origin top left. The mirror is one
glass layer of spec.continuity. Everything here projects lot boxes; it is not a render.
"""
import importlib.util
import json
import math
import statistics
import sys
from pathlib import Path

sys.dont_write_bytecode = True
HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
ASPECT = 16 / 9
BAND = ((0.30, 0.70), (0.25, 0.55))     # central band of the frame: u range, v range
FRAMES = (81, 115, 173, 208, 250, 279)  # frames of the round-2 review
START = range(1, 82)                    # opening of the shot, before the first post crossing
HERO_RING = 2.0                         # vicinity of the hero ball, in ball radii
BINS = 64


def _load(path, name):
    loader = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(loader)
    loader.loader.exec_module(module)
    return module


L = _load(HERE / "layout.py", "unit_01_layout_view")


def edges(lot):
    return (lot["x"] - lot["width"] / 2, lot["x"] + lot["width"] / 2,
            lot["y"] - lot["depth"] / 2, lot["y"] + lot["depth"] / 2)


class View:
    """Reflection of the lots in one glass layer, seen from the camera pose of one frame."""

    def __init__(self, spec, lots, pose, glass_y=0.0):
        self.x, self.y, self.z, self.shift = pose
        cam = spec["camera"]
        self.k = cam["sensor"] / cam["lens"]
        self.kv = cam["lens"] * ASPECT / cam["sensor"]
        self.base = 2 * glass_y - self.y          # mirrored depth of a point at y is base - y
        self.ground = L.continuity(spec)["ground_z"]
        self.row = {lot["id"]: lot["id"] // 10000 - 1 for lot in lots}
        self.boxes, self.bins = [], [[] for _ in range(BINS)]
        for lot in lots:
            x0, x1, y0, y1 = edges(lot)
            slopes = [(px - self.x) / (self.base - py) for px in (x0, x1) for py in (y0, y1)]
            u0, u1 = self.u(min(slopes)), self.u(max(slopes))
            box = (u0, u1, x0, x1, self.base - y1, self.base - y0, lot["id"], self.ground + lot["height"])
            self.boxes.append(box)
            for b in range(self._bin(u0), self._bin(u1) + 1):
                self.bins[b].append(box)

    def _bin(self, u):
        return min(BINS - 1, max(0, int((u + 0.5) / 2 * BINS)))

    def u(self, slope):
        return slope / self.k + 0.5 - self.shift

    def v(self, depth, z):
        return 0.5 - (z - self.z) * self.kv / depth

    def column(self, u):
        """Visible building pieces of column u as (v_top, v_bottom, depth, id, face), nearest first.

        Below the first piece the column shows ground, above the last one sky.
        """
        s = (u - 0.5 + self.shift) * self.k
        hits = []
        for u0, u1, x0, x1, near, far, ident, roof in self.bins[self._bin(u)]:
            if not u0 <= u <= u1:
                continue
            if s:
                a, b = (x0 - self.x) / s, (x1 - self.x) / s
                lo, hi = min(a, b), max(a, b)
            else:
                lo, hi = -math.inf, math.inf
            d_in, d_out = max(near, lo), min(far, hi)
            if d_in > d_out or d_in <= 0:
                continue
            face = "front" if d_in == near else ("east" if s < 0 else "west")
            hits.append((d_in, ident, face, roof))
        hits.sort()
        pieces, top = [], 1.0
        for depth, ident, face, roof in hits:
            v_top, v_bottom = self.v(depth, roof), self.v(depth, self.ground)
            upper = min(top, v_bottom)
            if v_top < upper:
                pieces.append((max(0.0, v_top), min(1.0, upper), depth, ident, face))
                top = v_top
            if top <= 0:
                break
        return pieces


def columns(n):
    return [(i + 0.5) / n for i in range(n)]


def band_share(view, n=384, band=BAND):
    """Share of the band covered by row 0 and by any house, nearest surfaces only, and the
    (depth, length) of every visible piece in it."""
    (u0, u1), (v0, v1) = band
    cols = [u for u in columns(n) if u0 <= u <= u1]
    area = len(cols) * (v1 - v0)
    first = built = 0.0
    depths = []
    for u in cols:
        for a, b, depth, ident, _ in view.column(u):
            part = max(0.0, min(b, v1) - max(a, v0))
            if part:
                built += part
                depths.append((depth, part))
                if view.row[ident] == 0:
                    first += part
    return first / area, built / area, depths


def one_scale_share(depths, tolerance=0.05):
    """Largest share of the built band whose depth stays within ±tolerance of one value."""
    total = sum(p for _, p in depths)
    if not total:
        return 0.0
    ordered = sorted(depths)
    best = 0.0
    for centre, _ in ordered:
        best = max(best, sum(p for d, p in ordered if abs(d - centre) <= tolerance * centre))
    return best / total


def quantile(pairs, q):
    pairs = sorted(pairs)
    goal, acc = q * sum(p for _, p in pairs), 0.0
    for value, weight in pairs:
        acc += weight
        if acc >= goal:
            return value
    return pairs[-1][0]


def contrast(view, n=192):
    """Near/far scale ratio of the whole frame: depth quantile 0.9 over 0.1 of visible houses."""
    _, _, depths = band_share(view, n, ((0.0, 1.0), (0.0, 1.0)))
    return quantile(depths, 0.9) / quantile(depths, 0.1)


def hero_disc(spec, pose):
    """Screen centre and radius (in frame widths) of the hero ball seen directly through glass."""
    hx, hy, hz = L.continuity(spec)["hero"]["center"]
    x, y, z, shift = pose
    cam = spec["camera"]
    scale = cam["lens"] / ((hy - y) * cam["sensor"])
    return (0.5 - shift + (hx - x) * scale, 0.5 - (hz - z) * scale * ASPECT,
            L.continuity(spec)["hero"]["radius"] * scale)


def hero_vicinity(view, spec, pose, ring=HERO_RING, n=4096):
    """Nearest visible face, median depth and row-0 share within ring radii of the ball, or
    None while the ball is outside the frame."""
    uc, vc, r = hero_disc(spec, pose)
    ru, rv = ring * r, ring * r * ASPECT
    area = first = 0.0
    depths = []
    for i in range(int((uc - ru) * n), int((uc + ru) * n) + 1):
        u = (i + 0.5) / n
        t = (u - uc) / ru
        if not 0 <= u <= 1 or abs(t) > 1:
            continue
        half = rv * math.sqrt(1 - t * t)
        lo, hi = max(0.0, vc - half), min(1.0, vc + half)
        if hi <= lo:
            continue
        area += hi - lo
        for a, b, depth, ident, _ in view.column(u):
            part = max(0.0, min(b, hi) - max(a, lo))
            if part:
                depths.append((depth, part))
                if view.row[ident] == 0:
                    first += part
    if not area:
        return None
    return {"uv": (uc, vc), "nearest": min(d for d, _ in depths) if depths else None,
            "median": quantile(depths, 0.5) if depths else None, "row0": first / area}


def silhouettes(view, n=384, band=BAND[0]):
    """Steps between neighbouring nearest-house silhouettes across the band, in frame height.

    In every column the nearest house draws the roofline seen against whatever lies behind it;
    a column that switches to another house adds one step, the jump of that roofline.
    """
    steps, last = [], None
    for u in columns(n):
        if not band[0] <= u <= band[1]:
            continue
        pieces = view.column(u)
        current = (pieces[0][3], pieces[0][0]) if pieces else (None, 0.5)
        if last and current[0] != last[0]:
            steps.append(abs(current[1] - last[1]))
        last = current
    return steps


def metrics(spec, lots, frame, path=None, glass_y=0.0, n=384):
    path = path or L.camera_path(spec)
    view = View(spec, lots, path[frame - 1], glass_y)
    first, built, depths = band_share(view, n)
    return {"frame": frame, "row0": first, "built": built, "one_scale": one_scale_share(depths),
            "steps": silhouettes(view, n), "hero": hero_vicinity(view, spec, path[frame - 1]),
            "contrast": contrast(view)}


def sweep(spec, lots, path=None, glass_y=0.0, n=128):
    """Metrics of every frame of the shot at a coarser column count."""
    path = path or L.camera_path(spec)
    return {f: metrics(spec, lots, f, path, glass_y, n) for f in range(1, len(path) + 1)}


def _row(m):
    h, steps = m["hero"], m["steps"]
    hero = ("ball outside the frame" if h is None else
            f"{h['nearest']:5.1f} m, median {h['median']:5.1f} m, row 0 {h['row0']:4.0%}")
    return (f"{m['frame']:5} | {m['row0']:6.1%} | {m['one_scale']:6.1%} | "
            f"{len(steps):2} steps, mean {statistics.mean(steps) if steps else 0:.3f}, "
            f"max {max(steps) if steps else 0:.3f} | {hero}")


def report(spec):
    path = L.camera_path(spec)
    plans = {"round 1": L.layout(spec, variant=1), "round 2": L.layout(spec, variant=2)}
    for name, lots in plans.items():
        print(f"\n{name}: {len(lots)} lots | band u {BAND[0]}, v {BAND[1]} | hero ring {HERO_RING} radii")
        print("frame | row 0  | 1 scale | neighbour silhouettes            | nearest visible face at the ball")
        for f in FRAMES:
            print(_row(metrics(spec, lots, f, path)))
        full = sweep(spec, lots, path)
        share = [m["row0"] for m in full.values()]
        hero = [m["hero"]["nearest"] for m in full.values() if m["hero"] and m["hero"]["nearest"]]
        start = min(full[f]["contrast"] for f in START)
        print(f"288 frames: row 0 in band {min(share):.1%} ... {max(share):.1%}, mean {statistics.mean(share):.1%}; "
              f"ball in frame {len(hero)} frames, nearest face {min(hero):.1f} ... {max(hero):.1f} m; "
              f"start contrast min {start:.2f}")
    spread = 0.0
    for f in FRAMES:
        values = [metrics(spec, plans["round 2"], f, path, g) for g in L.continuity(spec)["glass_y"]]
        spread = max(spread, abs(values[0]["row0"] - values[1]["row0"]))
    print(f"\nglass layers {L.continuity(spec)['glass_y']}: largest row-0 share difference {spread:.4%}")


if __name__ == "__main__":
    report(json.loads((ROOT / "spec" / "shot.json").read_text(encoding="utf8")))
