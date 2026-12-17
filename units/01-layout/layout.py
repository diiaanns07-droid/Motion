"""01 · City grid: deterministic abstract blocks behind the camera, seen only in the glass.

layout(spec) returns [{id, x, y, width, depth, height}] in metres, the format of
spec["example_lots"]. Pivot convention: (x, y) is the centre of the footprint at street
level, width runs along X (parallel to the facade), depth along Y, height goes up from the
street. The street level itself belongs to the street (04) and is not part of this contract.

Plan from the facade outwards (y decreasing):

    street domain of 04 (y -55 ... -8) | pavement | row 0 | corridor | row 1 | ... | closed row

Rows are street walls parallel to the facade: every front facade of a row lies on one build
line facing the camera. Cross streets run along Y with the same axes in every open row, so
each corridor meets them in real intersections. The farthest row is closed: it is split at
block midpoints instead, so each cross street ends at a building and no sight line leaves
the city. Rows extend to the planar reflection of the camera frustum over the whole shot
plus a margin, in whole blocks. All footprint edges lie on a 1 m grid, and all variation
comes from keyed hashes of spec["seed"]: a lot never depends on call order, stage, platform
or PYTHONHASHSEED. Ids encode the grid address, 10000*(row+1) + 100*(column+50) + slot.

Round 2 (variant 2, the default) keeps the build line, the rows, the ids and the six fields
and changes the visible intervals of row 0 only. Beside the reflected line of sight to
spec.continuity.hero at the hero frames it leaves one open passage to row 1 and pushes the
lots around it back by two different setbacks: the corner lot deep, the second lot east of
the passage shallow, the first lot east of it stays on the build line for the near scale.
variant=1 rebuilds the round-1 plan exactly. Street edge, build line, ground level, glass
layers and the hero come from spec.continuity, with FALLBACK for a historical spec.

Round 3 checked the city reflected in the hero ball during the close-up (view.sphere_view)
and deepened the corner setback from 14 to 16 m, which lowers that roof below the local
accent of frame 432; ROUND2_SETBACKS rebuilds the round-2 plan exactly.

Round 4 measured the far plane in the ball (view.screening_summary). Raising two second-row
houses (SECOND_ROW_CANDIDATE) fixes a one- or two-pixel line of the second row at 372 and 384
but costs the direct view, so the geometry stays that of round 3 and the check is kept.
"""
import hashlib
import importlib.util
import math
from pathlib import Path

STREET_FAR = -55.0        # far edge of the street domain owned by 04
CLEARANCE = 3.0           # pavement between that domain and the first street wall
BUILD_LINE = STREET_FAR - CLEARANCE
ROWS = 6                  # five open rows and the closed backdrop row
ROW_DEPTHS = (26, 30, 34)           # block depth along Y
CORRIDORS = (16, 20, 24)            # street corridor between rows, along Y
BLOCK_LENGTHS = (64, 72, 80, 88)    # block length along X, shared by every row
CROSS_WIDTHS = (14, 16, 18)         # cross street width along X
PHASE = -20               # axis of cross street 0, off the centre of the reflected view
SLITS = (1, 3)            # dark gap between neighbouring buildings
FRONTAGE = tuple((10 + 2 * k, 26 + 4 * k) for k in range(ROWS))   # building width per row
MIN_DEPTH = 10
DEPTH_SHARE = (0.55, 1.0)           # building depth as a share of the block depth
COVERAGE = (0.62, 0.86)             # built share of every block area
ROW_HEIGHT = (15, 22, 30, 38, 46, 54)              # mean height per row, low street wall first
TOWER_CHANCE = (0.0, 0.06, 0.10, 0.14, 0.16, 0.12)
TOWERS = (62, 104)        # tower height range, independent of the block so it never clips
HEIGHTS = (9, 110)
MARGIN = (0.15, 12.0)     # relative and absolute margin around the reflected view
KEYS = ("id", "x", "y", "width", "depth", "height")
VARIANT = 2               # 1 rebuilds the round-1 plan exactly, 2 opens row 0 for the hero view
HERO_FRAMES = (250, 279, 288)       # frames of the line of sight to continuity.hero
PASSAGE = 10              # width of the one open passage through row 0
PASSAGE_MARGIN = 2        # clear metres between that line of sight and the passage west wall
SETBACKS = (16, 0, 6)     # lot west of the passage (the corner lot), first and second lot east
ROUND2_SETBACKS = (14, 0, 6)        # round-2 plan, rebuilt exactly with plan(spec, setbacks=...)
# Round 4 candidate, tested and not applied: the two second-row houses behind the near facade
# east of the passage raised to these heights (metres, footprints unchanged). It keeps the second
# row visible above that facade in the hero ball, but narrows the far plane of the direct view;
# plan(spec, lift=SECOND_ROW_CANDIDATE) rebuilds it for the check in view.py and the tests.
SECOND_ROW_CANDIDATE = {25002: 34.0, 25003: 32.0}

assert all(hi >= 2 * lo + SLITS[1] for lo, hi in FRONTAGE)
assert all(n % 2 == 0 for n in BLOCK_LENGTHS + CROSS_WIDTHS)

# spec.continuity of the round-2 base; a historical spec without it falls back to these values.
FALLBACK = {"street": {"street_end_y": -55.0, "first_front_y": -58.0, "road_z": -0.45, "curb": 0.15},
            "glass_y": [-0.012, 0.012],
            "hero": {"center": [3.40, 2.38, 1.34], "radius": 0.085}}

_contract = None


def continuity(spec):
    """Street edge, first facade line, ground level, glass layers and hero ball of the shot."""
    given = spec.get("continuity") or {}
    street = dict(FALLBACK["street"], **given.get("street", {}))
    return {"street_end_y": float(street["street_end_y"]),
            "first_front_y": float(street["first_front_y"]),
            "ground_z": round(street["road_z"] + street["curb"], 6),
            "glass_y": [float(g) for g in given.get("glass_y", FALLBACK["glass_y"])],
            "hero": dict(FALLBACK["hero"], **given.get("hero", {}))}


def _unit(seed, *key):
    """Uniform value in [0, 1) addressed by a key, independent of any call order."""
    text = "/".join(["01-layout", str(seed)] + [str(part) for part in key])
    digest = hashlib.blake2b(text.encode("utf8"), digest_size=8).digest()
    return int.from_bytes(digest, "big") / 2.0 ** 64


def _pick(seed, options, *key):
    return options[int(_unit(seed, *key) * len(options))]


def _between(seed, lo, hi, *key):
    return lo + int(_unit(seed, *key) * (hi - lo + 1))


def camera_path(spec):
    """Camera pose for every frame, from core.contract.pose as the shot contract requires."""
    global _contract
    if _contract is None:
        path = Path(__file__).resolve().parents[2] / "core" / "contract.py"
        loader = importlib.util.spec_from_file_location("unit_01_contract", path)
        module = importlib.util.module_from_spec(loader)
        loader.loader.exec_module(module)
        _contract = module
    return [_contract.pose(f) for f in range(1, spec["frames"] + 1)]


def reach(spec, y, path=None):
    """Largest |x| shown at depth y < 0 by the reflection in the glass plane y=0, whole shot.

    The mirror image of a point (x, y) is (x, -y), so its depth in front of the camera is
    -y - camera_y and its screen position follows the same lens and shift as core.contract.
    """
    path = path or camera_path(spec)
    k = spec["camera"]["sensor"] / spec["camera"]["lens"]
    return max(max(abs(x + (s - 0.5) * (-y - cy) * k), abs(x + (s + 0.5) * (-y - cy) * k))
               for x, cy, _, s in path)


def _rows(seed, front=BUILD_LINE):
    rows = []
    for k in range(ROWS):
        depth = _pick(seed, ROW_DEPTHS, "row", k, "depth")
        rows.append({"row": k, "front": front, "back": front - depth, "closed": k == ROWS - 1})
        front -= depth + _pick(seed, CORRIDORS, "row", k, "corridor")
    return rows


def _crossings(seed, extent):
    """Cross streets along Y, numbered from the one at PHASE, covering x in [-extent, extent]."""
    width = lambda j: _pick(seed, CROSS_WIDTHS, "cross", j)
    length = lambda j: _pick(seed, BLOCK_LENGTHS, "block", j)
    axes, j = {0: float(PHASE)}, 0
    while axes[j] < extent + max(BLOCK_LENGTHS):
        axes[j + 1] = axes[j] + width(j) / 2 + length(j) + width(j + 1) / 2
        j += 1
    j = 0
    while axes[j] > -extent - max(BLOCK_LENGTHS):
        axes[j - 1] = axes[j] - width(j) / 2 - length(j - 1) - width(j - 1) / 2
        j -= 1
    return [{"cross": j, "x0": axes[j] - width(j) / 2, "x1": axes[j] + width(j) / 2}
            for j in sorted(axes)]


def _spans(crossings, closed):
    """(column, x0, x1, cross street or None) of every block. Open rows stop at cross streets;
    the closed row is split at block midpoints, so its column j closes cross street j."""
    pairs = list(zip(crossings, crossings[1:]))
    if not closed:
        return [(a["cross"], a["x1"], b["x0"], None) for a, b in pairs]
    mids = [(a["x1"] + b["x0"]) / 2 for a, b in pairs]
    gap = SLITS[1] - 1
    return [(b["cross"], m0 + gap / 2, m1 - gap / 2, b)
            for (_, b), m0, m1 in zip(pairs, mids, mids[1:])]


def _frontage(seed, key, length, wmin, wmax, least=1):
    """Split a frontage into (start, width) lots with slits, flush with both ends.

    The lot count follows the length, at least `least` where the length allows, so the grain
    stays even from block to block; seeded weights share the remaining metres between the
    lots within [wmin, wmax].
    """
    assert length == int(length) >= wmin
    length, (s0, s1) = int(length), SLITS
    n = max(least, round((length + 2) / ((wmin + wmax) / 2 + 2)))
    n = max(1, min(max(n, math.ceil((length + s1) / (wmax + s1))), (length + s0) // (wmin + s0)))
    slits = [_between(seed, s0, s1, *key, i, "slit") for i in range(n - 1)]
    i = 0
    while n > 1 and length - sum(slits) > n * wmax:
        slits[i % (n - 1)] = min(s1, slits[i % (n - 1)] + 1)
        i += 1
    while n > 1 and length - sum(slits) < n * wmin:
        slits[i % (n - 1)] = max(s0, slits[i % (n - 1)] - 1)
        i += 1
    spare = length - sum(slits) - n * wmin
    weights = [0.5 + _unit(seed, *key, i, "width") for i in range(n)]
    share = [spare * w / sum(weights) for w in weights]
    extra = [int(s) for s in share]
    for i in sorted(range(n), key=lambda i: (extra[i] - share[i], i))[:spare - sum(extra)]:
        extra[i] += 1
    while max(extra) > wmax - wmin:
        extra[max(range(n), key=lambda i: (extra[i], -i))] -= 1
        extra[min(range(n), key=lambda i: (extra[i], i))] += 1
    lots, start = [], 0
    for i, e in enumerate(extra):
        lots.append((float(start), float(wmin + e)))
        start += wmin + e + (slits[i] if i < n - 1 else 0)
    assert start == length
    return lots


def _closed_frontage(seed, key, length, x0, street, wmin, wmax):
    """Closed-row frontage: one building spans the whole cross street it terminates, the
    frontage left and right of it is split as usual."""
    left, right = (_between(seed, 2, 6, *key, side) for side in ("left", "right"))
    short = wmin - (street["x1"] - street["x0"] + left + right)
    if short > 0:
        left, right = left + short // 2, right + short - short // 2
    a, b = street["x0"] - left - x0, street["x1"] + right - x0
    assert b - a <= wmax
    gaps = [_between(seed, SLITS[0], SLITS[1], *key, side, "slit") for side in ("left", "right")]
    before = _frontage(seed, key + ("left",), a - gaps[0], wmin, wmax)
    after = _frontage(seed, key + ("right",), length - b - gaps[1], wmin, wmax)
    return before + [(a, b - a)] + [(b + gaps[1] + s, w) for s, w in after]


def _depths(seed, key, widths, block_depth, length, caps=None):
    """Seeded depths, then the smallest integer corrections that keep the block coverage
    inside COVERAGE, so built density stays even from block to block. A setback lot is
    capped at the block depth behind its own facade."""
    caps = caps or [block_depth] * len(widths)
    lo, hi = DEPTH_SHARE
    depths = [max(MIN_DEPTH, min(cap, round(block_depth * (lo + (hi - lo) * _unit(seed, *key, i, "depth")))))
              for i, cap in enumerate(caps)]
    area = length * block_depth
    built = lambda: sum(w * d for w, d in zip(widths, depths)) / area
    grow = lambda: [i for i in range(len(depths)) if depths[i] < caps[i]]
    while built() < COVERAGE[0] and grow():
        depths[min(grow(), key=lambda i: (depths[i], i))] += 1
    while built() > COVERAGE[1] and max(depths) > MIN_DEPTH:
        depths[max(range(len(depths)), key=lambda i: (depths[i], -i))] -= 1
    return depths


def hero_sight(spec, path=None):
    """Camera x, camera y and plan slope of the line of sight to the hero ball per hero frame.

    The reflection that overlaps the ball on screen shares its column, so in plan it leaves the
    mirrored camera with the slope of the direct ray, (hero_x - x) / (hero_y - y).
    """
    path = path or camera_path(spec)
    hx, hy, _ = continuity(spec)["hero"]["center"]
    return {f: (path[f - 1][0], path[f - 1][1], (hx - path[f - 1][0]) / (hy - path[f - 1][1]))
            for f in HERO_FRAMES if f <= len(path)}


def hero_passage(spec, row, path=None):
    """Preferred and latest west edge of the passage through row 0, or None without hero frames.

    At the first hero frame the line of sight to the ball crosses row 0 between its build line
    and its back, in both glass layers. The passage prefers to start PASSAGE_MARGIN west of that
    crossing on the 1 m grid, so the ball sits at the west side of the opening, and may move
    east until the crossing itself, never past it.
    """
    sight = hero_sight(spec, path)
    if not sight:
        return None
    x, y, slope = sight[min(sight)]
    crossing = [x + slope * (2 * g - edge - y)
                for g in continuity(spec)["glass_y"] for edge in (row["front"], row["back"])]
    latest = float(math.floor(min(crossing)))
    return latest - PASSAGE_MARGIN, latest


def _fit_passage(wanted, x0, x1, wmin):
    """Passage inside the block [x0, x1] with room for a lot west and two lots east of it."""
    if not wanted:
        return None
    west = max(wanted[0], x0 + wmin)
    if west > wanted[1] or west + PASSAGE + 2 * wmin + SLITS[1] > x1:
        return None
    return west, west + PASSAGE


def _passage_frontage(seed, key, x0, x1, passage, wmin, wmax):
    """Frontage of the block that holds the passage: lots west and east of it, open between,
    at least two east of it for the two setbacks. Returns the lots and the index of the
    first lot east of the passage."""
    west = _frontage(seed, key + ("west",), passage[0] - x0, wmin, wmax)
    east = _frontage(seed, key + ("east",), x1 - passage[1], wmin, wmax, least=2)
    return west + [(passage[1] - x0 + s, w) for s, w in east], len(west)


def _height(seed, k, j, i, corner):
    """Block character times lot variation, a raised corner at intersections, rare towers."""
    base = ROW_HEIGHT[k] * (0.72 + 0.6 * _unit(seed, "block", k, j, "height"))
    height = base * (0.8 + 0.4 * _unit(seed, "lot", k, j, i, "height")) * (1.12 if corner else 1.0)
    if _unit(seed, "lot", k, j, i, "tower") < TOWER_CHANCE[k]:
        tower = TOWERS[0] + (TOWERS[1] - TOWERS[0]) * _unit(seed, "lot", k, j, i, "tower height")
        height = max(height, tower)
    return float(max(HEIGHTS[0], min(HEIGHTS[1], round(height))))


def plan(spec, variant=VARIANT, setbacks=SETBACKS, order=None, lift=None):
    """Rows, cross streets, blocks, the passage and lots. layout(spec) is plan(spec)["lots"].

    variant 1 rebuilds the round-1 plan exactly. Variant 2 opens one passage through row 0
    beside the line of sight to the hero ball and pushes three lots around it back by
    `setbacks` (corner lot west of it, first and second lot east of it). `lift` (id: minimum
    height) raises single houses for checks such as SECOND_ROW_CANDIDATE; none by default.
    `order` reorders the rows and blocks before generation; the result never depends on it.
    """
    lift = lift or {}
    seed = spec["seed"]
    path = camera_path(spec)
    shot = continuity(spec)
    extent = lambda y: math.ceil(reach(spec, y, path) * (1 + MARGIN[0]) + MARGIN[1])
    rows = _rows(seed, shot["first_front_y"])
    crossings = _crossings(seed, extent(rows[-1]["back"]))
    order = order or (lambda items: items)
    blocks, lots, passages = [], [], []
    for row in order(list(rows)):
        k, front, block_depth = row["row"], row["front"], row["front"] - row["back"]
        row["extent"] = extent(row["back"])
        wmin, wmax = FRONTAGE[k]
        wanted = hero_passage(spec, row, path) if variant >= 2 and k == 0 else None
        for j, x0, x1, street in order(list(_spans(crossings, row["closed"]))):
            if x1 <= -row["extent"] or x0 >= row["extent"]:
                continue
            assert -50 < j < 50
            key = ("lot", k, j)
            pushed = {}
            passage = None if street else _fit_passage(wanted, x0, x1, wmin)
            if street:
                frontage = _closed_frontage(seed, key, x1 - x0, x0, street, wmin, wmax)
            elif passage:
                frontage, east = _passage_frontage(seed, key, x0, x1, passage, wmin, wmax)
                pushed = {i: s for i, s in zip((east - 1, east, east + 1), setbacks)
                          if 0 <= i < len(frontage) and s}
                passages.append({"row": k, "column": j, "x0": passage[0], "x1": passage[1],
                                 "front": front, "back": row["back"]})
            else:
                frontage = _frontage(seed, key, x1 - x0, wmin, wmax)
            assert len(frontage) < 99
            caps = [block_depth - pushed.get(i, 0) for i in range(len(frontage))]
            assert min(caps) >= MIN_DEPTH
            depths = _depths(seed, key, [w for _, w in frontage], block_depth, x1 - x0, caps)
            block = {"row": k, "column": j, "x0": x0, "x1": x1, "front": front,
                     "back": row["back"], "lots": [], "setbacks": {}}
            for i, ((start, width), depth) in enumerate(zip(frontage, depths)):
                corner = not row["closed"] and i in (0, len(frontage) - 1)
                ident = 10000 * (k + 1) + 100 * (j + 50) + i + 1
                height = _height(seed, k, j, i, corner)
                if variant >= 2 and ident in lift:
                    height = float(min(HEIGHTS[1], max(height, lift[ident])))
                lot = {"id": ident,
                       "x": x0 + start + width / 2, "y": front - pushed.get(i, 0) - depth / 2,
                       "width": width, "depth": float(depth), "height": height}
                block["lots"].append(lot["id"])
                if i in pushed:
                    block["setbacks"][lot["id"]] = float(pushed[i])
                lots.append(lot)
            blocks.append(block)
    lots.sort(key=lambda lot: lot["id"])
    blocks.sort(key=lambda block: (block["row"], block["column"]))
    passages.sort(key=lambda passage: (passage["row"], passage["column"]))
    return {"rows": rows, "crossings": crossings, "blocks": blocks, "lots": lots,
            "passages": passages, "variant": variant}


def layout(spec, variant=VARIANT):
    """Contract entry point: list of {id, x, y, width, depth, height} in metres."""
    return plan(spec, variant)["lots"]
