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

assert all(hi >= 2 * lo + SLITS[1] for lo, hi in FRONTAGE)
assert all(n % 2 == 0 for n in BLOCK_LENGTHS + CROSS_WIDTHS)

_contract = None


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


def _rows(seed):
    rows, front = [], BUILD_LINE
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


def _frontage(seed, key, length, wmin, wmax):
    """Split a frontage into (start, width) lots with slits, flush with both ends.

    The lot count follows the length, so the grain stays even from block to block, and
    seeded weights share the remaining metres between the lots within [wmin, wmax].
    """
    assert length == int(length) >= wmin
    length, (s0, s1) = int(length), SLITS
    n = round((length + 2) / ((wmin + wmax) / 2 + 2))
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


def _depths(seed, key, widths, block_depth, length):
    """Seeded depths, then the smallest integer corrections that keep the block coverage
    inside COVERAGE, so built density stays even from block to block."""
    lo, hi = DEPTH_SHARE
    depths = [max(MIN_DEPTH, min(block_depth, round(block_depth * (lo + (hi - lo) * _unit(seed, *key, i, "depth")))))
              for i in range(len(widths))]
    area = length * block_depth
    built = lambda: sum(w * d for w, d in zip(widths, depths)) / area
    while built() < COVERAGE[0] and min(depths) < block_depth:
        depths[min(range(len(depths)), key=lambda i: (depths[i], i))] += 1
    while built() > COVERAGE[1] and max(depths) > MIN_DEPTH:
        depths[max(range(len(depths)), key=lambda i: (depths[i], -i))] -= 1
    return depths


def _height(seed, k, j, i, corner):
    """Block character times lot variation, a raised corner at intersections, rare towers."""
    base = ROW_HEIGHT[k] * (0.72 + 0.6 * _unit(seed, "block", k, j, "height"))
    height = base * (0.8 + 0.4 * _unit(seed, "lot", k, j, i, "height")) * (1.12 if corner else 1.0)
    if _unit(seed, "lot", k, j, i, "tower") < TOWER_CHANCE[k]:
        tower = TOWERS[0] + (TOWERS[1] - TOWERS[0]) * _unit(seed, "lot", k, j, i, "tower height")
        height = max(height, tower)
    return float(max(HEIGHTS[0], min(HEIGHTS[1], round(height))))


def plan(spec):
    """Rows, cross streets, blocks and lots. layout(spec) is plan(spec)["lots"]."""
    seed = spec["seed"]
    path = camera_path(spec)
    extent = lambda y: math.ceil(reach(spec, y, path) * (1 + MARGIN[0]) + MARGIN[1])
    rows = _rows(seed)
    crossings = _crossings(seed, extent(rows[-1]["back"]))
    blocks, lots = [], []
    for row in rows:
        k, front, block_depth = row["row"], row["front"], row["front"] - row["back"]
        row["extent"] = extent(row["back"])
        for j, x0, x1, street in _spans(crossings, row["closed"]):
            if x1 <= -row["extent"] or x0 >= row["extent"]:
                continue
            assert -50 < j < 50
            key = ("lot", k, j)
            if street:
                frontage = _closed_frontage(seed, key, x1 - x0, x0, street, *FRONTAGE[k])
            else:
                frontage = _frontage(seed, key, x1 - x0, *FRONTAGE[k])
            assert len(frontage) < 99
            depths = _depths(seed, key, [w for _, w in frontage], block_depth, x1 - x0)
            block = {"row": k, "column": j, "x0": x0, "x1": x1, "front": front,
                     "back": row["back"], "lots": []}
            for i, ((start, width), depth) in enumerate(zip(frontage, depths)):
                corner = not row["closed"] and i in (0, len(frontage) - 1)
                lot = {"id": 10000 * (k + 1) + 100 * (j + 50) + i + 1,
                       "x": x0 + start + width / 2, "y": front - depth / 2,
                       "width": width, "depth": float(depth),
                       "height": _height(seed, k, j, i, corner)}
                block["lots"].append(lot["id"])
                lots.append(lot)
            blocks.append(block)
    lots.sort(key=lambda lot: lot["id"])
    return {"rows": rows, "crossings": crossings, "blocks": blocks, "lots": lots}


def layout(spec):
    """Contract entry point: list of {id, x, y, width, depth, height} in metres."""
    return plan(spec)["lots"]
