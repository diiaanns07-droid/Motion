"""12 · Sound environment: procedural winter ambience for Motion/01, standard library only.

    python units/12-sound/sound.py               ->  build/ambience.wav          (4.8 s, 230400 samples)
    python units/12-sound/sound.py --extended    ->  build/ambience-extended.wav (7.2 s, 345600 samples)

Round 3: the first phrase settles and ends on its own at frame 288, where the player
waits in silence for as long as the viewer likes; after the touch on the gold
ornament a separate phrase (frames 289..432) moves from the muffled street to a very
close glass resonance and one slightly inharmonic chime at frame 352. The pause is
never written into the file.

Round 2. One car on the shared street trajectory (core.contract.car_origin with
spec continuity.street, or the identical fallback on a round-1 base), heard from
the moving camera: distance, azimuth, air absorption and travel time at every
control point. One accent: a piano string whose attack lands on the finish|home
post crossing, centred, with a warm tail. The cold wind, the street heard through
the glazing and the room reflection follow the share of the frame each stage
covers (core.contract.spans on the 60 fps clock). No samples, no network access,
no playback.
"""
import argparse
import cmath
import hashlib
import importlib.util
import math
import operator
import random
import sys
import wave
from array import array
from itertools import accumulate, repeat
from pathlib import Path

sys.dont_write_bytecode = True
HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]


def _load(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


contract = _load("motion_contract", ROOT / "core" / "contract.py")
meter = _load("motion12_meter", HERE / "meter.py")
SPEC = contract.SPEC
RATE = 48000
CTRL = 48                      # control block: 1 ms
SOUND_SPEED = 328.0            # m/s in winter air, about -5 C
AIR_DB_PER_M = 0.09            # absorption at 8 kHz in cold humid air, dB per metre
OUT = ROOT / "build" / "ambience.wav"
OUT_EXTENDED = ROOT / "build" / "ambience-extended.wav"

# hyperframes-sound §5: true peak at -1 dBTP or lower (kept 0.5 dB under), mix around -16..-14 LUFS.
TARGET_LUFS = -16.0
CEILING_DBTP = -1.5
# hyperframes-sound §4 and the direction's one main accent: the string, 3-6 dB over everything else.
HIT_DB = {"string": 5.0}
CAR_UNDER_STREET_DB = -2.0     # the distant car never rises above the street bed; -2 dB where it is most exposed
# Junction at frame 288/289: release of the first phrase, attack of the second (seconds, raised cosine).
# Compared with (0.30, 0.04) on the same seed; see NOTES.md, Round 3.
JUNCTION = {"release": 0.80, "attack": 0.25}
FADE = (0.030, JUNCTION["release"])   # edges of the first phrase; its first and last samples are exactly zero
SETTLE_DB = -8.0               # the beds settle under the string from its attack: the room calms down
SETTLE_UNTIL = 250.0           # frame by which the room has calmed (round-three.md: 250, 279, 288)
CHIME_CLEAR_DB = 3.0           # in 50 ms windows the pane's swell stays this far under the chime: one accent

# continuity.marks of the round-3 spec (60 fps frames). Used only on a base that predates them.
MARKS_FALLBACK = {"drawing_center": 81.248, "finish_center": 144.5, "home_center": 207.752,
                  "string_attack": 207.752, "hold": 288, "closeup_first": 289, "chime": 352, "closeup_last": 432}
GLASS_CROSSING = 342.5         # the camera centre passes both glass planes between 342 and 343 (round-three.md)
# The phrase after the touch: muffled street -> very close glass -> one chime; levels follow the first phrase.
CONT = {"release": 0.40, "street_floor": 0.15, "street_fade": (295.0, 348.0), "string_level": 0.7,
        "string_fade": (0.6, 2.0), "near_floor": 0.08, "near_width": (9.0, 4.0), "resonance_db": -5.0,
        "room_end_db": -9.0, "lift_db": 6.0}
# Modes of the pane heard from a few centimetres: slightly inharmonic, around D5; Hz and relative level.
GLASS_MODES = ((587.3, 1.0), (884.6, 0.7), (1398.0, 0.5), (2013.0, 0.32), (2661.0, 0.2))
GLASS_Q = 90.0
# The gold ornament's chime: thin, a stiff-bar stretch of the partials, two close modes per partial.
CHIME = {"hz": 1174.66, "inharmonicity": 0.004, "t60": 2.4, "attack": 0.002, "split": 0.0004,
         "amps": (1.0, 0.3, 0.16, 0.08, 0.04)}
CHIME_DB = 5.0                 # hyperframes-sound §4: the one accent of the second phrase, 3-6 dB over its bed
# continuity.street of the round-2 spec. Used only on a base that predates it.
STREET_FALLBACK = {"car_x_frame1": -15.5, "speed_kmh": 20.0, "direction": 1, "lane_y": -24.25, "road_z": -0.45}
CAR_SOURCE = {"rpm": 1300.0, "tyre_hz": 700.0, "splash_hz": 2600.0}
# Power weight of each layer for a stage filling the frame; spans gives the shares in between.
LAYERS = {
    "cold": {"shell": 1.0, "drawing": 0.7, "finish": 0.2, "home": 0.06},
    "glass": {"shell": 0.0, "drawing": 0.3, "finish": 0.8, "home": 1.0},
    "room": {"shell": 0.0, "drawing": 0.05, "finish": 0.45, "home": 1.0},
}
GLASS_LP = 900.0               # double glazing passes the low street noise, the top stays outside
GLASS_GAIN = 10.0 ** (-1.0 / 20.0)
ROOM_TONE = 0.45
# Early reflections of a small furnished room, close: 3-27 ms, the same energy left and right.
ROOM_TAPS = (
    ((3.1, 0.30), (5.7, 0.24), (8.9, 0.18), (12.4, 0.13), (17.8, 0.09), (24.6, 0.06)),
    ((3.9, 0.29), (6.6, 0.23), (10.2, 0.18), (14.1, 0.13), (19.5, 0.09), (27.3, 0.06)),
)
STRING = {"hz": 146.832, "edge": 2.4, "attack": 0.006, "inharmonicity": 0.00018, "t60": 7.0,
          "detune_cents": (0.25, 0.45), "knock_db": -30.0}
# The tyre band of the car steps aside around the string's attack.
DUCK = {"mode": "band", "depth_db": -9.0, "band": (120.0, 1500.0), "lead": 0.15, "hold": 0.30, "release": 0.60}
WIND = {"base": 4.5, "gust": 0.75, "slow": 0.45, "fast": 0.22, "gain": 10.0 ** (-3.0 / 20.0)}
# Seconds kept free of gust peaks around each cue.
CLEAR = {"post": 0.25, "string": (0.55, 0.70), "car": 0.45}
# Repeated gusts rotate through distinct takes (hyperframes-sound §4); tilt moves the band, Hz.
TAKES = (
    {"name": "swell", "rise": 0.45, "fall": 0.65, "gain": 1.00, "tilt": -150.0, "humps": ((0.0, 1.0),)},
    {"name": "double", "rise": 0.22, "fall": 0.40, "gain": 0.85, "tilt": 120.0, "humps": ((-0.15, 0.7), (0.15, 1.0))},
    {"name": "puff", "rise": 0.15, "fall": 0.35, "gain": 0.80, "tilt": 300.0, "humps": ((0.0, 1.0),)},
)


# ---------------------------------------------------------------- clock and contract

class Timeline:
    """Control-rate view of a phrase: one point per millisecond, frames on the 60 fps clock.

    The first phrase starts at frame 1 and uses the stage shares from spans; the phrase
    after the touch (home=True) stays in home, spans is not extended past the hold.
    """

    def __init__(self, first=1.0, frames=None, home=False):
        fps = SPEC["fps"]
        frames = SPEC["frames"] if frames is None else frames
        if frames * RATE % fps:
            raise ValueError("the frame grid must land on whole samples")
        self.n = frames * RATE // fps
        self.first = first
        self.duration = self.n / RATE
        self.times = [j * CTRL / RATE for j in range(self.n // CTRL + 2)]
        self.frames = [first + t * fps for t in self.times]
        states = SPEC["panes"]["states"]
        if home:
            self.shares = [{states[-1]: 1.0} for _ in self.frames]
        else:
            self.shares = [{s: b - a for s, (a, b) in contract.spans(f).items()} for f in self.frames]
        index = {s: i / (len(states) - 1) for i, s in enumerate(states)}
        # 0 while only shell is on screen, 1 once home fills the frame
        self.cozy = [sum(v * index[s] for s, v in sh.items()) for sh in self.shares]

    def weight(self, layer):
        """Power weight of a layer: each stage's share of the frame times its LAYERS value."""
        table = LAYERS[layer]
        return [sum(v * table[s] for s, v in sh.items()) for sh in self.shares]

    def ramp(self, values):
        return ramp(values, self.n)


def ramp(values, n):
    """Per-sample linear interpolation of control points spaced CTRL samples apart."""
    out = []
    extend = out.extend
    steps = range(CTRL)
    for a, b in zip(values, values[1:]):
        d = (b - a) / CTRL
        extend([a + d * i for i in steps])
        if len(out) >= n:
            break
    return out[:n]


def bisect(fn, lo, hi, steps=60):
    """Root of fn between lo and hi (a sign change is required)."""
    sign = fn(lo)
    if sign * fn(hi) > 0:
        raise ValueError("no crossing in the shot")
    for _ in range(steps):
        mid = 0.5 * (lo + hi)
        if fn(mid) * sign > 0:
            lo = mid
        else:
            hi = mid
    return 0.5 * (lo + hi)


def crossing_frame(edge):
    """Fractional 60 fps frame at which a post centre crosses the middle of the frame."""
    return bisect(lambda f: contract.screen_x(f, edge) - 0.5, 1.0, float(SPEC["frames"]))


def frame_time(frame):
    return (frame - 1.0) / SPEC["fps"]


def frame_sample(frame):
    return round(frame_time(frame) * RATE)


def marks():
    """(marks, source): continuity.marks of the spec, or the identical fallback."""
    m = SPEC.get("continuity", {}).get("marks")
    return (dict(m), "continuity.marks") if m else (dict(MARKS_FALLBACK), "fallback for an older base")


def smootherstep(x):
    x = min(1.0, max(0.0, x))
    return x * x * x * (x * (6.0 * x - 15.0) + 10.0)


# ---------------------------------------------------------------- the street

def street():
    """(parameters, source): continuity.street of the spec, or the identical fallback."""
    p = SPEC.get("continuity", {}).get("street")
    return (p, "continuity.street") if p else (STREET_FALLBACK, "fallback for a round-1 base")


def car_origin(frame):
    """World position of the car. core.contract.car_origin when the contract has it."""
    if hasattr(contract, "car_origin") and "continuity" in SPEC:
        return contract.car_origin(frame)
    p = STREET_FALLBACK
    dt = (frame - 1.0) / SPEC["fps"]
    return (p["car_x_frame1"] + p["direction"] * p["speed_kmh"] * dt / 3.6, p["lane_y"], p["road_z"])


def car_offset(frame=None):
    """Debug shift of the car's clock, in frames. None keeps the shared trajectory.

    A frame moves the moment the car passes the camera's x to that frame; speed, lane
    and height stay as they are, so the whole pass is only earlier or later.
    """
    if frame is None:
        return 0.0
    p, _ = street()
    metres_per_frame = p["direction"] * p["speed_kmh"] / 3.6 / SPEC["fps"]
    reach = 1.0 + (contract.pose(frame)[0] - car_origin(1.0)[0]) / metres_per_frame
    return frame - reach


def car_at(frame, offset=0.0):
    return car_origin(frame - offset)


def car_markers(offset=0.0):
    """Three distinct moments: the car at the camera's x, the smallest distance (on the
    sampled frames and between them) and the arrival of the sound sent at that moment."""
    last = SPEC["frames"]

    def distance(f):
        return math.dist(contract.pose(f)[:3], car_at(f, offset))

    x_match = bisect(lambda f: car_at(f, offset)[0] - contract.pose(f)[0], 1.0, float(last))
    sampled = min(range(1, last + 1), key=distance)
    lo, hi = max(1.0, sampled - 1.0), min(float(last), sampled + 1.0)
    for _ in range(100):
        a, b = lo + (hi - lo) / 3.0, hi - (hi - lo) / 3.0
        if distance(a) < distance(b):
            hi = b
        else:
            lo = a
    nearest = 0.5 * (lo + hi)
    r = distance(nearest)
    return {"x_match": x_match, "nearest_sampled": sampled, "nearest": nearest, "r_min": r,
            "delay": r / SOUND_SPEED, "arrival": nearest + r / SOUND_SPEED * SPEC["fps"]}


def car_path(tl, offset=0.0):
    """Per control point, relative to the moving camera: distance r (m), lateral azimuth
    (rad, + right; the street is behind the camera), travel time (samples), air absorption
    at 8 kHz (dB) and facing (cosine between the car's heading and the line to the camera)."""
    p, _ = street()
    path = {k: [] for k in ("r", "azimuth", "delay", "air_db", "facing")}
    for f in tl.frames:
        cx, cy, cz, _ = contract.pose(f)
        x, y, z = car_at(f, offset)
        dx, dy, dz = x - cx, y - cy, z - cz
        r = math.sqrt(dx * dx + dy * dy + dz * dz)
        path["r"].append(r)
        path["azimuth"].append(math.asin(dx / math.hypot(dx, dy)))
        path["delay"].append(r / SOUND_SPEED * RATE)
        path["air_db"].append(AIR_DB_PER_M * r)
        path["facing"].append(-dx * p["direction"] / r)
    return path


# ---------------------------------------------------------------- building blocks

def noise(rng, n):
    r = rng.random
    return [2.0 * r() - 1.0 for _ in range(n)]


def unit_rms(x):
    rms = math.sqrt(sum(map(operator.mul, x, x)) / len(x))
    return [v / rms for v in x]


def scale(x, g):
    return [v * g for v in x]


def mul(x, y):
    return list(map(operator.mul, x, y))


def add(*signals):
    out = signals[0]
    for s in signals[1:]:
        out = list(map(operator.add, out, s))
    return out


def delayed(x, samples):
    return [0.0] * samples + x[:len(x) - samples]


def svf(x, cutoff, q, mode):
    """Topology-preserving state-variable filter (Zavalishin), stable while the cutoff moves.

    cutoff is in Hz: a number, or one value per control block. mode: lp, bp (unity gain at
    the centre frequency) or hp.
    """
    k = 1.0 / q
    n = len(x)
    blocks = range(0, n, CTRL)
    if not isinstance(cutoff, list):
        cutoff = [cutoff] * len(blocks)
    y = [0.0] * n
    ic1 = ic2 = 0.0
    for start, fc in zip(blocks, cutoff):
        g = math.tan(math.pi * min(fc, 0.45 * RATE) / RATE)
        a1 = 1.0 / (1.0 + g * (g + k))
        a2 = g * a1
        a3 = g * a2
        stop = min(start + CTRL, n)
        if mode == "lp":
            for i in range(start, stop):
                v3 = x[i] - ic2
                v1 = a1 * ic1 + a2 * v3
                v2 = ic2 + a2 * ic1 + a3 * v3
                ic1 = 2.0 * v1 - ic1
                ic2 = 2.0 * v2 - ic2
                y[i] = v2
        elif mode == "bp":
            for i in range(start, stop):
                v3 = x[i] - ic2
                v1 = a1 * ic1 + a2 * v3
                v2 = ic2 + a2 * ic1 + a3 * v3
                ic1 = 2.0 * v1 - ic1
                ic2 = 2.0 * v2 - ic2
                y[i] = k * v1
        else:
            for i in range(start, stop):
                xi = x[i]
                v3 = xi - ic2
                v1 = a1 * ic1 + a2 * v3
                v2 = ic2 + a2 * ic1 + a3 * v3
                ic1 = 2.0 * v1 - ic1
                ic2 = 2.0 * v2 - ic2
                y[i] = xi - k * v1 - v2
    return y


def onepole(x, coeff):
    """One-pole low-pass y = (1-a) x + a y; coeff is a cutoff in Hz, or a list of a per block."""
    n = len(x)
    blocks = range(0, n, CTRL)
    if not isinstance(coeff, list):
        coeff = [math.exp(-2.0 * math.pi * coeff / RATE)] * len(blocks)
    y = [0.0] * n
    z = 0.0
    for start, a in zip(blocks, coeff):
        b = 1.0 - a
        for i in range(start, min(start + CTRL, n)):
            z = b * x[i] + a * z
            y[i] = z
    return y


def air_coeff(loss_db, freq=8000.0):
    """One-pole coefficient whose digital response loses exactly loss_db at freq."""
    g = 10.0 ** (-loss_db / 10.0)
    c = math.cos(2.0 * math.pi * freq / RATE)
    if g >= 1.0:
        return 0.0
    p = 1.0 - g * c
    return (p - math.sqrt(p * p - (1.0 - g) ** 2)) / (1.0 - g)


def read_delayed(src, delay, pre):
    """src read at n + pre - delay[n], 4-point Hermite interpolation."""
    y = [0.0] * len(delay)
    for i, d in enumerate(delay):
        pos = i + pre - d
        k = int(pos)
        f = pos - k
        y0, y1, y2, y3 = src[k - 1], src[k], src[k + 1], src[k + 2]
        c1 = 0.5 * (y2 - y0)
        c2 = y0 - 2.5 * y1 + 2.0 * y2 - 0.5 * y3
        c3 = 0.5 * (y3 - y0) + 1.5 * (y1 - y2)
        y[i] = ((c3 * f + c2) * f + c1) * f + y1
    return y


def partial(n, freq, amp, phase, t60=None):
    """Sine (optionally decaying to -60 dB in t60 s) by complex rotation, without per-sample trig."""
    w = cmath.exp(2j * math.pi * freq / RATE)
    if t60:
        w *= math.exp(-math.log(1000.0) / (t60 * RATE))
    z0 = amp * cmath.exp(1j * phase)
    return [z.imag for z in accumulate(repeat(w, n - 1), operator.mul, initial=z0)]


def drift(rng, times, spacing, depth):
    """Slow random curve through knots at irregular times: no fixed period to hear as a loop."""
    knots, t = [-spacing[1]], -spacing[1]
    while t <= max(times) + spacing[1]:
        t += rng.uniform(*spacing)
        knots.append(t)
    values = [rng.uniform(-1.0, 1.0) for _ in knots]
    out, k = [], 0
    for t in times:
        while knots[k + 1] < t:
            k += 1
        u = 0.5 - 0.5 * math.cos(math.pi * (t - knots[k]) / (knots[k + 1] - knots[k]))
        out.append(depth * (values[k] + (values[k + 1] - values[k]) * u))
    return out


def pan_gains(p):
    """Equal-power pan for a mono source, p in [-1, 1]."""
    a = (p + 1.0) * math.pi / 4.0
    return math.cos(a), math.sin(a)


def bump(t, centre, rise, fall):
    if centre - rise < t <= centre:
        return 0.5 - 0.5 * math.cos(math.pi * (t - centre + rise) / rise)
    if centre < t < centre + fall:
        return 0.5 + 0.5 * math.cos(math.pi * (t - centre) / fall)
    return 0.0


def taps(x, pattern):
    out = [0.0] * len(x)
    for ms, g in pattern:
        out = add(out, scale(delayed(x, round(ms * RATE / 1000.0)), g))
    return out


# ---------------------------------------------------------------- sources

def plan_gusts(rng, duration, zones):
    """Up to three gusts at irregular times in the free spans between the cues, each from
    a different take; consecutive gusts sweep the stereo field in opposite directions."""
    lo, hi = 0.25, duration - 0.25
    free, cursor = [], lo
    for a, b in sorted(zones):
        if a > cursor:
            free.append((cursor, min(a, hi)))
        cursor = max(cursor, b)
    if hi > cursor:
        free.append((cursor, hi))
    first = int(rng.random() * len(TAKES))
    gusts, last = [], -9.0
    for a, b in free:
        if b - a < 0.35 or len(gusts) == len(TAKES):
            continue
        centre = a + (b - a) * rng.uniform(0.3, 0.7)
        if centre - last < 1.25:
            continue
        take = TAKES[(first + len(gusts)) % len(TAKES)]
        fit = min(1.0, (b - a + 0.5) / (take["rise"] + take["fall"])) * rng.uniform(0.9, 1.0)
        gusts.append({
            "take": take["name"], "centre": centre, "rise": take["rise"] * fit, "fall": take["fall"] * fit,
            "peak": WIND["gust"] * take["gain"] * rng.uniform(0.9, 1.1), "tilt": take["tilt"],
            "humps": tuple((o * fit, amp) for o, amp in take["humps"]),
        })
        last = centre
    side = 1.0 if rng.random() < 0.5 else -1.0
    for g in gusts:
        p0 = side * rng.uniform(0.35, 0.7)
        g["pan"] = (p0, p0 - side * rng.uniform(0.5, 0.9))
        side = -side
    return gusts


def gust_envelope(g, t):
    return sum(amp * bump(t, g["centre"] + offset, g["rise"], g["fall"]) for offset, amp in g["humps"])


def wind_state(tl, rng, gusts):
    """Wind speed (m/s), gust pan and spectral tilt per control point."""
    slow = drift(rng, tl.times, (0.55, 1.2), WIND["slow"])
    fast = drift(rng, tl.times, (0.13, 0.33), WIND["fast"])
    envelopes = [[gust_envelope(g, t) for t in tl.times] for g in gusts]
    speed, pan, tilt = [], [], []
    for j, t in enumerate(tl.times):
        u = WIND["base"] + slow[j] + fast[j]
        p = d = 0.0
        for g, e in zip(gusts, envelopes):
            u += g["peak"] * e[j]
            k = min(1.0, max(0.0, (t - g["centre"] + g["rise"] + 0.2) / (g["rise"] + g["fall"] + 0.4)))
            p += e[j] * (g["pan"][0] + (g["pan"][1] - g["pan"][0]) * k)
            d += e[j] * g["tilt"]
        speed.append(u)
        pan.append(max(-0.85, min(0.85, p)))
        tilt.append(d)
    return speed, pan, tilt


def cold_wind(tl, rng, state):
    """Open winter air on the terrace: thin (most energy 1-3 kHz and above), wide (nearly
    independent channels), carried by the gusts. No tonal edge whistle."""
    speed, pan, tilt = state
    base = WIND["base"]
    level = tl.ramp([(u / base) ** 1.6 for u in speed])
    air = tl.ramp([0.3 * (u / base) ** 1.2 for u in speed])
    centre = [1100.0 + 110.0 * u + d for u, d in zip(speed, tilt)]
    weight = tl.ramp([WIND["gain"] * math.sqrt(w) for w in tl.weight("cold")])
    common, left, right = (noise(rng, tl.n) for _ in range(3))
    out = []
    for side, trig in ((left, math.cos), (right, math.sin)):
        src = [0.3 * c + 0.954 * x for c, x in zip(common, side)]
        thin = unit_rms(svf(src, centre, 0.9, "bp"))
        body = unit_rms(svf(src, 420.0, 0.8, "bp"))
        hiss = unit_rms(svf(src, 5500.0, 0.7, "hp"))
        bal = tl.ramp([math.sqrt(2.0) * trig((p + 1.0) * math.pi / 4.0) for p in pan])
        out.append([w * b * (lv * (x + 0.16 * y) + ar * h)
                    for w, b, lv, x, y, ar, h in zip(weight, bal, level, thin, body, air, hiss)])
    return out


def glass_bed(tl, rng, state):
    """The same wind heard through the double glazing: low, soft, narrower, following the
    gusts; it grows with the finished stages."""
    base = WIND["base"]
    level = tl.ramp([(u / base) ** 1.4 for u in state[0]])
    weight = tl.ramp([GLASS_GAIN * math.sqrt(w) for w in tl.weight("glass")])
    common, left, right = (noise(rng, tl.n) for _ in range(3))
    out = []
    for side in (left, right):
        src = [0.55 * c + 0.835 * x for c, x in zip(common, side)]
        muffled = unit_rms(svf(svf(src, 320.0, 0.6, "bp"), GLASS_LP, 0.6, "lp"))
        out.append([w * lv * v for w, lv, v in zip(weight, level, muffled)])
    return out


def car(tl, rng, path, near=None):
    """The car rendered at the car and carried to the camera through a delay line.

    A wet road at 20 km/h: a soft tyre hush, a little splash, an engine near 1300 rpm that
    radiates more to the front. Delay r/c gives the Doppler glide, 1/r the level, a one-pole
    matched to the air absorption at 8 kHz the distance, the azimuth the pan. near is the
    reference distance for the level (the first phrase's closest point when continuing).
    """
    pre = int(max(path["delay"])) + 8
    m = tl.n + pre
    tyre = unit_rms(svf(noise(rng, m), CAR_SOURCE["tyre_hz"], 1.0, "bp"))
    splash = unit_rms(svf(noise(rng, m), CAR_SOURCE["splash_hz"], 1.2, "bp"))
    fire = CAR_SOURCE["rpm"] / 60.0 * 2.0          # four cylinders, four strokes: 43.3 Hz
    engine = [0.0] * m
    # weight on harmonics 3-5 (130-220 Hz): a collected hum that small speakers still carry
    for h, amp in enumerate((0.25, 0.6, 0.7, 0.55, 0.4, 0.25, 0.15, 0.1, 0.06, 0.04), 1):
        engine = add(engine, partial(m, fire * h, amp, rng.uniform(0.0, 2.0 * math.pi)))
    load = ramp([1.0 + v for v in drift(rng, [j * CTRL / RATE for j in range(m // CTRL + 2)],
                                        (0.08, 0.2), 0.15)], m)
    engine = unit_rms(mul(engine, load))
    road = [a + 0.35 * b for a, b in zip(tyre, splash)]
    delay = tl.ramp(path["delay"])
    road, engine = read_delayed(road, delay, pre), read_delayed(engine, delay, pre)
    near = min(path["r"]) if near is None else near
    g_road = tl.ramp([near / r * (1.0 + 0.12 * abs(c)) for r, c in zip(path["r"], path["facing"])])
    g_engine = tl.ramp([0.6 * near / r * (1.0 + 0.35 * c) for r, c in zip(path["r"], path["facing"])])
    y = [a * ga + b * gb for a, ga, b, gb in zip(road, g_road, engine, g_engine)]
    y = onepole(y, [air_coeff(a) for a in path["air_db"]])
    pans = [pan_gains(0.85 * math.sin(az)) for az in path["azimuth"]]
    return mul(y, tl.ramp([p[0] for p in pans])), mul(y, tl.ramp([p[1] for p in pans]))


def outside(tl, left, right):
    """A street source heard in the open (cold share) and through the glazing (glass share):
    a crossfade, not a sweeping filter, so the top never drops in one jerk."""
    open_ = tl.ramp([math.sqrt(w) for w in tl.weight("cold")])
    shut = tl.ramp([GLASS_GAIN * math.sqrt(w) for w in tl.weight("glass")])
    out = []
    for ch in (left, right):
        dull = svf(ch, GLASS_LP, 0.6, "lp")
        out.append([o * x + s * d for o, x, s, d in zip(open_, ch, shut, dull)])
    return out


def duck(tl, left, right, attack, mode=None):
    """Lower the car around the string's attack: its tyre band (mode band), all of it (broad)
    or nothing (off, for comparison)."""
    mode = mode or DUCK["mode"]
    if mode == "off":
        return [list(left), list(right)], [0.0] * len(tl.times)
    lead, hold, release = DUCK["lead"], DUCK["hold"], DUCK["release"]
    start, full = attack - lead, attack - 0.02
    env = []
    for t in tl.times:
        if t <= start or t >= attack + hold + release:
            env.append(0.0)
        elif t < full:
            env.append(0.5 - 0.5 * math.cos(math.pi * (t - start) / (full - start)))
        elif t <= attack + hold:
            env.append(1.0)
        else:
            env.append(0.5 + 0.5 * math.cos(math.pi * (t - attack - hold) / release))
    keep = tl.ramp([10.0 ** (DUCK["depth_db"] * e / 20.0) for e in env])
    out = []
    for ch in (left, right):
        if mode == "broad":
            out.append(mul(ch, keep))
            continue
        lo, hi = DUCK["band"]
        low, high = svf(ch, lo, 0.7071, "lp"), svf(ch, hi, 0.7071, "hp")
        # mid = ch - low - high, so the three parts always add back to ch exactly
        out.append([x - (1.0 - k) * (x - a - b) for x, k, a, b in zip(ch, keep, low, high)])
    return out, env


def room(tl, rng, glass):
    """A close, warm room: soft room tone and the room's early reflections of the street that
    comes through the glass, both following the finish and home shares."""
    weight = tl.ramp([math.sqrt(w) for w in tl.weight("room")])
    breath = tl.ramp([1.0 + v for v in drift(rng, tl.times, (0.6, 1.4), 0.1)])
    send = svf(onepole([0.5 * (a + b) for a, b in zip(*glass)], 4000.0), 200.0, 0.7, "hp")
    common, left, right = (noise(rng, tl.n) for _ in range(3))
    out = []
    for side, pattern in zip((left, right), ROOM_TAPS):
        src = [0.5 * c + 0.866 * x for c, x in zip(common, side)]
        tone = add(unit_rms(svf(src, 230.0, 0.8, "bp")), scale(unit_rms(svf(src, 650.0, 0.9, "bp")), 0.5),
                   scale(unit_rms(svf(src, 2400.0, 1.0, "bp")), 0.12))
        out.append([w * (ROOM_TONE * b * t + r) for w, b, t, r in zip(weight, breath, tone, taps(send, pattern))])
    return out


def string(n, rng, attack):
    """The first string: one piano note (D3) struck softly at time attack, centred.

    A 6 ms felt rise and a faint felt-and-key knock instead of a swell. Stiff-string partials,
    each as two unison strings a fraction of a cent apart; the second one decays three
    times slower and carries mostly the low partials, so the tail turns warm and the beating
    stays barely audible. Close room reflections only above 700 Hz: the low partials that
    carry the pitch stay dry and exactly in the middle. n is the length of the timeline: the
    same stream rendered longer continues the very same note (its tail after the touch).
    """
    onset = round(attack * RATE)
    m = n - onset
    f0, stiffness, t60 = STRING["hz"], STRING["inharmonicity"], STRING["t60"]
    note = [0.0] * m
    p = 1
    while p * f0 < 4500.0:
        fn = p * f0 * math.sqrt(1.0 + stiffness * p * p)
        amp = abs(math.sin(math.pi * p / 7.3)) * p ** -1.7 * math.exp(-(p - 1) / 10.0)
        prompt = t60 / (1.0 + 0.12 * (p - 1) ** 1.5)
        cents = rng.uniform(*STRING["detune_cents"])
        after = 0.25 * math.exp(-(p - 1) / 6.0)
        phase = rng.uniform(0.0, 2.0 * math.pi)     # one hammer sets both unison strings going together
        for ratio, share, life in ((2.0 ** (cents / 1200.0), 1.0 - after, 1.0),
                                   (2.0 ** (-cents / 1200.0), after, 3.0)):
            note = add(note, partial(m, fn * ratio, amp * share, phase, prompt * life))
        p += 1
    rise = round(STRING["attack"] * RATE)
    for i in range(rise):
        note[i] *= 0.5 - 0.5 * math.cos(math.pi * i / rise)
    top = max(map(abs, note[:round(0.05 * RATE)]))
    length = round(0.08 * RATE)
    knock = noise(rng, length)
    knock = add(unit_rms(svf(knock, 220.0, 1.2, "bp")), scale(unit_rms(svf(knock, 1100.0, 1.4, "bp")), 0.5))
    gain = top * 10.0 ** (STRING["knock_db"] / 20.0) / max(map(abs, knock))
    for i in range(length):
        note[i] += gain * knock[i] * math.exp(-i / (0.012 * RATE)) * (0.5 - 0.5 * math.cos(math.pi * min(1.0, i / 48.0)))
    dry = [0.0] * onset + note
    centre = scale(dry, math.sqrt(0.5))
    send = svf(svf(onepole(dry, 4500.0), 700.0, 0.7071, "hp"), 700.0, 0.7071, "hp")
    return [add(centre, taps(send, pattern)) for pattern in ROOM_TAPS]


def settle(tl, attack_frame, until=SETTLE_UNTIL):
    """Bed gain per control point: 1 until the string's attack, then a smooth fall of
    SETTLE_DB until the given frame, so the string's middle stays clear and the room calms."""
    out = []
    for f in tl.frames:
        x = (f - attack_frame) / (until - attack_frame)
        out.append(10.0 ** (SETTLE_DB * smootherstep(x) / 20.0))
    return out


def proximity(frame):
    """Closeness of the camera to the pane after the touch, never zero: a gradual rise while
    the camera approaches (width in frames before the crossing), a quick fall once it is
    through (width after), so the pane swells into the crossing and clears the chime."""
    (before, after), floor = CONT["near_width"], CONT["near_floor"]
    width = before if frame < GLASS_CROSSING else after
    return floor + (1.0 - floor) / math.sqrt(1.0 + ((frame - GLASS_CROSSING) / width) ** 2)


def street_level(frame):
    """The muffled street fades from the first phrase's settled level to a floor at the pane."""
    a, b = CONT["street_fade"]
    return 1.0 - (1.0 - CONT["street_floor"]) * smootherstep((frame - a) / (b - a))


def glass_resonance(tl, rng, near):
    """The pane heard from a few centimetres: narrow, slightly inharmonic modes rung by the
    street noise, nearly mono, rising and falling with the camera's distance to the glass."""
    common, left, right = (noise(rng, tl.n) for _ in range(3))
    level = tl.ramp(near)
    out = []
    for side in (left, right):
        excite = [0.8 * c + 0.6 * x for c, x in zip(common, side)]
        ring = [0.0] * tl.n
        for hz, amp in GLASS_MODES:
            ring = add(ring, scale(unit_rms(svf(excite, hz, GLASS_Q, "bp")), amp))
        out.append(mul(unit_rms(ring), level))
    return out


def chime(n, rng, onset):
    """One thin accent: the gold ornament rung once at sample onset, D6 with stiff-bar
    partials f_n = n f0 sqrt(1 + B n^2), each a pair of close modes, a 2 ms tap, centred,
    with the same close room reflections as the string."""
    m = n - onset
    f0, stiffness = CHIME["hz"], CHIME["inharmonicity"]
    note = [0.0] * m
    for p, amp in enumerate(CHIME["amps"], 1):
        fn = p * f0 * math.sqrt(1.0 + stiffness * p * p)
        decay = CHIME["t60"] / (1.0 + 0.6 * (p - 1))
        phase = rng.uniform(0.0, 2.0 * math.pi)
        for ratio, life in ((1.0 + CHIME["split"], 1.0), (1.0 - CHIME["split"], 1.1)):
            note = add(note, partial(m, fn * ratio, 0.5 * amp, phase, decay * life))
    rise = round(CHIME["attack"] * RATE)
    for i in range(rise):
        note[i] *= 0.5 - 0.5 * math.cos(math.pi * i / rise)
    dry = [0.0] * onset + note
    send = svf(svf(onepole(dry, 6000.0), 700.0, 0.7071, "hp"), 700.0, 0.7071, "hp")
    return [add(scale(dry, math.sqrt(0.5)), taps(send, pattern)) for pattern in ROOM_TAPS]


# ---------------------------------------------------------------- mix

def fade(x, edges=FADE):
    """Raised-cosine fade in and out (seconds); x[0] and x[-1] become exactly zero."""
    a, b = (round(s * RATE) for s in edges)
    x = list(x)
    for i in range(a):
        x[i] *= 0.5 - 0.5 * math.cos(math.pi * i / a)
    n = len(x)
    for i in range(b):
        x[n - 1 - i] *= 0.5 - 0.5 * math.cos(math.pi * i / b)
    return x


def cue_block(t, count):
    """Index of the 400 ms gating block centred nearest to time t."""
    return min(count - 1, max(0, round((t - 0.2) / 0.1)))


def body_blocks(event_k):
    """Gating blocks in which the event is within 3 dB of its own loudest block."""
    z = meter.block_powers(event_k)
    top = max(z)
    return [j for j, v in enumerate(z) if v >= 0.5 * top]


def peak_block(event_k):
    """The event's own loudest 400 ms block: the moment of the hit."""
    z = meter.block_powers(event_k)
    return max(range(len(z)), key=z.__getitem__)


def hit_gain(bed_k, event_k, gain_db, blocks=None):
    """Event gain at which bed+event rises exactly gain_db over the bed alone in the loudest of
    the given blocks (default: the event's body, every block within 3 dB of its peak).

    Momentary loudness of bed+g*event in block j is zb + 2g*x + g^2*ze (x: cross term),
    convex in g, so the largest ratio over the blocks crosses the target once: bisection.
    """
    zb = meter.block_powers(bed_k)
    ze = meter.block_powers(event_k)
    cross = meter.block_cross(bed_k, event_k)
    body = body_blocks(event_k) if blocks is None else blocks
    want = 10.0 ** (gain_db / 10.0)

    def worst(g):
        return max((zb[j] + 2.0 * g * cross[j] + g * g * ze[j]) / zb[j] for j in body)

    lo, hi = 0.0, 1.0
    while worst(hi) < want:
        hi *= 2.0
    for _ in range(80):
        mid = 0.5 * (lo + hi)
        if worst(mid) < want:
            lo = mid
        else:
            hi = mid
    return hi


def under(reference_k, source_k, gain_db):
    """Largest gain at which the source stays gain_db or more under the reference in every
    400 ms block (the faded first and last blocks aside)."""
    zr = meter.block_powers(reference_k)
    zs = meter.block_powers(source_k)
    return min(math.sqrt(r * 10.0 ** (gain_db / 10.0) / s) for r, s in zip(zr[1:-2], zs[1:-2]) if s > 0)


def combine(weighted):
    """Sum of (gain, [left, right]) pairs."""
    left = right = None
    for g, (l, r) in weighted:
        l, r = scale(l, g), scale(r, g)
        left = l if left is None else add(left, l)
        right = r if right is None else add(right, r)
    return [left, right]


def markers(car_frame=None):
    """Named moments in 60 fps frames: the stage centres from continuity.marks (or the same
    fallback values) and the car's three moments."""
    offset = car_offset(car_frame)
    m, _ = marks()
    states = SPEC["panes"]["states"]
    centres = (m["drawing_center"], m["finish_center"], m["home_center"])
    out = {f"post {a}|{b}": float(f) for a, b, f in zip(states, states[1:], centres)}
    car = car_markers(offset)
    out.update({"car x = camera x": car["x_match"], "car nearest, sampled frame": float(car["nearest_sampled"]),
                "car nearest": car["nearest"], "car sound arrives": car["arrival"],
                "string attack": float(m["string_attack"])})
    return out, offset, car


def render(car_frame=None, duck_mode=None, junction=None):
    """The first phrase, frames 1..288: final float stems (their sum is the mix) and a summary.

    car_frame: debug only; moves the car's x alignment to that frame (see car_offset).
    duck_mode: 'band' (default), 'broad' or 'off', for comparing the ways of making room.
    junction: release/attack seconds at the hold (default JUNCTION), for comparing variants.
    """
    junction = dict(JUNCTION if junction is None else junction)
    tl = Timeline()
    seed = SPEC["seed"]

    def rng(name):
        # one stream per sound object: changing one object never reshuffles another
        return random.Random(f"motion/12/{seed}/{name}")

    moments, offset, car_info = markers(car_frame)
    attack = frame_time(moments["string attack"])
    arrival = frame_time(moments["car sound arrives"])
    zones = [(frame_time(f) - CLEAR["post"], frame_time(f) + CLEAR["post"])
             for name, f in moments.items() if name.startswith("post") and f != moments["string attack"]]
    zones += [(attack - CLEAR["string"][0], attack + CLEAR["string"][1]),
              (arrival - CLEAR["car"], arrival + CLEAR["car"])]
    gusts = plan_gusts(rng("gusts"), tl.duration, zones)
    state = wind_state(tl, rng("wind"), gusts)
    path = car_path(tl, offset)
    glass = glass_bed(tl, rng("glass"), state)
    stems = {
        "wind": cold_wind(tl, rng("wind-cold"), state),
        "glass": glass,
        "car": outside(tl, *car(tl, rng("car"), path)),
        "room": room(tl, rng("room"), glass),
        "string": string(tl.n, rng("string"), attack),
    }
    m, _ = marks()
    calm = tl.ramp(settle(tl, moments["string attack"]))
    for name in ("wind", "glass", "car", "room"):
        stems[name] = [mul(ch, calm) for ch in stems[name]]
    edges = (FADE[0], junction["release"])
    stems = {name: [fade(ch, edges) for ch in pair] for name, pair in stems.items()}
    weighted = {name: [meter.k_weight(ch) for ch in pair] for name, pair in stems.items()}
    count = len(meter.block_powers(weighted["wind"]))
    gains = dict.fromkeys(stems, 1.0)
    street_k = combine((1.0, weighted[s]) for s in ("wind", "glass", "room"))
    gains["car"] = under(street_k, weighted["car"], CAR_UNDER_STREET_DB)
    stems["car"], duck_env = duck(tl, *stems["car"], attack, duck_mode)
    weighted["car"] = [meter.k_weight(ch) for ch in stems["car"]]
    bed = combine((gains[o], weighted[o]) for o in stems if o != "string")
    # the hit is the strike itself: its loudest block; over the settling bed the tail may rise further
    gains["string"] = hit_gain(bed, weighted["string"], HIT_DB["string"], [peak_block(weighted["string"])])
    mix_k = combine((gains[s], weighted[s]) for s in stems)
    master = 10.0 ** ((TARGET_LUFS - meter.integrated(meter.block_powers(mix_k))) / 20.0)
    final = {s: [scale(ch, gains[s] * master) for ch in pair] for s, pair in stems.items()}
    mix = combine((1.0, pair) for pair in final.values())
    peak = meter.true_peak(mix)
    ceiling = 10.0 ** (CEILING_DBTP / 20.0)
    limited = peak > ceiling
    if limited:
        final = {s: [scale(ch, ceiling / peak) for ch in pair] for s, pair in final.items()}
    _, source = street()
    info = {
        "samples": tl.n, "frames": SPEC["frames"], "fps": SPEC["fps"],
        "markers": moments, "car": car_info, "offset": offset, "trajectory": source,
        "frames_cue": {"string": moments["string attack"], "car": moments["car sound arrives"]},
        "cues": {"string": attack, "car": arrival}, "blocks": {"string": cue_block(attack, count)},
        "gusts": gusts, "path": path, "duck": (tl.times, duck_env),
        "layers": {name: (tl.times, tl.weight(name)) for name in LAYERS},
        "gains_db": {s: meter.db(g) for s, g in gains.items()}, "master_db": meter.db(master),
        "gains": gains, "master": master * (ceiling / peak if limited else 1.0), "junction": junction,
        "limited": limited, "cozy": (tl.times, tl.cozy), "settle": (tl.times, settle(tl, moments["string attack"])),
    }
    return final, info


def continuation(info, car_frame=None):
    """The phrase after the touch on the ornament: frames 289..432, 115200 samples, home only.

    Levels come from the first phrase (its gains, settled beds and master gain); nothing is
    normalised on its own. The muffled street (the glass bed and the car, which keeps driving
    away, never restarts) gives way to the pane resonance peaking where the camera crosses the
    glass; the first string's tail fades behind; one chime lands on the chime mark.
    """
    m, _ = marks()
    first, last = m["closeup_first"], m["closeup_last"]
    tl = Timeline(first=float(first), frames=int(last - first + 1), home=True)
    seed = SPEC["seed"]

    def rng(name):
        return random.Random(f"motion/12/{seed}/{name}")

    gains, master = info["gains"], info["master"]
    # a new phrase after the gesture: the beds start lift_db over the first phrase's settled end
    settled = 10.0 ** ((SETTLE_DB + CONT["lift_db"]) / 20.0)
    street = tl.ramp([settled * street_level(f) for f in tl.frames])
    near = [proximity(f) for f in tl.frames]
    state = wind_state(tl, rng("wind-continued"), [])
    glass = [mul(ch, street) for ch in glass_bed(tl, rng("glass-continued"), state)]
    offset = car_offset(car_frame)
    car_pair = outside(tl, *car(tl, rng("car-continued"), car_path(tl, offset), near=info["car"]["r_min"]))
    whole = string(info["samples"] + tl.n, rng("string"), info["cues"]["string"])
    a, b = CONT["string_fade"]
    tail = tl.ramp([CONT["string_level"] * (1.0 - smootherstep((t - a) / (b - a))) for t in tl.times])
    calm = tl.ramp([settled * 10.0 ** (CONT["room_end_db"] * smootherstep(t / tl.duration) / 20.0) for t in tl.times])
    stems = {
        "glass": glass,
        "car": [scale(mul(ch, street), gains["car"]) for ch in car_pair],
        "room": [mul(ch, calm) for ch in room(tl, rng("room-continued"), glass)],
        "string": [scale(mul(ch[info["samples"]:], tail), gains["string"]) for ch in whole],
    }
    # the pane: its level is set against the muffled street at the start of the phrase
    ring = glass_resonance(tl, rng("resonance"), near)
    onset = frame_sample(m["chime"]) - info["samples"]
    stems["resonance"] = ring
    stems["chime"] = chime(tl.n, rng("chime"), onset)
    edges = (info["junction"]["attack"], CONT["release"])     # the same junction the first phrase used
    stems = {name: [fade(ch, edges) for ch in pair] for name, pair in stems.items()}
    weighted = {name: [meter.k_weight(ch) for ch in pair] for name, pair in stems.items()}
    street_k = combine((1.0, weighted[s]) for s in ("glass", "car", "room"))
    zs, zr = meter.block_powers(street_k), meter.block_powers(weighted["resonance"])
    j_peak = cue_block(frame_time(GLASS_CROSSING) - frame_time(first), len(zs))
    j_start = cue_block(0.3, len(zs))
    ring_gain = math.sqrt(zs[j_start] * 10.0 ** (CONT["resonance_db"] / 10.0) / zr[j_peak])
    weighted["resonance"] = [scale(ch, ring_gain) for ch in weighted["resonance"]]
    stems["resonance"] = [scale(ch, ring_gain) for ch in stems["resonance"]]
    # the chime sits CHIME_DB over its bed; if the pane's swell comes within CHIME_CLEAR_DB of it
    # in 50 ms windows, the swell steps down (never the chime up), and the chime is set again
    for _ in range(8):
        bed = combine((1.0, weighted[o]) for o in stems if o != "chime")
        chime_gain = hit_gain(bed, weighted["chime"], CHIME_DB, [peak_block(weighted["chime"])])
        swell = max(meter.block_powers(weighted["resonance"], block=0.05, hop=0.01))
        ping = max(meter.block_powers(weighted["chime"], block=0.05, hop=0.01)) * chime_gain ** 2
        short = 10.0 * math.log10(ping / swell)
        if short >= CHIME_CLEAR_DB - 0.01:
            break
        step = 10.0 ** ((short - CHIME_CLEAR_DB - 0.25) / 20.0)
        ring_gain *= step
        weighted["resonance"] = [scale(ch, step) for ch in weighted["resonance"]]
        stems["resonance"] = [scale(ch, step) for ch in stems["resonance"]]
    stems["chime"] = [scale(ch, chime_gain) for ch in stems["chime"]]
    final = {s: [scale(ch, master) for ch in pair] for s, pair in stems.items()}
    count = len(zs)
    info2 = {
        "samples": tl.n, "first": first, "last": last, "chime_local": onset,
        "chime_absolute": info["samples"] + onset, "crossing": GLASS_CROSSING,
        "blocks": {"chime": cue_block(onset / RATE, count)}, "near": (tl.times, near),
        "gains_db": {"resonance": meter.db(ring_gain), "chime": meter.db(chime_gain)}, "chime_clear_db": short,
    }
    return final, info2


def render_extended(car_frame=None, duck_mode=None, junction=None, first=None):
    """Both phrases back to back, 345600 samples: the first identical to render(), the second
    from continuation(). The pause at the hold belongs to the player, not to the file.
    first: an already rendered render() result with the same arguments, to reuse it."""
    first, info = first or render(car_frame, duck_mode, junction)
    second, info2 = continuation(info, car_frame)
    n1, n2 = info["samples"], info2["samples"]
    final = {}
    for name in list(first) + [s for s in second if s not in first]:
        a = first.get(name, [[0.0] * n1, [0.0] * n1])
        b = second.get(name, [[0.0] * n2, [0.0] * n2])
        final[name] = [a[0] + b[0], a[1] + b[1]]
    return final, dict(info, extended=info2, samples=n1 + n2, junction_sample=n1)


def to_pcm(left, right):
    """Interleaved little-endian PCM16; full scale is 32768."""
    def q(v):
        return max(-32768, min(32767, round(v * 32768.0)))
    pcm = array("h", bytes(4 * len(left)))
    pcm[0::2] = array("h", map(q, left))
    pcm[1::2] = array("h", map(q, right))
    if sys.byteorder == "big":
        pcm.byteswap()
    return pcm


def write_wav(path, pcm):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with wave.open(str(path), "wb") as w:
        w.setnchannels(2)
        w.setsampwidth(2)
        w.setframerate(RATE)
        w.writeframes(pcm.tobytes())


def read_wav(path):
    """(rate, channels, sample width, [left, right] as floats in [-1, 1))."""
    with wave.open(str(path), "rb") as w:
        rate, nch, width, frames = w.getframerate(), w.getnchannels(), w.getsampwidth(), w.getnframes()
        data = array("h", w.readframes(frames))
    if sys.byteorder == "big":
        data.byteswap()
    return rate, nch, width, [[v / 32768.0 for v in data[c::nch]] for c in range(nch)]


def pcm_digest(path):
    """SHA-256 of the sample data alone, independent of the WAV header."""
    with wave.open(str(path), "rb") as w:
        return hashlib.sha256(w.readframes(w.getnframes())).hexdigest()


def hit_levels(final, blocks):
    """Per hit, in dB of bed+event over the bed alone (400 ms blocks, 100 ms apart): at the
    cue block, at the event's loudest block (peak), and the highest and lowest over its body."""
    weighted = {s: [meter.k_weight(ch) for ch in pair] for s, pair in final.items()}
    both = meter.block_powers(combine((1.0, weighted[s]) for s in final))
    out = {}
    for name, j in blocks.items():
        bed = meter.block_powers(combine((1.0, weighted[o]) for o in final if o != name))
        over = [meter.lufs(m) - meter.lufs(b) for m, b in zip(both, bed)]
        body = [over[i] for i in body_blocks(weighted[name])]
        out[name] = {"cue": over[j], "peak": over[peak_block(weighted[name])], "max": max(body), "min": min(body),
                     "curve": over}
    return out


def around(mix, t, before=0.4, after=0.6):
    """Momentary loudness of the block ending at t and the loudest block starting within after."""
    m = meter.momentary([meter.k_weight(ch) for ch in mix])
    j = round(t / 0.1)
    return m[max(0, j - 4)], max(m[j:j + round(after / 0.1) + 1])


def stereo(mix):
    """(L-R level difference in dB, L/R correlation, mono fold-down change in LU)."""
    left, right = mix
    el, er = (sum(map(operator.mul, c, c)) for c in mix)
    corr = sum(map(operator.mul, left, right)) / math.sqrt(el * er)
    mono = [0.5 * (a + b) for a, b in zip(left, right)]
    return 10.0 * math.log10(el / er), corr, meter.loudness([mono, mono]) - meter.loudness(mix)


def windows_db(mix, start, stop):
    """RMS in dBFS of both channels over samples start..stop."""
    total = sum(sum(v * v for v in ch[start:stop]) for ch in mix)
    return 10.0 * math.log10(total / (2 * max(1, stop - start)) + 1e-30)


def report_first(final, info, saved):
    car = info["car"]
    print(f"car: {info['trajectory']}, debug offset {info['offset']:+.2f} frames, nearest {car['r_min']:.2f} m, "
          f"travel time {1000.0 * car['delay']:.1f} ms at {SOUND_SPEED:.0f} m/s")
    print(f"{'marker':28} {'frame':>8} {'seconds':>8} {'sample':>7}")
    for name, frame in info["markers"].items():
        print(f"{name:28} {frame:8.2f} {frame_time(frame):8.4f} {frame_sample(frame):7d}")
    first = [ch[:frame_sample(SPEC["frames"] + 1)] for ch in saved]
    before, after = around(first, info["cues"]["string"])
    hit = hit_levels({s: [c[:len(first[0])] for c in p] for s, p in final.items()}, info["blocks"])["string"]
    print(f"string: +{hit['peak']:.2f} dB over the bed at its strike; momentary {before:.1f} LUFS before the attack, "
          f"{after:.1f} after ({after - before:+.1f} dB)")
    print("gusts: " + ", ".join(f"{g['take']} {g['centre']:.2f} s" for g in info["gusts"]))


def main(argv=None):
    parser = argparse.ArgumentParser(description="Write the procedural ambience for Motion/01.")
    parser.add_argument("--out", type=Path, default=None,
                        help="output WAV (default build/ambience.wav, or build/ambience-extended.wav with --extended)")
    parser.add_argument("--extended", action="store_true",
                        help="write the film with the close-up phrase after the touch: frames 1..432, 345600 samples")
    parser.add_argument("--car-frame", type=float, default=None,
                        help="debug: shift the car's clock so it passes the camera's x at this 60 fps frame; "
                             "speed, lane and height stay from continuity (default: no shift)")
    parser.add_argument("--stems", action="store_true", help="also write each stem beside the mix")
    parser.add_argument("--duck", choices=("band", "broad", "off"), default=DUCK["mode"],
                        help="debug: how the car makes room for the string (default band)")
    args = parser.parse_args(argv)
    if args.car_frame is not None and not 1 <= args.car_frame <= SPEC["frames"]:
        parser.error(f"--car-frame must be within 1..{SPEC['frames']}")
    out = args.out or (OUT_EXTENDED if args.extended else OUT)
    if args.extended:
        final, info = render_extended(args.car_frame, args.duck)
    else:
        final, info = render(args.car_frame, args.duck)
    mix = combine((1.0, pair) for pair in final.values())
    write_wav(out, to_pcm(*mix))
    if args.stems:
        for name, pair in final.items():
            write_wav(out.with_name(f"{out.stem}-{name}.wav"), to_pcm(*pair))
    _, _, _, saved = read_wav(out)
    shown = out.resolve()
    shown = shown.relative_to(ROOT) if shown.is_relative_to(ROOT) else shown
    frames = len(saved[0]) * SPEC["fps"] // RATE
    print(f"{shown}: {RATE} Hz, 2 ch, PCM16, {len(saved[0])} samples = {frames} frames at {info['fps']} fps")
    report_first(final, info, saved)
    if args.extended:
        ext, j = info["extended"], info["junction_sample"]
        m, source = marks()
        print(f"close-up phrase: {source}; local sample = absolute - {j}")
        print(f"{'marker':28} {'frame':>8} {'seconds':>8} {'sample':>7} {'local':>7}")
        for name, frame in (("hold, last frame of phrase 1", m["hold"]), ("first close-up frame", m["closeup_first"]),
                            ("camera crosses the glass", GLASS_CROSSING), ("chime", m["chime"]),
                            ("last close-up frame", m["closeup_last"])):
            k = frame_sample(frame)
            print(f"{name:28} {frame:8.2f} {frame_time(frame):8.4f} {k:7d} {k - j:7d}")
        print(f"junction: sample {j - 1} = {saved[0][j - 1]:+.6f}/{saved[1][j - 1]:+.6f}, "
              f"sample {j} = {saved[0][j]:+.6f}/{saved[1][j]:+.6f}")
        print("windows at the junction, dBFS: " + ", ".join(
            f"last {ms} ms {windows_db(saved, j - round(ms * RATE / 1000), j):.1f}" for ms in (10, 50, 100, 400)) + " | " +
            ", ".join(f"first {ms} ms {windows_db(saved, j, j + round(ms * RATE / 1000)):.1f}" for ms in (10, 50, 100, 400)))
        one, two = [ch[:j] for ch in saved], [ch[j:] for ch in saved]
        print(f"integrated: film {meter.loudness(saved):.2f} LUFS, phrase 1 {meter.loudness(one):.2f}, "
              f"phrase 2 {meter.loudness(two):.2f} (one master gain, not normalised apart)")
        hit = hit_levels({s: [c[j:] for c in p] for s, p in final.items()}, ext["blocks"])["chime"]
        print(f"chime: +{hit['peak']:.2f} dB over the phrase's bed; 50 ms windows: chime {ext['chime_clear_db']:+.2f} dB "
              f"over the pane's swell")
    print(f"true peak {meter.db(meter.true_peak(saved)):.2f} dBTP, "
          f"sample peak {meter.db(max(max(map(abs, ch)) for ch in saved)):.2f} dBFS, "
          f"integrated {meter.loudness(saved):.2f} LUFS" + (" (lowered to the true-peak ceiling)" if info["limited"] else ""))
    balance, corr, fold = stereo(saved)
    print(f"balance L-R {balance:+.2f} dB, correlation {corr:+.2f}, mono fold-down {fold:+.2f} LU")
    print("pcm sha256 " + pcm_digest(out))


if __name__ == "__main__":
    main()
