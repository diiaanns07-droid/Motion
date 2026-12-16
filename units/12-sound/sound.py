"""12 · Sound environment: procedural winter ambience for Motion/01, standard library only.

    python units/12-sound/sound.py            ->  build/ambience.wav (48 kHz, stereo, PCM16)

Wind on the terrace, one distant car on the street behind the camera and the
soft resonance of a piano string. The street bus is heard more and more
through the glazing while the room bus fades in; both follow how much of the
frame each stage covers (core.contract.spans, evaluated on the 60 fps clock).
No samples, no network access, no playback.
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
OUT = ROOT / "build" / "ambience.wav"

# hyperframes-sound §5: true peak at -1 dBTP or lower (kept 0.5 dB under), mix around -16..-14 LUFS.
TARGET_LUFS = -16.0
CEILING_DBTP = -1.5
# hyperframes-sound §4: each hit sits 3-6 dB over the bed.
HIT_DB = {"car": 4.5, "string": 4.0}
FADE = (0.030, 0.120)          # raised-cosine edges in seconds; the first and last samples are exactly zero

# Street values to align with unit 04. frame: closest approach on the 60 fps clock.
CAR = {"frame": 103, "speed": 16.0, "lane_y": -18.0, "road_z": -5.0, "direction": 1}
# The string blooms as the finish|home post crosses the middle of the frame.
STRING = {"hz": 146.832, "edge": 2.4, "attack": 0.12, "inharmonicity": 0.00018, "t60": 7.5, "pan": 0.5}
WIND = {"base": 5.0, "gust": 1.5, "turbulence": 0.6}
ROOM_LEVEL = 0.43
# Seconds kept free of gusts before and after each cue, so every hit lands on a steady bed.
CLEAR = {"car": (0.75, 0.75), "string": (0.5, 0.75)}
# Repeated gusts rotate through distinct takes (hyperframes-sound §4); edge_mm sets the edge tone pitch.
TAKES = (
    {"name": "swell", "rise": 0.45, "fall": 0.65, "gain": 1.00, "whistle": 1.0, "edge_mm": 2.0,
     "humps": ((0.0, 1.0),)},
    {"name": "double", "rise": 0.22, "fall": 0.40, "gain": 0.90, "whistle": 0.6, "edge_mm": 1.5,
     "humps": ((-0.15, 0.7), (0.15, 1.0))},
    {"name": "puff", "rise": 0.15, "fall": 0.35, "gain": 0.85, "whistle": 0.0, "edge_mm": 2.0,
     "humps": ((0.0, 1.0),)},
)


# ---------------------------------------------------------------- clock and contract

class Timeline:
    """Control-rate view of the shot: one point per millisecond, frames on the 60 fps clock."""

    def __init__(self):
        fps, frames = SPEC["fps"], SPEC["frames"]
        if frames * RATE % fps:
            raise ValueError("the frame grid must land on whole samples")
        self.n = frames * RATE // fps
        self.duration = self.n / RATE
        self.times = [j * CTRL / RATE for j in range(self.n // CTRL + 2)]
        self.frames = [1.0 + t * fps for t in self.times]
        states = SPEC["panes"]["states"]
        weight = {s: i / (len(states) - 1) for i, s in enumerate(states)}
        # 0 while only shell is on screen, 1 once home fills the frame
        self.cozy = [sum((b - a) * weight[s] for s, (a, b) in contract.spans(f).items())
                     for f in self.frames]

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


def crossing_frame(edge):
    """Fractional 60 fps frame at which a post centre crosses the middle of the frame."""
    lo, hi = 1.0, float(SPEC["frames"])

    def side(frame):
        return contract.screen_x(frame, edge) - 0.5

    if side(lo) * side(hi) > 0:
        raise ValueError(f"post {edge} never crosses the middle of the frame")
    for _ in range(60):
        mid = 0.5 * (lo + hi)
        if side(lo) * side(mid) <= 0:
            hi = mid
        else:
            lo = mid
    return 0.5 * (lo + hi)


def frame_time(frame):
    return (frame - 1.0) / SPEC["fps"]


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


def onepole(x, cutoff):
    """One-pole low-pass, cutoff per control block or constant."""
    n = len(x)
    blocks = range(0, n, CTRL)
    if not isinstance(cutoff, list):
        cutoff = [cutoff] * len(blocks)
    y = [0.0] * n
    z = 0.0
    for start, fc in zip(blocks, cutoff):
        a = math.exp(-2.0 * math.pi * fc / RATE)
        b = 1.0 - a
        for i in range(start, min(start + CTRL, n)):
            z = b * x[i] + a * z
            y[i] = z
    return y


def partial(n, freq, amp, phase, t60=None):
    """Sine (optionally decaying to -60 dB in t60 s) by complex rotation, without per-sample trig."""
    w = cmath.exp(2j * math.pi * freq / RATE)
    if t60:
        w *= math.exp(-math.log(1000.0) / (t60 * RATE))
    z0 = amp * cmath.exp(1j * phase)
    return [z.imag for z in accumulate(repeat(w, n - 1), operator.mul, initial=z0)]


def smooth_random(rng, times, period, depth):
    """Slow random curve: knots every period seconds, cosine interpolation."""
    knots = [rng.uniform(-1.0, 1.0) for _ in range(int(max(times) / period) + 3)]
    out = []
    for t in times:
        x = t / period
        i = int(x)
        f = 0.5 - 0.5 * math.cos(math.pi * (x - i))
        out.append(depth * (knots[i] + (knots[i + 1] - knots[i]) * f))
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


# ---------------------------------------------------------------- sources

def plan_gusts(rng, duration, cues):
    """Gusts fill the gaps between on-screen events; each gust uses a different take.

    The longest take goes to the longest gap and is shortened if the gap is tight.
    """
    lo, hi = 0.2, duration - 0.2
    zones = sorted((t - CLEAR[name][0], t + CLEAR[name][1]) for name, t in cues.items())
    gaps, cursor = [], lo
    for a, b in zones:
        if a > cursor:
            gaps.append((cursor, min(a, hi)))
        cursor = max(cursor, b)
    if hi > cursor:
        gaps.append((cursor, hi))
    gaps = [g for g in sorted(gaps, key=lambda g: g[0] - g[1]) if g[1] - g[0] > 0.25][:len(TAKES)]
    gusts = []
    for (a, b), take in zip(gaps, sorted(TAKES, key=lambda t: -(t["rise"] + t["fall"]))):
        span = b - a
        fit = min(1.0, span / (0.75 * (take["rise"] + take["fall"]))) * rng.uniform(0.9, 1.0)
        rise, fall = take["rise"] * fit, take["fall"] * fit
        gusts.append({
            "take": take["name"], "centre": 0.5 * (a + b) + 0.5 * (rise - fall) + span * rng.uniform(-0.1, 0.1),
            "peak": WIND["gust"] * take["gain"] * rng.uniform(0.9, 1.1),
            "rise": rise, "fall": fall, "humps": tuple((o * fit, amp) for o, amp in take["humps"]),
            "whistle": take["whistle"], "edge_mm": take["edge_mm"],
        })
    gusts.sort(key=lambda g: g["centre"])
    side = 1.0 if rng.random() < 0.5 else -1.0
    for g in gusts:   # consecutive gusts sweep across the stereo field in opposite directions
        p0 = side * rng.uniform(0.25, 0.6)
        g["pan"] = (p0, p0 - side * rng.uniform(0.35, 0.7))
        side = -side
    return gusts


def gust_envelope(g, t):
    return sum(amp * bump(t, g["centre"] + offset, g["rise"], g["fall"]) for offset, amp in g["humps"])


def wind(tl, rng, gusts):
    """Winter wind on the terrace: a turbulent bed, gusts with their own pan, an edge tone in strong gusts.

    Most of the energy sits around 0.5-1 kHz, not under 150 Hz (hyperframes-sound §4).
    """
    base = WIND["base"]
    turb = smooth_random(rng, tl.times, 0.3, WIND["turbulence"])
    envelopes = [[gust_envelope(g, t) for t in tl.times] for g in gusts]
    band, level, air, low, tone, tone_hz, bal_l, bal_r, tone_l, tone_r = ([] for _ in range(10))
    for j, t in enumerate(tl.times):
        speed = base + turb[j] + sum(g["peak"] * e[j] for g, e in zip(gusts, envelopes))
        a = (speed / base) ** 1.5
        band.append(260.0 + 70.0 * speed)
        level.append(a)
        air.append(0.09 * a ** 1.3)
        low.append(0.28 * a ** 0.8)
        pan = 0.0
        gate, hz = 0.0, 600.0
        for g, e in zip(gusts, envelopes):
            span = g["rise"] + g["fall"] + 0.4
            u = min(1.0, max(0.0, (t - g["centre"] + g["rise"] + 0.2) / span))
            pan += e[j] * (g["pan"][0] + (g["pan"][1] - g["pan"][0]) * u)
            w = g["whistle"] * max(0.0, (e[j] - 0.4) / 0.6) ** 1.5
            if w > gate:
                # Aeolian edge tone: Strouhal 0.2 times wind speed over the edge thickness
                gate, hz = w, 0.2 * speed / (g["edge_mm"] / 1000.0)
        pan = max(-0.8, min(0.8, pan))
        theta = (pan + 1.0) * math.pi / 4.0
        bal_l.append(math.sqrt(2.0) * math.cos(theta))
        bal_r.append(math.sqrt(2.0) * math.sin(theta))
        tone.append(0.22 * gate)
        tone_hz.append(hz)
        wl, wr = pan_gains(0.5 * pan)
        tone_l.append(wl)
        tone_r.append(wr)
    n = tl.n
    common, left, right, edge = (noise(rng, n) for _ in range(4))
    src_l = [0.55 * c + 0.835 * x for c, x in zip(common, left)]
    src_r = [0.55 * c + 0.835 * x for c, x in zip(common, right)]
    rumble = unit_rms(svf(common, 105.0, 0.9, "bp"))
    whistle = unit_rms(svf(edge, tone_hz, 24.0, "bp"))
    r_level, r_air, r_low, r_tone = (tl.ramp(v) for v in (level, air, low, tone))
    out = []
    for src, bal, tpan in ((src_l, bal_l, tone_l), (src_r, bal_r, tone_r)):
        body = unit_rms(svf(src, band, 0.65, "bp"))
        hiss = unit_rms(svf(src, 4200.0, 0.7, "hp"))
        r_bal, r_tpan = tl.ramp(bal), tl.ramp(tpan)
        out.append([b * (lv * x + ar * h) + lw * rm + tn * tp * wh for b, lv, x, ar, h, lw, rm, tn, tp, wh in zip(
            r_bal, r_level, body, r_air, hiss, r_low, rumble, r_tone, r_tpan, whistle)])
    return out


def car_path(tl, frame):
    """Per control point: propagation delay in samples, 1/r, air cutoff, pan gains.

    The listener is the camera from core.contract.pose; the car passes the camera's x
    at the given 60 fps frame.
    """
    x0 = contract.pose(frame)[0]
    t0 = frame_time(frame)
    delay, gain, air, pan_l, pan_r = [], [], [], [], []
    for t, f in zip(tl.times, tl.frames):
        cx, cy, cz, _ = contract.pose(f)
        dx = x0 + CAR["direction"] * CAR["speed"] * (t - t0) - cx
        dy, dz = CAR["lane_y"] - cy, CAR["road_z"] - cz
        r = math.sqrt(dx * dx + dy * dy + dz * dz)
        delay.append(r / SOUND_SPEED * RATE)
        gain.append(1.0 / r)
        air.append(min(16000.0, max(2000.0, 9000.0 * 25.0 / r)))
        pl, pr = pan_gains(max(-0.85, min(0.85, dx / math.hypot(dx, dy))))
        pan_l.append(pl)
        pan_r.append(pr)
    return delay, gain, air, pan_l, pan_r


def car(tl, rng, frame):
    """One car passing on the street behind the camera, rendered at the car and propagated.

    A delay line of distance / speed of sound gives the Doppler glide, 1/r the level,
    a distance low-pass the air, the azimuth the pan.
    """
    delay, gain, air, pan_l, pan_r = car_path(tl, frame)
    loudest = max(gain)
    gain = [g / loudest for g in gain]
    pre = int(max(delay)) + 8
    m = tl.n + pre
    tire = unit_rms(svf(noise(rng, m), 950.0, 0.75, "bp"))
    slush = unit_rms(svf(noise(rng, m), 2800.0, 0.7, "hp"))
    # four cylinders, four strokes at about 1850 rpm: firing frequency 61.7 Hz and harmonics
    fire = 1850.0 / 60.0 * 2.0
    engine = [0.0] * m
    for h, amp in enumerate((0.35, 1.0, 0.55, 0.5, 0.3, 0.22, 0.12, 0.08), 1):
        engine = add(engine, partial(m, fire * h, amp, rng.uniform(0.0, 2.0 * math.pi)))
    rough = ramp([1.0 + v for v in smooth_random(rng, [j * CTRL / RATE for j in range(m // CTRL + 2)],
                                                 0.12, 0.25)], m)
    engine = unit_rms(mul(engine, rough))
    src = [a + 0.45 * b + 0.3 * c for a, b, c in zip(tire, slush, engine)]
    d = tl.ramp(delay)
    y = [0.0] * tl.n
    for i in range(tl.n):
        pos = i + pre - d[i]
        k = int(pos)
        f = pos - k
        y0, y1, y2, y3 = src[k - 1], src[k], src[k + 1], src[k + 2]
        c1 = 0.5 * (y2 - y0)
        c2 = y0 - 2.5 * y1 + 2.0 * y2 - 0.5 * y3
        c3 = 0.5 * (y3 - y0) + 1.5 * (y1 - y2)
        y[i] = ((c3 * f + c2) * f + c1) * f + y1
    y = mul(onepole(y, air), tl.ramp(gain))
    return mul(y, tl.ramp(pan_l)), mul(y, tl.ramp(pan_r))


def through_glass(tl, left, right):
    """Street bus heard from further inside as the room is finished: duller, quieter, narrower."""
    inside = [c * c for c in tl.cozy]   # the street stays open through shell and drawing
    cutoff = [16000.0 * (800.0 / 16000.0) ** v for v in inside]
    gain = tl.ramp([10.0 ** (-9.0 * v / 20.0) for v in inside])
    width = tl.ramp([1.0 - 0.6 * v for v in inside])
    left, right = svf(left, cutoff, 0.6, "lp"), svf(right, cutoff, 0.6, "lp")
    out_l, out_r = [], []
    for l, r, g, w in zip(left, right, gain, width):
        mid, side = 0.5 * (l + r), 0.5 * (l - r) * w
        out_l.append(g * (mid + side))
        out_r.append(g * (mid - side))
    return out_l, out_r


def room(tl, rng):
    """Warm, quiet room tone that fades in with the finished stages."""
    breath = smooth_random(rng, tl.times, 0.7, 0.12)
    level = tl.ramp([ROOM_LEVEL * c ** 1.5 * (1.0 + b)
                     for c, b in zip(tl.cozy, breath)])
    common, left, right = (noise(rng, tl.n) for _ in range(3))
    out = []
    for side in (left, right):
        src = [0.6 * c + 0.8 * x for c, x in zip(common, side)]
        body = unit_rms(svf(src, 300.0, 0.55, "bp"))
        upper = unit_rms(svf(src, 950.0, 0.7, "bp"))
        out.append([g * (b + 0.35 * u) for g, b, u in zip(level, body, upper)])
    return out


def string(tl, rng):
    """Soft resonance of one piano string (D3), as two detuned unison strings per partial.

    Stiff-string partials f_n = n f0 sqrt(1 + B n^2), a felt-soft spectrum, faster decay for
    higher partials, a slower second polarisation for the aftersound, a bloom instead of a
    hammer click. The bloom peaks when the finish|home post crosses the middle of the frame;
    the pan follows the home pane on screen. Early reflections of a small furnished room.
    """
    peak = frame_time(crossing_frame(STRING["edge"]))
    attack = round(STRING["attack"] * RATE)
    onset = round(peak * RATE) - attack
    m = tl.n - onset
    f0, stiffness, t60 = STRING["hz"], STRING["inharmonicity"], STRING["t60"]
    acc = [0.0] * m
    p = 1
    while p * f0 < 5000.0:
        fn = p * f0 * math.sqrt(1.0 + stiffness * p * p)
        amp = abs(math.sin(math.pi * p / 7.3)) * p ** -1.6 * math.exp(-(p - 1) / 12.0)
        decay = t60 / (1.0 + 0.09 * (p - 1) ** 1.5)
        cents = rng.uniform(0.6, 1.4)
        for ratio, share, life in ((2.0 ** (cents / 1200.0), 0.72, 1.0), (2.0 ** (-cents / 1200.0), 0.28, 2.8)):
            acc = add(acc, partial(m, fn * ratio, amp * share, rng.uniform(0.0, 2.0 * math.pi), decay * life))
        p += 1
    for i in range(attack):
        u = i / attack
        acc[i] *= u * u * (3.0 - 2.0 * u)
    dry = [0.0] * onset + acc
    pan_l, pan_r = [], []
    for f in tl.frames:
        home = contract.spans(f).get("home")
        centre = 0.0 if home is None else home[0] + home[1] - 1.0
        pl, pr = pan_gains(STRING["pan"] * centre)
        pan_l.append(pl)
        pan_r.append(pr)
    # reflection send: soft furnishings dull the top, the low end stays dry so the
    # fundamental is not combed and keeps the pan
    soft = svf(onepole(dry, 3800.0), 250.0, 0.7, "hp")
    reflections = (
        ((7.3, 0.30), (13.1, 0.21), (19.7, 0.16), (27.9, 0.11), (36.2, 0.07), (47.5, 0.05)),
        ((9.1, 0.28), (15.6, 0.20), (22.4, 0.14), (31.3, 0.10), (40.8, 0.06), (52.9, 0.04)),
    )
    out = []
    for pan, taps in zip((pan_l, pan_r), reflections):
        ch = mul(dry, tl.ramp(pan))
        for ms, g in taps:
            ch = add(ch, scale(delayed(soft, round(ms * RATE / 1000.0)), g))
        out.append(ch)
    return out


# ---------------------------------------------------------------- mix

def fade(x):
    """Raised-cosine fade in and out; x[0] and x[-1] become exactly zero."""
    a, b = (round(s * RATE) for s in FADE)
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


def hit_gain(bed_k, event_k, gain_db):
    """Event gain at which bed+event rises exactly gain_db over the bed alone in the loudest
    block of the event's body, and less everywhere else in it.

    Momentary loudness of bed+g*event in block j is zb + 2g*x + g^2*ze (x: cross term),
    convex in g, so the largest ratio over the body crosses the target once: bisection.
    """
    zb = meter.block_powers(bed_k)
    ze = meter.block_powers(event_k)
    cross = meter.block_cross(bed_k, event_k)
    body = body_blocks(event_k)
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


def combine(weighted):
    """Sum of (gain, [left, right]) pairs."""
    left = right = None
    for g, (l, r) in weighted:
        l, r = scale(l, g), scale(r, g)
        left = l if left is None else add(left, l)
        right = r if right is None else add(right, r)
    return [left, right]


def render(car_frame=CAR["frame"]):
    """Return final float stems (their sum is the mix) and a summary of the decisions."""
    tl = Timeline()
    seed = SPEC["seed"]

    def rng(name):
        # one stream per sound object: changing one object never reshuffles another
        return random.Random(f"motion/12/{seed}/{name}")

    # cue times on the listener's clock: the car's closest approach and the string's bloom peak
    car_gain = car_path(tl, car_frame)[1]
    string_frame = crossing_frame(STRING["edge"])
    frames = {"car": float(car_frame), "string": string_frame}
    cues = {"car": tl.times[max(range(len(car_gain)), key=car_gain.__getitem__)],
            "string": frame_time(string_frame)}
    gusts = plan_gusts(rng("gusts"), tl.duration, cues)
    stems = {
        "wind": through_glass(tl, *wind(tl, rng("wind"), gusts)),
        "car": through_glass(tl, *car(tl, rng("car"), car_frame)),
        "room": room(tl, rng("room")),
        "string": string(tl, rng("string")),
    }
    stems = {name: [fade(ch) for ch in pair] for name, pair in stems.items()}
    weighted = {name: [meter.k_weight(ch) for ch in pair] for name, pair in stems.items()}
    count = len(meter.block_powers(weighted["wind"]))
    blocks = {name: cue_block(cues[name], count) for name in HIT_DB}
    gains = dict.fromkeys(stems, 1.0)
    for _ in range(2):   # the second pass settles any overlap between the two hits
        for name in HIT_DB:
            bed = combine((gains[o], weighted[o]) for o in stems if o != name)
            gains[name] = hit_gain(bed, weighted[name], HIT_DB[name])
    mix_k = combine((gains[s], weighted[s]) for s in stems)
    master = 10.0 ** ((TARGET_LUFS - meter.integrated(meter.block_powers(mix_k))) / 20.0)
    final = {s: [scale(ch, gains[s] * master) for ch in pair] for s, pair in stems.items()}
    mix = combine((1.0, pair) for pair in final.values())
    peak = meter.true_peak(mix)
    ceiling = 10.0 ** (CEILING_DBTP / 20.0)
    limited = peak > ceiling
    if limited:
        final = {s: [scale(ch, ceiling / peak) for ch in pair] for s, pair in final.items()}
    info = {
        "samples": tl.n, "frames": SPEC["frames"], "fps": SPEC["fps"],
        "frames_cue": frames, "cues": cues, "blocks": blocks, "gusts": gusts,
        "gains_db": {s: meter.db(g) for s, g in gains.items()}, "master_db": meter.db(master),
        "limited": limited, "cozy": (tl.times, tl.cozy),
    }
    return final, info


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


def hit_levels(final, blocks):
    """Per hit, in dB of bed+event over the bed alone (400 ms blocks, 100 ms apart):
    at the cue block, and the highest and lowest values over the event's body."""
    weighted = {s: [meter.k_weight(ch) for ch in pair] for s, pair in final.items()}
    both = meter.block_powers(combine((1.0, weighted[s]) for s in final))
    out = {}
    for name, j in blocks.items():
        bed = meter.block_powers(combine((1.0, weighted[o]) for o in final if o != name))
        over = [meter.lufs(m) - meter.lufs(b) for m, b in zip(both, bed)]
        body = [over[i] for i in body_blocks(weighted[name])]
        out[name] = {"cue": over[j], "max": max(body), "min": min(body), "curve": over}
    return out


def main(argv=None):
    parser = argparse.ArgumentParser(description="Write the procedural ambience for Motion/01.")
    parser.add_argument("--out", type=Path, default=OUT, help="output WAV (default build/ambience.wav)")
    parser.add_argument("--car-frame", type=float, default=CAR["frame"],
                        help="closest approach of the car on the 60 fps clock; align with unit 04")
    parser.add_argument("--stems", action="store_true", help="also write each stem beside the mix")
    args = parser.parse_args(argv)
    if not 1 <= args.car_frame <= SPEC["frames"]:
        parser.error(f"--car-frame must be within 1..{SPEC['frames']}")
    final, info = render(args.car_frame)
    mix = combine((1.0, pair) for pair in final.values())
    pcm = to_pcm(*mix)
    write_wav(args.out, pcm)
    if args.stems:
        for name, pair in final.items():
            write_wav(args.out.with_name(f"{args.out.stem}-{name}.wav"), to_pcm(*pair))
    _, _, _, saved = read_wav(args.out)
    shown = args.out.resolve()
    shown = shown.relative_to(ROOT) if shown.is_relative_to(ROOT) else shown
    print(f"{shown}: {RATE} Hz, 2 ch, PCM16, {info['samples']} samples "
          f"= {info['frames']} frames at {info['fps']} fps")
    print(f"sample peak {meter.db(max(max(map(abs, ch)) for ch in saved)):.2f} dBFS, "
          f"true peak {meter.db(meter.true_peak(saved)):.2f} dBTP, "
          f"integrated {meter.loudness(saved):.2f} LUFS"
          + (" (lowered to the true-peak ceiling)" if info["limited"] else ""))
    for name, hit in hit_levels(final, info["blocks"]).items():
        print(f"{name}: +{hit['max']:.2f} dB over the bed at its loudest, +{hit['cue']:.2f} dB at the cue "
              f"{info['cues'][name]:.3f} s (frame {info['frames_cue'][name]:.1f} at {info['fps']} fps)")
    print("gusts: " + ", ".join(f"{g['take']} {g['centre']:.2f} s" for g in info["gusts"]))
    print("sha256 " + hashlib.sha256(args.out.read_bytes()).hexdigest())


if __name__ == "__main__":
    main()
