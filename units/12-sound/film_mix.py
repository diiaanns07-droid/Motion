"""12 · Film mix: the 22 s master of the interactive film, procedural, standard library only.

    python units/12-sound/film_mix.py              ->  build/film-mix-full.wav
    python units/12-sound/film_mix.py --mode fx    ->  build/film-mix-fx.wav (atmosphere and effects only)

    import film_mix
    pcm = film_mix.render(0, film_mix.N, 1729, "full")    # array('h'): L, R, L, R ... PCM16

48000 Hz, stereo, 1056000 samples per channel (22 s; 800 samples per frame of the 60 fps
export). Every output sample is a pure function of (its index, seed, mode): the film is
computed in fixed one-second tiles, and each tile recomputes 0.2 s of history from zero
state, far longer than any filter here remembers. So any split into blocks, any order,
a repeat or a seek into the middle of a tail gives the same PCM as the whole file.

Modes: "full" is the complete mix; "fx" is the same mix without the musical string, for
laying the film's existing music over it (one gain structure, nothing re-normalised).

The module is autonomous: no imports outside the standard library, no files read except
an optional spec/shot.json when it sits in the repository (marks and seed; built-in
values otherwise). It never plays sound and writes only when run as a script.
"""
import argparse
import cmath
import hashlib
import json
import math
import operator
import random
import sys
import wave
from array import array
from functools import lru_cache
from itertools import accumulate, repeat
from pathlib import Path

sys.dont_write_bytecode = True
RATE = 48000
FPS = 60                        # the export clock; t = (frame - 1) / 60
SPF = RATE // FPS               # 800 samples per frame
SECONDS = 22
N = SECONDS * RATE              # 1056000 samples per channel
CTRL = 48                       # absolute control grid: 1 ms
TILE = RATE                     # one-second tiles
WARM = 9600                     # history recomputed before each tile, samples
CHUNK = 4096                    # white noise is drawn in fixed chunks of absolute samples
MODES = ("full", "fx")
SEED = 1729
SOUND_SPEED = 328.0             # m/s in winter air, about -5 C

HERE = Path(__file__).resolve().parent
IN_REPO = HERE.parent.name == "units" and (HERE.parents[1] / "spec" / "shot.json").is_file()
ROOT = HERE.parents[1] if IN_REPO else Path.cwd()

# continuity.marks of the shot spec (60 fps frames of the original film); used when absent.
MARKS_FALLBACK = {"drawing_center": 81.248, "finish_center": 144.5, "home_center": 207.752,
                  "string_attack": 207.752, "hold": 288, "closeup_first": 289, "chime": 352, "closeup_last": 432}

# The 22 s film, seconds: two city angles, the four-window flight (original frames 1..288),
# the move in the room, the approach to the ornament (original frames 289..432), the final street.
CUTS = {"city_b": 3.1, "main": 4.0, "room": 8.8, "approach": 14.0, "street": 16.4}
THUDS = (18.37, 19.22, 20.23)   # dull hits on the final street, seconds


def _load_spec():
    """Marks and seed from spec/shot.json when the module sits in the repository and the
    values are usable; otherwise the built-in values. Never fails."""
    marks, seed = dict(MARKS_FALLBACK), SEED
    if IN_REPO:
        try:
            data = json.loads((HERE.parents[1] / "spec" / "shot.json").read_text(encoding="utf-8"))
            found = data.get("continuity", {}).get("marks", {})
            if all(isinstance(found.get(k), (int, float)) for k in MARKS_FALLBACK):
                marks = {k: found[k] for k in MARKS_FALLBACK}
            if isinstance(data.get("seed"), int):
                seed = data["seed"]
        except (OSError, ValueError, AttributeError):
            pass
    return marks, seed


MARKS, SPEC_SEED = _load_spec()


# ---------------------------------------------------------------- time

def sample_at(seconds):
    return round(seconds * RATE)


def main_frame(frame):
    """Film sample of an original frame 1..288 (the four-window flight starts at CUTS['main'])."""
    return sample_at(CUTS["main"]) + round((frame - 1) * SPF)


def approach_frame(frame):
    """Film sample of an original close-up frame 289..432 (the approach starts at CUTS['approach'])."""
    return sample_at(CUTS["approach"]) + round((frame - MARKS["closeup_first"]) * SPF)


def cue_samples():
    """Named cues in film samples."""
    return {
        "cut city_b": sample_at(CUTS["city_b"]), "cut main": sample_at(CUTS["main"]),
        "cut room": sample_at(CUTS["room"]), "cut approach": sample_at(CUTS["approach"]),
        "cut street": sample_at(CUTS["street"]),
        "line (drawing_center)": main_frame(MARKS["drawing_center"]),
        "home (string_attack)": main_frame(MARKS["string_attack"]),
        "chime (original 352)": approach_frame(MARKS["chime"]),
        **{f"thud {i}": sample_at(t) for i, t in enumerate(THUDS, 1)},
    }


def smootherstep(x):
    x = min(1.0, max(0.0, x))
    return x * x * x * (x * (6.0 * x - 15.0) + 10.0)


def raised(x):
    """Raised cosine 0 -> 1 for x in [0, 1], clamped."""
    x = min(1.0, max(0.0, x))
    return 0.5 - 0.5 * math.cos(math.pi * x)


def cross(t, centre, width):
    """0 before, 1 after a raised-cosine crossfade of the given width centred on centre."""
    return raised((t - centre) / width + 0.5)


def undb(value):
    return 10.0 ** (value / 20.0)


# ---------------------------------------------------------------- deterministic sources

@lru_cache(maxsize=1024)
def _chunk(key, c):
    r = random.Random(f"{key}/{c}").random
    return array("d", [2.0 * r() - 1.0 for _ in range(CHUNK)])


def white(key, a, b):
    """Uniform white noise in [-1, 1) at absolute samples a..b-1 of the stream named key.

    The stream is cut into fixed chunks of CHUNK samples, each seeded by (key, chunk index),
    so any sample can be reached without drawing the ones before it."""
    out = []
    c = a // CHUNK
    while a < b:
        lo = a - c * CHUNK
        hi = min(b - c * CHUNK, CHUNK)
        out.extend(_chunk(key, c)[lo:hi])
        a += hi - lo
        c += 1
    return out


@lru_cache(maxsize=4096)
def _knot(key, i):
    return random.Random(f"{key}/knot/{i}").uniform(-1.0, 1.0)


def wander(key, t, spacing):
    """Smooth random curve in about [-1, 1]: Catmull-Rom through random knots `spacing` s apart."""
    u = t / spacing
    i = math.floor(u)
    f = u - i
    p0, p1, p2, p3 = (_knot(key, i + d) for d in (-1, 0, 1, 2))
    return 0.5 * (2.0 * p1 + (p2 - p0) * f + (2.0 * p0 - 5.0 * p1 + 4.0 * p2 - p3) * f * f
                  + (3.0 * p1 - p0 - 3.0 * p2 + p3) * f * f * f)


def grid(fn, s0, s1):
    """fn(t) on the absolute 1 ms grid: one value per control block of samples s0..s1-1."""
    j0, j1 = s0 // CTRL, -(-s1 // CTRL)
    return [fn(j * CTRL / RATE) for j in range(j0, j1 + 1)]


def ramp(fn, s0, s1):
    """Per-sample linear interpolation of fn between absolute 1 ms grid points (s0 on the grid)."""
    if s0 % CTRL:
        raise ValueError("ramps start on the control grid")
    v = grid(fn, s0, s1)
    out = []
    extend = out.extend
    steps = range(CTRL)
    for a, b in zip(v, v[1:]):
        d = (b - a) / CTRL
        extend([a + d * i for i in steps])
    return out[:s1 - s0]


# ---------------------------------------------------------------- filters

def svf(x, cutoff, q, mode):
    """State-variable filter (Zavalishin's TPT form) from zero state. cutoff: Hz, or one value
    per 1 ms control block of x. mode: lp, bp (unity gain at the centre) or hp."""
    k = 1.0 / q
    n = len(x)
    y = [0.0] * n
    ic1 = ic2 = 0.0
    varying = isinstance(cutoff, list)
    for start in (range(0, n, CTRL) if varying else (0,)):
        fc = cutoff[start // CTRL] if varying else cutoff
        g = math.tan(math.pi * min(fc, 0.45 * RATE) / RATE)
        a1 = 1.0 / (1.0 + g * (g + k))
        a2 = g * a1
        a3 = g * a2
        stop = min(start + CTRL, n) if varying else n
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
    a = math.exp(-2.0 * math.pi * cutoff / RATE)
    b = 1.0 - a
    y = [0.0] * len(x)
    z = 0.0
    for i, v in enumerate(x):
        z = b * v + a * z
        y[i] = z
    return y


def taps(x, pattern):
    """Sum of delayed copies: pattern of (milliseconds, gain). Samples before x[0] count as zero."""
    out = [0.0] * len(x)
    for ms, g in pattern:
        d = round(ms * RATE / 1000.0)
        if d < len(x):
            out[d:] = [o + g * v for o, v in zip(out[d:], x)]
    return out


def mul(x, y):
    return list(map(operator.mul, x, y))


def scale(x, g):
    return [v * g for v in x]


def add(*signals):
    out = list(signals[0])
    for x in signals[1:]:
        out = list(map(operator.add, out, x))
    return out


def seal(pair, ms=10.0):
    """Close the end of an event: a raised-cosine release so its last sample is exactly zero."""
    m = round(ms * RATE / 1000.0)
    out = []
    for ch in pair:
        ch = list(ch)
        n = len(ch)
        for i in range(m):
            ch[n - 1 - i] *= 0.5 - 0.5 * math.cos(math.pi * i / (m - 1))
        out.append(ch)
    return out


def pan_gains(p):
    a = (p + 1.0) * math.pi / 4.0
    return math.cos(a), math.sin(a)


def unit_rms(x):
    rms = math.sqrt(sum(map(operator.mul, x, x)) / len(x))
    return [v / rms for v in x] if rms > 0 else list(x)


# ---------------------------------------------------------------- the beds (tiled)

def city_level(t):
    """Wind-borne loudness of the winter air on the boulevard: a slow random drift."""
    return 1.0 + 0.18 * wander("air/drift", t, 0.9) + 0.07 * wander("air/flutter", t, 0.23)


def street_open(t):
    """The open boulevard until the cut to the second angle (raised cosine over 60 ms)."""
    return 1.0 - cross(t, CUTS["city_b"], 0.06)


def street_muffled(t):
    """The same street heard muffled after the cut, receding with every interior shot."""
    level = cross(t, CUTS["city_b"], 0.06)
    level *= undb(RECEDE["room"] * cross(t, CUTS["room"], 0.04) + RECEDE["approach"] * cross(t, CUTS["approach"], 0.04))
    return level * (1.0 - cross(t, CUTS["street"], 0.03))


def room_presence(t):
    """0 on the boulevard; enters after the cut at city_b, full by the four-window flight."""
    a = CUTS["city_b"] + 0.08
    return smootherstep((t - a) / (CUTS["main"] - 0.05 - a)) * (1.0 - cross(t, CUTS["street"], 0.03))


def final_street(t):
    return cross(t, CUTS["street"], 0.03)


EMPTY_TAPS = (
    ((4.3, 0.42), (7.9, 0.36), (12.6, 0.31), (17.1, 0.27), (23.8, 0.22), (31.0, 0.18), (39.4, 0.14), (48.9, 0.11)),
    ((5.1, 0.41), (8.8, 0.35), (13.9, 0.30), (18.6, 0.26), (25.3, 0.21), (33.1, 0.17), (42.2, 0.13), (52.0, 0.10)),
)
WARM_TAPS = (
    ((3.1, 0.30), (5.7, 0.24), (8.9, 0.18), (12.4, 0.13), (17.8, 0.09), (24.6, 0.06)),
    ((3.9, 0.29), (6.6, 0.23), (10.2, 0.18), (14.1, 0.13), (19.5, 0.09), (27.3, 0.06)),
)


def beds(seed, s0, s1):
    """The continuous layers over samples s0..s1-1, each (left, right) as lists of floats.

    Filters start from zero state at s0; the caller keeps only the samples after the warm-up."""
    t0, t1 = s0 / RATE, s1 / RATE
    n = s1 - s0
    key = f"film12/{seed}"
    out = {}
    quiet = [0.0] * n

    # winter air: thin and wide; open on the boulevard, muffled after the first cut
    if t0 < CUTS["street"] + 0.05:
        common, left, right = (white(f"{key}/air/{c}", s0, s1) for c in "clr")
        level = ramp(city_level, s0, s1)
        opened, muffled = ramp(street_open, s0, s1), ramp(street_muffled, s0, s1)
        pair = []
        for side in (left, right):
            src = [0.25 * c + 0.97 * x for c, x in zip(common, side)]
            thin = svf(src, 2300.0, 0.8, "bp")
            hiss = svf(src, 6000.0, 0.7, "hp")
            body = svf(src, 650.0, 0.7, "bp")
            air = [lv * (a + 0.3 * h + 0.15 * b) for lv, a, h, b in zip(level, thin, hiss, body)]
            dull = svf(air, 1000.0, 0.6, "lp")
            g = undb(MUFFLE["air"])
            pair.append([o * a + g * m * d for o, a, m, d in zip(opened, air, muffled, dull)])
        out["air"] = pair

        # distant city: low, collected, slowly breathing
        common, left, right = (white(f"{key}/hum/{c}", s0, s1) for c in "clr")
        swell = ramp(lambda t: 1.0 + 0.15 * wander("hum/drift", t, 1.3), s0, s1)
        pair = []
        for side in (left, right):
            src = [0.8 * c + 0.6 * x for c, x in zip(common, side)]
            low = svf(svf(src, 320.0, 0.6, "lp"), 60.0, 0.7071, "hp")
            wash = svf(src, 900.0, 0.5, "bp")
            hum = [s * (a + 0.25 * b) for s, a, b in zip(swell, low, wash)]
            dull = svf(hum, 700.0, 0.6, "lp")
            g = undb(MUFFLE["hum"])
            pair.append([o * a + g * m * d for o, a, m, d in zip(opened, hum, muffled, dull)])
        out["hum"] = pair
    else:
        out["air"] = out["hum"] = (quiet, quiet)

    # the room: early reflections of the street that comes through, and its own quiet air
    if CUTS["city_b"] < t1 and t0 < CUTS["street"] + 0.05:
        presence = ramp(room_presence, s0, s1)
        drive = [0.5 * (a + b) for a, b in zip(svf(out["hum"][0], 700.0, 0.6, "lp"), svf(out["hum"][1], 700.0, 0.6, "lp"))]
        common, left, right = (white(f"{key}/room/{c}", s0, s1) for c in "clr")
        pair = []
        for side, pattern in zip((left, right), EMPTY_TAPS):
            src = [0.5 * c + 0.866 * x for c, x in zip(common, side)]
            tone = add(svf(src, 260.0, 0.6, "bp"), scale(svf(src, 1100.0, 0.8, "bp"), 0.35))
            er = taps(drive, pattern)
            pair.append([p * (0.08 * tn + 1.4 * e) for p, tn, e in zip(presence, tone, er)])
        out["room"] = pair
    else:
        out["room"] = (quiet, quiet)

    # the final street: its own place, starting on the cut
    if t1 > CUTS["street"] - 0.05:
        common, left, right = (white(f"{key}/street/{c}", s0, s1) for c in "clr")
        gain = ramp(final_street, s0, s1)
        swell = ramp(lambda t: 1.0 + 0.2 * wander("street/drift", t, 1.1), s0, s1)
        pair = []
        for side in (left, right):
            src = [0.45 * c + 0.89 * x for c, x in zip(common, side)]
            traffic = svf(svf(src, 900.0, 0.5, "lp"), 55.0, 0.7071, "hp")
            air = svf(src, 2200.0, 0.6, "bp")
            pair.append([g * s * (0.6 * a + 0.35 * b) for g, s, a, b in zip(gain, swell, traffic, air)])
        out["street"] = pair
    else:
        out["street"] = (quiet, quiet)
    return out


# ---------------------------------------------------------------- events (rendered whole, cached)

def partial(n, freq, amp, phase, t60):
    """Decaying sine by complex rotation: 60 dB down after t60 seconds."""
    w = cmath.exp(2j * math.pi * freq / RATE) * math.exp(-math.log(1000.0) / (t60 * RATE))
    z0 = amp * cmath.exp(1j * phase)
    return [z.imag for z in accumulate(repeat(w, n - 1), operator.mul, initial=z0)]


def diffuse(dry, rt, damp, level, key, pre=0.012, hp=150.0):
    """A diffuse tail: independent noise per channel whose power follows the dry power through
    an energy decay of 60 dB in rt seconds, after a short pre-delay."""
    a = math.exp(-math.log(1e6) / (rt * RATE))
    b = 1.0 - a
    p = 0.0
    env = []
    for v in dry:
        p = a * p + b * v * v
        env.append(math.sqrt(p))
    d = round(pre * RATE)
    env = [0.0] * d + env[:len(env) - d]
    out = []
    for side in "lr":
        z = unit_rms(svf(svf(white(f"{key}/{side}", 0, len(dry)), hp, 0.7071, "hp"), damp, 0.6, "lp"))
        out.append([level * e * v for e, v in zip(env, z)])
    return out


def chime_voice(seed):
    """The ornament's narrow metallic overtone: one partial as two close modes (a slow 0.7 Hz
    shimmer), a faint inharmonic sheen above it, a soft 1.5 ms touch; centred, close room."""
    rng = random.Random(f"film12/{seed}/chime")
    n = round(2.2 * RATE)
    f1 = 2349.32
    note = [0.0] * n
    for freq, amp, t60 in ((f1 + 0.35, 0.5, 1.5), (f1 - 0.35, 0.5, 1.6), (f1 * 2.756, 0.10, 0.35), (f1 * 0.5, 0.12, 0.9)):
        note = add(note, partial(n, freq, amp, rng.uniform(0.0, 2.0 * math.pi), t60))
    rise = round(0.0015 * RATE)
    for i in range(rise):
        note[i] *= math.sin(0.5 * math.pi * (i + 1) / rise) ** 2
    tail = diffuse(note, 0.35, 3000.0, 0.12, f"film12/{seed}/chime/room", pre=0.008)
    centre = scale(note, math.sqrt(0.5))
    return seal([add(centre, taps(onepole(note, 5000.0), pattern), t) for pattern, t in zip(WARM_TAPS, tail)])


def string_voice(seed):
    """The film's one musical gesture (full mode only): a soft D3 piano string at the home
    reveal, stiff-string partials as two unison strings, a short warm room; it fades out
    before the approach to the tree."""
    rng = random.Random(f"film12/{seed}/string")
    start = main_frame(MARKS["string_attack"])
    end = sample_at(CUTS["approach"] - 0.2)
    n = end - start
    f0, stiffness, t60 = 146.832, 0.00018, 7.0
    note = [0.0] * n
    p = 1
    while p * f0 < 4500.0:
        fn = p * f0 * math.sqrt(1.0 + stiffness * p * p)
        amp = abs(math.sin(math.pi * p / 7.3)) * p ** -1.7 * math.exp(-(p - 1) / 10.0)
        prompt = t60 / (1.0 + 0.12 * (p - 1) ** 1.5)
        cents = rng.uniform(0.25, 0.45)
        after = 0.25 * math.exp(-(p - 1) / 6.0)
        phase = rng.uniform(0.0, 2.0 * math.pi)
        for ratio, share, life in ((2.0 ** (cents / 1200.0), 1.0 - after, 1.0), (2.0 ** (-cents / 1200.0), after, 3.0)):
            note = add(note, partial(n, fn * ratio, amp * share, phase, prompt * life))
        p += 1
    rise = round(0.006 * RATE)
    for i in range(rise):
        note[i] *= math.sin(0.5 * math.pi * (i + 1) / rise) ** 2
    fade_from = sample_at(12.2) - start
    for i in range(fade_from, n):
        note[i] *= 1.0 - smootherstep((i - fade_from) / (n - 1 - fade_from))
    tail = diffuse(note, 0.4, 2600.0, 0.1, f"film12/{seed}/string/room", pre=0.006)
    send = svf(onepole(note, 4500.0), 700.0, 0.7071, "hp")
    centre = scale(note, math.sqrt(0.5))
    return seal([add(centre, taps(send, pattern), t) for pattern, t in zip(WARM_TAPS, tail)])


def thud_source(seed, take, n):
    """A dull hit at one metre, n samples: a low body with a falling pitch and a short mid knock."""
    body_hz, body_tau, knock_hz = ((78.0, 0.10, 420.0), (71.0, 0.12, 360.0), (86.0, 0.09, 520.0))[take]
    phase = 0.0
    x = [0.0] * n
    for i in range(round(0.8 * RATE)):
        t = i / RATE
        phase += 2.0 * math.pi * body_hz * (1.0 + 0.25 * math.exp(-t / 0.02)) / RATE
        x[i] = math.sin(phase) * math.exp(-t / body_tau)
    m = round(0.05 * RATE)
    knock = unit_rms(svf(white(f"film12/{seed}/thud/{take}/knock", 0, m), knock_hz, 1.1, "bp"))
    for i in range(m):
        x[i] += 1.6 * knock[i] * math.exp(-i / (0.012 * RATE))
    rise = round(0.0015 * RATE)
    for i in range(rise):
        x[i] *= math.sin(0.5 * math.pi * (i + 1) / rise) ** 2
    x = svf(x, 40.0, 0.7071, "hp")
    top = max(map(abs, x))
    return [v / top for v in x]


THUD_PLACES = ((21.0, -28.0), (11.0, 14.0), (5.5, -4.0))   # metres and degrees from the camera axis
STREET_RT = 1.1
CRITICAL_M = 6.0


def thud_voice(seed, index):
    """One dull hit on the final street placed at its distance: 1/r direct sound with air
    absorption and its own azimuth, a diffuse street tail whose level does not depend on the
    distance (direct-to-reverberant ratio 20 log10(6 m / r))."""
    n = round(1.6 * RATE)
    dry = thud_source(seed, index, n)
    r, az = THUD_PLACES[index]
    near = THUD_PLACES[-1][0]
    direct = onepole(scale(dry, near / r), 18000.0 * math.exp(-0.012 * r))
    gl, gr = pan_gains(0.9 * math.sin(math.radians(az)))
    tail = diffuse(dry, STREET_RT, 2400.0, near / CRITICAL_M, f"film12/{seed}/thud/{index}/street", pre=0.02)
    return seal([add(scale(direct, g), t) for g, t in zip((gl, gr), tail)])


# Levels in dB, set once from measurements of the default seed (see NOTES.md, Round 5).
LEVELS = {"air": -10.0, "hum": 0.0, "room": 0.0, "street": -2.2, "chime": -11.0, "string": -8.5, "thud": -3.0}
MUFFLE = {"air": 8.0, "hum": -3.0}           # the street through the second angle, relative to the open street
RECEDE = {"room": -4.0, "approach": -3.0}    # and further away in each interior shot
MASTER_DB = 1.7


VOICES = {"chime": chime_voice, "string": string_voice,
          "thud 1": lambda seed: thud_voice(seed, 0), "thud 2": lambda seed: thud_voice(seed, 1),
          "thud 3": lambda seed: thud_voice(seed, 2)}
MUSIC = ("string",)


@lru_cache(maxsize=None)
def voice(name, seed):
    """One finite sound rendered whole from its first sample, as two float arrays."""
    return tuple(array("d", ch) for ch in VOICES[name](seed))


def onsets():
    """First sample of every finite sound in the film."""
    out = {"chime": approach_frame(MARKS["chime"]), "string": main_frame(MARKS["string_attack"])}
    out.update({f"thud {i}": sample_at(t) for i, t in enumerate(THUDS, 1)})
    return out


def events(seed, mode):
    """(name, first sample, (left, right), gain) of every finite sound in the mode, by onset."""
    out = []
    starts = onsets()
    for name in layer_names(mode)[len(BEDS):]:
        level = LEVELS["thud"] if name.startswith("thud") else LEVELS[name]
        out.append((name, starts[name], voice(name, seed), undb(level)))
    return out


def master_gain(n0, n1):
    """Per-sample master gain: 40 ms raised-cosine fade in from sample 0 (exactly zero there)
    and 0.9 s out to the last sample (exactly zero there)."""
    head, tail = round(0.04 * RATE), round(0.9 * RATE)
    g = undb(MASTER_DB)
    out = []
    for n in range(n0, n1):
        if n < 0 or n >= N:
            out.append(0.0)
        elif n < head:
            out.append(g * (0.5 - 0.5 * math.cos(math.pi * n / head)))
        elif n >= N - tail:
            out.append(g * (0.5 + 0.5 * math.cos(math.pi * (n - (N - tail)) / (tail - 1))))
        else:
            out.append(g)
    return out


# ---------------------------------------------------------------- tiles and blocks

BEDS = ("air", "hum", "room", "street")


def tile_layers(k, seed, mode, warm=WARM):
    """Samples k*TILE .. (k+1)*TILE-1 of every layer, level and master gain applied:
    {name: (left, right)}. The beds are computed from warm samples earlier and cut."""
    a = k * TILE
    b = min(a + TILE, N)
    gain = master_gain(a, b)
    layers = beds(seed, a - warm, b)
    out = {}
    for name in BEDS:
        g = undb(LEVELS[name])
        out[name] = tuple(array("d", [g * m * v for m, v in zip(gain, ch[warm:])]) for ch in layers[name])
    for name, start, pair, g in events(seed, mode):
        lo, hi = max(a, start), min(b, start + len(pair[0]))
        chans = []
        for ch in pair:
            x = array("d", bytes(8 * (b - a)))
            if lo < hi:
                x[lo - a:hi - a] = array("d", [g * m * v for m, v in zip(gain[lo - a:hi - a], ch[lo - start:hi - start])])
            chans.append(x)
        out[name] = tuple(chans)
    return out


@lru_cache(maxsize=24)
def _tile(k, seed, mode, warm=WARM):
    """The mix of one tile: the layers summed in a fixed order (beds, then events by onset)."""
    layers = tile_layers(k, seed, mode, warm)
    left = right = None
    for name, (l, r) in layers.items():
        left = l if left is None else array("d", map(operator.add, left, l))
        right = r if right is None else array("d", map(operator.add, right, r))
    return left, right


def check_request(start_sample, count, seed, mode):
    if not isinstance(start_sample, int) or not isinstance(count, int) or count < 0:
        raise ValueError("start_sample and count are integers, count >= 0")
    if mode not in MODES:
        raise ValueError(f"mode is one of {MODES}")
    return SPEC_SEED if seed is None else int(seed)


def render_float(start_sample, count, seed=None, mode="full"):
    """(left, right) float samples start_sample .. start_sample+count-1; silence outside the film."""
    seed = check_request(start_sample, count, seed, mode)
    left, right = [], []
    n, end = start_sample, start_sample + count
    while n < end:
        if n < 0 or n >= N:
            stop = min(end, 0) if n < 0 else end
            left.extend([0.0] * (stop - n))
            right.extend([0.0] * (stop - n))
            n = stop
            continue
        k = n // TILE
        l, r = _tile(k, seed, mode)
        lo, hi = n - k * TILE, min(end - k * TILE, len(l))
        left.extend(l[lo:hi])
        right.extend(r[lo:hi])
        n += hi - lo
    return left, right


def layer_names(mode):
    """The layers of a mode in the order they are summed."""
    return list(BEDS) + [name for name, _ in sorted(onsets().items(), key=lambda kv: (kv[1], kv[0]))
                         if not (mode == "fx" and name in MUSIC)]


def render_layers(start_sample, count, seed=None, mode="full"):
    """{layer: (left, right)} over the request; summed in this order they give render_float."""
    seed = check_request(start_sample, count, seed, mode)
    out = {name: ([], []) for name in layer_names(mode)}
    n, end = start_sample, start_sample + count
    while n < end:
        if n < 0 or n >= N:
            stop = min(end, 0) if n < 0 else end
            for pair in out.values():
                for ch in pair:
                    ch.extend([0.0] * (stop - n))
            n = stop
            continue
        k = n // TILE
        layers = tile_layers(k, seed, mode)
        lo, hi = n - k * TILE, min(end - k * TILE, len(layers["air"][0]))
        for name, (l, r) in layers.items():
            out[name][0].extend(l[lo:hi])
            out[name][1].extend(r[lo:hi])
        n += hi - lo
    return out


def quantise(v):
    return max(-32768, min(32767, round(v * 32768.0)))


def render(start_sample, count, seed=None, mode="full"):
    """PCM16 samples start_sample .. start_sample+count-1 of the 22 s film, interleaved L, R.

    seed None takes the shot seed (1729). The result does not depend on how the film is cut
    into calls, on their order or on what was rendered before."""
    left, right = render_float(start_sample, count, seed, mode)
    pcm = array("h", bytes(4 * count))
    pcm[0::2] = array("h", map(quantise, left))
    pcm[1::2] = array("h", map(quantise, right))
    return pcm


def clear_caches(voices=True):
    """Forget cached tiles and noise (and the rendered events unless voices=False).
    Results stay the same; only the time changes."""
    for fn in (_tile, _chunk, _knot) + ((voice,) if voices else ()):
        fn.cache_clear()


# ---------------------------------------------------------------- files

def write_wav(path, seed=None, mode="full", block=TILE, start=0, count=N):
    """Write samples start..start+count-1 as a 48 kHz stereo PCM16 WAV, generated block by block.
    Returns the SHA-256 of the PCM data."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    digest = hashlib.sha256()
    with wave.open(str(path), "wb") as w:
        w.setnchannels(2)
        w.setsampwidth(2)
        w.setframerate(RATE)
        for a in range(start, start + count, block):
            pcm = render(a, min(block, start + count - a), seed, mode)
            if sys.byteorder == "big":
                pcm.byteswap()
            data = pcm.tobytes()
            digest.update(data)
            w.writeframes(data)
    return digest.hexdigest()


def main(argv=None):
    parser = argparse.ArgumentParser(description="Write the 22 s film mix (no playback).")
    parser.add_argument("--mode", choices=MODES + ("both",), default="full",
                        help="full mix, fx (atmosphere and effects only), or both files")
    parser.add_argument("--seed", type=int, default=None, help=f"noise seed (default {SPEC_SEED})")
    parser.add_argument("--out", type=Path, default=None, help="output WAV (default build/film-mix-<mode>.wav)")
    parser.add_argument("--block", type=int, default=TILE, help="samples per generated block (the result is the same)")
    args = parser.parse_args(argv)
    if args.block < 1:
        parser.error("--block must be positive")
    if args.out is not None and args.mode == "both":
        parser.error("--out names one file; use it with --mode full or --mode fx")
    for mode in (MODES if args.mode == "both" else (args.mode,)):
        out = args.out or ROOT / "build" / f"film-mix-{mode}.wav"
        digest = write_wav(out, args.seed, mode, args.block)
        shown = out.resolve()
        shown = shown.relative_to(ROOT) if shown.is_relative_to(ROOT) else shown
        print(f"{shown}: {RATE} Hz, 2 ch, PCM16, {N} samples = {N // SPF} frames at {FPS} fps, mode {mode}")
        print(f"pcm sha256 {digest}")
    print(f"{'cue':24} {'sample':>8} {'seconds':>9} {'frame':>8}")
    for name, k in cue_samples().items():
        print(f"{name:24} {k:8d} {k / RATE:9.4f} {1 + k / SPF:8.2f}")


if __name__ == "__main__":
    main()
