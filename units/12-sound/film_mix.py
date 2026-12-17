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

Layers (render_layers gives them apart; summed in order they are render_float): the beds air,
hum, pass, room and street, rendered per tile, and the finite sounds contact, string (full
only), rustle 1 and 2, chime and thud 1..3, each rendered whole from its first sample.

For the player: a stop at sample p lets stop_length(p) more samples sound under closing();
a resume at p opens over resume_length(p) samples with opening(); both never cut into a hit
listed by strikes(), so no hit is heard twice. session(steps) is the reference of what the
viewer hears through stops, real pauses and seeks.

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
    """Named cues in film samples: the cuts and the first sample of every sound."""
    out = {f"cut {name}": sample_at(t) for name, t in CUTS.items()}
    out.update(sorted(onsets().items(), key=lambda kv: kv[1]))
    return out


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


# ---------------------------------------------------------------- the story in film seconds

def main_time(frame):
    """Film time of an original frame 1..288 of the four-window flight."""
    return CUTS["main"] + (frame - 1.0) / FPS


def approach_time(frame):
    """Film time of an original close-up frame 289..432."""
    return CUTS["approach"] + (frame - MARKS["closeup_first"]) / FPS


def bump(t, centre, rise, fall):
    """Raised-cosine swell: 0 outside, 1 at centre."""
    if centre - rise < t <= centre:
        return 0.5 - 0.5 * math.cos(math.pi * (t - centre + rise) / rise)
    if centre < t < centre + fall:
        return 0.5 + 0.5 * math.cos(math.pi * (t - centre) / fall)
    return 0.0


# Winter air on the boulevard: two soft gusts, clear of the pass at its closest.
GUSTS = ((0.70, 0.45, 0.65, 0.40), (2.45, 0.35, 0.55, 0.30))     # centre, rise, fall (s), depth


def gust(t):
    return sum(d * bump(t, c, r, f) for c, r, f, d in GUSTS)


def city_level(t):
    """Wind-borne loudness of the winter air: a slow random drift and the two gusts."""
    return 1.0 + 0.15 * wander("air/drift", t, 0.9) + 0.06 * wander("air/flutter", t, 0.23) + gust(t)


def street_open(t):
    """The open boulevard until the cut to the second angle (raised cosine over 60 ms)."""
    return 1.0 - cross(t, CUTS["city_b"], 0.06)


def street_muffled(t):
    """The same street heard muffled from the cut on, receding with every interior shot."""
    level = cross(t, CUTS["city_b"], 0.06)
    level *= undb(RECEDE["room"] * cross(t, CUTS["room"], 0.04) + RECEDE["approach"] * cross(t, CUTS["approach"], 0.04))
    return level * (1.0 - cross(t, CUTS["street"], 0.03))


def room_presence(t):
    """0 on the boulevard; the room enters after the cut at city_b and is full by the flight."""
    a = CUTS["city_b"] + 0.08
    return smootherstep((t - a) / (CUTS["main"] - 0.05 - a)) * (1.0 - cross(t, CUTS["street"], 0.03))


def finish_progress(t):
    """0 while the room is bare (shell, drawing), 1 once finished: it runs while the finish
    stage crosses the frame, from 0.25 s before the drawing|finish post reaches the centre
    to 0.1 s before the finish|home post does (continuity.marks)."""
    a = main_time(MARKS["finish_center"]) - 0.25
    b = main_time(MARKS["home_center"]) - 0.10
    return smootherstep((t - a) / (b - a))


RT_EMPTY, RT_WARM = 0.85, 0.32            # s, 60 dB: bare concrete, then finished and lived in
DAMP_EMPTY, DAMP_WARM = 7000.0, 1800.0    # Hz: top of the reverberant field


def rt60(t):
    return RT_EMPTY + (RT_WARM - RT_EMPTY) * finish_progress(t)


def damping(t):
    return DAMP_EMPTY * (DAMP_WARM / DAMP_EMPTY) ** finish_progress(t)


def final_street(t):
    return cross(t, CUTS["street"], 0.03)


# The final street's own far traffic: one slow swell before the three hits.
FAR_CARS = ((17.15, 0.9, 1.1, 1.0),)


EMPTY_TAPS = (
    ((4.3, 0.42), (7.9, 0.36), (12.6, 0.31), (17.1, 0.27), (23.8, 0.22), (31.0, 0.18), (39.4, 0.14), (48.9, 0.11)),
    ((5.1, 0.41), (8.8, 0.35), (13.9, 0.30), (18.6, 0.26), (25.3, 0.21), (33.1, 0.17), (42.2, 0.13), (52.0, 0.10)),
)
WARM_TAPS = (
    ((3.1, 0.30), (5.7, 0.24), (8.9, 0.18), (12.4, 0.13), (17.8, 0.09), (24.6, 0.06)),
    ((3.9, 0.29), (6.6, 0.23), (10.2, 0.18), (14.1, 0.13), (19.5, 0.09), (27.3, 0.06)),
)


# ---------------------------------------------------------------- the beds (tiled)

def through(path_open, path_muffled, x, gain):
    """A street source on the boulevard (open) and through the second angle on (muffled):
    a crossfade between the source and its 700 Hz low-pass, never a sweeping filter."""
    dull = svf(x, 700.0, 0.6, "lp")
    return [o * a + gain * m * d for o, a, m, d in zip(path_open, x, path_muffled, dull)]


def beds(seed, s0, s1):
    """The continuous layers over samples s0..s1-1, each (left, right) as lists of floats.

    Filters start from zero state at s0; the caller keeps only the samples after the warm-up."""
    t0, t1 = s0 / RATE, s1 / RATE
    n = s1 - s0
    key = f"film12/{seed}"
    quiet = [0.0] * n
    out = dict.fromkeys(BEDS, (quiet, quiet))
    city = t0 < CUTS["street"] + 0.05
    inside = CUTS["city_b"] < t1 and city
    if city:
        opened, muffled = ramp(street_open, s0, s1), ramp(street_muffled, s0, s1)

        # winter air: thin and wide, brighter in the gusts
        common, left, right = (white(f"{key}/air/{c}", s0, s1) for c in "clr")
        level = ramp(city_level, s0, s1)
        centre = grid(lambda t: 2000.0 + 900.0 * gust(t), s0, s1)
        pair = []
        for side in (left, right):
            src = [0.25 * c + 0.97 * x for c, x in zip(common, side)]
            thin = svf(src, centre, 0.8, "bp")
            hiss = svf(src, 6000.0, 0.7, "hp")
            body = svf(src, 650.0, 0.7, "bp")
            air = [lv * (a + 0.3 * lv * h + 0.15 * b) for lv, a, h, b in zip(level, thin, hiss, body)]
            pair.append(through(opened, muffled, air, undb(MUFFLE["air"])))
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
            pair.append(through(opened, muffled, hum, undb(MUFFLE["hum"])))
        out["hum"] = pair

        # the distant pass, rendered whole, carried on the same two paths
        start = onsets()["pass"]
        lo, hi = max(s0, start), min(s1, start + span("pass"))
        if lo < hi:
            v = voice("pass", seed)
            pair = []
            for ch in v:
                x = [0.0] * n
                x[lo - s0:hi - s0] = ch[lo - start:hi - start]
                pair.append(through(opened, muffled, x, undb(MUFFLE["pass"])))
            out["pass"] = pair

    if inside:
        # the room: early reflections of the street that comes in, its reverberant field
        # (level with the square root of the decay time, top with the damping) and its own air
        presence = ramp(room_presence, s0, s1)
        progress = ramp(finish_progress, s0, s1)
        through_level = ramp(lambda t: street_muffled(t) * math.sqrt(rt60(t) / RT_EMPTY), s0, s1)
        closer = ramp(lambda t: undb(INSIDE_DB * cross(t, CUTS["room"], 0.04)), s0, s1)
        top = grid(damping, s0, s1)
        ga, gh, gp = (undb(LEVELS[name]) for name in ("air", "hum", "pass"))
        drive = [0.5 * (ga * (a + b) + gh * (c + d) + gp * (e + f)) for a, b, c, d, e, f in
                 zip(*out["air"], *out["hum"], *out["pass"])]
        dark = onepole(drive, 3000.0)
        common, left, right = (white(f"{key}/room/{c}", s0, s1) for c in "clr")
        pair = []
        for name, side, bare, furnished in zip("lr", (left, right), EMPTY_TAPS, WARM_TAPS):
            er_bare, er_warm = taps(drive, bare), taps(dark, furnished)
            field = svf(svf(white(f"{key}/room/field/{name}", s0, s1), 150.0, 0.7071, "hp"), top, 0.6, "lp")
            src = [0.5 * c + 0.866 * x for c, x in zip(common, side)]
            body, bright = svf(src, 240.0, 0.6, "bp"), svf(src, 1100.0, 0.8, "bp")
            warm = svf(src, 420.0, 0.7, "bp")       # bare concrete rings a little brighter than wood and cloth
            pair.append([pr * (ROOM["er"] * ((1.0 - p) * a + p * b) + ROOM["field"] * tl * f
                               + ROOM["tone"] * cl * (low + (0.35 - 0.33 * p) * high + 0.6 * p * w))
                         for pr, p, a, b, tl, f, cl, low, high, w in
                         zip(presence, progress, er_bare, er_warm, through_level, field, closer, body, bright, warm)])
        out["room"] = pair

    if t1 > CUTS["street"] - 0.05:
        # the final street: its own place from the cut on; far traffic, light air, two far cars
        common, left, right = (white(f"{key}/street/{c}", s0, s1) for c in "clr")
        gain = ramp(final_street, s0, s1)
        swell = ramp(lambda t: 1.0 + 0.15 * wander("street/drift", t, 1.1), s0, s1)
        cars = ramp(lambda t: sum(d * bump(t, c, r, f) for c, r, f, d in FAR_CARS), s0, s1)
        pair = []
        for side in (left, right):
            src = [0.45 * c + 0.89 * x for c, x in zip(common, side)]
            traffic = svf(svf(src, 900.0, 0.5, "lp"), 55.0, 0.7071, "hp")
            air = svf(src, 2200.0, 0.6, "bp")
            tyres = svf(src, 1400.0, 0.7, "bp")
            pair.append([g * (s * (0.6 * a + 0.35 * b) + 0.5 * c * h)
                         for g, s, a, b, c, h in zip(gain, swell, traffic, air, cars, tyres)])
        out["street"] = pair
    return out


# ---------------------------------------------------------------- events (rendered whole, cached)

def partial(n, freq, amp, phase, t60):
    """Decaying sine by complex rotation: 60 dB down after t60 seconds."""
    w = cmath.exp(2j * math.pi * freq / RATE) * math.exp(-math.log(1000.0) / (t60 * RATE))
    z0 = amp * cmath.exp(1j * phase)
    return [z.imag for z in accumulate(repeat(w, n - 1), operator.mul, initial=z0)]


def local_ramp(values, n):
    """Per-sample linear interpolation of control values spaced CTRL samples apart."""
    out = []
    for a, b in zip(values, values[1:]):
        d = (b - a) / CTRL
        out.extend([a + d * i for i in range(CTRL)])
        if len(out) >= n:
            break
    return out[:n]


def split3(x):
    """Below 250 Hz, 250 Hz..2 kHz and above 2 kHz; the three always add back to x."""
    low, high = svf(x, 250.0, 0.7071, "lp"), svf(x, 2000.0, 0.7071, "hp")
    return low, [v - a - b for v, a, b in zip(x, low, high)], high


def follower(x, rt):
    """Power of x carried through an energy decay of 60 dB in rt seconds, as an amplitude."""
    a = math.exp(-math.log(1e6) / (rt * RATE))
    b = 1.0 - a
    p = 0.0
    env = [0.0] * len(x)
    for i, v in enumerate(x):
        p = a * p + b * v * v
        env[i] = math.sqrt(p)
    return env


def diffuse(dry, rt, level, key, pre=0.015, decay=(1.15, 1.0, 0.55)):
    """A diffuse tail for a mono dry sound. In three bands the band's power drives the same band
    of independent noise in each channel through an energy decay of 60 dB in rt * decay[band]
    seconds (the top decays faster), after a pre-delay. The tail's energy over both channels
    is level^2 times the dry energy."""
    level /= math.sqrt(2.0)
    envs = [follower(b, rt * k) for b, k in zip(split3(dry), decay)]
    d = round(pre * RATE)
    envs = [[0.0] * d + e[:len(e) - d] for e in envs]
    out = []
    for side in "lr":
        bands = [unit_rms(b) for b in split3(svf(white(f"{key}/{side}", 0, len(dry)), 40.0, 0.7071, "hp"))]
        out.append([level * (e0 * z0 + e1 * z1 + e2 * z2) for e0, z0, e1, z1, e2, z2 in
                    zip(envs[0], bands[0], envs[1], bands[1], envs[2], bands[2])])
    return out


def grains(rng, density, width):
    """Sparse impulses: at each sample a grain starts with probability density[i] / RATE, with
    a size between 0.35 and 1 (no rare giant grain to stick out as a peak), a random sign and
    a decay of `width` seconds."""
    n = len(density)
    x = [0.0] * n
    tau = width * RATE
    for i, d in enumerate(density):
        if d > 0.0 and rng.random() < d / RATE:
            size = (0.35 + 0.65 * rng.random()) * (1.0 if rng.random() < 0.5 else -1.0)
            for j in range(i, min(n, i + round(5 * tau))):
                x[j] += size * math.exp(-(j - i) / tau)
    return x


PASS = {"start": 0.10, "end": 4.40, "closest": 1.85, "distance": 30.0, "speed": 9.0, "rpm": 1150.0}


def pass_voice(seed):
    """One car on a wet road far across the boulevard, left to right: tyre hush and a faint
    engine rendered at the car and carried to the camera through a delay line (r/c gives the
    Doppler glide), 1/r level, air absorption at 8 kHz, pan by azimuth; it comes out of and
    goes back behind the snowbanks, so its level also rises and falls at the ends."""
    key = f"film12/{seed}/pass"
    rng = random.Random(key)
    p = PASS
    n = span("pass")
    times = [p["start"] + j * CTRL / RATE for j in range(n // CTRL + 2)]
    xs = [p["speed"] * (t - p["closest"]) for t in times]
    rs = [math.hypot(x, p["distance"]) for x in xs]
    delays = [r / SOUND_SPEED * RATE for r in rs]
    pre = int(max(delays)) + 8
    m = n + pre + 4
    tyre = unit_rms(svf(white(key + "/tyre", 0, m), 850.0, 0.8, "bp"))
    hiss = unit_rms(svf(white(key + "/hiss", 0, m), 2900.0, 1.0, "bp"))
    fire = p["rpm"] / 60.0 * 2.0
    engine = [0.0] * m
    for h, amp in enumerate((0.5, 0.7, 0.6, 0.4, 0.25, 0.15), 2):
        engine = add(engine, partial(m, fire * h, amp, rng.uniform(0.0, 2.0 * math.pi), 1e9))
    src = [a + 0.45 * b + 0.3 * c for a, b, c in zip(tyre, hiss, unit_rms(engine))]
    delay = local_ramp(delays, n)
    y = [0.0] * n
    for i, d in enumerate(delay):
        pos = i + pre - d
        k = int(pos)
        f = pos - k
        y0, y1, y2, y3 = src[k - 1], src[k], src[k + 1], src[k + 2]
        y[i] = (((0.5 * (y3 - y0) + 1.5 * (y1 - y2)) * f + (y0 - 2.5 * y1 + 2.0 * y2 - 0.5 * y3)) * f
                + 0.5 * (y2 - y0)) * f + y1
    seen = [smootherstep((t - p["start"]) / 0.9) * (1.0 - smootherstep((t - p["end"] + 1.3) / 1.3)) for t in times]
    level = local_ramp([p["distance"] / r * s for r, s in zip(rs, seen)], n)
    y = mul(y, level)
    out, z = [], 0.0
    coeffs = [air_coeff(0.09 * r) for r in rs]
    for start in range(0, n, CTRL):
        a = coeffs[start // CTRL]
        for i in range(start, min(start + CTRL, n)):
            z = (1.0 - a) * y[i] + a * z
            out.append(z)
    pans = [pan_gains(0.85 * x / r) for x, r in zip(xs, rs)]
    return seal([mul(out, local_ramp([g[c] for g in pans], n)) for c in (0, 1)], 20.0)


def air_coeff(loss_db, freq=8000.0):
    """One-pole coefficient whose response loses exactly loss_db at freq."""
    g = 10.0 ** (-loss_db / 10.0)
    c = math.cos(2.0 * math.pi * freq / RATE)
    if g >= 1.0:
        return 0.0
    q = 1.0 - g * c
    return (q - math.sqrt(q * q - (1.0 - g) ** 2)) / (1.0 - g)


def contact_voice(seed):
    """The line appears: a drawing point touches a rough face and draws a short stroke. A soft
    12 ms touch, then fine grit that thickens with the pressure and lifts off after 0.4 s; heard
    in the bare room, its bright early reflections and a tail of RT_EMPTY."""
    key = f"film12/{seed}/contact"
    rng = random.Random(key)
    n = span("contact")
    m = round(0.42 * RATE)
    pressure = [smootherstep(i / (0.03 * RATE)) * (1.0 - 0.3 * i / m) * (1.0 - smootherstep((i - 0.34 * RATE) / (0.08 * RATE)))
                for i in range(m)]
    grit = grains(rng, [700.0 * p for p in pressure], 0.0004)
    grit = svf(svf(grit, 4500.0, 0.9, "bp"), 1800.0, 0.7071, "hp")
    rub = svf(white(key + "/rub", 0, m), 2600.0, 0.8, "bp")
    # under a light pressure the grains are rarer and weaker
    stroke = [0.8 * p * g + 0.3 * p * v for p, g, v in zip(pressure, unit_rms(grit), unit_rms(rub))]
    touch = 576                                   # 12 ms: the point settles on the face
    tick = svf(white(key + "/tick", 0, touch), 3200.0, 1.2, "bp")
    dry = stroke + [0.0] * (n - m)
    for i in range(touch):
        shape = math.sin(math.pi * (i + 1) / (touch + 1)) ** 2
        dry[i] += shape * (0.6 * tick[i] + 0.2 * math.sin(2 * math.pi * 4600 * i / RATE) * math.exp(-i / 190.0))
    gl, gr = pan_gains(-0.12)
    tail = diffuse(dry, RT_EMPTY, 0.85, key + "/room", pre=0.012)
    return seal([add(scale(dry, g), scale(taps(dry, pattern), 0.5), t)
                 for g, pattern, t in zip((gl, gr), EMPTY_TAPS, tail)])


RUSTLES = ((14.42, 0.24, 900.0, 2200.0, 6500.0, 1100.0, 0.30), (15.62, 0.19, 700.0, 2800.0, 5200.0, 800.0, 0.22))


def until_the_street(start, seconds):
    """Length of an interior sound: `seconds`, but never past the cut to the final street."""
    return min(round(seconds * RATE), sample_at(CUTS["street"]) - start)


def span(name):
    """Length in samples of a finite sound, known without rendering it."""
    start = onsets()[name]
    if name == "pass":
        return sample_at(PASS["end"]) - sample_at(PASS["start"])
    if name == "contact":
        return round(1.8 * RATE)
    if name == "string":
        return sample_at(CUTS["approach"] - 0.2) - start
    if name == "chime":
        return until_the_street(start, 2.2)
    if name.startswith("rustle"):
        return until_the_street(start, 1.0)
    return round(1.6 * RATE)                       # a thud and its street tail


def rustle_voice(seed, take):
    """A few needles brushing against each other, two different takes: dry grit in the high band,
    a faint swish of the branch, close and right of centre where the tree stands; warm room."""
    key = f"film12/{seed}/rustle/{take}"
    rng = random.Random(key)
    _, dur, rate, hp_hz, bp_hz, swish_hz, pan = RUSTLES[take]
    n = span(f"rustle {take + 1}")
    m = round(dur * RATE)
    shape = [math.sin(math.pi * (i + 1) / (m + 1)) ** 1.5 for i in range(m)] + [0.0] * (n - m)
    grit = svf(svf(grains(rng, [rate * s for s in shape], 0.0003), bp_hz, 0.8, "bp"), hp_hz, 0.7071, "hp")
    swish = svf(white(key + "/swish", 0, n), swish_hz, 0.7, "bp")
    dry = add(unit_rms(grit[:m]) + [0.0] * (n - m), [0.25 * s * v for s, v in zip(shape, unit_rms(swish))])
    gl, gr = pan_gains(pan)
    tail = diffuse(dry, RT_WARM, 0.45, key + "/room", pre=0.008)
    dark = onepole(dry, 3000.0)
    return seal([add(scale(dry, g), scale(taps(dark, pattern), 0.3), t) for g, pattern, t in zip((gl, gr), WARM_TAPS, tail)])


def chime_voice(seed):
    """The ornament's narrow metallic overtone: one partial as two close modes (a slow 0.7 Hz
    shimmer), a faint inharmonic sheen above it, a soft 1.5 ms touch; centred, close warm room."""
    rng = random.Random(f"film12/{seed}/chime")
    n = span("chime")
    f1 = 2349.32
    note = [0.0] * n
    for freq, amp, t60 in ((f1 + 0.35, 0.5, 1.5), (f1 - 0.35, 0.5, 1.6), (f1 * 2.756, 0.10, 0.35), (f1 * 0.5, 0.12, 0.9)):
        note = add(note, partial(n, freq, amp, rng.uniform(0.0, 2.0 * math.pi), t60))
    rise = round(0.0015 * RATE)
    for i in range(rise):
        note[i] *= math.sin(0.5 * math.pi * (i + 1) / rise) ** 2
    centre = scale(note, math.sqrt(0.5))
    send = onepole(note, 5000.0)
    return seal([add(centre, scale(taps(send, pattern), 0.5)) for pattern in WARM_TAPS])


def string_voice(seed):
    """The film's one musical gesture (full mode only): a soft D3 piano string at the home
    reveal, stiff-string partials as two unison strings, close warm reflections above 700 Hz
    only (the pitch stays dry and centred); it fades out before the approach to the tree."""
    rng = random.Random(f"film12/{seed}/string")
    start = main_frame(MARKS["string_attack"])
    n = span("string")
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
    send = svf(svf(onepole(note, 4500.0), 700.0, 0.7071, "hp"), 700.0, 0.7071, "hp")
    centre = scale(note, math.sqrt(0.5))
    return seal([add(centre, taps(send, pattern)) for pattern in WARM_TAPS])


def thud_source(seed, take, n):
    """A dull hit at the reference distance, n samples: a low body with a falling pitch that
    swells in over 4 ms, a short mid knock and a faint slap of the contact; each take its own
    size. The same energy for every take (RMS 0.25 over its first 0.3 s)."""
    body_hz, body_tau, knock_hz, slap_hz, knock, slap = THUD_TAKES[take]
    phase = 0.0
    x = [0.0] * n
    rise = 0.004 * RATE
    for i in range(round(0.8 * RATE)):
        t = i / RATE
        phase += 2.0 * math.pi * body_hz * (1.0 + 0.25 * math.exp(-t / 0.02)) / RATE
        x[i] = math.sin(phase) * math.exp(-t / body_tau) * (math.sin(0.5 * math.pi * min(1.0, (i + 1) / rise)) ** 2)
    m = round(6.0 * THUD_KNOCK_TAU * RATE)
    k_level, s_level = knock, slap
    knock = unit_rms(svf(white(f"film12/{seed}/thud/{take}/knock", 0, m), knock_hz, 1.1, "bp"))
    slap = unit_rms(svf(white(f"film12/{seed}/thud/{take}/slap", 0, m), slap_hz, 1.3, "bp"))
    for i in range(m):
        attack = math.sin(0.5 * math.pi * min(1.0, (i + 1) / 72.0)) ** 2
        x[i] += attack * (k_level * knock[i] * math.exp(-i / (THUD_KNOCK_TAU * RATE)) + s_level * slap[i] * math.exp(-i / (0.005 * RATE)))
    x = svf(x, 45.0, 0.7071, "hp")
    m = round(0.3 * RATE)
    rms = math.sqrt(sum(v * v for v in x[:m]) / m)
    # a soft knee on the first cycles: about 3 dB off the peaks, 0.3 dB off the level, and
    # low harmonics of the body that a small speaker can still play
    return [math.tanh(THUD_DRIVE * 0.25 * v / rms) / THUD_DRIVE for v in x]


THUD_DRIVE = 1.5
THUD_KNOCK_TAU = 0.030                      # s: a mid thump long enough for a phone to play it
# Three takes of the hit: body Hz, body decay s, knock Hz, slap Hz, knock and slap levels.
THUD_TAKES = ((78.0, 0.15, 650.0, 1400.0, 0.6, 0.2), (71.0, 0.17, 575.0, 1250.0, 0.6, 0.2),
              (86.0, 0.14, 800.0, 1600.0, 0.6, 0.2))


# The final street seen from the camera: metres and degrees (+ to the right) of each hit, the
# facade behind the hits and the one behind the camera (y, metres), and the street's reverb.
THUD_PLACES = ((21.0, -28.0), (11.0, 14.0), (5.5, -4.0))
STREET = {"rt": 1.1, "critical": 14.0, "facades": (24.0, -7.0), "reflect": 0.55}


def thud_voice(seed, index):
    """One dull hit placed on the street. Direct sound: level 1/r (the nearest hit is the
    reference), the knock dulled with distance, panned to its azimuth. One reflection from each
    facade (image sources: their extra path gives the delay, 1/r the level). A diffuse street
    tail whose level does not depend on the distance, so the direct-to-reverberant ratio is
    20 log10(critical / r): +8.1 dB at 5.5 m, +2.1 dB at 11 m, -3.5 dB at 21 m."""
    n = span(f"thud {index + 1}")
    dry = thud_source(seed, index, n)
    near = THUD_PLACES[-1][0]
    r, az = THUD_PLACES[index]
    xs, ys = r * math.sin(math.radians(az)), r * math.cos(math.radians(az))
    out = [[0.0] * n, [0.0] * n]

    def place(dist, lateral, delay, gain):
        y = onepole(scale(dry, gain * near / dist), 6000.0 * (near / dist) ** 0.8)
        gl, gr = pan_gains(0.9 * lateral / dist)
        d = round(delay * RATE)
        for ch, g in zip(out, (gl, gr)):
            ch[d:] = [a + g * v for a, v in zip(ch[d:], y)]

    place(r, xs, 0.0, 1.0)
    for wall in STREET["facades"]:
        image = math.hypot(xs, 2.0 * wall - ys)
        place(image, xs, (image - r) / SOUND_SPEED, STREET["reflect"])
    tail = diffuse(dry, STREET["rt"], near / STREET["critical"], f"film12/{seed}/thud/{index}/street",
                   pre=0.02, decay=(1.1, 1.0, 0.6))
    return seal([add(ch, t) for ch, t in zip(out, tail)])


# Levels in dB, set once from measurements of the default seed (see NOTES.md, Round 5).
LEVELS = {"air": -14.1, "hum": -5.3, "pass": -22.6, "room": 3.3, "street": -5.9, "contact": -28.2,
          "string": -10.6, "rustle": -31.1, "chime": -9.0, "thud": -1.1}
MUFFLE = {"air": 6.0, "hum": 2.7, "pass": 0.0}   # the street through the second angle, against the open street
RECEDE = {"room": -4.0, "approach": -3.0}         # and further away in each interior shot
ROOM = {"er": 0.66, "field": 0.0286, "tone": 0.0704}   # early reflections, reverberant field, the room's own air
INSIDE_DB = 0.0                                   # the room's air is closer once the camera is inside
MASTER_DB = 2.9


VOICES = {"pass": pass_voice, "contact": contact_voice, "string": string_voice, "chime": chime_voice,
          "rustle 1": lambda seed: rustle_voice(seed, 0), "rustle 2": lambda seed: rustle_voice(seed, 1),
          "thud 1": lambda seed: thud_voice(seed, 0), "thud 2": lambda seed: thud_voice(seed, 1),
          "thud 3": lambda seed: thud_voice(seed, 2)}
MUSIC = ("string",)
BEDS = ("air", "hum", "pass", "room", "street")


@lru_cache(maxsize=None)
def voice(name, seed):
    """One finite sound rendered whole from its first sample, as two float arrays."""
    return tuple(array("d", ch) for ch in VOICES[name](seed))


def onsets():
    """First sample of every finite sound in the film (the pass is carried by the beds)."""
    out = {"pass": sample_at(PASS["start"]), "contact": main_frame(MARKS["drawing_center"]),
           "string": main_frame(MARKS["string_attack"]), "chime": approach_frame(MARKS["chime"])}
    out.update({f"rustle {i}": sample_at(r[0]) for i, r in enumerate(RUSTLES, 1)})
    out.update({f"thud {i}": sample_at(t) for i, t in enumerate(THUDS, 1)})
    return out


def master_gain(n0, n1):
    """Per-sample master gain: 150 ms raised-cosine fade in from sample 0 (exactly zero there)
    and 0.9 s out to the last sample (exactly zero there)."""
    head, tail = round(0.15 * RATE), round(0.9 * RATE)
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
    starts = onsets()
    for name in layer_names(mode)[len(BEDS):]:
        start = starts[name]
        lo, hi = max(a, start), min(b, start + span(name))
        chans = [array("d", bytes(8 * (b - a))) for _ in range(2)]
        if lo < hi:                                   # rendered (once, whole) only when it is heard here
            g = undb(LEVELS[name.split(" ")[0]])
            for x, ch in zip(chans, voice(name, seed)):
                x[lo - a:hi - a] = array("d", [g * m * v for m, v in zip(gain[lo - a:hi - a], ch[lo - start:hi - start])])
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
                         if name not in BEDS and not (mode == "fx" and name in MUSIC)]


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
    for fn in (_tile, _chunk, _knot) + ((voice, strike_length) if voices else ()):
        fn.cache_clear()


# ---------------------------------------------------------------- pause, resume and seek (for the player)

PAUSE = 0.020          # s: the sound closes this fast after the picture stops (12 ms read as a tick)
RESUME = 0.030         # s: and opens this fast when the film goes on from the same sample
TAIL_RESUME = 0.25     # s: a slower opening when the stop fell inside a strike
STRIKE_DB = 20.0       # a hit is a strike until its 10 ms level is this far under its own peak
MIN_FADE = 0.001       # s: the shortest closing or opening


@lru_cache(maxsize=None)
def strike_length(name, seed):
    """Samples from a hit's first sample until its 10 ms level (both channels) stays STRIKE_DB
    under its own loudest 10 ms: about 0.35 s for a thud, 0.5 s for the chime, 2.3 s for the string."""
    left, right = voice(name, seed)
    w = 480
    levels = [sum(v * v for v in left[k:k + w]) + sum(v * v for v in right[k:k + w]) for k in range(0, len(left) - w + 1, w)]
    top = max(range(len(levels)), key=levels.__getitem__)
    floor = levels[top] * 10.0 ** (-STRIKE_DB / 10.0)
    last = max([top] + [k for k in range(top, len(levels)) if levels[k] >= floor])
    return (last + 1) * w


def strikes(mode="full", seed=None):
    """(first sample, end of the strike) of every hit in the mode: the line, the string (full
    mode), the rustles, the chime and the three thuds. The player never plays one of these twice."""
    seed = SPEC_SEED if seed is None else int(seed)
    starts = onsets()
    return sorted((starts[name], starts[name] + strike_length(name, seed)) for name in layer_names(mode)[len(BEDS):])


def stop_length(position, mode="full", seed=None):
    """Samples that still sound after a stop at `position` while they close: PAUSE, ended just
    before any hit that would begin inside it (that hit is then heard whole after the resume)."""
    n = round(PAUSE * RATE)
    for start, _ in strikes(mode, seed):
        if position <= start < position + n:
            n = max(round(MIN_FADE * RATE), start - position)
    return n


def resume_length(position, mode="full", seed=None):
    """Samples over which the sound opens again at `position`: RESUME, or TAIL_RESUME when
    `position` falls inside a strike (the rest of that hit comes back as a tail, never as a second
    strike); always ended before the next hit begins, which then plays whole."""
    n = round(RESUME * RATE)
    for start, end in strikes(mode, seed):
        if start < position < end:
            n = round(TAIL_RESUME * RATE)
    for start, _ in strikes(mode, seed):
        if position <= start < position + n:
            n = max(round(MIN_FADE * RATE), start - position)
    return n


def closing(n):
    """Raised cosine from 1 to exactly 0 over n samples."""
    return [0.5 + 0.5 * math.cos(math.pi * (i + 1) / n) for i in range(n)]


def opening(n):
    """Raised cosine from exactly 0 towards 1 over n samples."""
    return [0.5 - 0.5 * math.cos(math.pi * i / n) for i in range(n)]


def session(steps, seed=None, mode="full"):
    """What a viewer hears, (left, right) floats, for steps such as
        [("play", 0, 900000), ("pause", 2.0), ("play", 900000, 156000)]
    ("play", start, count) plays the film's samples start..start+count-1; ("pause", seconds)
    is silence while the picture stands still. A play that does not continue the one before
    (after a pause, or a seek) opens with resume_length(start) samples of fade; a play that is
    not continued closes with stop_length() more samples of the film after its end. Nothing is
    restarted: a tail goes on from the sample where it was, a hit is never struck twice."""
    left, right = [], []
    steps = list(steps)
    for i, step in enumerate(steps):
        if step[0] == "pause":
            gap = round(step[1] * RATE)
            left.extend([0.0] * gap)
            right.extend([0.0] * gap)
            continue
        _, start, count = step
        before = steps[i - 1] if i else None
        after = steps[i + 1] if i + 1 < len(steps) else None
        l, r = render_float(start, count, seed, mode)
        if not (before and before[0] == "play" and before[1] + before[2] == start):
            g = opening(min(count, resume_length(start, mode, seed)))
            l[:len(g)] = mul(l[:len(g)], g)
            r[:len(g)] = mul(r[:len(g)], g)
        if not (after and after[0] == "play" and after[1] == start + count):
            n = stop_length(start + count, mode, seed)
            tail_l, tail_r = render_float(start + count, n, seed, mode)
            g = closing(n)
            l += mul(tail_l, g)
            r += mul(tail_r, g)
        left.extend(l)
        right.extend(r)
    return left, right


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
    print(f"{'cue':14} {'sample':>8} {'seconds':>9} {'frame':>8}  strike ends (no second hit)")
    ends = dict(strikes("full", args.seed))
    for name, k in cue_samples().items():
        end = f"  {ends[k]:8d}  {ends[k] / RATE:8.4f} s" if k in ends and not name.startswith("cut") else ""
        print(f"{name:14} {k:8d} {k / RATE:9.4f} {1 + k / SPF:8.2f}{end}")
    print(f"stop closes in {PAUSE * 1000:.0f} ms, resume opens in {RESUME * 1000:.0f} ms "
          f"({TAIL_RESUME * 1000:.0f} ms inside a strike); neither crosses the first sample of a hit")


if __name__ == "__main__":
    main()
