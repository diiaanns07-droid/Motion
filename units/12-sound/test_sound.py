"""Checks for unit 12, standard library only.

    python units/12-sound/test_sound.py

The meter is checked against BS.1770 reference values first, then used on the file.
ffprobe and ffmpeg, when present, give an independent second reading; without them
those checks are skipped and reported as skipped.
"""
import ast
import importlib.util
import math
import operator
import os
import random
import shutil
import subprocess
import sys
import tempfile
import unittest
import wave
from pathlib import Path

sys.dont_write_bytecode = True
HERE = Path(__file__).resolve().parent
SCRIPT = HERE / "sound.py"


def load(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


sound = load("motion12_sound", SCRIPT)
meter = sound.meter
SPEC = sound.SPEC
RATE = sound.RATE
N = SPEC["frames"] * RATE // SPEC["fps"]
LSB = 1.0 / 32768.0
_cache = {}


def run_cli(*args, cwd=None, hashseed="0"):
    env = dict(os.environ, PYTHONHASHSEED=hashseed, PYTHONDONTWRITEBYTECODE="1")
    return subprocess.run([sys.executable, str(SCRIPT), *args], cwd=cwd, env=env,
                          check=True, capture_output=True, text=True).stdout


def produced():
    """Two separate runs of the command: the default one from another working directory,
    one more to a temporary file with a different hash seed. Cached for all tests."""
    if "files" not in _cache:
        tmp = tempfile.TemporaryDirectory()
        _cache["tmp"] = tmp
        second = Path(tmp.name) / "second.wav"
        run_cli(cwd=tmp.name, hashseed="1")
        run_cli("--out", str(second), hashseed="2")
        _cache["files"] = (sound.OUT, second)
    return _cache["files"]


def rendered():
    if "render" not in _cache:
        _cache["render"] = sound.render()
    return _cache["render"]


def produced_extended():
    """Two runs of --extended: the default path from another working directory and a temporary
    file with stems, each with its own hash seed. Cached for all tests."""
    if "extended" not in _cache:
        produced()
        tmp = Path(_cache["tmp"].name)
        second = tmp / "second-extended.wav"
        run_cli("--extended", cwd=str(tmp), hashseed="3")
        run_cli("--extended", "--out", str(second), "--stems", hashseed="4")
        _cache["extended"] = (sound.OUT_EXTENDED, second)
    return _cache["extended"]


def rendered_extended():
    if "extended_render" not in _cache:
        _cache["extended_render"] = sound.render_extended(first=rendered())
    return _cache["extended_render"]


def butterworth_lowpass(x, fc):
    """4th-order Butterworth low-pass as two biquads (RBJ)."""
    for q in (0.5411961, 1.3065630):
        w = 2.0 * math.pi * fc / RATE
        alpha, c = math.sin(w) / (2.0 * q), math.cos(w)
        a0 = 1.0 + alpha
        x = meter.biquad(x, (1 - c) / 2 / a0, (1 - c) / a0, (1 - c) / 2 / a0, -2 * c / a0, (1 - alpha) / a0)
    return x


def energy(x):
    return sum(map(operator.mul, x, x))


def speaker(x):
    """A small single speaker, for checking only: 4th-order Butterworth band 180 Hz..8 kHz."""
    for kind, fc in (("hp", 180.0), ("lp", 8000.0)):
        for q in (0.5411961, 1.3065630):
            w = 2.0 * math.pi * fc / RATE
            alpha, c = math.sin(w) / (2.0 * q), math.cos(w)
            a0 = 1.0 + alpha
            if kind == "lp":
                b = ((1 - c) / 2, 1 - c, (1 - c) / 2)
            else:
                b = ((1 + c) / 2, -(1 + c), (1 + c) / 2)
            x = meter.biquad(x, b[0] / a0, b[1] / a0, b[2] / a0, -2 * c / a0, (1 - alpha) / a0)
    return x


def window_db(x, a, b):
    """Mean square of a mono signal over samples a..b, in dBFS."""
    v = energy(x[a:b]) / max(1, b - a)
    return 10.0 * math.log10(v) if v > 0 else -math.inf


def fade_gain(i, length):
    return 0.5 - 0.5 * math.cos(math.pi * i / length) if i < length else 1.0


def padded(x):
    """Ten milliseconds of silence on both sides, as when playback starts and stops."""
    pad = [0.0] * round(0.01 * RATE)
    return pad + list(x) + pad


class Meter(unittest.TestCase):
    """The meter must reproduce reference values before its readings mean anything."""

    def test_k_weighting_matches_the_published_48k_table(self):
        for got, ref in zip(meter.k_coefficients(48000), meter.K_REFERENCE_48K):
            for g, r in zip(got, ref):
                self.assertAlmostEqual(g, r, places=12)

    def test_loudness_of_a_reference_sine(self):
        sine = [0.1 * math.sin(2 * math.pi * 997 * n / RATE) for n in range(5 * RATE)]
        self.assertAlmostEqual(meter.loudness([sine, sine]), -20.0, delta=0.02)
        self.assertAlmostEqual(meter.loudness([sine, [0.0] * len(sine)]), -23.01, delta=0.02)

    def test_true_peak_between_samples(self):
        x = [math.sin(math.pi * n / 2 + math.pi / 4) for n in range(4800)]
        for i in range(480):
            x[i] *= fade_gain(i, 480)
            x[-1 - i] *= fade_gain(i, 480)
        self.assertAlmostEqual(meter.db(max(map(abs, x))), -3.01, delta=0.01)
        self.assertAlmostEqual(meter.db(meter.true_peak([x])), 0.0, delta=0.05)

    def test_true_peak_search_is_exact(self):
        rng = random.Random(12)
        x = [0.3 * (2 * rng.random() - 1) for _ in range(4000)]
        self.assertEqual(meter.true_peak([x]), meter.true_peak([x], exhaustive=True))

    def test_click_scan_flags_gross_discontinuities(self):
        final, _ = rendered()
        for name in ("string", "car", "glass", "room"):
            left = final[name][0]
            self.assertLess(meter.click_scan(padded(left))[0], 8.0, name)
            for t in (1.0, 2.5, 3.9, 4.4):
                i = round(t * RATE) + 123
                if not any(left[i - 480:i + 480]):
                    continue
                rms = math.sqrt(energy(left[i - 4800:i + 4800]) / 9600)
                spike, dropout = list(left), list(left)
                spike[i] += 6.0 * rms                    # a click 6 dB over three times the local RMS
                dropout[i] = 0.0
                self.assertGreater(meter.click_scan(padded(spike))[0], 12.0, (name, t))
                if name == "glass":
                    self.assertGreater(meter.click_scan(padded(dropout))[0], 8.0, (name, t))
        tone = [0.0] * 4800 + [0.2 * math.sin(2 * math.pi * 147 * n / RATE + 1.0) for n in range(9600)]
        self.assertGreater(meter.click_scan(tone)[0], 8.0)   # a tone that starts without a fade


class File(unittest.TestCase):
    """The task's checks on the written file."""

    @classmethod
    def setUpClass(cls):
        cls.default, cls.second = produced()
        cls.rate, cls.nch, cls.width, cls.ch = sound.read_wav(cls.second)
        with wave.open(str(cls.second), "rb") as w:
            cls.params = w.getparams()

    def test_default_command_writes_build_ambience(self):
        self.assertEqual(self.default.relative_to(sound.ROOT).as_posix(), "build/ambience.wav")
        self.assertTrue(self.default.is_file())

    def test_repeated_runs_are_identical(self):
        self.assertEqual(self.default.read_bytes(), self.second.read_bytes())
        self.assertEqual(sound.pcm_digest(self.default), sound.pcm_digest(self.second))

    def test_in_process_render_matches_the_file(self):
        final, _ = rendered()
        pcm = sound.to_pcm(*sound.combine((1.0, pair) for pair in final.values()))
        with wave.open(str(self.second), "rb") as w:
            self.assertEqual(pcm.tobytes(), w.readframes(w.getnframes()))

    def test_format_and_exact_length(self):
        p = self.params
        self.assertEqual((p.nchannels, p.sampwidth, p.framerate, p.comptype), (2, 2, 48000, "NONE"))
        self.assertEqual(N * SPEC["fps"], SPEC["frames"] * RATE)   # 800 samples per frame, no rounding
        self.assertEqual(p.nframes, N)
        self.assertEqual(N, 230400)
        self.assertEqual(self.second.stat().st_size, 44 + 4 * N)

    def test_peak_below_minus_one(self):
        sample = max(max(map(abs, c)) for c in self.ch)
        self.assertLess(meter.db(sample), -1.0)
        self.assertLessEqual(meter.db(meter.true_peak(self.ch)), -1.0)

    def test_loudness_target(self):
        value = meter.loudness(self.ch)
        self.assertAlmostEqual(value, sound.TARGET_LUFS, delta=0.1)
        self.assertTrue(-16.5 <= value <= -14.0, value)

    def test_edges_start_and_end_at_zero(self):
        for c in self.ch:
            self.assertEqual(c[0], 0.0)
            self.assertEqual(c[-1], 0.0)
            self.assertLess(meter.db(max(map(abs, c[:48]))), -60.0)     # first millisecond
            self.assertLess(meter.db(max(map(abs, c[-48:]))), -60.0)    # last millisecond
            self.assertLessEqual(abs(c[1] - c[0]), 2 * LSB)
            self.assertLessEqual(abs(c[-1] - c[-2]), 2 * LSB)

    def test_edges_follow_the_fade(self):
        a, b = (round(s * RATE) for s in sound.FADE)
        bound = 1.5 * max(max(map(abs, c)) for c in self.ch)

        def inside(c):
            head = all(abs(c[i]) <= fade_gain(i, a) * bound + 2 * LSB for i in range(a))
            tail = all(abs(c[-1 - i]) <= fade_gain(i, b) * bound + 2 * LSB for i in range(b))
            return head and tail

        for c in self.ch:
            self.assertTrue(inside(c))
        # the same check rejects a file cut inside its fades
        self.assertFalse(inside(self.ch[0][round(0.015 * RATE):-round(0.06 * RATE)]))

    def test_no_clicks_from_silence_to_silence(self):
        for c in self.ch:
            ratio, where = meter.click_scan(padded(c))
            self.assertLess(ratio, 8.0, f"{ratio:.1f} at {where / RATE:.3f} s")
        final, _ = rendered()
        for name, pair in final.items():          # the string's strike and the car's dip included
            for c in pair:
                ratio, where = meter.click_scan(padded(c))
                self.assertLess(ratio, 8.0, f"{name}: {ratio:.1f} at {where / RATE:.3f} s")

    def test_no_dc_offset(self):
        for c in self.ch:
            self.assertLess(abs(sum(c) / len(c)), 1e-4)

    @unittest.skipUnless(shutil.which("ffprobe"), "ffprobe not installed")
    def test_ffprobe_reads_the_same_format(self):
        out = subprocess.run(["ffprobe", "-v", "error", "-show_entries",
                              "stream=codec_name,sample_rate,channels,duration_ts",
                              "-of", "default=noprint_wrappers=1", str(self.second)],
                             check=True, capture_output=True, text=True).stdout.split()
        self.assertEqual(sorted(out), sorted(["codec_name=pcm_s16le", "sample_rate=48000",
                                              "channels=2", f"duration_ts={N}"]))

    @unittest.skipUnless(shutil.which("ffmpeg"), "ffmpeg not installed")
    def test_ffmpeg_ebur128_agrees(self):
        log = subprocess.run(["ffmpeg", "-hide_banner", "-nostats", "-i", str(self.second),
                              "-af", "ebur128=peak=true", "-f", "null", "-"],
                             capture_output=True, text=True).stderr
        summary = log[log.rindex("Summary:"):].split()
        loud = float(summary[summary.index("I:") + 1])
        peak = float(summary[len(summary) - 1 - summary[::-1].index("Peak:") + 1])
        self.assertAlmostEqual(loud, meter.loudness(self.ch), delta=0.15)
        self.assertLessEqual(peak, -1.0)


class Street(unittest.TestCase):
    """One trajectory for picture and sound, measured from the moving camera."""

    def test_trajectory_is_the_shared_one(self):
        street, _ = sound.street()
        v = street["direction"] * street["speed_kmh"] / 3.6
        self.assertEqual((street["car_x_frame1"], street["speed_kmh"], street["lane_y"], street["road_z"]),
                         (-15.5, 20.0, -24.25, -0.45))
        for f in (1, 81.25, 190.51, 199, 207.75, 288):
            x, y, z = sound.car_at(f)
            self.assertAlmostEqual(x, -15.5 + v * (f - 1) / SPEC["fps"], places=12)
            self.assertEqual((y, z), (-24.25, -0.45))
            if hasattr(sound.contract, "car_origin") and "continuity" in SPEC:
                self.assertEqual(sound.car_at(f), sound.contract.car_origin(f))

    def test_three_car_moments_are_distinct(self):
        car = sound.car_markers()
        self.assertTrue(190.5 < car["x_match"] < 190.52, car["x_match"])
        self.assertEqual(car["nearest_sampled"], 199)
        self.assertTrue(car["x_match"] < car["nearest"] < car["arrival"])
        self.assertAlmostEqual(car["delay"], car["r_min"] / sound.SOUND_SPEED, places=12)
        self.assertTrue(0.065 < car["delay"] < 0.072, car["delay"])
        self.assertAlmostEqual(car["arrival"] - car["nearest"], car["delay"] * SPEC["fps"], places=9)

    def test_car_frame_only_shifts_the_clock(self):
        self.assertEqual(sound.car_offset(None), 0.0)
        for frame in (60.0, 120.0, 250.0):
            offset = sound.car_offset(frame)
            self.assertAlmostEqual(sound.car_markers(offset)["x_match"], frame, places=6)
            a, b = sound.car_at(100, offset), sound.car_at(101, offset)
            self.assertAlmostEqual((b[0] - a[0]) * SPEC["fps"] * 3.6, 20.0, places=9)
            self.assertEqual(a[1:], (-24.25, -0.45))

    def test_path_is_relative_to_the_moving_camera(self):
        tl = sound.Timeline()
        path = sound.car_path(tl)
        for j in (0, 1000, 3158, 3300, 4799):
            cx, cy, cz, _ = sound.contract.pose(tl.frames[j])
            x, y, z = sound.car_at(tl.frames[j])
            r = math.dist((cx, cy, cz), (x, y, z))
            self.assertAlmostEqual(path["r"][j], r, places=9)
            self.assertAlmostEqual(path["delay"][j], r / sound.SOUND_SPEED * RATE, places=6)
            self.assertAlmostEqual(path["air_db"][j], sound.AIR_DB_PER_M * r, places=9)
            self.assertAlmostEqual(math.sin(path["azimuth"][j]), (x - cx) / math.hypot(x - cx, y - cy), places=9)
        self.assertLess(path["azimuth"][0], 0.0)      # starts on the left
        self.assertGreater(path["azimuth"][-1], 0.0)  # leaves on the right

    def test_air_filter_loses_exactly_the_computed_decibels(self):
        for loss in (1.0, 2.03, 2.27):
            a = sound.air_coeff(loss)
            w = 2 * math.pi * 8000 / RATE
            gain = (1 - a) / abs(1 - a * complex(math.cos(w), -math.sin(w)))
            self.assertAlmostEqual(-20 * math.log10(gain), loss, places=9)


def doppler_ratio(x, t, f_source, span=0.5):
    """Measured frequency ratio of one engine harmonic around time t (Goertzel scan)."""
    a = round((t - span / 2) * RATE)
    seg = x[a:a + round(span * RATE)]
    n = len(seg)
    win = [0.5 - 0.5 * math.cos(2 * math.pi * i / (n - 1)) for i in range(n)]
    grid = [f_source * (1 + 0.0005 * k) for k in range(-16, 17)]
    power = []
    for f in grid:
        k = 2 * math.pi * f / RATE
        re = sum(v * w * math.cos(k * i) for i, (v, w) in enumerate(zip(seg, win)))
        im = sum(v * w * math.sin(k * i) for i, (v, w) in enumerate(zip(seg, win)))
        power.append(math.log(re * re + im * im))
    i = max(range(1, len(grid) - 1), key=power.__getitem__)
    d = 0.5 * (power[i - 1] - power[i + 1]) / (power[i - 1] - 2 * power[i] + power[i + 1])
    return (grid[i] + d * (grid[i + 1] - grid[i])) / f_source


class Mix(unittest.TestCase):
    """The review: one accent, layers on the spans, a collected distant car, no jerks."""

    @classmethod
    def setUpClass(cls):
        cls.final, cls.info = rendered()
        cls.hits = sound.hit_levels(cls.final, cls.info["blocks"])
        cls.mix = sound.combine((1.0, p) for p in cls.final.values())
        cls.attack = cls.info["cues"]["string"]

    def test_string_attack_lands_on_the_last_post(self):
        # round 3: the frame comes from continuity.marks (three decimals), so the tolerance is the
        # one tools/check_extension.py uses instead of the exact bisection of round 2
        frame = self.info["markers"]["string attack"]
        self.assertEqual(frame, sound.marks()[0]["string_attack"])
        self.assertLess(abs(sound.contract.screen_x(frame, sound.STRING["edge"]) - 0.5), 2e-5)
        self.assertTrue(207.7 < frame < 207.8, frame)
        onset = round(self.attack * RATE)
        for c in self.final["string"]:
            self.assertTrue(all(v == 0.0 for v in c[:onset]))
            self.assertNotEqual(c[onset + 24], 0.0)

    def test_string_is_the_one_accent(self):
        # round 3: the hit is measured at the strike; over the settling bed the tail rises further
        hit = self.hits["string"]
        self.assertTrue(3.0 <= hit["peak"] <= 6.0, hit["peak"])
        self.assertAlmostEqual(hit["peak"], sound.HIT_DB["string"], delta=0.05)
        m = meter.momentary([meter.k_weight(c) for c in self.mix])
        top = max(range(len(m)), key=m.__getitem__)
        self.assertTrue(self.attack - 0.2 <= 0.1 * top + 0.2 <= self.attack + 0.6, 0.1 * top + 0.2)
        self.assertLess(sum(v >= m[top] - 1.5 for v in m), len(m) // 4)    # no constant maximum
        before, after = sound.around(self.mix, self.attack)
        self.assertGreater(after - before, 2.0)

    def test_string_is_centred_natural_and_warm(self):
        onset = round(self.attack * RATE)
        left, right = (c[onset:onset + round(0.3 * RATE)] for c in self.final["string"])
        self.assertLess(abs(10 * math.log10(energy(left) / energy(right))), 0.5)
        env = [math.sqrt(energy(left[i:i + 48]) / 48) for i in range(0, round(0.2 * RATE), 48)]
        top = max(env)
        rise = next(i for i, v in enumerate(env) if v >= 0.9 * top) - next(i for i, v in enumerate(env) if v >= 0.1 * top)
        self.assertLess(rise, 30)                                  # milliseconds: a strike, not a swell
        early = butterworth_lowpass(left[480:5280], 400.0)
        late = butterworth_lowpass(left[-round(0.1 * RATE):], 400.0)
        late_all = left[-round(0.1 * RATE):]
        self.assertGreater(energy(late) / energy(late_all), energy(early) / energy(left[480:5280]))

    def test_tyre_band_steps_aside_for_the_string(self):
        a, b = round(self.attack * RATE), round((self.attack + 0.6) * RATE)

        def band(pair):
            out = 0.0
            for c in pair:
                seg = c[a:b]
                low, high = sound.svf(seg, 120.0, 0.7071, "lp"), sound.svf(seg, 1500.0, 0.7071, "hp")
                out += energy([x - y - z for x, y, z in zip(seg, low, high)])
            return out

        self.assertGreater(10 * math.log10(band(self.final["string"]) / band(self.final["car"])), 12.0)
        times, env = self.info["duck"]
        self.assertEqual(env[round(self.attack * 1000)], 1.0)
        self.assertEqual(env[round((self.attack - 0.3) * 1000)], 0.0)
        self.assertEqual(env[round((self.attack + 1.0) * 1000)], 0.0)

    def test_doppler_follows_the_moving_camera(self):
        car = [a + b for a, b in zip(*self.final["car"])]
        path = self.info["path"]
        harmonic = sound.CAR_SOURCE["rpm"] / 60.0 * 2.0 * 4
        for t, sign in ((0.6, 1), (4.2, -1)):
            expected = 1 - (path["r"][round((t + 0.25) * 1000)] - path["r"][round((t - 0.25) * 1000)]) / 0.5 / sound.SOUND_SPEED
            measured = doppler_ratio(car, t, harmonic)
            self.assertEqual(math.copysign(1, measured - 1), sign)
            self.assertLess(abs(1200 * math.log2(measured / expected)), 3.0)

    def test_layers_follow_the_spans(self):
        for name, (times, weights) in self.info["layers"].items():
            for j in (0, 1337, 2392, 3158, 3446, 4800):
                shares = sound.contract.spans(1 + times[j] * SPEC["fps"])
                want = sum((b - a) * sound.LAYERS[name][s] for s, (a, b) in shares.items())
                self.assertAlmostEqual(weights[j], want, places=12)
        head, tail = slice(round(0.05 * RATE), round(0.3 * RATE)), slice(round(4.47 * RATE), round(4.5 * RATE))
        level = {k: (sum(energy(c[head]) for c in v), sum(energy(c[tail]) for c in v)) for k, v in self.final.items()}
        self.assertGreater(level["wind"][0], 100 * level["glass"][0])
        self.assertGreater(level["wind"][0], 100 * level["room"][0])
        self.assertGreater(level["glass"][1], level["wind"][1])
        self.assertGreater(level["room"][1], level["wind"][1])

    def test_highs_fade_without_a_jerk(self):
        def top_band(pair, i):
            out = 0.0
            for c in pair:
                seg = c[i:i + 4800]
                out += energy([x - y for x, y in zip(seg, butterworth_lowpass(seg, 4000.0))])
            return 10 * math.log10(out + 1e-30)

        # round 3: the stage transition runs up to the string; after it the beds settle and the
        # phrase is released on purpose (tested by Sections and Extended)
        levels = [top_band(self.mix, i) for i in range(round(0.2 * RATE), round(self.attack * RATE), 4800)]
        steps = [b - a for a, b in zip(levels, levels[1:])]
        self.assertGreater(min(steps), -2.0)
        self.assertGreater(levels[-1] - levels[0], -10.0)          # the top dims, it is not cut off

    def test_wind_is_wide_thin_and_the_bed_is_not_in_the_basement(self):
        left, right = self.final["wind"]
        self.assertLess(sum(map(operator.mul, left, right)) / math.sqrt(energy(left) * energy(right)), 0.2)
        low = sum(energy(butterworth_lowpass(c, 300.0)) for c in self.final["wind"])
        self.assertLess(low / sum(energy(c) for c in self.final["wind"]), 0.05)
        bed = sound.combine((1.0, self.final[s]) for s in ("wind", "glass", "room"))
        share = sum(energy(butterworth_lowpass(c, 150.0)) for c in bed) / sum(energy(c) for c in bed)
        self.assertLess(share, 0.25)

    def test_car_stays_under_the_street_bed(self):
        street = meter.block_powers([meter.k_weight(c) for c in sound.combine((1.0, self.final[s]) for s in ("wind", "glass", "room"))])
        car = meter.block_powers([meter.k_weight(c) for c in self.final["car"]])
        worst = max(meter.lufs(c) - meter.lufs(s) for c, s in zip(car[1:-2], street[1:-2]))
        self.assertLessEqual(worst, sound.CAR_UNDER_STREET_DB + 0.05)

    def test_gusts_rotate_takes_and_leave_the_cues_clear(self):
        gusts = self.info["gusts"]
        self.assertGreaterEqual(len(gusts), 2)
        self.assertEqual(len({g["take"] for g in gusts}), len(gusts))
        sweeps = [math.copysign(1.0, g["pan"][1] - g["pan"][0]) for g in gusts]
        self.assertTrue(all(a != b for a, b in zip(sweeps, sweeps[1:])), sweeps)
        marks = self.info["markers"]
        for g in gusts:
            for name in ("post shell|drawing", "post drawing|finish"):
                self.assertGreater(abs(g["centre"] - sound.frame_time(marks[name])), sound.CLEAR["post"])
            self.assertFalse(self.attack - sound.CLEAR["string"][0] < g["centre"] < self.attack + sound.CLEAR["string"][1])
            self.assertGreater(abs(g["centre"] - self.info["cues"]["car"]), sound.CLEAR["car"])
        for a, b in zip(gusts, gusts[1:]):
            self.assertGreater(b["centre"] - a["centre"], 1.2)

    def test_balance_and_mono(self):
        balance, corr, fold = sound.stereo(self.mix)
        self.assertLess(abs(balance), 1.0)
        self.assertGreater(corr, 0.2)
        self.assertGreater(fold, -3.0)


class Sections(unittest.TestCase):
    """Round 3: the cold street and the warm room measured apart."""

    @classmethod
    def setUpClass(cls):
        cls.final, cls.info = rendered()
        cls.mix = sound.combine((1.0, p) for p in cls.final.values())
        cls.attack = cls.info["cues"]["string"]
        cls.cold = slice(0, sound.frame_sample(sound.marks()[0]["finish_center"]))
        cls.warm = slice(round(cls.attack * RATE), N)
        weighted = {s: [meter.k_weight(c) for c in p] for s, p in cls.final.items()}
        cls.zs = meter.block_powers(weighted["string"])
        cls.zb = meter.block_powers(sound.combine((1.0, weighted[s]) for s in cls.final if s != "string"))
        cls.mom = meter.momentary([meter.k_weight(c) for c in cls.mix])

    def test_cold_section(self):
        part = {k: sum(energy(c[self.cold]) for c in v) for k, v in self.final.items()}
        self.assertGreater(part["wind"], part["glass"] + part["room"])          # the open air leads
        bed = [c[self.cold] for c in sound.combine((1.0, self.final[s]) for s in ("wind", "glass", "room"))]
        low = sum(energy(butterworth_lowpass(c, 150.0)) for c in bed) / sum(energy(c) for c in bed)
        self.assertLess(low, 0.1)
        top = max(self.mom)
        cold_top = max(self.mom[:round(self.cold.stop / RATE / 0.1) - 3])
        self.assertLess(cold_top, top - 1.5)                                    # the accent is not here
        for c in self.mix:
            self.assertLess(meter.click_scan(c[self.cold])[0], 8.0)

    def test_warm_section(self):
        j = round(self.attack / 0.1)
        middle = [meter.lufs(self.zs[k]) - meter.lufs(self.zb[k]) for k in range(j + 3, j + 6)]
        self.assertGreater(min(middle), 3.0)                                    # the wind does not mask it
        before = meter.lufs(self.zb[j - 5])
        end = meter.lufs(self.zb[len(self.zb) - 4])
        self.assertLess(end, before - 6.0)                                      # no constant full-level noise
        self.assertLess(self.mom[-1], -28.0)                                    # a calm, natural end
        for c in self.mix:
            self.assertLess(meter.click_scan(c[self.warm])[0], 8.0)


class Extended(unittest.TestCase):
    """Round 3: --extended, the pause at the hold and the phrase after the touch."""

    @classmethod
    def setUpClass(cls):
        cls.default, cls.second = produced_extended()
        cls.basic = produced()[0]
        cls.final, cls.info = rendered_extended()
        cls.ext = cls.info["extended"]
        cls.j = cls.info["junction_sample"]
        _, _, _, cls.ch = sound.read_wav(cls.second)

    def test_two_runs_same_pcm_and_the_first_phrase_unchanged(self):
        self.assertEqual(self.default.read_bytes(), self.second.read_bytes())
        self.assertEqual(sound.pcm_digest(self.default), sound.pcm_digest(self.second))
        with wave.open(str(self.second), "rb") as w:
            p = w.getparams()
            data = w.readframes(p.nframes)
        self.assertEqual((p.nchannels, p.sampwidth, p.framerate, p.comptype), (2, 2, 48000, "NONE"))
        self.assertEqual(p.nframes, 345600)
        self.assertEqual(self.j, 230400)
        with wave.open(str(self.basic), "rb") as w:
            self.assertEqual(data[:4 * self.j], w.readframes(w.getnframes()))
        pcm = sound.to_pcm(*sound.combine((1.0, pair) for pair in self.final.values()))
        self.assertEqual(pcm.tobytes(), data)                                   # in process = command

    def test_stems_beside_the_extended_file(self):
        for name in self.final:
            path = self.second.with_name(f"{self.second.stem}-{name}.wav")
            with wave.open(str(path), "rb") as w:
                self.assertEqual(w.getnframes(), 345600, name)

    def test_chime_on_its_sample(self):
        m, _ = sound.marks()
        self.assertEqual(sound.frame_sample(m["chime"]), 280800)
        self.assertEqual(sound.frame_sample(m["chime"]) - sound.frame_sample(m["closeup_first"]), 50400)
        self.assertEqual((m["chime"] - m["hold"] - 1) * 800, 50400)              # tools/check_extension.py
        self.assertEqual((self.ext["chime_absolute"], self.ext["chime_local"]), (280800, 50400))
        for c in self.final["chime"]:
            self.assertTrue(all(v == 0.0 for v in c[:280800]))
            self.assertNotEqual(c[280800 + 24], 0.0)

    def test_junction_is_silent_on_both_sides(self):
        for c in self.ch:
            self.assertEqual((c[self.j - 1], c[self.j]), (0.0, 0.0))
            self.assertLess(meter.db(max(map(abs, c[self.j - 480:self.j]))), -60.0)   # last 10 ms, peak
            self.assertLess(meter.db(max(map(abs, c[self.j:self.j + 480]))), -50.0)   # first 10 ms: the attack
        self.assertLess(sound.windows_db(self.ch, self.j - 480, self.j), -60.0)      # RMS, as the command prints
        self.assertLess(sound.windows_db(self.ch, self.j, self.j + 480), -60.0)
        first = meter.momentary([meter.k_weight(c[:self.j]) for c in self.ch])
        self.assertLess(first[-1], -28.0)

    def test_no_click_after_0_2_or_15_seconds_of_silence(self):
        for pause in (0.0, 2.0, 15.0):
            for c in self.ch:
                joined = c[self.j - RATE:self.j] + [0.0] * round(pause * RATE) + c[self.j:self.j + RATE]
                ratio, where = meter.click_scan(joined)
                self.assertLess(ratio, 8.0, (pause, where))

    def test_chime_is_the_one_accent_of_the_close_up(self):
        second = {s: [c[self.j:] for c in p] for s, p in self.final.items()}
        hit = sound.hit_levels(second, self.ext["blocks"])["chime"]
        self.assertTrue(3.0 <= hit["peak"] <= 6.0, hit["peak"])
        self.assertAlmostEqual(hit["peak"], sound.CHIME_DB, delta=0.05)
        self.assertGreaterEqual(self.ext["chime_clear_db"], sound.CHIME_CLEAR_DB - 0.02)
        mix = sound.combine((1.0, p) for p in second.values())
        z = meter.block_powers([meter.k_weight(c) for c in mix], block=0.05, hop=0.01)
        loudest = max(range(len(z)), key=z.__getitem__) * 0.01
        self.assertLess(abs(loudest - self.ext["chime_local"] / RATE), 0.05)

    def test_close_up_moves_from_street_to_glass(self):
        def level(names, a, b):
            return 10 * math.log10(sum(energy(c[self.j + round(a * RATE):self.j + round(b * RATE)])
                                       for n in names for c in self.final[n]) + 1e-30)
        self.assertGreater(level(("glass", "car"), 0.1, 0.5) - level(("glass", "car"), 1.2, 1.6), 10.0)
        ring = meter.block_powers([meter.k_weight(c[self.j:]) for c in self.final["resonance"]], block=0.05, hop=0.01)
        top = max(range(len(ring)), key=ring.__getitem__)
        crossing = sound.frame_time(sound.GLASS_CROSSING) - sound.frame_time(sound.marks()[0]["closeup_first"])
        self.assertLess(abs(top * 0.01 + 0.025 - crossing), 0.1)
        self.assertLess(meter.lufs(ring[0]), meter.lufs(ring[top]) - 10.0)

    def test_string_tail_is_the_same_note_fading_behind(self):
        attack = self.info["cues"]["string"]
        short = sound.string(N, random.Random(f"motion/12/{SPEC['seed']}/string"), attack)
        long = sound.string(345600, random.Random(f"motion/12/{SPEC['seed']}/string"), attack)
        for a, b in zip(short, long):
            self.assertEqual(a, b[:N])
        a, b = sound.CONT["string_fade"]
        for c in self.final["string"]:
            self.assertTrue(all(v == 0.0 for v in c[self.j + round(b * RATE):]))
        start = level = lambda n: sum(energy(c[self.j:self.j + round(0.5 * RATE)]) for c in self.final[n])
        self.assertLess(start("string"), start("glass"))                       # behind the street

    def test_car_keeps_driving_away(self):
        z = meter.block_powers([meter.k_weight(c[self.j:]) for c in self.final["car"]])
        self.assertLessEqual(max(meter.lufs(v) for v in z[2:-3]), meter.lufs(z[2]) + 0.5)
        tl = sound.Timeline(first=289.0, frames=144, home=True)
        azimuth = [math.degrees(a) for a in sound.car_path(tl)["azimuth"]]
        self.assertGreater(min(azimuth), 17.0)
        self.assertTrue(all(b >= a - 1e-9 for a, b in zip(azimuth, azimuth[1:])))

    def test_full_film_loudness_peak_and_mono(self):
        film = meter.loudness(self.ch)
        one = meter.loudness([c[:self.j] for c in self.ch])
        two = meter.loudness([c[self.j:] for c in self.ch])
        self.assertTrue(-18.0 <= film <= -16.0, film)
        self.assertAlmostEqual(one, sound.TARGET_LUFS, delta=0.1)
        self.assertLess(two, one - 3.0)                                         # not normalised apart
        self.assertLessEqual(meter.db(meter.true_peak(self.ch)), -1.0)
        for part in (self.ch, [c[:self.j] for c in self.ch], [c[self.j:] for c in self.ch]):
            balance, corr, fold = sound.stereo(part)
            self.assertLess(abs(balance), 1.0)
            self.assertGreater(corr, 0.2)
            self.assertGreater(fold, -3.0)

    def test_marks_from_continuity_with_a_fallback(self):
        m, source = sound.marks()
        spec_marks = SPEC.get("continuity", {}).get("marks")
        if spec_marks:
            self.assertEqual((m, source), (dict(spec_marks), "continuity.marks"))
        for key, value in sound.MARKS_FALLBACK.items():
            self.assertEqual(m[key], value)

    def test_glass_crossing_matches_the_close_up_camera(self):
        path = sound.ROOT / "core" / "extension.py"
        if not path.exists():
            self.skipTest("core/extension.py is not on this base")
        sys.path.insert(0, str(path.parent))
        try:
            extension = load("motion_extension", path)
        finally:
            sys.path.remove(str(path.parent))
        self.assertTrue(342 < sound.GLASS_CROSSING < 343)
        for plane in SPEC["continuity"]["glass_y"]:
            frame = sound.bisect(lambda f: extension.camera_at(f)[0][1] - plane, 289.0, 432.0)
            self.assertTrue(342 < frame < 343, (plane, frame))


class Showing(unittest.TestCase):
    """Round 4: the pause the viewer chooses, then the chime through one small speaker.

    The player stops the long file at the hold and resumes it at sample 230400 after any
    pause; here that pause is digital silence of 0, 2 or 15 s. One small speaker is the mono
    sum through a 180 Hz..8 kHz band. These checks guard the master against regressions."""

    W = round(0.05 * RATE)

    @classmethod
    def setUpClass(cls):
        _, cls.second = produced_extended()
        _, _, _, cls.ch = sound.read_wav(cls.second)
        cls.final, cls.info = rendered_extended()
        cls.j = cls.info["junction_sample"]
        cls.chime = cls.info["extended"]["chime_absolute"]

    def scenario(self, pause, chain):
        """Last second of phrase 1, the pause, the first 1.5 s of phrase 2, through a chain."""
        gap = [0.0] * round(pause * RATE)
        mono = [0.5 * (a + b) for a, b in zip(*self.ch)]
        x = mono[self.j - RATE:self.j] + gap + mono[self.j:self.j + round(1.5 * RATE)]
        return speaker(x) if chain == "small" else x, RATE + len(gap)

    def test_chime_heard_in_mono_and_on_a_small_speaker_after_any_pause(self):
        for pause in (0.0, 2.0, 15.0):
            for chain in ("mono", "small"):
                x, start = self.scenario(pause, chain)
                onset = start + self.chime - self.j
                rise = window_db(x, onset, onset + self.W) - window_db(x, onset - self.W, onset)
                self.assertGreater(rise, 6.0, (pause, chain, rise))
                loudest = max(range(start, len(x) - self.W, 480), key=lambda k: energy(x[k:k + self.W]))
                self.assertLess(abs(loudest - onset), self.W, (pause, chain))

    def test_pause_stays_silent_and_the_junction_quiet_in_mono(self):
        for pause in (0.0, 2.0, 15.0):
            for chain in ("mono", "small"):
                x, start = self.scenario(pause, chain)
                self.assertLess(window_db(x, RATE - self.W, RATE), -65.0, (pause, chain))      # end of phrase 1
                self.assertLess(window_db(x, start, start + self.W), -45.0, (pause, chain))    # start of phrase 2
                if pause and chain == "mono":
                    self.assertEqual(max(map(abs, x[RATE:start])), 0.0)                       # nothing in the pause
        for c in self.ch:
            self.assertEqual((c[self.j - 1], c[self.j]), (0.0, 0.0))

    def test_chime_survives_the_mono_sum(self):
        left, right = (c[self.chime:self.chime + self.W] for c in self.final["chime"])
        stereo = 0.5 * (energy(left) + energy(right))
        mono = energy([0.5 * (a + b) for a, b in zip(left, right)])
        self.assertGreater(10.0 * math.log10(mono / stereo), -1.5)

    def test_string_decays_smoothly_on_a_small_speaker(self):
        strike = sound.frame_sample(self.info["markers"]["string attack"])
        mono = speaker([0.5 * (a + b) for a, b in zip(*self.ch)][:self.j])
        levels = [window_db(mono, strike + round(t * RATE), strike + round(t * RATE) + self.W) for t in (0.0, 0.5, 1.0)]
        self.assertTrue(levels[0] > levels[1] > levels[2], levels)
        others = None
        for name, pair in self.final.items():
            if name in ("string", "chime", "resonance"):
                continue
            part = [0.5 * (a + b) for a, b in zip(*pair)][:self.j]
            others = part if others is None else [a + b for a, b in zip(others, part)]
        string = speaker([0.5 * (a + b) for a, b in zip(*self.final["string"])][:self.j])
        others = speaker(others)
        a, b = strike + round(0.3 * RATE), strike + round(0.5 * RATE)
        self.assertGreater(window_db(string, a, b) - window_db(others, a, b), 3.0)

    @unittest.skipUnless(shutil.which("ffmpeg"), "ffmpeg not installed")
    def test_aac_round_trip_keeps_the_chime_and_the_silence(self):
        with tempfile.TemporaryDirectory() as tmp:
            coded, back = Path(tmp) / "coded.m4a", Path(tmp) / "back.wav"
            for args in (["-i", str(self.second), "-c:a", "aac", "-b:a", "96k", str(coded)],
                         ["-i", str(coded), "-c:a", "pcm_s16le", str(back)]):
                subprocess.run(["ffmpeg", "-hide_banner", "-loglevel", "error", "-y", *args], check=True)
            _, _, _, dec = sound.read_wav(back)
        self.assertGreaterEqual(len(dec[0]), 345600)
        src = [0.5 * (a + b) for a, b in zip(*self.ch)]
        out = [0.5 * (a + b) for a, b in zip(*dec)]
        ref = src[self.chime - 2400:self.chime + 2400]
        delay = max(range(-2048, 2049), key=lambda d: sum(map(operator.mul, ref, out[self.chime - 2400 + d:self.chime + 2400 + d])))
        self.assertLessEqual(abs(delay), 2048)
        aligned = out[delay:delay + 345600] if delay >= 0 else [0.0] * -delay + out[:345600 + delay]
        small = speaker(aligned)
        rise = window_db(small, self.chime, self.chime + self.W) - window_db(small, self.chime - self.W, self.chime)
        self.assertGreater(rise, 6.0)
        self.assertLess(window_db(aligned, self.j - self.W, self.j), -60.0)
        self.assertLess(window_db(aligned, self.j, self.j + self.W), -40.0)
        pair = [c[delay:delay + 345600] if delay >= 0 else [0.0] * -delay + c[:345600 + delay] for c in dec]
        self.assertLessEqual(meter.db(meter.true_peak(pair)), -1.0)
        self.assertTrue(-18.0 <= meter.loudness(pair) <= -16.0)


class Source(unittest.TestCase):
    ALLOWED = {"argparse", "cmath", "hashlib", "importlib", "importlib.util", "math", "operator",
               "random", "sys", "wave", "array", "itertools", "pathlib"}

    def test_standard_library_only_without_network_or_playback(self):
        for name in ("sound.py", "meter.py"):
            tree = ast.parse((HERE / name).read_text(encoding="utf8"), feature_version=(3, 11))
            used = set()
            for node in ast.walk(tree):
                if isinstance(node, ast.Import):
                    used.update(a.name for a in node.names)
                elif isinstance(node, ast.ImportFrom):
                    used.add(node.module)
            self.assertLessEqual(used, self.ALLOWED, name)


if __name__ == "__main__":
    unittest.main(verbosity=2)
