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
        _, _, _, (left, _) = sound.read_wav(produced()[0])
        clean, _ = meter.click_scan(padded(left))
        self.assertLess(clean, 8.0)
        for t in (2.0, 3.0, 4.5):
            i = round(t * RATE) + 123
            spike = list(left)
            spike[i] += 0.1                     # -20 dBFS click
            self.assertGreater(meter.click_scan(padded(spike))[0], 8.0, t)
        for t in (3.0, 4.5):
            i = round(t * RATE) + 123
            dropout = list(left)
            dropout[i] = 0.0
            self.assertGreater(meter.click_scan(padded(dropout))[0], 8.0, t)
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


class Mix(unittest.TestCase):
    """hyperframes-sound §4 and §5, the transition and the sync with the contract."""

    @classmethod
    def setUpClass(cls):
        cls.final, cls.info = rendered()
        cls.hits = sound.hit_levels(cls.final, cls.info["blocks"])

    def test_each_hit_sits_3_to_6_db_over_the_bed(self):
        for name, hit in self.hits.items():
            self.assertGreaterEqual(hit["max"], 3.0, name)
            self.assertLessEqual(hit["max"], 6.0, name)
            self.assertAlmostEqual(hit["max"], sound.HIT_DB[name], delta=0.05)

    def test_hits_land_on_their_cues(self):
        for name in self.hits:
            weighted = [meter.k_weight(c) for c in self.final[name]]
            body = sound.body_blocks(weighted)
            self.assertIn(self.info["blocks"][name], body, name)
        z = meter.block_powers([meter.k_weight(c) for c in self.final["string"]])
        loudest = 0.1 * max(range(len(z)), key=z.__getitem__) + 0.2
        self.assertTrue(0.0 <= loudest - self.info["cues"]["string"] <= 0.4, loudest)

    def test_cues_come_from_the_contract(self):
        frame = self.info["frames_cue"]["string"]
        self.assertAlmostEqual(sound.contract.screen_x(frame, sound.STRING["edge"]), 0.5, places=9)
        self.assertAlmostEqual(self.info["cues"]["car"], sound.frame_time(sound.CAR["frame"]), delta=0.02)

    def test_bed_is_not_mostly_under_150_hz(self):
        bed = sound.combine((1.0, self.final[s]) for s in ("wind", "room"))
        share = sum(energy(butterworth_lowpass(c, 150.0)) for c in bed) / sum(energy(c) for c in bed)
        self.assertLess(share, 0.25)

    def test_gusts_rotate_takes_and_leave_the_cues_clear(self):
        takes = [g["take"] for g in self.info["gusts"]]
        self.assertGreaterEqual(len(takes), 2)
        self.assertEqual(len(set(takes)), len(takes))
        sweeps = [math.copysign(1.0, g["pan"][1] - g["pan"][0]) for g in self.info["gusts"]]
        self.assertTrue(all(a != b for a, b in zip(sweeps, sweeps[1:])), sweeps)
        for g in self.info["gusts"]:
            for name, t in self.info["cues"].items():
                before, after = sound.CLEAR[name]
                self.assertFalse(t - before < g["centre"] < t + after, (g["take"], name))
        for frame in (40, 150, 250):
            cues = {"car": sound.frame_time(frame), "string": self.info["cues"]["string"]}
            plan = sound.plan_gusts(random.Random(frame), 4.8, cues)
            self.assertEqual(len({g["take"] for g in plan}), len(plan))

    def test_street_closes_and_room_opens_with_the_stages(self):
        times, cozy = self.info["cozy"]
        self.assertEqual(cozy[0], 0.0)
        self.assertAlmostEqual(cozy[-1], 1.0, places=9)
        self.assertTrue(all(b >= a - 1e-12 for a, b in zip(cozy, cozy[1:])))
        head, tail = slice(round(0.2 * RATE), round(1.0 * RATE)), slice(round(4.0 * RATE), round(4.6 * RATE))

        def high_share(pair, part):
            seg = [c[part] for c in pair]
            low = sum(energy(butterworth_lowpass(c, 2000.0)) for c in seg)
            return 1.0 - low / sum(energy(c) for c in seg)

        mix = sound.combine((1.0, p) for p in self.final.values())
        self.assertLess(high_share(mix, tail), 0.5 * high_share(mix, head))
        room, wind = self.final["room"], self.final["wind"]
        self.assertLess(sum(energy(c[head]) for c in room), 1e-3 * sum(energy(c[head]) for c in wind))
        self.assertGreater(sum(energy(c[tail]) for c in room), sum(energy(c[tail]) for c in wind))

    def test_mono_compatible(self):
        left, right = sound.combine((1.0, p) for p in self.final.values())
        self.assertGreater(sum(map(operator.mul, left, right)) / math.sqrt(energy(left) * energy(right)), 0.2)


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
