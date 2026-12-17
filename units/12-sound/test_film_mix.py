"""Checks for the 22 s film mix (film_mix.py), standard library only.

    python units/12-sound/test_film_mix.py

Each check is paired with a defect it must catch, built here on purpose, so that a check
which would pass with the feature switched off is visible as such.
"""
import ast
import hashlib
import importlib.util
import math
import os
import random
import subprocess
import sys
import tempfile
import unittest
import wave
from pathlib import Path

sys.dont_write_bytecode = True
HERE = Path(__file__).resolve().parent
SCRIPT = HERE / "film_mix.py"


def load(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


fm = load("motion12_film_mix", SCRIPT)
meter = load("motion12_meter", HERE / "meter.py")
RATE, N = fm.RATE, fm.N
_cache = {}


def whole(mode="full"):
    """The film rendered in one call, cached for all tests: (pcm, left, right)."""
    if mode not in _cache:
        left, right = fm.render_float(0, N, None, mode)
        _cache[mode] = (fm.render(0, N, None, mode), left, right)
    return _cache[mode]


def layers(mode="full"):
    key = "layers-" + mode
    if key not in _cache:
        _cache[key] = fm.render_layers(0, N, None, mode)
    return _cache[key]


def run_cli(*args, cwd=None, hashseed="0"):
    env = dict(os.environ, PYTHONHASHSEED=hashseed, PYTHONDONTWRITEBYTECODE="1")
    return subprocess.run([sys.executable, str(SCRIPT), *args], cwd=cwd, env=env,
                          check=True, capture_output=True, text=True).stdout


def first_nonzero(x):
    return next(i for i, v in enumerate(x) if v != 0.0)


class Format(unittest.TestCase):
    """The file: 48 kHz stereo PCM16, 1056000 samples, the same bytes from every run."""

    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.TemporaryDirectory()
        cls.second = Path(cls.tmp.name) / "second.wav"
        run_cli(cwd=cls.tmp.name, hashseed="1")
        run_cli("--out", str(cls.second), "--block", "7919", hashseed="2")
        cls.default = fm.ROOT / "build" / "film-mix-full.wav"

    @classmethod
    def tearDownClass(cls):
        cls.tmp.cleanup()

    def test_default_command_writes_build_film_mix(self):
        self.assertEqual(self.default.relative_to(fm.ROOT).as_posix(), "build/film-mix-full.wav")
        with wave.open(str(self.default), "rb") as w:
            p = w.getparams()
        self.assertEqual((p.nchannels, p.sampwidth, p.framerate, p.comptype), (2, 2, 48000, "NONE"))
        self.assertEqual(p.nframes, 1056000)
        self.assertEqual(N, 22 * 48000)
        self.assertEqual(N % fm.SPF, 0)                    # 1320 frames of 800 samples at 60 fps

    def test_two_runs_and_block_sizes_give_the_same_bytes(self):
        # another working directory, another hash seed, blocks of a prime length
        self.assertEqual(self.default.read_bytes(), self.second.read_bytes())

    def test_file_equals_the_function(self):
        with wave.open(str(self.second), "rb") as w:
            data = w.readframes(w.getnframes())
        pcm = whole()[0]
        if sys.byteorder == "big":
            pcm = pcm[:]
            pcm.byteswap()
        self.assertEqual(data, pcm.tobytes())


class Blocks(unittest.TestCase):
    """Block-wise generation: any split, any order, any repeat gives the whole film's samples."""

    def test_random_splits_from_scratch(self):
        rng = random.Random(5)
        for mode in fm.MODES:
            pcm = whole(mode)[0]
            cuts = sorted(rng.sample(range(1, N), 23))
            pieces = []
            for a, b in zip([0] + cuts, cuts + [N]):
                fm.clear_caches(voices=False)              # every block recomputes its tiles
                pieces.append(fm.render(a, b - a, None, mode))
            joined = pieces[0]
            for p in pieces[1:]:
                joined.extend(p)
            self.assertEqual(joined, pcm, mode)

    def test_reverse_order_repeats_and_frames(self):
        pcm = whole("fx")[0]
        rng = random.Random(9)
        for _ in range(12):
            a = rng.randrange(-2000, N)
            n = rng.randrange(1, 30000)
            got = fm.render(a, n, None, "fx")
            want = [0] * (2 * n)
            lo, hi = max(0, a), min(N, a + n)
            if lo < hi:
                want[2 * (lo - a):2 * (hi - a)] = pcm[2 * lo:2 * hi]
            self.assertEqual(list(got), want, (a, n))
        frames = list(range(1320, 0, -97))               # 60 fps frames, backwards
        for f in frames + frames:                          # and each frame again
            a = (f - 1) * fm.SPF
            self.assertEqual(fm.render(a, fm.SPF, None, "fx"), pcm[2 * a:2 * (a + fm.SPF)], f)

    def test_tile_seams_need_the_warm_up(self):
        # the reproducible defect: tiles whose filters start from zero at the tile edge
        for k in (5, 17):
            long = fm.tile_layers(k, fm.SPEC_SEED, "fx", warm=38400)    # four times the warm-up in use
            used = fm.tile_layers(k, fm.SPEC_SEED, "fx")
            reset = fm.tile_layers(k, fm.SPEC_SEED, "fx", warm=0)
            tested = 0
            for name in fm.BEDS:
                for a, b, c in zip(long[name], used[name], reset[name]):
                    if not any(a):
                        continue
                    tested += 1
                    self.assertLess(max(abs(x - y) for x, y in zip(a, b)), 1e-9, (k, name))
                    head = max(abs(x - z) for x, z in zip(a[:480], c[:480]))
                    self.assertGreater(head, 1e-3, (k, name))    # the defect is large at the edge
            self.assertGreaterEqual(tested, 2)


class Cues(unittest.TestCase):
    """Where each sound begins, in samples of the 22 s film."""

    def test_chime_starts_exactly_on_the_original_352(self):
        start = 14 * 48000 + (352 - 289) * 800
        self.assertEqual(start, 722400)
        self.assertEqual(fm.onsets()["chime"], start)
        for ch in layers("fx")["chime"]:
            self.assertEqual(first_nonzero(ch), start)

    def test_thuds_start_on_their_seconds(self):
        for name, t in zip(("thud 1", "thud 2", "thud 3"), (18.37, 19.22, 20.23)):
            for ch in layers("fx")[name]:
                self.assertEqual(first_nonzero(ch), round(t * 48000), name)

    def test_string_only_in_the_full_mix(self):
        self.assertNotIn("string", layers("fx"))
        start = fm.main_frame(fm.MARKS["string_attack"])
        self.assertEqual(start, 4 * 48000 + round(206.752 * 800))
        for ch in layers("full")["string"]:
            self.assertEqual(first_nonzero(ch), start)

    def test_boulevard_has_no_room_and_the_final_street_stands_alone(self):
        cut, street = round(3.1 * RATE), round(16.4 * RATE)
        lay = layers("fx")
        for ch in lay["room"]:
            self.assertTrue(all(v == 0.0 for v in ch[:cut]))
            self.assertTrue(all(v == 0.0 for v in ch[street + 720:]))
        for name in ("air", "hum"):
            for ch in lay[name]:
                self.assertTrue(all(v == 0.0 for v in ch[street + 720:]), name)
        for ch in lay["street"]:
            self.assertTrue(all(v == 0.0 for v in ch[:street - 720]))


class Levels(unittest.TestCase):

    def test_edges_are_silent(self):
        for mode in fm.MODES:
            _, left, right = whole(mode)
            for ch in (left, right):
                self.assertEqual((ch[0], ch[-1]), (0.0, 0.0))
                self.assertLess(meter.db(max(map(abs, ch[:48])) or 1e-12), -60.0)
                self.assertLess(meter.db(max(map(abs, ch[-480:])) or 1e-12), -60.0)

    def test_peaks(self):
        for mode in fm.MODES:
            _, left, right = whole(mode)
            self.assertLess(meter.db(max(max(map(abs, c)) for c in (left, right))), -1.0)
            self.assertLessEqual(meter.db(meter.true_peak([left, right])), -1.0)


class Source(unittest.TestCase):
    ALLOWED = {"argparse", "cmath", "hashlib", "json", "math", "operator", "random", "sys", "wave",
               "array", "functools", "itertools", "pathlib"}

    def test_standard_library_only_without_network_or_playback(self):
        tree = ast.parse(SCRIPT.read_text(encoding="utf8"), feature_version=(3, 11))
        used = set()
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                used.update(a.name for a in node.names)
            elif isinstance(node, ast.ImportFrom):
                used.add(node.module)
        self.assertLessEqual(used, self.ALLOWED)


if __name__ == "__main__":
    unittest.main(verbosity=2)
