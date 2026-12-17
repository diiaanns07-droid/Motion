"""Checks for the 22 s film mix (film_mix.py), standard library only.

    python units/12-sound/test_film_mix.py

Each check that could pass by accident is paired with the defect it must catch, built here
on purpose (tiles without warm-up, a file cut inside its fade, a re-struck hit, a 30 ms
opening inside a strike, a steady whistle, a channel in opposite phase, a click at a cut).
ffmpeg and ffprobe, when present, give a second reading; without them those checks are skipped.
"""
import ast
import cmath
import hashlib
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
SCRIPT = HERE / "film_mix.py"


def load(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


fm = load("motion12_film_mix", SCRIPT)
fmeas = load("motion12_film_measure", HERE / "film_measure.py")
meter = fmeas.meter
RATE, N = fm.RATE, fm.N
SEED = fm.SPEC_SEED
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


def measured(mode="full"):
    key = "measure-" + mode
    if key not in _cache:
        _cache[key] = fmeas.measure(mode)[0]
    return _cache[key]


def run_cli(*args, cwd=None, hashseed="0", script=SCRIPT):
    env = dict(os.environ, PYTHONHASHSEED=hashseed, PYTHONDONTWRITEBYTECODE="1")
    return subprocess.run([sys.executable, str(script), *args], cwd=cwd, env=env,
                          check=True, capture_output=True, text=True).stdout


def first_nonzero(x):
    return next(i for i, v in enumerate(x) if v != 0.0)


def energy(x):
    return sum(map(operator.mul, x, x))


def db10(x):
    return 10.0 * math.log10(x) if x > 0 else -math.inf


def mono(pair):
    return [0.5 * (a + b) for a, b in zip(*pair)]


def mul_list(x, g):
    return [a * b for a, b in zip(x, g)]


def windows(x, a, b, w=480):
    """Mean square in dBFS of consecutive w-sample windows of x[a:b]."""
    return [db10(energy(x[k:k + w]) / w + 1e-30) for k in range(a, b - w + 1, w)]


def fade_gain(i, length):
    return 0.5 - 0.5 * math.cos(math.pi * i / length) if i < length else 1.0


# ---------------------------------------------------------------- a small FFT for the whistle check

_FFT = {}


def fft_power(x):
    """|DFT|^2 of a real block (power of two), bins 0..n/2."""
    n = len(x)
    if n not in _FFT:
        bits = n.bit_length() - 1
        rev = [int(format(i, f"0{bits}b")[::-1], 2) for i in range(n)]
        tw = [cmath.exp(-2j * math.pi * k / n) for k in range(n // 2)]
        _FFT[n] = (rev, tw)
    rev, tw = _FFT[n]
    a = [complex(x[r]) for r in rev]
    size = 2
    while size <= n:
        half, step = size // 2, n // size
        for start in range(0, n, size):
            for k in range(half):
                t = tw[k * step] * a[start + k + half]
                u = a[start + k]
                a[start + k] = u + t
                a[start + k + half] = u - t
        size *= 2
    return [abs(v) ** 2 for v in a[:n // 2 + 1]]


def steady_tones(x, fmin=400.0, size=4096, hop=0.1, prominence=12.0, steady_db=6.0):
    """The longest steady whistle: a spectral peak that stands `prominence` dB over the mean of
    its neighbourhood (+-24 bins without its own +-2) in consecutive frames while its level stays
    within steady_db of where it started. Returns (seconds held, Hz)."""
    win = [0.5 - 0.5 * math.cos(2 * math.pi * i / size) for i in range(size)]
    lo = max(25, round(fmin * size / RATE))
    frames = []
    for a in range(0, len(x) - size, round(hop * RATE)):
        p = fft_power([v * w for v, w in zip(x[a:a + size], win)])
        pref = [0.0]
        for v in p:
            pref.append(pref[-1] + v)
        peaks = {}
        for k in range(lo, size // 2 - 26):
            if p[k] <= 0 or p[k] < p[k - 1] or p[k] < p[k + 1]:
                continue
            around = (pref[k + 25] - pref[k + 3] + pref[k - 2] - pref[k - 24]) / 44.0
            if around > 0 and 10 * math.log10(p[k] / around) >= prominence:
                peaks[k] = 10 * math.log10(p[k])
        frames.append(peaks)
    best = (0.0, 0.0)
    for i, peaks in enumerate(frames):
        for k, level in peaks.items():
            run, j, kk = 1, i + 1, k
            while j < len(frames):
                near = [b for b in (kk - 1, kk, kk + 1) if b in frames[j] and abs(frames[j][b] - level) <= steady_db]
                if not near:
                    break
                kk = near[0]
                run += 1
                j += 1
            if run * hop > best[0]:
                best = (run * hop, k * RATE / size)
    return best


# ---------------------------------------------------------------- the file

class Format(unittest.TestCase):
    """48 kHz stereo PCM16, 1056000 samples, the same bytes from every run and block size."""

    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.TemporaryDirectory()
        tmp = Path(cls.tmp.name)
        cls.out = run_cli(cwd=cls.tmp.name, hashseed="1")
        cls.default = fm.ROOT / "build" / "film-mix-full.wav"
        cls.blocks = tmp / "blocks.wav"
        run_cli("--out", str(cls.blocks), "--block", "7919", hashseed="2")
        cls.fx = tmp / "fx.wav"
        cls.out_fx = run_cli("--mode", "fx", "--out", str(cls.fx), "--block", "1000", hashseed="3")

    @classmethod
    def tearDownClass(cls):
        cls.tmp.cleanup()

    def test_default_command_writes_build_film_mix(self):
        self.assertEqual(self.default.relative_to(fm.ROOT).as_posix(), "build/film-mix-full.wav")
        for path in (self.default, self.fx):
            with wave.open(str(path), "rb") as w:
                p = w.getparams()
            self.assertEqual((p.nchannels, p.sampwidth, p.framerate, p.comptype), (2, 2, 48000, "NONE"))
            self.assertEqual(p.nframes, 1056000)
            self.assertEqual(path.stat().st_size, 44 + 4 * 1056000)
        self.assertEqual(N, 22 * 48000)
        self.assertEqual(N // fm.SPF, 1320)                # 60 fps frames of 800 samples
        self.assertIn("1056000 samples = 1320 frames", self.out)
        self.assertNotIn("ambience", self.out)              # the short WAVs of sound.py are not touched

    def test_runs_and_block_sizes_give_the_same_bytes(self):
        self.assertEqual(self.default.read_bytes(), self.blocks.read_bytes())

    def test_files_equal_the_function_and_the_printed_hash(self):
        for path, mode, out in ((self.blocks, "full", self.out), (self.fx, "fx", self.out_fx)):
            with wave.open(str(path), "rb") as w:
                data = w.readframes(w.getnframes())
            pcm = whole(mode)[0][:]
            if sys.byteorder == "big":
                pcm.byteswap()
            self.assertEqual(data, pcm.tobytes(), mode)
            self.assertIn(f"pcm sha256 {hashlib.sha256(data).hexdigest()}", out)

    @unittest.skipUnless(shutil.which("ffprobe"), "ffprobe not installed")
    def test_ffprobe_reads_the_same_format(self):
        out = subprocess.run(["ffprobe", "-v", "error", "-show_entries",
                              "stream=codec_name,sample_rate,channels,duration_ts",
                              "-of", "default=noprint_wrappers=1", str(self.blocks)],
                             check=True, capture_output=True, text=True).stdout.split()
        self.assertEqual(sorted(out), sorted(["codec_name=pcm_s16le", "sample_rate=48000",
                                              "channels=2", "duration_ts=1056000"]))

    @unittest.skipUnless(shutil.which("ffmpeg"), "ffmpeg not installed")
    def test_ffmpeg_ebur128_agrees(self):
        log = subprocess.run(["ffmpeg", "-hide_banner", "-nostats", "-i", str(self.blocks),
                              "-af", "ebur128=peak=true", "-f", "null", "-"],
                             capture_output=True, text=True).stderr
        summary = log[log.rindex("Summary:"):].split()
        loud = float(summary[summary.index("I:") + 1])
        peak = float(summary[len(summary) - 1 - summary[::-1].index("Peak:") + 1])
        self.assertAlmostEqual(loud, measured("full")["lufs"], delta=0.15)
        self.assertLessEqual(peak, -1.0)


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

    def test_seek_into_the_middle_of_tails_is_exact(self):
        starts = fm.onsets()
        for mode, name, after in (("full", "string", 2.0), ("fx", "chime", 0.6), ("fx", "thud 3", 0.3),
                                  ("fx", "contact", 0.7), ("fx", "rustle 2", 0.1)):
            a = starts[name] + round(after * RATE)
            fm.clear_caches()                              # the seek starts from nothing
            got = fm.render(a, 4800, None, mode)
            self.assertEqual(got, whole(mode)[0][2 * a:2 * (a + 4800)], name)
            self.assertTrue(any(got), name)

    def test_tile_seams_need_the_warm_up(self):
        # the reproducible defect: tiles whose filters start from zero at the tile edge
        for k in (3, 4, 5, 14, 16, 17, 20):
            long = fm.tile_layers(k, SEED, "full", warm=38400)    # four times the warm-up in use
            used = fm.tile_layers(k, SEED, "full")
            reset = fm.tile_layers(k, SEED, "full", warm=0)
            defects = 0
            for name in fm.BEDS:
                for a, b, c in zip(long[name], used[name], reset[name]):
                    self.assertLess(max(abs(x - y) for x, y in zip(a, b)), 1e-9, (k, name))
                    defects += max(abs(x - z) for x, z in zip(a[:480], c[:480])) > 1e-4
            self.assertGreaterEqual(defects, 2, k)              # the defect is large at the edge

    def test_events_have_the_lengths_the_tiles_expect(self):
        # a tile renders an event only where span() says it sounds; a longer voice would be cut
        for name in fm.layer_names("full")[len(fm.BEDS):] + ["pass"]:
            self.assertEqual(len(fm.voice(name, SEED)[0]), fm.span(name), name)

    def test_nothing_hidden_between_calls(self):
        a = fm.render(500000, 3000, None, "full")
        fm.render(900000, 50000, 7, "fx")                  # another seed and mode in between
        self.assertEqual(fm.render(500000, 3000, None, "full"), a)
        self.assertNotEqual(fm.render(500000, 3000, 7, "full"), a)


# ---------------------------------------------------------------- the story, sample by sample

class Cues(unittest.TestCase):

    def test_chime_starts_exactly_on_the_original_352(self):
        start = 14 * 48000 + (352 - 289) * 800
        self.assertEqual(start, 722400)
        self.assertEqual(fm.onsets()["chime"], start)
        for ch in layers("fx")["chime"]:
            self.assertEqual(first_nonzero(ch), start)

    def test_every_hit_sounds_from_its_first_sample(self):
        lay = layers("full")
        for name, start in fm.onsets().items():
            if name in fm.BEDS:
                continue
            for ch in lay[name]:
                self.assertEqual(first_nonzero(ch), start, name)

    def test_thuds_start_on_their_seconds(self):
        for name, t in zip(("thud 1", "thud 2", "thud 3"), (18.37, 19.22, 20.23)):
            for ch in layers("fx")[name]:
                self.assertEqual(first_nonzero(ch), round(t * 48000), name)

    def test_line_and_string_follow_the_marks(self):
        m = fm.MARKS
        self.assertEqual(fm.onsets()["contact"], 192000 + round((m["drawing_center"] - 1) * 800))
        self.assertEqual(fm.onsets()["string"], 192000 + round((m["string_attack"] - 1) * 800))
        for ch in layers("full")["contact"]:
            self.assertEqual(first_nonzero(ch), fm.onsets()["contact"])
        for ch in layers("full")["string"]:
            self.assertEqual(first_nonzero(ch), 357402)

    def test_string_only_in_the_full_mix(self):
        self.assertNotIn("string", layers("fx"))
        full, fx = whole("full"), whole("fx")
        a, b = 357402, 357402 + 4800
        self.assertNotEqual(full[1][a:b], fx[1][a:b])
        self.assertEqual(full[1][:a], fx[1][:a])           # the rest of the film is the same mix
        self.assertEqual(full[1][fm.sample_at(14.0):], fx[1][fm.sample_at(14.0):])

    def test_boulevard_has_no_room_and_the_final_street_stands_alone(self):
        cut, street = round(3.1 * RATE), round(16.4 * RATE)
        lay = layers("fx")
        for ch in lay["room"]:
            self.assertTrue(all(v == 0.0 for v in ch[:cut]))
            self.assertTrue(all(v == 0.0 for v in ch[street + 720:]))
        for name in ("air", "hum", "pass"):
            for ch in lay[name]:
                self.assertTrue(all(v == 0.0 for v in ch[street + 720:]), name)
        for ch in lay["street"]:
            self.assertTrue(all(v == 0.0 for v in ch[:street - 720]))
        for name in ("contact", "chime", "rustle 1", "rustle 2"):
            for ch in lay[name]:
                self.assertTrue(all(v == 0.0 for v in ch[street:]), name)

    def test_two_rare_rustles_clear_of_the_chime(self):
        chime = fm.onsets()["chime"]
        self.assertEqual(sum(n.startswith("rustle") for n in fm.onsets()), 2)
        for name in ("rustle 1", "rustle 2"):
            start = fm.onsets()[name]
            end = start + fm.strike_length(name, SEED)
            self.assertTrue(end < chime - round(0.3 * RATE) or start > chime + round(0.5 * RATE), name)
            self.assertLess(fm.strike_length(name, SEED), round(0.3 * RATE))


class Story(unittest.TestCase):
    """The spatial dramaturgy, measured on the layers."""

    def level(self, names, t0, t1, mode="fx", hf=None):
        a, b = fm.sample_at(t0), fm.sample_at(t1)
        lay = layers(mode)
        total = 0.0
        for name in names:
            for ch in lay[name]:
                seg = ch[a:b]
                if hf:
                    seg = fmeas.highpass(seg, hf)
                total += energy(seg)
        return db10(total / (2 * (b - a)))

    def test_first_seconds_winter_air_and_one_distant_pass(self):
        lay = layers("fx")
        self.assertGreater(self.level(["air"], 0.3, 3.0), self.level(["hum"], 0.3, 3.0) + 3.0)
        l, r = (ch[fm.sample_at(0.3):fm.sample_at(3.0)] for ch in lay["air"])
        self.assertLess(fmeas.correlation(l, r), 0.3)                        # wide
        e = measured("fx")["events"]["pass"]
        self.assertTrue(1.0 <= e["400ms"] <= 4.0, e)                         # rare and distant
        left, right = lay["pass"]
        a, b, c = fm.sample_at(0.4), fm.sample_at(1.0), fm.sample_at(2.5)
        early = db10(energy(left[a:b]) / energy(right[a:b]))
        late = db10(energy(left[c:c + 24000]) / energy(right[c:c + 24000]))
        self.assertGreater(early, 1.0)                                       # from the left
        self.assertLess(late, -1.0)                                          # to the right

    def loudness(self, names, t0, t1, mode="fx"):
        a, b = fm.sample_at(t0), fm.sample_at(t1)
        lay = layers(mode)
        pair = [[sum(v) for v in zip(*(lay[n][c][a:b] for n in names))] for c in (0, 1)]
        return meter.loudness(pair)

    def test_the_cut_at_3_1_mutes_the_street_then_lets_the_bare_room_in(self):
        street = ("air", "hum", "pass")
        self.assertLess(self.loudness(street, 3.15, 3.6), self.loudness(street, 2.6, 3.05) - 6.0)
        self.assertLess(self.level(street, 3.15, 3.6, hf=2000.0), self.level(street, 2.6, 3.05, hf=2000.0) - 20.0)
        self.assertLess(self.level(["room"], 3.1, 3.2), self.level(["room"], 3.9, 4.0) - 20.0)
        self.assertGreater(self.level(["room"], 3.9, 4.0), self.level(street, 3.9, 4.0) - 6.0)

    def test_room_tail_shortens_and_warms_while_finishing(self):
        self.assertAlmostEqual(fm.rt60(fm.main_time(fm.MARKS["drawing_center"])), fm.RT_EMPTY, places=12)
        self.assertAlmostEqual(fm.rt60(fm.main_time(fm.MARKS["string_attack"])), fm.RT_WARM, places=12)
        top = self.level(["room"], 4.3, 5.25, hf=2000.0) - self.level(["room"], 7.6, 8.7, hf=2000.0)
        whole_room = self.level(["room"], 4.3, 5.25) - self.level(["room"], 7.6, 8.7)
        self.assertGreater(top, 4.0)                      # the top of the room drops while finishing
        self.assertGreater(top - whole_room, 2.0)         # more than the room itself: it turns warm

        def decay(name, lo, hi):
            levels = windows(mono(fm.voice(name, SEED)), round(lo * RATE), round(hi * RATE), 2400)
            return (levels[0] - levels[-1]) / (hi - lo - 0.05)

        bare_rate, warm_rate = decay("contact", 0.5, 0.9), decay("rustle 1", 0.3, 0.5)
        self.assertLess(bare_rate, 120.0)                 # about 60 dB in 0.85 s: the bare room
        self.assertGreater(warm_rate, bare_rate * 1.8)    # the furnished room stops faster

    def test_quiet_line_contact(self):
        e = measured("fx")["events"]["contact"]
        self.assertTrue(1.5 <= e["400ms"] <= 4.0, e)
        self.assertGreater(e["phone 50ms"], 3.0)

    def test_string_is_one_centred_accent(self):
        e = measured("full")["events"]["string"]
        self.assertTrue(3.0 <= e["400ms"] <= 6.0, e)
        l, r = (ch[357402:357402 + RATE] for ch in layers("full")["string"])
        self.assertLess(abs(db10(energy(l) / energy(r))), 0.5)

    def test_narrow_metallic_overtone(self):
        seg = mono(fm.voice("chime", SEED))[:16384]
        win = [0.5 - 0.5 * math.cos(2 * math.pi * i / 16384) for i in range(16384)]
        p = fft_power([v * w for v, w in zip(seg, win)])
        hz = RATE / 16384
        band = sum(p[round(2349.32 / 2 ** (1 / 6) / hz):round(2349.32 * 2 ** (1 / 6) / hz) + 1])
        self.assertGreater(band / sum(p), 0.85)           # one partial carries the sound
        e = measured("fx")["events"]["chime"]
        self.assertTrue(3.0 <= e["400ms"] <= 6.0, e)
        self.assertGreater(e["mono 50ms"], 4.0)
        self.assertGreater(e["phone 50ms"], 4.0)

    def test_three_thuds_in_perspective_without_overload(self):
        ev = measured("fx")["events"]
        far, mid, near = (ev[f"thud {i}"] for i in (1, 2, 3))
        self.assertLess(far["400ms"], mid["400ms"])
        self.assertLess(mid["400ms"], near["400ms"])
        self.assertTrue(2.0 <= far["400ms"] and near["400ms"] <= 6.0, (far, near))
        self.assertGreater(near["phone 400ms"], 3.0)      # still a hit on one small speaker
        self.assertGreater(near["phone 50ms"], 6.0)
        # direct sound against the street's tail, and the dulled top, fall with the distance
        ratios, losses = [], []

        def top(seg):
            return db10(energy([a - b for a, b in zip(seg, fmeas.lowpass(seg, 2000.0))]) / energy(seg))

        for i in (1, 2, 3):
            x = mono(fm.voice(f"thud {i}", SEED))
            head, rest = energy(x[:round(0.012 * RATE)]), energy(x[round(0.4 * RATE):])
            ratios.append(db10(head / rest))
            m = round(0.03 * RATE)
            losses.append(top(fm.thud_source(SEED, i - 1, round(1.6 * RATE))[:m]) - top(x[:m]))
        self.assertTrue(ratios[0] < ratios[1] < ratios[2], ratios)
        self.assertTrue(losses[0] > losses[1] > losses[2], losses)
        self.assertLessEqual(measured("fx")["true_peak"], -2.0)

    def test_no_steady_synthetic_whistle(self):
        for mode in fm.MODES:
            held, hz = steady_tones(mono(whole(mode)[1:]))
            self.assertLess(held, 1.0, (mode, hz))
        # the check finds a steady whistle 13 dB under the street, and lets a decaying ring pass
        a, b = fm.sample_at(17.0), fm.sample_at(20.0)
        x = mono(whole("fx")[1:])[a:b]
        whistle = [v + 0.03 * math.sin(2 * math.pi * 3150.0 * i / RATE) for i, v in enumerate(x)]
        self.assertGreater(steady_tones(whistle)[0], 2.0)
        ring = [v + 0.06 * math.exp(-i / (0.25 * RATE)) * math.sin(2 * math.pi * 3150.0 * i / RATE) for i, v in enumerate(x)]
        self.assertLess(steady_tones(ring)[0], 1.0)


# ---------------------------------------------------------------- levels, stereo, cuts, edges

class Levels(unittest.TestCase):

    def test_peaks_loudness_and_dc(self):
        for mode in fm.MODES:
            m = measured(mode)
            self.assertLessEqual(m["true_peak"], -2.0, mode)        # 4x oversampled
            self.assertLess(m["sample_peak"], m["true_peak"] + 0.01)
            self.assertTrue(-18.0 <= m["lufs"] <= -16.5, m["lufs"])        # about -17, 0.5 dB kept for AAC at 96 kbps
            for name, s in m["shots"].items():
                self.assertLess(s["dc"], -60.0, (mode, name))
                self.assertLess(s["low150"], 0.5, (mode, name))       # the bed is not in the basement
            _, left, right = whole(mode)
            self.assertLess(meter.db(max(abs(sum(left)), abs(sum(right))) / N), -80.0, mode)
        self.assertLess(abs(measured("full")["lufs"] - measured("fx")["lufs"]), 0.5)

    def test_phase_and_mono_in_every_shot(self):
        for mode in fm.MODES:
            for name, s in measured(mode)["shots"].items():
                self.assertGreater(s["corr"], 0.2, (mode, name))
                self.assertGreater(s["corr_min"], 0.0, (mode, name))
                self.assertGreater(s["mono"], -2.5, (mode, name))
        # the same measure falls apart when one channel is turned over
        _, left, right = whole("fx")
        a, b = fm.sample_at(0.5), fm.sample_at(2.5)
        flipped = fmeas.shot_stats(left, [-v for v in right], a, b)
        self.assertLess(flipped["corr"], -0.2)
        self.assertLess(flipped["mono"], -4.0)

    def test_no_click_or_jump_at_cuts_and_edges(self):
        for mode in fm.MODES:
            for name, s in measured(mode)["seams"].items():
                for chain in ("L", "R", "phone"):
                    self.assertLess(s[chain]["click"], 8.0, (mode, name, chain))
                    self.assertLess(s[chain]["ratio"], 6.0, (mode, name, chain))
        # the same measures see a click on any cut: one sample six times the local RMS
        _, left, _ = whole("fx")
        for t in fm.CUTS.values():
            c = fm.sample_at(t)
            rms = math.sqrt(energy(left[c - 2400:c + 2400]) / 4800)
            spiked = left[:c] + [left[c] + 6.0 * rms] + left[c + 1:c + 4000]
            s = fmeas.seam(spiked, c)
            self.assertGreater(max(s["click"], s["ratio"]), 8.0, t)

    def test_starts_and_ends_in_silence_on_the_fade(self):
        a, b = round(0.15 * RATE), round(0.9 * RATE)
        for mode in fm.MODES:
            _, left, right = whole(mode)
            bound = 1.5 * max(max(map(abs, c)) for c in (left, right))

            def inside(c):
                head = all(abs(c[i]) <= fade_gain(i, a) * bound + 1e-12 for i in range(a))
                tail = all(abs(c[-1 - i]) <= fade_gain(i, b) * bound + 1e-12 for i in range(b))
                return head and tail

            for c in (left, right):
                self.assertEqual((c[0], c[-1]), (0.0, 0.0))
                self.assertLess(db10(energy(c[-960:]) / 960 + 1e-30), -80.0)     # the last 20 ms
                self.assertTrue(inside(c))
            pcm = whole(mode)[0]
            self.assertEqual((pcm[0], pcm[1], pcm[-2], pcm[-1]), (0, 0, 0, 0))
            self.assertFalse(inside(left[:-round(0.3 * RATE)]))               # a file cut inside its fade


# ---------------------------------------------------------------- the pause the viewer chooses

class Transport(unittest.TestCase):
    """Stop, a real pause, and resume from the same sample: short envelopes, nothing struck twice."""

    W = 480

    def test_resume_inside_a_strike_returns_a_tail_not_a_second_hit(self):
        on = fm.onsets()["thud 3"]
        strike = mono(fm.render_float(on, round(0.2 * RATE), None, "fx"))
        top = max(windows(strike, 0, len(strike), self.W))
        hit = fm.voice("thud 3", SEED)
        gain = fm.undb(fm.LEVELS["thud"] + fm.MASTER_DB)
        for delay in (0.005, 0.02, 0.06, 0.14, 0.3):
            p = on + round(delay * RATE)
            steps = [("play", on - RATE, p - on + RATE), ("pause", 2.0), ("play", p, RATE)]
            l, r = fm.session(steps, None, "fx")
            gap = p - on + RATE + fm.stop_length(p, "fx") + 2 * RATE
            ref_l, ref_r = fm.render_float(p, RATE, None, "fx")
            n = fm.resume_length(p, "fx")
            self.assertEqual(n, round(fm.TAIL_RESUME * RATE), delay)
            g = fm.opening(n) + [1.0] * (RATE - n)
            self.assertEqual(l[gap:gap + RATE], mul_list(ref_l, g))    # the same samples, only opened
            self.assertEqual(r[gap:gap + RATE], mul_list(ref_r, g))
            self.assertLess(max(windows(mono((l, r)), gap, gap + 4800, self.W)), top - 10.0, delay)
            # the two defects this rules out: a 30 ms opening, and the hit struck again
            quick_g = fm.opening(1440) + [1.0] * (RATE - 1440)
            quick = mono((mul_list(ref_l, quick_g), mul_list(ref_r, quick_g)))
            if delay <= 0.06:
                self.assertGreater(max(windows(quick, 0, 4800, self.W)), top - 6.0, delay)
            again = [v + 0.5 * gain * (a + b) for v, a, b in zip(quick, hit[0], hit[1])]
            self.assertGreater(max(windows(again, 0, 4800, self.W)), top - 3.0, delay)

    def test_stop_just_before_a_hit_keeps_it_whole_for_after_the_pause(self):
        for name in ("chime", "thud 2", "rustle 1"):
            on = fm.onsets()[name]
            for before in (0.001, 0.004, 0.02):
                p = on - round(before * RATE)
                n = fm.stop_length(p, "fx")
                self.assertLessEqual(p + n, on, (name, before))      # the closing ends before the hit
                steps = [("play", p - RATE, RATE), ("pause", 2.0), ("play", p, RATE)]
                l, r = fm.session(steps, None, "fx")
                resumed = RATE + n + 2 * RATE
                ref_l, ref_r = fm.render_float(p, RATE, None, "fx")
                k = on - p                                           # the hit's first sample after the resume
                self.assertEqual(l[resumed + k:resumed + RATE], ref_l[k:], (name, before))
                self.assertEqual(r[resumed + k:resumed + RATE], ref_r[k:], (name, before))

    def test_pause_is_silent_and_click_free(self):
        places = ((fm.sample_at(2.0), "full"), (fm.sample_at(6.2), "full"), (fm.sample_at(9.0), "full"),
                  (fm.sample_at(15.5), "fx"), (fm.onsets()["thud 1"] + round(0.05 * RATE), "fx"))
        for p, mode in places:
            ref = fm.render_float(p - 1920, 3840, None, mode)
            for pause in (0.0, 2.0, 15.0):
                steps = [("play", p - RATE, RATE), ("pause", pause), ("play", p, RATE)]
                l, r = fm.session(steps, None, mode)
                close = RATE + fm.stop_length(p, mode)
                gap = round(pause * RATE)
                for ch, plain in zip((l, r), ref):
                    self.assertTrue(all(v == 0.0 for v in ch[close:close + gap]))
                    self.assertEqual((ch[close - 1], ch[close + gap]), (0.0, 0.0))
                    own = meter.click_scan(plain)[0]                  # the film itself at that place
                    for edge in (close, close + gap):                  # the stop and the resume
                        got = meter.click_scan(ch[edge - 1920:edge + 1920])[0]
                        self.assertLessEqual(got, max(8.0, own) + 1.0, (p, pause, edge))
        # the defect this rules out: a stop or a resume without an envelope, in the string's
        # sustain and in the chime's tail (noise beds hide such a cut, a tone does not)
        for p, mode in ((fm.sample_at(9.0), "full"), (fm.sample_at(15.5), "fx")):
            before = fm.render_float(p - 1920, 1920, None, mode)[0]
            after = fm.render_float(p, 1920, None, mode)[0]
            self.assertGreater(meter.click_scan(before + [0.0] * 1920)[0], 9.0, p)
            self.assertGreater(meter.click_scan([0.0] * 1920 + after)[0], 9.0, p)

    def test_short_envelopes(self):
        self.assertLessEqual(fm.PAUSE, 0.03)                           # about one frame at 60 fps
        self.assertLessEqual(fm.RESUME, 0.03)
        p = fm.sample_at(11.0)                                       # a quiet bed, no hit near
        self.assertEqual(fm.stop_length(p), round(fm.PAUSE * RATE))
        self.assertEqual(fm.resume_length(p), round(fm.RESUME * RATE))
        self.assertEqual((fm.closing(576)[-1], fm.opening(1440)[0]), (0.0, 0.0))


# ---------------------------------------------------------------- safety and independence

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

    def test_autonomous_copy_without_the_repository(self):
        with tempfile.TemporaryDirectory() as tmp:
            copy = Path(tmp) / "film_mix.py"
            shutil.copy(SCRIPT, copy)
            env = dict(os.environ, PYTHONDONTWRITEBYTECODE="1")
            subprocess.run([sys.executable, "-c", "import film_mix"], cwd=tmp, env=env, check=True)
            self.assertEqual(sorted(p.name for p in Path(tmp).iterdir()), ["film_mix.py"])   # importing writes nothing
            out = run_cli("--out", str(Path(tmp) / "solo.wav"), cwd=tmp, script=copy)
        pcm = whole("full")[0][:]
        if sys.byteorder == "big":
            pcm.byteswap()
        self.assertIn(f"pcm sha256 {hashlib.sha256(pcm.tobytes()).hexdigest()}", out)   # built-in marks = the spec's

    def test_safe_inputs(self):
        for bad in ((0, -1, None, "full"), (0.5, 10, None, "full"), (0, 10, None, "music")):
            with self.assertRaises(ValueError):
                fm.render(*bad)
        self.assertEqual(list(fm.render(-100, 50, None, "fx")), [0] * 100)
        self.assertEqual(list(fm.render(N + 5, 50, None, "fx")), [0] * 100)
        self.assertEqual(fm.render(1000, 10, None, "fx"), fm.render(1000, 10, SEED, "fx"))


if __name__ == "__main__":
    unittest.main(verbosity=2)
