"""Measurements of the 22 s film mix (film_mix.py), standard library only, meter.py beside it.

    python units/12-sound/film_measure.py              # the full mix
    python units/12-sound/film_measure.py --mode fx    # atmosphere and effects only

Everything is measured twice: on the wideband stereo signal and through a phone loudspeaker
model (mono sum, 4th-order Butterworth high-pass at 400 Hz, 2nd-order low-pass at 9 kHz; a
model for checking only). Units are kept apart:
  sample peak  dBFS, the largest sample;
  true peak    dBTP, 4x oversampling with a polyphase Kaiser-windowed sinc (24 taps per phase,
               beta 8) and an exact search (meter.true_peak), checked against a sine between samples;
  RMS          dBFS over both channels (a full-scale sine reads -3.01);
  loudness     LUFS, BS.1770-4 K-weighting with 400 ms blocks and gating (meter.py), never RMS.
"""
import argparse
import importlib.util
import math
import operator
import statistics
import sys
from pathlib import Path

sys.dont_write_bytecode = True
HERE = Path(__file__).resolve().parent


def load(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


fm = load("motion12_film_mix", HERE / "film_mix.py")
meter = load("motion12_meter", HERE / "meter.py")
RATE = fm.RATE


def shots():
    """(name, first sample, end sample) of each shot of the 22 s film."""
    c = fm.CUTS
    edges = (0.0, c["city_b"], c["main"], c["room"], c["approach"], c["street"], fm.SECONDS)
    names = ("city A", "city B", "flight", "room", "approach", "street")
    return [(name, fm.sample_at(a), fm.sample_at(b)) for name, a, b in zip(names, edges, edges[1:])]


def cut_points():
    """Samples where the picture cuts, and both edges of the file."""
    out = {"file start": 0}
    out.update({f"cut {k}": fm.sample_at(v) for k, v in fm.CUTS.items()})
    out["file end"] = fm.N
    return out


def _butter(x, kind, fc, order):
    qs = {2: (0.7071068,), 4: (0.5411961, 1.3065630)}[order]
    for q in qs:
        w = 2.0 * math.pi * fc / RATE
        alpha, c = math.sin(w) / (2.0 * q), math.cos(w)
        a0 = 1.0 + alpha
        b = ((1 - c) / 2, 1 - c, (1 - c) / 2) if kind == "lp" else ((1 + c) / 2, -(1 + c), (1 + c) / 2)
        x = meter.biquad(x, b[0] / a0, b[1] / a0, b[2] / a0, -2 * c / a0, (1 - alpha) / a0)
    return x


def phone(left, right):
    """The phone loudspeaker model: mono sum, high-pass 400 Hz (24 dB/oct), low-pass 9 kHz (12 dB/oct)."""
    mono = [0.5 * (a + b) for a, b in zip(left, right)]
    return _butter(_butter(mono, "hp", 400.0, 4), "lp", 9000.0, 2)


def lowpass(x, fc, order=4):
    return _butter(x, "lp", fc, order)


def highpass(x, fc, order=4):
    return _butter(x, "hp", fc, order)


def energy(x):
    return sum(map(operator.mul, x, x))


def dbfs(power):
    return 10.0 * math.log10(power) if power > 0 else -math.inf


def correlation(left, right):
    el, er = energy(left), energy(right)
    return sum(map(operator.mul, left, right)) / math.sqrt(el * er) if el > 0 and er > 0 else 0.0


def mono_change(left, right):
    """Change of RMS when the two channels are summed to mono, dB: 0 for one signal in both,
    -3.01 for unrelated channels, lower for opposite phase."""
    mono = [0.5 * (a + b) for a, b in zip(left, right)]
    stereo = 0.5 * (energy(left) + energy(right))
    return dbfs(energy(mono) / stereo) if stereo > 0 else 0.0


def shot_stats(left, right, a, b):
    """Numbers of one shot, samples a..b-1."""
    l, r = left[a:b], right[a:b]
    n = b - a
    win, hop = round(0.4 * RATE), round(0.1 * RATE)
    corrs = [correlation(l[i:i + win], r[i:i + win]) for i in range(0, n - win + 1, hop)
             if energy(l[i:i + win]) + energy(r[i:i + win]) > 2 * win * 1e-9]
    low = energy(lowpass(l, 150.0)) + energy(lowpass(r, 150.0))
    ph = phone(l, r)
    return {
        "peak": meter.db(max(max(map(abs, l)), max(map(abs, r))) or 1e-12),
        "dc": meter.db(max(abs(sum(l) / n), abs(sum(r) / n)) or 1e-12),
        "rms": dbfs((energy(l) + energy(r)) / (2 * n)),
        "lufs": meter.loudness([l, r]),
        "corr": correlation(l, r),
        "corr_min": min(corrs) if corrs else 0.0,
        "mono": mono_change(l, r),
        "low150": low / (energy(l) + energy(r)),
        "phone_rms": dbfs(energy(ph) / n),
    }


def seam(x, c, half=480, level=2400):
    """At sample c of one signal: |x[c] - x[c-1]| against the median step within 10 ms, the RMS
    of the 50 ms before and after (dB; shorter windows only show the beds' own fluctuation)
    and the click detector over 40 ms."""
    a, b = max(1, c - half), min(len(x), c + half)
    steps = [abs(x[i] - x[i - 1]) for i in range(a, b) if i != c]
    typical = statistics.median(steps) if steps else 0.0
    step = abs(x[c] - x[c - 1]) if 0 < c < len(x) else abs(x[0] if c == 0 else x[-1])
    before = dbfs(energy(x[max(0, c - level):c]) / level) if c > 0 else -math.inf
    after = dbfs(energy(x[c:c + level]) / level) if c < len(x) else -math.inf
    lo, hi = max(0, c - 2 * half), min(len(x), c + 2 * half)
    pad = [0.0] * 480
    piece = (pad if lo == 0 else []) + list(x[lo:hi]) + (pad if hi == len(x) else [])
    click = meter.click_scan(piece)[0] if any(piece) else 0.0
    return {"step": step, "ratio": step / typical if typical > 0 else (0.0 if step == 0 else math.inf),
            "before": before, "after": after, "click": click}


def over_bed(mix, event, onset, block, k_weighted=True, after=0.6):
    """Largest rise of mix over (mix - event), dB, in windows of `block` seconds (hop block/4)
    that start between 0.2 s before the onset and `after` s past it. mix and event: lists of
    channels; with k_weighted the windows are BS.1770 K-weighted mean squares."""
    a = max(0, onset - round(0.2 * RATE))
    b = min(len(mix[0]), onset + round((after + block) * RATE))
    both = [ch[a:b] for ch in mix]
    bed = [[m - e for m, e in zip(ch[a:b], ev[a:b])] for ch, ev in zip(mix, event)]
    if k_weighted:
        both, bed = [meter.k_weight(c) for c in both], [meter.k_weight(c) for c in bed]
    hop = max(0.0025, block / 4)
    zm = meter.block_powers(both, block=block, hop=hop)
    zb = meter.block_powers(bed, block=block, hop=hop)
    return max(dbfs(m / bb) for m, bb in zip(zm, zb) if bb > 0)


def measure(mode="full", seed=None):
    lay = fm.render_layers(0, fm.N, seed, mode)
    left = right = None
    for l, r in lay.values():
        left = list(l) if left is None else list(map(operator.add, left, l))
        right = list(r) if right is None else list(map(operator.add, right, r))
    starts = fm.onsets()
    ph = phone(left, right)
    out = {"mode": mode, "shots": {}, "seams": {}, "events": {}}
    for name, a, b in shots():
        out["shots"][name] = shot_stats(left, right, a, b)
    for name, c in cut_points().items():
        out["seams"][name] = {"L": seam(left, c), "R": seam(right, c), "phone": seam(ph, c)}
    for name, pair in lay.items():
        if name not in starts:
            continue
        onset = starts[name]
        mono_mix = [[0.5 * (a + b) for a, b in zip(left, right)]]
        mono_ev = [[0.5 * (a + b) for a, b in zip(*pair)]]
        span = len(fm.voice(name, fm.SPEC_SEED if seed is None else seed)[0]) / RATE
        after = 0.6 if span < 3.0 else span - 0.4
        out["events"][name] = {
            "sample": onset, "400ms": over_bed([left, right], pair, onset, 0.4, after=after),
            "50ms": over_bed([left, right], pair, onset, 0.05),
            "mono 50ms": over_bed(mono_mix, mono_ev, onset, 0.05),
            "phone 50ms": over_bed([ph], [phone(*pair)], onset, 0.05, k_weighted=False),
            "phone 400ms": over_bed([ph], [phone(*pair)], onset, 0.4, k_weighted=False),
        }
    out["sample_peak"] = meter.db(max(max(map(abs, left)), max(map(abs, right))))
    out["true_peak"] = meter.db(meter.true_peak([left, right]))
    out["lufs"] = meter.loudness([left, right])
    out["corr"] = correlation(left, right)
    out["mono"] = mono_change(left, right)
    out["phone_true_peak"] = meter.db(meter.true_peak([ph]))
    return out, (left, right)


def report(m):
    print(f"mode {m['mode']}: sample peak {m['sample_peak']:.2f} dBFS, true peak {m['true_peak']:.2f} dBTP "
          f"(4x oversampled), integrated {m['lufs']:.2f} LUFS (BS.1770-4), correlation {m['corr']:+.2f}, "
          f"mono {m['mono']:+.2f} dB")
    print(f"{'shot':9} {'peak':>7} {'DC':>7} {'RMS':>7} {'LUFS':>7} {'corr':>6} {'min':>6} {'mono':>6} "
          f"{'<150Hz':>7} {'phone':>7}")
    print(f"{'':9} {'dBFS':>7} {'dBFS':>7} {'dBFS':>7} {'':>7} {'':>6} {'400ms':>6} {'dB':>6} {'share':>7} "
          f"{'RMS dB':>7}")
    for name, s in m["shots"].items():
        print(f"{name:9} {s['peak']:7.2f} {s['dc']:7.1f} {s['rms']:7.2f} {s['lufs']:7.2f} {s['corr']:+6.2f} "
              f"{s['corr_min']:+6.2f} {s['mono']:+6.2f} {s['low150']:7.1%} {s['phone_rms']:7.2f}")
    print(f"{'point':16} {'sample':>7} {'step L/R':>17} {'x typical':>10} {'50 ms before/after':>19} "
          f"{'click':>6} {'phone x':>8} {'phone click':>11}")
    for name, s in m["seams"].items():
        c = cut_points()[name]
        ratio = max(s["L"]["ratio"], s["R"]["ratio"])
        click = max(s["L"]["click"], s["R"]["click"])
        print(f"{name:16} {c:7d} {s['L']['step']:8.5f}/{s['R']['step']:8.5f} {ratio:10.2f} "
              f"{s['L']['before']:9.1f}/{s['L']['after']:7.1f} dB {click:6.2f} {s['phone']['ratio']:8.2f} "
              f"{s['phone']['click']:11.2f}")
    print(f"{'event':10} {'sample':>7} {'seconds':>8}  over the rest, dB: {'400 ms':>7} {'50 ms':>6} "
          f"{'mono 50':>8} {'phone 50':>9} {'phone 400':>10}")
    for name, e in m["events"].items():
        print(f"{name:10} {e['sample']:7d} {e['sample'] / RATE:8.4f}  {'':18} {e['400ms']:+7.2f} {e['50ms']:+6.2f} "
              f"{e['mono 50ms']:+8.2f} {e['phone 50ms']:+9.2f} {e['phone 400ms']:+10.2f}")


def main(argv=None):
    parser = argparse.ArgumentParser(description="Measure the 22 s film mix (renders it in memory).")
    parser.add_argument("--mode", choices=fm.MODES, default="full")
    parser.add_argument("--seed", type=int, default=None)
    args = parser.parse_args(argv)
    m, _ = measure(args.mode, args.seed)
    report(m)


if __name__ == "__main__":
    main()
