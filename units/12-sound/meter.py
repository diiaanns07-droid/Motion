"""Measurements for unit 12, standard library only.

BS.1770-4 loudness (K-weighting, 400 ms blocks, gating), 4x true peak with an
exact candidate search, and a click scan. sound.py uses these numbers to set
gains; test_sound.py checks the meter itself before trusting it.
"""
import math
import operator
from itertools import accumulate

RATE = 48000

# ITU-R BS.1770-4, tables 1 and 2: published K-weighting coefficients at 48 kHz.
K_REFERENCE_48K = (
    (1.53512485958697, -2.69169618940638, 1.19839281085285, -1.69065929318241, 0.73248077421585),
    (1.0, -2.0, 1.0, -1.99004745483398, 0.99007225036621),
)


def db(value):
    return 20.0 * math.log10(value) if value > 0 else -math.inf


def k_coefficients(rate=RATE):
    """K-weighting biquads (b0, b1, b2, a1, a2) derived from the analog prototype for any rate."""
    f0, gain, q = 1681.974450955533, 3.999843853973347, 0.7071752369554196
    k = math.tan(math.pi * f0 / rate)
    vh = 10.0 ** (gain / 20.0)
    vb = vh ** 0.4996667741545416
    a0 = 1.0 + k / q + k * k
    shelf = ((vh + vb * k / q + k * k) / a0, 2.0 * (k * k - vh) / a0, (vh - vb * k / q + k * k) / a0,
             2.0 * (k * k - 1.0) / a0, (1.0 - k / q + k * k) / a0)
    f0, q = 38.13547087602444, 0.5003270373238773
    k = math.tan(math.pi * f0 / rate)
    a0 = 1.0 + k / q + k * k
    highpass = (1.0, -2.0, 1.0, 2.0 * (k * k - 1.0) / a0, (1.0 - k / q + k * k) / a0)
    return shelf, highpass


def biquad(x, b0, b1, b2, a1, a2):
    """Transposed direct form II, zero initial state."""
    y = [0.0] * len(x)
    s1 = s2 = 0.0
    for i, v in enumerate(x):
        out = b0 * v + s1
        s1 = b1 * v - a1 * out + s2
        s2 = b2 * v - a2 * out
        y[i] = out
    return y


def k_weight(x, rate=RATE):
    shelf, highpass = k_coefficients(rate)
    return biquad(biquad(x, *shelf), *highpass)


def _starts(n, block, hop):
    return range(0, n - block + 1, hop)


def block_powers(channels, rate=RATE, block=0.4, hop=0.1):
    """Mean square per gating block, summed over channels (all channel weights are 1 for stereo)."""
    nb, nh = round(block * rate), round(hop * rate)
    total = None
    for ch in channels:
        pref = list(accumulate(map(operator.mul, ch, ch), initial=0.0))
        z = [(pref[s + nb] - pref[s]) / nb for s in _starts(len(ch), nb, nh)]
        total = z if total is None else list(map(operator.add, total, z))
    return total


def block_cross(channels_a, channels_b, rate=RATE, block=0.4, hop=0.1):
    """Mean of a*b per block, summed over channels: the cross term when two signals are added."""
    nb, nh = round(block * rate), round(hop * rate)
    total = None
    for a, b in zip(channels_a, channels_b):
        pref = list(accumulate(map(operator.mul, a, b), initial=0.0))
        z = [(pref[s + nb] - pref[s]) / nb for s in _starts(len(a), nb, nh)]
        total = z if total is None else list(map(operator.add, total, z))
    return total


def lufs(power):
    return -0.691 + 10.0 * math.log10(power) if power > 0 else -math.inf


def integrated(powers):
    """Gated integrated loudness from 400 ms block powers (absolute -70 LUFS, relative -10 LU)."""
    kept = [z for z in powers if lufs(z) > -70.0]
    if not kept:
        return -math.inf
    gate = lufs(sum(kept) / len(kept)) - 10.0
    kept = [z for z in kept if lufs(z) > gate]
    return lufs(sum(kept) / len(kept))


def momentary(channels_k, rate=RATE):
    """Momentary loudness every 100 ms, from K-weighted channels."""
    return [lufs(z) for z in block_powers(channels_k, rate)]


def loudness(channels, rate=RATE):
    """Integrated loudness of raw (not yet K-weighted) channels."""
    return integrated(block_powers([k_weight(ch, rate) for ch in channels], rate))


def _bessel_i0(x):
    total = term = 1.0
    k = 1
    while term > 1e-15 * total:
        term *= (x / (2.0 * k)) ** 2
        total += term
        k += 1
    return total


def interpolator(factor=4, taps=24, beta=8.0):
    """Kaiser-windowed sinc phases; phase p estimates x(n + p/factor) from x[n-taps/2+1 .. n+taps/2]."""
    half = taps // 2
    phases = []
    for p in range(1, factor):
        mu = p / factor
        h = []
        for k in range(-half + 1, half + 1):
            d = k - mu
            sinc = math.sin(math.pi * d) / (math.pi * d)
            window = _bessel_i0(beta * math.sqrt(max(0.0, 1.0 - (d / half) ** 2))) / _bessel_i0(beta)
            h.append(sinc * window)
        norm = sum(h)
        phases.append([v / norm for v in h])
    return phases


def _interpolate(ch, start, h, half):
    acc = 0.0
    n = len(ch)
    for k, c in enumerate(h, start - half + 1):
        if 0 <= k < n:
            acc += c * ch[k]
    return acc


def true_peak(channels, factor=4, taps=24, exhaustive=False):
    """Largest absolute value of the 4x oversampled signal, as a linear amplitude.

    An interpolated point is a weighted sum of its window, so it cannot exceed
    window_max * sum(|h|). Windows whose maximum is below sample_peak / sum(|h|)
    are skipped: the result equals the exhaustive search, at a fraction of the cost.
    """
    phases = interpolator(factor, taps)
    half = taps // 2
    gain = max(sum(abs(v) for v in h) for h in phases)
    best = max(max(map(abs, ch)) for ch in channels)
    threshold = 0.0 if exhaustive else best / gain
    for ch in channels:
        n = len(ch)
        intervals = set()
        for i, v in enumerate(ch):
            if abs(v) >= threshold:
                intervals.update(range(max(0, i - half), min(n - 1, i + half)))
        for start in intervals:
            for h in phases:
                value = abs(_interpolate(ch, start, h, half))
                if value > best:
                    best = value
    return best


def _levinson(r, order):
    """Prediction coefficients a[1..order] for x[n] ~ -sum(a[k] x[n-k]), from autocorrelation r."""
    a = [1.0] + [0.0] * order
    err = r[0]
    for i in range(1, order + 1):
        k = -(r[i] + sum(a[j] * r[i - j] for j in range(1, i))) / err
        a = [a[j] + k * a[i - j] if 0 < j < i else a[j] for j in range(order + 1)]
        a[i] = k
        err *= 1.0 - k * k
        if err <= 0.0:
            break
    return a


def click_scan(x, rate=RATE, block=0.02, order=16, floor=4.0 / 32768.0):
    """Largest ratio of |AR prediction residual| to its RMS inside 20 ms blocks.

    Each block is whitened by its own order-16 linear predictor, the usual first step of
    click detection in audio restoration: continuous audio leaves a noise-like residual
    (ratio about 4-6), a step or a spike leaves an impulse far above it. Blocks overlap by
    half, so every sample lies in some block's residual. Blocks whose residual is below
    the floor (PCM16 rounding) are skipped. Noise hides a click no louder than its own
    innovations; such a click is masked for the ear as well.
    Returns (ratio, first sample of the worst block).
    """
    size = round(block * rate)
    worst, where = 0.0, 0
    for s in range(0, len(x) - size + 1, size // 2):
        seg = x[s:s + size]
        r = [sum(map(operator.mul, seg[:size - k], seg[k:])) for k in range(order + 1)]
        if r[0] <= 0.0:
            continue
        a = _levinson(r, order)
        res = seg[order:]
        for k in range(1, order + 1):
            c = a[k]
            res = [e + c * v for e, v in zip(res, seg[order - k:size - k])]
        rms = math.sqrt(sum(map(operator.mul, res, res)) / len(res))
        if rms < floor:
            continue
        ratio = max(map(abs, res)) / rms
        if ratio > worst:
            worst, where = ratio, s
    return worst, where
