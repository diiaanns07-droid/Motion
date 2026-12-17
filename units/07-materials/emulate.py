"""Numerical stand-in for the shader nodes unit 07 uses (verification only).

Evaluates a material node tree at sample points (world position, true normal,
incoming direction) with numpy. Noise, Voronoi and white noise follow the
Cycles kernels (Jenkins lookup3 hashing, Perlin fBm with distortion, F1
Voronoi with integer cell hashing); arithmetic nodes follow svm_math and
svm_map_range. It reproduces texture *patterns*, not light transport: no
lighting, no BSDF evaluation, no bump shading. Treat statistics as estimates.

Command line (writes flat albedo/roughness previews into build/, never into
the repository):  python units/07-materials/emulate.py [--out DIR] [--res N]
"""
import argparse
import json
import math
import struct
import sys
import zlib
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
U32 = np.uint32


# ------------------------------------------------------------- Cycles hashing
def _rot(x, k):
    return (x << U32(k)) | (x >> U32(32 - k))


def _final(a, b, c):
    c ^= b; c -= _rot(b, 14)
    a ^= c; a -= _rot(c, 11)
    b ^= a; b -= _rot(a, 25)
    c ^= b; c -= _rot(b, 16)
    a ^= c; a -= _rot(c, 4)
    b ^= a; b -= _rot(a, 14)
    c ^= b; c -= _rot(b, 24)
    return a, b, c


def _mix(a, b, c):
    a -= c; a ^= _rot(c, 4); c += b
    b -= a; b ^= _rot(a, 6); a += c
    c -= b; c ^= _rot(b, 8); b += a
    a -= c; a ^= _rot(c, 16); c += b
    b -= a; b ^= _rot(a, 19); a += c
    c -= b; c ^= _rot(b, 4); b += a
    return a, b, c


def _start(n, shape):
    value = U32((0xDEADBEEF + (n << 2) + 13) & 0xFFFFFFFF)
    return [np.full(shape, value, dtype=U32) for _ in range(3)]


def hash_uint(kx):
    a, b, c = _start(1, kx.shape)
    a += kx
    return _final(a, b, c)[2]


def hash_uint2(kx, ky):
    a, b, c = _start(2, kx.shape)
    b += ky
    a += kx
    return _final(a, b, c)[2]


def hash_uint3(kx, ky, kz):
    a, b, c = _start(3, kx.shape)
    c += kz
    b += ky
    a += kx
    return _final(a, b, c)[2]


def hash_uint4(kx, ky, kz, kw):
    a, b, c = _start(4, kx.shape)
    a += kx
    b += ky
    c += kz
    a, b, c = _mix(a, b, c)
    a += kw
    return _final(a, b, c)[2]


def _unit(h):
    return h.astype(np.float64) / 4294967295.0


def _bits(x):
    return np.ascontiguousarray(x, dtype=np.float32).view(U32)


def _ints(x):
    return (x.astype(np.int64) & 0xFFFFFFFF).astype(U32)


def _full_bits(value, shape):
    return np.full(shape, np.float32(value)).view(U32)


# -------------------------------------------------------------- Perlin noise
def _fade(t):
    return t * t * t * (t * (t * 6.0 - 15.0) + 10.0)


def _grad3(h, x, y, z):
    h = h & U32(15)
    u = np.where(h < 8, x, y)
    vt = np.where((h == 12) | (h == 14), x, z)
    v = np.where(h < 4, y, vt)
    return np.where(h & U32(1), -u, u) + np.where(h & U32(2), -v, v)


def perlin3(x, y, z):
    fx0, fy0, fz0 = np.floor(x), np.floor(y), np.floor(z)
    fx, fy, fz = x - fx0, y - fy0, z - fz0
    X, Y, Z = fx0.astype(np.int64), fy0.astype(np.int64), fz0.astype(np.int64)
    u, v, w = _fade(fx), _fade(fy), _fade(fz)
    g = {}
    for i in (0, 1):
        for j in (0, 1):
            for k in (0, 1):
                h = hash_uint3(_ints(X + i), _ints(Y + j), _ints(Z + k))
                g[i, j, k] = _grad3(h, fx - i, fy - j, fz - k)

    def lerp(a, b, t):
        return a * (1.0 - t) + b * t

    return lerp(lerp(lerp(g[0, 0, 0], g[1, 0, 0], u), lerp(g[0, 1, 0], g[1, 1, 0], u), v),
                lerp(lerp(g[0, 0, 1], g[1, 0, 1], u), lerp(g[0, 1, 1], g[1, 1, 1], u), v), w)


def snoise3(p):
    return 0.9820 * perlin3(p[:, 0], p[:, 1], p[:, 2])


def fbm3(p, detail, roughness, lacunarity=2.0, normalize=True):
    detail = min(max(float(detail), 0.0), 15.0)
    roughness = max(float(roughness), 0.0)
    fscale, amp, maxamp, total = 1.0, 1.0, 0.0, 0.0
    for _ in range(int(detail) + 1):
        total = total + snoise3(fscale * p) * amp
        maxamp += amp
        amp *= roughness
        fscale *= lacunarity
    rmd = detail - math.floor(detail)
    if rmd:
        total2 = total + snoise3(fscale * p) * amp
        if normalize:
            return (1 - rmd) * (0.5 * total / maxamp + 0.5) + rmd * (0.5 * total2 / (maxamp + amp) + 0.5)
        return (1 - rmd) * total + rmd * total2
    return 0.5 * total / maxamp + 0.5 if normalize else total


def _offset(seed):
    shape = (1,)
    out = []
    for axis in range(3):
        h = hash_uint2(_full_bits(seed, shape), _full_bits(float(axis), shape))
        out.append(100.0 + _unit(h)[0] * 100.0)
    return np.array(out)


def noise_texture(p, scale, detail, roughness, lacunarity, distortion, normalize=True, color=False):
    """Fac (and with color=True the Color output: Fac, then fBm at p + offset 3 and 4)."""
    p = p * scale
    if distortion:
        p = p + np.stack([snoise3(p + _offset(float(i))) * distortion for i in range(3)], axis=1)
    fac = fbm3(p, detail, roughness, lacunarity, normalize)
    if not color:
        return fac
    return fac, np.stack([fac, fbm3(p + _offset(3.0), detail, roughness, lacunarity, normalize),
                          fbm3(p + _offset(4.0), detail, roughness, lacunarity, normalize)], axis=1)


def voronoi_f1(p, randomness=1.0):
    cell = np.floor(p)
    local = p - cell
    ci = cell.astype(np.int64)
    best = np.full(len(p), np.inf)
    color = np.zeros_like(p)
    for k in (-1, 0, 1):
        for j in (-1, 0, 1):
            for i in (-1, 0, 1):
                cx, cy, cz = _ints(ci[:, 0] + i), _ints(ci[:, 1] + j), _ints(ci[:, 2] + k)
                r = np.stack([_unit(hash_uint3(cx, cy, cz)),
                              _unit(hash_uint4(cx, cy, cz, np.ones_like(cx))),
                              _unit(hash_uint4(cx, cy, cz, np.full_like(cx, 2)))], axis=1)
                point = np.array([i, j, k], dtype=np.float64) + r * randomness
                d = np.linalg.norm(point - local, axis=1)
                closer = d < best
                best = np.where(closer, d, best)
                color = np.where(closer[:, None], r, color)
    return best, color


def voronoi_f1_1d(w, randomness=1.0):
    """Cycles voronoi_f1 on a line: jittered point per unit cell, colour of the nearest cell."""
    cell = np.floor(w)
    local = w - cell
    best = np.full(len(w), np.inf)
    target = np.zeros(len(w))
    for i in (-1.0, 0.0, 1.0):
        jitter = _unit(hash_uint(_bits(cell + i)))
        d = np.abs(i + jitter * randomness - local)
        closer = d < best
        best = np.where(closer, d, best)
        target = np.where(closer, i, target)
    return best, white_1d(cell + target)[1]


def white_1d(w):
    b = _bits(w)
    value = _unit(hash_uint(b))
    color = np.stack([value, _unit(hash_uint2(b, _full_bits(1.0, b.shape))),
                      _unit(hash_uint2(b, _full_bits(2.0, b.shape)))], axis=1)
    return value, color


def white_3d(v):
    x, y, z = _bits(v[:, 0]), _bits(v[:, 1]), _bits(v[:, 2])
    value = _unit(hash_uint3(x, y, z))
    color = np.stack([value, _unit(hash_uint4(x, y, z, _full_bits(1.0, x.shape))),
                      _unit(hash_uint4(x, y, z, _full_bits(2.0, x.shape)))], axis=1)
    return value, color


# ------------------------------------------------------------------- samples
RAY_FLAGS = ("Is Camera Ray", "Is Shadow Ray", "Is Diffuse Ray", "Is Glossy Ray", "Is Singular Ray",
             "Is Reflection Ray", "Is Transmission Ray")
RAYS = {"camera": {"Is Camera Ray"}, "shadow": {"Is Shadow Ray"},
        "diffuse": {"Is Diffuse Ray", "Is Reflection Ray"}, "glossy": {"Is Glossy Ray", "Is Reflection Ray"}}


class Sample:
    """Points on a surface: world position P (n,3) in meters, true normal facing
    the viewer, incoming direction I (towards the viewer). `attrs` maps mesh
    attribute names to per-point values (missing names read as 0, like Cycles);
    `ray` picks the Light Path flags."""

    def __init__(self, P, Ng, I=None, backfacing=False, attrs=None, ray="camera", camera=None):
        self.P = np.asarray(P, dtype=np.float64)
        n = len(self.P)
        # Camera Data: (eye, forward). Default: the base film track straight in front of each point.
        if camera is None:
            eye = np.stack([self.P[:, 0], np.full(n, -1.86), np.full(n, 1.43)], 1)
            forward = np.tile([0.0, 1.0, 0.0], (n, 1))
        else:
            eye = np.tile(np.asarray(camera[0], dtype=np.float64), (n, 1))
            forward = np.tile(np.asarray(camera[1], dtype=np.float64), (n, 1))
        self.eye, self.forward = eye, forward
        self.Ng = np.broadcast_to(np.asarray(Ng, dtype=np.float64), (n, 3)).copy()
        self.I = self.Ng.copy() if I is None else np.broadcast_to(np.asarray(I, dtype=np.float64), (n, 3)).copy()
        self.backfacing = bool(backfacing)
        self.attrs = {k: np.asarray(v, dtype=np.float64) for k, v in (attrs or {}).items()}
        self.ray = ray
        self.n = n


def plane(origin, u_axis, v_axis, size, res, normal, supersample=1):
    """Grid of res=(nu, nv) pixels over size=(su, sv) meters; returns Sample and pixel shape."""
    nu, nv = res
    su, sv = size
    k = supersample
    iu = (np.arange(nu * k) + 0.5) / (nu * k) * su
    iv = (np.arange(nv * k) + 0.5) / (nv * k) * sv
    gu, gv = np.meshgrid(iu, iv)
    P = (np.asarray(origin, float) + gu.reshape(-1, 1) * np.asarray(u_axis, float)
         + gv.reshape(-1, 1) * np.asarray(v_axis, float))
    return Sample(P, normal), (nv, nu, k)


def downsample(values, shape):
    nv, nu, k = shape
    if values.ndim == 1:
        return values.reshape(nv, k, nu, k).mean(axis=(1, 3))
    return values.reshape(nv, k, nu, k, -1).mean(axis=(1, 3))


# ----------------------------------------------------------------- evaluator
def _sock(sockets, key):
    if isinstance(key, int):
        return sockets[key]
    named = [s for s in sockets if s.name == key]
    for s in sockets:
        if s.identifier == key:
            return s
    for s in named:
        if s.enabled:
            return s
    if named:
        return named[0]
    raise KeyError(key)


def _smoothstep(e0, e1, x):
    t = np.clip((x - e0) / np.where(e1 - e0 == 0, 1.0, e1 - e0), 0.0, 1.0)
    return np.where(x < e0, 0.0, np.where(x >= e1, 1.0, (3.0 - 2.0 * t) * t * t))


def _euler(rot):
    rx, ry, rz = rot
    cx, sx, cy, sy, cz, sz = math.cos(rx), math.sin(rx), math.cos(ry), math.sin(ry), math.cos(rz), math.sin(rz)
    mx = np.array([[1, 0, 0], [0, cx, -sx], [0, sx, cx]])
    my = np.array([[cy, 0, sy], [0, 1, 0], [-sy, 0, cy]])
    mz = np.array([[cz, -sz, 0], [sz, cz, 0], [0, 0, 1]])
    return mz @ my @ mx


class Evaluator:
    def __init__(self, tree, sample):
        self.tree, self.s, self.cache = tree, sample, {}

    # conversions between socket types: scalars (n,), vectors/colours (n,3)
    def _convert(self, value, src, dst):
        if dst in ("VECTOR", "RGBA") and value.ndim == 1:
            return np.repeat(value[:, None], 3, axis=1)
        if dst in ("VALUE", "INT", "BOOLEAN") and value.ndim == 2:
            if src == "RGBA":
                return value @ np.array([0.2126, 0.7152, 0.0722])
            return value.mean(axis=1)
        return value

    def inp(self, node, key):
        sock = _sock(node.inputs, key)
        if sock.links:
            link = sock.links[0]
            return self._convert(self.out(link.from_socket), link.from_socket.type, sock.type)
        value = sock.default_value
        if sock.type in ("VECTOR", "RGBA"):
            return np.tile(np.asarray(value[:3], dtype=np.float64), (self.s.n, 1))
        return np.full(self.s.n, float(value))

    def out(self, sock):
        key = (sock.node.name, sock.identifier)
        if key not in self.cache:
            fn = getattr(self, "n_" + sock.node.bl_idname, None)
            if fn is None:
                raise NotImplementedError(sock.node.bl_idname)
            for ident, value in fn(sock.node).items():
                self.cache[(sock.node.name, ident)] = value
        return self.cache[key]

    # --- inputs
    def n_ShaderNodeNewGeometry(self, node):
        z = np.zeros(self.s.n)
        return {"Position": self.s.P, "Normal": self.s.Ng, "True Normal": self.s.Ng, "Incoming": self.s.I,
                "Backfacing": z + float(self.s.backfacing), "Random Per Island": z}

    # --- vectors
    def n_ShaderNodeSeparateXYZ(self, node):
        v = self.inp(node, "Vector")
        return {"X": v[:, 0], "Y": v[:, 1], "Z": v[:, 2]}

    def n_ShaderNodeCombineXYZ(self, node):
        return {"Vector": np.stack([self.inp(node, k) for k in "XYZ"], axis=1)}

    def n_ShaderNodeMapping(self, node):
        v, loc, rot, scale = (self.inp(node, k) for k in ("Vector", "Location", "Rotation", "Scale"))
        rot0 = rot[0]
        if np.any(rot != rot0):
            raise NotImplementedError("varying rotation")
        if node.vector_type == "POINT":                  # svm_mapping: R (v * S) + L
            return {"Vector": (v * scale) @ _euler(rot0).T + loc}
        if node.vector_type == "TEXTURE":                # inverse: R^T (v - L) / S
            return {"Vector": np.divide((v - loc) @ _euler(rot0), scale, out=np.zeros_like(v), where=scale != 0)}
        raise NotImplementedError("Mapping " + node.vector_type)

    def n_ShaderNodeVectorMath(self, node):
        op = node.operation
        a, b, c = (self.inp(node, i) for i in range(3))
        scale = self.inp(node, 3)
        vec = {"ADD": lambda: a + b, "SUBTRACT": lambda: a - b, "MULTIPLY": lambda: a * b,
               "MULTIPLY_ADD": lambda: a * b + c, "SCALE": lambda: a * scale[:, None],
               "ABSOLUTE": lambda: np.abs(a), "MINIMUM": lambda: np.minimum(a, b),
               "MAXIMUM": lambda: np.maximum(a, b),
               "NORMALIZE": lambda: a / np.maximum(np.linalg.norm(a, axis=1), 1e-12)[:, None],
               "CROSS_PRODUCT": lambda: np.cross(a, b)}
        val = {"DOT_PRODUCT": lambda: (a * b).sum(axis=1), "LENGTH": lambda: np.linalg.norm(a, axis=1),
               "DISTANCE": lambda: np.linalg.norm(a - b, axis=1)}
        if op in vec:
            return {"Vector": vec[op](), "Value": np.zeros(self.s.n)}
        if op in val:
            return {"Vector": np.zeros((self.s.n, 3)), "Value": val[op]()}
        raise NotImplementedError("Vector Math " + op)

    def n_ShaderNodeMix(self, node):
        kind = node.data_type
        f = self.inp(node, "Factor_Float")
        if getattr(node, "clamp_factor", True):
            f = np.clip(f, 0.0, 1.0)
        if kind == "FLOAT":
            a, b = self.inp(node, "A_Float"), self.inp(node, "B_Float")
            return {"Result_Float": a * (1 - f) + b * f}
        ident = {"VECTOR": "Vector", "RGBA": "Color"}[kind]
        a, b = self.inp(node, "A_" + ident), self.inp(node, "B_" + ident)
        f = f[:, None]
        if kind == "VECTOR":
            return {"Result_Vector": a * (1 - f) + b * f}
        blend = node.blend_type
        result = {"MIX": lambda: a * (1 - f) + b * f, "MULTIPLY": lambda: a * (1 - f + f * b),
                  "ADD": lambda: a + f * b, "SUBTRACT": lambda: a - f * b,
                  "SCREEN": lambda: 1 - (1 - f + f * (1 - b)) * (1 - a)}
        if blend not in result:
            raise NotImplementedError("Mix " + blend)
        value = result[blend]()
        if getattr(node, "clamp_result", False):
            value = np.clip(value, 0.0, 1.0)
        return {"Result_Color": value}

    # --- scalars
    def n_ShaderNodeMath(self, node):
        a, b, c = (self.inp(node, i) for i in range(3))
        ops = {
            "ADD": lambda: a + b, "SUBTRACT": lambda: a - b, "MULTIPLY": lambda: a * b,
            "DIVIDE": lambda: np.divide(a, b, out=np.zeros_like(a), where=b != 0),
            "MULTIPLY_ADD": lambda: a * b + c,
            "POWER": lambda: np.where((a < 0) & (b != np.round(b)), 0.0, np.abs(a) ** b * np.where(
                (a < 0) & (np.round(b) % 2 == 1), -1.0, 1.0)),
            "ABSOLUTE": lambda: np.abs(a), "MINIMUM": lambda: np.minimum(a, b),
            "MAXIMUM": lambda: np.maximum(a, b), "LESS_THAN": lambda: (a < b).astype(float),
            "GREATER_THAN": lambda: (a > b).astype(float), "FLOOR": lambda: np.floor(a),
            "FRACT": lambda: a - np.floor(a), "SINE": lambda: np.sin(a),
            "SQRT": lambda: np.sqrt(np.maximum(a, 0.0)),
            "LOGARITHM": lambda: np.where((a > 0) & (b > 0), np.log(np.maximum(a, 1e-300)) /
                                          np.log(np.where(b > 0, np.where(b == 1, 2.0, b), 2.0)), 0.0),
        }
        if node.operation not in ops:
            raise NotImplementedError("Math " + node.operation)
        value = ops[node.operation]()
        if node.use_clamp:
            value = np.clip(value, 0.0, 1.0)
        return {"Value": value}

    def n_ShaderNodeMapRange(self, node):
        if node.data_type != "FLOAT":
            raise NotImplementedError("Map Range vector")
        x, f0, f1, t0, t1 = (self.inp(node, k) for k in ("Value", "From Min", "From Max", "To Min", "To Max"))
        kind = node.interpolation_type
        if kind == "LINEAR":
            d = f1 - f0
            factor = np.divide(x - f0, d, out=np.zeros_like(x), where=d != 0)
        elif kind == "SMOOTHSTEP":
            factor = np.where(f0 > f1, 1.0 - _smoothstep(f1, f0, x), _smoothstep(f0, f1, x))
        else:
            raise NotImplementedError("Map Range " + kind)
        result = t0 + factor * (t1 - t0)
        if node.clamp and kind == "LINEAR":
            result = np.clip(result, np.minimum(t0, t1), np.maximum(t0, t1))
        return {"Result": result}

    def n_ShaderNodeValToRGB(self, node):
        ramp = node.color_ramp
        stops = sorted((e.position, e.color[:3]) for e in ramp.elements)
        pos = np.array([s[0] for s in stops])
        col = np.array([s[1] for s in stops])
        x = self.inp(node, "Fac")
        if ramp.interpolation == "CONSTANT":
            idx = np.clip(np.searchsorted(pos, x, side="right") - 1, 0, len(pos) - 1)
            return {"Color": col[idx], "Alpha": np.ones(self.s.n)}
        if ramp.interpolation not in ("LINEAR", "EASE"):
            raise NotImplementedError("ramp " + ramp.interpolation)
        out = np.empty((self.s.n, 3))
        for ch in range(3):
            if ramp.interpolation == "LINEAR":
                out[:, ch] = np.interp(x, pos, col[:, ch])
            else:
                idx = np.clip(np.searchsorted(pos, x, side="right") - 1, 0, len(pos) - 2)
                t = np.clip((x - pos[idx]) / np.maximum(pos[idx + 1] - pos[idx], 1e-12), 0, 1)
                t = 3 * t * t - 2 * t * t * t
                out[:, ch] = col[idx, ch] * (1 - t) + col[idx + 1, ch] * t
        return {"Color": out, "Alpha": np.ones(self.s.n)}

    # --- textures
    def n_ShaderNodeTexNoise(self, node):
        if node.noise_dimensions != "3D" or getattr(node, "noise_type", "FBM") != "FBM":
            raise NotImplementedError("noise mode")
        first = lambda k: self.inp(node, k)[0]
        lac = _sock(node.inputs, "Lacunarity").default_value if any(
            s.name == "Lacunarity" for s in node.inputs) else 2.0
        color = bool(node.outputs["Color"].links)
        out = noise_texture(self.inp(node, "Vector"), first("Scale"), first("Detail"), first("Roughness"),
                            lac, first("Distortion"), getattr(node, "normalize", True), color)
        if color:
            return {"Fac": out[0], "Color": out[1]}
        return {"Fac": out, "Color": np.repeat(out[:, None], 3, axis=1)}

    def n_ShaderNodeValue(self, node):
        return {"Value": np.full(self.s.n, float(node.outputs[0].default_value))}

    def n_ShaderNodeTexVoronoi(self, node):
        if (node.voronoi_dimensions, node.feature, node.distance) == ("1D", "F1", "EUCLIDEAN"):
            w = self.inp(node, "W") * self.inp(node, "Scale")
            dist, color = voronoi_f1_1d(w, self.inp(node, "Randomness")[0])
            return {"Distance": dist, "Color": color, "Position": np.zeros((self.s.n, 3)), "W": w,
                    "Radius": np.zeros(self.s.n)}
        if (node.voronoi_dimensions, node.feature, node.distance) != ("3D", "F1", "EUCLIDEAN"):
            raise NotImplementedError("voronoi mode")
        p = self.inp(node, "Vector") * self.inp(node, "Scale")[:, None]
        dist, color = voronoi_f1(p, self.inp(node, "Randomness")[0])
        return {"Distance": dist, "Color": color, "Position": p, "W": np.zeros(self.s.n),
                "Radius": np.zeros(self.s.n)}

    def n_ShaderNodeTexWhiteNoise(self, node):
        if node.noise_dimensions == "1D":
            value, color = white_1d(self.inp(node, "W"))
        elif node.noise_dimensions == "3D":
            value, color = white_3d(self.inp(node, "Vector"))
        else:
            raise NotImplementedError("white noise " + node.noise_dimensions)
        return {"Value": value, "Color": color}

    # --- shading helpers
    def n_ShaderNodeLayerWeight(self, node):
        blend = self.inp(node, "Blend")
        cos = np.abs((self.s.I * self.s.Ng).sum(axis=1))
        facing = cos.copy()
        b = np.clip(blend, 0.0, 1.0 - 1e-5)
        expo = np.where(b < 0.5, 2.0 * b, 0.5 / (1.0 - b))
        facing = 1.0 - np.where(blend != 0.5, facing ** expo, facing)
        eta = np.maximum(1.0 - blend, 1e-5)
        eta = eta if self.s.backfacing else 1.0 / eta
        return {"Fresnel": fresnel_dielectric_cos(cos, eta), "Facing": facing}

    def n_ShaderNodeBump(self, node):
        return {"Normal": self.s.Ng}

    def n_ShaderNodeAttribute(self, node):
        if node.attribute_type != "GEOMETRY":
            raise NotImplementedError("attribute type " + node.attribute_type)
        value = self.s.attrs.get(node.attribute_name)
        z = np.zeros(self.s.n)
        if value is None:
            return {"Color": np.zeros((self.s.n, 3)), "Vector": np.zeros((self.s.n, 3)), "Fac": z, "Alpha": z}
        if value.ndim == 1:
            vec = np.repeat(value[:, None], 3, axis=1)
            return {"Color": vec, "Vector": vec, "Fac": value, "Alpha": z + 1.0}
        vec = np.zeros((self.s.n, 3))
        vec[:, :value.shape[1]] = value
        return {"Color": vec, "Vector": vec, "Fac": vec[:, :value.shape[1]].mean(axis=1), "Alpha": z + 1.0}

    def n_ShaderNodeCameraData(self, node):
        delta = self.s.P - self.s.eye
        distance = np.linalg.norm(delta, axis=1)
        return {"View Vector": delta / np.maximum(distance, 1e-12)[:, None],
                "View Z Depth": (delta * self.s.forward).sum(axis=1), "View Distance": distance}

    def n_ShaderNodeLightPath(self, node):
        flags = RAYS[self.s.ray]
        out = {name: np.full(self.s.n, float(name in flags)) for name in RAY_FLAGS}
        for name in ("Ray Length", "Ray Depth", "Diffuse Depth", "Glossy Depth", "Transparent Depth",
                     "Transmission Depth"):
            out[name] = np.zeros(self.s.n)
        return out

    def closures(self, sock, weight):
        """Closure weights (n,3) reaching `sock`, by kind: transparent, glossy, principled."""
        node = sock.node
        kind = node.bl_idname
        out = {}

        def add(part):
            for key, value in part.items():
                out[key] = out.get(key, 0.0) + value

        if kind == "ShaderNodeMixShader":
            f = np.clip(self.inp(node, 0), 0.0, 1.0)[:, None]
            for index, w in ((1, weight * (1.0 - f)), (2, weight * f)):
                if node.inputs[index].links:
                    add(self.closures(node.inputs[index].links[0].from_socket, w))
        elif kind == "ShaderNodeAddShader":
            for index in (0, 1):
                if node.inputs[index].links:
                    add(self.closures(node.inputs[index].links[0].from_socket, weight))
        elif kind == "ShaderNodeBsdfTransparent":
            out["transparent"] = weight * self.inp(node, "Color")
        elif kind == "ShaderNodeBsdfGlossy":
            out["glossy"] = weight * self.inp(node, "Color")
        elif kind == "ShaderNodeBsdfPrincipled":
            out["principled"] = weight
        else:
            raise NotImplementedError("closure " + kind)
        return out


def fresnel_dielectric_cos(cosi, eta):
    c = np.abs(cosi)
    g = eta * eta - 1 + c * c
    ok = g > 0
    g = np.sqrt(np.where(ok, g, 0.0))
    A = (g - c) / (g + c)
    B = (c * (g + c) - 1) / (c * (g - c) + 1)
    return np.where(ok, 0.5 * A * A * (1 + B * B), 1.0)


# --------------------------------------------------------------- public API
def find_node(tree, name_or_label):
    node = tree.nodes.get(name_or_label)
    if node is None:
        node = next((n for n in tree.nodes if n.label == name_or_label), None)
    if node is None:
        raise KeyError(name_or_label)
    return node


def input_values(material, sample, node, key):
    """Values of one input socket of a node (name or label) over the sample."""
    tree = material.node_tree
    return Evaluator(tree, sample).inp(find_node(tree, node), key)


def closure_weights(material, sample):
    """Per-kind closure weights (n,3) of the active output's Surface."""
    tree = material.node_tree
    out = next(n for n in tree.nodes if n.bl_idname == "ShaderNodeOutputMaterial" and n.is_active_output)
    surface = out.inputs["Surface"]
    if not surface.links:
        return {}
    return Evaluator(tree, sample).closures(surface.links[0].from_socket, np.ones((sample.n, 3)))


def bsdf_values(material, sample, keys=("Base Color", "Roughness", "Metallic")):
    tree = material.node_tree
    bsdf = tree.nodes.get("07_bsdf")
    ev = Evaluator(tree, sample)
    out = {}
    for key in keys:
        try:
            out[key] = ev.inp(bsdf, key)
        except KeyError:
            pass
    return out


def height_values(material, sample):
    tree = material.node_tree
    bumps = [n for n in tree.nodes if n.bl_idname == "ShaderNodeBump"]
    if not bumps:
        return None
    return Evaluator(tree, sample).inp(bumps[0], "Height")


def labelled(material, sample, label):
    """Output 0 of the node with this label (for pattern statistics)."""
    tree = material.node_tree
    for node in tree.nodes:
        if node.label == label:
            sock = [s for s in node.outputs if s.enabled][0]
            return Evaluator(tree, sample).out(sock)
    raise KeyError(label)


def luminance(rgb):
    return rgb @ np.array([0.2126, 0.7152, 0.0722])


# ------------------------------------------------------------- PNG previews
def _srgb8(linear):
    c = np.clip(linear, 0.0, 1.0)
    c = np.where(c <= 0.0031308, 12.92 * c, 1.055 * np.power(c, 1 / 2.4) - 0.055)
    return (c * 255.0 + 0.5).astype(np.uint8)


def write_png(path, image):
    """image: (h, w) or (h, w, 3) linear floats -> 8-bit sRGB PNG (display only, not AgX)."""
    data = _srgb8(image if image.ndim == 3 else np.repeat(image[:, :, None], 3, axis=2))
    h, w, _ = data.shape
    raw = b"".join(b"\x00" + data[y].tobytes() for y in range(h))

    def chunk(tag, payload):
        return struct.pack(">I", len(payload)) + tag + payload + struct.pack(">I", zlib.crc32(tag + payload))

    png = b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", struct.pack(">IIBBBBB", w, h, 8, 2, 0, 0, 0))
    png += chunk(b"IDAT", zlib.compress(raw, 9)) + chunk(b"IEND", b"")
    Path(path).write_bytes(png)


VIEWS = {
    # key: list of (name, origin, u_axis, v_axis, size_m, normal)
    "concrete": [("wall", (-1.0, 5.6, 0.5), (1, 0, 0), (0, 0, 1), (2.0, 2.0), (0, -1, 0)),
                 ("wall_close", (0.0, 5.6, 1.2), (1, 0, 0), (0, 0, 1), (0.3, 0.3), (0, -1, 0)),
                 ("floor", (-1.0, 3.0, 0.0), (1, 0, 0), (0, 1, 0), (2.0, 2.0), (0, 0, 1))],
    "oak": [("wall", (-1.0, 5.6, 0.5), (1, 0, 0), (0, 0, 1), (2.0, 2.0), (0, -1, 0)),
            ("wall_close", (0.0, 5.6, 1.2), (1, 0, 0), (0, 0, 1), (0.3, 0.3), (0, -1, 0)),
            ("top", (0.5, 1.5, 0.45), (1, 0, 0), (0, 1, 0), (1.0, 1.0), (0, 0, 1))],
    "stone": [("wall", (-2.0, 5.6, 0.2), (1, 0, 0), (0, 0, 1), (3.0, 2.6), (0, -1, 0)),
              ("island_top", (-3.5, 3.0, 0.9), (1, 0, 0), (0, 1, 0), (2.6, 1.3), (0, 0, 1))],
    "parquet": [("floor", (-1.5, 2.6, 0.0), (1, 0, 0), (0, 1, 0), (3.0, 3.0), (0, 0, 1)),
                ("floor_close", (-0.1, 3.9, 0.0), (1, 0, 0), (0, 1, 0), (0.3, 0.3), (0, 0, 1))],
    "aluminum": [("mullion", (-0.1, -0.05, 0.4), (1, 0, 0), (0, 0, 1), (0.6, 0.6), (0, -1, 0))],
    "textile": [("seat", (-0.5, 3.0, 0.42), (1, 0, 0), (0, 1, 0), (1.0, 1.0), (0, 0, 1)),
                ("seat_close", (0.0, 3.5, 0.42), (1, 0, 0), (0, 1, 0), (0.08, 0.08), (0, 0, 1))],
}


def build_library(spec=None, profile="4.2"):
    sys.path.insert(0, str(HERE))
    import bpy_mock
    import importlib.util
    loader = importlib.util.spec_from_file_location("unit07_materials", HERE / "materials.py")
    module = importlib.util.module_from_spec(loader)
    loader.loader.exec_module(module)
    spec = spec or json.loads((ROOT / "spec/shot.json").read_text(encoding="utf8"))
    bpy = bpy_mock.Bpy(profile)
    return module, module.make_materials(bpy, spec)


def glass_curve(material, angles=(0, 15, 30, 45, 60, 75, 85), ray="camera"):
    """(degrees, backfacing, reflectance) of one glass surface from its closure weights."""
    rows = []
    for deg in angles:
        th = math.radians(deg)
        incoming = (0.0, -math.cos(th), math.sin(th))
        for back in (False, True):
            s = Sample(np.zeros((1, 3)), (0.0, -1.0, 0.0), incoming, backfacing=back, ray=ray)
            glossy = closure_weights(material, s).get("glossy")
            rows.append((deg, back, float(luminance(glossy)[0]) if glossy is not None else 0.0))
    return rows


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--out", default=str(ROOT / "build" / "07-materials"))
    parser.add_argument("--res", type=int, default=320)
    parser.add_argument("--supersample", type=int, default=2)
    parser.add_argument("--only", nargs="*", default=None, help="material keys to preview")
    args = parser.parse_args(argv)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    module, mats = build_library()
    report = {}
    for key, views in VIEWS.items():
        if args.only and key not in args.only:
            continue
        for name, origin, u, v, size, normal in views:
            ratio = size[1] / size[0]
            res = (args.res, max(8, int(round(args.res * ratio))))
            sample, shape = plane(origin, u, v, size, res, normal, args.supersample)
            values = bsdf_values(mats[key], sample)
            albedo = downsample(values["Base Color"], shape)[::-1]
            rough = downsample(values["Roughness"], shape)[::-1]
            write_png(out / ("%s_%s_albedo.png" % (key, name)), albedo)
            write_png(out / ("%s_%s_roughness.png" % (key, name)), rough)
            height = height_values(mats[key], sample)
            if height is not None:
                h = downsample(height, shape)[::-1]
                write_png(out / ("%s_%s_height.png" % (key, name)), (h - h.min()) / max(np.ptp(h), 1e-9))
            lum = luminance(values["Base Color"])
            report["%s/%s" % (key, name)] = {
                "pixel_mm": round(1000 * size[0] / res[0], 2),
                "albedo_luminance_p1_p50_p99": [round(float(np.percentile(lum, q)), 3) for q in (1, 50, 99)],
                "roughness_min_p50_max": [round(float(np.min(values["Roughness"])), 3),
                                          round(float(np.median(values["Roughness"])), 3),
                                          round(float(np.max(values["Roughness"])), 3)]}
    report["glass/pane_reflectance_deg_backfacing"] = glass_curve(mats["glass"])
    (out / "report.json").write_text(json.dumps(report, indent=1), encoding="utf8")
    print(json.dumps(report, indent=1))
    print("previews in", out)


if __name__ == "__main__":
    main()
