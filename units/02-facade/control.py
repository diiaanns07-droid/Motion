"""Unit 02 - control scene for the glass: a numpy path tracer, not a Blender render (optional tool).

One warm line in the room (y 1.25, z 1.30), a cold window on the street side (y -8), a test grid
with 1 cm lines every 0.1 m behind the glass (y 0.9) and the facade of facade_parts() as plan
segments at the camera row. Glass follows one of the two shader models of optics.py: "panel"
(unit 07 thin glass with its near fade for camera rays) or "interface" (eta by facing, Fresnel,
total internal reflection, as Cycles does); aluminium is GGX (F0 0.83, roughness 0.41, one bounce),
rubber is black. Every frame is traced twice on the same rays, with and without the facade, so
the glass effect is measured against an identical scene; 2 x 2 samples per pixel.

    python units/02-facade/control.py --geometry film --shader interface --part close
    python units/02-facade/control.py --geometry optical --shader interface --part posts

Results (npz and a printed summary) go to build/02-control/, which is not committed.
"""
import argparse
import math
import sys
from pathlib import Path

try:
    import numpy as np
except ImportError:                      # the unit itself needs only the standard library
    sys.exit("control.py needs numpy; the unit and its tests do not")

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import qa  # noqa: E402

BUILD = qa.load_build()
SPEC = qa.SPEC
SENSOR, LENS = 36.0, 32.0
WARM, COOL = np.array([1.0, 0.52, 0.215]), np.array([0.37, 0.59, 1.0])
LUM = np.array([0.2126, 0.7152, 0.0722])
SS = [(0.25, 0.25), (0.75, 0.25), (0.25, 0.75), (0.75, 0.75)]
ROLES = ["core", "cap", "gasket", "seal", "block", "glass"]
CLOSE = range(334, 352)
POSTS = [(-2.4, range(74, 89)), (0.0, range(137, 153)), (2.4, range(200, 216))]


class Facade:
    """Vertical parts cut at height z: plan segments with their 3D normals and z ranges."""

    def __init__(self, parts, z=1.4321):
        rows = []
        for part in parts:
            if part["role"] not in ROLES:
                continue
            v = part["verts"]
            zr = (min(p[2] for p in v), max(p[2] for p in v))
            for a, b, fi in qa.slice_z(part, z):
                n = qa.unit(qa.newell([v[k] for k in part["faces"][fi]]))
                rows.append((a, b, n, ROLES.index(part["role"]), zr))
        self.A = np.array([r[0] for r in rows]).reshape(-1, 2)
        self.B = np.array([r[1] for r in rows]).reshape(-1, 2)
        self.N = np.array([r[2] for r in rows]).reshape(-1, 3)
        self.role = np.array([r[3] for r in rows], dtype=int)
        self.zr = np.array([r[4] for r in rows]).reshape(-1, 2)

    def hit(self, O, D, tmin):
        n = len(O)
        best_t, best_k = np.full(n, np.inf), np.full(n, -1)
        if len(self.A) == 0:
            return best_t, best_k
        ex, ey = self.B[:, 0] - self.A[:, 0], self.B[:, 1] - self.A[:, 1]
        for c0 in range(0, n, 4096):
            sl = slice(c0, c0 + 4096)
            ox, oy, oz = O[sl, 0:1], O[sl, 1:2], O[sl, 2:3]
            dx, dy, dz = D[sl, 0:1], D[sl, 1:2], D[sl, 2:3]
            den = dx * ey - dy * ex
            with np.errstate(divide="ignore", invalid="ignore"):
                px, py = self.A[:, 0] - ox, self.A[:, 1] - oy
                t = (px * ey - py * ex) / den
                s = (px * dy - py * dx) / den
                z = oz + t * dz
                ok = (np.abs(den) > 1e-15) & (s >= 0) & (s <= 1) & (t > tmin[sl, None]) & \
                    (z >= self.zr[:, 0]) & (z <= self.zr[:, 1])
            t = np.where(ok, t, np.inf)
            k = np.argmin(t, axis=1)
            best_t[sl] = t[np.arange(len(k)), k]
            best_k[sl] = np.where(np.isfinite(best_t[sl]), k, -1)
        return best_t, best_k


class Scene:
    def __init__(self, facade, shader, ior=1.52, tint=0.972, F0=0.83, rough=0.41, interface_tint=None):
        self.f, self.shader, self.ior, self.tint, self.F0, self.rough = facade, shader, ior, tint, F0, rough
        self.itint = math.sqrt(tint) if interface_tint is None else interface_tint     # per interface

    def control(self, O, D, tmin):
        n = len(O)
        t_best, L = np.full(n, np.inf), np.zeros((n, 3))
        yl, zl, r = 1.25, 1.30, 0.006                      # warm line along x
        oy, oz, dy, dz = O[:, 1] - yl, O[:, 2] - zl, D[:, 1], D[:, 2]
        a, b, c = dy * dy + dz * dz, oy * dy + oz * dz, oy * oy + oz * oz - r * r
        disc = b * b - a * c
        with np.errstate(invalid="ignore", divide="ignore"):
            t = (-b - np.sqrt(disc)) / a
        sel = (disc > 0) & (a > 0) & (t > tmin) & (np.abs(O[:, 0] + t * D[:, 0]) < 6.0)
        t_best[sel], L[sel] = t[sel], WARM * 10.0
        with np.errstate(invalid="ignore", divide="ignore"):
            t = (0.9 - O[:, 1]) / D[:, 1]                    # grid behind the glass
        x, z = O[:, 0] + t * D[:, 0], O[:, 2] + t * D[:, 2]
        sel = (t > tmin) & (np.abs(x) < 6.0) & (z > 0) & (z < 3.1) & (t < t_best)
        line = (np.abs(((x + 0.05) % 0.1) - 0.05) < 0.005) | (np.abs(((z + 0.05) % 0.1) - 0.05) < 0.005)
        t_best[sel], L[sel] = t[sel], np.where(line, 0.9, 0.05)[sel, None]
        with np.errstate(invalid="ignore", divide="ignore"):
            t = (-8.0 - O[:, 1]) / D[:, 1]                   # cold window on the street side
        x, z = O[:, 0] + t * D[:, 0], O[:, 2] + t * D[:, 2]
        sel = (t > tmin) & (np.abs(x) < 9.0) & (z > 0.4) & (z < 2.9) & (t < t_best)
        t_best[sel], L[sel] = t[sel], COOL * 0.35
        return t_best, L

    @staticmethod
    def env(D):
        return np.where((D[:, 1] < 0)[:, None], np.array([0.02, 0.03, 0.05]), np.array([0.01, 0.008, 0.006]))

    def glass(self, c, front, D, Nf, camera, depth):
        """Reflected weight, transmitted weight and direction, total internal reflection mask."""
        n = self.ior
        if self.shader == "panel":
            ct = np.sqrt(c * c / (n * n) + 1 - 1 / (n * n))
            rs, rp = ((c - n * ct) / (c + n * ct)) ** 2, ((n * c - ct) / (n * c + ct)) ** 2
            R = 0.5 * (2 * rs / (1 + rs) + 2 * rp / (1 + rp))
            fade = np.clip((depth - 0.03) / 0.42, 0, 1)
            fade = np.where(camera, fade * fade * (3 - 2 * fade), 1.0)     # unit 07 NEAR_FADE
            return R * fade, (1 - fade) + fade * (1 - R) * self.tint, D, np.zeros(len(c), bool)
        eta = np.where(front, 1.0 / n, n)
        s2 = eta * eta * (1 - c * c)
        tir = s2 >= 1
        ct = np.sqrt(np.clip(1 - s2, 0, 1))
        n2 = 1.0 / eta
        rs = ((c - n2 * ct) / (c + n2 * ct)) ** 2
        rp = ((ct - n2 * c) / (ct + n2 * c)) ** 2
        F = np.where(tir, 1.0, 0.5 * (rs + rp))
        T = eta[:, None] * D + (eta * c - ct)[:, None] * Nf
        T /= np.linalg.norm(T, axis=1)[:, None]
        return F, (1 - F) * self.itint, T, tir


def render(scene, O, D, eye, fw, tmin, max_depth=7, spp=9):
    m = int(math.sqrt(spp))
    U = [((i + 0.5) / m, (j + 0.5) / m) for i in range(m) for j in range(m)]
    out = np.zeros((len(O), 3))
    pix, W = np.arange(len(O)), np.ones((len(O), 3))
    cam, metal = np.ones(len(O), bool), np.zeros(len(O), bool)
    for _ in range(max_depth):
        if len(O) == 0:
            break
        tf, kf = scene.f.hit(O, D, tmin)
        tc, Lc = scene.control(O, D, tmin)
        use_c = tc < tf
        hitf = ~use_c & np.isfinite(tf)
        L = np.where(use_c[:, None], Lc, np.where(hitf[:, None], 0.0, scene.env(D)))
        np.add.at(out, pix, W * L)
        idx = np.nonzero(hitf)[0]
        if len(idx) == 0:
            break
        k = kf[idx]
        P = O[idx] + tf[idx, None] * D[idx]
        Dd, Ng, role = D[idx], scene.f.N[k], scene.f.role[k]
        Wd, camd, pixd, metd = W[idx], cam[idx], pix[idx], metal[idx]
        nO, nD, nW, nc, npx, nm = [], [], [], [], [], []
        g = role == ROLES.index("glass")
        if g.any():
            cosd = np.sum(Dd[g] * Ng[g], axis=1)
            front = cosd < 0
            Nf = np.where(front[:, None], Ng[g], -Ng[g])
            depth = np.sum((P[g] - eye) * fw, axis=1)
            R, T, Td, tir = scene.glass(np.abs(cosd), front, Dd[g], Nf, camd[g], depth)
            refl = Dd[g] - 2 * np.sum(Dd[g] * Nf, axis=1)[:, None] * Nf
            nO += [P[g], P[g][~tir]]
            nD += [refl, Td[~tir]]
            nW += [Wd[g] * R[:, None], Wd[g][~tir] * T[~tir, None]]
            nc += [np.zeros(int(g.sum()), bool), camd[g][~tir]]
            npx += [pixd[g], pixd[g][~tir]]
            nm += [metd[g], metd[g][~tir]]
        sel = np.nonzero(((role == 0) | (role == 1)) & ~metd)[0]
        if len(sel):
            Pm, Dm, Nm, Wm, pm = P[sel], Dd[sel], Ng[sel], Wd[sel], pixd[sel]
            Nm = np.where((np.sum(Dm * Nm, axis=1) < 0)[:, None], Nm, -Nm)
            V, a = -Dm, scene.rough ** 2
            up = np.where(np.abs(Nm[:, 2:3]) < 0.9, np.array([0, 0, 1.0]), np.array([1.0, 0, 0]))
            Tx = np.cross(up, Nm)
            Tx /= np.linalg.norm(Tx, axis=1)[:, None]
            Ty = np.cross(Nm, Tx)
            NV = np.clip(np.sum(Nm * V, axis=1), 1e-6, 1)

            def g1(x):
                return 2 / (1 + np.sqrt(1 + a * a * (1 - x * x) / np.maximum(x * x, 1e-12)))
            for u1, u2 in U:
                th, ph = math.atan(a * math.sqrt(u1 / (1 - u1))), 2 * math.pi * u2
                H = (math.sin(th) * math.cos(ph)) * Tx + (math.sin(th) * math.sin(ph)) * Ty + math.cos(th) * Nm
                VH = np.sum(V * H, axis=1)
                Lr = 2 * VH[:, None] * H - V
                NL = np.sum(Nm * Lr, axis=1)
                F = scene.F0 + (1 - scene.F0) * (1 - np.clip(VH, 0, 1)) ** 5
                w = np.where((NL > 0) & (VH > 0), F * g1(NV) * g1(np.clip(NL, 1e-6, 1)) * VH / (NV * math.cos(th)), 0)
                nO.append(Pm); nD.append(Lr); nW.append(Wm * (w / len(U))[:, None])
                nc.append(np.zeros(len(sel), bool)); npx.append(pm); nm.append(np.ones(len(sel), bool))
        if not nO:
            break
        O, D, W = np.concatenate(nO), np.concatenate(nD), np.concatenate(nW)
        cam, pix, metal = np.concatenate(nc), np.concatenate(npx), np.concatenate(nm)
        live = W.max(axis=1) > 1e-5
        O, D, W, cam, pix, metal = O[live], D[live], W[live], cam[live], pix[live], metal[live]
        tmin = np.full(len(O), 1e-7)
    return out


def main_rays(frame, width, cols, rows, aspect=16 / 9):
    x, y, z, shift = qa.contract.pose(frame)
    cs, rs = np.meshgrid(cols, rows)
    sx = np.concatenate([(cs.ravel() + ox) / width for ox, _ in SS])
    sy = np.concatenate([(rs.ravel() + oy) / (width / aspect) for _, oy in SS])
    d = np.stack([(sx - 0.5 + shift) * SENSOR / LENS, np.ones_like(sx), (0.5 - sy) * SENSOR / (aspect * LENS)], 1)
    d /= np.linalg.norm(d, axis=1)[:, None]
    return np.tile([x, y, z], (len(d), 1)), d, np.array([x, y, z]), np.array([0.0, 1.0, 0.0]), 0.04 / d[:, 1]


def close_rays(frame, width, cols, rows, aspect=16 / 9):
    eye, fw, right, up, shift, lens = qa.closeup_basis(frame)
    cs, rs = np.meshgrid(cols, rows)
    u = np.concatenate([(cs.ravel() + ox) / width for ox, _ in SS])
    v = np.concatenate([(rs.ravel() + oy) / (width / aspect) for _, oy in SS])
    s = SENSOR / lens
    fw, right, up = np.array(fw), np.array(right), np.array(up)
    d = fw[None] + ((u - 0.5 + shift) * s)[:, None] * right[None] + ((0.5 - v) * s / aspect)[:, None] * up[None]
    n = np.linalg.norm(d, axis=1)
    return np.tile(eye, (len(d), 1)), d / n[:, None], np.array(eye), fw, qa.CLOSEUP_CLIP * n


def shot(scene, rays, shape):
    O, D, eye, fw, tmin = rays
    return (render(scene, O, D, eye, fw, tmin) @ LUM).reshape(len(SS), *shape).mean(axis=0)


def blocks(img, k=8):
    h, w = img.shape[0] // k * k, img.shape[1] // k * k
    return img[:h, :w].reshape(h // k, k, w // k, k).mean(axis=(1, 3))


def strongest(frames, effect, level):
    """Largest single-frame change of `effect` (blocks of 8 px) against the mean of both neighbours,
    relative to the local level, for the frames in the given order."""
    best = (-1.0, 0, (0, 0))
    for a, b, c in zip(frames, frames[1:], frames[2:]):
        s = blocks(effect[b]) - 0.5 * (blocks(effect[a]) + blocks(effect[c]))
        rel = np.abs(s) / np.maximum(blocks(level[b]), 1e-6)
        ij = np.unravel_index(np.argmax(rel), rel.shape)
        best = max(best, (float(rel[ij]), b, tuple(int(i) for i in ij)))
    return best


def run(args):
    parts = BUILD.facade_parts(SPEC, args.geometry)
    scene = Scene(Facade(parts), args.shader, interface_tint=getattr(args, "interface_tint", None))
    empty = Scene(Facade([]), args.shader)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    name = "%s_%s_%s" % (args.geometry, args.shader, args.part)
    data = {}
    if args.part == "close":
        cols, rows = np.arange(args.width), np.arange(args.width * 9 // 16)
        for f in CLOSE:
            data["k_%d" % f] = shot(scene, close_rays(f, args.width, cols, rows), (len(rows), len(cols)))
            data["r_%d" % f] = shot(empty, close_rays(f, args.width, cols, rows), (len(rows), len(cols)))
        I = {f: data["k_%d" % f] for f in CLOSE}
        R = {f: data["r_%d" % f] for f in CLOSE}
        effect = {f: I[f] - R[f] for f in CLOSE}
        print(name, "glass effect |with - without| / without:",
              " ".join("%d:%.3f" % (f, np.abs(effect[f]).mean() / R[f].mean()) for f in CLOSE))
        for order in (list(CLOSE), list(CLOSE)[::-1]):
            print("  %s: strongest single-frame change %.3f of the local level at %s, block %s" % (
                ("forward" if order[0] < order[-1] else "backward",) + strongest(order, effect, R)))
    else:
        rows = np.arange(1, 540, 4)
        for e, frames in POSTS:
            for f in frames:
                axis = qa.contract.screen_x(f, e) * 960
                cols = np.arange(int(round(axis)) - 48, int(round(axis)) + 49)
                data["m%+.1f_%d" % (e, f)] = shot(scene, main_rays(f, 960, cols, rows), (len(rows), len(cols)))
                data["n%+.1f_%d" % (e, f)] = shot(empty, main_rays(f, 960, cols, rows), (len(rows), len(cols)))
            R = {f: data["n%+.1f_%d" % (e, f)] for f in frames}
            effect = {f: data["m%+.1f_%d" % (e, f)] - R[f] for f in frames}
            dev = [np.abs(effect[f]).mean() / R[f].mean() for f in frames]
            print("%s post %+.1f: facade effect %.3f-%.3f, largest step between frames %.3f" % (
                name, e, min(dev), max(dev), max(abs(b - a) for a, b in zip(dev, dev[1:]))))
            for order in (list(frames), list(frames)[::-1]):
                print("  %s: strongest single-frame change %.3f of the local level at %s, block %s" % (
                    ("forward" if order[0] < order[-1] else "backward",) + strongest(order, effect, R)))
    np.savez_compressed(out / (name + ".npz"), **data)
    return data


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--geometry", choices=BUILD.GLASS_MODES, default="optical")
    ap.add_argument("--shader", choices=("panel", "interface"), default="panel")
    ap.add_argument("--part", choices=("close", "posts"), default="close")
    ap.add_argument("--width", type=int, default=240)
    ap.add_argument("--interface-tint", type=float, help="transmission per interface (default sqrt 0.972; "
                    "NOTES.md Round 5 numbers: 1)")
    ap.add_argument("--out", default=str(qa.ROOT / "build" / "02-control"))
    run(ap.parse_args())
