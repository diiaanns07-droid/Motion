"""Round 4 checks for unit 07: projection model and node emulation, not a render.

    python units/07-materials/edge_motion.py
    python units/07-materials/edge_motion.py --baseline build/07-materials/materials_r3.py

1. Island vein over the top/end edge of the waterfall panel of unit 06: corner
   line x1, top from spec.continuity.island, 4 mm edge radius (unit 06 stone_r).
   Vein axis at point pairs at equal distance on both sides of the edge, on the
   round itself, the mismatch in mm and in px along the projected edge at
   144, 154, 173 and 188, the angle and width of the vein on each face.
2. Gloss against colour of the vein: linear luminance of Base Color and the
   roughness of the vein core against the stone beside it, and the reflected
   luminance each change gives alone (Lambert + GGX, Smith, F0 0.04) for the
   frame-173 view under an even sky, a lamp overhead and a bright source in
   the mirror direction (the worst case for a roughness change).
3. Veneer of the back wall in motion at 960x540, 4x4 rays per pixel: pixel
   footprint, the finest pattern (95 % of the across-fibre variance) in mm and
   px, energy in the ripple band (>= 0.33 cycles/px), flicker of a tracked wall
   patch over 170..176 forward and backward, figure contrast (8 px blocks),
   tone and fibre direction of neighbouring panels (unit 05 pitch 0.56 m).
Base Color is unlit albedo: no light transport, no AgX, no Blender.
"""
import argparse
import math
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import emulate as E  # noqa: E402
import frames as FR  # noqa: E402
import measure as M  # noqa: E402

WIDTH, HEIGHT = FR.WIDTH, FR.HEIGHT
ISLAND = FR.CONT["island"]
_lib = M.load_module(HERE / "materials.py")
# where the island vein crosses the top/end edge, m behind the island front (one place: the library)
BEHIND = _lib.ISLAND_VEIN["behind_front"] if isinstance(getattr(_lib, "ISLAND_VEIN", None), dict) else 0.45
X1, TOP = float(ISLAND["x"][1]), float(ISLAND["top_z"])
Y0, Y1 = float(ISLAND["y"][0]), float(ISLAND["y"][1])
EDGE_R = 0.004                          # unit 06: ISLAND stone_r, round on every slab edge
SHOW = (144, 154, 173, 188)
VENEER = tuple(FR.CONT.get("veneer_target", (1.5, 5.6, 1.0)))
PITCH, JOINT = 0.56, 0.008              # unit 05 veneer pitch and joint, cut from x = 6.0


# ----------------------------------------------------------------- island edge
def edge_point(side, s, y):
    """Points on the top (side 'top'), the end face ('end') or the round ('arc', s = angle)."""
    y = np.asarray(y, dtype=np.float64)
    if side == "top":
        P = np.stack([np.full_like(y, X1 - s), y, np.full_like(y, TOP)], 1)
        return P, (0.0, 0.0, 1.0)
    if side == "end":
        P = np.stack([np.full_like(y, X1), y, np.full_like(y, TOP - s)], 1)
        return P, (1.0, 0.0, 0.0)
    phi = math.radians(s)
    n = (math.sin(phi), 0.0, math.cos(phi))
    P = np.stack([np.full_like(y, X1 - EDGE_R + EDGE_R * n[0]), y, np.full_like(y, TOP - EDGE_R + EDGE_R * n[2])], 1)
    return P, n


def vein_axis(mat, side, s, label, ys):
    """Centre (m) and full width at half maximum (m, along y) of the vein line on one line y."""
    P, n = edge_point(side, s, ys)
    v = E.labelled(mat, E.Sample(P, n), label)
    if v.max() < 0.3:
        return None, None
    k = int(np.argmax(v))
    half = v >= 0.5 * v[k]
    lo, hi = k, k
    while lo > 0 and half[lo - 1]:
        lo -= 1
    while hi < len(v) - 1 and half[hi + 1]:
        hi += 1
    w = v[lo:hi + 1]
    return float((ys[lo:hi + 1] * w).sum() / w.sum()), float(ys[hi] - ys[lo])


def px_per_mm_along_edge(frame, y):
    a = np.array(FR.project(frame, (X1, y - 0.01, TOP))[:2]) * (WIDTH, HEIGHT)
    b = np.array(FR.project(frame, (X1, y + 0.01, TOP))[:2]) * (WIDTH, HEIGHT)
    return float(np.linalg.norm(b - a) / 20.0)


def edge_table(mats, label):
    mat = mats["stone"]
    labels = {node.label for node in mat.node_tree.nodes}
    use = "island vein" if "island vein" in labels else "vein"
    ya = Y0 + BEHIND
    ys = np.arange(ya - 0.35, ya + 0.75, 0.0002)
    print("\n### Island vein over the edge, %s (x1 %.3f, top %.3f, edge radius %g mm, label '%s')"
          % (label, X1, TOP, EDGE_R * 1000, use))
    print("| pair, distance from the corner line | vein axis y on the top, m | on the end face, m | mismatch, mm | "
          + " | ".join("px at %d" % f for f in SHOW) + " |")
    print("|---|---|---|---|" + "---|" * len(SHOW))
    scale = {f: px_per_mm_along_edge(f, ya) for f in SHOW}
    rows = []
    for s in (0.006, 0.012, 0.025, 0.05, 0.1):
        top, w_top = vein_axis(mat, "top", s, use, ys)
        end, w_end = vein_axis(mat, "end", s, use, ys)
        if top is None or end is None:
            print("| %g mm | %s | %s | no vein on one side | |" % (s * 1000, top, end))
            rows.append((s, top, end, None, w_top, w_end))
            continue
        d = (top - end) * 1000
        rows.append((s, top, end, d, w_top, w_end))
        print("| %g mm | %.4f | %.4f | %+.1f | %s |" % (s * 1000, top, end, d,
                                                    " | ".join("%+.2f" % (d * scale[f]) for f in SHOW)))
    arc = [vein_axis(mat, "arc", phi, use, ys)[0] for phi in (0.0, 22.5, 45.0, 67.5, 90.0)]
    print("on the %g mm round, phi 0 / 22.5 / 45 / 67.5 / 90 deg: %s m" % (
        EDGE_R * 1000, " / ".join("%.4f" % a if a is not None else "none" for a in arc)))
    good = [r for r in rows if r[3] is not None]
    fit = {}
    for side, col in (("top", 1), ("end", 2)):
        s = np.array([r[0] for r in good])
        y = np.array([r[col] for r in good])
        if len(s) >= 2:
            slope, icept = np.polyfit(s, y, 1)
            fit[side] = (slope, icept)
    if len(fit) == 2:
        gap = (fit["top"][1] - fit["end"][1]) * 1000
        ang = {k: math.degrees(math.atan2(1.0, abs(v[0]))) for k, v in fit.items()}
        wid = {"top": np.median([r[4] for r in good]), "end": np.median([r[5] for r in good])}
        print("axis lines extrapolated to the corner: top %.4f m, end %.4f m, gap %+.1f mm = %s px (%s)" % (
            fit["top"][1], fit["end"][1], gap, " / ".join("%.2f" % (gap * scale[f]) for f in SHOW),
            " / ".join(str(f) for f in SHOW)))
        print("angle to the edge: top %.1f deg, end face %.1f deg; width across the vein: top %.1f mm, end %.1f mm" % (
            ang["top"], ang["end"], wid["top"] * 1000 * math.sin(math.radians(ang["top"])),
            wid["end"] * 1000 * math.sin(math.radians(ang["end"]))))
        fit["gap_mm"], fit["angles"] = gap, ang
    fit["rows"], fit["arc"], fit["scale"] = rows, arc, scale
    return fit


def end_face_screen(mats, label, frame=173):
    """Vein pixels on the end face at one frame, and the share of rows that carry it."""
    mat = mats["stone"]
    labels = {node.label for node in mat.node_tree.nodes}
    use = "island vein" if "island vein" in labels else "vein"
    corners = [FR.project(frame, (X1, y, z))[:2] for y in (Y0, Y1) for z in (0.0, TOP)]
    us, vs = [c[0] for c in corners], [c[1] for c in corners]
    i_lo, i_hi = int(max(0, min(us)) * WIDTH), int(min(1, max(us)) * WIDTH) + 1
    j_lo, j_hi = int(max(0, min(vs)) * HEIGHT), int(min(1, max(vs)) * HEIGHT) + 1
    ii, jj = np.meshgrid(np.arange(i_lo, i_hi), np.arange(j_lo, j_hi), indexing="ij")
    eye, forward, d = FR.rays(frame, ((ii + 0.5) / WIDTH).ravel(), ((jj + 0.5) / HEIGHT).ravel())
    t = (X1 - eye[0]) / d[:, 0]
    P = eye + d * t[:, None]
    face = (t > 0) & (P[:, 1] >= Y0) & (P[:, 1] <= Y1) & (P[:, 2] >= 0) & (P[:, 2] <= TOP)
    v = E.labelled(mat, E.Sample(P[face], (1.0, 0.0, 0.0), -d[face], camera=(eye, forward)), use)
    grid = np.zeros(ii.shape, dtype=bool).ravel()
    grid[np.flatnonzero(face)[v > 0.5]] = True
    grid = grid.reshape(ii.shape)
    rows = grid.any(axis=0)
    face_rows = face.reshape(ii.shape).any(axis=0)
    return int(face.sum()), int(grid.sum()), float(rows.sum() / max(face_rows.sum(), 1))


# --------------------------------------------------------------- gloss vs colour
def _ggx_terms(n, v, L, alpha):
    h = v[None, :] + L
    h /= np.linalg.norm(h, axis=1, keepdims=True)
    nh, nl, nv, vh = h @ n, L @ n, float(v @ n), h @ v
    a2 = alpha * alpha
    D = a2 / (math.pi * (nh * nh * (a2 - 1.0) + 1.0) ** 2)

    def g1(c):
        return 2.0 * c / (c + np.sqrt(a2 + (1.0 - a2) * c * c))

    F = E.fresnel_dielectric_cos(np.clip(vh, 0.0, 1.0), 1.5)
    return D * g1(np.clip(nl, 1e-6, 1.0)) * g1(max(nv, 1e-6)) * F / (4.0 * np.clip(nl, 1e-6, 1.0) * max(nv, 1e-6))


def hemisphere(n, res=(360, 720)):
    """Directions and solid-angle weights over the hemisphere around n."""
    n = np.asarray(n, dtype=np.float64)
    a = np.array([0.0, 0.0, 1.0]) if abs(n[2]) < 0.9 else np.array([1.0, 0.0, 0.0])
    t = np.cross(a, n)
    t /= np.linalg.norm(t)
    b = np.cross(n, t)
    th = (np.arange(res[0]) + 0.5) / res[0] * (math.pi / 2)
    ph = (np.arange(res[1]) + 0.5) / res[1] * 2 * math.pi
    TH, PH = np.meshgrid(th, ph, indexing="ij")
    L = (np.sin(TH) * np.cos(PH))[..., None] * t + (np.sin(TH) * np.sin(PH))[..., None] * b \
        + np.cos(TH)[..., None] * n
    dw = np.sin(TH) * (math.pi / 2 / res[0]) * (2 * math.pi / res[1])
    return L.reshape(-1, 3), dw.ravel()


def radiance(albedo, rough, n, v, env):
    """Lambert under an energy-conserving GGX layer: f = f_s + albedo/pi * (1 - E_s(v))."""
    L, dw = hemisphere(n)
    cos = L @ n
    alpha = rough * rough
    fs = _ggx_terms(n, v, L, alpha)
    e_spec = float((fs * cos * dw).sum())
    Li = env(L)
    spec = float((fs * Li * cos * dw).sum())
    diff = albedo / math.pi * (1.0 - e_spec) * float((Li * cos * dw).sum())
    return spec + diff


def gloss_table(mats, label, frame=173):
    mat = mats["stone"]
    labels = {node.label for node in mat.node_tree.nodes}
    use = "island vein" if "island vein" in labels else "vein"
    eye = FR.camera(frame)[0]
    print("\n### Gloss against colour of the island vein, %s (frame %d view, Lambert + GGX, F0 0.04)" % (label, frame))
    print("| face | linear luminance body / vein, change | roughness body / vein, change | light | "
          "luminance change from colour alone | from roughness alone | roughness weaker |")
    print("|---|---|---|---|---|---|---|")
    out = {}
    ya = Y0 + BEHIND
    for side, normal in (("top", (0.0, 0.0, 1.0)), ("end", (1.0, 0.0, 0.0))):
        core, body = [], []
        for s in np.linspace(0.03, 0.4, 12):
            ys = np.arange(ya - 0.35, ya + 0.75, 0.0005)
            c, w = vein_axis(mat, side, s, use, ys)
            if c is None:
                continue
            P, n = edge_point(side, s, np.array([c, c - 0.12, c + 0.25]))
            vals = E.bsdf_values(mat, E.Sample(P, n))
            lum = E.luminance(vals["Base Color"])
            core.append((lum[0], vals["Roughness"][0]))
            body.append((0.5 * (lum[1] + lum[2]), 0.5 * (vals["Roughness"][1] + vals["Roughness"][2])))
        if not core:
            print("| %s | no vein | | | | | |" % side)
            continue
        (lc, rc), (lb, rb) = np.mean(core, 0), np.mean(body, 0)
        point = np.array([X1 - 0.05, ya, TOP]) if side == "top" else np.array([X1, ya, TOP - 0.3])
        v = eye - point
        v /= np.linalg.norm(v)
        n = np.asarray(normal)
        mirror = 2 * (v @ n) * n - v
        lights = {
            "even sky": lambda L: np.ones(len(L)),
            "lamp overhead": lambda L: 0.05 + 40.0 * (L[:, 2] > math.cos(math.radians(8))),
            "source in the mirror direction": lambda L, m=mirror: 0.05 + 40.0 * (L @ m > math.cos(math.radians(8))),
        }
        for name, env in lights.items():
            base = radiance(lb, rb, n, v, env)
            colour = radiance(lc, rb, n, v, env) / base - 1.0
            rough = radiance(lb, rc, n, v, env) / base - 1.0
            out[(side, name)] = (colour, rough)
            print("| %s (cos %.2f) | %.3f / %.3f, %+.0f %% | %.3f / %.3f, %+.1f %% | %s | %+.1f %% | %+.1f %% | %s |" % (
                side, float(v @ n), lb, lc, 100 * (lc / lb - 1), rb, rc, 100 * (rc / rb - 1), name,
                100 * colour, 100 * rough, "yes" if abs(rough) < abs(colour) else "NO"))
    return out


# ----------------------------------------------------------------- veneer
def veneer_parts(P):
    """Unit 05 back-wall veneer: 0.56 m pitch from x = 6.0, 8 mm joints, ids rising to the right."""
    x, z = P[:, 0], P[:, 2]
    k = np.floor((6.0 - x) / PITCH)
    ident = 40 - k
    rand = np.array([M.hash01("veneer", a) for a in ident])
    uv = np.stack([x, z], 1) + np.stack([[10 * M.hash01("vu", a), 10 * M.hash01("vv", a)] for a in ident])
    return {"05_element": ident, "05_rand": rand, "UVMap": uv}


def veneer_image(mat, frame, size=(128, 64), sub=4, centre=None):
    """Luminance of Base Color over a window of pixels around the veneer target."""
    u0, v0, _ = FR.project(frame, centre or VENEER)
    i0, j0 = int(u0 * WIDTH), int(v0 * HEIGHT)
    k = (np.arange(sub) + 0.5) / sub
    ii, jj, ki, kj = np.meshgrid(np.arange(i0 - size[0] // 2, i0 + size[0] // 2),
                                 np.arange(j0 - size[1] // 2, j0 + size[1] // 2), k, k, indexing="ij")
    eye, forward, d = FR.rays(frame, ((ii + ki) / WIDTH).ravel(), ((jj + kj) / HEIGHT).ravel())
    n = np.array([0.0, -1.0, 0.0])
    P = eye + d * (((np.asarray(VENEER) - eye) @ n) / (d @ n))[:, None]
    smp = E.Sample(P, n, -d, attrs=veneer_parts(P), camera=(eye, forward))
    lum = E.luminance(E.bsdf_values(mat, smp, ("Base Color",))["Base Color"])
    return lum.reshape(size[0], size[1], sub * sub).mean(-1), (i0 - size[0] // 2, j0 - size[1] // 2)


def footprint(frame, point=None, normal=(0.0, -1.0, 0.0)):
    """mm per pixel along screen x and y at a point of a plane."""
    point = np.asarray(point or VENEER, dtype=np.float64)
    u, v, _ = FR.project(frame, point)
    out = []
    for du, dv in ((1.0 / WIDTH, 0.0), (0.0, 1.0 / HEIGHT)):
        eye, _, d = FR.rays(frame, np.array([u, u + du]), np.array([v, v + dv]))
        n = np.asarray(normal)
        P = eye + d * (((point - eye) @ n) / (d @ n))[:, None]
        out.append(float(np.linalg.norm(P[1] - P[0]) * 1000))
    return out


def finest_pattern(mat, distance=None, step=0.00025, length=2.24, rows=6):
    """Wavelength (mm) above which 95 % of the across-fibre albedo variance lies, seen
    by a camera `distance` m in front of the wall (None: the film track at y = -1.86)."""
    xs = VENEER[0] - length / 2 + np.arange(int(length / step)) * step
    spectra = []
    for z in np.linspace(0.6, 1.6, rows):
        P = np.stack([xs, np.full_like(xs, VENEER[1]), np.full_like(xs, z)], 1)
        cam = None if distance is None else ((VENEER[0], VENEER[1] - distance, z), (0.0, 1.0, 0.0))
        smp = E.Sample(P, (0.0, -1.0, 0.0), attrs=veneer_parts(P), camera=cam)
        lum = E.luminance(E.bsdf_values(mat, smp, ("Base Color",))["Base Color"])
        spectra.append(np.abs(np.fft.rfft((lum - lum.mean()) * np.hanning(len(lum)))) ** 2)
    power = np.mean(spectra, 0)[1:]
    freq = np.fft.rfftfreq(len(xs), step)[1:]
    cum = np.cumsum(power) / power.sum()
    return 1000.0 / freq[np.searchsorted(cum, 0.95)]


def ripple_share(img):
    """Share of the image variance at horizontal frequencies >= 0.33 cycles/px."""
    a = img - img.mean()
    p = np.abs(np.fft.rfft(a * np.hanning(a.shape[0])[:, None], axis=0)) ** 2
    f = np.fft.rfftfreq(a.shape[0])
    return float(p[f >= 0.33].sum() / max(p[1:].sum(), 1e-20))


def tracked(mat, frames, grid_step=0.006, sub=4):
    """World patch on the wall resampled from each frame's pixels (bilinear)."""
    xs = np.arange(VENEER[0] - 0.3, VENEER[0] + 0.3, grid_step)
    zs = np.arange(VENEER[2] - 0.12, VENEER[2] + 0.12, grid_step)
    X, Z = np.meshgrid(xs, zs, indexing="ij")
    W = np.stack([X.ravel(), np.full(X.size, VENEER[1]), Z.ravel()], 1)
    out = []
    for f in frames:
        img, (ia, ja) = veneer_image(mat, f, size=(160, 80), sub=sub)
        uv = np.array([FR.project(f, w)[:2] for w in W])
        px, py = uv[:, 0] * WIDTH - 0.5 - ia, uv[:, 1] * HEIGHT - 0.5 - ja
        x0, y0 = np.floor(px).astype(int), np.floor(py).astype(int)
        fx, fy = px - x0, py - y0
        v = (img[x0, y0] * (1 - fx) * (1 - fy) + img[x0 + 1, y0] * fx * (1 - fy)
             + img[x0, y0 + 1] * (1 - fx) * fy + img[x0 + 1, y0 + 1] * fx * fy)
        out.append(v)
    return np.array(out)


def panel_table(mat, label, step=0.002):
    """Tone and fibre direction (structure tensor of the figure) of neighbouring panels."""
    print("\n### Neighbouring veneer panels, %s (%g mm grid over 0.50 x 1.2 m of each panel)" % (label, step * 1000))
    print("| panel id | parity | mean luminance | fibre direction from vertical, deg | anisotropy |")
    print("|---|---|---|---|---|")
    rows = []
    for k in range(4):
        x_hi = 6.0 - (8 + k) * PITCH
        xs = np.arange(x_hi - PITCH + 0.03, x_hi - 0.03, step)
        zs = np.arange(0.4, 1.6, step)
        X, Z = np.meshgrid(xs, zs, indexing="ij")
        P = np.stack([X.ravel(), np.full(X.size, VENEER[1]), Z.ravel()], 1)
        attrs = veneer_parts(P)
        lum = E.luminance(E.bsdf_values(mat, E.Sample(P, (0.0, -1.0, 0.0), attrs=attrs),
                                        ("Base Color",))["Base Color"]).reshape(X.shape)
        gx, gz = np.gradient(lum)
        jxx, jzz, jxz = (gx * gx).mean(), (gz * gz).mean(), (gx * gz).mean()
        # Dominant gradient direction; fibres run perpendicular to it.
        theta = 0.5 * math.atan2(2 * jxz, jxx - jzz)
        fibre = math.degrees(theta)
        lam = np.linalg.eigvalsh([[jxx, jxz], [jxz, jzz]])
        aniso = float((lam[1] - lam[0]) / max(lam[1] + lam[0], 1e-20))
        ident = int(attrs["05_element"][0])
        rows.append((ident, ident % 2, float(lum.mean()), fibre, aniso))
        print("| %d | %d | %.4f | %+.2f | %.2f |" % rows[-1])
    steps = [abs(a[3] - b[3]) for a, b in zip(rows, rows[1:])]
    tones = [abs(a[2] - b[2]) for a, b in zip(rows, rows[1:])]
    print("neighbours: fibre direction differs by %s deg; tone by %s" % (
        " / ".join("%.2f" % s for s in steps), " / ".join("%.4f" % t for t in tones)))
    return rows


def veneer_table(mats, label):
    mat = mats["oak"]
    fine = finest_pattern(mat)
    near = finest_pattern(mat, 1.5)
    print("\n### Veneer of the back wall in motion, %s (960x540, 4x4 rays per pixel, unlit albedo)" % label)
    print("finest pattern across the fibres (95 %% of the variance above it): %.1f mm from the film track, "
          "%.1f mm from a camera 1.5 m away (%s)" % (
              fine, near, "equal: the texture does not read the camera" if abs(fine - near) < 0.05
              else "different: the texture follows the camera"))
    print("| frame | mm per px x / y | finest pattern, px | ripple-band share | tracked change f to f+1 / f+2, "
          "share of the patch contrast | 8 px block std |")
    print("|---|---|---|---|---|---|")
    out = {"fine_mm": fine, "fine_near_mm": near}
    for f in SHOW:
        fx, fy = footprint(f)
        img, _ = veneer_image(mat, f)
        blocks = img[:128 // 8 * 8, :64 // 8 * 8].reshape(16, 8, 8, 8).mean(axis=(1, 3))
        trio = tracked(mat, [f, f + 1, f + 2])
        contrast = float(trio.mean(0).std())
        step1 = float(np.abs(trio[1] - trio[0]).mean()) / contrast
        step2 = float(np.abs(trio[2] - trio[0]).mean()) / contrast
        out[f] = (fx, fine / fx, ripple_share(img), step1, step2, float(blocks.std()))
        print("| %d | %.2f / %.2f | %.2f | %.3f | %.1f %% / %.1f %% | %.4f |" % (
            f, fx, fy, fine / fx, out[f][2], 100 * step1, 100 * step2, out[f][5]))
    seq = list(range(170, 177))
    fwd = tracked(mat, seq)
    bwd = tracked(mat, seq[::-1])[::-1]
    mean = fwd.mean(0)
    flicker = float(fwd.std(0).mean())
    jump = float(np.abs(np.diff(fwd, axis=0)).mean())
    print("tracked 0.6 x 0.24 m patch, frames 170..176: flicker (std over frames) %.4f, mean step %.4f, "
          "patch contrast %.4f, flicker / contrast %.1f %%; backward run differs by %.1e" % (
              flicker, jump, float(mean.std()), 100 * flicker / max(float(mean.std()), 1e-9),
              float(np.abs(fwd - bwd).max())))
    out["flicker"], out["contrast"], out["jump"] = flicker, float(mean.std()), jump
    blocks = []
    for centre in ((1.5, 5.6, 1.0), (2.6, 5.6, 1.4), (0.4, 5.6, 0.7), (3.7, 5.6, 1.2)):
        img, _ = veneer_image(mat, 173, size=(96, 48), centre=centre)
        blocks.append(float(img.reshape(12, 8, 6, 8).mean(axis=(1, 3)).std()))
    out["figure"] = float(np.mean(blocks))
    print("figure at 173, std of 8 px blocks in four 96x48 px windows: %s, mean %.4f" % (
        " / ".join("%.4f" % b for b in blocks), out["figure"]))
    out["panels"] = panel_table(mat, label)
    return out


def resolution_table():
    print("\n### Smallest pattern the frame can carry at 960x540 (projection only)")
    print("| frame | veneer mm/px (x) | 2 px / 3 px period, mm | island end face mm/px along y / z | "
          "island top mm/px along x / y |")
    print("|---|---|---|---|---|")
    for f in SHOW:
        vx, _ = footprint(f)
        e = footprint(f, (X1, Y0 + 0.65, TOP / 2), (1.0, 0.0, 0.0))
        t = footprint(f, (X1 - 0.3, Y0 + BEHIND, TOP), (0.0, 0.0, 1.0))
        print("| %d | %.2f | %.0f / %.0f | %.1f / %.1f | %.1f / %.1f |" % (f, vx, 2 * vx, 3 * vx, e[0], e[1], t[0], t[1]))


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--baseline", help="older materials.py to compare with")
    parser.add_argument("--only", choices=("edge", "gloss", "veneer"), help="run one part")
    args = parser.parse_args(argv)
    libraries = [("current", HERE / "materials.py")]
    if args.baseline:
        libraries.insert(0, ("baseline", Path(args.baseline)))
    print("camera source:", "core/extension.py" if FR.extension else "round-3 formula (older base)")
    if not args.only:
        resolution_table()
    for label, path in libraries:
        module, mats = M.load(path)
        print("\n## %s: %s, VERSION %s" % (label, path.name, getattr(module, "VERSION", "?")))
        if args.only in (None, "edge"):
            edge_table(mats, label)
            faces, veins, rows = end_face_screen(mats, label)
            print("end face at 173: %d face pixels, %d vein pixels (> 0.5), vein in %.0f %% of the face rows"
                  % (faces, veins, 100 * rows))
        if args.only in (None, "gloss"):
            gloss_table(mats, label)
        if args.only in (None, "veneer"):
            veneer_table(mats, label)


if __name__ == "__main__":
    main()
