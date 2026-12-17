"""Round 5 checks for unit 07: node emulation and the projection model, not a render.

    python units/07-materials/round5.py
    python units/07-materials/round5.py --baseline build/07-materials/materials_r4.py

Prints the tables quoted in NOTES.md (Round 5) for the current library and, with
--baseline, for an older materials.py under the same conditions:

1. leaves  - four unit-05 leaves around the veneer target: roughness and tone per
             leaf, the two-tile rhythm, reflected luminance under a light symmetric
             about the leaf mirror and under an oblique one (anisotropic GGX);
2. panels  - correlation of adjacent panels in panel coordinates (plain and
             mirrored): four stone columns of the back wall, four veneer leaves;
3. seams   - material values at shared world points of the island top and its
             waterfall end (two objects, own origins, rotation, unapplied scale),
             across their 2 mm joint and over the 4 mm edge round;
4. planes  - statistics over the vertices of three perpendicular planes through
             the island corner (top, end face, front);
5. rough   - roughness distribution of stone and veneer;
6. peaks   - peak luminance under three light elevations (15, 45, 75 degrees) per
             sample and per pixel (bump normals from the emulated height);
7. views   - frontal and grazing view at frames 144, 173, 208, 279 at 960x540;
8. motion  - a tracked stone and veneer patch over 170..176 forward, backward and
             with a repeated frame;
9. cost    - node count, texture evaluations per shading point and the CPU time
             of this numpy emulation per sample. This is a probe of the node
             function, not the time of the Cycles shader: Blender is not used.

Unit 05 layout used for its parts (round-4 branch of unit 05, read only): back-wall
stone 4 columns x 3 rows from x = -6 to -0.72 (1.32 x 1.02 m), veneer leaves 0.56 m
from x = 6.0 (edge_motion.PITCH). Light transport is a single directional light on
Lambert + GGX with Fresnel 0.04: an estimate, no AgX, no shadows, no Cycles.
"""
import argparse
import math
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import emulate as E  # noqa: E402
import edge_motion as EM  # noqa: E402
import frames as FR  # noqa: E402
import measure as M  # noqa: E402

WIDTH, HEIGHT = FR.WIDTH, FR.HEIGHT
STONE_COLUMNS = np.linspace(-6.0, -0.72, 5)        # unit 05: four 1.32 m columns behind the island
STONE_ROWS = np.linspace(0.02, 3.08, 4)            # three rows of 1.02 m
STONE_JOINT = 0.006
VENEER_LEAVES = [6.0 - (k + 1) * EM.PITCH for k in (11, 10, 9, 8)]   # left joints, x 0.40 .. 1.52
SHOW = (144, 173, 208, 279)
LIGHTS = (15.0, 45.0, 75.0)                        # light elevation above the surface, degrees


# --------------------------------------------------------------- unit 05 parts
def leaf_attrs(P, frame=False):
    """Unit 05 veneer attributes; with frame=True also the proposed 07_leaf frame."""
    attrs = EM.veneer_parts(P)
    if frame:
        k = np.floor((6.0 - P[:, 0]) / EM.PITCH)
        left = 6.0 - (k + 1) * EM.PITCH
        attrs["07_leaf"] = np.stack([P[:, 0] - left, P[:, 2], np.full(len(P), EM.PITCH)], 1)
    return attrs


def set_filter(mat, value):
    """Set the "filter: m per pixel" node of a hero material; returns the old value."""
    for node in mat.node_tree.nodes:
        if node.label == "filter: m per pixel":
            old = node.outputs[0].default_value
            node.outputs[0].default_value = value
            return old
    return None


# ------------------------------------------------------------------ shading
def principled_inputs(mat, smp):
    """Base Color, Roughness, Anisotropic and Tangent of the main BSDF (defaults if absent)."""
    tree = mat.node_tree
    bsdf = tree.nodes.get("07_bsdf")
    ev = E.Evaluator(tree, smp)
    out = {"base": ev.inp(bsdf, "Base Color"), "rough": ev.inp(bsdf, "Roughness"),
           "aniso": np.zeros(smp.n), "tangent": None}
    if bsdf.inputs["Anisotropic"].links or bsdf.inputs["Anisotropic"].default_value:
        out["aniso"] = ev.inp(bsdf, "Anisotropic")
        if bsdf.inputs["Tangent"].links:
            out["tangent"] = ev.inp(bsdf, "Tangent")
    return out


def bump_normals(mat, smp, u_axis, v_axis, step=0.0001):
    """Cycles bump on a plane: N' = normalize(N - distance * grad h), blended by strength."""
    bumps = [n for n in mat.node_tree.nodes if n.bl_idname == "ShaderNodeBump"]
    n = smp.Ng
    if not bumps:
        return n
    node = bumps[0]
    distance, strength = node.inputs["Distance"].default_value, node.inputs["Strength"].default_value
    u, v = np.asarray(u_axis, float), np.asarray(v_axis, float)

    def height(offset):
        s2 = E.Sample(smp.P + offset, smp.Ng, smp.I, attrs=smp.attrs, camera=(smp.eye[0], smp.forward[0]))
        return E.Evaluator(mat.node_tree, s2).inp(node, "Height")

    gu = (height(step * u) - height(-step * u)) / (2 * step)
    gv = (height(step * v) - height(-step * v)) / (2 * step)
    bent = n - distance * (gu[:, None] * u + gv[:, None] * v)
    bent /= np.linalg.norm(bent, axis=1, keepdims=True)
    mixed = strength * bent + (1.0 - strength) * n
    return mixed / np.linalg.norm(mixed, axis=1, keepdims=True)


def radiance(inputs, n, view, light):
    """Lambert + anisotropic GGX (Smith, Fresnel-Schlick F0 0.04) for unit irradiance from
    `light`: Cycles Principled convention, alpha = r^2, aspect = sqrt(1 - 0.9 a),
    alpha_x = alpha / aspect along the tangent, alpha_y = alpha * aspect."""
    v = view / np.linalg.norm(view, axis=-1, keepdims=True)
    l = light / np.linalg.norm(light, axis=-1, keepdims=True)
    nl, nv = np.clip((n * l).sum(1), 0.0, 1.0), np.clip((n * v).sum(1), 1e-4, 1.0)
    h = v + l
    h /= np.linalg.norm(h, axis=1, keepdims=True)
    alpha = np.maximum(inputs["rough"] ** 2, 1e-4)
    aspect = np.sqrt(1.0 - 0.9 * np.clip(inputs["aniso"], 0.0, 1.0))
    ax, ay = alpha / aspect, alpha * aspect
    t = inputs["tangent"]
    if t is None:
        t = np.cross(n, np.array([0.0, 0.0, 1.0]))
        t[np.linalg.norm(t, axis=1) < 1e-6] = (1.0, 0.0, 0.0)
    t = t - (t * n).sum(1, keepdims=True) * n
    t /= np.maximum(np.linalg.norm(t, axis=1, keepdims=True), 1e-12)
    b = np.cross(n, t)
    hx, hy, hz = (h * t).sum(1), (h * b).sum(1), (h * n).sum(1)
    D = 1.0 / (math.pi * ax * ay * ((hx / ax) ** 2 + (hy / ay) ** 2 + hz ** 2) ** 2)

    def lam(w):
        wx, wy, wz = (w * t).sum(1), (w * b).sum(1), np.clip((w * n).sum(1), 1e-4, 1.0)
        return 0.5 * (-1.0 + np.sqrt(1.0 + ((ax * wx) ** 2 + (ay * wy) ** 2) / wz ** 2))

    G = 1.0 / (1.0 + lam(v) + lam(l))
    F = 0.04 + 0.96 * (1.0 - np.clip((v * h).sum(1), 0.0, 1.0)) ** 5
    spec = D * G * F / (4.0 * nv * np.maximum(nl, 1e-4))
    diffuse = E.luminance(inputs["base"]) / math.pi * (1.0 - F)
    return (spec + diffuse) * nl


# ---------------------------------------------------------------- 1. leaves
def leaves_table(mat, label, frame=False):
    """Per-leaf roughness and tone, and the reflected luminance of four leaves under a
    light symmetric about the leaf mirror and under an oblique one."""
    rows = []
    view = np.array([0.0, -1.0, 0.0])                       # straight in front of the wall
    lights = {"symmetric (from above, in front)": np.array([0.0, -0.6, 0.8]),
              "oblique (from the left, 60 deg)": np.array([-0.85, -0.45, 0.28])}
    for left in VENEER_LEAVES:
        xs = np.arange(left + 0.03, left + EM.PITCH - 0.03, 0.004)
        zs = np.arange(0.5, 1.9, 0.004)
        X, Z = np.meshgrid(xs, zs)
        P = np.stack([X.ravel(), np.full(X.size, 5.6), Z.ravel()], 1)
        smp = E.Sample(P, (0.0, -1.0, 0.0), attrs=leaf_attrs(P, frame))
        inp = principled_inputs(mat, smp)
        out = {"id": int(smp.attrs["05_element"][0]), "rough": float(inp["rough"].mean()),
               "tone": float(E.luminance(inp["base"]).mean())}
        for name, light in lights.items():
            n = np.tile([0.0, -1.0, 0.0], (smp.n, 1))
            out[name] = float(radiance(inp, n, np.tile(view, (smp.n, 1)), np.tile(light, (smp.n, 1))).mean())
        rows.append(out)
    names = list(lights)
    print("\n### Four unit-05 leaves, %s%s (left to right, 4 mm grid, view straight in front)"
          % (label, ", with the 07_leaf frame" if frame else ""))
    print("| leaf id | mean roughness | mean albedo luminance | " + " | ".join(names) + " |")
    print("|---|---|---|" + "---|" * len(names))
    for r in rows:
        print("| %d | %.4f | %.4f | %s |" % (r["id"], r["rough"], r["tone"],
                                             " | ".join("%.4f" % r[n] for n in names)))
    summary = {"rough_step": max(r["rough"] for r in rows) - min(r["rough"] for r in rows)}
    for key in ["tone"] + names:
        vals = np.array([r[key] for r in rows])
        summary[key] = float(np.max(np.abs(np.diff(vals))) / vals.mean())
        # two-tile rhythm: the period-2 component of the four leaves against their mean
        summary[key + " period 2"] = float(abs(vals[0::2].mean() - vals[1::2].mean()) / vals.mean())
    print("largest neighbour difference: roughness %.4f; tone %.1f %%; %s" % (
        summary["rough_step"], 100 * summary["tone"],
        "; ".join("%s %.1f %%" % (n, 100 * summary[n]) for n in names)))
    print("two-tile rhythm (|even - odd| / mean): tone %.1f %%; %s" % (
        100 * summary["tone period 2"], "; ".join("%s %.1f %%" % (n, 100 * summary[n + " period 2"]) for n in names)))
    summary["rows"] = rows
    return summary


# ---------------------------------------------------------------- 2. panels
def _corr(a, b):
    a, b = a.ravel() - a.mean(), b.ravel() - b.mean()
    return float((a * b).sum() / max(np.sqrt((a * a).sum() * (b * b).sum()), 1e-20))


def stone_panels(mat, step=0.01, row=1):
    out = []
    z0, z1 = STONE_ROWS[row], STONE_ROWS[row + 1]
    for a, b in zip(STONE_COLUMNS, STONE_COLUMNS[1:]):
        xs = np.arange(a + STONE_JOINT, b - STONE_JOINT, step)
        zs = np.arange(z0 + STONE_JOINT, z1 - STONE_JOINT, step)
        X, Z = np.meshgrid(xs, zs)
        P = np.stack([X.ravel(), np.full(X.size, 5.6), Z.ravel()], 1)
        lum = E.luminance(E.bsdf_values(mat, E.Sample(P, (0.0, -1.0, 0.0)), ("Base Color",))["Base Color"])
        out.append(lum.reshape(X.shape))
    n = min(p.shape[1] for p in out)
    return [p[:, :n] for p in out]


def veneer_panels(mat, frame=False, step=0.004):
    out = []
    for left in VENEER_LEAVES:
        xs = np.arange(left + 0.01, left + EM.PITCH - 0.01, step)
        zs = np.arange(0.5, 1.9, step)
        X, Z = np.meshgrid(xs, zs)
        P = np.stack([X.ravel(), np.full(X.size, 5.6), Z.ravel()], 1)
        smp = E.Sample(P, (0.0, -1.0, 0.0), attrs=leaf_attrs(P, frame))
        out.append(E.luminance(E.bsdf_values(mat, smp, ("Base Color",))["Base Color"]).reshape(X.shape))
    n = min(p.shape[1] for p in out)
    return [p[:, :n] for p in out]


def panels_table(mats, label):
    print("\n### Adjacent panels in panel coordinates, %s (albedo luminance)" % label)
    print("| surface | pair 1-2 plain / mirrored | pair 2-3 | pair 3-4 |")
    print("|---|---|---|---|")
    out = {}
    cases = [("stone, back wall columns (1.32 m), middle row", stone_panels(mats["stone"])),
             ("veneer leaves of unit 05", veneer_panels(mats["oak"])),
             ("veneer leaves with the 07_leaf frame", veneer_panels(mats["oak"], frame=True))]
    for name, panels in cases:
        pairs = [(_corr(a, b), _corr(a, b[:, ::-1])) for a, b in zip(panels, panels[1:])]
        out[name] = pairs
        print("| %s | %s |" % (name, " | ".join("%+.3f / %+.3f" % p for p in pairs)))
    return out


def joint_flow(mat, step=0.002):
    """Each vertical stone joint (6 mm between slab faces): mean luminance change across
    it against the same 6 mm offset inside a slab, 0.3 m to the left. One volume gives a
    ratio near 1; a pattern that restarts at the joint gives much more."""
    zs = np.arange(0.05, 3.05, step)
    rows = []

    def lum(x):
        P = np.stack([np.full_like(zs, x), np.full_like(zs, 5.6), zs], 1)
        return E.luminance(E.bsdf_values(mat, E.Sample(P, (0.0, -1.0, 0.0)), ("Base Color",))["Base Color"])

    for x in STONE_COLUMNS[1:-1]:
        across = float(np.abs(lum(x - 0.5 * STONE_JOINT) - lum(x + 0.5 * STONE_JOINT)).mean())
        inside = float(np.abs(lum(x - 0.3) - lum(x - 0.3 + STONE_JOINT)).mean())
        rows.append(across / max(inside, 1e-12))
    return rows


# ----------------------------------------------------------------- 3. seams
def _object_points(local, origin, rotation, scale):
    """World points of object-local vertices for an object with location, Euler XYZ
    rotation and unapplied scale (what Cycles' Geometry > Position returns)."""
    R = E._euler(rotation)
    return (np.asarray(local) * np.asarray(scale)) @ R.T + np.asarray(origin)


def seams_table(mats, label):
    """Island top and waterfall end of unit 06 as two objects: own origins (bottom
    centre of their bounds), then the end panel also rotated by 90 deg about Z with an
    unapplied scale (vertices compensated, same world shape). Values compared at the
    same world points, across the 2 mm joint and over the 4 mm round."""
    mat = mats["stone"]
    x1, top, y0, y1 = EM.X1, EM.TOP, EM.Y0, EM.Y1
    ys = np.linspace(y0 + 0.02, y1 - 0.02, 1301)
    shared = np.stack([np.full_like(ys, x1 - 0.03), ys, np.full_like(ys, top)], 1)   # on both top faces' plane
    cases = {
        "top slab, origin at its bottom centre": ((-2.2, 3.65, 0.86), (0, 0, 0), (1, 1, 1), (0, 0, 1)),
        "end panel, own origin": ((-0.93, 3.65, 0.0), (0, 0, 0), (1, 1, 1), (0, 0, 1)),
        "end panel, rotated 90 deg, scale (1, 2, 1) unapplied": ((-0.93, 3.65, 0.0), (0, 0, math.pi / 2),
                                                                  (1, 2, 1), (0, 0, 1)),
    }
    values = {}
    for name, (origin, rotation, scale, normal) in cases.items():
        R = E._euler(rotation)
        local = ((shared - np.asarray(origin)) @ R) / np.asarray(scale)           # vertices of that object
        world = _object_points(local, origin, rotation, scale)
        smp = E.Sample(world, normal)
        vals = E.bsdf_values(mat, smp)
        values[name] = (E.luminance(vals["Base Color"]), vals["Roughness"], E.height_values(mat, smp))
        # object-space reading (Texture Coordinate > Object) for comparison only
        obj = E.Sample(local, normal)
        values[name + " | object space"] = (E.luminance(E.bsdf_values(mat, obj)["Base Color"]),)
    ref = values["top slab, origin at its bottom centre"]
    print("\n### Shared world points of two objects, %s (island top / waterfall end, %d points along y)"
          % (label, len(ys)))
    print("| object | max abs diff in Base Color luminance | in roughness | in bump height | "
          "same points read in object space |")
    print("|---|---|---|---|---|")
    out = {}
    for name in cases:
        lum, rough, height = values[name]
        objspace = values[name + " | object space"][0]
        d = (float(np.abs(lum - ref[0]).max()), float(np.abs(rough - ref[1]).max()),
             float(np.abs(height - ref[2]).max()) if height is not None else 0.0)
        o = float(np.abs(objspace - values["top slab, origin at its bottom centre | object space"][0]).max())
        out[name] = d + (o,)
        print("| %s | %.2e | %.2e | %.2e | %.3f |" % ((name,) + d + (o,)))
    # across the 2 mm joint between the top slab end (x1 - 0.062) and the end panel (x1 - 0.06)
    a = np.stack([np.full_like(ys, x1 - 0.062), ys, np.full_like(ys, top - 0.03)], 1)
    b = a + (0.002, 0.0, 0.0)
    la = E.luminance(E.bsdf_values(mat, E.Sample(a, (1, 0, 0)))["Base Color"])
    lb = E.luminance(E.bsdf_values(mat, E.Sample(b, (-1, 0, 0)))["Base Color"])
    mean = float(la.mean())
    out["joint"] = float(np.abs(la - lb).max() / mean), float(np.abs(la - lb).mean() / mean)
    # the same 2 mm within one face (along y on the slab end): the volume's own change
    c = a + (0.0, 0.002, 0.0)
    lc = E.luminance(E.bsdf_values(mat, E.Sample(c, (1, 0, 0)))["Base Color"])
    out["within"] = float(np.abs(la - lc).mean() / mean)
    # over the 4 mm round: the largest step between neighbours at 0.2 mm and at 0.1 mm
    # spacing. A smooth function halves its step when the spacing halves (ratio 0.5); a
    # restart of the pattern keeps it (ratio 1).
    worst = []
    for y in np.linspace(y0 + 0.1, y1 - 0.1, 40):
        steps = []
        for count in (32, 63):
            phis = np.linspace(0.0, math.pi / 2, count)
            P = np.stack([x1 - EM.EDGE_R + EM.EDGE_R * np.sin(phis), np.full_like(phis, y),
                          top - EM.EDGE_R + EM.EDGE_R * np.cos(phis)], 1)
            n = np.stack([np.sin(phis), np.zeros_like(phis), np.cos(phis)], 1)
            lum = E.luminance(E.bsdf_values(mat, E.Sample(P, n))["Base Color"])
            steps.append(float(np.abs(np.diff(lum)).max()))
        if steps[0] > 1e-4:
            worst.append(steps[1] / steps[0])
    out["round"] = max(worst) if worst else 0.5
    print("across the 2 mm joint (same y, z): luminance differs by %.2f %% max, %.2f %% mean; the same 2 mm "
          "inside one face: %.2f %% mean. Over the 4 mm round, halving the spacing scales the largest step by "
          "%.2f at most (0.5 smooth, 1 a restart)" % (100 * out["joint"][0], 100 * out["joint"][1],
                                                         100 * out["within"], out["round"]))
    return out


# ----------------------------------------------------------------- 4. planes
PLANES = {  # three perpendicular planes through the island corner (x1, y0, top)
    "top (z = 0.92)": ((-1.9, 3.0, 0.92), (1, 0, 0), (0, 1, 0), (0, 0, 1)),
    "end face (x = -0.9)": ((-0.9, 3.0, -0.08), (0, 1, 0), (0, 0, 1), (1, 0, 0)),
    "front (y = 3.0)": ((-1.9, 3.0, -0.08), (1, 0, 0), (0, 0, 1), (0, -1, 0)),
}


def planes_table(mats, label, step=0.005, size=1.0):
    mat = mats["stone"]
    labels = {n.label for n in mat.node_tree.nodes}
    fams = [f for f in ("main vein", "secondary vein", "hairline", "island vein", "vein", "broad layer",
                        "sharp vein") if f in labels]
    print("\n### Vertices of three perpendicular planes through the island corner, %s (%g mm grid, %g x %g m)"
          % (label, step * 1000, size, size))
    print("| plane | luminance mean / std / p1 / p99 | roughness p1 / p50 / p99 | vein area share | "
          "bedding direction on the plane, deg | coherence |")
    print("|---|---|---|---|---|---|")
    res = int(size / step)
    out = {}
    for name, (origin, u, v, n) in PLANES.items():
        smp, _ = E.plane(origin, u, v, (size, size), (res, res), n)
        vals = E.bsdf_values(mat, smp)
        lum = E.luminance(vals["Base Color"])
        rough = vals["Roughness"]
        shares = {f: float((E.labelled(mat, smp, f) > 0.5).mean()) for f in fams}
        img = lum.reshape(res, res)
        gy, gx = np.gradient(img)
        jxx, jyy, jxy = (gx * gx).mean(), (gy * gy).mean(), (gx * gy).mean()
        lam = np.linalg.eigvalsh([[jxx, jxy], [jxy, jyy]])
        coherence = float((lam[1] - lam[0]) / max(lam[1] + lam[0], 1e-20))
        streaks = math.degrees(0.5 * math.atan2(2 * jxy, jxx - jyy)) + 90.0
        out[name] = {"lum": (float(lum.mean()), float(lum.std()), *np.percentile(lum, [1, 99])),
                     "rough": tuple(np.percentile(rough, [1, 50, 99])), "shares": shares,
                     "streaks": streaks, "coherence": coherence}
        print("| %s | %.3f / %.3f / %.3f / %.3f | %.3f / %.3f / %.3f | %s | %+.0f | %.2f |" % (
            name, *out[name]["lum"], *out[name]["rough"],
            ", ".join("%s %.2f %%" % (k, 100 * v) for k, v in shares.items()), streaks, coherence))
    # the three shared edges: values at coincident vertices from the two planes
    t = np.linspace(0.0, 1.0, 801)
    edges = {"top / end": np.stack([np.full_like(t, -0.9), 3.0 + t, np.full_like(t, 0.92)], 1),
             "top / front": np.stack([-1.9 + t, np.full_like(t, 3.0), np.full_like(t, 0.92)], 1),
             "end / front": np.stack([np.full_like(t, -0.9), np.full_like(t, 3.0), -0.08 + t], 1)}
    normals = {"top": (0, 0, 1), "end": (1, 0, 0), "front": (0, -1, 0)}
    diffs = {}
    for name, P in edges.items():
        a, b = name.split(" / ")
        la = E.bsdf_values(mat, E.Sample(P, normals[a]))
        lb = E.bsdf_values(mat, E.Sample(P, normals[b]))
        diffs[name] = max(float(np.abs(la["Base Color"] - lb["Base Color"]).max()),
                          float(np.abs(la["Roughness"] - lb["Roughness"]).max()))
    print("shared edges, largest difference of Base Color or roughness at the same vertex: %s" % (
        ", ".join("%s %.1e" % kv for kv in diffs.items())))
    out["edges"] = diffs
    return out


# ------------------------------------------------------------------ 5. rough
def rough_table(mats, label):
    print("\n### Roughness distribution, %s (0.6 x 0.6 m, 2 mm grid; veneer with unit-05 leaves)" % label)
    print("| surface | p1 | p10 | p50 | p90 | p99 | std | anisotropic |")
    print("|---|---|---|---|---|---|---|---|")
    out = {}
    cases = [("stone, back wall", "stone", (-3.0, 5.6, 0.8), (1, 0, 0), (0, 0, 1), (0, -1, 0), None),
             ("stone, island top", "stone", (-2.0, 3.3, 0.92), (1, 0, 0), (0, 1, 0), (0, 0, 1), None),
             ("veneer, back wall", "oak", (1.2, 5.6, 0.8), (1, 0, 0), (0, 0, 1), (0, -1, 0), leaf_attrs),
             ("oak, flat top", "oak", (0.9, 1.7, 0.40), (1, 0, 0), (0, 1, 0), (0, 0, 1), None)]
    for name, key, origin, u, v, n, maker in cases:
        smp, _ = E.plane(origin, u, v, (0.6, 0.6), (300, 300), n)
        if maker:
            smp.attrs = {k: np.asarray(val, float) for k, val in maker(smp.P).items()}
        inp = principled_inputs(mats[key], smp)
        r = inp["rough"]
        q = np.percentile(r, [1, 10, 50, 90, 99])
        out[name] = tuple(q) + (float(r.std()), float(np.mean(inp["aniso"])))
        print("| %s | %s | %.4f | %.2f |" % (name, " | ".join("%.3f" % x for x in q), r.std(), np.mean(inp["aniso"])))
    return out


# ----------------------------------------------------------------- 6. peaks
def peaks_table(mats, label, sub=4, px=0.006, size=48):
    """A 48 x 48 px patch (6 mm pixels, 4 x 4 samples each) of stone and veneer, view from
    the frame-173 camera, one directional light at 15/45/75 degrees elevation in the
    mirror azimuth of the view (worst case for a glint)."""
    print("\n### Peak luminance under three light elevations, %s (mirror azimuth, %d x %d px of %g mm, "
          "%d x %d samples per pixel)" % (label, size, size, px * 1000, sub, sub))
    print("| surface | light | per-pixel mean | per-pixel p99.9 / mean | per-sample max / per-pixel p99.9 |")
    print("|---|---|---|---|---|")
    out = {}
    eye = FR.camera(173)[0]
    cases = [("stone, island top", "stone", (-1.6, 3.4, 0.92), (1, 0, 0), (0, 1, 0), (0, 0, 1), None),
             ("stone, back wall", "stone", (-3.0, 5.6, 1.0), (1, 0, 0), (0, 0, 1), (0, -1, 0), None),
             ("veneer, back wall", "oak", (1.5, 5.6, 1.0), (1, 0, 0), (0, 0, 1), (0, -1, 0), leaf_attrs)]
    for name, key, centre, u, v, n, maker in cases:
        u_, v_, n_ = (np.asarray(a, float) for a in (u, v, n))
        k = (np.arange(size * sub) + 0.5) / sub * px - size * px / 2
        A, B = np.meshgrid(k, k, indexing="ij")
        P = np.asarray(centre) + A.reshape(-1, 1) * u_ + B.reshape(-1, 1) * v_
        view = eye - P
        smp = E.Sample(P, n_, view / np.linalg.norm(view, axis=1, keepdims=True),
                       attrs=maker(P) if maker else None, camera=(eye, (0.0, 1.0, 0.0)))
        inp = principled_inputs(mats[key], smp)
        normals = bump_normals(mats[key], smp, u_, v_)
        vc = view.mean(0) / np.linalg.norm(view.mean(0))
        mirror = 2 * (vc @ n_) * n_ - vc
        azim = mirror - (mirror @ n_) * n_
        azim /= np.linalg.norm(azim)
        for deg in LIGHTS:
            el = math.radians(deg)
            light = math.cos(el) * azim + math.sin(el) * n_
            L = radiance(inp, normals, view, np.tile(light, (smp.n, 1)))
            pix = L.reshape(size, sub, size, sub).mean(axis=(1, 3))
            p999 = float(np.percentile(pix, 99.9))
            out[(name, deg)] = (float(pix.mean()), p999 / pix.mean(), float(L.max()) / p999)
            print("| %s | %g deg | %.4f | %.2f | %.2f |" % ((name, deg) + out[(name, deg)]))
    return out


# ------------------------------------------------------------------ 7. views
VIEW_PROBES = [  # label, material, point, normal, attribute maker, window (px)
    ("stone back wall (frontal)", "stone", (-2.6, 5.6, 1.3), (0, -1, 0), None, (48, 48)),
    ("stone island top, island vein (grazing)", "stone", (-1.3, 3.65, 0.92), (0, 0, 1), None, (96, 16)),
    ("stone island top, far end (grazing)", "stone", (-3.1, 3.65, 0.92), (0, 0, 1), None, (48, 16)),
    ("stone island end face", "stone", (-0.9, 3.65, 0.46), (1, 0, 0), None, (32, 32)),
    ("veneer back wall (frontal)", "oak", (1.5, 5.6, 1.0), (0, -1, 0), leaf_attrs, (48, 48)),
    ("veneer right wall (grazing)", "oak", (6.0, 3.6, 1.2), (-1, 0, 0), None, (32, 32)),
]


def view_window(mat, frame, point, normal, maker, size=(48, 48), sub=3):
    """Pixels of a plane around `point`: albedo luminance per pixel and per sample."""
    u0, v0, depth = FR.project(frame, point)
    if not (0.03 < u0 < 0.97 and 0.03 < v0 < 0.97) or depth <= 0:
        return None
    i0, j0 = int(u0 * WIDTH), int(v0 * HEIGHT)
    k = (np.arange(sub) + 0.5) / sub
    ii, jj, ki, kj = np.meshgrid(np.arange(i0 - size[0] // 2, i0 + size[0] // 2),
                                 np.arange(j0 - size[1] // 2, j0 + size[1] // 2), k, k, indexing="ij")
    eye, forward, d = FR.rays(frame, ((ii + ki) / WIDTH).ravel(), ((jj + kj) / HEIGHT).ravel())
    n = np.asarray(normal, dtype=np.float64)
    if d[0] @ n >= 0:
        return None                                  # the face looks away from this camera
    t = ((np.asarray(point) - eye) @ n) / (d @ n)
    P = eye + d * t[:, None]
    smp = E.Sample(P, n, -d, attrs=maker(P) if maker else None, camera=(eye, forward))
    lum = E.luminance(E.bsdf_values(mat, smp, ("Base Color",))["Base Color"]).reshape(size[0], size[1], sub * sub)
    cos = float(abs((-d.mean(0)) @ n))
    return lum, cos


def views_table(mats, label):
    print("\n### Frontal and grazing views at 960x540, %s (48 x 48 px, 3 x 3 rays per pixel, albedo)" % label)
    print("| frame | probe | cos view | mm per px x / y | mean | 8 px block std | ripple share | spread inside px |")
    print("|---|---|---|---|---|---|---|---|")
    out = {}
    for frame in SHOW:
        for name, key, point, normal, maker, size in VIEW_PROBES:
            win = view_window(mats[key], frame, point, normal, maker, size=size)
            if win is None:
                print("| %d | %s | not seen | | | | | |" % (frame, name))
                continue
            lum, cos = win
            pix = lum.mean(-1)
            fx, fy = EM.footprint(frame, point, normal)
            bx, by = max(1, size[0] // 8), max(1, size[1] // 8)
            blocks = pix[:bx * 8, :by * 8].reshape(bx, 8, by, 8).mean(axis=(1, 3))
            a = pix - pix.mean()
            spec = np.abs(np.fft.fft2(a * np.outer(np.hanning(size[0]), np.hanning(size[1])))) ** 2
            rad = np.sqrt(np.fft.fftfreq(size[0])[:, None] ** 2 + np.fft.fftfreq(size[1])[None, :] ** 2)
            ripple = float(spec[rad >= 0.33].sum() / max(spec.sum() - spec[0, 0], 1e-20))
            spread = float(lum.std(-1).mean())
            out[(frame, name)] = (cos, fx, fy, float(pix.mean()), float(blocks.std()), ripple, spread)
            print("| %d | %s | %.2f | %.1f / %.1f | %.3f | %.4f | %.3f | %.4f |" % ((frame, name) + out[(frame, name)]))
    return out


# ----------------------------------------------------------------- 8. motion
def tracked_patch(mat, frames, point, normal, maker, step=0.006, extent=(0.36, 0.24), sub=3, size=(96, 96)):
    """A world patch resampled from each frame's pixels: change from frame to frame is
    flicker (the texture itself is fixed in the world)."""
    n = np.asarray(normal, float)
    u = np.cross((0.0, 0.0, 1.0), n) if abs(n[2]) < 0.9 else np.array([1.0, 0.0, 0.0])
    u /= np.linalg.norm(u)
    v = np.cross(n, u)
    a = np.arange(-extent[0] / 2, extent[0] / 2, step)
    b = np.arange(-extent[1] / 2, extent[1] / 2, step)
    A, B = np.meshgrid(a, b, indexing="ij")
    W = np.asarray(point) + A.reshape(-1, 1) * u + B.reshape(-1, 1) * v
    out = []
    for f in frames:
        lum, _ = view_window(mat, f, point, normal, maker, size=size, sub=sub)
        img = lum.mean(-1)
        u0, v0, _ = FR.project(f, point)
        ia, ja = int(u0 * WIDTH) - size[0] // 2, int(v0 * HEIGHT) - size[1] // 2
        uv = np.array([FR.project(f, w)[:2] for w in W])
        px, py = uv[:, 0] * WIDTH - 0.5 - ia, uv[:, 1] * HEIGHT - 0.5 - ja
        x0, y0 = np.floor(px).astype(int), np.floor(py).astype(int)
        fx, fy = px - x0, py - y0
        out.append(img[x0, y0] * (1 - fx) * (1 - fy) + img[x0 + 1, y0] * fx * (1 - fy)
                   + img[x0, y0 + 1] * (1 - fx) * fy + img[x0 + 1, y0 + 1] * fx * fy)
    return np.array(out)


def motion_table(mats, label):
    print("\n### Motion over 170..176, %s (tracked world patch, 3 x 3 rays per pixel)" % label)
    print("| patch | flicker, absolute / share of the patch contrast | backward run, max diff | "
          "frame 173 twice, max diff |")
    print("|---|---|---|---|")
    out = {}
    seq = list(range(170, 177))
    patches = [(VIEW_PROBES[0], (0.36, 0.24), (96, 96)), (VIEW_PROBES[1], (0.30, 0.6), (128, 32)),
               (VIEW_PROBES[4], (0.36, 0.24), (96, 96))]
    for (name, key, point, normal, maker, _), extent, size in patches:
        fwd = tracked_patch(mats[key], seq, point, normal, maker, extent=extent, size=size)
        bwd = tracked_patch(mats[key], seq[::-1], point, normal, maker, extent=extent, size=size)[::-1]
        again = tracked_patch(mats[key], [173, 173], point, normal, maker, extent=extent, size=size)
        flicker = float(fwd.std(0).mean())
        ratio = flicker / max(float(fwd.mean(0).std()), 1e-12)
        out[name] = (ratio, float(np.abs(fwd - bwd).max()), float(np.abs(again[0] - again[1]).max()), flicker)
        print("| %s | %.4f / %.1f %% | %.1e | %.1e |" % (name, flicker, 100 * ratio, out[name][1], out[name][2]))
    return out


# ------------------------------------------------------------------- 9. cost
def texture_evaluations(mat):
    """Noise octaves (x3 for a Color output), Voronoi cells and white-noise hashes per
    shading point: a proxy for the SVM cost of the texture nodes."""
    total = 0.0
    filt = next((n.outputs[0].default_value for n in mat.node_tree.nodes if n.label == "filter: m per pixel"), None)
    for node in mat.node_tree.nodes:
        if node.bl_idname == "ShaderNodeTexNoise":
            det = node.inputs["Detail"]
            if det.links:                                   # octave count from the filter (figure_noise)
                smp = E.Sample(np.zeros((1, 3)), (0.0, 0.0, 1.0))
                d = float(E.Evaluator(mat.node_tree, smp).inp(node, "Detail")[0])
            else:
                d = det.default_value
            octaves = math.ceil(d) + 1
            total += octaves * (3 if node.outputs["Color"].links else 1)
            if node.inputs["Distortion"].default_value:
                total += 3
        elif node.bl_idname == "ShaderNodeTexVoronoi":
            total += 3 if node.voronoi_dimensions == "1D" else 27
        elif node.bl_idname == "ShaderNodeTexWhiteNoise":
            total += 1
    return total, filt


def cost_table(libraries):
    print("\n### Cost: nodes, texture evaluations per shading point, CPU probe (numpy) per sample")
    print("| library | material | nodes | links | texture evaluations | numpy emulation, us per sample |")
    print("|---|---|---|---|---|---|")
    out = {}
    rng = np.random.default_rng(5)
    P = np.stack([rng.uniform(-6, -0.72, 20000), np.full(20000, 5.6), rng.uniform(0.0, 3.0, 20000)], 1)
    Pv = np.stack([rng.uniform(0.4, 6.0, 20000), np.full(20000, 5.6), rng.uniform(0.0, 3.0, 20000)], 1)
    for label, mats in libraries:
        for key, pts, maker in (("stone", P, None), ("oak", Pv, leaf_attrs)):
            mat = mats[key]
            smp = E.Sample(pts, (0.0, -1.0, 0.0), attrs=maker(pts) if maker else None)
            E.bsdf_values(mat, smp)                       # warm up
            t0 = time.perf_counter()
            for _ in range(3):
                E.bsdf_values(mat, smp)
            us = (time.perf_counter() - t0) / 3 / len(pts) * 1e6
            evals, _ = texture_evaluations(mat)
            out[(label, key)] = (len(mat.node_tree.nodes), len(mat.node_tree.links), evals, us)
            print("| %s | %s | %d | %d | %.0f | %.2f |" % ((label, key) + out[(label, key)]))
    return out


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--baseline", help="older materials.py to compare with")
    parser.add_argument("--only", nargs="*", choices=("leaves", "panels", "seams", "planes", "rough", "peaks",
                                                      "views", "motion", "cost"))
    args = parser.parse_args(argv)
    libraries = [("current", HERE / "materials.py")]
    if args.baseline:
        libraries.insert(0, ("baseline", Path(args.baseline)))
    loaded = []
    for label, path in libraries:
        module, mats = M.load(path)
        label = "%s (VERSION %s)" % (label, getattr(module, "VERSION", "?"))
        loaded.append((label, mats))
    want = set(args.only or ("leaves", "panels", "seams", "planes", "rough", "peaks", "views", "motion", "cost"))
    for label, mats in loaded:
        print("\n## %s" % label)
        if "leaves" in want:
            leaves_table(mats["oak"], label)
            leaves_table(mats["oak"], label, frame=True)
        if "panels" in want:
            panels_table(mats, label)
            print("vertical stone joints (6 mm): change across the joint / the same 6 mm inside a slab %s" % (
                " / ".join("%.2f" % c for c in joint_flow(mats["stone"]))))
        if "seams" in want:
            seams_table(mats, label)
        if "planes" in want:
            planes_table(mats, label)
        if "rough" in want:
            rough_table(mats, label)
        if "peaks" in want:
            peaks_table(mats, label)
        if "views" in want:
            views_table(mats, label)
        if "motion" in want:
            motion_table(mats, label)
    if "cost" in want:
        cost_table(loaded)


if __name__ == "__main__":
    main()
