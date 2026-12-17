"""Unit 02 - light through the two panes, computed without Blender (stdlib only).

Two ways for a renderer to spend the glass surfaces of facade_parts(); both are traced
here on the actual layers, ray by ray:

* "panel": one surface is a whole pane, the unit 07 thin glass. It reflects the pane
  reflectance 2r/(1+r) (per polarisation, averaged) and transmits (1 - R) * tint,
  without bending. Geometry: one open plane per pane (build glass="optical").
* "interface": one surface is one air/glass interface: a refracting Principled BSDF
  (the pilot palette of core/proof.py) or a Glass BSDF. As in Cycles, the side a ray
  arrives from picks eta (front face 1/n, back face n); Fresnel splits the energy and a
  ray beyond the critical angle is reflected in full. Geometry: closed panes
  (build glass="film", 0.4 mm slabs, or glass="section", 8 mm).

pane(), glazing() and ghosts() are the physical reference for the 8 | 16 | 8 mm unit:
incoherent sums per polarisation, absorption along the path inside the glass.
check_layers() finds flipped normals, a third layer, coincident polygons and a shader
model that does not match the geometry (double absorption, unpaired interfaces).
"""
import math

IOR = 1.52                  # accepted index of the panes (unit 07 GLASS_IOR)
TINT = 0.972                # internal transmittance of one 8 mm pane at normal incidence
PANE, CAVITY = 0.008, 0.016
MODELS = ("panel", "interface")
EXPECTED_HITS = {"panel": 1, "interface": 2}    # surfaces per pane on a straight path
DEG = math.pi / 180


# --- one interface -----------------------------------------------------------------------

def snell(theta, n1=1.0, n2=IOR):
    """Refraction angle (rad) for incidence theta from n1 into n2; None beyond the critical angle."""
    s = n1 / n2 * math.sin(theta)
    return None if abs(s) > 1.0 else math.asin(s)


def fresnel(cos_i, n1=1.0, n2=IOR):
    """(Rs, Rp) power reflectances of one interface; (1, 1) for total internal reflection."""
    cos_i = min(1.0, abs(cos_i))
    sin_t2 = (n1 / n2) ** 2 * (1.0 - cos_i * cos_i)
    if sin_t2 >= 1.0:
        return 1.0, 1.0
    cos_t = math.sqrt(1.0 - sin_t2)
    rs = ((n1 * cos_i - n2 * cos_t) / (n1 * cos_i + n2 * cos_t)) ** 2
    rp = ((n1 * cos_t - n2 * cos_i) / (n1 * cos_t + n2 * cos_i)) ** 2
    return rs, rp


def reflectance(theta, n=IOR):
    """Unpolarised reflectance of one air/glass interface."""
    rs, rp = fresnel(math.cos(theta), 1.0, n)
    return (rs + rp) / 2


def normal_reflectance(n=IOR):
    return ((n - 1.0) / (n + 1.0)) ** 2


def refract(d, nrm, eta):
    """Direction after refraction (2D or 3D unit vectors), nrm facing the ray, eta = n_from / n_to.

    None for total internal reflection."""
    c = -sum(a * b for a, b in zip(d, nrm))
    k = 1.0 - eta * eta * (1.0 - c * c)
    if k < 0.0:
        return None
    return tuple(eta * a + (eta * c - math.sqrt(k)) * b for a, b in zip(d, nrm))


def reflect(d, nrm):
    c = sum(a * b for a, b in zip(d, nrm))
    return tuple(a - 2.0 * c * b for a, b in zip(d, nrm))


def shift(theta, thickness=PANE, n=IOR):
    """Sideways offset (m, across the ray) of a ray through a parallel slab."""
    t = snell(theta, 1.0, n)
    return thickness * math.sin(theta - t) / math.cos(t)


# --- slabs ---------------------------------------------------------------------------------

def slab(r, tau):
    """Incoherent slab with equal faces: (R, T) from the face reflectance r and the
    internal transmittance tau of one pass."""
    den = 1.0 - r * r * tau * tau
    return r + (1.0 - r) ** 2 * r * tau * tau / den, (1.0 - r) ** 2 * tau / den


def series(a, b):
    """Two symmetric layers (R, T) in series, all inter-reflections summed."""
    (ra, ta), (rb, tb) = a, b
    den = 1.0 - ra * rb
    return ra + ta * ta * rb / den, ta * tb / den


def _rta(pairs):
    r = sum(p[0] for p in pairs) / len(pairs)
    t = sum(p[1] for p in pairs) / len(pairs)
    return {"R": r, "T": t, "A": 1.0 - r - t}


def pane(theta, n=IOR, tint=TINT):
    """One real pane: R, T, A, averaged over s and p, absorption along the refracted path."""
    tau = tint ** (1.0 / math.cos(snell(theta, 1.0, n)))
    return _rta([slab(r, tau) for r in fresnel(math.cos(theta), 1.0, n)])


def glazing(theta, n=IOR, tint=TINT):
    """The 8 | 16 | 8 unit: R, T, A of two real panes in series, per polarisation."""
    tau = tint ** (1.0 / math.cos(snell(theta, 1.0, n)))
    return _rta([series(slab(r, tau), slab(r, tau)) for r in fresnel(math.cos(theta), 1.0, n)])


def panel_pane(theta, n=IOR, tint=TINT):
    """One surface of the unit 07 thin glass: R = mean of 2r/(1+r), T = (1 - R) * tint."""
    r = sum(2 * x / (1 + x) for x in fresnel(math.cos(theta), 1.0, n)) / 2
    return r, (1.0 - r) * tint


def panel_glazing(theta, n=IOR, tint=TINT):
    """Two thin-glass surfaces in series, as glass="optical" renders them."""
    r, t = series(panel_pane(theta, n, tint), panel_pane(theta, n, tint))
    return {"R": r, "T": t, "A": 1.0 - r - t}


def ghosts(theta, n=IOR, tint=TINT, pane_m=PANE, cavity=CAVITY):
    """First-order reflections of one ray off the real unit, front face first.

    [(offset_m, strength)]: offset across the reflected rays from the front-face reflection,
    strength averaged over s and p (internal transmittance along the refracted path)."""
    tt = snell(theta, 1.0, n)
    tau = tint ** (1.0 / math.cos(tt))
    lateral = [0.0, 2 * pane_m * math.tan(tt), 2 * (pane_m * math.tan(tt) + cavity * math.tan(theta))]
    lateral.append(lateral[2] + 2 * pane_m * math.tan(tt))
    out = []
    for k, lat in enumerate(lateral):
        s = 0.0
        for r in fresnel(math.cos(theta), 1.0, n):
            s += (r, (1 - r) ** 2 * r * tau ** 2, (1 - r) ** 4 * r * tau ** 2,
                  (1 - r) ** 6 * r * tau ** 4)[k] / 2
        out.append((lat * math.cos(theta), s))
    return out


def panel_ghosts(theta, y=(-0.012, 0.012), n=IOR, tint=TINT):
    """The same for two thin-glass planes at y: [(offset_m, strength)] of both pane reflections."""
    r, t = panel_pane(theta, n, tint)
    return [(0.0, r), (2 * (y[1] - y[0]) * math.sin(theta), t * t * r)]


def separation(theta, n=IOR, pane_m=PANE, cavity=CAVITY):
    """Plane distance of two thin planes whose second reflection falls where the
    strength-weighted second pair of the real unit falls, relative to the first pair."""
    g = ghosts(theta, n, 1.0, pane_m, cavity)
    first = (g[0][0] * g[0][1] + g[1][0] * g[1][1]) / (g[0][1] + g[1][1])
    second = (g[2][0] * g[2][1] + g[3][0] * g[3][1]) / (g[2][1] + g[3][1])
    return (second - first) / (2 * math.sin(theta)) if theta > 0 else None


# --- the layers that facade_parts() builds ------------------------------------------------

def _newell(points):
    n = [0.0, 0.0, 0.0]
    for (x0, y0, z0), (x1, y1, z1) in zip(points, points[1:] + points[:1]):
        n[0] += (y0 - y1) * (z0 + z1)
        n[1] += (z0 - z1) * (x0 + x1)
        n[2] += (x0 - x1) * (y0 + y1)
    return n


def _unit(v):
    m = math.sqrt(sum(c * c for c in v))
    return tuple(c / m for c in v) if m else (0.0, 0.0, 0.0)


def _inside(pt, poly):
    """Point in polygon (2D), boundary counts as inside."""
    x, y = pt
    hit = False
    for (x0, y0), (x1, y1) in zip(poly, poly[1:] + poly[:1]):
        if (y0 > y) != (y1 > y):
            xc = x0 + (y - y0) * (x1 - x0) / (y1 - y0)
            if xc >= x - 1e-12:
                hit = not hit
    return hit


def layers(parts, x, z):
    """Glass faces met by the line (x, *, z), in order of y: [(y, ny, part name, closed)]."""
    out = []
    for part in parts:
        if part["role"] != "glass":
            continue
        v = part["verts"]
        for face in part["faces"]:
            pts = [v[k] for k in face]
            n = _unit(_newell(pts))
            if abs(n[1]) < 0.999:
                continue
            if _inside((x, z), [(p[0], p[2]) for p in pts]):
                out.append((sum(p[1] for p in pts) / len(pts), 1 if n[1] > 0 else -1,
                            part["name"], part.get("closed", True)))
    return sorted(out)


def _interact(model, d, ny, n, tint, pol):
    """One surface: reflected direction, R, transmitted direction (None: total internal
    reflection), and the share of the transmitted energy that survives absorption."""
    cos_d = d[1] * ny
    facing = (0.0, float(ny)) if cos_d < 0 else (0.0, -float(ny))
    c = min(1.0, abs(cos_d))
    if model == "panel":
        r = panel_pane(math.acos(c), n, 1.0)[0]
        return reflect(d, facing), r, d, tint
    eta = 1.0 / n if cos_d < 0 else n          # Cycles: a front face enters the glass, a back face leaves
    rs, rp = fresnel(c, 1.0, 1.0 / eta)
    r = {"s": rs, "p": rp}.get(pol, (rs + rp) / 2)
    t = refract(d, facing, eta)
    return reflect(d, facing), (1.0 if t is None else r), t, math.sqrt(tint)


def _key(d):
    return (round(d[0], 12), round(d[1], 12))


def trace(theta, stack, model, n=IOR, tint=TINT, from_room=False, pol=None, tol=1e-15):
    """Send one unit of energy at incidence theta through the parallel layers of `stack`.

    stack: [(y, ny, part name, closed)] from layers(). The ray comes from the street (+y)
    or, with from_room, from the room (-y). model "panel": every surface is a whole pane;
    "interface": every surface is one interface, eta chosen by facing as Cycles does,
    Fresnel for pol "s", "p" or None (mean), the pane tint split over its two interfaces.
    Every inter-reflection is summed (paths that share a gap and a direction are merged).
    Returns R, T, A and the energy left over ("lost", below tol), the angle of the strongest
    transmitted direction, the energy that met total internal reflection ("tir"), surfaces
    met per pane on the straight path ("hits"), and the first-order exits
    [(side, angle, x at the last surface, energy)]: the direct ray and every single reflection.
    """
    if model not in MODELS:
        raise ValueError("model must be one of %s" % (MODELS,))
    count = len(stack)
    d0 = (math.sin(theta), -math.cos(theta) if from_room else math.cos(theta))
    start = count - 1 if from_room else -1     # gap g lies between surfaces g and g + 1
    out = {"R": 0.0, "T": 0.0, "A": 0.0, "lost": 0.0, "tir": 0.0, "hits": {}, "exits": []}
    through = {}
    state = {(start, _key(d0)): (1.0, d0)}
    for _ in range(100000):
        if not state:
            break
        new = {}
        for (gap, _), (w, d) in state.items():
            k = gap + 1 if d[1] > 0 else gap
            if not 0 <= k < count:
                if (k < 0) != from_room:
                    out["R"] += w
                else:
                    out["T"] += w
                    key = _key(d)
                    through[key] = through.get(key, 0.0) + w
                continue
            rd, r, td, keep = _interact(model, d, stack[k][1], n, tint, pol)
            if td is None:
                out["tir"] += w
            for g, dd, ww in ((gap, rd, w * r), (k if d[1] > 0 else k - 1, td, w * (1 - r) * keep)):
                if dd is not None and ww > 0:
                    old = new.get((g, _key(dd)), (0.0, dd))
                    new[(g, _key(dd))] = (old[0] + ww, dd)
            out["A"] += w * (1 - r) * (1 - keep)
        state = {}
        for key, (w, d) in new.items():
            if w > tol:
                state[key] = (w, d)
            else:
                out["lost"] += w
    out["lost"] += sum(w for w, _ in state.values())
    if through:
        best = max(through, key=through.get)
        out["angle"] = math.asin(max(-1.0, min(1.0, best[0])))
    else:
        out["angle"] = None
    # Straight path and first-order exits, ray by ray, with the position along the facade.
    paths = [(start, 0.0, stack[-1][0] if from_room else stack[0][0] if stack else 0.0, d0, 1.0, 0)]
    while paths:
        gap, x, y, d, w, bounces = paths.pop()
        k = gap + 1 if d[1] > 0 else gap
        if not 0 <= k < count:
            side = "street" if k < 0 else "room"
            out["exits"].append((side, math.asin(max(-1.0, min(1.0, d[0]))), x, w))
            continue
        yk, ny, name = stack[k][:3]
        x += d[0] / d[1] * (yk - y)
        if bounces == 0:
            out["hits"][name] = out["hits"].get(name, 0) + 1
        rd, r, td, keep = _interact(model, d, ny, n, tint, pol)
        if bounces == 0 and r > 0:
            paths.append((gap, x, yk, rd, w * r, 1))
        if td is not None:
            paths.append((k if d[1] > 0 else k - 1, x, yk, td, w * (1 - r) * keep, bounces))
    return out


def trace_mean(theta, stack, model, **kw):
    """trace() averaged over s and p for the interface model (the panel model is already a mean)."""
    if model == "panel":
        return trace(theta, stack, model, **kw)
    a, b = (trace(theta, stack, model, pol=p, **kw) for p in ("s", "p"))
    out = {key: (a[key] + b[key]) / 2 for key in ("R", "T", "A", "lost", "tir")}
    out.update(angle=a["angle"], hits=a["hits"],
               exits=[(s, ang, x, (w + v[3]) / 2) for (s, ang, x, w), v in zip(a["exits"], b["exits"])])
    return out


# --- layer check ---------------------------------------------------------------------------

def _plane_key(pts, n):
    axis = max(range(3), key=lambda i: abs(n[i]))
    return axis, sum(p[axis] for p in pts) / len(pts)


def _overlap_area(a, b, axis):
    """Overlap of the bounding rectangles of two coplanar faces, in the plane normal to axis."""
    u, v = [i for i in range(3) if i != axis]
    lo = [max(min(p[i] for p in a), min(p[i] for p in b)) for i in (u, v)]
    hi = [min(max(p[i] for p in a), max(p[i] for p in b)) for i in (u, v)]
    return max(0.0, hi[0] - lo[0]) * max(0.0, hi[1] - lo[1])


def _signed_volume(verts, faces):
    vol = 0.0
    for face in faces:
        a = verts[face[0]]
        for i in range(1, len(face) - 1):
            b, c = verts[face[i]], verts[face[i + 1]]
            vol += (a[0] * (b[1] * c[2] - b[2] * c[1]) - a[1] * (b[0] * c[2] - b[2] * c[0])
                    + a[2] * (b[0] * c[1] - b[1] * c[0])) / 6.0
    return vol


def _winding(faces):
    """Directed edges used more than once: a flipped face shares an edge in the same direction."""
    seen, bad = set(), 0
    for face in faces:
        for a, b in zip(face, face[1:] + face[:1]):
            if (a, b) in seen:
                bad += 1
            seen.add((a, b))
    open_edges = sum(1 for a, b in seen if (b, a) not in seen)
    return bad, open_edges


def check_layers(parts, model=None, tol=1e-7):
    """Problems with the glass of facade_parts(); an empty list means sound layers.

    Every bay must carry exactly two panes, one on each side of the cavity; an open pane is
    one face with its normal to the street (-Y), a closed pane is a manifold solid with
    outward normals; no glass face may be coplanar with and overlap another face; and with
    a shader model given, the surfaces per pane must match it: 1 for "panel" (2 would count
    the pane's reflection and absorption twice), 2 for "interface" (1 leaves an entry without
    its exit, the double refraction and the trapped light of the round 4 planes).
    """
    problems = []
    bays = {}
    for part in parts:
        if part["role"] == "glass":
            bays.setdefault(part["name"].rsplit("_glass_", 1)[0], []).append(part)
    for bay, panes in sorted(bays.items()):
        tags = sorted(p["name"].rsplit("_glass_", 1)[1] for p in panes)
        if tags != ["in", "out"]:
            problems.append("%s: glass layers %s, expected out and in" % (bay, tags))
        for p in panes:
            v, faces = p["verts"], p["faces"]
            if not p.get("closed", True):
                if len(faces) != 1:
                    problems.append("%s: open pane with %d faces" % (p["name"], len(faces)))
                for face in faces:
                    n = _unit(_newell([v[k] for k in face]))
                    if n[1] > -0.999:
                        problems.append("%s: flipped normal, (%.3f, %.3f, %.3f) instead of -Y"
                                        % ((p["name"],) + n))
            else:
                bad, open_edges = _winding(faces)
                vol = _signed_volume(v, faces)
                if bad or open_edges:
                    problems.append("%s: flipped normal or open solid (%d reversed, %d open edges)"
                                    % (p["name"], bad, open_edges))
                elif vol <= 0:
                    problems.append("%s: inward normals (volume %.3g)" % (p["name"], vol))
        ys = {}
        for p in panes:
            ys[p["name"]] = (min(q[1] for q in p["verts"]), max(q[1] for q in p["verts"]))
        order = sorted(ys.values())
        for (a0, a1), (b0, b1) in zip(order, order[1:]):
            if b0 < a1 + 0.004:
                problems.append("%s: panes %.1f mm apart, not two layers with a cavity"
                                % (bay, (b0 - a1) * 1000))
        if model is not None and panes:
            cx = sum(q[0] for p in panes for q in p["verts"]) / sum(len(p["verts"]) for p in panes)
            cz = sum(q[2] for p in panes for q in p["verts"]) / sum(len(p["verts"]) for p in panes)
            stack = layers(panes, cx, cz)
            per = {}
            for _, _, name, _ in stack:
                per[name] = per.get(name, 0) + 1
            want = EXPECTED_HITS[model]
            for name, count in sorted(per.items()):
                if count != want:
                    why = ("pane counted %d times (reflection and absorption repeat)" % count
                           if count > want else "interface without its pair (rays bend and get trapped)")
                    problems.append("%s: %d surfaces for model %r: %s" % (name, count, model, why))
    faces = []
    for part in parts:
        v = part["verts"]
        for fi, face in enumerate(part["faces"]):
            pts = [v[k] for k in face]
            n = _unit(_newell(pts))
            faces.append((part, fi, pts, _plane_key(pts, n), n))
    glass = [f for f in faces if f[0]["role"] == "glass"]
    for g in glass:
        axis, off = g[3]
        for f in faces:
            if f[0] is g[0] and f[1] <= g[1]:
                continue
            if f[3][0] != axis or abs(f[3][1] - off) > tol or abs(abs(f[4][axis]) - 1) > 1e-6:
                continue
            if abs(abs(g[4][axis]) - 1) > 1e-6:
                continue
            if _overlap_area(g[2], f[2], axis) > 1e-10:
                pair = "coincident faces: %s and %s" % tuple(sorted((g[0]["name"], f[0]["name"])))
                if pair not in problems:
                    problems.append(pair)
    return problems


def table(angles=(0, 35, 65, 80), n=IOR, tint=TINT):
    """Rows of the round 5 comparison: reference unit, thin-glass planes, interface shader."""
    rows = []
    for a in angles:
        t = a * DEG
        g, p = glazing(t, n, tint), panel_glazing(t, n, tint)
        rows.append({"deg": a, "r1": reflectance(t, n), "pane": pane(t, n, tint), "unit": g, "panel": p,
                     "ghosts": ghosts(t, n, tint), "panel_ghosts": panel_ghosts(t, n=n, tint=tint),
                     "shift": shift(t, PANE, n)})
    return rows
