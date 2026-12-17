"""Measurements and a schematic before/after view of district.py (round 5), without Blender.

    python units/03-skyline/district_probe.py --bench      # 100 invented buildings: triangles, materials, time, memory
    python units/03-skyline/district_probe.py --view       # one view before/after with the silhouette marked
    python units/03-skyline/district_probe.py --drive      # frames of a drive forward, backward and repeated
    python units/03-skyline/district_probe.py --webgl      # the same view in headless Chromium (WebGL depth buffer)

Everything here is invented: shapes, heights, roads and cameras around an arbitrary far origin.
The view is a z-buffer raster of the meshes (Lambert shading, float32 depth so that equal depths
of two faces show up as the noise a renderer would make); it is not a Cycles render and says
nothing about materials or light. Images go to build/03-skyline/ only (ignored by git).
"""
import hashlib
import importlib.util
import math
import random
import struct
import sys
import time
import tracemalloc
import zlib
from pathlib import Path

sys.dont_write_bytecode = True
HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
OUT = ROOT / "build" / "03-skyline"


def _load(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


district = _load("district_probe_03", HERE / "district.py")
tests = _load("test_district_probe_03", HERE / "test_district.py")
OFF = tests.OFF
FACADE = dict(tests.FACADE)


# ------------------------------------------------------------------ invented district
def synthetic_district(n=100, seed=7):
    """Blocks of invented buildings: podiums with paired towers (one flush), party-wall rows with
    sub-millimetre noise, L-shapes, turned slabs and building parts overlapping their outline."""
    rng = random.Random(seed)
    sq = tests.sq
    out, roads = [], []
    k = 0

    def add(ring, h, label, source):
        nonlocal k
        out.append(["B%03d" % k, ring, h, label, source])
        k += 1

    side = int(math.ceil(math.sqrt(n / 2.2)))
    for bi in range(side):
        for bj in range(side):
            if len(out) >= n:
                break
            x0, y0 = bi * 80.0, bj * 70.0
            kind = ("podium", "row", "L", "slab", "parts")[(bi * 3 + bj * 7 + rng.randrange(2)) % 5]
            source = "measured" if (bi + bj) % 4 == 0 else rng.choice(("OSM", "OSM", "estimate", "CTBUH"))
            if kind == "podium":
                add(sq(x0, y0, 52, 38), rng.choice((12.0, 15.0, 18.0)), "podium", source)
                add(sq(x0, y0, 18, 18), round(rng.uniform(70, 140), 1), "tower", "CTBUH")
                a = rng.uniform(0.1, 0.5)
                c, s = math.cos(a), math.sin(a)
                add([[x0 + 36 + x * c - y * s, y0 + 21 + x * s + y * c] for x, y in sq(-7, -7, 14, 14)],
                    round(rng.uniform(40, 90), 1), "tower", "CTBUH")
            elif kind == "row":
                for r in range(4):
                    noise = rng.uniform(-3e-4, 3e-4)
                    add(sq(x0 + 13 * r + noise, y0, 13, 14), rng.choice((9.0, 12.0, 15.0, 18.0)), "row", source)
            elif kind == "L":
                add([[x0 + x * 1.8, y0 + y * 1.4] for x, y in tests.L_RING], round(rng.uniform(15, 40), 1), "housing", source)
            elif kind == "slab":
                a = rng.uniform(0, math.pi)
                c, s = math.cos(a), math.sin(a)
                add([[x0 + 30 + x * c - y * s, y0 + 28 + x * s + y * c] for x, y in sq(-16, -7, 32, 14)],
                    round(rng.uniform(20, 70), 1), "slab", source)
            else:                                   # an outline and a higher part that pokes out of it
                add(sq(x0, y0, 40, 24), 21.0, "outline", source)
                add(sq(x0 + 25, y0 + 10, 22, 20), 33.0, "part", source)
    for bi in range(side + 1):                      # streets between the blocks
        roads.append(["v%d" % bi, "street", [[bi * 80.0 - 7, -10.0], [bi * 80.0 - 7, side * 70.0]]])
    for bj in range(side + 1):
        roads.append(["h%d" % bj, "street", [[-10.0, bj * 70.0 - 6], [side * 80.0, bj * 70.0 - 6]]])
    cameras = [[x, -6.0, 15.0, 2400.0, 160.0, 0.5] for x in (20.0, 180.0)]
    shift = lambda pts: [[x + OFF[0], y + OFF[1]] for x, y in pts]
    return dict(structures=[[s[0], shift(s[1])] + s[2:] for s in out[:n]],
                roads=[[r[0], r[1], shift(r[2])] for r in roads],
                cameras=[[c[0] + OFF[0], c[1] + OFF[1]] + c[2:] for c in cameras])


# ------------------------------------------------------------------ measurements
def measure(data, view=None, facade=None, repeat=3):
    """Best of `repeat` wall-clock runs, then one run under tracemalloc for the peak (it slows Python)."""
    best = float("inf")
    for _ in range(repeat):
        t = time.perf_counter()
        res = district.mesh_district(data, view, facade)
        best = min(best, time.perf_counter() - t)
    tracemalloc.start()
    district.mesh_district(data, view, facade)
    peak = tracemalloc.get_traced_memory()[1]
    tracemalloc.stop()
    ctx = tests.fake_ctx()
    t = time.perf_counter()
    out = district.build_district(ctx, data, view, facade)
    build = time.perf_counter() - t
    return res, dict(seconds=best, peak_mb=peak / 1e6, build_seconds=build, triangles=res["stats"]["triangles"],
                     estimate=res["stats"].get("estimate", 0), materials=out["materials"], objects=out["objects"],
                     lod=res["stats"]["lod"], known_walls=res["stats"]["known_walls"])


def bench():
    data = synthetic_district()
    drive = {"road": "h1", "image_px": [4000, 3000]}
    rows = []
    for name, view, facade in (("body", None, None), ("bands", drive, dict(FACADE, lod="bands")),
                               ("drive", drive, FACADE), ("relief", drive, dict(FACADE, lod="relief"))):
        res, m = measure(data, view, facade)
        tris = tests.triangles(res)
        m["open"] = len(tests.unbalanced_edges(tris))
        rows.append((name, m))
        print("%-7s triangles %8d (estimate %8d)  materials %d  objects %d  mesh %.2f s  build %.2f s  "
              "peak %.1f MB  lod %s  known walls %d  open edges %d"
              % (name, m["triangles"], m["estimate"], m["materials"], m["objects"], m["seconds"], m["build_seconds"],
                 m["peak_mb"], m["lod"], m["known_walls"], m["open"]))
    print("structures %d, roads %d, cameras %d, origin %s" % (len(data["structures"]), len(data["roads"]),
                                                             len(data["cameras"]), res["origin"]))
    return rows


# ------------------------------------------------------------------ raster
COLOURS = {"wall": (0.63, 0.63, 0.66), "roof": (0.52, 0.52, 0.55), "bottom": (0.3, 0.3, 0.3),
           "glass": (0.17, 0.25, 0.36), "band": (0.22, 0.3, 0.42), "reveal": (0.82, 0.82, 0.84),
           "mullion": (0.8, 0.8, 0.82), "belt": (0.72, 0.67, 0.58)}
LIGHT = (0.42, -0.55, 0.72)


def view_camera(pos, yaw, pitch, width, height):
    """Pinhole camera of the contract lens (32 mm on 36 mm) on a width x height frame."""
    a, p = math.radians(yaw), math.radians(pitch)
    fwd = (math.cos(p) * math.sin(a), math.cos(p) * math.cos(a), math.sin(p))
    right = (math.cos(a), -math.sin(a), 0.0)
    up = (right[1] * fwd[2] - right[2] * fwd[1], right[2] * fwd[0] - right[0] * fwd[2], right[0] * fwd[1] - right[1] * fwd[0])
    return dict(pos=pos, fwd=fwd, right=right, up=up, f=width * 32.0 / 36.0, w=width, h=height)


def _f32(v):
    return struct.unpack("f", struct.pack("f", v))[0]


def render(faces, cam, near=0.5):
    """faces: (three points, role, id). Returns colour rows, coverage, tie mask and face ids."""
    W, H = cam["w"], cam["h"]
    depth = [[float("inf")] * W for _ in range(H)]
    fid = [[-1] * W for _ in range(H)]
    col = [[None] * W for _ in range(H)]
    tie = [[False] * W for _ in range(H)]
    L = math.sqrt(sum(c * c for c in LIGHT))
    light = tuple(c / L for c in LIGHT)
    C = cam["pos"]
    for tri, role, ident in faces:
        pts = []
        for p in tri:
            d = (p[0] - C[0], p[1] - C[1], p[2] - C[2])
            pts.append((sum(d[i] * cam["right"][i] for i in range(3)), sum(d[i] * cam["up"][i] for i in range(3)),
                        sum(d[i] * cam["fwd"][i] for i in range(3))))
        poly = []
        for i, p in enumerate(pts):                      # clip against the near plane
            q = pts[(i + 1) % 3]
            if p[2] >= near:
                poly.append(p)
            if (p[2] >= near) != (q[2] >= near):
                t = (near - p[2]) / (q[2] - p[2])
                poly.append(tuple(p[j] + t * (q[j] - p[j]) for j in range(3)))
        if len(poly) < 3:
            continue
        u = [tri[1][i] - tri[0][i] for i in range(3)]
        v = [tri[2][i] - tri[0][i] for i in range(3)]
        n = (u[1] * v[2] - u[2] * v[1], u[2] * v[0] - u[0] * v[2], u[0] * v[1] - u[1] * v[0])
        ln = math.sqrt(sum(c * c for c in n)) or 1.0
        shade = 0.28 + 0.72 * abs(sum(n[i] * light[i] for i in range(3)) / ln)
        base = COLOURS.get(role, (0.6, 0.6, 0.6))
        rgb = tuple(min(1.0, c * shade) for c in base)
        scr = [(W / 2 + cam["f"] * p[0] / p[2], H / 2 - cam["f"] * p[1] / p[2], 1.0 / p[2]) for p in poly]
        for k in range(1, len(scr) - 1):
            a, b, c = scr[0], scr[k], scr[k + 1]
            area = (b[0] - a[0]) * (c[1] - a[1]) - (b[1] - a[1]) * (c[0] - a[0])
            if abs(area) < 1e-12:
                continue
            x0, x1 = max(0, int(math.floor(min(a[0], b[0], c[0])))), min(W - 1, int(math.ceil(max(a[0], b[0], c[0]))))
            y0, y1 = max(0, int(math.floor(min(a[1], b[1], c[1])))), min(H - 1, int(math.ceil(max(a[1], b[1], c[1]))))
            for y in range(y0, y1 + 1):
                py = y + 0.5
                for x in range(x0, x1 + 1):
                    px = x + 0.5
                    w0 = ((b[0] - px) * (c[1] - py) - (b[1] - py) * (c[0] - px)) / area
                    w1 = ((c[0] - px) * (a[1] - py) - (c[1] - py) * (a[0] - px)) / area
                    w2 = 1.0 - w0 - w1
                    if w0 < 0 or w1 < 0 or w2 < 0:
                        continue
                    z = _f32(1.0 / (w0 * a[2] + w1 * b[2] + w2 * c[2]))     # float32 depth, like a GPU buffer
                    cur = depth[y][x]
                    if fid[y][x] != ident and abs(z - cur) <= 2e-7 * z and min(w0, w1, w2) > 1e-6:
                        tie[y][x] = True
                        if (x * 7 + y * 13 + ident) % 2:              # unresolved: whichever wins this frame
                            col[y][x], fid[y][x] = rgb, ident
                        continue
                    if z < cur:
                        depth[y][x], fid[y][x], col[y][x] = z, ident, rgb
    return col, fid, tie


def silhouette(col):
    """Top-most covered row of every column (the skyline against the sky), -1 where empty."""
    out = []
    for x in range(len(col[0])):
        top = -1
        for y in range(len(col)):
            if col[y][x] is not None:
                top = y
                break
        out.append(top)
    return out


def faces_of(res, ident=0):
    """(triangle, role, id) of every face but the bottoms; the naive extrusion has no roles, so
    upward faces are roofs and level ones walls there."""
    out = []
    for b in res["buildings"]:
        V = b["verts"]
        for k, f in enumerate(b["faces"]):
            tri = tuple(V[i] for i in f)
            role = b["role"][k] if "role" in b else None
            if role is None:
                nz = tests.normal(tri)[0][2]
                role = "roof" if nz > 0.999 else "bottom" if nz < -0.999 else "wall"
            if role == "bottom":
                continue
            out.append((tri, role, ident))
            ident += 1
    return out


def picture(col, sil, mark=(1.0, 0.1, 0.1)):
    H, W = len(col), len(col[0])
    img = []
    for y in range(H):
        row = []
        for x in range(W):
            c = col[y][x]
            if c is None:
                c = (0.74 - 0.18 * y / H, 0.8 - 0.14 * y / H, 0.9 - 0.06 * y / H)
            if sil[x] >= 0 and sil[x] <= y <= sil[x] + 1:
                c = mark
            row.append(c)
        img.append(row)
    return img


def write_png(path, rows):
    H, W = len(rows), len(rows[0])
    raw = b"".join(b"\x00" + bytes(int(max(0, min(1, c)) * 255 + 0.5) for px in r for c in px) for r in rows)
    chunk = lambda tag, data: struct.pack(">I", len(data)) + tag + data + struct.pack(">I", zlib.crc32(tag + data) & 0xFFFFFFFF)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", struct.pack(">IIBBBBB", W, H, 8, 2, 0, 0, 0)) +
                     chunk(b"IDAT", zlib.compress(raw, 9)) + chunk(b"IEND", b""))


VIEW_DATA = [                                       # one block of the invented district, close enough to read
    ["P", tests.sq(0, 0, 60, 40), 15.0, "podium", "OSM"],
    ["T1", tests.sq(0, 0, 20, 20), 92.0, "tower", "CTBUH"],
    ["T2", [[35, 12], [52, 15], [49, 32], [32, 29]], 61.0, "tower", "CTBUH"],
    ["A", tests.sq(70, 0, 20, 20), 24.0, "", "OSM"],
    ["B", tests.sq(80, 10, 20, 20), 24.0, "", "measured"],           # equal heights, overlapping bases
    ["C", tests.sq(105, 0, 12, 30), 38.0, "", "OSM"],
    ["C2", tests.sq(105, 0, 12, 14), 18.0, "", "OSM"],               # a lower part flush inside C
]


def view(width=640, height=360):
    """The same camera, resolution and raster before (each footprint extruded on its own) and after
    (district.py with the facade chosen for the drive); the skyline is marked in red on both."""
    data = tests.shift(VIEW_DATA)
    before = tests.naive_extrusion(data)
    after = district.mesh_district({"structures": data}, {"path": [[OFF[0] - 40, OFF[1] - 45], [OFF[0] + 160, OFF[1] - 45]]},
                                   FACADE)
    body = district.mesh_district({"structures": data})
    assert before["origin"] == after["origin"]
    dx, dy = after["origin"][0] - OFF[0], after["origin"][1] - OFF[1]     # data metres -> local metres
    cam = view_camera((58.0 - dx, -160.0 - dy, 30.0), 0.0, 7.0, width, height)
    t = time.perf_counter()
    cb, fb, tb = render(faces_of(before), cam)
    ca, fa, ta = render(faces_of(after), cam)
    cp, fp, tp = render(faces_of(body), cam)
    secs = time.perf_counter() - t
    sb, sa, sp = silhouette(cb), silhouette(ca), silhouette(cp)
    cover = lambda c: {(x, y) for y, r in enumerate(c) for x, v in enumerate(r) if v is not None}
    stats = dict(
        size="%dx%d" % (width, height),
        triangles=(len(faces_of(before)), len(faces_of(after))),
        lod=dict(after["stats"]["lod"]),
        tie_px=(sum(map(sum, tb)), sum(map(sum, ta)), sum(map(sum, tp))),
        skyline_diff_px=(max(abs(a - b) for a, b in zip(sb, sa)), max(abs(a - b) for a, b in zip(sp, sa))),
        coverage_xor_px=(len(cover(cb) ^ cover(ca)), len(cover(cp) ^ cover(ca))),
        seconds=round(secs, 1))
    gap = [[(1.0, 1.0, 1.0)] * 8 for _ in range(height)]
    marked_b, marked_a = picture(cb, sb), picture(ca, sa)
    for y in range(height):                         # ties (z-fighting) in magenta on the left panel
        for x in range(width):
            if tb[y][x]:
                marked_b[y][x] = (0.95, 0.1, 0.95)
    rows = [rb + g + ra for rb, g, ra in zip(marked_b, gap, marked_a)]
    path = OUT / "district_before_after.png"
    write_png(path, rows)
    stats["image"] = str(path.relative_to(ROOT))
    for k, v in stats.items():
        print("%-16s %s" % (k, v))
    return stats


def drive(frames=9, width=200, height=112):
    """Frames along a drive rendered forward, backward and one frame twice: the scene is built once
    and nothing depends on the frame, so every frame must hash the same in both directions."""
    data = {"structures": tests.shift(VIEW_DATA)}
    path = [[OFF[0] - 40, OFF[1] - 45], [OFF[0] + 160, OFF[1] - 45]]
    res = district.mesh_district(data, {"path": path}, FACADE)
    faces = faces_of(res)
    dx, dy = res["origin"][0] - OFF[0], res["origin"][1] - OFF[1]
    cams = [view_camera((-40 + 200 * i / (frames - 1) - dx, -45.0 - dy, 1.6), 8.0, 14.0, width, height)
            for i in range(frames)]
    digest = lambda c: hashlib.sha256(repr(render(faces, c)[0]).encode()).hexdigest()[:16]
    forward = [digest(c) for c in cams]
    backward = [digest(c) for c in reversed(cams)][::-1]
    again = digest(cams[frames // 2])
    rebuilt = district.mesh_district(data, {"path": path[::-1]}, FACADE)
    same_mesh = tests.canon(rebuilt) == tests.canon(res)
    print("frames %d forward == backward: %s; repeated frame equal: %s; mesh from the reversed path equal: %s"
          % (frames, forward == backward, again == forward[frames // 2], same_mesh))
    print("lod for the whole drive:", {b["id"]: b["lod"] for b in res["buildings"]})
    return forward == backward and again == forward[frames // 2] and same_mesh


WEBGL_PAGE = """<!doctype html><meta charset="utf-8"><title>03 district depth check</title>
<body style="margin:0;background:#fff"><canvas id="gl" width="%(w)d" height="%(h)d" style="display:none"></canvas>
<canvas id="out" width="%(ow)d" height="%(h)d"></canvas><script>
const DATA = %(data)s;
const gl = document.getElementById('gl').getContext('webgl', {antialias: false, preserveDrawingBuffer: true});
const W = %(w)d, H = %(h)d;
const vs = `attribute vec3 pos; attribute vec3 col; attribute vec3 ident; varying vec3 c;
uniform vec3 C, R, U, F; uniform float fx, fy, n, f, useId;
void main() { vec3 d = pos - C; float x = dot(d, R), y = dot(d, U), z = dot(d, F);
  gl_Position = vec4(fx * x, fy * y, (z * (f + n) - 2.0 * f * n) / (f - n), z); c = mix(col, ident, useId); }`;
const fs = `precision highp float; varying vec3 c; void main() { gl_FragColor = vec4(c, 1.0); }`;
function sh(t, src) { const s = gl.createShader(t); gl.shaderSource(s, src); gl.compileShader(s); return s; }
const prog = gl.createProgram(); gl.attachShader(prog, sh(gl.VERTEX_SHADER, vs)); gl.attachShader(prog, sh(gl.FRAGMENT_SHADER, fs));
gl.linkProgram(prog); gl.useProgram(prog);
const cam = DATA.camera;
gl.uniform1f(gl.getUniformLocation(prog, 'fx'), 2 * cam.f / W); gl.uniform1f(gl.getUniformLocation(prog, 'fy'), 2 * cam.f / H);
gl.uniform1f(gl.getUniformLocation(prog, 'n'), 1.0); gl.uniform1f(gl.getUniformLocation(prog, 'f'), 5000.0);
gl.enable(gl.DEPTH_TEST); gl.depthFunc(gl.LESS);
function upload(mesh) {
  const tris = mesh.length / 18, buf = {tris: tris};
  const pos = new Float32Array(tris * 9), col = new Float32Array(tris * 9), ident = new Float32Array(tris * 9);
  for (let t = 0; t < tris; t++) { const k = t + 1, idc = [(k & 255) / 255, ((k >> 8) & 255) / 255, ((k >> 16) & 255) / 255];
    for (let v = 0; v < 3; v++) for (let i = 0; i < 3; i++) { pos[t*9+v*3+i] = mesh[t*18+v*6+i]; col[t*9+v*3+i] = mesh[t*18+v*6+3+i]; ident[t*9+v*3+i] = idc[i]; } }
  for (const [name, arr] of [['pos', pos], ['col', col], ['ident', ident]]) { buf[name] = gl.createBuffer();
    gl.bindBuffer(gl.ARRAY_BUFFER, buf[name]); gl.bufferData(gl.ARRAY_BUFFER, arr, gl.STATIC_DRAW); }
  return buf;
}
function draw(buf, shift, useId) {
  for (const name of ['pos', 'col', 'ident']) { gl.bindBuffer(gl.ARRAY_BUFFER, buf[name]); const l = gl.getAttribLocation(prog, name);
    gl.enableVertexAttribArray(l); gl.vertexAttribPointer(l, 3, gl.FLOAT, false, 0, 0); }
  const C = cam.C.map((c, i) => c + shift * (cam.R[i] + cam.U[i]));
  gl.uniform3fv(gl.getUniformLocation(prog, 'C'), C);
  for (const k of ['R', 'U', 'F']) gl.uniform3fv(gl.getUniformLocation(prog, k), cam[k]);
  gl.uniform1f(gl.getUniformLocation(prog, 'useId'), useId ? 1 : 0);
  gl.clearColor(0, 0, 0, 0); gl.clear(gl.COLOR_BUFFER_BIT | gl.DEPTH_BUFFER_BIT); gl.drawArrays(gl.TRIANGLES, 0, buf.tris * 3);
  const px = new Uint8Array(W * H * 4); gl.readPixels(0, 0, W, H, gl.RGBA, gl.UNSIGNED_BYTE, px); return px;
}
function skyline(px) { const top = []; for (let x = 0; x < W; x++) { let t = -1;
  for (let y = H - 1; y >= 0; y--) if (px[(y * W + x) * 4 + 3]) { t = H - 1 - y; break; } top.push(t); } return top; }
const res = {depth_bits: gl.getParameter(gl.DEPTH_BITS), jitter_m: DATA.jitter};
const out = document.getElementById('out').getContext('2d'), img = out.createImageData(%(ow)d, H);
const panels = {};
for (const [k, name] of [[0, 'before'], [1, 'after']]) {
  const buf = upload(DATA[name]);
  const shade = draw(buf, 0, false), a = draw(buf, 0, true), b = draw(buf, DATA.jitter, true);
  let flicker = 0, inner = 0, cover = 0; const flag = new Uint8Array(W * H);
  const id = (px, i) => px[i*4] | (px[i*4+1] << 8) | (px[i*4+2] << 16);
  for (let y = 1; y < H - 1; y++) for (let x = 1; x < W - 1; x++) { const i = y * W + x; if (!a[i*4+3]) continue; cover++;
    if (!b[i*4+3] || id(a, i) === id(b, i)) continue;
    flicker++;
    let same = true; for (let dy = -1; dy <= 1; dy++) for (let dx = -1; dx <= 1; dx++) if (id(a, i + dy * W + dx) !== id(a, i)) same = false;
    if (same) { inner++; flag[i] = 1; } }
  const sky = skyline(shade); panels[name] = {flicker_px: flicker, inner_flicker_px: inner, coverage_px: cover, sky: sky, px: shade};
  for (let y = 0; y < H; y++) for (let x = 0; x < W; x++) { const i = (H - 1 - y) * W + x, s = i * 4, d = (y * %(ow)d + x + k * (W + 8)) * 4;
    let r = 190, g = 205, bl = 228; if (shade[s+3]) { r = shade[s]; g = shade[s+1]; bl = shade[s+2]; }
    if (flag[i]) { r = 240; g = 30; bl = 240; }
    if (sky[x] >= 0 && (y === sky[x] || y === sky[x] + 1)) { r = 255; g = 25; bl = 25; }
    img.data[d] = r; img.data[d+1] = g; img.data[d+2] = bl; img.data[d+3] = 255; } }
out.putImageData(img, 0, 0);
let skydiff = 0, xor = 0, cols = []; for (let x = 0; x < W; x++) { const dd = Math.abs(panels.before.sky[x] - panels.after.sky[x]);
  skydiff = Math.max(skydiff, dd); if (dd) cols.push([x, panels.before.sky[x], panels.after.sky[x]]); }
for (let i = 0; i < W * H; i++) if (!!panels.before.px[i*4+3] !== !!panels.after.px[i*4+3]) xor++;
Object.assign(res, {before_flicker_px: panels.before.flicker_px, after_flicker_px: panels.after.flicker_px,
  before_inner_flicker_px: panels.before.inner_flicker_px, after_inner_flicker_px: panels.after.inner_flicker_px,
  before_coverage_px: panels.before.coverage_px, after_coverage_px: panels.after.coverage_px,
  skyline_diff_px: skydiff, skyline_diff_columns: cols, coverage_xor_px: xor});
window.__result = res;
</script>"""

WEBGL_RUN = """const { chromium } = require('playwright');
(async () => {
  const browser = await chromium.launch({ args: ['--use-angle=swiftshader', '--enable-unsafe-swiftshader', '--ignore-gpu-blocklist'] });
  const page = await browser.newPage({ viewport: { width: %(ow)d, height: %(h)d } });
  await page.goto('file://' + %(html)s);
  await page.waitForFunction(() => window.__result !== undefined, null, { timeout: 120000 });
  const result = await page.evaluate(() => window.__result);
  await page.locator('#out').screenshot({ path: %(png)s });
  console.log(JSON.stringify(result));
  await browser.close();
})().catch(e => { console.error(e); process.exit(1); });
"""


def webgl(width=640, height=360):
    """The same view drawn by WebGL in headless Chromium (Playwright) with a real 24-bit depth
    buffer: a face-id pass at the camera and at the camera moved by 0.5 mm (as between two frames of
    a drive); covered pixels whose face changes are faces fighting in depth (flicker). An
    independent check of the raster above; writes build/ only."""
    import json
    import subprocess
    data = tests.shift(VIEW_DATA)
    before = tests.naive_extrusion(data)
    after = district.mesh_district({"structures": data}, {"path": [[OFF[0] - 40, OFF[1] - 45], [OFF[0] + 160, OFF[1] - 45]]},
                                   FACADE)
    dx, dy = after["origin"][0] - OFF[0], after["origin"][1] - OFF[1]
    cam = view_camera((58.0 - dx, -160.0 - dy, 30.0), 0.0, 7.0, width, height)
    L = math.sqrt(sum(c * c for c in LIGHT))

    def flat(res):
        out = []
        for tri, role, _ in faces_of(res):
            u = [tri[1][i] - tri[0][i] for i in range(3)]
            v = [tri[2][i] - tri[0][i] for i in range(3)]
            n = (u[1] * v[2] - u[2] * v[1], u[2] * v[0] - u[0] * v[2], u[0] * v[1] - u[1] * v[0])
            ln = math.sqrt(sum(c * c for c in n)) or 1.0
            shade = 0.28 + 0.72 * abs(sum(n[i] * LIGHT[i] for i in range(3)) / ln / L)
            rgb = [round(min(1.0, c * shade), 3) for c in COLOURS.get(role, (0.6, 0.6, 0.6))]
            for p in tri:
                out += [round(c, 4) for c in p] + rgb
        return out

    folder = OUT / "webgl"
    folder.mkdir(parents=True, exist_ok=True)
    payload = dict(before=flat(before), after=flat(after), jitter=0.0005,
                   camera=dict(C=list(cam["pos"]), R=list(cam["right"]), U=list(cam["up"]), F=list(cam["fwd"]), f=cam["f"]))
    page = folder / "scene.html"
    page.write_text(WEBGL_PAGE % dict(w=width, h=height, ow=2 * width + 8, data=json.dumps(payload)))
    runner = folder / "run.cjs"
    png = OUT / "district_before_after_webgl.png"
    runner.write_text(WEBGL_RUN % dict(ow=2 * width + 8, h=height, html=json.dumps(str(page)), png=json.dumps(str(png))))
    done = subprocess.run(["node", str(runner)], capture_output=True, text=True, timeout=600)
    if done.returncode:
        print("webgl check failed:", done.stderr.strip()[-600:])
        return None
    result = json.loads(done.stdout.strip().splitlines()[-1])
    result["image"] = str(png.relative_to(ROOT))
    for k, v in result.items():
        print("%-20s %s" % (k, v))
    return result


if __name__ == "__main__":
    if "--bench" in sys.argv:
        bench()
    if "--view" in sys.argv:
        view()
    if "--webgl" in sys.argv:
        webgl()
    if "--drive" in sys.argv:
        sys.exit(0 if drive() else 1)
