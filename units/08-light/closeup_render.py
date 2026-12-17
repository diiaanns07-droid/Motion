"""Round 5 · local Cycles check of the close-up of the gold ball (synthetic stand-in scene).

    python units/08-light/closeup_render.py --out build/round5-08               # Python with bpy 5.2
    blender -b --factory-startup --disable-autoexec --python-exit-code 1 \\
        -P units/08-light/closeup_render.py -- --out build/round5-08            # Blender 5.2

The assembly (05 shell, 06 furniture, 09 tree and ball, the integrator's relief) is not in
this branch, so the scene is a stand-in built here from spec.continuity: room shell with
soffit and niche, facade glass and mullions, a dark street, furniture boxes, a procedural
spruce (deep needles, lighter tips), small mirror ornaments and the hero ball (mirror gold)
carrying a calibration relief: a thin gold rosette on its front with a bump profile and an
AOV mask. Unit 08 comes in through build.create_lights() for the chosen plans (r3, r5:
the same code path as build()). Camera, depth of field and render settings follow
core/proof.py (contract pose up to 288, the continuation of core/extension.py after it),
AgX "Medium High Contrast", exposure -1.05 EV, seed 1729. Every lamp gets its own light
group, so its share in each zone of the ball is measured from the render. All files stay
in --out (build/ is never committed); the EXR passes are deleted after measuring.
"""
import argparse
import importlib.util
import json
import math
import random
import struct
import sys
import time
from pathlib import Path

import bpy
import numpy as np
from mathutils import Vector

sys.dont_write_bytecode = True
UNIT = Path(__file__).resolve().parent
ROOT = UNIT.parents[1]


def _load(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


glint = _load("glint_08_render", UNIT / "glint.py")
check, light = glint.check, glint.light
SPEC, CONT = check.SPEC, check.CONT
HERO, RADIUS = glint.HERO, glint.RADIUS
FRAMES = glint.FRAMES
INDEX = dict(ball=1, deep=2, tips=3, ornament=4, hardware=5)
REGION_279 = check.REGIONS_279


def parse(argv):
    a = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    a.add_argument("--out", type=Path, default=ROOT / "build" / "round5-08")
    a.add_argument("--plans", nargs="+", default=["r3", "r5"])
    a.add_argument("--frames", type=int, nargs="+", default=list(FRAMES))
    a.add_argument("--samples", type=int, default=32)
    a.add_argument("--width", type=int, default=960)
    a.add_argument("--seed", type=int, default=SPEC.get("seed", 1729))
    a.add_argument("--base", choices=("gold", "chrome"), default="gold", help="mirror of the ball body")
    a.add_argument("--no-relief", action="store_true")
    a.add_argument("--aimed", action="store_true", help="add a test lamp aimed into the relief (defect)")
    a.add_argument("--tag", default="")
    a.add_argument("--keep-exr", action="store_true")
    a.add_argument("--save-blend", action="store_true")
    a.add_argument("--repeat", action="store_true", help="render the frames again in reverse order and compare")
    a.add_argument("--clip", type=float, default=0.012,
                   help="camera clip start; core/proof.py uses 0.012, which at 342 lies beyond the facade glass")
    return a.parse_args(argv)


# ---------------------------------------------------------------- scene

def material(name, rgb, rough, metal=0.0, emit=0.0, transmission=0.0):
    m = bpy.data.materials.new(name)
    m.diffuse_color = (*rgb, 1.0)
    nt = m.node_tree
    p = nt.nodes.get("Principled BSDF")
    p.inputs["Base Color"].default_value = (*rgb, 1.0)
    p.inputs["Roughness"].default_value = rough
    p.inputs["Metallic"].default_value = metal
    if emit:
        p.inputs["Emission Color"].default_value = (*rgb, 1.0)
        p.inputs["Emission Strength"].default_value = emit
    if transmission:
        p.inputs["Transmission Weight"].default_value = transmission
    return m


def mesh(name, verts, faces, mat, index=0, smooth=False, collection=None):
    d = bpy.data.meshes.new(name)
    d.from_pydata(verts, [], faces)
    d.update()
    d.materials.append(mat)
    if smooth:
        for f in d.polygons:
            f.use_smooth = True
    o = bpy.data.objects.new(name, d)
    (collection or bpy.context.scene.collection).objects.link(o)
    o.pass_index = index
    return o


def box(name, lo, hi, mat, index=0):
    x0, y0, z0 = lo
    x1, y1, z1 = hi
    v = [(x0, y0, z0), (x1, y0, z0), (x1, y1, z0), (x0, y1, z0), (x0, y0, z1), (x1, y0, z1), (x1, y1, z1), (x0, y1, z1)]
    f = [(0, 3, 2, 1), (4, 5, 6, 7), (0, 1, 5, 4), (1, 2, 6, 5), (2, 3, 7, 6), (3, 0, 4, 7)]
    return mesh(name, v, f, mat, index)


def uv_sphere(name, centre, radius, mat, index=0, seg=48, rings=24):
    cx, cy, cz = centre
    verts = [(cx, cy, cz - radius)]
    for r in range(1, rings):
        a = math.pi * r / rings - math.pi / 2
        for s in range(seg):
            b = 2 * math.pi * s / seg
            verts.append((cx + radius * math.cos(a) * math.cos(b), cy + radius * math.cos(a) * math.sin(b),
                          cz + radius * math.sin(a)))
    verts.append((cx, cy, cz + radius))
    top = len(verts) - 1
    faces = [(0, 1 + (s + 1) % seg, 1 + s) for s in range(seg)]
    for r in range(rings - 2):
        a0, a1 = 1 + r * seg, 1 + (r + 1) * seg
        faces += [(a0 + s, a0 + (s + 1) % seg, a1 + (s + 1) % seg, a1 + s) for s in range(seg)]
    last = 1 + (rings - 2) * seg
    faces += [(last + s, last + (s + 1) % seg, top) for s in range(seg)]
    return mesh(name, verts, faces, mat, index, smooth=True)


def cylinder(name, centre, z0, z1, radius, mat, index=0, seg=16):
    cx, cy = centre
    ring = [(cx + radius * math.cos(2 * math.pi * i / seg), cy + radius * math.sin(2 * math.pi * i / seg)) for i in range(seg)]
    v = [(x, y, z0) for x, y in ring] + [(x, y, z1) for x, y in ring]
    f = [(i, (i + 1) % seg, seg + (i + 1) % seg, seg + i) for i in range(seg)]
    f += [tuple(reversed(range(seg))), tuple(range(seg, 2 * seg))]
    return mesh(name, v, f, mat, index, smooth=True)


def room(mats):
    c = CONT
    (x0, x1), (y0, y1) = SPEC["room"]["x"], SPEC["room"]["y"]
    soffit, cove_y, top = c["soffit_z"], c["cove_start_y"], SPEC["room"]["z"][1]
    box("floor", (x0, y0, -0.1), (x1, y1, 0.0), mats["oak"])
    box("ceiling", (x0, y0 - 0.2, soffit), (x1, cove_y, soffit + 0.3), mats["plaster"])
    box("niche top", (x0, cove_y, top), (x1, y1, top + 0.2), mats["plaster"])
    box("back wall", (x0, y1, 0.0), (x1, y1 + 0.2, top + 0.2), mats["veneer"])
    box("left wall", (x0 - 0.2, y0, 0.0), (x0, y1, top + 0.2), mats["concrete"])
    box("right wall", (x1, y0, 0.0), (x1 + 0.2, y1, top + 0.2), mats["curtain"])
    gy0, gy1 = c.get("glass_y", (-0.012, 0.012))            # main's continuity; brief value on old bases
    box("facade glass", (x0, gy0, 0.0), (x1, gy1, soffit), mats["glass"])
    for e in SPEC["panes"]["edges"]:
        w = SPEC["panes"].get("post_width", 0.085) / 2
        box("mullion", (e - w, -0.065, 0.0), (e + w, 0.065, soffit), mats["metal"])
    box("transom", (x0, -0.065, soffit - 0.04), (x1, 0.065, soffit), mats["metal"])
    # Outside: road, kerb and two dim city volumes from spec.example_lots.
    box("road", (-60.0, -60.0, -0.6), (60.0, -0.1, c.get("street", {}).get("road_z", -0.45)), mats["asphalt"])
    for lot in SPEC["example_lots"]:
        x, y, w, d, h = lot["x"], lot["y"], lot["width"], lot["depth"], lot["height"]
        box(f"city {lot['id']}", (x - w / 2, y - d / 2, -0.45), (x + w / 2, y + d / 2, h), mats["city"])
    s, t, i = c["sofa"], c["table"], c["island"]
    box("sofa seat", (s["x"][0], s["y"][0], 0.0), (s["x"][1], s["y"][1], s["seat_z"]), mats["textile"])
    box("sofa back", (s["x"][0], s["y"][1] - 0.30, s["seat_z"]), (s["x"][1], s["y"][1], s["back_z"]), mats["textile"])
    (tx, ty), (tw, td) = t["center_xy"], t["size_xy"]
    box("table", (tx - tw / 2, ty - td / 2, t["top_z"] - 0.04), (tx + tw / 2, ty + td / 2, t["top_z"]), mats["stone"])
    box("table foot", (tx - 0.2, ty - 0.12, 0.0), (tx + 0.2, ty + 0.12, t["top_z"] - 0.04), mats["stone"])
    box("island", (i["x"][0], i["y"][0], 0.0), (i["x"][1], i["y"][1], i["top_z"]), mats["stone"])
    box("console", (0.12, 5.02, 0.22), (3.18, 5.58, 0.56), mats["oak"])
    lx, ly, lz = light.LAMP_GLOW
    uv_sphere("lamp diffuser", (lx, ly, lz), check.DIFFUSER_RADIUS, mats["diffuser"], seg=32, rings=16)
    cylinder("lamp stand", (lx, ly), 0.0, lz - check.DIFFUSER_RADIUS, 0.012, mats["metal"])


def spruce(mats, rng):
    """Procedural spruce in the cone of spec.continuity.tree; a pocket is kept for the ball."""
    (cx, cy, _), h, r0 = CONT["tree"]["center"], CONT["tree"]["height"], CONT["tree"]["radius"]
    cylinder("trunk", (cx, cy), 0.12, h, 0.03, mats["bark"])
    box("planter", (cx - 0.2, cy - 0.2, 0.0), (cx + 0.2, cy + 0.2, 0.3), mats["bronze"])
    verts = {"deep": [], "tips": []}
    faces = {"deep": [], "tips": []}
    hero = Vector(HERO)

    def needles(a, b, tip_from):
        """Needle triangles along the twig a -> b; the outer part gets the tip material."""
        d = (b - a)
        length = d.length
        if length < 1e-4:
            return
        d.normalize()
        side = d.cross(Vector((0.0, 0.0, 1.0)))
        if side.length < 1e-3:
            side = Vector((1.0, 0.0, 0.0))
        side.normalize()
        up = side.cross(d)
        n = max(2, int(length / 0.009))
        for k in range(n):
            t = (k + rng.random() * 0.6) / n
            base = a + (b - a) * t
            if (base - hero).length < RADIUS + 0.025:
                continue
            kind = "tips" if t >= tip_from else "deep"
            for sgn in (-1.0, 1.0):
                lean = d * rng.uniform(0.35, 0.8) + side * sgn * rng.uniform(0.45, 1.0) + up * rng.uniform(-0.3, 0.7)
                lean.normalize()
                size = rng.uniform(0.016, 0.024) * (1.0 - 0.35 * t)
                end = base + lean * size
                if (end - hero).length < RADIUS + 0.02:
                    continue
                w = side * 0.0011 + up * 0.0007
                vs = verts[kind]
                i0 = len(vs)
                vs.extend([tuple(base - w), tuple(base + w), tuple(end)])
                faces[kind].append((i0, i0 + 1, i0 + 2))

    z = 0.32
    whorl = 0
    while z < h - 0.08:
        radius = r0 * (1.0 - (z - 0.12) / (h - 0.12)) * 1.12
        count = int(5 + 16 * radius)
        for i in range(count):
            a = 2 * math.pi * i / count + whorl * 2.39996 + rng.uniform(-0.15, 0.15)
            span = radius * rng.uniform(0.82, 1.08)
            base = Vector((cx, cy, z))
            end = Vector((cx + span * math.cos(a), cy + span * math.sin(a), z + rng.uniform(-0.07, 0.03)))
            needles(base + (end - base) * 0.2, end, 0.78)
            for k in range(5):
                pivot = base.lerp(end, 0.3 + 0.13 * k)
                for sgn in (-1, 1):
                    ang = a + sgn * rng.uniform(0.5, 1.1)
                    size = (0.08 + 0.18 * radius) * (1.0 - 0.12 * k)
                    tip = pivot + Vector((math.cos(ang) * size, math.sin(ang) * size, rng.uniform(0.0, 0.05)))
                    needles(pivot, tip, 0.65)
        z += 0.075
        whorl += 1
    for kind, index in (("deep", INDEX["deep"]), ("tips", INDEX["tips"])):
        mesh("needles " + kind, verts[kind], faces[kind], mats["needle_" + kind], index)
    # Small mirror ornaments on the crown, kept away from the hero ball.
    for k in range(26):
        t = (k + rng.random()) / 26.0
        zz = 0.45 + 1.65 * t
        rad = r0 * (1.0 - (zz - 0.12) / (h - 0.12)) * 1.0
        a = k * 2.39996 + 0.7
        p = Vector((cx + rad * math.cos(a), cy + rad * math.sin(a), zz))
        if (p - hero).length < 0.3:
            continue
        uv_sphere(f"ornament {k}", tuple(p), rng.uniform(0.025, 0.04), mats["ornament"], INDEX["ornament"], 24, 12)
    return sum(len(f) for f in faces.values())


def relief_material(base, mats):
    """Mirror body plus a thin gold rosette on the front: rings and spokes around the line to
    the 432 camera, bump height 0.6 mm, AOV 'relief' = mask."""
    m = bpy.data.materials.new("calibration ball")
    nt = m.node_tree
    nt.nodes.clear()
    N = nt.nodes.new
    L = nt.links.new
    out = N("ShaderNodeOutputMaterial")
    body = N("ShaderNodeBsdfPrincipled")
    body.inputs["Base Color"].default_value = (0.82, 0.52, 0.18, 1) if base == "gold" else (0.9, 0.9, 0.92, 1)
    body.inputs["Metallic"].default_value = 0.98
    body.inputs["Roughness"].default_value = 0.068
    gold = N("ShaderNodeBsdfPrincipled")
    gold.inputs["Base Color"].default_value = (0.92, 0.68, 0.32, 1)
    gold.inputs["Metallic"].default_value = 1.0
    gold.inputs["Roughness"].default_value = 0.24
    eye = glint.Disc(432).eye
    front = Vector(glint.unit(glint.sub(eye, HERO)))
    ax = front.cross(Vector((0.0, 0.0, 1.0))).normalized()
    ay = front.cross(ax).normalized()
    tc = N("ShaderNodeTexCoord")
    nrm = N("ShaderNodeVectorMath")
    nrm.operation = "NORMALIZE"
    L(tc.outputs["Object"], nrm.inputs[0])

    def dotv(vec):
        d = N("ShaderNodeVectorMath")
        d.operation = "DOT_PRODUCT"
        d.inputs[1].default_value = tuple(vec)
        L(nrm.outputs[0], d.inputs[0])
        return d.outputs["Value"]

    def math_node(op, a, b=None, value=None):
        n = N("ShaderNodeMath")
        n.operation = op
        for k, src in enumerate((a, b)):
            if src is None:
                continue
            if isinstance(src, (int, float)):
                n.inputs[k].default_value = src
            else:
                L(src, n.inputs[k])
        if value is not None:
            n.inputs[1].default_value = value
        return n.outputs[0]

    theta = math_node("ARCCOSINE", dotv(front))
    psi = math_node("ARCTAN2", dotv(ay), dotv(ax))
    period, ring_w, spoke_w, theta_max = math.radians(7.0), math.radians(1.3), math.radians(1.5), math.radians(31.0)
    # Distance (radians) to the nearest ring centre and to the nearest of 8 spokes.
    q = math_node("DIVIDE", theta, period)
    fr = math_node("SUBTRACT", math_node("FRACT", math_node("ADD", q, 0.5)), 0.5)
    ring_d = math_node("MULTIPLY", math_node("ABSOLUTE", fr), period)
    sec = 2 * math.pi / 8
    qs = math_node("DIVIDE", psi, sec)
    fs = math_node("SUBTRACT", math_node("FRACT", math_node("ADD", qs, 0.5)), 0.5)
    spoke_d = math_node("MULTIPLY", math_node("MULTIPLY", math_node("ABSOLUTE", fs), sec), math_node("SINE", theta))

    def profile(dist, half):
        mr = N("ShaderNodeMapRange")
        mr.interpolation_type = "SMOOTHSTEP"
        mr.inputs["From Min"].default_value = half
        mr.inputs["From Max"].default_value = 0.35 * half
        L(dist, mr.inputs["Value"])
        return mr.outputs["Result"]

    rings = profile(ring_d, ring_w / 2)
    spokes = math_node("MULTIPLY", profile(spoke_d, spoke_w / 2), math_node("GREATER_THAN", theta, math.radians(5.0)))
    inside = math_node("LESS_THAN", theta, theta_max)
    centre_ring = math_node("GREATER_THAN", theta, period * 0.5)
    pattern = math_node("MULTIPLY", math_node("MAXIMUM", math_node("MULTIPLY", rings, centre_ring), spokes), inside)
    bump = N("ShaderNodeBump")
    bump.inputs["Strength"].default_value = 1.0
    bump.inputs["Distance"].default_value = 0.0006
    L(pattern, bump.inputs["Height"])
    for bsdf in (body, gold):
        L(bump.outputs["Normal"], bsdf.inputs["Normal"])
    mix = N("ShaderNodeMixShader")
    mask = math_node("GREATER_THAN", pattern, 0.05)
    L(mask, mix.inputs["Fac"])
    L(body.outputs[0], mix.inputs[1])
    L(gold.outputs[0], mix.inputs[2])
    L(mix.outputs[0], out.inputs["Surface"])
    aov = N("ShaderNodeOutputAOV")
    aov.aov_name = "relief"
    L(pattern, aov.inputs["Value"])
    return m


def hero(mats, base, relief):
    mat = relief_material(base, mats) if relief else material("plain ball", (0.82, 0.52, 0.18), 0.068, 0.98)
    ball = uv_sphere("hero ball", (0.0, 0.0, 0.0), RADIUS, mat, INDEX["ball"], seg=128, rings=64)
    ball.location = HERO                    # object coordinates centred on the ball for the relief
    cx, cy, cz = HERO
    cylinder("cap", (cx, cy), cz + RADIUS - 0.004, cz + RADIUS + 0.014, 0.011, mats["brass"], INDEX["hardware"])
    cylinder("hanger", (cx, cy), cz + RADIUS + 0.014, cz + RADIUS + 0.13, 0.0012, mats["brass"], INDEX["hardware"])
    return ball


def palette():
    m = dict(
        oak=material("oak", (0.142, 0.061, 0.019), 0.40),
        veneer=material("veneer", (0.20, 0.10, 0.045), 0.50),
        plaster=material("plaster", (0.54, 0.47, 0.36), 0.83),
        concrete=material("concrete", (0.275, 0.26, 0.225), 0.87),
        curtain=material("curtain", (0.42, 0.32, 0.22), 0.68),
        textile=material("textile", (0.55, 0.405, 0.265), 0.78),
        stone=material("stone", (0.105, 0.084, 0.063), 0.275),
        metal=material("metal", (0.038, 0.049, 0.063), 0.29, 0.72),
        brass=material("brass", (0.72, 0.41, 0.148), 0.25, 0.86),
        bronze=material("bronze", (0.19, 0.092, 0.031), 0.38, 0.62),
        bark=material("bark", (0.06, 0.04, 0.025), 0.8),
        asphalt=material("asphalt", (0.04, 0.04, 0.045), 0.6),
        city=material("city", (0.30, 0.34, 0.45), 0.9, emit=0.08),
        glass=material("glass", (0.95, 0.98, 1.0), 0.025, transmission=1.0),
        needle_deep=material("needle deep", (0.016, 0.048, 0.018), 0.72),
        needle_tips=material("needle tips", (0.038, 0.094, 0.05), 0.52),
        ornament=material("ornament gold", (0.82, 0.52, 0.18), 0.07, 0.98),
    )
    d = bpy.data.materials.new("diffuser")
    nt = d.node_tree
    p = nt.nodes.get("Principled BSDF")
    p.inputs["Base Color"].default_value = (0.9, 0.86, 0.8, 1)
    p.inputs["Roughness"].default_value = 0.6
    p.inputs["Transmission Weight"].default_value = 0.5
    m["diffuser"] = d
    return m


def setup(opt):
    bpy.ops.wm.read_factory_settings(use_empty=True)
    scene = bpy.context.scene
    scene.render.engine = "CYCLES"
    scene.cycles.device = "CPU"
    scene.cycles.samples = opt.samples
    scene.cycles.use_denoising = True
    scene.cycles.max_bounces = 4
    scene.cycles.diffuse_bounces = 2
    scene.cycles.glossy_bounces = 3
    scene.cycles.sample_clamp_indirect = 3.0
    scene.cycles.use_animated_seed = False
    scene.cycles.seed = opt.seed
    scene.render.use_persistent_data = True
    scene.render.resolution_x = opt.width
    scene.render.resolution_y = opt.width * 9 // 16
    scene.render.resolution_percentage = 100
    scene.render.fps = SPEC["fps"]
    scene.view_settings.view_transform = "AgX"
    scene.view_settings.look = "AgX - Medium High Contrast"
    scene.view_settings.exposure = float(CONT["exposure_ev"])
    world = bpy.data.worlds.new("Dusk")
    scene.world = world
    bg = world.node_tree.nodes.get("Background")
    bg.inputs[0].default_value = (0.12, 0.24, 0.49, 1.0)
    bg.inputs[1].default_value = 0.31
    world.lightgroup = "world"
    cam = bpy.data.cameras.new("check camera")
    cam.sensor_fit = "HORIZONTAL"
    cam.sensor_width = SPEC["camera"]["sensor"]
    cam.lens = SPEC["camera"]["lens"]
    cam.clip_start = opt.clip
    cam.dof.aperture_blades = 9
    obj = bpy.data.objects.new("check camera", cam)
    scene.collection.objects.link(obj)
    scene.camera = obj
    vl = scene.view_layers[0]
    vl.use_pass_object_index = True
    aov = vl.aovs.add()
    aov.name = "relief"
    aov.type = "VALUE"
    vl.lightgroups.add(name="world")
    return scene


def place_camera(scene, frame):
    """Camera of core/proof.py for one frame: pose() up to 287, the continuation after."""
    eye, forward, right, up, shift, lens = check.camera_any(frame)
    obj, cam = scene.camera, scene.camera.data
    obj.location = eye
    obj.rotation_euler = Vector(forward).to_track_quat("-Z", "Y").to_euler()
    cam.lens = lens
    cam.shift_x = shift
    if frame >= check.CLOSEUP["hold"]:
        u = (lens - SPEC["camera"]["lens"]) / (check.CLOSEUP["lens_end"] - SPEC["camera"]["lens"])
        cam.dof.use_dof = True
        cam.dof.focus_distance = math.dist(eye, HERO)
        cam.dof.aperture_fstop = 1.0 / (0.012 + 0.166 * u)
    else:
        cam.dof.use_dof = False
    bpy.context.view_layer.update()
    from bpy_extras.object_utils import world_to_camera_view
    p = world_to_camera_view(scene, obj, Vector(HERO))
    px = check.project_px(frame, HERO)
    err = math.hypot(p.x * check.WIDTH - px[0], (1 - p.y) * check.HEIGHT - px[1])
    assert err < 0.05, (frame, err)


def add_lamps(scene, plan, aimed=False):
    coll = bpy.data.collections.new("08-light " + plan)
    scene.collection.children.link(coll)
    report = dict(objects=[], skipped=[])
    items = check.PLANS[plan]("home", SPEC)
    if aimed:
        items = items + [glint.aimed_lamp()]
    made = light.create_lights(bpy, coll, items, report)
    vl = scene.view_layers[0]
    groups = {}
    for obj in made:
        name = "L" + obj.name.replace(" ", "_")
        obj.lightgroup = name
        if name not in vl.lightgroups:
            vl.lightgroups.add(name=name)
        groups[obj.name] = name
    return coll, groups, report


# ---------------------------------------------------------------- reading the result

def read_exr(path):
    """Uncompressed scanline OpenEXR (single or multi-part) -> {channel: float32 (h, w)}."""
    data = Path(path).read_bytes()
    magic, version = struct.unpack("<II", data[:8])
    if magic != 20000630:
        raise ValueError("not an OpenEXR file")
    multi = bool(version & 0x1000)
    pos, headers = 8, []
    while True:
        attrs = {}
        while True:
            end = data.index(b"\0", pos)
            name = data[pos:end].decode()
            pos = end + 1
            if not name:
                break
            end = data.index(b"\0", pos)
            kind = data[pos:end].decode()
            pos = end + 1
            size, = struct.unpack("<i", data[pos:pos + 4])
            pos += 4
            attrs[name] = (kind, data[pos:pos + size])
            pos += size
        if not attrs:
            break
        headers.append(attrs)
        if not multi:
            break
    parts = []
    for h in headers:
        if h["compression"][1] != b"\0":
            raise ValueError("only uncompressed EXR is read here")
        x0, y0, x1, y1 = struct.unpack("<iiii", h["dataWindow"][1])
        raw, q, chans = h["channels"][1], 0, []
        while raw[q] != 0:
            e = raw.index(b"\0", q)
            cn = raw[q:e].decode()
            q = e + 1
            pt, = struct.unpack("<i", raw[q:q + 4])
            q += 16
            chans.append((cn, pt))
        n = struct.unpack("<i", h["chunkCount"][1])[0] if "chunkCount" in h else (y1 - y0 + 1)
        parts.append((x1 - x0 + 1, y1 - y0 + 1, y0, chans, n))
    pos += 8 * sum(p[4] for p in parts)
    arrays = {(i, cn): np.zeros((hh, w), np.float32) for i, (w, hh, _, chans, _) in enumerate(parts) for cn, _ in chans}
    for _ in range(sum(p[4] for p in parts)):
        part = 0
        if multi:
            part, = struct.unpack("<i", data[pos:pos + 4])
            pos += 4
        w, hh, y0, chans, _ = parts[part]
        y, size = struct.unpack("<ii", data[pos:pos + 8])
        pos += 8
        body = data[pos:pos + size]
        pos += size
        per_line = sum(w * (4 if pt == 2 else 2) for _, pt in chans)
        q = 0
        for row in range(size // per_line):
            for cn, pt in chans:
                dt, bpp = (np.float32, 4) if pt == 2 else (np.float16, 2)
                arrays[(part, cn)][y - y0 + row] = np.frombuffer(body, dt, w, q).astype(np.float32)
                q += w * bpp
    return {cn: a for (_, cn), a in arrays.items()}


def read_png_rgb(path):
    w, h, rows = check.read_png(path)
    return np.array(rows, dtype=np.uint8).reshape(h, w, 3)


def disc_maps(frame, width, height):
    """Per pixel: rho (angle to the ball centre over its angular radius) and y_n, as glint.Disc."""
    disc = glint.Disc(frame)
    eye, forward, right, up, shift, lens = check.camera_any(frame)
    s = SPEC["camera"]["sensor"] / lens
    xs = (np.arange(width) + 0.5) / width
    ys = (np.arange(height) + 0.5) / height
    u, v = np.meshgrid(xs, ys)
    f, r, w_up = (np.array(x) for x in (forward, right, up))
    d = (f[None, None, :] + s * ((u - 0.5 + shift)[..., None] * r[None, None, :]
                                 + ((0.5 - v) * height / width)[..., None] * w_up[None, None, :]))
    d /= np.linalg.norm(d, axis=-1, keepdims=True)
    wv = np.array(disc.w)
    c = np.clip(d @ wv, -1.0, 1.0)
    rho = np.arccos(c) / disc.alpha
    t = d - c[..., None] * wv
    yn = (t @ np.array(disc.ey)) / max(1e-12, math.sin(disc.alpha)) * (np.arccos(c) / np.maximum(np.linalg.norm(t, axis=-1), 1e-12)) * math.sin(disc.alpha) / disc.alpha
    xn = (t @ np.array(disc.ex)) * (np.arccos(c) / np.maximum(np.linalg.norm(t, axis=-1), 1e-12)) / disc.alpha
    return disc, rho, xn, yn


def grey(png):
    r, g, b = (png[..., i].astype(np.int64) for i in range(3))
    return (r * 19595 + g * 38470 + b * 7471 + 0x8000) >> 16


def lum(rgb):
    return 0.2126 * rgb[..., 0] + 0.7152 * rgb[..., 1] + 0.0722 * rgb[..., 2]


def measure(frame, png_path, exr_path, groups, index_override=None):
    png = read_png_rgb(png_path)
    h, w = png.shape[:2]
    ch = read_exr(exr_path)
    if index_override is not None:
        ch["ViewLayer.Object Index.X"] = index_override

    def rgb(prefix):
        return np.stack([ch[f"ViewLayer.{prefix}.{c}"] for c in "RGB"], axis=-1)

    disc, rho, xn, yn = disc_maps(frame, w, h)
    g = grey(png)
    index = np.rint(ch["ViewLayer.Object Index.X"]).astype(int) if "ViewLayer.Object Index.X" in ch else None
    ball = rho <= 1.0
    core = ball & (rho <= glint.CORE)
    upper = ball & (yn >= glint.UPPER)
    protected = core | upper
    band = ball & (rho >= glint.BAND[0]) & (rho <= glint.BAND[1]) & ~upper
    clipped_any = (png >= 250).any(axis=-1)
    k = w / check.WIDTH
    out = dict(frame=frame, disc_px=disc.radius_px * k, centre_px=(disc.centre_px[0] * k, disc.centre_px[1] * k),
               ball_px=int(ball.sum()))
    out["centre_median"] = float(np.median(g[core])) if core.any() else None
    out["upper_median"] = float(np.median(g[upper])) if upper.any() else None
    out["ball_median"] = float(np.median(g[ball])) if ball.any() else None
    out["ball_clipped"] = float((g[ball] >= 250).mean()) if ball.any() else None
    out["ball_clipped_any"] = float(clipped_any[ball].mean()) if ball.any() else None
    out["protected_clipped"] = float((g[protected] >= 250).mean()) if protected.any() else None
    out["peak_grey"] = int(g[ball].max()) if ball.any() else None
    if frame == 279:
        x0, x1, y0, y1 = REGION_279["tree"]
        reg = g[y0:y1 + 1, x0:x1 + 1]
        out["tree_region_below_12"] = float((reg < 12).mean())
        cx, cy, r = REGION_279["ball"]
        yy, xx = np.mgrid[0:h, 0:w]
        circ = (xx - cx) ** 2 + (yy - cy) ** 2 <= r * r
        out["review_ball_median"] = float(np.median(g[circ]))
    # Per lamp: its share of light inside the ball that falls in the protected zones.
    shares = {}
    for name, lg in groups.items():
        key = f"ViewLayer.Combined_{lg}.R"
        if key not in ch:
            continue
        l = lum(rgb(f"Combined_{lg}"))
        tot = float(l[ball].sum())
        if tot <= 1e-9:
            continue
        shares[name] = dict(total=tot, protected=float(l[protected].sum()) / tot, band=float(l[band].sum()) / tot,
                            peak=float(l[ball].max()))
        if name in ("08_ball_rim", "08_ball_warm", "08_test_aimed"):
            wts = np.where(ball, l, 0.0)
            yy, xx = np.mgrid[0:h, 0:w]
            s = wts.sum()
            core_px = ball & (l > 0.5 * l[ball].max())
            out.setdefault("glint", {})[name] = dict(
                px=(float((wts * (xx + 0.5)).sum() / s), float((wts * (yy + 0.5)).sum() / s)),
                rho=float((wts * rho).sum() / s), yn=float((wts * yn).sum() / s),
                pass_peak=float(l[ball].max()), grey_peak=int(g[core_px].max()) if core_px.any() else None,
                grey_median=float(np.median(g[core_px])) if core_px.any() else None, px_count=int(core_px.sum()),
                protected_share=float(l[protected].sum()) / max(1e-12, s))
    out["lamps"] = shares
    if "08_ball_warm" in groups and f"ViewLayer.Combined_{groups['08_ball_warm']}.R" in ch:
        lw = lum(rgb(f"Combined_{groups['08_ball_warm']}"))
        phi = np.degrees(np.arctan2(yn, xn)) % 360.0
        sector = ball & (phi >= 190.0) & (phi <= 235.0)
        bins = (0.55, 0.60, 0.65, 0.70, 0.75, 0.80, 0.85)
        out["warm_profile"] = [float(lw[sector & (rho >= a) & (rho < b)].mean()) if (sector & (rho >= a) & (rho < b)).any()
                               else None for a, b in zip(bins, bins[1:])]
    if index is not None:
        needles = (index == INDEX["deep"]) | (index == INDEX["tips"])
        near = needles & (rho > 1.05) & (rho < 3.0)
        out["needle_median"] = float(np.median(g[needles])) if needles.any() else None
        out["near_needle_median"] = float(np.median(g[near])) if near.any() else None
        out["near_needle_px"] = int(near.sum())
        comb = rgb("Combined")
        tips = (index == INDEX["tips"]) & (rho > 1.05) & (rho < 3.0)
        if tips.any():
            c = comb[tips]
            out["near_tips_blue_red"] = float(c[:, 2].sum() / max(1e-9, c[:, 0].sum()))
        deep = (index == INDEX["deep"]) & (rho > 1.05) & (rho < 3.0)
        if deep.any():
            c = comb[deep]
            out["near_deep_blue_red"] = float(c[:, 2].sum() / max(1e-9, c[:, 0].sum()))
    out["core_glare"] = float((g[core] > 200).mean()) if core.any() else None
    if "ViewLayer.relief.X" in ch:
        out["relief"] = relief_contrast(g, ch["ViewLayer.relief.X"], core, upper)
    # Curvature gradient: grey along rho in the lower-left quarter outside the protected
    # zones and inside the rim band (where the warm gradient and the rim line live).
    side = ball & (xn < 0) & (yn < glint.UPPER) & (rho > glint.CORE)
    bins = (0.55, 0.65, 0.75, 0.85, 0.95, 1.0)
    out["left_profile"] = [float(np.median(g[side & (rho >= a) & (rho < b)])) if (side & (rho >= a) & (rho < b)).any()
                           else None for a, b in zip(bins, bins[1:])]
    comb = rgb("Combined")
    sel = side & (rho < 0.85)
    if sel.any():
        c = comb[sel]
        out["left_red_blue"] = float(c[:, 0].sum() / max(1e-9, c[:, 2].sum()))
    return out


def relief_contrast(g, mask, core, upper, tile=12):
    """Local contrast of the calibration relief: in each 12 px tile of the central zone with
    enough relief and body pixels, mean grey of the relief minus that of the body; the
    median absolute difference is the pattern contrast (grey levels), robust to a global
    shift of the reflection. Glare and clipping are counted on the relief pixels."""
    rel, base = core & (mask > 0.5), core & (mask < 0.02)
    h, w = g.shape
    diffs, up, clean, glare = [], [], [], 0
    ys, xs = np.nonzero(core)
    if not len(ys):
        return None
    for y0 in range(ys.min(), ys.max() + 1, tile):
        for x0 in range(xs.min(), xs.max() + 1, tile):
            r = rel[y0:y0 + tile, x0:x0 + tile]
            b = base[y0:y0 + tile, x0:x0 + tile]
            if r.sum() >= 8 and b.sum() >= 8:
                gg = g[y0:y0 + tile, x0:x0 + tile]
                d = float(gg[r].mean() - gg[b].mean())
                diffs.append(d)
                if gg[r | b].max() > 200:
                    glare += 1
                else:
                    clean.append(d)
                if upper[y0:y0 + tile, x0:x0 + tile].mean() > 0.5:
                    up.append(d)
    if not diffs:
        return dict(tiles=0)
    out = dict(tiles=len(diffs), contrast=float(np.median(np.abs(diffs))), signed=float(np.median(diffs)),
               clean_contrast=float(np.median(np.abs(clean))) if clean else None, glare_tiles=glare / len(diffs),
               grey_relief=float(np.median(g[rel])), grey_base=float(np.median(g[base])),
               relief_glare=float((g[rel] > 200).mean()), relief_clipped=float((g[core & (mask > 0.02)] >= 250).mean()))
    if up:
        out.update(upper_tiles=len(up), upper_contrast=float(np.median(np.abs(up))))
    return out


def _plain(v):
    """numpy scalars and arrays to plain Python for JSON."""
    if isinstance(v, dict):
        return {k: _plain(x) for k, x in v.items()}
    if isinstance(v, (list, tuple)):
        return [_plain(x) for x in v]
    if isinstance(v, np.generic):
        return v.item()
    return v


def render_frame(scene, frame, stem, keep_exr=False):
    scene.frame_set(frame)
    place_camera(scene, frame)
    t = time.monotonic()
    bpy.ops.render.render(write_still=False)
    img = bpy.data.images["Render Result"]
    st = scene.render.image_settings
    st.media_type = "IMAGE"
    st.file_format = "PNG"
    st.color_mode = "RGB"
    st.color_depth = "8"
    img.save_render(str(stem.with_suffix(".png")), scene=scene)
    st.media_type = "MULTI_LAYER_IMAGE"
    st.file_format = "OPEN_EXR_MULTILAYER"
    st.exr_codec = "NONE"
    st.color_depth = "32"
    img.save_render(str(stem.with_suffix(".exr")), scene=scene)
    return time.monotonic() - t


def mask_index(scene, frame, stem):
    """Object index seen without the facade glass (the index pass stops at the first surface,
    so through the glass it shows the glass). One sample, no denoiser; the beauty is untouched."""
    glass = bpy.data.objects.get("facade glass")
    cyc = scene.cycles
    keep = (cyc.samples, cyc.use_denoising, glass.hide_render)
    cyc.samples, cyc.use_denoising, glass.hide_render = 1, False, True
    try:
        render_frame(scene, frame, stem)
        index = read_exr(stem.with_suffix(".exr"))["ViewLayer.Object Index.X"]
    finally:
        cyc.samples, cyc.use_denoising, glass.hide_render = keep
        for suffix in (".exr", ".png"):
            stem.with_suffix(suffix).unlink(missing_ok=True)
    return index


def outside(frame):
    return check.camera_any(frame)[0][1] < CONT.get("glass_y", (-0.012, 0.012))[1]


def run(opt):
    out = Path(opt.out).resolve()
    out.mkdir(parents=True, exist_ok=True)
    results = {}
    for plan in opt.plans:
        scene = setup(opt)
        mats = palette()
        rng = random.Random(8)
        room(mats)
        needles = spruce(mats, rng)
        hero(mats, opt.base, not opt.no_relief)
        coll, groups, report = add_lamps(scene, plan, aimed=opt.aimed)
        tag = plan + (("-" + opt.tag) if opt.tag else "")
        folder = out / tag
        folder.mkdir(exist_ok=True)
        if opt.save_blend:
            bpy.ops.wm.save_as_mainfile(filepath=str(folder / "scene.blend"), compress=True)
        print(f"BUILT {tag}: {len(scene.objects)} objects, {needles} needles, lamps {list(groups)}, "
              f"skipped {sorted(set(report['skipped']))}", flush=True)
        rows = []
        for f in opt.frames:
            stem = folder / f"{f:04d}"
            took = render_frame(scene, f, stem)
            index = mask_index(scene, f, folder / f"{f:04d}-mask") if outside(f) else None
            row = _plain(measure(f, stem.with_suffix(".png"), stem.with_suffix(".exr"), groups, index))
            row["mask"] = "index without the glass" if index is not None else "index"
            row["seconds"] = round(took, 1)
            rows.append(row)
            print("FRAME", tag, f, json.dumps({k: v for k, v in row.items() if k != "lamps"}), flush=True)
            if not opt.keep_exr:
                stem.with_suffix(".exr").unlink()
        if opt.repeat:
            again = []
            for f in reversed(opt.frames):
                stem = folder / f"{f:04d}-again"
                render_frame(scene, f, stem)
                a = read_png_rgb(folder / f"{f:04d}.png").astype(int)
                b = read_png_rgb(stem.with_suffix(".png")).astype(int)
                again.append(dict(frame=f, max_abs=int(np.abs(a - b).max()), differing=int((a != b).any(axis=-1).sum())))
                stem.with_suffix(".exr").unlink()
            print("REPEAT", tag, json.dumps(again), flush=True)
            results[tag + ":repeat"] = again
        results[tag] = rows
    meta = dict(samples=opt.samples, width=opt.width, seed=opt.seed, base=opt.base, relief=not opt.no_relief, clip=opt.clip,
                aimed=opt.aimed, blender=bpy.app.version_string, exposure=CONT["exposure_ev"],
                look="AgX - Medium High Contrast", camera="core/extension.py" if check.EXTENSION else "brief formula")
    path = out / ("measure" + (("-" + opt.tag) if opt.tag else "") + ".json")
    path.write_text(json.dumps(dict(meta=meta, results=results), indent=1))
    print("WROTE", path, flush=True)
    return results


if __name__ == "__main__":
    argv = sys.argv[sys.argv.index("--") + 1:] if "--" in sys.argv else sys.argv[1:]
    run(parse(argv))
