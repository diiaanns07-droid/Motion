"""Check unit 07 inside Blender (4.2 or newer, target 5.2 LTS). Run from the repository root:

    blender -b --factory-startup --python-exit-code 1 --python units/07-materials/blender_check.py
    blender -b --factory-startup --python-exit-code 1 --python units/07-materials/blender_check.py -- --render
    blender -b --factory-startup --python-exit-code 1 --python units/07-materials/blender_check.py -- --sequence

The first form inspects data only: keys, types, outputs, links, roughness,
external data, repeat calls and untouched scene settings. With --render it
also builds a throw-away swatch scene and writes a Cycles render to
build/07-materials/blender_swatches.png (local output, never committed).
With --sequence (round 4) it renders frames 170..176 forward and backward at
960x540, AgX, the spec exposure, one seed: the island of unit 06 (top slab,
waterfall panel, 4 mm edge round) in front of unit-05-like veneer panels, and
prints the frame-to-frame change in a veneer and an island window.
"""
import importlib.util
import json
import math
import sys
from pathlib import Path

import bpy

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
EXTERNAL = {"ShaderNodeTexImage", "ShaderNodeTexEnvironment", "ShaderNodeTexIES", "ShaderNodeScript",
            "ShaderNodeTexPointDensity", "ShaderNodeGroup", "ShaderNodeTexSky", "ShaderNodeUVMap",
            "ShaderNodeTexCoord", "ShaderNodeObjectInfo"}       # attributes are checked by name below


def load_library():
    loader = importlib.util.spec_from_file_location("unit07_materials", HERE / "materials.py")
    module = importlib.util.module_from_spec(loader)
    loader.loader.exec_module(module)
    return module


def scene_state():
    scene = bpy.context.scene
    view = scene.view_settings
    world = scene.world
    return {
        "engine": scene.render.engine,
        "fps": (scene.render.fps, scene.render.fps_base),
        "view": (view.view_transform, view.look, round(view.exposure, 6), round(view.gamma, 6)),
        "display": scene.display_settings.display_device,
        "world": (world.name, len(world.node_tree.nodes) if world.node_tree else 0) if world else None,
        "counts": {name: len(getattr(bpy.data, name)) for name in (
            "objects", "lights", "cameras", "worlds", "images", "node_groups", "collections", "scenes", "texts")},
    }


def check(lib, spec):
    problems = []
    before = scene_state()
    first = lib.make_materials(bpy, spec)
    second = lib.make_materials(bpy, spec)
    after = scene_state()
    if before != after:
        problems.append("scene or other data changed: %r -> %r" % (before, after))
    if list(first) != list(spec["materials"]):
        problems.append("keys %r differ from spec %r" % (list(first), spec["materials"]))
    for key, mat in first.items():
        if not isinstance(mat, bpy.types.Material):
            problems.append("%s: not a Material" % key)
            continue
        if second[key].as_pointer() != mat.as_pointer():
            problems.append("%s: repeat call returned another datablock" % key)
        tree = mat.node_tree
        outputs = [n for n in tree.nodes if n.bl_idname == "ShaderNodeOutputMaterial"]
        if len(outputs) != 1 or not outputs[0].is_active_output or not outputs[0].inputs["Surface"].is_linked:
            problems.append("%s: needs one active Material Output with Surface linked" % key)
        for link in tree.links:
            usable = getattr(link.from_socket, "enabled", True) and getattr(link.to_socket, "enabled", True)
            if not link.is_valid or link.is_muted or not usable:
                problems.append("%s: bad link %s.%s -> %s.%s" % (key, link.from_node.name, link.from_socket.name,
                                                                link.to_node.name, link.to_socket.name))
        external = {n.bl_idname for n in tree.nodes} & EXTERNAL
        if external:
            problems.append("%s: external or object-dependent nodes %s" % (key, sorted(external)))
        low, high = lib.ROUGHNESS[key]
        rough = tree.nodes["07_bsdf"].inputs["Roughness"]
        if rough.is_linked:
            src = rough.links[0].from_node
            ok = (src.bl_idname == "ShaderNodeMapRange" and src.clamp
                  and math.isclose(src.inputs["To Min"].default_value, low, abs_tol=1e-6)
                  and math.isclose(src.inputs["To Max"].default_value, high, abs_tol=1e-6))
        else:
            ok = low - 1e-6 <= rough.default_value <= high + 1e-6
        if not ok:
            problems.append("%s: roughness not limited to %s..%s" % (key, low, high))
        for node in tree.nodes:
            if node.bl_idname == "ShaderNodeAttribute" and (
                    node.attribute_type != "GEOMETRY" or node.attribute_name not in ("05_element", "05_rand", "UVMap")):
                problems.append("%s: unexpected attribute read %r" % (key, node.attribute_name))
        print("07 check %-9s %3d nodes %3d links  roughness %.2f..%.2f"
              % (key, len(tree.nodes), len(tree.links), low, high))
    glass = first["glass"].node_tree
    if not any(n.bl_idname == "ShaderNodeLightPath" for n in glass.nodes) or \
            not glass.nodes["07_bsdf"].inputs["Color"].is_linked:
        problems.append("glass: reflection is not limited to camera and glossy rays")
    # Round 3: the pane fades for a camera closer than NEAR_FADE (view depth), nothing else.
    depth = [l for n in glass.nodes if n.bl_idname == "ShaderNodeCameraData"
             for s_ in n.outputs for l in s_.links if s_.name == "View Z Depth"]
    if lib.VERSION >= 3 and not depth:
        problems.append("glass: no close-camera fade on View Z Depth")
    # Round 4: no texture reads the camera; the island vein is drawn around the real edge.
    for key, mat in first.items():
        if key != "glass" and lib.VERSION >= 4 and any(
                n.bl_idname == "ShaderNodeCameraData" for n in mat.node_tree.nodes):
            problems.append("%s: a texture reads the camera" % key)
    if lib.VERSION >= 4 and not any(n.label == "distance from the island edge"
                                    for n in first["stone"].node_tree.nodes):
        problems.append("stone: the island vein is not drawn around the island edge")
    # A material saved by round 1 is rebuilt in place, keeping its datablock.
    stone = first["stone"]
    pointer, stone["motion_version"] = stone.as_pointer(), 1
    again = lib.make_materials(bpy, spec)["stone"]
    if again.as_pointer() != pointer or again.get("motion_version") != lib.VERSION:
        problems.append("stone: an older version was not rebuilt in place")
    return first, problems


def _object(scene, name, mesh, material):
    mesh.materials.append(material)
    obj = bpy.data.objects.new(name, mesh)
    scene.collection.objects.link(obj)
    return obj


def _quad(name, corners):
    mesh = bpy.data.meshes.new(name)
    mesh.from_pydata(corners, [], [(0, 1, 2, 3)])
    mesh.update()
    return mesh


def _sphere(name, center, radius, segments=48, rings=24):
    cx, cy, cz = center
    verts = [(cx, cy, cz - radius)]
    for r in range(1, rings):
        theta = math.pi * r / rings
        for s in range(segments):
            phi = 2 * math.pi * s / segments
            verts.append((cx + radius * math.sin(theta) * math.cos(phi),
                          cy + radius * math.sin(theta) * math.sin(phi), cz - radius * math.cos(theta)))
    verts.append((cx, cy, cz + radius))
    faces = [(0, 1 + (s + 1) % segments, 1 + s) for s in range(segments)]
    for r in range(rings - 2):
        a, b = 1 + r * segments, 1 + (r + 1) * segments
        faces += [(a + s, a + (s + 1) % segments, b + (s + 1) % segments, b + s) for s in range(segments)]
    top, last = len(verts) - 1, 1 + (rings - 2) * segments
    faces += [(last + s, last + (s + 1) % segments, top) for s in range(segments)]
    mesh = bpy.data.meshes.new(name)
    mesh.from_pydata(verts, [], faces)
    for poly in mesh.polygons:
        poly.use_smooth = True
    mesh.update()
    return mesh


def _parts_floor(name, x0, y0, material):
    """Five boards along Y with unit 05 style face attributes and a metre UVMap."""
    verts, faces, ids, rands, uvs = [], [], [], [], []
    for i in range(5):
        for j, (y_lo, y_hi) in enumerate(((0.0, 0.33), (0.335, 0.8))):
            a, b = x0 - 0.5 + i * 0.2, x0 - 0.5 + i * 0.2 + 0.196
            base = len(verts)
            corners = [(a, y0 + y_lo, 0.001), (b, y0 + y_lo, 0.001), (b, y0 + y_hi, 0.001), (a, y0 + y_hi, 0.001)]
            verts += corners
            faces.append((base, base + 1, base + 2, base + 3))
            ids.append(1 + i * 2 + j)
            rands.append(((i * 7 + j * 3) % 10) / 10.0 + 0.05)
            uvs += [c for v in corners for c in (v[0] + 3.1 * i, v[1] + 1.7 * j)]
    mesh = bpy.data.meshes.new(name)
    mesh.from_pydata(verts, [], faces)
    layer = mesh.uv_layers.new(name="UVMap")
    try:
        layer.uv.foreach_set("vector", uvs)
    except AttributeError:
        layer.data.foreach_set("uv", uvs)
    mesh.attributes.new(name="05_element", type="INT", domain="FACE").data.foreach_set("value", ids)
    mesh.attributes.new(name="05_rand", type="FLOAT", domain="FACE").data.foreach_set("value", rands)
    mesh.update()
    return mesh


def render_swatches(mats, path):
    """Throw-away scene: per material a 1 m wall panel, a floor piece and a sphere."""
    scene = bpy.data.scenes.new("07_swatches")
    scene.render.engine = "CYCLES"
    scene.cycles.samples = 64
    scene.render.resolution_x, scene.render.resolution_y = 1792, 512
    scene.render.resolution_percentage = 100
    scene.view_settings.view_transform = "AgX"
    world = bpy.data.worlds.new("07_swatch_world")
    if getattr(world, "use_nodes", True) is False:
        world.use_nodes = True          # before 5.x the tree is created on demand
    background = next(n for n in world.node_tree.nodes if n.bl_idname == "ShaderNodeBackground")
    background.inputs["Color"].default_value = (0.03, 0.035, 0.045, 1.0)
    scene.world = world
    keys = list(mats)
    for i, key in enumerate(keys):
        x = i * 1.2
        panel = mats[key]
        floor = mats["parquet"] if key in ("oak", "textile", "glass") else mats[key]
        _object(scene, "07_panel_" + key, _quad("07_panel_" + key, [(x - 0.5, 0, 0.1), (x + 0.5, 0, 0.1),
                                                                     (x + 0.5, 0, 1.1), (x - 0.5, 0, 1.1)]), panel)
        _object(scene, "07_floor_" + key, _quad("07_floor_" + key, [(x - 0.5, -0.8, 0), (x + 0.5, -0.8, 0),
                                                                     (x + 0.5, 0, 0), (x - 0.5, 0, 0)]), floor)
        _object(scene, "07_ball_" + key, _sphere("07_ball_" + key, (x, -0.45, 0.24), 0.22), mats[key])
        if key == "parquet":     # boards that carry unit 05 attributes: no painted seams expected
            _object(scene, "07_parts_parquet", _parts_floor("07_parts_parquet", x, -1.7, mats[key]), mats[key])
        if key == "glass":       # something to see through the pane
            _object(scene, "07_behind_glass", _quad("07_behind_glass", [(x - 0.5, 0.4, 0.1), (x + 0.5, 0.4, 0.1),
                                                                        (x + 0.5, 0.4, 1.1), (x - 0.5, 0.4, 1.1)]),
                    mats["stone"])
    center = (len(keys) - 1) * 1.2 / 2
    cam_data = bpy.data.cameras.new("07_swatch_camera")
    cam_data.type = "ORTHO"
    cam_data.ortho_scale = len(keys) * 1.2 + 0.2
    camera = bpy.data.objects.new("07_swatch_camera", cam_data)
    camera.location = (center, -6.0, 1.6)
    camera.rotation_euler = (math.radians(80), 0.0, 0.0)
    scene.collection.objects.link(camera)
    scene.camera = camera
    lamp = bpy.data.lights.new("07_swatch_key", type="AREA")
    lamp.energy, lamp.size = 600.0, 3.0
    key_light = bpy.data.objects.new("07_swatch_key", lamp)
    key_light.location = (center - 1.5, -3.0, 4.0)
    key_light.rotation_euler = (math.radians(41.4), 0.0, 0.0)
    scene.collection.objects.link(key_light)
    path.parent.mkdir(parents=True, exist_ok=True)
    scene.render.filepath = str(path)
    bpy.ops.render.render(write_still=True, scene=scene.name)
    print("07 swatches written to", path)


def _box(name, lo, hi, material, bevel=0.0, attrs=None):
    x0, y0, z0 = lo
    x1, y1, z1 = hi
    verts = [(x0, y0, z0), (x1, y0, z0), (x1, y1, z0), (x0, y1, z0), (x0, y0, z1), (x1, y0, z1), (x1, y1, z1), (x0, y1, z1)]
    faces = [(0, 3, 2, 1), (4, 5, 6, 7), (0, 1, 5, 4), (1, 2, 6, 5), (2, 3, 7, 6), (3, 0, 4, 7)]
    mesh = bpy.data.meshes.new(name)
    mesh.from_pydata(verts, [], faces)
    if attrs:
        layer = mesh.uv_layers.new(name="UVMap")
        uvs = [c for f in faces for i in f for c in (verts[i][0] + attrs[2], verts[i][2] + attrs[2])]
        try:
            layer.uv.foreach_set("vector", uvs)
        except AttributeError:
            layer.data.foreach_set("uv", uvs)
        mesh.attributes.new(name="05_element", type="INT", domain="FACE").data.foreach_set("value", [attrs[0]] * 6)
        mesh.attributes.new(name="05_rand", type="FLOAT", domain="FACE").data.foreach_set("value", [attrs[1]] * 6)
    mesh.update()
    obj = bpy.data.objects.new(name, mesh)
    mesh.materials.append(material)
    if bevel:
        mod = obj.modifiers.new("07_round", "BEVEL")
        mod.width, mod.segments = bevel, 2
    return obj


def render_sequence(mats, spec, out):
    """Frames 170..176 and back: island edge and veneer in motion (round 4 acceptance)."""
    sys.path.insert(0, str(ROOT / "core"))
    import contract
    import numpy as np
    scene = bpy.data.scenes.new("07_sequence")
    scene.render.engine = "CYCLES"
    scene.cycles.samples, scene.cycles.seed, scene.cycles.use_animated_seed = 64, 7, False
    scene.render.resolution_x, scene.render.resolution_y, scene.render.resolution_percentage = 960, 540, 100
    scene.view_settings.view_transform = "AgX"
    scene.view_settings.exposure = spec.get("continuity", {}).get("exposure_ev", -1.05)
    world = bpy.data.worlds.new("07_sequence_world")
    if getattr(world, "use_nodes", True) is False:
        world.use_nodes = True
    next(n for n in world.node_tree.nodes if n.bl_idname == "ShaderNodeBackground").inputs[
        "Color"].default_value = (0.20, 0.21, 0.23, 1.0)
    scene.world = world
    isl = dict({"x": [-3.5, -0.9], "y": [3.0, 4.3], "top_z": 0.92}, **spec.get("continuity", {}).get("island", {}))
    (x0, x1), (y0, y1), top = isl["x"], isl["y"], isl["top_z"]
    parts = [_box("07_island_top", (x0, y0, top - 0.06), (x1 - 0.062, y1, top), mats["stone"], 0.004),
             _box("07_island_end", (x1 - 0.06, y0, 0.0), (x1, y1, top), mats["stone"], 0.004),
             _box("07_floor", (-6.0, 0.0, -0.02), (6.0, 5.6, 0.0), mats["parquet"])]
    for k in range(12):                     # veneer panels, 0.56 m pitch from x = 6.0, ids rising right
        a = 6.0 - (k + 1) * 0.56
        parts.append(_box("07_veneer_%d" % k, (a + 0.004, 5.6, 0.0), (a + 0.556, 5.62, 2.8), mats["oak"],
                          attrs=(40 - k, ((k * 37) % 100) / 100.0, 3.1 * k)))
    for obj in parts:
        scene.collection.objects.link(obj)
    lamp = bpy.data.lights.new("07_sequence_key", type="AREA")
    lamp.energy, lamp.size = 900.0, 2.5
    key_light = bpy.data.objects.new("07_sequence_key", lamp)
    key_light.location = (-1.0, 2.0, 2.9)
    scene.collection.objects.link(key_light)
    cam = bpy.data.cameras.new("07_sequence_camera")
    cam.sensor_fit, cam.sensor_width, cam.lens = "HORIZONTAL", spec["camera"]["sensor"], spec["camera"]["lens"]
    camera = bpy.data.objects.new("07_sequence_camera", cam)
    camera.rotation_euler = (math.pi / 2, 0.0, 0.0)
    scene.collection.objects.link(camera)
    scene.camera = camera
    out.mkdir(parents=True, exist_ok=True)
    frames = list(range(170, 177))
    images = {}
    for direction, order in (("forward", frames), ("backward", frames[::-1])):
        for f in order:
            x, y, z, shift = contract.pose(f)
            camera.location, cam.shift_x = (x, y, z), shift
            scene.frame_set(f)
            scene.render.filepath = str(out / ("seq_%s_%03d.png" % (direction, f)))
            bpy.ops.render.render(write_still=True, scene=scene.name)
            img = bpy.data.images.load(scene.render.filepath)
            px = np.array(img.pixels[:]).reshape(540, 960, 4)[::-1, :, :3] @ [0.2126, 0.7152, 0.0722]
            images[(direction, f)] = px
            bpy.data.images.remove(img)
    windows = {"veneer": (slice(270, 330), slice(510, 630)), "island end face": (slice(380, 480), slice(120, 240))}
    for name, (rows, cols) in windows.items():
        steps = [float(np.abs(images[("forward", b)][rows, cols] - images[("forward", a)][rows, cols]).mean())
                 for a, b in zip(frames, frames[1:])]
        same = max(float(np.abs(images[("forward", f)] - images[("backward", f)]).max()) for f in frames)
        print("07 sequence %-15s mean change per frame %s; forward vs backward max %.4f" % (
            name, " ".join("%.4f" % v for v in steps), same))
    print("07 sequence frames written to", out)


def main():
    argv = sys.argv[sys.argv.index("--") + 1:] if "--" in sys.argv else []
    print("07 check: Blender", bpy.app.version_string)
    spec = json.loads((ROOT / "spec" / "shot.json").read_text(encoding="utf8"))
    lib = load_library()
    mats, problems = check(lib, spec)
    for problem in problems:
        print("07 FAIL", problem)
    if problems:
        raise SystemExit(1)
    print("07 PASS data checks for %d materials" % len(mats))
    if "--render" in argv:
        render_swatches(mats, ROOT / "build" / "07-materials" / "blender_swatches.png")
    if "--sequence" in argv:
        render_sequence(mats, spec, ROOT / "build" / "07-materials" / "sequence")


main()
