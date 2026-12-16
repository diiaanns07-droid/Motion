"""Shared projection, time and source plug-in contract, with no Blender dependency."""
import importlib.util
import json
import math
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SPEC = json.loads((ROOT / "spec/shot.json").read_text(encoding="utf8"))
UNITS = ["01-layout","02-facade","03-skyline","04-street","05-shell","06-furniture","07-materials","08-light","09-winter","10-drawing","11-player","12-sound"]


def pose(frame):
    """Return x, y, z and horizontal lens shift. Camera points along +Y."""
    c = SPEC["camera"]
    t = min(1.0, max(0.0, (frame - 1) / (SPEC["frames"] - 1)))
    u = t - 0.72 * math.sin(2 * math.pi * t) / (2 * math.pi)
    x = 7.96 * (u - 0.5)
    return x, c["y"] + 0.12 * math.sin(math.pi*t)**2, c["z"] + 0.042*math.sin(math.pi*t), -0.047*x


def screen_x(frame, edge):
    """Normalized horizontal position on the sensor. Camera has zero roll and yaw."""
    x, y, _, shift = pose(frame)
    c = SPEC["camera"]
    return 0.5 - shift + (edge - x) * c["lens"] / (-y * c["sensor"])


def spans(frame):
    edges = SPEC["panes"]["edges"]
    cuts = [0.0] + [min(1.0,max(0.0,screen_x(frame,e))) for e in edges[1:-1]] + [1.0]
    return {s:(a,b) for s,a,b in zip(SPEC["panes"]["states"], cuts, cuts[1:]) if b > a}


def car_origin(frame, spec=SPEC):
    """Single world-space trajectory for the car body and audio source."""
    p = spec["continuity"]["street"]
    dt = (frame - 1) / spec["fps"]
    return (p["car_x_frame1"] + p["direction"] * p["speed_kmh"] * dt / 3.6,
            p["lane_y"], p["road_z"])


def project(frame, point, mirror=False, aspect=16/9):
    """Normalized image UV from top left. Mirror reflects a point in the y=0 pane."""
    x, y, z, shift = pose(frame)
    px, py, pz = point
    depth = (-py if mirror else py) - y
    if depth <= 0:
        raise ValueError("Point is behind the camera")
    scale = SPEC["camera"]["lens"] / (depth * SPEC["camera"]["sensor"])
    return 0.5 - shift + (px - x) * scale, 0.5 - (pz - z) * scale * aspect


def load_unit(number, filename="build.py"):
    folder = ROOT / "units" / UNITS[number - 1]
    path = folder / filename
    if not path.exists():
        return None
    loader = importlib.util.spec_from_file_location("unit_%02d" % number, path)
    module = importlib.util.module_from_spec(loader)
    loader.loader.exec_module(module)
    return module


def build_units(bpy, scene, stage, materials, only=None):
    """Call reviewed additions explicitly. The core pilot runs without importing units."""
    assert stage in SPEC["panes"]["states"]
    enabled = set(range(1,11) if only is None else only)
    layout = load_unit(1, "layout.py") if 1 in enabled else None
    lots = layout.layout(SPEC) if layout else SPEC["example_lots"]
    library = load_unit(7, "materials.py") if 7 in enabled else None
    if library:
        materials = library.make_materials(bpy, SPEC)
    missing = set(SPEC["materials"]).difference(materials)
    if missing:
        raise ValueError(f"Missing materials {missing}")
    loaded = []
    for i in (2, 3, 4, 5, 6, 8, 9, 10):
        if i not in enabled:
            continue
        module = load_unit(i)
        if not module:
            continue
        coll = bpy.data.collections.new(UNITS[i - 1])
        scene.collection.children.link(coll)
        ctx = dict(bpy=bpy, scene=scene, stage=stage, spec=SPEC, materials=materials,
                   collection=coll, lots=lots, root=ROOT, exposure=scene.view_settings.exposure)
        module.build(ctx)
        loaded.append(i)
    return loaded
