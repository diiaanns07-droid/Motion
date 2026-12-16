"""Gold ball with two roughness values under the same light (local Blender check).

First save the scene that core/proof.py builds, then render it once per value:

    blender -b --factory-startup --disable-autoexec --python-exit-code 1 -P core/proof.py -- \
        --device CPU --units 9 --closeup --frames 352 432 --width 960 --samples 8 \
        --out build/round3-09 --save --skip-render
    blender -b build/round3-09/closeup.blend --python-exit-code 1 \
        -P units/09-winter/rough_pair.py -- --frames 352 432 --values 0.014 0.025

Only the Roughness of the Principled BSDF in the 09_gold material changes;
camera, lights, world, exposure, samples and seed are those of the saved file.
Each value goes to build/round3-09-rough/<value>/NNNN.png (local only, never in
the repo); the opened file is not saved.  For frame 279 open the file saved
with ``--states home --frames 279 --save --skip-render`` instead, then read the
ball region with ``python units/09-winter/measure.py --image <png>``.
"""
import argparse
import sys
from pathlib import Path

import bpy

ROOT = Path(__file__).resolve().parents[2]
MATERIAL = "09_gold"


def gold_sockets():
    """Roughness inputs of the Principled BSDF nodes of 09_gold (and its copies)."""
    found = []
    for mat in bpy.data.materials:
        if mat.name.split(".")[0] != MATERIAL or not mat.users or mat.node_tree is None:
            continue
        found += [n.inputs["Roughness"] for n in mat.node_tree.nodes if n.type == "BSDF_PRINCIPLED"]
    return found


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--frames", type=int, nargs="+", default=[352, 432])
    ap.add_argument("--values", type=float, nargs="+", default=[0.014, 0.025])
    ap.add_argument("--out", type=Path, default=ROOT / "build" / "round3-09-rough")
    if argv is None:
        argv = sys.argv[sys.argv.index("--") + 1:] if "--" in sys.argv else []
    opt = ap.parse_args(argv)
    sockets = gold_sockets()
    if not sockets:
        print("no %s material: open a file saved by core/proof.py --units 9 --save" % MATERIAL)
        return 1
    scene = bpy.context.scene
    keep = [s.default_value for s in sockets]
    written = []
    try:
        for value in opt.values:
            for s in sockets:
                s.default_value = value
            dest = opt.out / ("%.3f" % value)
            dest.mkdir(parents=True, exist_ok=True)
            for frame in opt.frames:
                scene.frame_set(frame)
                scene.render.filepath = str(dest / ("%04d.png" % frame))
                bpy.ops.render.render(write_still=True)
                written.append(scene.render.filepath)
                print("ROUGH", value, frame, scene.render.filepath, flush=True)
    finally:
        for s, v in zip(sockets, keep):
            s.default_value = v
    return 0 if written else 1


if __name__ == "__main__":
    sys.exit(main())
