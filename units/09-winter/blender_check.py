"""Local Blender check for unit 09; needs Blender 4.2+ (target 5.2 LTS).

    blender -b --factory-startup --python-exit-code 1 --python units/09-winter/blender_check.py

Builds every stage into its own collection of one scene (the collection of the
previous stage is unlinked first), evaluates the dependency graph and checks:

* snow instances equal the pure-Python reference (float32 tolerance) on frames
  1, 81, 144, 207, 250, 279, 288 and the close-up frames 289, 320, 342, 343,
  352, 372, 408, 432, stepped forward and then backward with frame_set; they
  are identical between stages, stay at y + radius < -0.12, keep more than
  SNOW_CLEAR[0] from the eye of the frame (contract rail, then the close-up
  path of core/extension.py), none is inside the picture from frame 343 on,
  and frame 1 + 288 repeats the positions of frame 1 (flakes the eye zone hides
  in only one of the two frames excepted) while frame 288 differs;
* the snow modifier has no inputs (time comes from Scene Time) and the bulb
  shader driver gives t = (frame - 1) / 60; bulbs carry the 09_lead and
  09_calm weights; the round trip 250 > 288 > 352 > 432 > 352 > 288 > 250
  gives the same snow and bulb time on every revisit (round 4);
* no camera object is created and scene.camera is left as it was;
* tree objects exist only in home; the gold ball sits at spec.continuity.hero
  with the spec radius; evaluated triangle and instance counts;
* round 5: every tree mesh Blender built equals the buffer the Python tests
  measured (vertex and face counts, mean coordinates), the needles carry the
  near material slot and 09_age, the gold ball carries the relief anchors;
* process memory before and after each stage (Linux /proc, approximate).

Nothing is rendered.  A JSON summary goes to build/09-winter-check.json and
the exit status is 1 when a check fails.  Round 1 of this script was written
without access to Blender; its first local run is part of the review.
"""
import importlib.util
import json
import os
import sys
from pathlib import Path

import bpy
from mathutils import kdtree

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]


def _load(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


W = _load("winter_build_09", HERE / "build.py")
CONTRACT = W.load_contract(ROOT)
SPEC = CONTRACT.SPEC
LAST = SPEC["frames"]
REVIEW = (1, 81, 144, 207, 250, 279, LAST)
CLOSEUP = (LAST + 1, 320, 342, 343, 352, 372, 408, 432)
ROUND_TRIP = (250, 288, 352, 432, 352, 288, 250)
FRAMES = REVIEW + CLOSEUP + tuple(reversed(REVIEW + CLOSEUP)) + (2,) + ROUND_TRIP
INSIDE = 343                    # first frame with the eye behind the glass
TREE = {"09_spruce_wood", "09_spruce_needles", "09_spruce_stand", "09_garland_wire",
        "09_garland_bulbs", "09_ornaments_matte", "09_ornament_polished"}


def rss_mb():
    try:
        with open("/proc/self/statm", encoding="ascii") as f:
            return int(f.read().split()[1]) * os.sysconf("SC_PAGE_SIZE") / 1e6
    except (OSError, ValueError, AttributeError):
        return None


def base_name(name):
    head, dot, tail = name.rpartition(".")
    return head if dot and tail.isdigit() else name


def snow_instances(depsgraph, snow):
    out = []
    for inst in depsgraph.object_instances:
        if inst.is_instance and inst.parent is not None and inst.parent.original == snow:
            m = inst.matrix_world
            out.append((tuple(m.translation), m.to_scale()[0]))
    out.sort()
    return out


def worst_error(reference, got):
    if not reference or len(reference) != len(got):
        return float("inf")
    tree = kdtree.KDTree(len(reference))
    for i, (p, _) in enumerate(reference):
        tree.insert(p, i)
    tree.balance()
    worst = 0.0
    for p, s in got:
        _, i, d = tree.find(p)
        worst = max(worst, d, abs(s - reference[i][1]))
    return worst


def loop_error(first, again, eye_a, eye_b, clear):
    """Positions of frame 1 against frame 1 + 288 (the size fade follows the eye).

    A flake hidden by the eye zone in one of the frames has no partner; it
    must then be within the zone of that frame's eye.
    """
    worst, orphans = 0.0, 0
    for got, other, eye in ((again, first, eye_a), (first, again, eye_b)):
        tree = kdtree.KDTree(len(other))
        for i, (q, _) in enumerate(other):
            tree.insert(q, i)
        tree.balance()
        for q, _ in got:
            _, _, d = tree.find(q)
            if d > 1e-4:
                orphans += 1
                hidden = sum((a - b) ** 2 for a, b in zip(q, eye)) ** 0.5 <= clear
                if not hidden:
                    worst = max(worst, d)
            else:
                worst = max(worst, d)
    return worst, orphans


def in_picture(frame, points):
    count, near = 0, 9.0
    eye = W.camera_at(frame, SPEC, CONTRACT.pose)[0]
    for p, _ in points:
        near = min(near, sum((a - b) ** 2 for a, b in zip(p, eye)) ** 0.5)
        uvd = W.project_uv(frame, p, SPEC, CONTRACT.pose)
        count += bool(uvd and 0.0 <= uvd[0] <= 1.0 and 0.0 <= uvd[1] <= 1.0)
    return count, near


def hero_check(ob, failures, stage):
    me = ob.data
    ball = [v.co for p in me.polygons if p.material_index == 0 for v in (me.vertices[i] for i in p.vertices)]
    lo = [min(c[k] for c in ball) for k in range(3)]
    hi = [max(c[k] for c in ball) for k in range(3)]
    center = [ob.location[k] + (lo[k] + hi[k]) / 2 for k in range(3)]
    radius = (hi[0] - lo[0]) / 2
    want, r = W.hero_ball(SPEC)
    if max(abs(a - b) for a, b in zip(center, want)) > 1e-4 or abs(radius - r) > 2e-4:
        failures.append("%s: hero at %s r=%.4f, spec %s r=%.4f" % (stage, center, radius, want, r))
    return {"center": [round(v, 4) for v in center], "radius": round(radius, 4)}


def mesh_match(coll, failures, stage):
    """Round 5: Blender holds the meshes the Python tests measured (counts and mean coordinates).

    The hanger chain, the near needles and the garland route are checked on
    these buffers in test_winter.py; here they are compared with what the
    real bpy built, plus the needle material slots and the relief anchors.
    """
    model = W.tree_model(SPEC["seed"], W.front_azimuth(SPEC, CONTRACT), SPEC["frames"] / SPEC["fps"],
                         spec=SPEC, cams=W.hero_cameras(SPEC, CONTRACT))
    bufs, _ = W.tree_buffers(model, SPEC["seed"], spec=SPEC)
    out = {}
    for ob in coll.objects:
        name = base_name(ob.name)
        buf = bufs.get(name)
        if buf is None:
            continue
        me = ob.data
        co = [0.0] * (3 * len(me.vertices))
        me.vertices.foreach_get("co", co)
        n = max(1, len(me.vertices))
        mean = [sum(co[k::3]) / n for k in range(3)]
        want = [sum(v[k] for v in buf.verts) / max(1, len(buf.verts)) for k in range(3)]
        ok = (len(me.vertices) == len(buf.verts) and len(me.polygons) == len(buf.faces)
              and max(abs(a - b) for a, b in zip(mean, want)) < 1e-5)
        out[name] = {"verts": len(me.vertices), "faces": len(me.polygons), "match": ok}
        if not ok:
            failures.append("%s: %s differs from the tested buffer" % (stage, name))
        if name == "09_spruce_needles":
            slots = [base_name(m.name) for m in me.materials]
            if slots != ["09_needle", "09_needle_near"] or me.attributes.get("09_age") is None:
                failures.append("%s: needle materials %s or 09_age missing" % (stage, slots))
        if name == "09_ornament_polished":
            for key in ("09_hero_center", "09_hero_radius", "09_hero_front", "09_hook_contact"):
                if key not in ob.keys():
                    failures.append("%s: %s missing on the gold ball" % (stage, key))
    return out


def main():
    scene = bpy.context.scene
    materials = {k: bpy.data.materials.new("check_" + k) for k in SPEC["materials"]}
    layout = W.snow_layout(SPEC, CONTRACT.pose)
    flakes = W.snow_flakes(SPEC, layout)
    reference = {f: sorted(((x, y, z), s) for _, x, y, z, s, kept in W.snow_at(flakes, layout, f) if kept)
                 for f in set(FRAMES)}
    report = {"blender": bpy.app.version_string, "flakes": len(flakes), "stages": {}}
    failures = []
    stage_frames = {}
    previous = None
    camera_before = scene.camera
    cameras_before = sum(1 for o in bpy.data.objects if o.type == "CAMERA")
    for stage in SPEC["panes"]["states"]:
        if previous is not None:
            scene.collection.children.unlink(previous)
        coll = bpy.data.collections.new("09_check_" + stage)
        scene.collection.children.link(coll)
        previous = coll
        rss0 = rss_mb()
        ctx = dict(bpy=bpy, scene=scene, stage=stage, spec=SPEC, materials=materials, collection=coll,
                   lots=SPEC["example_lots"], root=ROOT, exposure=scene.view_settings.exposure)
        W.build(ctx)
        names = {base_name(o.name) for o in coll.objects}
        info = {"objects": sorted(names), "rss_after_build_mb": rss_mb(), "rss_before_mb": rss0}
        if (TREE <= names) != (stage == W.TREE_STAGE) or "09_snow" not in names:
            failures.append("%s: unexpected objects %s" % (stage, sorted(names)))
        snow = next(o for o in coll.objects if base_name(o.name) == "09_snow")
        inputs = [i for i in snow.modifiers[0].node_group.interface.items_tree
                  if getattr(i, "item_type", "SOCKET") == "SOCKET" and i.in_out == "INPUT"
                  and i.socket_type != "NodeSocketGeometry"]
        if inputs or (snow.animation_data and snow.animation_data.drivers):
            failures.append("%s: snow has modifier inputs or drivers" % stage)
        if scene.camera != camera_before or any(o.type == "CAMERA" for o in coll.objects) \
                or sum(1 for o in bpy.data.objects if o.type == "CAMERA") != cameras_before:
            failures.append("%s: the module touched the camera" % stage)
        bulbs = next((o for o in coll.objects if base_name(o.name) == "09_garland_bulbs"), None)
        if bulbs is not None:
            lead = bulbs.data.attributes.get("09_lead")
            values = sorted({round(d.value, 4) for d in lead.data}) if lead is not None else []
            info["lead_values"] = values
            if len(values) < 3:
                failures.append("%s: bulb lead weights missing %s" % (stage, values))
            calm = bulbs.data.attributes.get("09_calm")
            calm_values = sorted({round(d.value, 4) for d in calm.data}) if calm is not None else []
            info["calm_values"] = calm_values
            if calm_values != [0.0, 1.0]:
                failures.append("%s: bulb calm weights %s" % (stage, calm_values))
        hero = next((o for o in coll.objects if base_name(o.name) == "09_ornament_polished"), None)
        if hero is not None:
            info["hero"] = hero_check(hero, failures, stage)
            info["mesh_match"] = mesh_match(coll, failures, stage)
        frames, order = {}, []
        for f in FRAMES:
            scene.frame_set(f)
            dg = bpy.context.evaluated_depsgraph_get()
            got = snow_instances(dg, snow)
            if f in frames and frames[f] != got:
                failures.append("%s: frame %d differs when revisited" % (stage, f))
            frames[f] = got
            order.append(f)
            err = worst_error(reference[f], got)
            info.setdefault("instances", {})[f] = len(got)
            info.setdefault("max_error_m", {})[f] = err
            if err > 2e-4:
                failures.append("%s: frame %d differs from reference by %r" % (stage, f, err))
            top = max((p[1] + s for p, s in got), default=-1.0)
            if top >= W.SNOW_Y_LIMIT:
                failures.append("%s: snow reaches y=%r at frame %d" % (stage, top, f))
            seen, near = in_picture(f, got)
            info.setdefault("in_picture", {})[f] = seen
            info.setdefault("nearest_to_eye_m", {})[f] = round(near, 4)
            if near <= W.SNOW_CLEAR[0] or (f >= INSIDE and seen):
                failures.append("%s: frame %d flake %.3f m from the eye, %d in the picture"
                                % (stage, f, near, seen))
            if bulbs is not None:
                mat = bulbs.data.materials[0].evaluated_get(dg)
                tb = mat.node_tree.nodes["09_time"].outputs[0].default_value
                if abs(tb - (f - 1) / SPEC["fps"]) > 1e-6:
                    failures.append("%s: bulb time %r at frame %d" % (stage, tb, f))
        info["frame_order"] = order
        # Round 3: the eye of frame 289 is not the eye of frame 1, so the size
        # fade near the eye differs; only the positions loop.
        eye_a = W.camera_at(1, SPEC, CONTRACT.pose)[0]
        eye_b = W.camera_at(LAST + 1, SPEC, CONTRACT.pose)[0]
        loop, orphans = loop_error(frames[1], frames[LAST + 1], eye_a, eye_b, W.SNOW_CLEAR[1])
        info["loop"] = {"max_error_m": loop, "eye_zone_orphans": orphans}
        if loop > 1e-5 or worst_error(frames[1], frames[LAST]) < 1e-3:
            failures.append("%s: loop %r or duplicated endpoint" % (stage, loop))
        dg = bpy.context.evaluated_depsgraph_get()
        tris = {}
        for ob in coll.objects:
            if ob.type == "MESH" and base_name(ob.name) != "09_snow":
                me = ob.evaluated_get(dg).data
                if hasattr(me, "calc_loop_triangles"):
                    me.calc_loop_triangles()
                tris[base_name(ob.name)] = len(me.loop_triangles)
        info.update(tris=tris, tris_total=sum(tris.values()), rss_after_eval_mb=rss_mb())
        report["stages"][stage] = info
        stage_frames[stage] = frames
    first = SPEC["panes"]["states"][0]
    for stage, frames in stage_frames.items():
        for f in REVIEW:
            if frames[f] != stage_frames[first][f]:
                failures.append("%s: snow differs from %s at frame %d" % (stage, first, f))
    report["failures"] = failures
    out = ROOT / "build" / "09-winter-check.json"
    out.parent.mkdir(exist_ok=True)
    out.write_text(json.dumps(report, indent=1, default=str), encoding="utf8")
    print(json.dumps(report, default=str))
    print("FAIL" if failures else "PASS", "09-winter Blender check, summary in", out)
    return 1 if failures else 0


if __name__ == "__main__":
    sys.exit(main())
