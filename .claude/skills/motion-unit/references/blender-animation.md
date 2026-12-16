# blender-animation

Selected and abridged for this shot. [Original guide](https://github.com/EL4CTEO/blender-skills/blob/1c54784c5d8fa96e542fa0d570c0db1124cf7073/skills/blender-animation/SKILL.md) · [MIT](../licenses/EL4CTEO.txt)

## Establish readable motion

1. Set timing from `scene.render.fps / scene.render.fps_base` before importing motion. Key the main poses. For a walk, start with contact, weight acceptance, passing and push-off. Keep contact feet planted in world space.
2. Add breakdowns to define arcs and spacing. Review the silhouette in flat shading. Switch stepped blocking to curves and inspect overshoot, knee flips and foot drift. Offset secondary motion only after the main action carries weight.
3. Scrub several cycles and render frames around contacts. Check the first and last poses, the velocity through the seam and the camera crop. Use `blender-camera-framing` if moving geometry approaches the frame edges.

## Write keys in Blender 5.x

Call `scene.frame_set(frame)` **before** assigning the pose. Use `pb.keyframe_insert("rotation_quaternion", frame=frame)` on a quaternion bone, or the matching Euler property for Euler controls. Choose representations per control and preserve quaternion sign continuity.

An action can animate multiple IDs through slots. Resolve the actual slot before editing curves. This example creates a curve only when authoring. Use `action_get_channelbag_for_slot` for inspection.

```python
from bpy_extras import anim_utils
ad = rig.animation_data
assert ad and ad.action and ad.action_slot
bag = anim_utils.action_ensure_channelbag_for_slot(ad.action, ad.action_slot)
path = rig.pose.bones["root"].path_from_id("location")
curve = bag.fcurves.ensure(path, index=0, group_name="root")
```

Use channelbags instead of `action.fcurves`. For NLA, specify `strip.action_slot` on a multi-slot action. Key facial values on the Key datablock. Keep separate clips alive through a real user, NLA strip or intentional fake user. On 5.3, rotation conversion can use `pose_bone.convert_rotation_mode("QUATERNION", bake=False)`. Avoid converting empty actions on 5.3.0, addressed in 5.3.1.
