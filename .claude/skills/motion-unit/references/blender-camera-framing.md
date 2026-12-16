# blender-camera-framing

Selected and abridged for this shot. [Original guide](https://github.com/EL4CTEO/blender-skills/blob/1c54784c5d8fa96e542fa0d570c0db1124cf7073/skills/blender-camera-framing/SKILL.md) · [MIT](../licenses/EL4CTEO.txt)

## Read the evidence

`pass` covers projected bounds, depth clipping and any requested minimum fill. The default uses evaluated boxes. `--vertices` requires meshes and includes loose vertices. `bounds` is the union of projectable samples in L/B/R/T order. `failed_count` counts failed frames and `failures` shows the first 20 with offending edges or `near_clip`, `far_clip` or `behind`. A point behind the perspective camera has no useful screen rectangle.

`tightest_frames` identifies the first projectable sample closest to each edge, or returns null when none project. Render these frames plus the first and last. A rotated box can overestimate the silhouette. Check occlusion, cuts, blur, render-only geometry, particles, instances and render borders. Panoramic cameras need a rendered review.
