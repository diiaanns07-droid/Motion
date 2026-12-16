# blender-geometry-nodes

Selected and abridged for this shot. [Original guide](https://github.com/EL4CTEO/blender-skills/blob/1c54784c5d8fa96e542fa0d570c0db1124cf7073/skills/blender-geometry-nodes/SKILL.md) · [MIT](../licenses/EL4CTEO.txt)

## Diagnose the data flow

| Observation | Check |
|---|---|
| A mask changes after subdivision | A field evaluates in the consuming node's context. Capture it before changing topology or explicitly evaluate on the original domain. |
| UVs or colors disappear | Store the intended attribute by name and domain. UVs belong on face corners. Verify the evaluated result and importer support. |
| Instances jump when density changes | Use stable IDs and an exposed seed. Index alone changes when elements reorder. |
| The graph consumes too much memory | Estimate generated elements before realization. Bound repeat counts, crop grids and isolate one branch at a time. |
| A node input appears missing | Check the selected mode and enabled sockets. Compare and Random Value changed in 5.2. Import PLY outputs `Geometry` in 5.3. |
| Sampled image values differ between builds | Check color space and compare with 5.3.1, which fixes the Geometry Nodes Image Texture color-space issue. |

Use repeat zones for bounded iterations and simulation zones for previous-frame state. Pair input and output via `pairs`. Declare evolving values on the output with `repeat_items` or `state_items`. For temporal state, bake and reopen the cache. Use lists for explicit collections of values, bundles for grouped data, and SDF grids for volume operations when their resolution cost is justified. Verify supported node types with `--describe` before composing an unfamiliar graph.
