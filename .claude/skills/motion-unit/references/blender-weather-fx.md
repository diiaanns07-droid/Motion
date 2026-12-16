# blender-weather-fx

Selected and abridged for this shot. [Original guide](https://github.com/EL4CTEO/blender-skills/blob/1c54784c5d8fa96e542fa0d570c0db1124cf7073/skills/blender-weather-fx/SKILL.md) · [MIT](../licenses/EL4CTEO.txt)

## Adapt to snow or drifting particles

`--snow` controls shading and coverage. Positive `--snow-depth` adds a Geometry Nodes shell on upward-facing surfaces. Check thin edges, intersections, drainage and triangle cost with `blender-asset-qa`. Use `dust` or `ash` for suspended particles and `embers` for rising ones.

## Verify the result

Compare the start with start + loop length, then inspect the last delivered frame to catch a duplicated endpoint. Check evaluated instances through the dependency graph. Viewport and background evaluation can show a reduced count. Judge the full result in rendered frames.

For a real-time asset, export the active `ENV_Weather` color attribute (R puddles, G snow, B wall exposure) or bake maps. Check interpolation on coarse surfaces and recreate precipitation in the destination engine.
