# shader-art-coding

Selected and abridged for this shot. [Original guide](https://github.com/gokayfem/shader-skills/blob/6b5b79a60355a65126fede68501b22306bfc43be/skills/shader-art-coding/SKILL.md) · [MIT](../licenses/gokayfem.txt)

## Conventions

- **Coordinates:** `vec2 uv = (2.0 * fragCoord - iResolution.xy) / iResolution.y;`, so one pixel is
  `2.0 / iResolution.y`.
- **Scene contract:** `vec2 map(vec3 p)` returns `vec2(distance, materialId)`. `raymarch`, `calcNormal`,
  `softShadow`, `calcAO` and `sdfThickness` all use it.
- **Debug:** `#define DEBUG_MODE 0` with 0 final, 1 distance field, 2 normals, 3 ids, 4 steps, 5 masks,
  6 lighting terms.
- **Color pipeline:** light in linear and decode picked colors with `srgbToLinear`. Then exposure, then the
  tonemap (`tonemapAgX` by default, per AA sample), then the average, then `linearToSrgb` once, then
  `ditherTPDF`.
- **Distances:** respect the `@exact` / `@bound` / `@approx` tags. If a deformation pushes Lipschitz above 1,
  divide the distance or lower the `stepScale` of `raymarch`.

## Shadertoy and portability checks

- For Shadertoy, omit `#version`, custom uniforms, `gl_FragColor`, `texture2D` and `iGlobalTime`.
  A standalone WebGL2 fragment shader needs its own version, precision, uniforms, output and `main` wrapper.
- No `?:` on structs. Use `vec2(distance, id)` or `if`.
- Write float literals: `2.0 * PI`, `clamp(x, 0.0, 1.0)`.
- Prefer `hash12`, `hash22` or `hash33` on integer cell IDs. The checker rejects sine hashes.
  When porting, compare density and contrast because changing the hash changes individual features.
- Keep `smoothstep` edges increasing. Use `1.0 - smoothstep(lo, hi, x)` for a falling ramp.
- Guard NaN sources: `atan(0, 0)`, `pow` of negatives, `sqrt` of negatives, `normalize(vec3(0))`.
- Keep `dFdx` / `fwidth` out of non-uniform branches and loops, or use an explicit pixel size.
