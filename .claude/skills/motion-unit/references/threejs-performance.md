# threejs-performance

Selected and abridged for this shot. [Original guide](https://github.com/cloudai-x/threejs-skills/blob/0e181866f095b5f06d005133876e926515390d95/skills/threejs-performance/SKILL.md) · [MIT](../licenses/cloudai-x.txt)

## Fill Rate

Fill rate is fragment work: pixels shaded per frame. The drawing buffer is `width × ratio` by `height × ratio` pixels, so shading cost scales with the pixel ratio squared — a 3× display shades 9× the pixels of 1×. Cap it:

```javascript
renderer.setPixelRatio(Math.min(window.devicePixelRatio, 2));
```

**Overdraw and transparency.** Opaque geometry draws first (sorted by group, render order, material, then distance), transmissive next, transparent last — transparent back-to-front so blending composes correctly. Stacked transparent layers cannot reject each other: every layer behind another transparent surface still shades its pixels, and a full-screen transparent overlay shades every pixel of the screen once more on top of the scene. Prefer opaque materials where the look allows, and keep transparent quads few and small. `renderer.info` will not show overdraw — calls and triangles stay identical — only frame time moves.

**Shadow maps.** Each shadow-casting light renders its casters into a depth texture every frame while shadow updates are on. The defaults are small (512 by 512); raise them knowingly, and freeze them for static scenery:

```javascript
const sun = new THREE.DirectionalLight(0xffffff, 2);
sun.position.set(3, 6, 4);
sun.castShadow = true;
sun.shadow.mapSize.set(1024, 1024);
scene.add(sun);

renderer.shadowMap.enabled = true;

// static scenery: draw the shadow maps once instead of every frame
renderer.shadowMap.autoUpdate = false;
renderer.shadowMap.needsUpdate = true; // render them one more time, then freeze

// per light instead of globally: sun.shadow.autoUpdate = false; sun.shadow.needsUpdate = true;
```

Each shadow-casting light adds its own pass, and those draws appear in `info.render.calls`: it re-draws every `castShadow` object inside its shadow camera's frustum, a PointLight once per cube face the object falls in (up to six), and with `VSMShadowMap` the `receiveShadow` objects too, plus two blur draws. Tight shadow camera bounds (`sun.shadow.camera.left`, `right`, `top`, `bottom`, then `sun.shadow.camera.updateProjectionMatrix()`) cut the casters drawn; the map size sets each pass's fill cost.
