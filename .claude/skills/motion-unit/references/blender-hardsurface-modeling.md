# blender-hardsurface-modeling

Selected and abridged for this shot. [Original guide](https://github.com/EL4CTEO/blender-skills/blob/1c54784c5d8fa96e542fa0d570c0db1124cf7073/skills/blender-hardsurface-modeling/SKILL.md) · [MIT](../licenses/EL4CTEO.txt)

Establish the dominant shapes from the front, side and three-quarter views at the intended viewing distance. Record at least one known dimension. Resolve proportions and contact points before cutting panels or adding fasteners.

For a close product shot, choose a construction detail the viewer can follow. Seat each control on a collar with a visible gap, give openings a rim and a recessed interior, and let a real edge catch the light at material transitions. Check the visible side as carefully as the front. Align repeating grooves with the mechanism and keep their spacing readable at delivery size. A feature that disappears in the preview needs a full-scale check before adding more geometry.

| Surface and destination | Construction |
|---|---|
| Real-time, broad planes and crisp edge highlights | Editable booleans, bevels and weighted normals with tiled textures or trim strips |
| Limited triangle budget, detailed close-up | Separate high and low meshes, matching silhouette and tangent-space bake |
| Curved product, close camera | Subdivision with deliberate support loops and uninterrupted reflection lines |

## Control the result

| Symptom | Inspect and correct |
|---|---|
| Cut disappears or leaves slivers | Intersect the surface decisively, avoid tangent faces and verify winding. Try `EXACT`. Use `MANIFOLD` on closed manifold operands. `FLOAT` is sensitive to coplanar faces. |
| Bevel vanishes near a notch | Locate the shortest neighboring edge and the clamp-overlap limit. Move the cut, simplify a corner or reduce the radius. |
| A flat panel has a gradient | Inspect smooth faces, sharp boundaries, weighted normals and the triangulated diagonal. Split a non-planar n-gon deliberately. |
| Pinching under subdivision | Move poles off the highlight path. Space support loops evenly and transition density on flat sections. |
| Round edges look faceted | Increase segments where the silhouette is visible. For a projected radius `r` pixels, radial error is `r × (1 − cos(π/n))` for an inscribed n-gon. Use that error at delivery size to choose the segment count. |

For a selective bevel, set the modifier's `limit_method` to `WEIGHT`. Edge attributes in Object Mode use

```python
me = ob.data
bw = me.attributes.get("bevel_weight_edge") or me.attributes.new("bevel_weight_edge", "FLOAT", "EDGE")
bw.data[edge_index].value = 1.0
sharp = me.attributes.get("sharp_edge") or me.attributes.new("sharp_edge", "BOOLEAN", "EDGE")
sharp.data[edge_index].value = True
me.edges[edge_index].use_seam = True
me.update()
```

Use `crease_edge` for subdivision crease weights. Blender 5.3 adds `mesh.relax_edge_loops` and `mesh.space_edge_loops_evenly`. Test operator context before using them.

Compare `tris_base` and `tris_final`. Inspect the wire overlay for thin triangles and the shaded result under a broad moving reflection. Verify reveals, parallel panels, pivots, clearance and contact shadows. Run `blender-asset-qa` on the evaluated delivery mesh, keeping cutters out of its target list.
