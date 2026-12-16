# blender-scene-setup

Selected and abridged for this shot. [Original guide](https://github.com/EL4CTEO/blender-skills/blob/1c54784c5d8fa96e542fa0d570c0db1124cf7073/skills/blender-scene-setup/SKILL.md) · [MIT](../licenses/EL4CTEO.txt)

## Organize for reuse

For a self-contained prop, partition source, export and helpers. An example layout is

```text
ASSET_Crate
├── Source       Crate_high and construction cutters
├── Delivery     SM_Crate_LOD0, SM_Crate_LOD1
├── Collision    UCX_SM_Crate_00
├── Bake         cages and matching helpers
└── Reference    scale proxy, reference planes
```

Exclude helpers from export as well as rendering. `export_asset` includes children and may temporarily reveal explicitly requested objects. Check which collection owns the actual delivery. Keep stable names across reimports. Common conventions include `SM_` for static meshes, `SK_` for skeletal meshes, `M_` for materials and `T_Crate_BC`, `_N` and `_ORM` for textures. Preserve bone side suffixes `.L` and `.R`.
