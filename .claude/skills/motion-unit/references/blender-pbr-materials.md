# blender-pbr-materials

Selected and abridged for this shot. [Original guide](https://github.com/EL4CTEO/blender-skills/blob/1c54784c5d8fa96e542fa0d570c0db1124cf7073/skills/blender-pbr-materials/SKILL.md) · [MIT](../licenses/EL4CTEO.txt)

## Interpret channels

| Source | Interpretation | Connection |
|---|---|---|
| Encoded base color or emissive color | sRGB for ordinary PNG/JPEG. Respect a linear EXR or custom OCIO source. | Base Color or Emission Color and appropriate strength |
| Metallic, roughness, AO, opacity or height | Non-Color | Separate scalar channels. Invert smoothness when converting to roughness. |
| ORM / ARM | Non-Color | Red AO, green roughness, blue metallic. The glTF Material Output group carries occlusion. |
| Tangent normal | Non-Color | Normal Map node into Normal. Blender uses +Y. `--dx-normal` flips green for −Y sources. |

Color space is an image datablock property. If a file is used both as color and data, use independent image IDs. In 5.3 `image.colorspace_settings.interop_id` identifies a role across OCIO configurations. Confirm the rendered result for any custom configuration.

The baker uses `T_Name_BC` for albedo and `T_Name_A` for opacity. A supplied ORM takes precedence over separate AO, roughness and metallic files. Check the packed channels individually. Principled has no direct AO input. Avoid multiplying AO into an albedo that will receive physical lighting.

## Tune the light response

- Treat clean painted surfaces as dielectric and exposed metal as metallic. Use intermediates for mixtures and filtered boundaries. Inspect base color without baked lighting. `--color` accepts sRGB values from 0 to 1. Direct BSDF socket values are scene-linear.
- Set a credible roughness from the highlight size under a known area light. Add variation only where abrasion, polishing or contamination explains it. Keep Specular IOR Level near its physical default unless matching data.
- Glass and liquids use Transmission Weight and IOR. Use a closed mesh for volume. Coat Weight and Coat Roughness control a distinct top layer. Sheen is useful on fibers. Subsurface Scale depends on object scale. Blender 5.3 adds dispersion controls for transmission.
- Height through Displacement uses a source-specific midlevel and scale. `--displacement both` needs adequate tessellation in Cycles. Check that the silhouette changes as intended. A bump-only result changes shading.
- `--alpha clip` selects Dithered and `--alpha blend` selects Blended for the viewport. Inspect the exported alpha mode and cutoff in the actual target. Dithering alone does not establish a particular engine cutoff.
