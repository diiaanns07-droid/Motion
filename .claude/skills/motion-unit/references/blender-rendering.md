# blender-rendering

Selected and abridged for this shot. [Original guide](https://github.com/EL4CTEO/blender-skills/blob/1c54784c5d8fa96e542fa0d570c0db1124cf7073/skills/blender-rendering/SKILL.md) · [MIT](../licenses/EL4CTEO.txt)

## Choose settings from the image

- `preview` uses 64 Cycles samples and a 0.05 adaptive threshold or 16 EEVEE samples. `final` uses 512 and 0.01 or 128 respectively. `product` targets a transparent background and uses 1024 or 256. Override sample count for the actual noise level.
- A noisy indirect corner may need larger sources or additional diffuse paths. Glass often needs additional transmission bounces. Test clamping on a copy and compare the lost highlights. Inspect denoised fine edges and motion for smearing.
- Choose AgX for a photographic highlight roll-off, Khronos PBR Neutral for product reviews or Standard for display-referred graphics. Match the destination OCIO transform and look. `--transparent` requires a format that carries alpha.
- For a repeated Cycles sequence test consecutive frames before enabling persistent data. Prefer 5.3.1 for affected materials and volumes. See `blender-core/references/api-changes-5x.md`.
