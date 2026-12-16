# blender-lighting-lookdev

Selected and abridged for this shot. [Original guide](https://github.com/EL4CTEO/blender-skills/blob/1c54784c5d8fa96e542fa0d570c0db1124cf7073/skills/blender-lighting-lookdev/SKILL.md) · [MIT](../licenses/EL4CTEO.txt)

## Shape the light

| Objective | First setup | Evidence to inspect |
|---|---|---|
| Neutral material approval | Broad soft key above and to one side, weaker fill, narrow backlight | Read the material under a moving highlight, including seams and roughness. |
| Polished metal or glass | Large reflection panels and dark cards, then a soft environment | Deliberate bright and dark contours describe curvature. Inspect black edges and clipped strips. |
| Interior | Start from openings and practical light positions. Add indirect bounce deliberately. | Check contact shadows, corner brightness and color spill at matched exposure. |
| Exterior | Align Sun and sky direction. In 5.3 disable sky `sun_disc` when a separate lamp supplies that direct light. | Check for doubled shadows or washed-out contrast. |
| Character | Broad key, gentle fill, hair separation and an eye catchlight | Check eyes, hairline, skin and shadow softness against the background. |

Choose emitter size from highlight shape and shadow softness. A larger area light closer to the subject gives a broader reflection. Do not equate an electrical bulb rating with emitted radiant power. For HDRI rotation use a Mapping node before the Environment Texture. Check the World Surface link. Where light linking is needed, inspect the light object's `light_linking.receiver_collection` and `blocker_collection`.
