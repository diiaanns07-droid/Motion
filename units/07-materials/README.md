# Библиотека материалов

[Задание 07](../../tasks/07-materials.md) · [Общий формат](../../CLAUDE.md) · Основной файл `materials.py`.

`make_materials(bpy, spec)` → `{ключ: Material}` для `spec["materials"]`. Процедурные материалы Cycles из встроенных узлов, текстуры в мировых метрах. Решения, проверки и ограничения описаны в [NOTES.md](NOTES.md).

```sh
python units/07-materials/test_materials.py
python units/07-materials/emulate.py --out build/07-materials
python units/07-materials/frames.py
python units/07-materials/edge_motion.py
blender -b --factory-startup --python-exit-code 1 --python units/07-materials/blender_check.py
blender -b --factory-startup --python-exit-code 1 --python units/07-materials/blender_check.py -- --sequence
```
