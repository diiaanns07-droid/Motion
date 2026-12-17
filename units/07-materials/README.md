# Библиотека материалов

[Задание 07](../../tasks/07-materials.md) · [Общий формат](../../CLAUDE.md) · Основной файл `materials.py`.

`make_materials(bpy, spec)` → `{ключ: Material}` для `spec["materials"]`. Процедурные материалы Cycles из встроенных узлов, текстуры в мировых метрах. Камень читает один объём блока через узел `stone cut frame`, у камня и шпона один узел `filter: m per pixel` задаёт предел мелких деталей. Необязательный атрибут `07_leaf` (u, v, ширина листа в метрах) включает точное книжное раскрытие шпона. Решения, проверки и ограничения описаны в [NOTES.md](NOTES.md).

```sh
python units/07-materials/test_materials.py
python units/07-materials/round5.py --baseline build/07-materials/materials_r4.py
python units/07-materials/emulate.py --out build/07-materials
python units/07-materials/frames.py
python units/07-materials/edge_motion.py
blender -b --factory-startup --python-exit-code 1 --python units/07-materials/blender_check.py
blender -b --factory-startup --python-exit-code 1 --python units/07-materials/blender_check.py -- --sequence
blender -b --factory-startup --python-exit-code 1 --python units/07-materials/blender_check.py -- --round5 --baseline build/07-materials/materials_r4.py --samples 32
```

Файл `build/07-materials/materials_r4.py` для сравнения получают так: `git show cc939b40e6:units/07-materials/materials.py > build/07-materials/materials_r4.py`.
