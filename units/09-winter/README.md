# Хвоя, снег и гирлянда

[Задание 09](../../tasks/09-winter.md) · [Общий формат](../../CLAUDE.md) · Основной файл `build.py`.

| Файл | Назначение |
|---|---|
| `build.py` | `build(ctx)`: снег во всех состояниях, ель с гирляндой и украшениями только в `home`. Генераторы геометрии работают без bpy. |
| `test_winter.py` | Проверки на чистом Python с имитацией bpy, без Blender. |
| `blender_check.py` | Проверка в Blender: depsgraph, совпадение снега между состояниями, счёт примитивов, память. Ничего не рендерит. |
| `NOTES.md` | Отчёт: приёмы, запущенные проверки, ограничения. |

```sh
python tools/check.py --unit 9
python units/09-winter/test_winter.py
blender -b --factory-startup --python-exit-code 1 --python units/09-winter/blender_check.py
```

Сводка Blender-проверки пишется в `build/09-winter-check.json` и в репозиторий не попадает.
