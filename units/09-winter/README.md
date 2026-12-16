# Хвоя, снег и гирлянда

[Задание 09](../../tasks/09-winter.md) · [Общий формат](../../CLAUDE.md) · Основной файл `build.py`.

| Файл | Назначение |
|---|---|
| `build.py` | `build(ctx)`: снег во всех состояниях, ель с гирляндой и украшениями только в `home`. Генераторы геометрии работают без bpy. |
| `test_winter.py` | Проверки на чистом Python с имитацией bpy, без Blender. |
| `blender_check.py` | Проверка в Blender: depsgraph, совпадение снега между состояниями и при ходе назад на кадрах 1…432, ни одной снежинки в кадре с 343, положение золотого шара, нетронутая камера, счёт примитивов, память. Ничего не рендерит. |
| `measure.py` | Замеры по геометрии через камеру контракта и крупного плана (нужен numpy): проекция и закрытая доля шара, колпачок, отражение окна и лампочек, просветы кроны, видимость ствола. С `--image` считает медианы области шара на 279 по готовому PNG. |
| `rough_pair.py` | Локальная пара рендеров золота с roughness 0,014 и 0,025 по сцене, сохранённой `core/proof.py --save`. Пишет только в `build/`. |
| `NOTES.md` | Отчёт: приёмы, запущенные проверки, ограничения; разделы Round 2 и Round 3. |

```sh
python tools/check.py --unit 9
python units/09-winter/test_winter.py
python units/09-winter/measure.py
python units/09-winter/measure.py --image build/round3-09/home/0279.png
blender -b --factory-startup --python-exit-code 1 --python units/09-winter/blender_check.py
```

Сводка Blender-проверки пишется в `build/09-winter-check.json` и в репозиторий не попадает.
