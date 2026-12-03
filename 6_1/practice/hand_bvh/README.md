# hand_bvh — плоский BVH-риг кисти по фото

Фото кисти → MediaPipe HandLandmarker → 21 точка (x, y) → метры, Y вверх →
riг из костей → текстовый BVH. Объёмность пока не используется: все точки
лежат в плоскости XY, `Z = 0`.

## Установка

```bash
python -m venv .venv
.venv/bin/pip install -r hand_bvh/requirements.txt
```

Нужен файл модели `hand_landmarker.task`. По умолчанию ищется здесь:

```
hand_bvh/models/hand_landmarker.task
sedih_course/course/models/hand_landmarker.task   # уже есть в репозитории
```

## Запуск

```bash
# проверить математику без фото
python -m hand_bvh --selftest

# одна/две кисти, отдельный BVH на каждую
python -m hand_bvh photo.jpg -o out/

# обе кисти в одном файле под общим корнем Root
python -m hand_bvh photo.jpg -o out/ --combine

# отладка: фото с точками и JSON с координатами
python -m hand_bvh photo.jpg -o out/ --debug-image dbg.jpg --json out.json
```

Интерпретатор должен быть тем, где установлен MediaPipe (в этом репозитории —
`sedih_course/course/.venv/bin/python`).

### Полезные ключи

| Ключ | Значение |
|---|---|
| `--hand-length 0.19` | длина кисти запястье → кончик среднего пальца, м |
| `--scale 0.001` | метров на пиксель (отменяет `--hand-length`) |
| `--static-rest` | записать позу с фото прямо в rest, углы = 0 |
| `--frames 30` | продублировать позу N кадров |
| `--swap-hands` | поменять Left/Right (MediaPipe считает handedness для зеркального фото) |
| `--max-hands`, `--det-conf`, `--pres-conf` | параметры детектора |

## Что получается

На каждую кисть — 16 костей:

```
Hand (root)
├── Thumb1 → Thumb2 → Thumb3 → End Site (кончик)
├── Index1 → Index2 → Index3 → End Site
├── Middle1 → Middle2 → Middle3 → End Site
├── Ring1   → Ring2   → Ring3   → End Site
└── Pinky1  → Pinky2  → Pinky3  → End Site
```

* 21 точка MediaPipe используются полностью: запястье — корень, основания
  пальцев — начала цепочек, кончики — `End Site`.
* Длины костей и общий масштаб берутся из фото.
* **Rest-поза** — «выпрямленная» кисть: метакарпали направлены как на фото,
  фаланги продолжают метакарпаль. Сама поза с фото задаётся локальными
  поворотами вокруг **Z**, поэтому файл остаётся анимируемым ригом, а не
  замороженным скелетом. `--static-rest` запекает позу в rest.
* Корень имеет 6 каналов (позиция + поворот), остальные — 3 поворота.
  Используется только `Zrotation`, `X/Y` всегда 0.
* Координаты — метры, Y вверх, `Z = 0`. В отдельном файле запястье в `(0, 0)`;
  в `--combine` — общий центр запястий, кисти разносятся по своим местам.

## Импорт в Blender

`File → Import → Motion Capture (.bvh)`:

* Scale — `1` (размеры уже в метрах);
* Forward — `-Z`, Up — `Y`;
* Automatic Bone Orientation — **выкл.**;
* Use Pre/Post Rotation — **вкл.**;
* Ignore Leaf Bones — **вкл.**;
* Animation Offset — `1`.

Для проверки позы достаточно одного кадра. Дальше BVH можно ретаргетить на
Rigify/Mixamo или использовать как есть.

## Ограничения

* Только 2D: повороты и изгибы в плоскости изображения. Вращение кисти
  «к камере», сжатие в кулак и перекрытия пальцев определяются приблизительно.
* Один кадр на файл; видео и сглаживание временем — следующий этап.
* `handedness` у MediaPipe считается для зеркального изображения; если
  Left/Right перепутаны, используйте `--swap-hands`.
* BVH — только скелет и анимация. Меш, материалы и камера в него не входят.