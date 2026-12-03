"""Плоский 2D-риг кисти: rest-скелет + локальные повороты вокруг Z.

Идея:
    * длины костей берутся из фотографии;
    * rest-поза — «выпрямленная» кисть: метакарпали как на фото,
      фаланги продолжают метакарпаль (пальцы прямые);
    * поза с фотографии задаётся локальными Z-вращениями,
      поэтому BVH воспроизводит исходные точки, но остаётся ригом,
      а не «замороженным» скелетом.

Соглашения:
    * координаты в метрах, Y вверх, Z = 0 (плоскость XY);
    * положительный угол вокруг Z — против часовой стрелки (x -> y);
    * запястье — в начале координат (0, 0).
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

WRIST = 0

# (имя, точка основания пальца, три следующие точки)
FINGERS = (
    ("Thumb", 1, (2, 3, 4)),      # CMC -> MCP -> IP -> TIP
    ("Index", 5, (6, 7, 8)),      # MCP -> PIP -> DIP -> TIP
    ("Middle", 9, (10, 11, 12)),
    ("Ring", 13, (14, 15, 16)),
    ("Pinky", 17, (18, 19, 20)),
)

EPS = 1e-9


@dataclass
class Bone:
    name: str
    parent: int                 # -1 только у корня
    offset: np.ndarray          # (3,) rest-вектор в системе родителя
    rest_dir: np.ndarray | None  # (3,) единичное rest-направление
    end: np.ndarray | None = None  # (3,) End Site в системе самой кости
    angle: float = 0.0          # локальный поворот вокруг Z, радианы


def _vec3(value) -> np.ndarray:
    return np.array([float(value[0]), float(value[1]), 0.0])


def _unit(vector: np.ndarray) -> np.ndarray:
    length = float(np.linalg.norm(vector))
    if length < EPS:
        raise ValueError("Нулевая длина сегмента кисти")
    return vector / length


def _angle(a: np.ndarray, b: np.ndarray) -> float:
    """Знаковый угол поворота вокруг Z, переводящий a в b."""
    return float(np.arctan2(a[0] * b[1] - a[1] * b[0], a[0] * b[0] + a[1] * b[1]))


def _rot_z(angle: float) -> np.ndarray:
    c, s = np.cos(angle), np.sin(angle)
    return np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]])


def build_hand_rig(points: np.ndarray, side: str, *, static_rest: bool = False) -> list[Bone]:
    """Строит скелет одной кисти.

    points: (21, 2) в метрах, запястье в (0, 0), Y вверх.
    side:   "Right" / "Left" — только для имён костей.
    static_rest: положить позу с фото прямо в rest (углы = 0).
    """
    points = np.asarray(points, dtype=np.float64)
    if points.shape != (21, 2):
        raise ValueError(f"Ожидалось 21 точка, получено {points.shape}")

    bones = [Bone(f"{side}Hand", -1, np.zeros(3), None)]
    world_angles = [0.0]  # мировой угол каждой кости (для локальных разностей)
    wrist = points[WRIST]

    for finger, meta_index, chain in FINGERS:
        meta_vector = points[meta_index] - wrist
        meta_dir = _unit(meta_vector)

        # Три сустава пальца: MCP/CMC, PIP, DIP.
        # Входящий сегмент первого сустава — метакарпаль (запястье -> MCP).
        targets = (meta_index, *chain)  # MCP, PIP, DIP, TIP
        vectors = [
            points[targets[0]] - wrist,
            points[targets[1]] - points[targets[0]],
            points[targets[2]] - points[targets[1]],
            points[targets[3]] - points[targets[2]],
        ]
        lengths = [float(np.linalg.norm(vector)) for vector in vectors]
        directions = [_unit(vector) for vector in vectors]

        parent = 0
        for step in range(3):  # сустав step -> исходящий сегмент step + 1
            # Rest: фаланги продолжают метакарпаль, поэтому поза = изгиб.
            rest_dir = directions[step] if static_rest else meta_dir
            world = 0.0 if static_rest else _angle(meta_dir, directions[step + 1])
            end = None
            if step == 2:
                # End Site: дистальная фаланга DIP -> TIP.
                end_dir = directions[3] if static_rest else meta_dir
                end = _vec3(end_dir * lengths[3])

            bones.append(
                Bone(
                    name=f"{side}{finger}{step + 1}",
                    parent=parent,
                    offset=_vec3(rest_dir * lengths[step]),
                    rest_dir=_vec3(rest_dir),
                    end=end,
                    angle=world - world_angles[parent],
                )
            )
            world_angles.append(world)
            parent = len(bones) - 1

    return bones


def combine_hands(rigs: list[list[Bone]], wrists: list[np.ndarray]) -> list[Bone]:
    """Объединяет кисти под одним корнем Root (один BVH-файл)."""
    combined = [Bone("Root", -1, np.zeros(3), None)]
    for rig, wrist in zip(rigs, wrists):
        shift = len(combined)
        for index, bone in enumerate(rig):
            parent = 0 if bone.parent < 0 else bone.parent + shift
            offset = _vec3(wrist) if index == 0 else bone.offset.copy()
            combined.append(
                Bone(
                    name=bone.name,
                    parent=parent,
                    offset=offset,
                    rest_dir=None if bone.rest_dir is None else bone.rest_dir.copy(),
                    end=None if bone.end is None else bone.end.copy(),
                    angle=bone.angle,
                )
            )
    return combined


def fk(bones: list[Bone], root_position: np.ndarray | None = None):
    """Прямая кинематика: мировые позиции и матрицы поворота всех костей."""
    count = len(bones)
    positions = np.zeros((count, 3), dtype=np.float64)
    rotations = np.zeros((count, 3, 3), dtype=np.float64)
    for index, bone in enumerate(bones):
        if bone.parent < 0:
            positions[index] = bone.offset if root_position is None else root_position
            rotations[index] = _rot_z(bone.angle)
        else:
            parent = bone.parent
            positions[index] = positions[parent] + rotations[parent] @ bone.offset
            rotations[index] = rotations[parent] @ _rot_z(bone.angle)
    return positions, rotations


def bone_points(bones: list[Bone]) -> dict[str, np.ndarray]:
    """Головы костей и концы (End Site) в мировых координатах."""
    positions, rotations = fk(bones)
    points = {bone.name: positions[index] for index, bone in enumerate(bones)}
    for index, bone in enumerate(bones):
        if bone.end is not None:
            points[bone.name + "_tip"] = positions[index] + rotations[index] @ bone.end
    return points


def synthetic_hand() -> np.ndarray:
    """Тестовая кисть: 21 точка, запястье в (0, 0), пальцы изогнуты."""
    points = np.zeros((21, 2), dtype=np.float64)

    def direction(angle: float) -> np.ndarray:
        return np.array([np.sin(angle), np.cos(angle)])

    specs = (
        (1, (2, 3, 4), np.deg2rad(55), 0.050, (0.035, 0.028, 0.022), np.deg2rad((-20, -25, -15))),
        (5, (6, 7, 8), np.deg2rad(12), 0.090, (0.045, 0.028, 0.020), np.deg2rad((10, 20, 15))),
        (9, (10, 11, 12), 0.0, 0.095, (0.050, 0.030, 0.022), np.deg2rad((5, 15, 10))),
        (13, (14, 15, 16), np.deg2rad(-12), 0.088, (0.045, 0.028, 0.020), np.deg2rad((8, 18, 12))),
        (17, (18, 19, 20), np.deg2rad(-25), 0.078, (0.035, 0.022, 0.016), np.deg2rad((10, 20, 15))),
    )
    for meta_index, chain, base, meta_length, lengths, bends in specs:
        angle = float(base)
        points[meta_index] = points[WRIST] + direction(angle) * meta_length
        previous = meta_index
        for child, length, bend in zip(chain, lengths, bends):
            angle += float(bend)
            points[child] = points[previous] + direction(angle) * length
            previous = child
    return points