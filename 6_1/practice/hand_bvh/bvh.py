"""Запись BVH: иерархия + один кадр (или несколько одинаковых).

Формат:
    * Y вверх, метры;
    * корень — 6 каналов (позиция + поворот), остальные — 3 поворота;
    * вращение вокруг Z, X и Y всегда 0;
    * End Site у концевой фаланги каждого пальца.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np

from .rig import Bone


def _number(value: float) -> str:
    value = float(value)
    if abs(value) < 5e-10:
        value = 0.0
    return f"{value:.9f}"


def _vector(values) -> str:
    return " ".join(_number(value) for value in values)


def _channels(is_root: bool) -> str:
    if is_root:
        return "6 Xposition Yposition Zposition Zrotation Xrotation Yrotation"
    return "3 Zrotation Xrotation Yrotation"


def _values(bone: Bone, is_root: bool) -> list[float]:
    angle = float(np.degrees(bone.angle))
    if is_root:
        return [float(bone.offset[0]), float(bone.offset[1]), float(bone.offset[2]), angle, 0.0, 0.0]
    return [angle, 0.0, 0.0]


def _hierarchy(bones: list[Bone]) -> list[str]:
    children: dict[int, list[int]] = {index: [] for index in range(len(bones))}
    root = -1
    for index, bone in enumerate(bones):
        if bone.parent < 0:
            if root >= 0:
                raise ValueError("В BVH может быть только один корень")
            root = index
        else:
            children[bone.parent].append(index)
    if root < 0:
        raise ValueError("Не найден корень скелета")

    lines: list[str] = []

    def visit(index: int, depth: int) -> None:
        bone = bones[index]
        pad = "  " * depth
        is_root = bone.parent < 0
        lines.append(f"{pad}{'ROOT' if is_root else 'JOINT'} {bone.name}")
        lines.append(f"{pad}{{")
        lines.append(f"{pad}  OFFSET {_vector(bone.offset)}")
        lines.append(f"{pad}  CHANNELS {_channels(is_root)}")
        for child in children[index]:
            visit(child, depth + 1)
        if bone.end is not None:
            lines.append(f"{pad}  End Site")
            lines.append(f"{pad}  {{")
            lines.append(f"{pad}    OFFSET {_vector(bone.end)}")
            lines.append(f"{pad}  }}")
        lines.append(f"{pad}}}")

    visit(root, 0)
    return lines


def write_bvh(path: Path, bones: list[Bone], *, fps: float = 30.0, frames: int = 1) -> Path:
    """Пишет BVH. frames > 1 дублирует одну и ту же позу."""
    if not bones:
        raise ValueError("Пустой скелет")
    if not np.isfinite(fps) or fps <= 0:
        raise ValueError("Некорректный fps")
    if frames < 1:
        raise ValueError("frames должен быть >= 1")

    lines = ["HIERARCHY", *_hierarchy(bones), "MOTION", f"Frames: {frames}", f"Frame Time: {1.0 / fps:.10f}"]

    # Порядок значений в MOTION — depth-first, как в иерархии.
    order: list[int] = []
    children: dict[int, list[int]] = {index: [] for index in range(len(bones))}
    for index, bone in enumerate(bones):
        if bone.parent >= 0:
            children[bone.parent].append(index)
    root = next(index for index, bone in enumerate(bones) if bone.parent < 0)

    def collect(index: int) -> None:
        order.append(index)
        for child in children[index]:
            collect(child)

    collect(root)
    values = []
    for index in order:
        bone = bones[index]
        values.extend(_values(bone, bone.parent < 0))
    row = " ".join(_number(value) for value in values)

    # Одна и та же поза на всех кадрах.
    lines.extend(row for _ in range(frames))

    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(lines) + "\n", encoding="ascii")
    return path