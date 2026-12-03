"""Запись BVH: иерархия + один кадр (или несколько одинаковых).

Формат:
    * Y вверх, метры;
    * корень — 6 каналов (позиция + поворот), остальные — 3 поворота;
    * порядок вращений ``Zrotation Xrotation Yrotation``: R = Rz @ Rx @ Ry;
    * для 2D X/Y всегда 0, для 3D углы берутся из матрицы поворота кости;
    * End Site у концевой фаланги каждого пальца.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np

from .rig import Bone
from .rotations import euler_zxy_from_matrix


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
    if bone.rotation is None:
        rotation = [float(np.degrees(bone.angle)), 0.0, 0.0]
    else:
        z, x, y = euler_zxy_from_matrix(bone.rotation)
        rotation = [float(np.degrees(z)), float(np.degrees(x)), float(np.degrees(y))]
    if is_root:
        return [float(bone.offset[0]), float(bone.offset[1]), float(bone.offset[2]), *rotation]
    return rotation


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


def _depth_first_order(bones: list[Bone]) -> list[int]:
    """Порядок значений в MOTION — depth-first, как в иерархии."""
    children: dict[int, list[int]] = {index: [] for index in range(len(bones))}
    for index, bone in enumerate(bones):
        if bone.parent >= 0:
            children[bone.parent].append(index)
    roots = [index for index, bone in enumerate(bones) if bone.parent < 0]
    if len(roots) != 1:
        raise ValueError("В BVH должен быть ровно один корень")
    order: list[int] = []

    def collect(index: int) -> None:
        order.append(index)
        for child in children[index]:
            collect(child)

    collect(roots[0])
    return order


def _motion_row(bones: list[Bone], order: list[int]) -> str:
    values: list[float] = []
    for index in order:
        bone = bones[index]
        values.extend(_values(bone, bone.parent < 0))
    return " ".join(_number(value) for value in values)


def write_bvh_animation(
    path: Path,
    rest_bones: list[Bone],
    poses: list[list[Bone]],
    *,
    fps: float = 30.0,
) -> Path:
    """Пишет mногокадровый BVH.

    rest_bones задают иерархию (OFFSET и End Site) и не должны содержать
    перемещения корня. poses — покадровые позы с той же структурой.
    """
    if not rest_bones:
        raise ValueError("Пустой скелет")
    if not poses:
        raise ValueError("Нет кадров анимации")
    if not np.isfinite(fps) or fps <= 0:
        raise ValueError("Некорректный fps")

    expected = [(bone.name, bone.parent) for bone in rest_bones]
    for frame_index, pose in enumerate(poses):
        if len(pose) != len(rest_bones):
            raise ValueError(f"Кадр {frame_index}: разное число костей")
        for bone, reference in zip(pose, rest_bones):
            if (bone.name, bone.parent) != (reference.name, reference.parent):
                raise ValueError(f"Кадр {frame_index}: структура скелета не совпадает")

    order = _depth_first_order(rest_bones)
    lines = [
        "HIERARCHY",
        *_hierarchy(rest_bones),
        "MOTION",
        f"Frames: {len(poses)}",
        f"Frame Time: {1.0 / fps:.10f}",
    ]
    lines.extend(_motion_row(pose, order) for pose in poses)

    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(lines) + "\n", encoding="ascii")
    return path


def write_bvh(path: Path, bones: list[Bone], *, fps: float = 30.0, frames: int = 1) -> Path:
    """Пишет BVH. frames > 1 дублирует одну и ту же позу."""
    if not bones:
        raise ValueError("Пустой скелет")
    if not np.isfinite(fps) or fps <= 0:
        raise ValueError("Некорректный fps")
    if frames < 1:
        raise ValueError("frames должен быть >= 1")
    return write_bvh_animation(path, bones, [bones] * frames, fps=fps)
