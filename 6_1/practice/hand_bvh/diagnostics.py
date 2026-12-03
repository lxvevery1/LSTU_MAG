"""Диагностика 3D-точек MediaPipe.

Проверяем две вещи без знания интринсиков камеры:

* affine reprojection error — можно ли аффинной камерой (8 DOF) спроецировать
  3D-точки обратно в пиксели; малое RMS значит, что x/y/z согласованы между собой;
* отношение длин сегментов 3D / 2D — если Z осмысленная, длина в 3D должна быть
  не меньше проецируемой 2D-длины (в пределах шума), но и не сильно больше.
"""

from __future__ import annotations

import numpy as np

from .landmarks import WRIST
from .rig import FINGERS


def affine_reprojection_rms(world: np.ndarray, points_px: np.ndarray) -> float:
    """RMS ошибки проекции 3D -> 2D аффинной камерой, в пикселях."""
    world = np.asarray(world, dtype=np.float64)
    points_px = np.asarray(points_px, dtype=np.float64)
    if world.shape != (21, 3) or points_px.shape != (21, 2):
        raise ValueError("Ожидались world (21, 3) и points_px (21, 2)")

    # dst ~ [x, y, z, 1] @ M; M — 4x2, аффинная камера.
    source = np.column_stack([world, np.ones(len(world))])
    matrix, *_ = np.linalg.lstsq(source, points_px, rcond=None)
    residual = source @ matrix - points_px
    return float(np.sqrt(np.mean(np.sum(residual * residual, axis=1))))


def bone_length_ratios(world: np.ndarray, points_px: np.ndarray) -> np.ndarray:
    """Отношения 3D-длин сегментов к 2D-длинам в масштабе этой же кисти.

    Масштаб берётся по длине запястье -> кончик среднего пальца. Так мы не
    зависим от абсолютного масштаба world landmarks (он у монокулярной модели
    приблизительный) и проверяем только форму.
    """
    world = np.asarray(world, dtype=np.float64)
    points_px = np.asarray(points_px, dtype=np.float64)
    hand_3d = float(np.linalg.norm(world[12] - world[0]))
    hand_2d = float(np.linalg.norm(points_px[12] - points_px[0]))
    if hand_2d < 1e-9:
        raise ValueError("Нулевая длина кисти в пикселях")
    scale = hand_3d / hand_2d

    ratios: list[float] = []
    for _, meta, chain in FINGERS:
        pairs = ((WRIST, meta), (meta, chain[0]), (chain[0], chain[1]), (chain[1], chain[2]))
        for a, b in pairs:
            length_3d = float(np.linalg.norm(world[b] - world[a]))
            length_2d = float(np.linalg.norm(points_px[b] - points_px[a])) * scale
            if length_2d > 1e-9:
                ratios.append(length_3d / length_2d)
    return np.asarray(ratios, dtype=np.float64)