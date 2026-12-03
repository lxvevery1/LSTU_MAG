"""Повороты для 3D-рига: матрицы, минимальный поворот, Euler ZXY.

BVH-каналы пишутся в порядке ``Zrotation Xrotation Yrotation``. Blender
интерпретирует такой набор как ``Euler((x, y, z), 'YXZ')``, что соответствует
матрице ``Rz(z) @ Rx(x) @ Ry(y)``. Этой же формулой пользуется наш FK.
"""

from __future__ import annotations

import numpy as np

EPS = 1e-9


def rot_x(angle: float) -> np.ndarray:
    c, s = np.cos(angle), np.sin(angle)
    return np.array([[1.0, 0.0, 0.0], [0.0, c, -s], [0.0, s, c]])


def rot_y(angle: float) -> np.ndarray:
    c, s = np.cos(angle), np.sin(angle)
    return np.array([[c, 0.0, s], [0.0, 1.0, 0.0], [-s, 0.0, c]])


def rot_z(angle: float) -> np.ndarray:
    c, s = np.cos(angle), np.sin(angle)
    return np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]])


def unit(vector: np.ndarray) -> np.ndarray:
    vector = np.asarray(vector, dtype=np.float64)
    length = float(np.linalg.norm(vector))
    if length < EPS:
        raise ValueError("Нулевой вектор направления")
    return vector / length


def _skew(vector: np.ndarray) -> np.ndarray:
    x, y, z = vector
    return np.array([[0.0, -z, y], [z, 0.0, -x], [-y, x, 0.0]])


def rotation_between(source: np.ndarray, target: np.ndarray) -> np.ndarray:
    """Минимальный поворот R, переводящий единичный source в target."""
    a = unit(source)
    b = unit(target)
    cross = np.cross(a, b)
    cosine = float(np.clip(np.dot(a, b), -1.0, 1.0))

    if cosine < -1.0 + 1e-9:
        # 180 градусов: ось перпендикулярна source, выбираем устойчивую.
        axis = np.cross(a, np.array([1.0, 0.0, 0.0]))
        if np.linalg.norm(axis) < 1e-6:
            axis = np.cross(a, np.array([0.0, 1.0, 0.0]))
        axis = unit(axis)
        skew = _skew(axis)
        return np.eye(3) + 2.0 * (skew @ skew)

    skew = _skew(cross)
    return np.eye(3) + skew + (skew @ skew) / (1.0 + cosine)


def matrix_from_euler_zxy(z: float, x: float, y: float) -> np.ndarray:
    """Матрица для BVH-каналов Zrotation, Xrotation, Yrotation."""
    return rot_z(z) @ rot_x(x) @ rot_y(y)


def euler_zxy_from_matrix(matrix: np.ndarray) -> tuple[float, float, float]:
    """Разложение R = Rz(z) @ Rx(x) @ Ry(y) -> (z, x, y) в радианах."""
    matrix = np.asarray(matrix, dtype=np.float64)
    x = float(np.arcsin(np.clip(matrix[2, 1], -1.0, 1.0)))
    cos_x = float(np.cos(x))
    if abs(cos_x) > 1e-7:
        y = float(np.arctan2(-matrix[2, 0], matrix[2, 2]))
        z = float(np.arctan2(-matrix[0, 1], matrix[1, 1]))
    else:
        # Gimbal lock: x = ±90°, z и y неразличимы; кладём y = 0.
        y = 0.0
        z = float(np.arctan2(matrix[1, 0], matrix[0, 0]))
    return z, x, y