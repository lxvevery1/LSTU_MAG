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


def kabsch_rotation(source: np.ndarray, target: np.ndarray) -> np.ndarray:
    """Поворот R (det = +1), наилучшим образом переводящий source в target.

    source/target: (N, 3) с одинаковым числом точек. Точки центрируются,
    поэтому перемещение не влияет. Используется для устойчивой оценки
    ориентации ладони между кадрами.
    """
    source = np.asarray(source, dtype=np.float64)
    target = np.asarray(target, dtype=np.float64)
    if source.shape != target.shape or source.ndim != 2 or source.shape[1] != 3:
        raise ValueError("kabsch_rotation ожидает две матрицы (N, 3)")
    source_centered = source - source.mean(axis=0)
    target_centered = target - target.mean(axis=0)
    covariance = source_centered.T @ target_centered
    u, _singular, vt = np.linalg.svd(covariance)
    sign = float(np.sign(np.linalg.det(vt.T @ u.T)))
    if sign == 0.0:
        sign = 1.0
    correction = np.diag([1.0, 1.0, sign])
    return vt.T @ correction @ u.T


def matrix_to_quaternion(matrix: np.ndarray) -> np.ndarray:
    """Матрица поворота -> кватернион (w, x, y, z), единичной длины.

    Устойчивая формула Шеппарда: выбирается наибольшая диагональ, поэтому
    работает и вблизи 180°.
    """
    matrix = np.asarray(matrix, dtype=np.float64)
    trace = float(matrix[0, 0] + matrix[1, 1] + matrix[2, 2])
    if trace > 0.0:
        scale = 2.0 * np.sqrt(trace + 1.0)
        w = 0.25 * scale
        x = (matrix[2, 1] - matrix[1, 2]) / scale
        y = (matrix[0, 2] - matrix[2, 0]) / scale
        z = (matrix[1, 0] - matrix[0, 1]) / scale
    elif matrix[0, 0] >= matrix[1, 1] and matrix[0, 0] >= matrix[2, 2]:
        scale = 2.0 * np.sqrt(1.0 + matrix[0, 0] - matrix[1, 1] - matrix[2, 2])
        w = (matrix[2, 1] - matrix[1, 2]) / scale
        x = 0.25 * scale
        y = (matrix[0, 1] + matrix[1, 0]) / scale
        z = (matrix[0, 2] + matrix[2, 0]) / scale
    elif matrix[1, 1] >= matrix[2, 2]:
        scale = 2.0 * np.sqrt(1.0 + matrix[1, 1] - matrix[0, 0] - matrix[2, 2])
        w = (matrix[0, 2] - matrix[2, 0]) / scale
        x = (matrix[0, 1] + matrix[1, 0]) / scale
        y = 0.25 * scale
        z = (matrix[1, 2] + matrix[2, 1]) / scale
    else:
        scale = 2.0 * np.sqrt(1.0 + matrix[2, 2] - matrix[0, 0] - matrix[1, 1])
        w = (matrix[1, 0] - matrix[0, 1]) / scale
        x = (matrix[0, 2] + matrix[2, 0]) / scale
        y = (matrix[1, 2] + matrix[2, 1]) / scale
        z = 0.25 * scale

    quaternion = np.array([w, x, y, z], dtype=np.float64)
    length = float(np.linalg.norm(quaternion))
    if length < EPS:
        return np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float64)
    return quaternion / length


def quaternion_to_matrix(quaternion: np.ndarray) -> np.ndarray:
    """Кватернион (w, x, y, z) -> матрица поворота 3x3."""
    quaternion = np.asarray(quaternion, dtype=np.float64)
    length = float(np.linalg.norm(quaternion))
    if length < EPS:
        return np.eye(3)
    w, x, y, z = quaternion / length
    return np.array(
        [
            [1.0 - 2.0 * (y * y + z * z), 2.0 * (x * y - w * z), 2.0 * (x * z + w * y)],
            [2.0 * (x * y + w * z), 1.0 - 2.0 * (x * x + z * z), 2.0 * (y * z - w * x)],
            [2.0 * (x * z - w * y), 2.0 * (y * z + w * x), 1.0 - 2.0 * (x * x + y * y)],
        ],
        dtype=np.float64,
    )