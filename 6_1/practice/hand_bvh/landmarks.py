"""Детекция 21 точки кисти через MediaPipe HandLandmarker (Tasks API).

Возвращаются:
    * points — пиксельные координаты исходного изображения (x вправо, y вниз);
    * world  — 3D-точки в метрах от MediaPipe (hand_world_landmarks);
    * depth  — нормированная глубина (hand_landmarks.z).
Точка 0 — запястье, далее по 4 точки на каждый палец.
"""

from __future__ import annotations

import contextlib
import os
from dataclasses import dataclass
from pathlib import Path

import numpy as np

# MediaPipe/LiteRT сыплет INFO-логами в stderr. Гасим их до импорта библиотеки,
# не перебивая значения, если пользователь выставил свои.
os.environ.setdefault("GLOG_minloglevel", "2")
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "3")


@contextlib.contextmanager
def _quiet_stderr():
    """Глушит C-level логи MediaPipe/LiteRT: они пишут напрямую в fd 2.

    Python-трейсбеки не страдают: fd восстанавливается до вывода исключения.
    """
    saved = os.dup(2)
    sink = os.open(os.devnull, os.O_WRONLY)
    try:
        os.dup2(sink, 2)
        yield
    finally:
        os.dup2(saved, 2)
        os.close(saved)
        os.close(sink)

# Индексы точек MediaPipe Hands.
WRIST = 0
THUMB = (1, 2, 3, 4)      # CMC, MCP, IP, TIP
INDEX = (5, 6, 7, 8)      # MCP, PIP, DIP, TIP
MIDDLE = (9, 10, 11, 12)
RING = (13, 14, 15, 16)
PINKY = (17, 18, 19, 20)

# Рёбра для отладочной отрисовки.
HAND_EDGES = (
    (0, 1), (1, 2), (2, 3), (3, 4),
    (0, 5), (5, 6), (6, 7), (7, 8),
    (0, 9), (9, 10), (10, 11), (11, 12),
    (0, 13), (13, 14), (14, 15), (15, 16),
    (0, 17), (17, 18), (18, 19), (19, 20),
    (2, 5), (5, 9), (9, 13), (13, 17),
)


@dataclass
class Hand2D:
    """Одна обнаруженная кисть.

    points: (21, 2) пиксели исходного изображения.
    world:  (21, 3) метры, hand_world_landmarks MediaPipe; начало координат —
            геометрический центр кисти, оси привязаны к камере.
    depth:  (21,) нормированная глубина из hand_landmarks.z (не метры).
    """

    points: np.ndarray                  # (21, 2), пиксели
    handedness: str = "Unknown"         # "Left" / "Right"
    score: float = 0.0
    world: np.ndarray | None = None     # (21, 3), метры
    depth: np.ndarray | None = None     # (21,), нормированная z


def read_image(path: Path) -> np.ndarray:
    """Читает изображение с Unicode-путями (cv2.imread ломается на кириллице)."""
    import cv2

    data = np.fromfile(str(path), dtype=np.uint8)
    image = cv2.imdecode(data, cv2.IMREAD_COLOR)
    if image is None:
        raise ValueError(f"Не удалось прочитать изображение: {path}")
    return image


def write_image(path: Path, image: np.ndarray) -> None:
    import cv2

    ok, buffer = cv2.imencode(path.suffix or ".png", image)
    if not ok:
        raise ValueError(f"Не удалось закодировать изображение: {path}")
    buffer.tofile(str(path))


def detect_hands(
    image_bgr: np.ndarray,
    model_path: Path,
    *,
    max_hands: int = 2,
    detection_confidence: float = 0.3,
    presence_confidence: float = 0.3,
) -> list[Hand2D]:
    """Запускает HandLandmarker в режиме IMAGE (без трекинга между кадрами)."""
    import cv2
    import mediapipe as mp
    from mediapipe.tasks import python as mp_python
    from mediapipe.tasks.python import vision

    options = vision.HandLandmarkerOptions(
        base_options=mp_python.BaseOptions(model_asset_path=str(model_path)),
        running_mode=vision.RunningMode.IMAGE,
        num_hands=max_hands,
        min_hand_detection_confidence=detection_confidence,
        min_hand_presence_confidence=presence_confidence,
    )
    with _quiet_stderr():
        detector = vision.HandLandmarker.create_from_options(options)
        try:
            rgb = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB)
            mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=np.ascontiguousarray(rgb))
            result = detector.detect(mp_image)
        finally:
            close = getattr(detector, "close", None)
            if close is not None:
                close()

    height, width = image_bgr.shape[:2]
    hands: list[Hand2D] = []
    for index, landmarks in enumerate(result.hand_landmarks):
        points = np.array(
            [[landmark.x * width, landmark.y * height] for landmark in landmarks],
            dtype=np.float64,
        )
        if points.shape != (21, 2):
            continue

        depth = np.array([landmark.z for landmark in landmarks], dtype=np.float64)

        world = None
        if index < len(result.hand_world_landmarks):
            world = np.array(
                [[landmark.x, landmark.y, landmark.z] for landmark in result.hand_world_landmarks[index]],
                dtype=np.float64,
            )
            if world.shape != (21, 3):
                world = None

        label, score = "Unknown", 0.0
        if index < len(result.handedness) and result.handedness[index]:
            category = result.handedness[index][0]
            label = category.category_name or "Unknown"
            score = float(category.score)
        hands.append(Hand2D(points=points, handedness=label, score=score, world=world, depth=depth))
    return hands


def draw_debug(image_bgr: np.ndarray, hands: list[Hand2D]) -> np.ndarray:
    """Копия изображения с точками и рёбрами — для визуальной проверки."""
    import cv2

    canvas = image_bgr.copy()
    palette = ((0, 200, 255), (255, 160, 0), (120, 255, 120), (255, 120, 255))
    for index, hand in enumerate(hands):
        color = palette[index % len(palette)]
        for a, b in HAND_EDGES:
            cv2.line(canvas, tuple(np.int32(hand.points[a])), tuple(np.int32(hand.points[b])), color, 2)
        for point in hand.points:
            cv2.circle(canvas, tuple(np.int32(point)), 4, color, -1)
        origin = tuple(np.int32(hand.points[WRIST]))
        cv2.putText(
            canvas,
            f"{hand.handedness} {hand.score:.2f}",
            (origin[0] + 8, origin[1] - 8),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.6,
            color,
            2,
            cv2.LINE_AA,
        )
    return canvas