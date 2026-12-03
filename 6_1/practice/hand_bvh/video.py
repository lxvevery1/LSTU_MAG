"""Видео -> mногокадровая BVH-анимация кисти.

Пайплайн:
    1. MediaPipe HandLandmarker в режиме ``VIDEO`` (с трекингом между кадрами).
    2. Выбор одной кисти (по умолчанию — доминирующая сторона).
    3. Заполнение пропусков: внутренние — линейно, края — по флагу ``pad``.
    4. ``hand_world_landmarks`` переводятся в систему BVH (Y вверх),
       нормируются на ``--hand-length`` и решаются в локальные повороты
       относительно фиксированного rest-скелета.
    5. Корень получает перемещение из 2D-запястья и поворот из ориентации
       ладони (ладонный базис).
    6. Повороты (кватернионы) и перемещение сглаживаются гауссом.
    7. Многоcdровый BVH.

Система координат:
    * MediaPipe world: x вправо, y вниз, z от камеры;
    * BVH: x вправо, y вверх, z к зрителю: ``(x, -y, -z)``;
    * запястье — в начале координат, метры.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np

from .landmarks import HAND_EDGES, _quiet_stderr
from .rig import FINGERS, Bone, fk
from .rotations import (
    kabsch_rotation,
    matrix_to_quaternion,
    quaternion_to_matrix,
    rotation_between,
    unit,
)

VIDEO_SUFFIXES = {".mp4", ".avi", ".mov", ".mkv", ".webm", ".m4v", ".mpg", ".mpeg"}

# MediaPipe world -> BVH: поворот на 180° вокруг X (det = +1).
WORLD_TO_BVH = np.array([1.0, -1.0, -1.0], dtype=np.float64)

MIDDLE_CHAIN = (0, 9, 10, 11, 12)


@dataclass
class VideoFrame:
    """Один кадр видео и найденная на нём кисть."""

    index: int
    points_px: np.ndarray | None = None   # (21, 2), пиксели исходного кадра
    world: np.ndarray | None = None       # (21, 3), метры MediaPipe
    depth: np.ndarray | None = None       # (21,), нормированная z
    handedness: str = "Unknown"
    score: float = 0.0
    timestamp_ms: int = 0

    @property
    def detected(self) -> bool:
        return self.points_px is not None and self.world is not None


@dataclass
class VideoDetection:
    path: Path
    fps: float
    width: int
    height: int
    frame_count: int
    frames: list[VideoFrame]

    @property
    def detected_count(self) -> int:
        return sum(frame.detected for frame in self.frames)


@dataclass
class VideoAnimation:
    detection: VideoDetection
    side: str
    start: int
    end: int
    rest_frame: int
    rest_bones: list[Bone]
    poses: list[list[Bone]]
    points_bvh: np.ndarray                # (T, 21, 3), входные точки после заполнения
    translation: np.ndarray               # (T, 3)
    scale_m_per_px: float
    origin_px: np.ndarray                 # (2,), точка отсчёта перемещения корня
    filled_frames: list[int]
    mislabeled_frames: list[int]          # кадры с чужой меткой (зеркальный скелет)
    spike_frames: list[int]               # кадры с сорванной глубиной (выбросы)
    reconstruction_raw: np.ndarray        # (T,), метры
    reconstruction_smoothed: np.ndarray   # (T,), метры

    @property
    def frame_count(self) -> int:
        return len(self.poses)

    @property
    def fps(self) -> float:
        return self.detection.fps


# --------------------------------------------------------------------------- #
# Детекция
# --------------------------------------------------------------------------- #


def _choose_hand(result, expected: str) -> int | None:
    candidates = list(range(len(result.hand_landmarks)))
    if not candidates:
        return None
    if expected in ("left", "right"):
        matches = [
            index
            for index in candidates
            if result.handedness[index]
            and result.handedness[index][0].category_name.lower() == expected
        ]
        if matches:
            candidates = matches
    return max(
        candidates,
        key=lambda index: (
            float(result.handedness[index][0].score) if result.handedness[index] else 0.0
        ),
    )


def detect_video(
    path: Path,
    model_path: Path,
    *,
    max_hands: int = 1,
    detection_confidence: float = 0.3,
    presence_confidence: float = 0.3,
    tracking_confidence: float = 0.3,
    process_width: int = 960,
    expected_hand: str = "auto",
    verbose: bool = False,
) -> VideoDetection:
    """Прогоняет видео через HandLandmarker в режиме VIDEO."""
    import cv2
    import mediapipe as mp
    from mediapipe.tasks import python as mp_python
    from mediapipe.tasks.python import vision

    path = Path(path)
    capture = cv2.VideoCapture(str(path))
    if not capture.isOpened():
        raise ValueError(f"Не удалось открыть видео: {path}")

    fps = float(capture.get(cv2.CAP_PROP_FPS)) or 30.0
    frame_count = int(capture.get(cv2.CAP_PROP_FRAME_COUNT))
    width = int(capture.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(capture.get(cv2.CAP_PROP_FRAME_HEIGHT))
    if width <= 0 or height <= 0:
        capture.release()
        raise ValueError(f"Не удалось прочитать размеры видео: {path}")

    target_width = min(process_width, width)
    target_height = int(round(height * target_width / width))

    options = vision.HandLandmarkerOptions(
        base_options=mp_python.BaseOptions(model_asset_path=str(model_path)),
        running_mode=vision.RunningMode.VIDEO,
        num_hands=max_hands,
        min_hand_detection_confidence=detection_confidence,
        min_hand_presence_confidence=presence_confidence,
        min_tracking_confidence=tracking_confidence,
    )

    frames: list[VideoFrame] = []
    with _quiet_stderr():
        detector = vision.HandLandmarker.create_from_options(options)
        try:
            index = 0
            while True:
                ok, frame = capture.read()
                if not ok:
                    break
                small = cv2.resize(
                    frame, (target_width, target_height), interpolation=cv2.INTER_AREA
                )
                rgb = cv2.cvtColor(small, cv2.COLOR_BGR2RGB)
                mp_image = mp.Image(
                    image_format=mp.ImageFormat.SRGB, data=np.ascontiguousarray(rgb)
                )
                timestamp = int(round(index * 1000.0 / fps))
                if frames and timestamp <= frames[-1].timestamp_ms:
                    timestamp = frames[-1].timestamp_ms + 1
                result = detector.detect_for_video(mp_image, timestamp)

                record = VideoFrame(index=index, timestamp_ms=timestamp)
                chosen = _choose_hand(result, expected_hand)
                if chosen is not None:
                    landmarks = result.hand_landmarks[chosen]
                    world = result.hand_world_landmarks[chosen]
                    record.points_px = np.array(
                        [[lm.x * width, lm.y * height] for lm in landmarks],
                        dtype=np.float64,
                    )
                    record.world = np.array(
                        [[lm.x, lm.y, lm.z] for lm in world],
                        dtype=np.float64,
                    )
                    record.depth = np.array([lm.z for lm in landmarks], dtype=np.float64)
                    if result.handedness and result.handedness[chosen]:
                        category = result.handedness[chosen][0]
                        record.handedness = category.category_name or "Unknown"
                        record.score = float(category.score)
                frames.append(record)
                index += 1
                if verbose and index % 30 == 0:
                    print(f"  видео: {index} кадров, найдено {sum(f.detected for f in frames)}")
        finally:
            detector.close()
    capture.release()

    if frame_count <= 0:
        frame_count = len(frames)

    return VideoDetection(
        path=path,
        fps=fps,
        width=width,
        height=height,
        frame_count=frame_count,
        frames=frames,
    )


# --------------------------------------------------------------------------- #
# Подготовка данных
# --------------------------------------------------------------------------- #


def middle_chain_length_px(points_px: np.ndarray) -> float:
    """Длина цепочки запястье -> MCP -> PIP -> DIP -> TIP в пикселях."""
    return float(
        sum(
            np.linalg.norm(points_px[b] - points_px[a])
            for a, b in zip(MIDDLE_CHAIN[:-1], MIDDLE_CHAIN[1:])
        )
    )


def middle_chain_length_3d(points: np.ndarray) -> float:
    return float(
        sum(
            np.linalg.norm(points[b] - points[a])
            for a, b in zip(MIDDLE_CHAIN[:-1], MIDDLE_CHAIN[1:])
        )
    )


def world_to_bvh(points_world: np.ndarray, hand_length: float) -> np.ndarray:
    """MediaPipe world -> BVH-точки: Y вверх, запястье в нуле, заданная длина."""
    points = np.asarray(points_world, dtype=np.float64) * WORLD_TO_BVH
    points = points - points[0]
    current = middle_chain_length_3d(points)
    if current < 1e-9:
        raise ValueError("Нулевая длина кисти в hand_world_landmarks")
    return points * (hand_length / current)


PALM_POINTS = (0, 5, 9, 13, 17)  # запястье + MCP указательного..мизинца


def palm_rotation(reference: np.ndarray, points: np.ndarray) -> np.ndarray:
    """Глобальный поворот ладони: Kabsch по запястью и четырём MCP.

    Базис из трёх точек может перевернуться, когда ладонь видна с ребра.
    Подгонка по пяти точкам устойчивее и не даёт скачков на 180°.
    """
    indices = list(PALM_POINTS)
    return kabsch_rotation(reference[indices], points[indices])


def _rotation_angle_deg(first: np.ndarray, second: np.ndarray) -> float:
    """Угол между двумя матрицами поворота, градусы."""
    cosine = (float(np.trace(first.T @ second)) - 1.0) * 0.5
    return float(np.degrees(np.arccos(np.clip(cosine, -1.0, 1.0))))


def orientation_spikes(
    points: np.ndarray,
    valid: np.ndarray,
    *,
    max_step_deg: float = 60.0,
    isolation_ratio: float = 2.0,
    min_excess_deg: float = 45.0,
) -> list[int]:
    """Изолированные кадры с сорванной ориентацией (глубина на ребре ладони).

    ``hand_world_landmarks`` ненадёжны, когда ладонь видна с ребра: оценка
    глубины переворачивается, и кадр выпадает из плавной траектории. Такой
    кадр отличается от обоих соседей сильнее, чем соседи друг от друга.
    Быстрое, но настоящее движение под это не попадает: там и прямой
    поворот между соседями большой.
    """
    known = np.flatnonzero(valid)
    if known.size < 3:
        return []
    reference = points[int(known[0])]
    rotations = {
        int(index): palm_rotation(reference, points[int(index)]) for index in known
    }
    spikes: list[int] = []
    for position in range(1, known.size - 1):
        previous = int(known[position - 1])
        current = int(known[position])
        following = int(known[position + 1])
        if current != previous + 1 or following != current + 1:
            continue  # соседи не являются соседними кадрами — не трогаем
        step_in = _rotation_angle_deg(rotations[previous], rotations[current])
        step_out = _rotation_angle_deg(rotations[current], rotations[following])
        direct = _rotation_angle_deg(rotations[previous], rotations[following])
        if max(step_in, step_out) < max_step_deg:
            continue
        if step_in + step_out > isolation_ratio * direct + min_excess_deg:
            spikes.append(current)
    return spikes


def median_segment_lengths(points_list: list[np.ndarray]) -> dict[str, list[float]]:
    """Медианные длины сегментов по кадрам: (метакарпаль + 3 фаланги)."""
    result: dict[str, list[float]] = {}
    for finger, meta, chain in FINGERS:
        values = [[], [], [], []]
        for points in points_list:
            values[0].append(float(np.linalg.norm(points[meta] - points[0])))
            values[1].append(float(np.linalg.norm(points[chain[0]] - points[meta])))
            values[2].append(float(np.linalg.norm(points[chain[1]] - points[chain[0]])))
            values[3].append(float(np.linalg.norm(points[chain[2]] - points[chain[1]])))
        result[finger] = [float(np.median(item)) if item else 0.0 for item in values]
    return result


def build_rest_rig(
    reference: np.ndarray,
    side: str,
    lengths: dict[str, list[float]],
) -> list[Bone]:
    """Rest-скелет видео: корень, 5 метакарпальных суставов и 3 фаланги.

    Метакарпальный сустав сидит в запястье (OFFSET 0) и нацеливает свой
    дочерний OFFSET на MCP. Поэтому каждая из 21 точки воспроизводится
    точно, включая подвижное основание большого пальца.
    """
    bones = [Bone(f"{side}Hand", -1, np.zeros(3), None)]
    for finger, meta, _chain in FINGERS:
        meta_dir = unit(reference[meta] - reference[0])
        bone_lengths = lengths[finger]

        meta_joint = len(bones)
        bones.append(
            Bone(
                name=f"{side}{finger}Meta",
                parent=0,
                offset=np.zeros(3),
                rest_dir=meta_dir.copy(),
            )
        )

        parent = meta_joint
        for step in range(3):
            end = None
            if step == 2:
                end = meta_dir * bone_lengths[3]
            bones.append(
                Bone(
                    name=f"{side}{finger}{step + 1}",
                    parent=parent,
                    offset=meta_dir * bone_lengths[step],
                    rest_dir=meta_dir.copy(),
                    end=end,
                )
            )
            parent = len(bones) - 1
    return bones


def _clone_bone(bone: Bone) -> Bone:
    return Bone(
        name=bone.name,
        parent=bone.parent,
        offset=bone.offset.copy(),
        rest_dir=None if bone.rest_dir is None else bone.rest_dir.copy(),
        end=None if bone.end is None else bone.end.copy(),
        angle=bone.angle,
        rotation=None if bone.rotation is None else bone.rotation.copy(),
    )


def solve_pose(
    rest_bones: list[Bone],
    points: np.ndarray,
    root_rotation: np.ndarray,
    root_position: np.ndarray,
) -> list[Bone]:
    """Локальные повороты кадра относительно фиксированного rest."""
    pose = [_clone_bone(bone) for bone in rest_bones]
    pose[0].offset = np.asarray(root_position, dtype=np.float64).copy()
    pose[0].rotation = np.asarray(root_rotation, dtype=np.float64).copy()

    index = 1
    for _finger, meta, chain in FINGERS:
        rest_dir = rest_bones[index].rest_dir
        directions = (
            unit(points[meta] - points[0]),
            unit(points[chain[0]] - points[meta]),
            unit(points[chain[1]] - points[chain[0]]),
            unit(points[chain[2]] - points[chain[1]]),
        )
        worlds = [rotation_between(rest_dir, direction) for direction in directions]

        # Метакарпаль: мировой поворот нацеливает OFFSET на MCP.
        pose[index].rotation = root_rotation.T @ worlds[0]
        for step in range(1, 4):
            pose[index + step].rotation = worlds[step - 1].T @ worlds[step]
        index += 4
    return pose


def pose_landmarks(pose: list[Bone], root_position: np.ndarray | None = None) -> np.ndarray:
    """21 точка кисти из позы рига (в порядке MediaPipe)."""
    positions, rotations = fk(pose, root_position=root_position)
    result = np.zeros((21, 3), dtype=np.float64)
    result[0] = positions[0]
    index = 1
    for _finger, meta, chain in FINGERS:
        result[meta] = positions[index + 1]          # MCP — голова первой фаланги
        result[chain[0]] = positions[index + 2]      # PIP
        result[chain[1]] = positions[index + 3]      # DIP
        result[chain[2]] = positions[index + 3] + rotations[index + 3] @ pose[index + 3].end
        index += 4
    return result


def reconstruction_error(points: np.ndarray, pose: list[Bone]) -> float:
    """Максимальная ошибка FK относительно точек кадра (запястье в нуле)."""
    reconstructed = pose_landmarks(pose, root_position=np.zeros(3))
    return float(np.linalg.norm(reconstructed - points, axis=1).max())


# --------------------------------------------------------------------------- #
# Сглаживание
# --------------------------------------------------------------------------- #


def _gaussian(values: np.ndarray, sigma: float) -> np.ndarray:
    """Гауссово сглаживание вдоль первого измерения (края — edge pad)."""
    values = np.asarray(values, dtype=np.float64)
    if sigma <= 0.0 or values.shape[0] < 2:
        return values.copy()
    radius = max(1, int(round(3.0 * sigma)))
    offsets = np.arange(-radius, radius + 1, dtype=np.float64)
    kernel = np.exp(-0.5 * (offsets / sigma) ** 2)
    kernel /= kernel.sum()

    pad = [(radius, radius)] + [(0, 0)] * (values.ndim - 1)
    padded = np.pad(values, pad, mode="edge")
    result = np.empty_like(values)
    for tail in np.ndindex(values.shape[1:]):
        channel = (slice(None),) + tail
        result[channel] = np.convolve(padded[channel], kernel, mode="valid")
    return result


def smooth_poses(poses: list[list[Bone]], sigma: float) -> None:
    """Сглаживает локальные повороты (кватернионы) и перемещение корня."""
    if sigma <= 0.0 or len(poses) < 2:
        return
    count = len(poses[0])

    for bone_index in range(count):
        quaternions = []
        previous = None
        for pose in poses:
            rotation = pose[bone_index].rotation
            quaternion = matrix_to_quaternion(rotation if rotation is not None else np.eye(3))
            if previous is not None and float(np.dot(quaternion, previous)) < 0.0:
                quaternion = -quaternion
            quaternions.append(quaternion)
            previous = quaternion
        smoothed = _gaussian(np.array(quaternions), sigma)
        norms = np.linalg.norm(smoothed, axis=1, keepdims=True)
        smoothed = smoothed / np.maximum(norms, 1e-12)
        for pose, quaternion in zip(poses, smoothed):
            pose[bone_index].rotation = quaternion_to_matrix(quaternion)

    translations = np.array([pose[0].offset for pose in poses], dtype=np.float64)
    translations = _gaussian(translations, sigma)
    for pose, translation in zip(poses, translations):
        pose[0].offset = translation


# --------------------------------------------------------------------------- #
# Сборка анимации
# --------------------------------------------------------------------------- #


def _fill_gaps(
    values: np.ndarray,
    valid: np.ndarray,
    start: int,
    end: int,
) -> np.ndarray:
    """Линейно заполняет внутренние пропуски, края держит постоянными."""
    local = values[start : end + 1].copy()
    local_valid = valid[start : end + 1]
    known = np.flatnonzero(local_valid)
    if known.size == 0:
        raise ValueError("В выбранном диапазоне нет ни одного кадра с кистью")

    local[: known[0]] = local[known[0]]
    local[known[-1] + 1 :] = local[known[-1]]

    for index in range(known[0] + 1, known[-1]):
        if local_valid[index]:
            continue
        previous = index - 1
        while previous >= 0 and not local_valid[previous]:
            previous -= 1
        following = index + 1
        while following < len(local_valid) and not local_valid[following]:
            following += 1
        alpha = (index - previous) / float(following - previous)
        local[index] = (1.0 - alpha) * local[previous] + alpha * local[following]
    return local


def build_video_animation(
    detection: VideoDetection,
    *,
    side: str = "Left",
    hand_length: float = 0.19,
    start: int | None = None,
    end: int | None = None,
    pad: str = "trim",
    smooth: float = 2.0,
    rest_frame: int | None = None,
    origin: str = "reference",
) -> VideoAnimation:
    """Строит покадровые позы по результатам детекции видео."""
    if pad not in ("trim", "hold"):
        raise ValueError("pad должен быть 'trim' или 'hold'")
    if origin not in ("reference", "center"):
        raise ValueError("origin должен быть 'reference' или 'center'")

    frames = detection.frames
    detected = np.array([frame.detected for frame in frames], dtype=bool)
    if not detected.any():
        raise ValueError("Кисть не найдена ни на одном кадре видео")

    # MediaPipe иногда путает Left/Right, и вместе с меткой зеркалит
    # hand_world_landmarks. Такие кадры нельзя смешивать с остальными:
    # получаются скачки ориентации на 180°. Выбрасываем их и заполняем.
    labels = np.array([frame.handedness for frame in frames])
    if side in ("Left", "Right"):
        consistent = detected & ((labels == side) | ~np.isin(labels, ("Left", "Right")))
    else:
        consistent = detected
    mislabeled = [
        index
        for index in range(len(frames))
        if detected[index] and labels[index] in ("Left", "Right") and labels[index] != side
    ]
    if not consistent.any():
        raise ValueError(
            f"Все найденные кадры помечены чужой рукой (нужна {side}); "
            "попробуйте --hand left/right или --swap-hands"
        )

    points_px = np.full((len(frames), 21, 2), np.nan, dtype=np.float64)
    world = np.full((len(frames), 21, 3), np.nan, dtype=np.float64)
    for frame in frames:
        if frame.detected:
            points_px[frame.index] = frame.points_px
            world[frame.index] = frame.world

    # Сорванная глубина на кадрах «с ребра» даёт одиночные выбросы
    # ориентации. Убираем их и заполняем линейно, как и зеркальные кадры.
    spikes = orientation_spikes(world, consistent)
    if spikes:
        consistent = consistent.copy()
        consistent[spikes] = False
    if not consistent.any():
        raise ValueError("После отбраковки выбросов не осталось валидных кадров")

    valid = consistent
    known = np.flatnonzero(valid)
    first_known, last_known = int(known[0]), int(known[-1])

    start = first_known if start is None else max(0, int(start))
    end = last_known if end is None else min(len(frames) - 1, int(end))
    if pad == "trim":
        start = max(start, first_known)
        end = min(end, last_known)
    if end < start:
        raise ValueError("Пустой диапазон кадров")

    px = _fill_gaps(points_px, valid, start, end)
    world_filled = _fill_gaps(world, valid, start, end)

    local_valid = valid[start : end + 1]
    filled_frames = [
        start + index for index, is_valid in enumerate(local_valid) if not is_valid
    ]

    # Нормированные 3D-точки в системе BVH.
    points_bvh = np.array(
        [world_to_bvh(item, hand_length) for item in world_filled], dtype=np.float64
    )
    actual_points = [
        points_bvh[index]
        for index in np.flatnonzero(local_valid)
    ]

    # Rest: по умолчанию самый раскрытый кадр (максимум суммы запястье -> кончики).
    if rest_frame is None:
        extensions = []
        for index in np.flatnonzero(local_valid):
            points = points_bvh[index]
            extensions.append(
                float(
                    sum(
                        np.linalg.norm(points[chain[2]] - points[0])
                        for _finger, _meta, chain in FINGERS
                    )
                )
            )
        rest_local = int(np.argmax(extensions))
        rest_index = start + rest_local
    else:
        rest_index = int(rest_frame)
        if not (start <= rest_index <= end):
            raise ValueError(
                f"rest-frame {rest_index} вне диапазона {start}..{end}"
            )
        rest_local = rest_index - start

    reference = points_bvh[rest_local]
    lengths = median_segment_lengths(actual_points)
    rest_bones = build_rest_rig(reference, side, lengths)

    # Масштаб для перемещения корня: метры на пиксель.
    chain_lengths_px = [
        middle_chain_length_px(px[index])
        for index in np.flatnonzero(local_valid)
    ]
    scale = hand_length / float(np.median(chain_lengths_px))

    if origin == "reference":
        origin_px = px[rest_local, 0]
    else:
        origin_px = np.array([detection.width / 2.0, detection.height / 2.0])

    poses: list[list[Bone]] = []
    translations = []
    raw_errors = []
    for index in range(points_bvh.shape[0]):
        points = points_bvh[index]
        root_rotation = palm_rotation(reference, points)
        wrist_px = px[index, 0]
        translation = np.array(
            [
                (wrist_px[0] - origin_px[0]) * scale,
                -(wrist_px[1] - origin_px[1]) * scale,
                0.0,
            ],
            dtype=np.float64,
        )
        pose = solve_pose(rest_bones, points, root_rotation, translation)
        poses.append(pose)
        translations.append(translation)
        raw_errors.append(reconstruction_error(points, pose))

    smoothed = smooth > 0.0
    if smoothed:
        smooth_poses(poses, smooth)
        smoothed_errors = np.array(
            [reconstruction_error(points_bvh[i], pose) for i, pose in enumerate(poses)]
        )
    else:
        smoothed_errors = np.array(raw_errors)

    # Перемещение корня — уже после сглаживания, как в готовых позах.
    translations = [pose[0].offset.copy() for pose in poses]

    return VideoAnimation(
        detection=detection,
        side=side,
        start=start,
        end=end,
        rest_frame=rest_index,
        rest_bones=rest_bones,
        poses=poses,
        points_bvh=points_bvh,
        translation=np.array(translations, dtype=np.float64),
        scale_m_per_px=scale,
        origin_px=origin_px,
        filled_frames=filled_frames,
        mislabeled_frames=mislabeled,
        spike_frames=spikes,
        reconstruction_raw=np.array(raw_errors, dtype=np.float64),
        reconstruction_smoothed=smoothed_errors,
    )


def dominant_hand(detection: VideoDetection, fallback: str = "Left") -> str:
    """Самая частая метка руки среди найденных кадров."""
    labels = [
        frame.handedness
        for frame in detection.frames
        if frame.detected and frame.handedness in ("Left", "Right")
    ]
    if not labels:
        return fallback
    values, counts = np.unique(labels, return_counts=True)
    return str(values[int(np.argmax(counts))])


def projected_points(animation: VideoAnimation, index: int) -> np.ndarray:
    """Проекция позы рига обратно в пиксели (ортографически, вдоль Z)."""
    points = pose_landmarks(animation.poses[index])
    pixels = np.empty((21, 2), dtype=np.float64)
    pixels[:, 0] = animation.origin_px[0] + points[:, 0] / animation.scale_m_per_px
    pixels[:, 1] = animation.origin_px[1] - points[:, 1] / animation.scale_m_per_px
    return pixels


def write_debug_video(animation: VideoAnimation, output_path: Path) -> Path:
    """Пишет видео с наложением: зелёный — MediaPipe, красный — риг."""
    import cv2

    detection = animation.detection
    capture = cv2.VideoCapture(str(detection.path))
    if not capture.isOpened():
        raise ValueError(f"Не удалось открыть видео: {detection.path}")

    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    writer = cv2.VideoWriter(
        str(output_path),
        cv2.VideoWriter_fourcc(*"mp4v"),
        detection.fps,
        (detection.width, detection.height),
    )
    try:
        for frame in detection.frames:
            ok, image = capture.read()
            if not ok:
                break
            if frame.detected:
                for a, b in HAND_EDGES:
                    cv2.line(
                        image,
                        tuple(np.int32(frame.points_px[a])),
                        tuple(np.int32(frame.points_px[b])),
                        (0, 210, 0),
                        2,
                    )
                for point in frame.points_px:
                    cv2.circle(image, tuple(np.int32(point)), 4, (0, 210, 0), -1)

            if animation.start <= frame.index <= animation.end:
                pixels = projected_points(animation, frame.index - animation.start)
                for a, b in HAND_EDGES:
                    cv2.line(
                        image,
                        tuple(np.int32(pixels[a])),
                        tuple(np.int32(pixels[b])),
                        (0, 0, 255),
                        2,
                    )
                for point in pixels:
                    cv2.circle(image, tuple(np.int32(point)), 4, (0, 0, 255), -1)
                cv2.putText(
                    image,
                    f"{frame.index}  {animation.side}",
                    (24, 52),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    1.1,
                    (255, 255, 255),
                    3,
                    cv2.LINE_AA,
                )
            writer.write(image)
    finally:
        writer.release()
        capture.release()
    return output_path