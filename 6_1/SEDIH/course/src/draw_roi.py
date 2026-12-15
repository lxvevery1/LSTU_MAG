"""Отладочная отрисовка ROI (bbox) поверх кадра.

Что рисуется:
    pose ROI      — квадратный кроп вокруг запястья, который `pipeline.py`
                    реально подаёт в HandLandmarker (голубой);
    MP hand ROI   — внутренний NormalizedRect MediaPipe, восстановленный по
                    21 точке кисти тем же преобразованием, что в графе:
                    HandLandmarksToRectCalculator + RectTransformation
                    (scale 2.0, shift_y -0.1, square_long) — малиновый;
    hand bbox     — обычный axis-aligned bbox по найденным точкам (зелёный).

Примеры:
    python src/draw_roi.py data/raw/hf/data/000648952_02_l.jpg
    python src/draw_roi.py data/raw/hf/data/000648952_02_l.jpg -o results/figs/roi_bbox.png
    python src/draw_roi.py --video results/renders/sample_clip_source.mp4 --frame 0
    python src/draw_roi.py img.jpg --no-mp-roi      # только pose ROI и bbox кисти
"""

from __future__ import annotations

import argparse
import math
from pathlib import Path

import cv2
import numpy as np

from pipeline import EstimatorConfig, HandPoseEstimator, draw_hands

COLOR_POSE = (255, 210, 0)    # BGR: голубой
COLOR_MP = (255, 0, 255)      # BGR: малиновый
COLOR_BBOX = (60, 210, 60)    # BGR: зелёный


# --- геометрия --------------------------------------------------------------
def _normalize_radians(angle: float) -> float:
    return angle - 2 * math.pi * math.floor((angle - (-math.pi)) / (2 * math.pi))


def _partial_landmarks(pts: np.ndarray) -> np.ndarray:
    """Те же 12 точек, что берёт HandLandmarksToRectCalculator из 21."""
    return pts[[0, 1, 2, 3, 5, 6, 9, 10, 13, 14, 17, 18]]


def mp_hand_roi(points_px: np.ndarray, image_wh: tuple[int, int]
                ) -> tuple[float, float, float, float, float]:
    """Восстанавливает внутренний NORM_RECT MediaPipe по 21 точке.

    Повторяет mediapipe/modules/hand_landmark/calculators/
    hand_landmarks_to_rect_calculator.cc и последующий
    RectTransformationCalculator (scale 2.0, shift_y -0.1, square_long).

    Возвращает (cx, cy, width, height, rotation) в пикселях исходного кадра.
    """
    w, h = image_wh
    pts = _partial_landmarks(np.asarray(points_px, np.float32))
    lm = np.empty_like(pts)
    lm[:, 0] = pts[:, 0] / w
    lm[:, 1] = pts[:, 1] / h

    # rotation: запястье -> среднее MCP указательного, среднего и безымянного
    x0, y0 = lm[0, 0] * w, lm[0, 1] * h
    x1 = (lm[4, 0] + lm[8, 0]) / 2.0
    y1 = (lm[4, 1] + lm[8, 1]) / 2.0
    x1 = (x1 + lm[6, 0]) / 2.0 * w
    y1 = (y1 + lm[6, 1]) / 2.0 * h
    rotation = _normalize_radians(math.pi / 2.0 - math.atan2(-(y1 - y0), x1 - x0))
    reverse = _normalize_radians(-rotation)

    # axis-aligned bbox в нормализованных координатах
    min_x, min_y = lm.min(axis=0)
    max_x, max_y = lm.max(axis=0)
    axis_cx = (max_x + min_x) / 2.0
    axis_cy = (max_y + min_y) / 2.0

    # bbox в повёрнутых пиксельных координатах
    dx = (lm[:, 0] - axis_cx) * w
    dy = (lm[:, 1] - axis_cy) * h
    cos_r, sin_r = math.cos(reverse), math.sin(reverse)
    proj_x = dx * cos_r - dy * sin_r
    proj_y = dx * sin_r + dy * cos_r
    min_x, min_y = proj_x.min(), proj_y.min()
    max_x, max_y = proj_x.max(), proj_y.max()
    proj_cx = (max_x + min_x) / 2.0
    proj_cy = (max_y + min_y) / 2.0

    cos_f, sin_f = math.cos(rotation), math.sin(rotation)
    cx = proj_cx * cos_f - proj_cy * sin_f + w * axis_cx
    cy = proj_cx * sin_f + proj_cy * cos_f + h * axis_cy
    rect_w = (max_x - min_x) / w
    rect_h = (max_y - min_y) / h

    # RectTransformationCalculator: shift_x=0, shift_y=-0.1,
    # square_long=true, scale_x=scale_y=2.0 (в пиксельных координатах)
    shift_y, scale = -0.1, 2.0
    cx += -rect_h * h * shift_y * sin_f
    cy += rect_h * h * shift_y * cos_f
    long_side = max(rect_w * w, rect_h * h)
    rect_w = rect_h = long_side * scale

    return cx, cy, rect_w, rect_h, rotation


def _rotated_box(cx: float, cy: float, width: float, height: float,
                 rotation: float) -> np.ndarray:
    corners = []
    for sx, sy in ((-1, -1), (1, -1), (1, 1), (-1, 1)):
        dx, dy = sx * width / 2.0, sy * height / 2.0
        corners.append((cx + dx * math.cos(rotation) - dy * math.sin(rotation),
                        cy + dx * math.sin(rotation) + dy * math.cos(rotation)))
    return np.round(corners).astype(np.int32)


def _label(img: np.ndarray, text: str, org: tuple[int, int], color) -> None:
    x, y = int(org[0]), int(org[1])
    y = max(16, min(y, img.shape[0] - 4))
    cv2.putText(img, text, (x, y), cv2.FONT_HERSHEY_SIMPLEX, 0.55,
                (0, 0, 0), 3, cv2.LINE_AA)
    cv2.putText(img, text, (x, y), cv2.FONT_HERSHEY_SIMPLEX, 0.55,
                color, 1, cv2.LINE_AA)


def draw_square_roi(img: np.ndarray, cx: float, cy: float, size: float,
                    color=COLOR_POSE, label: str | None = None) -> None:
    h, w = img.shape[:2]
    x0, y0 = int(round(cx - size / 2)), int(round(cy - size / 2))
    x1, y1 = int(round(cx + size / 2)), int(round(cy + size / 2))
    # рисуем даже часть, выходящую за кадр, — так виден реальный размер ROI
    cv2.rectangle(img, (x0, y0), (x1, y1), color, 2, cv2.LINE_AA)
    if label:
        _label(img, label, (max(4, min(x0, w - 4)), max(18, y0 - 8)), color)


def draw_rotated_roi(img: np.ndarray, roi, color=COLOR_MP,
                     label: str | None = None) -> None:
    cx, cy, rw, rh, rot = roi
    box = _rotated_box(cx, cy, rw, rh, rot)
    cv2.polylines(img, [box], True, color, 2, cv2.LINE_AA)
    if label:
        _label(img, label, (int(box[:, 0].min()), int(box[:, 1].min()) - 8), color)


def draw_points_bbox(img: np.ndarray, points: np.ndarray, color=COLOR_BBOX,
                     label: str | None = None) -> None:
    x0, y0 = np.floor(points.min(axis=0)).astype(int)
    x1, y1 = np.ceil(points.max(axis=0)).astype(int)
    cv2.rectangle(img, (x0, y0), (x1, y1), color, 1, cv2.LINE_AA)
    if label:
        _label(img, label, (x0, max(18, y0 - 8)), color)


# --- загрузка кадра ---------------------------------------------------------
def load_frame(args) -> np.ndarray:
    if args.video is not None:
        cap = cv2.VideoCapture(str(args.video))
        if not cap.isOpened():
            raise SystemExit(f"не открывается видео: {args.video}")
        if args.frame:
            cap.set(cv2.CAP_PROP_POS_FRAMES, args.frame)
        ok, frame = cap.read()
        cap.release()
        if not ok:
            raise SystemExit(f"не читается кадр {args.frame} из {args.video}")
        return frame

    if args.image is None:
        raise SystemExit("нужен путь к изображению или --video")
    img = cv2.imread(str(args.image))
    if img is None:
        raise SystemExit(f"не читается изображение: {args.image}")
    return img


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("image", nargs="?", type=Path, help="путь к изображению")
    ap.add_argument("--video", type=Path, default=None, help="видео вместо изображения")
    ap.add_argument("--frame", type=int, default=0, help="номер кадра для --video")
    ap.add_argument("-o", "--output", type=Path, default=None,
                    help="куда сохранить PNG (по умолчанию results/figs/roi_bbox.png)")
    ap.add_argument("--no-mp-roi", action="store_true",
                    help="не рисовать внутренний ROI MediaPipe")
    ap.add_argument("--no-hands", action="store_true",
                    help="не запускать HandLandmarker (только pose ROI)")
    args = ap.parse_args()

    frame = load_frame(args)
    cfg = EstimatorConfig(mode="IMAGE", use_pose_roi=True,
                          pose_size=512, roi_size=512, full_size=960)
    est = HandPoseEstimator(cfg)
    try:
        if args.no_hands:
            hands = []
            rois = est._pose_rois(frame)  # только поза, без HandLandmarker
        else:
            hands = est.estimate(frame)
            rois = est.last_rois
    finally:
        est.close()

    vis = frame.copy()
    for i, (cx, cy, size) in enumerate(rois):
        draw_square_roi(vis, cx, cy, size, COLOR_POSE,
                        f"pose ROI {size:.0f}x{size:.0f}px")

    if not args.no_hands:
        vis = draw_hands(vis, hands)
        for hand in hands:
            draw_points_bbox(vis, hand.points, COLOR_BBOX, "hand bbox")
            if not args.no_mp_roi:
                roi = mp_hand_roi(hand.points, (frame.shape[1], frame.shape[0]))
                draw_rotated_roi(vis, roi, COLOR_MP,
                                 f"MP ROI {roi[2]:.0f}x{roi[3]:.0f}px")

    out = args.output or Path("results/figs/roi_bbox.png")
    out.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(out), vis)
    print(f"записано: {out}")
    print(f"pose ROI: {[(round(cx), round(cy), round(s)) for cx, cy, s in rois]}")
    print(f"hands: {len(hands)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
