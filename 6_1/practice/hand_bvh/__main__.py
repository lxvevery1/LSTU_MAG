"""CLI: фото -> 21 точка (2D + 3D) -> плоский BVH-риг.

3D-координаты MediaPipe сохраняются в JSON (`--json`), BVH пока строится
по плоскости XY.

Примеры:
    python -m hand_bvh hand.jpg
    python -m hand_bvh hand.jpg --combine -o out/
    python -m hand_bvh hand.jpg --hand-length 0.20 --frames 30
    python -m hand_bvh --selftest
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

from .bvh import write_bvh
from .diagnostics import affine_reprojection_rms, bone_length_ratios
from .landmarks import HAND_EDGES, Hand2D, detect_hands, draw_debug, read_image, write_image
from .rig import FINGERS, build_hand_rig, combine_hands, fk, synthetic_hand

HERE = Path(__file__).resolve().parent


def find_model(explicit: str | None) -> Path:
    candidates: list[Path] = []
    if explicit:
        candidates.append(Path(explicit))
    candidates += [
        HERE / "models" / "hand_landmarker.task",
        HERE.parent / "sedih_course" / "course" / "models" / "hand_landmarker.task",
        Path.cwd() / "models" / "hand_landmarker.task",
    ]
    for candidate in candidates:
        if candidate.is_file():
            return candidate
    raise FileNotFoundError(
        "Не найден hand_landmarker.task. Укажите путь через --model. "
        "Файл уже есть в sedih_course/course/models/hand_landmarker.task"
    )


def to_meters(points_px: np.ndarray, scale: float, origin: np.ndarray | None = None) -> np.ndarray:
    """Пиксели -> метры, Y вверх.

    origin: точка, которая станет (0, 0); по умолчанию запястье этой кисти.
    Для объединённого файла передаётся общий центр обеих кистей.
    """
    points = np.asarray(points_px, dtype=np.float64)
    origin = points[0] if origin is None else np.asarray(origin, dtype=np.float64)
    points = (points - origin) * scale
    points[:, 1] = -points[:, 1]  # изображение: Y вниз; BVH: Y вверх
    return points


def hand_length_px(points_px: np.ndarray) -> float:
    """Запястье -> кончик среднего пальца, в пикселях."""
    return float(np.linalg.norm(points_px[12] - points_px[0]))


def unique_side(label: str, used: dict[str, int]) -> str:
    base = label if label in ("Left", "Right") else "Hand"
    used[base] = used.get(base, 0) + 1
    return base if used[base] == 1 else f"{base}{used[base]}"


def check_rig(points: np.ndarray, bones) -> float:
    """Максимальная ошибка восстановления точек через FK."""
    positions, rotations = fk(bones)
    errors: list[float] = [float(np.linalg.norm(positions[0][:2] - points[0]))]
    index = 1
    for _, meta, chain in FINGERS:
        errors.append(float(np.linalg.norm(positions[index][:2] - points[meta])))      # MCP
        errors.append(float(np.linalg.norm(positions[index + 1][:2] - points[chain[0]])))  # PIP
        errors.append(float(np.linalg.norm(positions[index + 2][:2] - points[chain[1]])))  # DIP
        tip = positions[index + 2] + rotations[index + 2] @ bones[index + 2].end
        errors.append(float(np.linalg.norm(tip[:2] - points[chain[2]])))               # TIP
        index += 3
    return max(errors)


def selftest() -> int:
    points = synthetic_hand()
    for static in (False, True):
        bones = build_hand_rig(points, "Right", static_rest=static)
        if len(bones) != 16:
            print(f"FAIL: ожидалось 16 костей, получено {len(bones)}")
            return 1
        error = check_rig(points, bones)
        mode = "static" if static else "rig"
        print(f"{mode:6s} bones={len(bones)} max_reconstruction_error={error:.3e} m")
        if error > 1e-9:
            print("FAIL: FK не воспроизводит исходные точки")
            return 1
    print("OK: риг воспроизводит 21 точку с точностью < 1e-9 м")
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="python -m hand_bvh",
        description="Строит плоский BVH-риг кисти по фотографии (21 точка MediaPipe).",
    )
    parser.add_argument("image", nargs="?", type=Path, help="фото кисти (jpg/png)")
    parser.add_argument("-o", "--out-dir", type=Path, default=None, help="куда сохранить BVH")
    parser.add_argument("--model", default=None, help="путь к hand_landmarker.task")
    parser.add_argument("--hand-length", type=float, default=0.19,
                        help="длина кисти запястье->средний палец, метры (по умолчанию 0.19)")
    parser.add_argument("--scale", type=float, default=None,
                        help="метров на пиксель; отменяет --hand-length")
    parser.add_argument("--fps", type=float, default=30.0)
    parser.add_argument("--frames", type=int, default=1, help="повторить позу N кадров")
    parser.add_argument("--combine", action="store_true", help="обе кисти в один BVH под корнем Root")
    parser.add_argument("--static-rest", action="store_true",
                        help="записать позу с фото прямо в rest (углы = 0)")
    parser.add_argument("--swap-hands", action="store_true",
                        help="поменять Left/Right (MediaPipe считает handedness для зеркального фото)")
    parser.add_argument("--max-hands", type=int, default=2)
    parser.add_argument("--det-conf", type=float, default=0.3)
    parser.add_argument("--pres-conf", type=float, default=0.3)
    parser.add_argument("--debug-image", type=Path, default=None, help="сохранить фото с точками")
    parser.add_argument("--json", type=Path, default=None, help="сохранить координаты в JSON")
    parser.add_argument("--selftest", action="store_true", help="проверить математику без фото")
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    if args.selftest:
        return selftest()
    if args.image is None:
        build_parser().print_help()
        return 2
    if not args.image.is_file():
        print(f"Файл не найден: {args.image}", file=sys.stderr)
        return 2
    if args.frames < 1:
        print("--frames должен быть >= 1", file=sys.stderr)
        return 2

    model = find_model(args.model)
    image = read_image(args.image)
    hands = detect_hands(
        image,
        model,
        max_hands=args.max_hands,
        detection_confidence=args.det_conf,
        presence_confidence=args.pres_conf,
    )
    if not hands:
        print("Кисти не найдены. Попробуйте фото крупнее, ровнее и с хорошим светом.", file=sys.stderr)
        return 1

    heights, widths = image.shape[:2]
    lengths = [hand_length_px(hand.points) for hand in hands]
    if min(lengths) < 1.0:
        print("Кисть слишком мала в кадре.", file=sys.stderr)
        return 1
    scale = args.scale if args.scale else args.hand_length / float(np.mean(lengths))

    out_dir = args.out_dir or args.image.parent
    out_dir.mkdir(parents=True, exist_ok=True)
    stem = args.image.stem

    # В объединённом файле обе кисти должны жить в одной системе координат,
    # иначе запястья схлопнутся в (0, 0). Берём общий центр запястий.
    origin_px = np.mean([hand.points[0] for hand in hands], axis=0) if args.combine else None

    used: dict[str, int] = {}
    prepared = []  # (side, hand, points_m, length_px)
    for hand in hands:
        label = hand.handedness
        if args.swap_hands and label in ("Left", "Right"):
            label = "Right" if label == "Left" else "Left"
        side = unique_side(label, used)
        points_m = to_meters(hand.points, scale, origin=origin_px)
        prepared.append((side, hand, points_m, hand_length_px(hand.points)))

    written = []  # (path, side, bones, points | None)
    if args.combine:
        rigs = [build_hand_rig(points, side, static_rest=args.static_rest)
                for side, _, points, _ in prepared]
        wrists = [points[0] for _, _, points, _ in prepared]
        bones = combine_hands(rigs, wrists)
        target = out_dir / f"{stem}.bvh"
        write_bvh(target, bones, fps=args.fps, frames=args.frames)
        written.append((target, "combined", bones, None))
    else:
        for side, _, points, _ in prepared:
            bones = build_hand_rig(points, side, static_rest=args.static_rest)
            target = out_dir / f"{stem}_{side.lower()}.bvh"
            write_bvh(target, bones, fps=args.fps, frames=args.frames)
            written.append((target, side, bones, points))

    if args.debug_image:
        write_image(args.debug_image, draw_debug(image, hands))
        print(f"debug: {args.debug_image}")

    if args.json:
        payload = {
            "image": str(args.image),
            "model": str(model),
            "image_size": [widths, heights],
            "scale_m_per_px": scale,
            "hand_length_m": args.hand_length,
            "fps": args.fps,
            "frames": args.frames,
            "hands": [
                {
                    "side": side,
                    "score": hand.score,
                    "handedness": hand.handedness,
                    "points_px": hand.points.round(4).tolist(),
                    "points_m": points.round(6).tolist(),
                    "points_world_m": None if hand.world is None else hand.world.round(6).tolist(),
                    "points_world_wrist_m": None if hand.world is None else (hand.world - hand.world[0]).round(6).tolist(),
                    "world_hand_length_m": None if hand.world is None else round(float(np.linalg.norm(hand.world[12] - hand.world[0])), 6),
                    "depth_norm": None if hand.depth is None else hand.depth.round(6).tolist(),
                }
                for side, hand, points, _ in prepared
            ],
            "bvh": [str(item[0]) for item in written],
        }
        args.json.parent.mkdir(parents=True, exist_ok=True)
        args.json.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
        print(f"json:  {args.json}")

    print(f"scale: {scale:.6f} m/px  (hand_length={args.hand_length:.3f} m)")
    for side, hand, _, _ in prepared:
        if hand.world is None:
            continue
        z = hand.world[:, 2]
        rms = affine_reprojection_rms(hand.world, hand.points)
        ratios = bone_length_ratios(hand.world, hand.points)
        print(
            f"{side:8s} 3D z={z.min():+.3f}..{z.max():+.3f} m  "
            f"reproj={rms:.2f} px  3D/2D len(median)={np.median(ratios):.2f}"
        )
    for target, side, bones, points in written:
        if points is None:
            print(f"{side:8s} bones={len(bones):2d}  {target}  (combined)")
        else:
            error = check_rig(points, bones)
            print(f"{side:8s} bones={len(bones):2d}  {target}  err={error:.2e} m")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())