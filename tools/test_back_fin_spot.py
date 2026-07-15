#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
单独测试倒片检测。

默认用法：
  python tools/test_back_fin_spot.py

指定图片文件夹：
  python tools/test_back_fin_spot.py -i D:\\test_images -o D:\\test_results

本脚本复用 inference/yolo_onnx_detector.py 里的 YoloOnnxDetector 倒片检测方法，
不启动 TCP 服务，也不跑普通 YOLO 目标检测。
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
import time
from pathlib import Path

import cv2
import numpy as np
import yaml


APP_DIR = Path(__file__).resolve().parents[1]
if str(APP_DIR) not in sys.path:
    sys.path.insert(0, str(APP_DIR))

from inference.yolo_onnx_detector import BACK_FIN_DEFAULTS, YoloOnnxDetector
from utils.logger import get_logger, setup_logger


IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff"}
DEFAULT_INPUT = APP_DIR / r"D:\xwechat_files\wxid_xd1aduubsnon22_c674\msg\file\2026-06\0625raw\0625raw"
DEFAULT_OUTPUT = APP_DIR / r"D:\MyWork\Ph.D\空调外机检测\vision_system\output"


def read_image(path: Path) -> np.ndarray:
    data = np.fromfile(str(path), dtype=np.uint8)
    image = cv2.imdecode(data, cv2.IMREAD_COLOR)
    if image is None:
        raise ValueError(f"无法读取图片: {path}")
    return image


def write_image(path: Path, image: np.ndarray) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    ext = path.suffix or ".jpg"
    ok, encoded = cv2.imencode(ext, image)
    if not ok:
        raise ValueError(f"无法编码图片: {path}")
    encoded.tofile(str(path))


def iter_images(input_path: Path, recursive: bool):
    if input_path.is_file():
        if input_path.suffix.lower() in IMAGE_EXTS:
            yield input_path
        return

    pattern = "**/*" if recursive else "*"
    for path in sorted(input_path.glob(pattern)):
        if path.is_file() and path.suffix.lower() in IMAGE_EXTS:
            yield path


def safe_name(text: str) -> str:
    return "".join(ch if ch not in '<>:"/\\|?*' else "_" for ch in text).strip() or "image"


def output_stem(image_path: Path, input_path: Path) -> str:
    if input_path.is_dir():
        try:
            rel = image_path.relative_to(input_path).with_suffix("")
            return safe_name("__".join(rel.parts))
        except ValueError:
            pass
    return safe_name(image_path.stem)


def load_config(config_path: Path) -> dict:
    with config_path.open("r", encoding="utf-8") as f:
        return yaml.safe_load(f) or {}


def build_back_fin_runner() -> YoloOnnxDetector:
    # _run_back_fin_spot_detection 不依赖 ONNX session。这里不调用 __init__，
    # 避免为了测试倒片而加载模型和预热 YOLO。
    runner = object.__new__(YoloOnnxDetector)
    runner.logger = get_logger()
    runner.back_fin_defaults = dict(BACK_FIN_DEFAULTS)
    return runner


def ensure_back_fin_config(config: dict, args: argparse.Namespace) -> dict:
    logic_config = dict(config.get("logic", {}) or {})
    camera_rules = dict(logic_config.get("camera_rules", {}) or {})
    camera_rule = dict(camera_rules.get(args.camera_id) or camera_rules.get(str(args.camera_id)) or {})
    back_fin_spot = dict(camera_rule.get("back_fin_spot", {}) or {})

    if args.force_enable:
        back_fin_spot["enabled"] = True

    overrides = {
        "resize_long_side": args.resize_long_side,
        "ng_area": args.ng_area,
        "min_area": args.min_area,
        "max_area": args.max_area,
        "min_score": args.min_score,
    }
    for key, value in overrides.items():
        if value is not None:
            back_fin_spot[key] = value

    camera_rule["back_fin_spot"] = back_fin_spot
    camera_rules[args.camera_id] = camera_rule
    logic_config["camera_rules"] = camera_rules
    return logic_config


def draw_status(image: np.ndarray, result: dict) -> np.ndarray:
    vis = image.copy()
    vis = YoloOnnxDetector._draw_back_fin_spots(vis, result.get("spots", []), image.shape[:2])
    ignored_spots = result.get("ignored_by_region", [])
    if ignored_spots:
        for spot in ignored_spots:
            x1, y1, x2, y2 = [int(v) for v in spot.get("box", [0, 0, 0, 0])[:4]]
            cv2.rectangle(vis, (x1, y1), (x2, y2), (255, 0, 0), 3)
    judge = result.get("judge_result", "OK")
    color = (0, 0, 255) if judge == "NG" else (0, 180, 0)
    text = (
        f"{judge} spots={result.get('count', 0)} "
        f"total={result.get('total_count', 0)} "
        f"ignored={len(ignored_spots)} "
        f"cost={result.get('cost_ms', 0)}ms"
    )
    cv2.putText(vis, text, (24, 52), cv2.FONT_HERSHEY_SIMPLEX, 1.2, color, 3, cv2.LINE_AA)
    return vis


def write_summary(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = [
        "file",
        "status",
        "count",
        "total_count",
        "ng_area",
        "cost_ms",
        "back_fin_ms",
        "total_process_ms",
        "boxes",
        "ignored_by_region",
        "error",
        "result_image",
    ]
    with path.open("w", newline="", encoding="utf-8-sig") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def process_images(args: argparse.Namespace) -> int:
    input_path = Path(args.input).resolve()
    output_dir = Path(args.output).resolve()
    config_path = Path(args.config).resolve()

    output_dir.mkdir(parents=True, exist_ok=True)
    setup_logger(str(output_dir), "test_back_fin_spot.log", "INFO")

    if not input_path.exists():
        input_path.mkdir(parents=True, exist_ok=True)
        print(f"输入目录不存在，已创建: {input_path}")
        print("请把倒片测试图片放进去后重新运行脚本。")
        return 2

    config = load_config(config_path)
    logic_config = ensure_back_fin_config(config, args)
    detector = build_back_fin_runner()
    print("Fixed ignore region filter: ON")

    image_paths = list(iter_images(input_path, args.recursive))
    if not image_paths:
        print(f"没有找到图片: {input_path}")
        return 2

    rows = []
    ng_image_count = 0
    raw_spot_count = 0
    ignored_region_count = 0
    total_spot_count = 0
    total_back_fin_ms = 0
    total_process_ms = 0
    for image_path in image_paths:
        result_image_path = output_dir / f"{output_stem(image_path, input_path)}_result.jpg"
        try:
            process_t0 = time.perf_counter()
            image = read_image(image_path)
            back_fin_t0 = time.perf_counter()
            result = detector._run_back_fin_spot_detection(image, args.camera_id, logic_config)
            back_fin_ms = int((time.perf_counter() - back_fin_t0) * 1000)
            result_image = draw_status(image, result)
            write_image(result_image_path, result_image)
            process_ms = int((time.perf_counter() - process_t0) * 1000)
        except Exception as exc:
            rows.append(
                {
                    "file": str(image_path),
                    "status": "ERROR",
                    "count": 0,
                    "total_count": 0,
                    "ng_area": "",
                    "cost_ms": "",
                    "back_fin_ms": "",
                    "total_process_ms": "",
                    "boxes": "",
                    "ignored_by_region": "",
                    "error": str(exc),
                    "result_image": "",
                }
            )
            print(f"ERROR {image_path.name}: {exc}")
            continue

        status = result.get("judge_result", "OK")
        count = int(result.get("count", 0))
        ignored_count = len(result.get("ignored_by_region", []))
        total_back_fin_ms += back_fin_ms
        total_process_ms += process_ms
        raw_spot_count += int(result.get("total_count", 0))
        ignored_region_count += ignored_count
        total_spot_count += count
        if status == "NG":
            ng_image_count += 1
        rows.append(
            {
                "file": str(image_path),
                "status": status,
                "count": count,
                "total_count": result.get("total_count", 0),
                "ng_area": result.get("ng_area", ""),
                "cost_ms": result.get("cost_ms", ""),
                "back_fin_ms": back_fin_ms,
                "total_process_ms": process_ms,
                "boxes": json.dumps(result.get("spots", []), ensure_ascii=False),
                "ignored_by_region": json.dumps(result.get("ignored_by_region", []), ensure_ascii=False),
                "error": result.get("error", ""),
                "result_image": str(result_image_path),
            }
        )
        print(
            f"{status:5s} spots={count:2d} total={result.get('total_count', 0):2d} "
            f"ignored={ignored_count:2d} "
            f"backFin={back_fin_ms:4d}ms  {image_path.name}"
        )

    write_summary(output_dir / "summary.csv", rows)
    print(f"\n处理完成: {len(image_paths)} 张图片")
    print(f"倒片 NG 图片数: {ng_image_count}")
    print(f"倒片原始点数合计: {raw_spot_count}")
    print(f"固定区域屏蔽点数: {ignored_region_count}")
    print(f"倒片 NG 点数合计: {total_spot_count}")
    if image_paths:
        print(f"倒片检测平均耗时: {total_back_fin_ms / len(image_paths):.1f} ms/张")
        print(f"整张处理平均耗时: {total_process_ms / len(image_paths):.1f} ms/张")
    print(f"结果目录: {output_dir}")
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="单独批量测试倒片检测。")
    parser.add_argument("-i", "--input", default=str(DEFAULT_INPUT), help="图片文件或图片文件夹。")
    parser.add_argument("-o", "--output", default=str(DEFAULT_OUTPUT), help="结果输出文件夹。")
    parser.add_argument("-c", "--config", default=str(APP_DIR / "config.yaml"), help="配置文件路径。")
    parser.add_argument("--camera-id", type=int, default=2, help="倒片检测默认使用相机 2 的配置。")
    parser.add_argument("--recursive", action="store_true", help="递归扫描子文件夹。")
    parser.add_argument("--no-force-enable", action="store_false", dest="force_enable", help="不强制开启倒片检测。")
    parser.set_defaults(force_enable=True)

    parser.add_argument("--resize-long-side", type=int, default=None, help="覆盖 resize_long_side。")
    parser.add_argument("--ng-area", type=int, default=None, help="覆盖 NG 面积阈值。")
    parser.add_argument("--min-area", type=int, default=None, help="覆盖最小候选面积。")
    parser.add_argument("--max-area", type=int, default=None, help="覆盖最大候选面积。")
    parser.add_argument("--min-score", type=float, default=None, help="覆盖最小得分。")
    return parser


def main() -> int:
    parser = build_parser()
    args = parser.parse_args()
    return process_images(args)


if __name__ == "__main__":
    raise SystemExit(main())
