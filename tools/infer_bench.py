"""
模型推理基准测试：自动循环，每1秒一次，打印每次推理时间。
"""
import time
import sys
import os

import cv2
import numpy as np

# 确保能找到 vision_system 包
VISION_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, VISION_ROOT)

from inference.yolo_onnx_detector import DualModelDetector


def create_dummy_image(size=1024):
    """生成一张随机的模拟图像，用于推理基准测试"""
    img = np.random.randint(0, 256, (size, size, 3), dtype=np.uint8)
    return img


def main():
    # 双模型配置（与 config.yaml 中的 model 段一致）
    model_config = {
        "providers": ["CPUExecutionProvider"],
        "screw": {
            "model_path": os.path.join(VISION_ROOT, "models", "best_screw.onnx"),
            "input_size": 256,
            "conf_threshold": 0.4,
            "iou_threshold": 0.4,
            "class_mapping": {0: 1},
        },
        "other": {
            "model_path": os.path.join(VISION_ROOT, "models", "best_other.onnx"),
            "input_size": 768,
            "conf_threshold": 0.4,
            "iou_threshold": 0.4,
            "class_mapping": {0: 0, 1: 2, 2: 3},
        },
    }

    print("正在加载双模型...")
    detector = DualModelDetector(model_config)
    print("双模型加载完成，开始循环推理（每1秒一次）...")
    print("（先跑 other 模型，再跑 screw 模型，合并结果）")
    print("-" * 60)

    count = 0
    while True:
        count += 1
        # 生成随机图像模拟实际输入
        image = create_dummy_image()

        t_start = time.perf_counter()
        result = detector.infer(image)
        t_end = time.perf_counter()

        elapsed_ms = (t_end - t_start) * 1000
        infer_ms = result.get("infer_cost_ms", 0)

        # 如果有详细耗时则一并打印
        detail = result.get("infer_detail_ms", {})
        if detail:
            print(
                f"[第{count}次] 总耗时: {elapsed_ms:.1f} ms | "
                f"infer_cost: {infer_ms} ms | "
                f"pre: {detail.get('preprocess', 0)} | "
                f"onnx: {detail.get('onnxRun', 0)} | "
                f"post: {detail.get('postprocess', 0)} | "
                f"draw: {detail.get('draw', 0)}"
            )
        else:
            print(f"[第{count}次] 总耗时: {elapsed_ms:.1f} ms | infer_cost: {infer_ms} ms")

        # 等足1秒再发下一次
        sleep_time = max(0, 0.2 - (t_end - t_start))
        time.sleep(sleep_time)


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        print("\n用户中断，退出。")