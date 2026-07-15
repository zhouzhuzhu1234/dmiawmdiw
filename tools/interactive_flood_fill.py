#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
交互式水漫填充调试工具。

Usage:
  D:/miniconda3/envs/python310/python.exe interactive_flood_fill.py [image_path]

操作说明：
  - 鼠标左键点击：设置种子点并执行水漫填充
  - 滑动条 loDiff / upDiff：调整灰度允许范围
  - 滑动条 Fixed Range：0=浮动模式，1=固定参考值模式
  - 按键 r：重置画面
  - 按键 s：保存当前结果到 back_fin_spot_results/
  - 按键 q / ESC：退出

水漫填充逻辑：
  填充条件：seed_value - loDiff ≤ 相邻像素值 ≤ seed_value + upDiff
  浮动模式（Fixed Range=0）：参考值随水漫位置滑动，能覆盖渐变暗区
  固定模式（Fixed Range=1）：参考值始终=种子点灰度，区间不滑动
"""

from __future__ import annotations

import sys
from pathlib import Path

import cv2
import numpy as np

# 默认图片（如果命令行不传参）
DEFAULT_IMAGE = r"C:\Users\13455\xwechat_files\wxid_xd1aduubsnon22_c674\msg\file\2026-05\倒片\倒片\ERROR_20260515145813_02.jpg"

WINDOW = "Interactive Flood Fill"
MAX_DIFF = 255


class InteractiveFloodFill:
    def __init__(self, image_path: str) -> None:
        self.raw = cv2.imread(image_path, cv2.IMREAD_COLOR)
        if self.raw is None:
            # 尝试兼容中文路径
            data = np.fromfile(image_path, dtype=np.uint8)
            self.raw = cv2.imdecode(data, cv2.IMREAD_COLOR)
        if self.raw is None:
            raise FileNotFoundError(f"Cannot read image: {image_path}")
        self.gray = cv2.cvtColor(self.raw, cv2.COLOR_BGR2GRAY)
        self.h, self.w = self.gray.shape

        self.seed_x: int = -1
        self.seed_y: int = -1
        self.display: np.ndarray = self.raw.copy()

        # 滑动条初始值
        # 二值图模式默认 loDiff=upDiff=0
        # 灰度图模式建议 loDiff=upDiff=30~50
        self.lo_diff: int = 4
        self.up_diff: int = 4
        self.fixed_range: int = 1  # 0=浮动, 1=固定

        cv2.namedWindow(WINDOW, cv2.WINDOW_NORMAL)
        cv2.resizeWindow(WINDOW, min(1200, self.w), min(800, self.h))
        cv2.createTrackbar("loDiff", WINDOW, self.lo_diff, MAX_DIFF, self._on_lo_diff)
        cv2.createTrackbar("upDiff", WINDOW, self.up_diff, MAX_DIFF, self._on_up_diff)
        cv2.createTrackbar("Fixed Range", WINDOW, self.fixed_range, 1, self._on_fixed_range)
        cv2.setMouseCallback(WINDOW, self._on_mouse)

        self._update_display()

    # ── 滑动条回调（修改参数后重新填充）─────────────────────────
    def _on_lo_diff(self, value: int) -> None:
        self.lo_diff = value
        if self.seed_x >= 0:
            self._do_flood_fill()

    def _on_up_diff(self, value: int) -> None:
        self.up_diff = value
        if self.seed_x >= 0:
            self._do_flood_fill()

    def _on_fixed_range(self, value: int) -> None:
        self.fixed_range = value
        if self.seed_x >= 0:
            self._do_flood_fill()

    # ── 鼠标回调 ─────────────────────────────────────────────
    def _on_mouse(self, event: int, x: int, y: int, flags: int, param: object) -> None:
        if event == cv2.EVENT_LBUTTONDOWN:
            if 0 <= x < self.w and 0 <= y < self.h:
                self.seed_x, self.seed_y = x, y
                self._do_flood_fill()

    # ── 执行水漫填充 ──────────────────────────────────────────
    def _do_flood_fill(self) -> None:
        if self.seed_x < 0 or self.seed_y < 0:
            return

        fill = self.gray.copy()
        mask = np.zeros((self.h + 2, self.w + 2), dtype=np.uint8)

        flags = 8  # 8-邻接
        if self.fixed_range:
            flags |= cv2.FLOODFILL_FIXED_RANGE

        seed_value = int(self.gray[self.seed_y, self.seed_x])
        area, _, _, _ = cv2.floodFill(
            fill,
            mask,
            (self.seed_x, self.seed_y),
            255,  # 填充值
            self.lo_diff,
            self.up_diff,
            flags,
        )

        # 构建半透明叠加图
        overlay = self.raw.copy()
        overlay[fill == 255] = (0, 180, 0)  # 绿色标记填充区域
        self.display = cv2.addWeighted(self.raw, 0.55, overlay, 0.45, 0)

        # 种子点十字标
        cv2.drawMarker(
            self.display,
            (self.seed_x, self.seed_y),
            (0, 0, 255),
            cv2.MARKER_CROSS,
            20,
            2,
        )

        # 信息栏
        fixed_text = "FIXED" if self.fixed_range else "FLOAT"
        info = (
            f"seed=({self.seed_x},{self.seed_y}) val={seed_value}  "
            f"lo={self.lo_diff} up={self.up_diff}  "
            f"area={area}  mode={fixed_text}"
        )
        cv2.putText(self.display, info, (12, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 2)
        cv2.putText(self.display, info, (12, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 0, 0), 1)
        cv2.imshow(WINDOW, self.display)

    # ── 更新显示（无填充时显示原图 + 提示）──────────────────────
    def _update_display(self) -> None:
        self.display = self.raw.copy()
        hint = "Click on the image to set seed point and start flood fill"
        cv2.putText(self.display, hint, (12, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
        cv2.putText(self.display, hint, (12, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 0), 1)
        cv2.imshow(WINDOW, self.display)

    # ── 重置 ──────────────────────────────────────────────────
    def reset(self) -> None:
        self.seed_x = -1
        self.seed_y = -1
        self._update_display()

    # ── 保存结果 ─────────────────────────────────────────────
    def save(self) -> None:
        out_dir = Path(__file__).resolve().parent / "back_fin_spot_results"
        out_dir.mkdir(parents=True, exist_ok=True)
        path = out_dir / "interactive_flood_fill_result.jpg"
        cv2.imwrite(str(path), self.display)
        print(f"Saved: {path}")

    # ── 主循环 ──────────────────────────────────────────────
    def run(self) -> None:
        print(__doc__)
        while True:
            key = cv2.waitKey(50) & 0xFF
            if key == ord("q") or key == 27:  # q 或 ESC
                break
            elif key == ord("r"):
                self.reset()
            elif key == ord("s"):
                self.save()
        cv2.destroyAllWindows()


def main() -> None:
    path = sys.argv[1] if len(sys.argv) > 1 else DEFAULT_IMAGE
    app = InteractiveFloodFill(path)
    app.run()


if __name__ == "__main__":
    main()