#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
空调外机背面倒片亮点检测脚本。

检测对象的先验特征：
  - 倒片表现为局部亮点；
  - 背景有大量白色水平横线，需要过滤；
  - 黑色扇叶/换热器区域一般在图像中间，且面积较大。

Usage:
  D:/miniconda3/envs/python310/python.exe detect_back_fin_spot.py

日常使用时，只需要修改下面 CONFIG 区域的路径和阈值，然后直接运行本文件。
命令行参数保留为备用方式，不是必须使用。
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import os
import re
import shutil
import sys
import tkinter as tk
from dataclasses import dataclass
from pathlib import Path
from threading import Thread
from tkinter import filedialog, messagebox, ttk
from typing import Iterable

import cv2
import numpy as np


IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff"}


# =========================
# CONFIG: 常用配置区，日常主要改这里
# =========================
DEFAULT_INPUT = r"C:\Users\13455\xwechat_files\wxid_xd1aduubsnon22_c674\msg\file\2026-05\517需要学习\517需要学习"
DEFAULT_OUTPUT = r"C:\Users\13455\Desktop"
DEFAULT_RECURSIVE = False
DEFAULT_DEBUG = True
DEFAULT_FAIL_ON_NG = False

# 输入图先按比例缩放，使最长边统一为 1280 像素。
# 后续检测、调试图、结果图都基于缩放后的图像，速度更快、参数更稳定。
DEFAULT_RESIZE_LONG_SIDE = 1280

# 检测灵敏度：
# 阈值越低，越容易检出亮点，但误检会增加；
# 阈值越高，能压制反光和横线残留，但弱亮点可能漏检。
DEFAULT_RESIDUAL_THRESHOLD = 10
DEFAULT_MIN_AREA = 200
DEFAULT_MAX_AREA = 9000
DEFAULT_MIN_GRAY_MAX = 50
DEFAULT_MIN_RESIDUAL_MEAN = 18.0
DEFAULT_MIN_RESIDUAL_MAX = 20
DEFAULT_MIN_FAN_OVERLAP = 0.25
DEFAULT_MIN_SCORE = 0.25
DEFAULT_MAX_DETECTIONS = 20

# fan_mask 边缘裁掉的宽度，单位：像素。
# 用于排除边缘灯条、外壳反光、底部泡沫等固定干扰区域。
DEFAULT_FAN_MASK_LEFT_CUT = 150
DEFAULT_FAN_MASK_RIGHT_CUT = 100
DEFAULT_FAN_MASK_BOTTOM_CUT = 100   

# 灰度图水漫填充容差。
# seed 灰度 - LO_DIFF 到 seed 灰度 + UP_DIFF 范围内的连通像素会被纳入扇叶区域。
# UP_DIFF 太小会被黑区内部的亮线截断；太大可能越过白色金属边界。
DEFAULT_FLOOD_FILL_LO_DIFF = 30
DEFAULT_FLOOD_FILL_UP_DIFF = 30


@dataclass
class Detection:
    """单个倒片亮点候选框及其评分信息。"""

    box: tuple[int, int, int, int]
    area: int
    score: float
    gray_mean: float
    gray_max: int
    residual_mean: float
    residual_max: int
    solidity: float
    fan_overlap: float

    def to_dict(self) -> dict:
        return {
            "box": list(self.box),
            "area": self.area,
            "score": round(self.score, 3),
            "gray_mean": round(self.gray_mean, 1),
            "gray_max": self.gray_max,
            "residual_mean": round(self.residual_mean, 1),
            "residual_max": self.residual_max,
            "solidity": round(self.solidity, 3),
            "fan_overlap": round(self.fan_overlap, 3),
        }


class BackFinSpotDetector:
    def __init__(
        self,
        residual_threshold: int = 40,
        min_area: int = 120,
        max_area: int = 9000,
        min_gray_max: int = 210,
        min_residual_mean: float = 38.0,
        min_residual_max: int = 55,
        min_fan_overlap: float = 0.25,
        min_score: float = 0.35,
        max_detections: int = 20,
        fan_mask_left_cut: int = 100,
        fan_mask_right_cut: int = 100,
        fan_mask_bottom_cut: int = 100,
        flood_fill_lo_diff: int = 10,
        flood_fill_up_diff: int = 65,
    ) -> None:
        self.residual_threshold = residual_threshold
        self.min_area = min_area
        self.max_area = max_area
        self.min_gray_max = min_gray_max
        self.min_residual_mean = min_residual_mean
        self.min_residual_max = min_residual_max
        self.min_fan_overlap = min_fan_overlap
        self.min_score = min_score
        self.max_detections = max_detections
        self.fan_mask_left_cut = max(0, int(fan_mask_left_cut))
        self.fan_mask_right_cut = max(0, int(fan_mask_right_cut))
        self.fan_mask_bottom_cut = max(0, int(fan_mask_bottom_cut))
        self.flood_fill_lo_diff = max(0, int(flood_fill_lo_diff))
        self.flood_fill_up_diff = max(0, int(flood_fill_up_diff))

    def detect(self, image: np.ndarray) -> tuple[list[Detection], dict[str, np.ndarray | float | int]]:
        # 总流程：
        # 1. 灰度化；
        # 2. 找图像中间的大面积黑色区域，作为有效检测范围；
        # 3. 横向背景扣除，削弱白色水平横线；
        # 4. 在残差图中提取局部亮点候选；
        # 5. 连通域过滤并打分。
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        fan_mask, dark_threshold, flood_seed_mask = self._build_center_dark_mask(gray)
        residual = self._horizontal_residual(gray)
        candidate_mask = self._build_candidate_mask(gray, residual, fan_mask)
        detections = self._collect_components(gray, residual, fan_mask, candidate_mask)
        debug = {
            "fan_mask": fan_mask,
            "residual": residual,
            "candidate_mask": candidate_mask,
            "dark_threshold": dark_threshold,
            "flood_seed_mask": flood_seed_mask,
        }
        return detections, debug

    def _build_center_dark_mask(self, gray: np.ndarray) -> tuple[np.ndarray, int, np.ndarray]:
        h, w = gray.shape

        # 黑色扇叶/换热器区域在图像中间且面积大。
        # 先用一个宽松中心 ROI 排除白色外壳、右侧灯条、底部泡沫和顶部背景。
        x1, x2 = int(w * 0.18), int(w * 0.88)
        y1, y2 = int(h * 0.16), int(h * 0.90)
        roi_mask = np.zeros_like(gray, dtype=np.uint8)
        roi_mask[y1:y2, x1:x2] = 255

        # 用 Otsu 自动估计暗区域阈值，再略微放宽，适应不同曝光。
        crop = gray[y1:y2, x1:x2]
        crop_blur = cv2.GaussianBlur(crop, (5, 5), 0)
        otsu_value, _ = cv2.threshold(crop_blur, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
        dark_threshold = int(min(max(otsu_value + 12, 60), 110))

        # 先得到暗色候选图，只用于自动寻找水漫填充种子点。
        # 真正的扇叶区域提取会在灰度图上直接 floodFill。
        smooth_gray = cv2.GaussianBlur(gray, (5, 5), 0)
        dark = np.zeros_like(gray, dtype=np.uint8)
        dark[(smooth_gray <= dark_threshold) & (roi_mask > 0)] = 255

        # 闭运算连接暗区域中的细碎断裂，让水漫填充能跨过细小横线缝隙。
        close_size = make_odd(max(21, round(min(h, w) * 0.018)))
        close_kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (close_size, close_size))
        dark = cv2.morphologyEx(dark, cv2.MORPH_CLOSE, close_kernel, iterations=1)

        image_area = h * w

        # 自动寻找水漫填充种子点：
        # 在中心搜索窗中找“离暗区边界最远”的点，通常会落在扇叶/换热器内部，
        # 比直接用图像中心点更不容易落在亮线、亮斑或结构边界上。
        seed_x, seed_y = self._find_flood_fill_seed(dark, gray, x1, y1, x2, y2)

        # 直接在灰度图上 floodFill。
        # 黑色扇叶四周是白色金属件，灰度差较大，白色边界会自然阻止填充外溢。
        filled = self._flood_fill_gray_region(gray, roi_mask, seed_x, seed_y)

        if np.count_nonzero(filled) < image_area * 0.04:
            # 如果水漫填充区域过小，说明种子点或阈值不理想；
            # 兜底选择中心附近最大的暗色连通域。
            filled = self._largest_center_component(dark)

        if np.count_nonzero(filled) < image_area * 0.08:
            # 如果仍然失败，用中心 ROI 兜底，避免完全没有检测区域。
            filled = roi_mask

        # 对水漫填充结果做轻微扩张和填洞，让有效区域覆盖到亮点附近。
        dilate_size = make_odd(max(25, round(min(h, w) * 0.018)))
        dilate_kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (dilate_size, dilate_size))
        filled = cv2.dilate(filled, dilate_kernel, iterations=1)

        contours, _ = cv2.findContours(filled, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        hole_filled = np.zeros_like(gray, dtype=np.uint8)
        for contour in contours:
            if cv2.contourArea(contour) >= image_area * 0.01:
                cv2.drawContours(hole_filled, [contour], -1, 255, cv2.FILLED)
        if np.count_nonzero(hole_filled) > 0:
            filled = hole_filled

        # 最后再裁一次中心范围，防止目标区域和外部黑色背景粘连。
        cap = np.zeros_like(gray, dtype=np.uint8)
        cap[int(h * 0.16) : int(h * 0.92), int(w * 0.18) : int(w * 0.90)] = 255
        fan_mask = cv2.bitwise_and(filled, cap)

        # 按需求截掉 fan_mask 边缘固定宽度区域。
        # 注意：这里不是从整张图边缘开始裁，而是从 fan_mask 白色有效区域的边界开始算。
        # 例如左侧裁 100 像素 = 从 fan_mask 最左白色像素往右裁 100 像素。
        fan_mask = self._trim_mask_from_white_bounds(
            fan_mask,
            left_cut=self.fan_mask_left_cut,
            right_cut=self.fan_mask_right_cut,
            bottom_cut=self.fan_mask_bottom_cut,
        )

        # flood_seed_mask：用于调试自动种子点是否落在扇叶内部。
        flood_seed_mask = filled.copy()
        # cv2.circle(flood_seed_mask, (seed_x, seed_y), 18, 128, -1)
        return fan_mask, dark_threshold, flood_seed_mask

    @staticmethod
    def _trim_mask_from_white_bounds(
        mask: np.ndarray,
        left_cut: int = 0,
        right_cut: int = 0,
        bottom_cut: int = 0,
    ) -> np.ndarray:
        output = mask.copy()
        ys, xs = np.where(output > 0)
        if len(xs) == 0 or len(ys) == 0:
            return output

        min_x = int(xs.min())
        max_x = int(xs.max())
        max_y = int(ys.max())

        # 从 fan_mask 最左侧白色像素开始，向右裁掉 left_cut 像素。
        if left_cut > 0:
            cut_x = min(max_x + 1, min_x + int(left_cut))
            output[:, :cut_x] = 0

        # 从 fan_mask 最右侧白色像素开始，向左裁掉 right_cut 像素。
        if right_cut > 0:
            cut_x = max(min_x, max_x + 1 - int(right_cut))
            output[:, cut_x:] = 0

        # 从 fan_mask 最底部白色像素开始，向上裁掉 bottom_cut 像素。
        if bottom_cut > 0:
            cut_y = max(0, max_y + 1 - int(bottom_cut))
            output[cut_y:, :] = 0

        return output

    @staticmethod
    def _find_flood_fill_seed(
        dark: np.ndarray,
        gray: np.ndarray,
        x1: int,
        y1: int,
        x2: int,
        y2: int,
    ) -> tuple[int, int]:
        h, w = gray.shape

        # 优先在图像中心附近搜索种子点，避免种子落到外壳或背景暗区。
        sx1 = max(x1, int(w * 0.36))
        sx2 = min(x2, int(w * 0.64))
        sy1 = max(y1, int(h * 0.34))
        sy2 = min(y2, int(h * 0.66))

        search = dark[sy1:sy2, sx1:sx2]
        if np.count_nonzero(search) == 0:
            # 如果中心窗没有暗点，就退回到更大的 ROI。
            sx1, sx2, sy1, sy2 = x1, x2, y1, y2
            search = dark[sy1:sy2, sx1:sx2]

        if np.count_nonzero(search) == 0:
            return w // 2, h // 2

        # 距离变换：值越大表示离暗区边缘越远，越适合作为水漫填充种子点。
        distance = cv2.distanceTransform((search > 0).astype(np.uint8), cv2.DIST_L2, 5)
        if float(distance.max()) > 0:
            _, _, _, max_loc = cv2.minMaxLoc(distance)
            return sx1 + int(max_loc[0]), sy1 + int(max_loc[1])

        # 极端情况下距离变换失败，就选中心窗内最暗的像素。
        search_gray = gray[sy1:sy2, sx1:sx2].copy()
        search_gray[search == 0] = 255
        _, _, min_loc, _ = cv2.minMaxLoc(search_gray)
        return sx1 + int(min_loc[0]), sy1 + int(min_loc[1])

    def _flood_fill_gray_region(
        self,
        gray: np.ndarray,
        roi_mask: np.ndarray,
        seed_x: int,
        seed_y: int,
    ) -> np.ndarray:
        h, w = gray.shape

        if not (0 <= seed_x < w and 0 <= seed_y < h) or roi_mask[seed_y, seed_x] == 0:
            return np.zeros_like(gray, dtype=np.uint8)

        # floodFill 的 mask 比原图四周各大 1 像素。
        # mask 中非 0 的位置不能被填充，所以先把中心 ROI 外部全部封住。
        mask = np.zeros((h + 2, w + 2), dtype=np.uint8)
        mask[1 : h + 1, 1 : w + 1][roi_mask == 0] = 1

        fill_image = cv2.GaussianBlur(gray, (5, 5), 0).copy()
        flags = 4 | cv2.FLOODFILL_FIXED_RANGE | cv2.FLOODFILL_MASK_ONLY | (255 << 8)
        cv2.floodFill(
            fill_image,
            mask,
            (seed_x, seed_y),
            0,
            loDiff=self.flood_fill_lo_diff,
            upDiff=self.flood_fill_up_diff,
            flags=flags,
        )

        # floodFill 写在 mask 的内圈区域里，取出来作为 fan_mask 初稿。
        return (mask[1 : h + 1, 1 : w + 1] == 255).astype(np.uint8) * 255

    @staticmethod
    def _largest_center_component(dark: np.ndarray) -> np.ndarray:
        h, w = dark.shape
        count, labels, stats, _ = cv2.connectedComponentsWithStats(dark, connectivity=8)
        if count <= 1:
            return np.zeros_like(dark, dtype=np.uint8)

        center_x, center_y = w / 2.0, h / 2.0
        best_idx = -1
        best_score = -1.0

        for idx in range(1, count):
            area = float(stats[idx, cv2.CC_STAT_AREA])
            x = float(stats[idx, cv2.CC_STAT_LEFT])
            y = float(stats[idx, cv2.CC_STAT_TOP])
            bw = float(stats[idx, cv2.CC_STAT_WIDTH])
            bh = float(stats[idx, cv2.CC_STAT_HEIGHT])
            comp_x = x + bw / 2.0
            comp_y = y + bh / 2.0
            dist = math.sqrt(((comp_x - center_x) / (w / 2.0)) ** 2 + ((comp_y - center_y) / (h / 2.0)) ** 2)

            # 面积越大、越靠近中心，越可能是扇叶/换热器区域。
            score = area * max(0.1, 1.0 - dist)
            if score > best_score:
                best_score = score
                best_idx = idx

        output = np.zeros_like(dark, dtype=np.uint8)
        if best_idx > 0:
            output[labels == best_idx] = 255
        return output

    @staticmethod
    def _horizontal_residual(gray: np.ndarray) -> np.ndarray:
        h, w = gray.shape
        # 用很宽的横向均值滤波估计“水平背景”。
        # 白色横线是长水平结构，扣掉横向背景后会被削弱；
        # 倒片亮点是局部块状结构，扣背景后仍会留下明显残差。
        kernel_width = make_odd(max(81, round(w * 0.047)))
        background = cv2.blur(gray, (kernel_width, 1))
        residual = cv2.subtract(gray, background)
        return np.clip(residual, 0, 255).astype(np.uint8)

    def _build_candidate_mask(self, gray: np.ndarray, residual: np.ndarray, fan_mask: np.ndarray) -> np.ndarray:
        mask = np.zeros_like(gray, dtype=np.uint8)
        # 候选亮点必须同时满足：
        # 1. 相对水平背景明显更亮；
        # 2. 原始灰度不能太暗；
        # 3. 位于中间黑色大区域内。
        mask[(residual >= self.residual_threshold) & (gray >= 70) & (fan_mask > 0)] = 255

        h, w = gray.shape
        # 闭运算把同一个亮点内部的小断裂连起来。
        close_size = make_odd(max(7, round(min(h, w) * 0.007)))
        close_kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (close_size, close_size))
        mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, close_kernel, iterations=2)

        # 开运算去掉孤立噪点。
        # open_size = make_odd(max(3, round(min(h, w) * 0.002)))
        # open_kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (open_size, open_size))
        # mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, open_kernel, iterations=1)
        return mask

    def _collect_components(
        self,
        gray: np.ndarray,
        residual: np.ndarray,
        fan_mask: np.ndarray,
        candidate_mask: np.ndarray,
    ) -> list[Detection]:
        h, w = gray.shape
        count, labels, stats, _ = cv2.connectedComponentsWithStats(candidate_mask, connectivity=8)
        detections: list[Detection] = []

        for idx in range(1, count):
            # 对每个候选连通域提取面积和外接矩形。
            area = int(stats[idx, cv2.CC_STAT_AREA])
            x = int(stats[idx, cv2.CC_STAT_LEFT])
            y = int(stats[idx, cv2.CC_STAT_TOP])
            bw = int(stats[idx, cv2.CC_STAT_WIDTH])
            bh = int(stats[idx, cv2.CC_STAT_HEIGHT])

            if area < self.min_area or area > self.max_area:
                continue
            # 倒片亮点应是局部块状目标，不应过细、过长或过大。
            if not (8 <= bw <= max(180, int(w * 0.08)) and 8 <= bh <= max(180, int(h * 0.10))):
                continue
            # 再次限制检测区域，过滤边缘外壳、灯条、泡沫等反光。
            if x < w * 0.18 or x + bw > w * 0.90 or y < h * 0.16 or y + bh > h * 0.92:
                continue

            # 宽高比过滤：横线残留通常很扁，竖向反光通常很窄。
            aspect = bw / max(bh, 1)
            if aspect < 0.18 or aspect > 3.2:
                continue

            # solidity 越高，候选越像实心亮块；太低说明形状破碎。
            solidity = area / float(bw * bh + 1)
            if solidity < 0.22:
                continue

            # 候选必须与中间黑色区域有足够重叠，避免外壳和夹具误检。
            component = labels == idx
            fan_overlap = float(np.count_nonzero(fan_mask[component])) / max(area, 1)
            # if fan_overlap < self.min_fan_overlap:
            #     continue

            gray_values = gray[component]
            residual_values = residual[component]
            gray_mean = float(np.mean(gray_values))
            gray_max = int(np.max(gray_values))
            residual_mean = float(np.mean(residual_values))
            residual_max = int(np.max(residual_values))

            # 亮点本身要足够亮，并且相对横向背景有明显突起。
            if gray_max < self.min_gray_max:
                continue
            if residual_mean < self.min_residual_mean or residual_max < self.min_residual_max:
                continue

            score = self._score(area, gray_max, residual_mean, residual_max, solidity, fan_overlap)
            if score < self.min_score:
                continue

            detections.append(
                Detection(
                    box=(x, y, x + bw, y + bh),
                    area=area,
                    score=score,
                    gray_mean=gray_mean,
                    gray_max=gray_max,
                    residual_mean=residual_mean,
                    residual_max=residual_max,
                    solidity=solidity,
                    fan_overlap=fan_overlap,
                )
            )

        detections.sort(key=lambda item: item.score, reverse=True)
        return detections[: self.max_detections]

    @staticmethod
    def _score(
        area: int,
        gray_max: int,
        residual_mean: float,
        residual_max: int,
        solidity: float,
        fan_overlap: float,
    ) -> float:
        # 综合评分：
        # area_score：面积合理性；
        # peak_score：最高亮度；
        # residual_score：相对水平背景的突出程度；
        # compact_score：候选是否成块；
        # overlap_score：与黑色有效区域的重叠程度。
        area_score = min(area / 2500.0, 1.0)
        peak_score = clamp((gray_max - 180.0) / 75.0)
        residual_score = 0.55 * min(residual_mean / 75.0, 1.0) + 0.45 * min(residual_max / 120.0, 1.0)
        compact_score = min(solidity / 0.65, 1.0)
        overlap_score = min(fan_overlap, 1.0)
        score = (
            0.18 * area_score
            + 0.24 * peak_score
            + 0.34 * residual_score
            + 0.14 * compact_score
            + 0.10 * overlap_score
        )
        return round(float(score), 3)


def clamp(value: float, low: float = 0.0, high: float = 1.0) -> float:
    return max(low, min(high, value))


def make_odd(value: int) -> int:
    value = int(value)
    return value if value % 2 == 1 else value + 1


def read_image(path: Path) -> np.ndarray:
    # 使用 fromfile + imdecode 读取图片，避免 cv2.imread 在中文路径下失败。
    data = np.fromfile(str(path), dtype=np.uint8)
    image = cv2.imdecode(data, cv2.IMREAD_COLOR)
    if image is None:
        raise ValueError(f"Cannot read image: {path}")
    return image


def resize_long_side(image: np.ndarray, long_side: int) -> tuple[np.ndarray, float]:
    """按比例缩放图像，使最长边等于 long_side；返回缩放后图像和缩放比例。"""
    if long_side <= 0:
        return image, 1.0

    h, w = image.shape[:2]
    current_long_side = max(h, w)
    if current_long_side == 0:
        return image, 1.0

    scale = long_side / float(current_long_side)
    if abs(scale - 1.0) < 1e-6:
        return image, 1.0

    new_w = max(1, int(round(w * scale)))
    new_h = max(1, int(round(h * scale)))
    interpolation = cv2.INTER_AREA if scale < 1.0 else cv2.INTER_LINEAR
    return cv2.resize(image, (new_w, new_h), interpolation=interpolation), scale


def write_image(path: Path, image: np.ndarray) -> None:
    # 使用 imencode + tofile 写图片，同样兼容中文路径。
    path.parent.mkdir(parents=True, exist_ok=True)
    ext = path.suffix or ".jpg"
    ok, encoded = cv2.imencode(ext, image)
    if not ok:
        raise ValueError(f"Cannot encode image: {path}")
    encoded.tofile(str(path))


def iter_images(input_path: Path, recursive: bool = False) -> Iterable[Path]:
    if input_path.is_file():
        if input_path.suffix.lower() in IMAGE_EXTS:
            yield input_path
        return

    pattern = "**/*" if recursive else "*"
    for path in sorted(input_path.glob(pattern)):
        if path.is_file() and path.suffix.lower() in IMAGE_EXTS:
            yield path


def scale_int(value: int | float, scale: float, minimum: int = 0) -> int:
    return max(minimum, int(round(float(value) * scale)))


def scale_area(value: int | float, scale: float, minimum: int = 1) -> int:
    return max(minimum, int(round(float(value) * scale * scale)))


def draw_result(image: np.ndarray, detections: list[Detection], fan_mask: np.ndarray | None = None) -> np.ndarray:
    vis = image.copy()
    if fan_mask is not None:
        # 调试模式下用绿色半透明区域显示“黑色扇叶/换热器有效区域”。
        overlay = np.zeros_like(vis)
        overlay[fan_mask > 0] = (0, 120, 0)
        vis = cv2.addWeighted(vis, 0.78, overlay, 0.22, 0)

    status = "NG" if detections else "OK"
    status_color = (0, 0, 255) if detections else (0, 180, 0)
    cv2.putText(vis, f"{status}  spots={len(detections)}", (24, 48), cv2.FONT_HERSHEY_SIMPLEX, 1.35, status_color, 3)

    for i, det in enumerate(detections, start=1):
        # 红框为最终倒片亮点候选，标签格式为“序号:分数”。
        x1, y1, x2, y2 = det.box
        cv2.rectangle(vis, (x1 - 10, y1 - 10), (x2 + 10, y2 + 10), (0, 0, 255), 3)
        label = f"{i}:{det.score:.2f}"
        ty = max(28, y1 - 10)
        cv2.putText(vis, label, (x1, ty), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 255), 2)
    return vis


def save_debug_images(out_dir: Path, stem: str, debug: dict[str, np.ndarray | float | int]) -> None:
    # 调试图含义：
    # fanmask：有效黑色区域；
    # candidate_mask：阈值和形态学处理后的亮点候选；
    # residual：横向背景扣除后的残差图。
    write_image(out_dir / f"{stem}_fanmask.jpg", debug["fan_mask"])
    write_image(out_dir / f"{stem}_candidate_mask.jpg", debug["candidate_mask"])
    residual_color = cv2.applyColorMap(debug["residual"], cv2.COLORMAP_JET)
    write_image(out_dir / f"{stem}_residual.jpg", residual_color)
    # flood_seed_mask：自动种子点调试图，白色为暗色候选区，灰点为 floodFill 种子。
    if "flood_seed_mask" in debug:
        write_image(out_dir / f"{stem}_flood_seed_mask.jpg", debug["flood_seed_mask"])


def process_path(args: argparse.Namespace) -> int:
    input_path = Path(args.input)
    out_dir = Path(args.output)
    out_dir.mkdir(parents=True, exist_ok=True)

    image_paths = list(iter_images(input_path, recursive=args.recursive))
    if not image_paths:
        print(f"No images found: {input_path}", file=sys.stderr)
        return 2

    rows = []
    total_spots = 0
    for image_path in image_paths:
        try:
            original_image = read_image(image_path)
            image, scale = resize_long_side(original_image, args.resize_long_side)
            detector = BackFinSpotDetector(
                residual_threshold=args.residual_threshold,
                min_area=scale_area(args.min_area, scale),
                max_area=scale_area(args.max_area, scale),
                min_gray_max=args.min_gray_max,
                min_residual_mean=args.min_residual_mean,
                min_residual_max=args.min_residual_max,
                min_fan_overlap=args.min_fan_overlap,
                min_score=args.min_score,
                max_detections=args.max_detections,
                fan_mask_left_cut=scale_int(args.fan_mask_left_cut, scale),
                fan_mask_right_cut=scale_int(args.fan_mask_right_cut, scale),
                fan_mask_bottom_cut=scale_int(args.fan_mask_bottom_cut, scale),
                flood_fill_lo_diff=args.flood_fill_lo_diff,
                flood_fill_up_diff=args.flood_fill_up_diff,
            )
            detections, debug = detector.detect(image)
        except Exception as exc:
            rows.append(
                {
                    "file": str(image_path),
                    "status": "ERROR",
                    "count": 0,
                    "best_score": "",
                    "boxes": "",
                    "scale": "",
                    "error": str(exc),
                }
            )
            print(f"ERROR {image_path}: {exc}")
            continue

        total_spots += len(detections)
        stem = safe_stem(image_path)
        result = draw_result(image, detections, debug["fan_mask"] if args.debug else None)
        write_image(out_dir / f"{stem}_result.jpg", result)

        if args.debug:
            save_debug_images(out_dir, stem, debug)

        boxes_json = json.dumps([det.to_dict() for det in detections], ensure_ascii=False)
        best_score = detections[0].score if detections else ""
        status = "NG" if detections else "OK"
        rows.append(
            {
                "file": str(image_path),
                "status": status,
                "count": len(detections),
                "best_score": best_score,
                "boxes": boxes_json,
                "scale": round(scale, 6),
                "error": "",
            }
        )
        print(f"{status:2s}  spots={len(detections):2d}  {image_path.name}")

    write_summary(out_dir / "summary.csv", rows)
    print(f"\nProcessed {len(image_paths)} image(s), total spots={total_spots}")
    print(f"Results: {out_dir.resolve()}")
    return 1 if args.fail_on_ng and total_spots > 0 else 0


def safe_stem(path: Path) -> str:
    stem = path.stem.strip() or "image"
    return "".join(ch if ch not in '<>:"/\\|?*' else "_" for ch in stem)


def write_summary(path: Path, rows: list[dict]) -> None:
    with path.open("w", newline="", encoding="utf-8-sig") as file:
        writer = csv.DictWriter(file, fieldnames=["file", "status", "count", "best_score", "boxes", "scale", "error"])
        writer.writeheader()
        writer.writerows(rows)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Detect bright bent-fin spots on AC outdoor-unit back images.")
    parser.add_argument("--input", "-i", default=DEFAULT_INPUT, help="Input image file or image directory.")
    parser.add_argument("--output", "-o", default=DEFAULT_OUTPUT, help="Output directory.")
    parser.add_argument("--recursive", action="store_true", default=DEFAULT_RECURSIVE, help="Scan input directory recursively.")
    parser.add_argument("--debug", action="store_true", default=DEFAULT_DEBUG, help="Save fan mask, residual, and candidate mask images.")
    parser.add_argument("--no-debug", action="store_false", dest="debug", help="Do not save debug images.")
    parser.add_argument("--fail-on-ng", action="store_true", default=DEFAULT_FAIL_ON_NG, help="Return exit code 1 if any spot is detected.")
    parser.add_argument("--resize-long-side", type=int, default=DEFAULT_RESIZE_LONG_SIDE)

    parser.add_argument("--residual-threshold", type=int, default=DEFAULT_RESIDUAL_THRESHOLD)
    parser.add_argument("--min-area", type=int, default=DEFAULT_MIN_AREA)
    parser.add_argument("--max-area", type=int, default=DEFAULT_MAX_AREA)
    parser.add_argument("--min-gray-max", type=int, default=DEFAULT_MIN_GRAY_MAX)
    parser.add_argument("--min-residual-mean", type=float, default=DEFAULT_MIN_RESIDUAL_MEAN)
    parser.add_argument("--min-residual-max", type=int, default=DEFAULT_MIN_RESIDUAL_MAX)
    parser.add_argument("--min-fan-overlap", type=float, default=DEFAULT_MIN_FAN_OVERLAP)
    parser.add_argument("--min-score", type=float, default=DEFAULT_MIN_SCORE)
    parser.add_argument("--max-detections", type=int, default=DEFAULT_MAX_DETECTIONS)
    parser.add_argument("--fan-mask-left-cut", type=int, default=DEFAULT_FAN_MASK_LEFT_CUT)
    parser.add_argument("--fan-mask-right-cut", type=int, default=DEFAULT_FAN_MASK_RIGHT_CUT)
    parser.add_argument("--fan-mask-bottom-cut", type=int, default=DEFAULT_FAN_MASK_BOTTOM_CUT)
    parser.add_argument("--flood-fill-lo-diff", type=int, default=DEFAULT_FLOOD_FILL_LO_DIFF)
    parser.add_argument("--flood-fill-up-diff", type=int, default=DEFAULT_FLOOD_FILL_UP_DIFF)
    return parser


def main() -> int:
    parser = build_parser()
    args = parser.parse_args()
    return process_path(args)


IMAGE_EXTENSIONS = ('.jpg', '.jpeg', '.png', '.bmp', '.tiff')
PATTERN_02 = re.compile(r".*_02\.[^.]+$", re.IGNORECASE)


class BackFinSpotGUI:
    """使用 tkinter 构建倒片亮点检测工具的 GUI。"""

    def __init__(self, root: tk.Tk) -> None:
        self.root = root
        self.root.title("倒片亮点检测工具")
        self.root.geometry("740x620")
        self.root.resizable(True, True)

        main_frame = ttk.Frame(root, padding=15)
        main_frame.pack(fill=tk.BOTH, expand=True)

        # ===== 输入路径 =====
        ttk.Label(main_frame, text="输入路径（条码文件夹根目录，如 20260513）:", font=("", 10)).pack(anchor=tk.W)
        input_frame = ttk.Frame(main_frame)
        input_frame.pack(fill=tk.X, pady=(3, 10))
        self.input_var = tk.StringVar(value=DEFAULT_INPUT)
        self.input_entry = ttk.Entry(input_frame, textvariable=self.input_var, font=("", 9))
        self.input_entry.pack(side=tk.LEFT, fill=tk.X, expand=True)
        ttk.Button(input_frame, text="浏览...", command=self.browse_input, width=8).pack(side=tk.LEFT, padx=(6, 0))

        # ===== 输出路径 =====
        ttk.Label(main_frame, text="输出路径（结果保存目录）:", font=("", 10)).pack(anchor=tk.W)
        output_frame = ttk.Frame(main_frame)
        output_frame.pack(fill=tk.X, pady=(3, 15))
        self.output_var = tk.StringVar(value=DEFAULT_OUTPUT)
        self.output_entry = ttk.Entry(output_frame, textvariable=self.output_var, font=("", 9))
        self.output_entry.pack(side=tk.LEFT, fill=tk.X, expand=True)
        ttk.Button(output_frame, text="浏览...", command=self.browse_output, width=8).pack(side=tk.LEFT, padx=(6, 0))

        # ===== 说明 =====
        info_text = (
            "说明：自动遍历输入路径下所有条码文件夹，检测其 raw/ 目录下以 _02 结尾的图片（即相机2照片），"
            "运行倒片亮点检测算法，将结果图、调试图和 summary.csv 保存到输出目录的 back_fin_spot_results 文件夹中。"
        )
        ttk.Label(main_frame, text=info_text, foreground="gray", wraplength=700, font=("", 8)).pack(anchor=tk.W, pady=(0, 10))

        # ===== 执行按钮 =====
        self.start_btn = ttk.Button(main_frame, text="开始检测", command=self.start_detect)
        self.start_btn.pack(pady=(0, 10))

        # ===== 进度条 =====
        self.progress_var = tk.IntVar()
        self.progress_bar = ttk.Progressbar(main_frame, variable=self.progress_var, mode='determinate')
        self.progress_bar.pack(fill=tk.X, pady=(0, 5))

        # ===== 日志区域 =====
        ttk.Label(main_frame, text="日志:").pack(anchor=tk.W)
        log_frame = ttk.Frame(main_frame)
        log_frame.pack(fill=tk.BOTH, expand=True)
        self.log_text = tk.Text(log_frame, wrap=tk.WORD, font=("Consolas", 9), bg="#1e1e1e", fg="#d4d4d4", insertbackground="white")
        scrollbar = ttk.Scrollbar(log_frame, orient=tk.VERTICAL, command=self.log_text.yview)
        self.log_text.configure(yscrollcommand=scrollbar.set)
        self.log_text.pack(side=tk.LEFT, fill=tk.BOTH, expand=True)
        scrollbar.pack(side=tk.RIGHT, fill=tk.Y)

    def log(self, msg: str) -> None:
        self.log_text.insert(tk.END, msg + "\n")
        self.log_text.see(tk.END)
        self.root.update_idletasks()

    def browse_input(self) -> None:
        path = filedialog.askdirectory(title="选择条码文件夹根目录（如 20260513）")
        if path:
            self.input_var.set(path)

    def browse_output(self) -> None:
        path = filedialog.askdirectory(title="选择结果保存目录")
        if path:
            self.output_var.set(path)

    def start_detect(self) -> None:
        input_root = self.input_var.get().strip()
        output_root = self.output_var.get().strip()

        if not input_root:
            messagebox.showwarning("缺少路径", "请先选择输入路径。")
            return
        if not output_root:
            messagebox.showwarning("缺少路径", "请先选择输出路径。")
            return
        if not os.path.isdir(input_root):
            messagebox.showerror("路径无效", f"输入路径不存在或不是目录:\n{input_root}")
            return
        if not os.path.isdir(output_root):
            messagebox.showerror("路径无效", f"输出路径不存在或不是目录:\n{output_root}")
            return

        self.start_btn.configure(state=tk.DISABLED)
        self.log_text.delete("1.0", tk.END)
        thread = Thread(target=self.run_detect, args=(input_root, output_root), daemon=True)
        thread.start()

    def run_detect(self, input_root: str, output_root: str) -> None:
        # 收集所有条码文件夹下 _02 结尾的图片
        image_tasks: list[tuple[str, str, str]] = []  # (barcode_name, src_path, stem)
        for entry in sorted(os.listdir(input_root)):
            entry_path = os.path.join(input_root, entry)
            if not os.path.isdir(entry_path):
                continue
            raw_dir = os.path.join(entry_path, "raw")
            if not os.path.isdir(raw_dir):
                continue
            for filename in sorted(os.listdir(raw_dir)):
                if not filename.lower().endswith(IMAGE_EXTENSIONS):
                    continue
                if not PATTERN_02.match(filename):
                    continue
                src_path = os.path.join(raw_dir, filename)
                stem = os.path.splitext(filename)[0]
                image_tasks.append((entry, src_path, stem))

        if not image_tasks:
            self.root.after(0, lambda: self.log("未找到任何条码文件夹中包含 _02 结尾的 raw 图片。"))
            self.root.after(0, lambda: self.start_btn.configure(state=tk.NORMAL))
            return

        self.root.after(0, lambda: self.log(f"找到 {len(image_tasks)} 张待检测图片（_02 相机）\n"))

        # 在输出目录下创建 back_fin_spot_results 子文件夹
        out_dir = os.path.join(output_root, "back_fin_spot_results")
        os.makedirs(out_dir, exist_ok=True)

        self.root.after(0, lambda: self.progress_bar.configure(maximum=len(image_tasks)))

        rows = []
        total_spots = 0
        for idx, (barcode_name, src_path, stem) in enumerate(image_tasks):
            self.root.after(0, lambda n=barcode_name, s=stem: self.log(f"[{n}] 检测 {s} ..."))
            self.root.after(0, lambda p=idx + 1: self.progress_var.set(p))

            try:
                original_image = read_image(Path(src_path))
                image, scale = resize_long_side(original_image, DEFAULT_RESIZE_LONG_SIDE)
                detector = BackFinSpotDetector(
                    residual_threshold=DEFAULT_RESIDUAL_THRESHOLD,
                    min_area=scale_area(DEFAULT_MIN_AREA, scale),
                    max_area=scale_area(DEFAULT_MAX_AREA, scale),
                    min_gray_max=DEFAULT_MIN_GRAY_MAX,
                    min_residual_mean=DEFAULT_MIN_RESIDUAL_MEAN,
                    min_residual_max=DEFAULT_MIN_RESIDUAL_MAX,
                    min_fan_overlap=DEFAULT_MIN_FAN_OVERLAP,
                    min_score=DEFAULT_MIN_SCORE,
                    max_detections=DEFAULT_MAX_DETECTIONS,
                    fan_mask_left_cut=scale_int(DEFAULT_FAN_MASK_LEFT_CUT, scale),
                    fan_mask_right_cut=scale_int(DEFAULT_FAN_MASK_RIGHT_CUT, scale),
                    fan_mask_bottom_cut=scale_int(DEFAULT_FAN_MASK_BOTTOM_CUT, scale),
                    flood_fill_lo_diff=DEFAULT_FLOOD_FILL_LO_DIFF,
                    flood_fill_up_diff=DEFAULT_FLOOD_FILL_UP_DIFF,
                )
                detections, debug = detector.detect(image)
            except Exception as exc:
                self.root.after(0, lambda s=stem, e=str(exc): self.log(f"  ✗ {s} 检测失败: {e}"))
                rows.append({
                    "file": src_path,
                    "status": "ERROR",
                    "count": 0,
                    "best_score": "",
                    "boxes": "",
                    "scale": "",
                    "error": str(exc),
                })
                continue

            is_ng = len(detections) > 0
            if is_ng:
                total_spots += len(detections)

            safe_s = safe_stem(Path(stem))

            # 只有 NG（检测到亮点）才保存结果图、调试图和原图
            if True:
                result = draw_result(image, detections, debug["fan_mask"] if DEFAULT_DEBUG else None)
                write_image(Path(out_dir) / f"{safe_s}_result.jpg", result)

                if DEFAULT_DEBUG:
                    save_debug_images(Path(out_dir), safe_s, debug)

                # 复制原图到输出目录
                shutil.copy2(src_path, os.path.join(out_dir, f"{safe_s}_original.jpg"))

            boxes_json = json.dumps([det.to_dict() for det in detections], ensure_ascii=False)
            best_score = detections[0].score if detections else ""
            status = "NG" if detections else "OK"
            rows.append({
                "file": src_path,
                "status": status,
                "count": len(detections),
                "best_score": best_score,
                "boxes": boxes_json,
                "scale": round(scale, 6),
                "error": "",
            })
            self.root.after(0, lambda st=status, n=len(detections), s=stem: self.log(f"  {st:2s}  spots={n:2d}  {s}"))

        write_summary(Path(out_dir) / "summary.csv", rows)

        self.root.after(0, lambda: self.log(f"\n===== 完成 ====="))
        self.root.after(0, lambda: self.log(f"处理 {len(image_tasks)} 张图片，总亮点数: {total_spots}"))
        self.root.after(0, lambda: self.log(f"结果保存在: {os.path.abspath(out_dir)}"))
        self.root.after(0, lambda: self.start_btn.configure(state=tk.NORMAL))
        self.root.after(0, lambda: messagebox.showinfo("完成", f"检测完成！\n处理 {len(image_tasks)} 张图片\n总亮点数: {total_spots}\n结果: {os.path.abspath(out_dir)}"))


if __name__ == "__main__":
    # 默认启动 GUI；通过 --cli 命令行参数可切换到命令行模式
    if len(sys.argv) > 1 and sys.argv[1] == "--cli":
        sys.argv.pop(1)
        raise SystemExit(main())
    else:
        root = tk.Tk()
        app = BackFinSpotGUI(root)
        root.mainloop()
