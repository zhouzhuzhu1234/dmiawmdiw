import math
import os
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass

import cv2
import numpy as np

try:
    from PIL import Image, ImageDraw, ImageFont
except Exception:
    Image = None
    ImageDraw = None
    ImageFont = None

try:
    import onnxruntime as ort
except Exception as e:
    print(f"[调试] onnxruntime 导入失败: {type(e).__name__}: {e}")
    ort = None

from utils.logger import get_logger


BACK_FIN_DEFAULTS = {
    "enabled": False,
    "resize_long_side": 1280,
    "residual_threshold": 10,
    "min_area": 200,
    "ng_area": 200,
    "max_area": 9000,
    "min_gray_max": 50,
    "min_residual_mean": 18.0,
    "min_residual_max": 20,
    "min_fan_overlap": 0.25,
    "min_score": 0.25,
    "max_detections": 20,
    "fan_mask_left_cut": 100,
    "fan_mask_right_cut": 250,
    "fan_mask_bottom_cut": 100,
    "flood_fill_lo_diff": 30,
    "flood_fill_up_diff": 30,
    "box_padding": 16,
    "ignore_boxes": [],
}


@dataclass
class BackFinSpot:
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
            "box": [int(v) for v in self.box],
            "area": int(self.area),
            "score": round(float(self.score), 3),
            "gray_mean": round(float(self.gray_mean), 1),
            "gray_max": int(self.gray_max),
            "residual_mean": round(float(self.residual_mean), 1),
            "residual_max": int(self.residual_max),
            "solidity": round(float(self.solidity), 3),
            "fan_overlap": round(float(self.fan_overlap), 3),
        }


def _clamp(value: float, low: float = 0.0, high: float = 1.0) -> float:
    return max(low, min(high, value))


def _make_odd(value: int) -> int:
    value = int(value)
    return value if value % 2 == 1 else value + 1


def _resize_long_side(image: np.ndarray, long_side: int) -> tuple[np.ndarray, float]:
    if long_side <= 0:
        return image, 1.0

    h, w = image.shape[:2]
    current_long_side = max(h, w)
    if current_long_side <= 0:
        return image, 1.0

    scale = long_side / float(current_long_side)
    if abs(scale - 1.0) < 1e-6:
        return image, 1.0

    new_w = max(1, int(round(w * scale)))
    new_h = max(1, int(round(h * scale)))
    interpolation = cv2.INTER_AREA if scale < 1.0 else cv2.INTER_LINEAR
    return cv2.resize(image, (new_w, new_h), interpolation=interpolation), scale


def _scale_int(value: int | float, scale: float, minimum: int = 0) -> int:
    return max(minimum, int(round(float(value) * scale)))


def _scale_area(value: int | float, scale: float, minimum: int = 1) -> int:
    return max(minimum, int(round(float(value) * scale * scale)))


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
        self.residual_threshold = int(residual_threshold)
        self.min_area = int(min_area)
        self.max_area = int(max_area)
        self.min_gray_max = int(min_gray_max)
        self.min_residual_mean = float(min_residual_mean)
        self.min_residual_max = int(min_residual_max)
        self.min_fan_overlap = float(min_fan_overlap)
        self.min_score = float(min_score)
        self.max_detections = int(max_detections)
        self.fan_mask_left_cut = max(0, int(fan_mask_left_cut))
        self.fan_mask_right_cut = max(0, int(fan_mask_right_cut))
        self.fan_mask_bottom_cut = max(0, int(fan_mask_bottom_cut))
        self.flood_fill_lo_diff = max(0, int(flood_fill_lo_diff))
        self.flood_fill_up_diff = max(0, int(flood_fill_up_diff))

    def detect(self, image: np.ndarray) -> tuple[list[BackFinSpot], dict]:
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
        x1, x2 = int(w * 0.18), int(w * 0.88)
        y1, y2 = int(h * 0.16), int(h * 0.90)
        roi_mask = np.zeros_like(gray, dtype=np.uint8)
        roi_mask[y1:y2, x1:x2] = 255

        crop = gray[y1:y2, x1:x2]
        if crop.size == 0:
            return roi_mask, 0, roi_mask.copy()

        crop_blur = cv2.GaussianBlur(crop, (5, 5), 0)
        otsu_value, _ = cv2.threshold(crop_blur, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
        dark_threshold = int(min(max(otsu_value + 12, 60), 110))

        smooth_gray = cv2.GaussianBlur(gray, (5, 5), 0)
        dark = np.zeros_like(gray, dtype=np.uint8)
        dark[(smooth_gray <= dark_threshold) & (roi_mask > 0)] = 255

        close_size = _make_odd(max(21, round(min(h, w) * 0.018)))
        close_kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (close_size, close_size))
        dark = cv2.morphologyEx(dark, cv2.MORPH_CLOSE, close_kernel, iterations=1)

        image_area = h * w
        seed_x, seed_y = self._find_flood_fill_seed(dark, gray, x1, y1, x2, y2)
        filled = self._flood_fill_gray_region(gray, roi_mask, seed_x, seed_y)

        if np.count_nonzero(filled) < image_area * 0.04:
            filled = self._largest_center_component(dark)

        if np.count_nonzero(filled) < image_area * 0.08:
            filled = roi_mask

        dilate_size = _make_odd(max(25, round(min(h, w) * 0.018)))
        dilate_kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (dilate_size, dilate_size))
        filled = cv2.dilate(filled, dilate_kernel, iterations=1)

        contours, _ = cv2.findContours(filled, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        hole_filled = np.zeros_like(gray, dtype=np.uint8)
        for contour in contours:
            if cv2.contourArea(contour) >= image_area * 0.01:
                cv2.drawContours(hole_filled, [contour], -1, 255, cv2.FILLED)
        if np.count_nonzero(hole_filled) > 0:
            filled = hole_filled

        cap = np.zeros_like(gray, dtype=np.uint8)
        cap[int(h * 0.16) : int(h * 0.92), int(w * 0.18) : int(w * 0.90)] = 255
        fan_mask = cv2.bitwise_and(filled, cap)

        fan_mask = self._trim_mask_from_white_bounds(
            fan_mask,
            left_cut=self.fan_mask_left_cut,
            right_cut=self.fan_mask_right_cut,
            bottom_cut=self.fan_mask_bottom_cut,
        )
        return fan_mask, dark_threshold, filled.copy()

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

        if left_cut > 0:
            cut_x = min(max_x + 1, min_x + int(left_cut))
            output[:, :cut_x] = 0
        if right_cut > 0:
            cut_x = max(min_x, max_x + 1 - int(right_cut))
            output[:, cut_x:] = 0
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
        sx1 = max(x1, int(w * 0.36))
        sx2 = min(x2, int(w * 0.64))
        sy1 = max(y1, int(h * 0.34))
        sy2 = min(y2, int(h * 0.66))

        search = dark[sy1:sy2, sx1:sx2]
        if np.count_nonzero(search) == 0:
            sx1, sx2, sy1, sy2 = x1, x2, y1, y2
            search = dark[sy1:sy2, sx1:sx2]

        if np.count_nonzero(search) == 0:
            return w // 2, h // 2

        distance = cv2.distanceTransform((search > 0).astype(np.uint8), cv2.DIST_L2, 5)
        if float(distance.max()) > 0:
            _, _, _, max_loc = cv2.minMaxLoc(distance)
            return sx1 + int(max_loc[0]), sy1 + int(max_loc[1])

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
        _, w = gray.shape
        kernel_width = _make_odd(max(81, round(w * 0.047)))
        background = cv2.blur(gray, (kernel_width, 1))
        residual = cv2.subtract(gray, background)
        return np.clip(residual, 0, 255).astype(np.uint8)

    def _build_candidate_mask(self, gray: np.ndarray, residual: np.ndarray, fan_mask: np.ndarray) -> np.ndarray:
        mask = np.zeros_like(gray, dtype=np.uint8)
        mask[(residual >= self.residual_threshold) & (gray >= 70) & (fan_mask > 0)] = 255

        h, w = gray.shape
        close_size = _make_odd(max(7, round(min(h, w) * 0.007)))
        close_kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (close_size, close_size))
        return cv2.morphologyEx(mask, cv2.MORPH_CLOSE, close_kernel, iterations=2)

    def _collect_components(
        self,
        gray: np.ndarray,
        residual: np.ndarray,
        fan_mask: np.ndarray,
        candidate_mask: np.ndarray,
    ) -> list[BackFinSpot]:
        h, w = gray.shape
        count, labels, stats, _ = cv2.connectedComponentsWithStats(candidate_mask, connectivity=8)
        detections: list[BackFinSpot] = []

        for idx in range(1, count):
            area = int(stats[idx, cv2.CC_STAT_AREA])
            x = int(stats[idx, cv2.CC_STAT_LEFT])
            y = int(stats[idx, cv2.CC_STAT_TOP])
            bw = int(stats[idx, cv2.CC_STAT_WIDTH])
            bh = int(stats[idx, cv2.CC_STAT_HEIGHT])

            if area < self.min_area or area > self.max_area:
                continue
            if not (8 <= bw <= max(180, int(w * 0.08)) and 8 <= bh <= max(180, int(h * 0.10))):
                continue
            if x < w * 0.18 or x + bw > w * 0.90 or y < h * 0.16 or y + bh > h * 0.92:
                continue

            aspect = bw / max(bh, 1)
            if aspect < 0.18 or aspect > 3.2:
                continue

            solidity = area / float(bw * bh + 1)
            if solidity < 0.22:
                continue

            component = labels == idx
            fan_overlap = float(np.count_nonzero(fan_mask[component])) / max(area, 1)
            gray_values = gray[component]
            residual_values = residual[component]
            gray_mean = float(np.mean(gray_values))
            gray_max = int(np.max(gray_values))
            residual_mean = float(np.mean(residual_values))
            residual_max = int(np.max(residual_values))

            if gray_max < self.min_gray_max:
                continue
            if residual_mean < self.min_residual_mean or residual_max < self.min_residual_max:
                continue

            score = self._score(area, gray_max, residual_mean, residual_max, solidity, fan_overlap)
            if score < self.min_score:
                continue

            detections.append(
                BackFinSpot(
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
        area_score = min(area / 2500.0, 1.0)
        peak_score = _clamp((gray_max - 180.0) / 75.0)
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


class YoloOnnxDetector:
    _dml_global_lock = threading.Lock()

    CLASS_NAMES = {
        0: "商标",
        1: "螺丝",
        2: "铭牌",
        3: "开关",
    }

    def __init__(self, model_config: dict):
        self.logger = get_logger()
        self.model_path = model_config["model_path"]
        self.input_size = int(model_config["input_size"])
        self.conf_threshold = float(model_config["conf_threshold"])
        self.iou_threshold = float(model_config["iou_threshold"])
        self.providers = model_config.get("providers")
        self.back_fin_defaults = dict(BACK_FIN_DEFAULTS)

        self.session = None
        self.input_name = None
        self.output_names = []
        self.active_providers = []
        self._session_lock = threading.Lock()
        self._infer_lock = threading.Lock()  # 防止多线程并发调用 session.run() 导致崩溃
        self.overlay_font = self._load_font(32)
        self.label_font = self._load_font(64)
        self.label_font_medium = self._load_font(48)
        self.label_font_small = self._load_font(40)

        self._init_model()

    def _get_session_options(self):
        """限制 onnxruntime 线程数，避免 5 个 Session 各开满 CPU 线程导致严重上下文切换"""
        opts = ort.SessionOptions()
        opts.inter_op_num_threads = 1    # 算子间并行线程
        opts.intra_op_num_threads = 1    # 算子内并行线程（限制单 OP 如 Conv 的线程数）
        opts.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
        opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
        return opts

    def _create_session(self, providers):
        session = ort.InferenceSession(
            self.model_path,
            sess_options=self._get_session_options(),
            providers=providers,
        )
        input_name = session.get_inputs()[0].name
        output_names = [o.name for o in session.get_outputs()]
        active_providers = session.get_providers()
        return session, input_name, output_names, active_providers

    def _install_session(self, session, input_name, output_names, active_providers):
        self.session = session
        self.input_name = input_name
        self.output_names = output_names
        self.active_providers = active_providers

    def _clear_session(self):
        self.session = None
        self.input_name = None
        self.output_names = []
        self.active_providers = []

    @staticmethod
    def _uses_dml(providers):
        return "DmlExecutionProvider" in (providers or [])

    def _session_uses_dml(self):
        with self._session_lock:
            return self._uses_dml(self.active_providers)

    def _init_model(self):
        if ort is None:
            self.logger.warning("onnxruntime 未安装，将使用模拟推理")
            return

        if not os.path.exists(self.model_path):
            self.logger.warning(f"模型文件不存在，将使用模拟推理: {self.model_path}")
            return

        # 先尝试用户配置的 providers（如 DmlExecutionProvider）
        try:
            session, input_name, output_names, active_providers = self._create_session(self.providers)
            self._install_session(
                session,
                input_name,
                output_names,
                active_providers,
            )
            self.logger.info(f"ONNX 模型加载成功 (providers={self.session.get_providers()}): {self.model_path}")
            if self._warmup():
                return
            # 预热失败（DML 融合节点可能在 warmup 阶段崩溃），清空 session 触发 CPU 回退
            self._clear_session()
            self.logger.warning("模型预热失败，将尝试回退到 CPU")
        except Exception as e:
            self.logger.warning(f"使用 {self.providers} 加载失败: {e}")
            self._clear_session()
        # DML/GPU 失败 → 自动回退到纯 CPU
        cpu_providers = ["CPUExecutionProvider"]
        try:
            self.logger.info("尝试回退到 CPUExecutionProvider...")
            session, input_name, output_names, active_providers = self._create_session(cpu_providers)
            self._install_session(
                session,
                input_name,
                output_names,
                active_providers,
            )
            self.logger.info(f"ONNX 模型加载成功 (回退 CPU): {self.model_path}")
            if self._warmup():
                return
            self.logger.warning("CPU 预热也失败，将使用模拟推理")
            self._clear_session()
        except Exception as e:
            self.logger.warning(f"CPU 回退也失败，将使用模拟推理: {e}")
            self._clear_session()

    def _fallback_to_cpu(self, reason):
        with self._session_lock:
            if self.session is not None and not self._uses_dml(self.active_providers):
                return True

            self.logger.warning(f"DML 推理失败，将回退到 CPUExecutionProvider: {reason}")
            try:
                session, input_name, output_names, active_providers = self._create_session(["CPUExecutionProvider"])
                self._install_session(
                    session,
                    input_name,
                    output_names,
                    active_providers,
                )
                self.logger.info(f"ONNX 模型已切换到 CPUExecutionProvider: {self.model_path}")
                return True
            except Exception as cpu_error:
                self.logger.warning(f"CPUExecutionProvider 重建失败，将使用模拟推理: {cpu_error}")
                self._clear_session()
                return False

    def _warmup(self, warmup_runs=5):
        """预热模型，运行几次空推理以初始化ONNX Runtime；返回 True 表示成功"""
        t0 = time.perf_counter()
        self.logger.info(f"开始模型预热 (运行 {warmup_runs} 次)...")
        warmup_tensor = np.zeros((1, 3, self.input_size, self.input_size), dtype=np.float32)
        ok = True
        for i in range(warmup_runs):
            try:
                self.session.run(self.output_names, {self.input_name: warmup_tensor})
            except Exception as e:
                self.logger.warning(f"预热第 {i+1} 次失败: {e}")
                ok = False
                break
        warmup_ms = int((time.perf_counter() - t0) * 1000)
        if ok:
            self.logger.info(f"模型预热完成，耗时 {warmup_ms} ms")
        return ok

    def _run_current_session(self, input_tensor):
        with self._session_lock:
            session = self.session
            input_name = self.input_name
            output_names = list(self.output_names)
            active_providers = list(self.active_providers)

        if session is None:
            return None, active_providers, RuntimeError("ONNX session 未初始化")

        try:
            outputs = session.run(output_names, {input_name: input_tensor})
            return outputs, active_providers, None
        except Exception as e:
            return None, active_providers, e

    def _run_onnx(self, input_tensor):
        if self._session_uses_dml():
            # DirectML 对多 session 并发较敏感；全局串行可避免 DmlFusedNode 运行时崩溃。
            with self._dml_global_lock:
                return self._run_current_session(input_tensor)

        with self._infer_lock:
            return self._run_current_session(input_tensor)

    def infer(self, image, camera_id: int | None = None, logic_config: dict | None = None):
        t_start = time.perf_counter()

        if self.session is None:
            return self._mock_infer(image, t_start)

        t_pre0 = time.perf_counter()
        input_tensor, preprocess_info = self._preprocess(image)
        t_pre1 = time.perf_counter()

        # session.run() 加锁：ONNX Runtime DML 后端不支持同一 Session 并发推理，
        # 而 ThreadPoolExecutor 有 5 个 worker 线程会同时调用此方法。
        outputs, providers_used, run_error = self._run_onnx(input_tensor)
        if run_error is not None and self._uses_dml(providers_used):
            if self._fallback_to_cpu(run_error):
                outputs, providers_used, run_error = self._run_onnx(input_tensor)

        if run_error is not None:
            self.logger.warning(f"ONNX 推理异常: {run_error}")
            self.logger.warning("将使用模拟推理（跳过模型推理）")
            return self._mock_infer(image, t_start)
        t_onnx1 = time.perf_counter()

        boxes, scores, class_ids = self._postprocess(outputs, image.shape[:2], preprocess_info)
        t_post1 = time.perf_counter()

        vis_image = self._draw_detections(image, boxes, scores, class_ids)
        t_draw1 = time.perf_counter()

        total_ms = int((t_draw1 - t_start) * 1000)
        pre_ms = int((t_pre1 - t_pre0) * 1000)
        onnx_ms = int((t_onnx1 - t_pre1) * 1000)
        post_ms = int((t_post1 - t_onnx1) * 1000)
        draw_ms = int((t_draw1 - t_post1) * 1000)

        return {
            "boxes": boxes,
            "scores": scores,
            "class_ids": class_ids,
            "vis_image": vis_image,
            "infer_cost_ms": total_ms,
        }

    def _preprocess(self, image):
        h, w = image.shape[:2]
        scale = min(self.input_size / w, self.input_size / h)
        new_w = int(round(w * scale))
        new_h = int(round(h * scale))

        resized = cv2.resize(image, (new_w, new_h), interpolation=cv2.INTER_LINEAR)
        canvas = np.full((self.input_size, self.input_size, 3), 114, dtype=np.uint8)
        pad_x = (self.input_size - new_w) // 2
        pad_y = (self.input_size - new_h) // 2
        canvas[pad_y:pad_y + new_h, pad_x:pad_x + new_w] = resized

        rgb = cv2.cvtColor(canvas, cv2.COLOR_BGR2RGB)
        tensor = rgb.astype(np.float32) / 255.0
        tensor = np.transpose(tensor, (2, 0, 1))
        tensor = np.expand_dims(tensor, axis=0)

        return tensor, {
            "scale": scale,
            "pad_x": pad_x,
            "pad_y": pad_y,
        }

    def _postprocess(self, outputs, image_shape, preprocess_info):
        predictions = self._extract_predictions(outputs)
        if predictions.size == 0:
            return [], [], []

        boxes = []
        scores = []
        class_ids = []
        pred_len = predictions.shape[1]

        if pred_len == 6 and self._looks_like_end2end_output(predictions):
            for row in predictions:
                score = float(row[4])
                if score < self.conf_threshold:
                    continue

                class_id = int(row[5])
                box = self._scale_xyxy_to_original(row[:4], image_shape, preprocess_info)
                boxes.append(box)
                scores.append(score)
                class_ids.append(class_id)
        else:
            n_total = len(predictions)

            class_scores = predictions[:, 4:].astype(np.float32)

            # 向量化 argmax：每个预测框取置信度最高的类别索引
            class_ids_vec = np.argmax(class_scores, axis=1)  # shape (N,)
            # 取最高类别置信度
            max_cls_scores = class_scores[np.arange(n_total), class_ids_vec]  # shape (N,)
            scores_vec = max_cls_scores

            # 过滤低置信度
            keep_mask = scores_vec >= self.conf_threshold  # shape (N,)
            n_filtered = int(np.sum(keep_mask))

            # 提取 xywh（所有框）
            xywh = predictions[:, :4].astype(np.float32)  # shape (N, 4) -> [cx, cy, w, h]

            # 只保留通过阈值的框
            xywh_kept = xywh[keep_mask]      # shape (M, 4)
            scores_kept = scores_vec[keep_mask]
            class_ids_kept = class_ids_vec[keep_mask]

            # ===== 向量化坐标转换 =====
            # xywh -> xyxy (center-based)
            x1_vec = xywh_kept[:, 0] - xywh_kept[:, 2] / 2
            y1_vec = xywh_kept[:, 1] - xywh_kept[:, 3] / 2
            x2_vec = xywh_kept[:, 0] + xywh_kept[:, 2] / 2
            y2_vec = xywh_kept[:, 1] + xywh_kept[:, 3] / 2

            # scale to original (向量化)
            image_h, image_w = image_shape
            scale_val = preprocess_info["scale"]
            pad_x = preprocess_info["pad_x"]
            pad_y = preprocess_info["pad_y"]

            x1_vec = ((x1_vec - pad_x) / scale_val).clip(0, image_w - 1)
            y1_vec = ((y1_vec - pad_y) / scale_val).clip(0, image_h - 1)
            x2_vec = ((x2_vec - pad_x) / scale_val).clip(0, image_w - 1)
            y2_vec = ((y2_vec - pad_y) / scale_val).clip(0, image_h - 1)

            # 转换为 int 列表
            x1_vec = np.round(x1_vec).astype(np.int32)
            y1_vec = np.round(y1_vec).astype(np.int32)
            x2_vec = np.round(x2_vec).astype(np.int32)
            y2_vec = np.round(y2_vec).astype(np.int32)

            # 构建返回列表
            boxes = [[int(x1), int(y1), int(x2), int(y2)] for x1, y1, x2, y2 in zip(x1_vec, y1_vec, x2_vec, y2_vec)]
            scores = [round(float(s), 4) for s in scores_kept]
            class_ids = [int(c) for c in class_ids_kept]

        keep_indices = self._nms(boxes, scores)
        boxes = [boxes[i] for i in keep_indices]
        scores = [round(float(scores[i]), 4) for i in keep_indices]
        class_ids = [int(class_ids[i]) for i in keep_indices]

        return boxes, scores, class_ids

    def _extract_predictions(self, outputs):
        if not outputs:
            return np.empty((0, 0), dtype=np.float32)

        pred = np.asarray(outputs[0])
        pred = np.squeeze(pred)

        if pred.ndim == 1:
            pred = pred.reshape(1, -1)

        if pred.ndim != 2:
            raise RuntimeError(f"不支持的 ONNX 输出维度: {pred.shape}")

        # YOLOv8/v11 输出格式为 (4+num_classes, num_boxes)，YOLOv5 为 (5+num_classes, num_boxes)。
        # 最小通道数: 4(bbox)+1(class)=5。使用范围判断 >=5，适配任意类别数的 YOLO 变体。
        # 若 shape[0]（通道数）< shape[1]（框数），说明需要转置为每行一个框。
        if pred.shape[0] < pred.shape[1] and pred.shape[0] >= 5:
            pred = pred.T

        return pred.astype(np.float32)

    def _looks_like_end2end_output(self, predictions):
        sample = predictions[: min(len(predictions), 100)]
        if sample.size == 0:
            return False

        class_values = sample[:, 5]
        class_like = np.all(np.isclose(class_values, np.round(class_values), atol=1e-4))
        class_in_range = np.all((class_values >= 0) & (class_values <= 1))
        xyxy_like = np.mean((sample[:, 2] > sample[:, 0]) & (sample[:, 3] > sample[:, 1])) > 0.8
        return bool(class_like and class_in_range and xyxy_like)

    def _scale_xyxy_to_original(self, xyxy, image_shape, preprocess_info):
        image_h, image_w = image_shape
        scale = preprocess_info["scale"]
        pad_x = preprocess_info["pad_x"]
        pad_y = preprocess_info["pad_y"]

        x1, y1, x2, y2 = [float(v) for v in xyxy]
        x1 = (x1 - pad_x) / scale
        y1 = (y1 - pad_y) / scale
        x2 = (x2 - pad_x) / scale
        y2 = (y2 - pad_y) / scale

        x1 = int(np.clip(round(x1), 0, image_w - 1))
        y1 = int(np.clip(round(y1), 0, image_h - 1))
        x2 = int(np.clip(round(x2), 0, image_w - 1))
        y2 = int(np.clip(round(y2), 0, image_h - 1))
        return [x1, y1, x2, y2]

    def _nms(self, boxes, scores):
        if not boxes:
            return []

        nms_boxes = []
        for x1, y1, x2, y2 in boxes:
            nms_boxes.append([x1, y1, max(0, x2 - x1), max(0, y2 - y1)])

        indices = cv2.dnn.NMSBoxes(
            nms_boxes,
            [float(s) for s in scores],
            self.conf_threshold,
            self.iou_threshold,
        )
        if len(indices) == 0:
            return []

        return np.array(indices).reshape(-1).tolist()

    def decorate_image(self, image, overlay_info: dict | None = None):
        """绘制结果图的信息叠加层（检测框和标签已在infer中绘制）"""
        # image 此时已经是缩放后的图片（infer中处理过了）
        # 直接绘制 overlay，不再缩放
        return self._draw_overlay(image, overlay_info, self._overlay_color(overlay_info), allow_resize=False)

    def _overlay_color(self, overlay_info: dict | None):
        judge_result = str((overlay_info or {}).get("judgeResult", "")).upper()
        if judge_result == "NG":
            return (0, 0, 255)
        return (0, 255, 0)

    def _draw_detections(self, image, boxes, scores, class_ids):
        orig_h, orig_w = image.shape[:2]

        # 最大边不超过1280，等比例缩放，不填充
        max_side = 1280
        if max(orig_h, orig_w) > max_side:
            scale = max_side / max(orig_h, orig_w)
        else:
            scale = 1.0
        new_w = int(orig_w * scale)
        new_h = int(orig_h * scale)
        if scale < 1.0:
            vis_image = cv2.resize(image, (new_w, new_h), interpolation=cv2.INTER_AREA)
        else:
            vis_image = image.copy()

        green = (0, 255, 0)
        labels = []
        line_width = max(1, int(5 * scale))

        for box, score, class_id in zip(boxes, scores, class_ids):
            x1 = int(box[0] * scale)
            y1 = int(box[1] * scale)
            x2 = int(box[2] * scale)
            y2 = int(box[3] * scale)
            class_name = self.CLASS_NAMES.get(class_id, str(class_id))
            label = f"{class_name} {score:.2f}"

            cv2.rectangle(vis_image, (x1, y1), (x2, y2), green, line_width)
            labels.append((label, x1, y1, x2, y2))

        return vis_image

    def _run_back_fin_spot_detection(self, image, camera_id: int | None, logic_config: dict | None) -> dict:
        config = self._get_back_fin_spot_config(camera_id, logic_config)
        if not config.get("enabled", False):
            return {"enabled": False, "count": 0, "total_count": 0, "spots": [], "ng_area": 0, "cost_ms": 0}

        t0 = time.perf_counter()
        try:
            resized, scale = _resize_long_side(image, int(config["resize_long_side"]))
            ng_area_scaled = _scale_area(config["ng_area"], scale)
            min_area_scaled = min(_scale_area(config["min_area"], scale), ng_area_scaled)
            detector = BackFinSpotDetector(
                residual_threshold=int(config["residual_threshold"]),
                min_area=min_area_scaled,
                max_area=_scale_area(config["max_area"], scale),
                min_gray_max=int(config["min_gray_max"]),
                min_residual_mean=float(config["min_residual_mean"]),
                min_residual_max=int(config["min_residual_max"]),
                min_fan_overlap=float(config["min_fan_overlap"]),
                min_score=float(config["min_score"]),
                max_detections=int(config["max_detections"]),
                fan_mask_left_cut=_scale_int(config["fan_mask_left_cut"], scale),
                fan_mask_right_cut=_scale_int(config["fan_mask_right_cut"], scale),
                fan_mask_bottom_cut=_scale_int(config["fan_mask_bottom_cut"], scale),
                flood_fill_lo_diff=int(config["flood_fill_lo_diff"]),
                flood_fill_up_diff=int(config["flood_fill_up_diff"]),
            )
            detections, _ = detector.detect(resized)
            ng_detections = [det for det in detections if det.area >= ng_area_scaled]
            spots = [
                self._back_fin_spot_to_original(
                    det,
                    scale,
                    image.shape[:2],
                    padding=int(config.get("box_padding", 0)),
                )
                for det in ng_detections
            ]
            spots, ignored_spots = self._filter_spots_by_ignore_boxes(
                spots,
                config.get("ignore_boxes", []),
            )
            return {
                "enabled": True,
                "count": len(spots),
                "total_count": len(detections),
                "spots": spots,
                "boxes": [spot["box"] for spot in spots],
                "ignored_by_region": ignored_spots,
                "judge_result": "NG" if spots else "OK",
                "ng_area": int(config["ng_area"]),
                "cost_ms": int((time.perf_counter() - t0) * 1000),
            }
        except Exception as exc:
            self.logger.warning(f"相机 {camera_id} 倒片检测异常: {exc}")
            return {
                "enabled": True,
                "count": 0,
                "total_count": 0,
                "spots": [],
                "boxes": [],
                "judge_result": "ERROR",
                "ng_area": int(config["ng_area"]),
                "cost_ms": int((time.perf_counter() - t0) * 1000),
                "error": str(exc),
            }

    def _get_back_fin_spot_config(self, camera_id: int | None, logic_config: dict | None) -> dict:
        config = dict(self.back_fin_defaults)
        if int(camera_id or 0) != 2:
            config["enabled"] = False
            return config

        camera_rule = self._get_camera_rule(logic_config, camera_id)
        user_config = dict(camera_rule.get("back_fin_spot", {}) or {})
        config.update(user_config)
        if "ng_area" not in user_config:
            config["ng_area"] = user_config.get(
                "area_threshold",
                user_config.get("ng_min_area", user_config.get("min_area", config["ng_area"])),
            )
        config["enabled"] = bool(config.get("enabled", False))
        return config

    @staticmethod
    def _get_camera_rule(logic_config: dict | None, camera_id: int | None) -> dict:
        if camera_id is None:
            return {}
        camera_rules = (logic_config or {}).get("camera_rules", {})
        return camera_rules.get(camera_id) or camera_rules.get(str(camera_id)) or {}

    @staticmethod
    def _back_fin_spot_to_original(spot: BackFinSpot, scale: float, image_shape, padding: int = 0) -> dict:
        if scale <= 0:
            scale = 1.0
        image_h, image_w = image_shape
        x1, y1, x2, y2 = spot.box
        box = [
            int(round(x1 / scale)) - padding,
            int(round(y1 / scale)) - padding,
            int(round(x2 / scale)) + padding,
            int(round(y2 / scale)) + padding,
        ]
        box[0] = max(0, min(box[0], image_w - 1))
        box[1] = max(0, min(box[1], image_h - 1))
        box[2] = max(0, min(box[2], image_w - 1))
        box[3] = max(0, min(box[3], image_h - 1))
        return {
            "box": box,
            "area": int(round(spot.area / (scale * scale))),
        }

    @classmethod
    def _filter_spots_by_ignore_boxes(cls, spots: list[dict], ignore_boxes: list) -> tuple[list[dict], list[dict]]:
        if not spots or not ignore_boxes:
            return spots, []

        valid_ignore_boxes = []
        for box in ignore_boxes:
            if not isinstance(box, (list, tuple)) or len(box) < 4:
                continue
            valid_ignore_boxes.append([float(value) for value in box[:4]])

        if not valid_ignore_boxes:
            return spots, []

        kept = []
        ignored = []
        for spot in spots:
            spot_box = spot.get("box", [])
            if any(cls._box_overlap_ratio(spot_box, ignore_box) > 0 for ignore_box in valid_ignore_boxes):
                ignored.append(spot)
            else:
                kept.append(spot)

        return kept, ignored

    @staticmethod
    def _box_overlap_ratio(box_a, box_b) -> float:
        if len(box_a) < 4 or len(box_b) < 4:
            return 0.0

        ax1, ay1, ax2, ay2 = [float(v) for v in box_a[:4]]
        bx1, by1, bx2, by2 = [float(v) for v in box_b[:4]]

        inter_w = max(0.0, min(ax2, bx2) - max(ax1, bx1))
        inter_h = max(0.0, min(ay2, by2) - max(ay1, by1))
        inter_area = inter_w * inter_h
        if inter_area <= 0:
            return 0.0

        area_a = max(0.0, ax2 - ax1) * max(0.0, ay2 - ay1)
        if area_a <= 0:
            return 0.0

        return inter_area / area_a

    @staticmethod
    def _draw_back_fin_spots(vis_image, spots: list[dict], original_shape):
        if not spots:
            return vis_image

        orig_h, orig_w = original_shape
        if orig_h <= 0 or orig_w <= 0:
            return vis_image

        scale_x = vis_image.shape[1] / float(orig_w)
        scale_y = vis_image.shape[0] / float(orig_h)
        line_width = max(2, int(round(4 * min(scale_x, scale_y))))

        for spot in spots:
            x1, y1, x2, y2 = spot.get("box", [0, 0, 0, 0])
            sx1 = int(round(x1 * scale_x))
            sy1 = int(round(y1 * scale_y))
            sx2 = int(round(x2 * scale_x))
            sy2 = int(round(y2 * scale_y))
            cv2.rectangle(vis_image, (sx1, sy1), (sx2, sy2), (0, 0, 255), line_width)
        return vis_image

    def _draw_detection_labels_inline(self, image, labels, color):
        """在已缩放的图片上绘制标签（优化版：用局部PIL叠加替代全图PIL转换）"""
        image_h, image_w = image.shape[:2]
        avoid_boxes = [tuple(map(int, item[1:5])) for item in labels if len(item) >= 5]
        occupied = []

        if Image is None or ImageDraw is None or ImageFont is None or self.label_font is None:
            font_scale = 1.35 if len(labels) >= 12 else 1.65
            thickness = 4 if len(labels) >= 12 else 5
            padding_x = 10
            padding_y = 8
            gap = 8

            for label, x1, y1, x2, y2 in labels:
                safe_label = label.encode("ascii", errors="ignore").decode("ascii")
                if not safe_label:
                    safe_label = str(label)
                (text_w, text_h), baseline = cv2.getTextSize(
                    safe_label,
                    cv2.FONT_HERSHEY_SIMPLEX,
                    font_scale,
                    thickness,
                )
                label_w = text_w + padding_x * 2
                label_h = text_h + baseline + padding_y * 2
                bg_box = self._choose_label_box(
                    label_w,
                    label_h,
                    (x1, y1, x2, y2),
                    (image_w, image_h),
                    occupied,
                    avoid_boxes,
                    gap,
                )
                occupied.append(bg_box)

                cv2.rectangle(image, (bg_box[0], bg_box[1]), (bg_box[2], bg_box[3]), (0, 0, 0), -1)
                cv2.rectangle(image, (bg_box[0], bg_box[1]), (bg_box[2], bg_box[3]), color, 2)
                cv2.putText(
                    image,
                    safe_label,
                    (bg_box[0] + padding_x, bg_box[1] + padding_y + text_h),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    font_scale,
                    color,
                    thickness,
                    cv2.LINE_AA,
                )
            return image

        color_rgb = (int(color[2]), int(color[1]), int(color[0]))
        font = self._compact_label_font(len(labels))
        padding_x = 10
        padding_y = 8
        gap = 8

        # 创建临时绘制对象用于文字测量
        dummy_pil = Image.new("RGBA", (1, 1), (0, 0, 0, 0))
        dummy_draw = ImageDraw.Draw(dummy_pil)

        # 预计算所有标签框和文字位置
        label_boxes = []
        text_poses = []
        for label, x1, y1, x2, y2 in labels:
            text_bbox = dummy_draw.textbbox((0, 0), label, font=font)
            text_w = text_bbox[2] - text_bbox[0]
            text_h = text_bbox[3] - text_bbox[1]
            label_w = text_w + padding_x * 2
            label_h = text_h + padding_y * 2
            bg_box = self._choose_label_box(
                label_w,
                label_h,
                (x1, y1, x2, y2),
                (image_w, image_h),
                occupied,
                avoid_boxes,
                gap,
            )
            occupied.append(bg_box)
            text_x = bg_box[0] + padding_x - text_bbox[0]
            text_y = bg_box[1] + padding_y - text_bbox[1]
            label_boxes.append(bg_box)
            text_poses.append((text_x, text_y, label))

        if not label_boxes:
            return image

        # 计算所有标签的整体边界框
        all_x1 = min(b[0] for b in label_boxes)
        all_y1 = min(b[1] for b in label_boxes)
        all_x2 = max(b[2] for b in label_boxes)
        all_y2 = max(b[3] for b in label_boxes)

        # 只在标签区域创建局部PIL叠加层，避免整图PIL转换
        region_w = all_x2 - all_x1
        region_h = all_y2 - all_y1
        # 截取原图对应区域作为背景
        region_bgr = image[all_y1:all_y2, all_x1:all_x2].copy()
        region_rgba = cv2.cvtColor(region_bgr, cv2.COLOR_BGR2RGBA)

        pil_region = Image.fromarray(region_rgba, "RGBA")
        overlay_layer = Image.new("RGBA", pil_region.size, (0, 0, 0, 0))
        overlay_draw = ImageDraw.Draw(overlay_layer)

        for i, bg_box in enumerate(label_boxes):
            # 框坐标相对于region的偏移
            rx1 = bg_box[0] - all_x1
            ry1 = bg_box[1] - all_y1
            rx2 = bg_box[2] - all_x1
            ry2 = bg_box[3] - all_y1

            # 绘制半透明背景
            overlay_draw.rectangle([rx1, ry1, rx2, ry2], fill=(0, 0, 0, 145), outline=(*color_rgb, 220), width=2)

            # 绘制文字
            text_x, text_y, label_text = text_poses[i]
            overlay_draw.text((text_x - all_x1, text_y - all_y1), label_text, font=font, fill=color_rgb)

        # 将叠加层合成到区域上
        pil_region = Image.alpha_composite(pil_region, overlay_layer)
        # 转回BGR写回原图
        region_result = cv2.cvtColor(np.array(pil_region.convert("RGB")), cv2.COLOR_RGB2BGR)
        image[all_y1:all_y2, all_x1:all_x2] = region_result

        return image

    def _compact_label_font(self, label_count):
        if label_count >= 12:
            return self.label_font_small or self.label_font
        if label_count >= 6:
            return self.label_font_medium or self.label_font
        return self.label_font

    def _choose_label_box(self, label_w, label_h, box, image_size, occupied, avoid_boxes, gap):
        image_w, image_h = image_size
        x1, y1, x2, y2 = [int(v) for v in box]
        center_x = (x1 + x2) // 2
        current_box = (x1, y1, x2, y2)
        other_boxes = [rect for rect in avoid_boxes if tuple(rect) != current_box]
        candidates = []

        for step in range(2):
            offset = step * (label_h // 2 + gap)
            candidates.extend(
                [
                    (x1, y1 - gap - label_h - offset, x1 + label_w, y1 - gap - offset),
                    (x2 - label_w, y1 - gap - label_h - offset, x2, y1 - gap - offset),
                    (
                        center_x - label_w // 2,
                        y1 - gap - label_h - offset,
                        center_x + label_w // 2,
                        y1 - gap - offset,
                    ),
                    (x1, y2 + gap + offset, x1 + label_w, y2 + gap + offset + label_h),
                    (x2 - label_w, y2 + gap + offset, x2, y2 + gap + offset + label_h),
                    (
                        center_x - label_w // 2,
                        y2 + gap + offset,
                        center_x + label_w // 2,
                        y2 + gap + offset + label_h,
                    ),
                ]
            )

        for step in range(2):
            offset = step * (label_h // 2 + gap)
            candidates.extend(
                [
                    (x1 - gap - label_w, y1 + offset, x1 - gap, y1 + offset + label_h),
                    (x2 + gap, y1 + offset, x2 + gap + label_w, y1 + offset + label_h),
                    (x1 - gap - label_w, y2 - label_h - offset, x1 - gap, y2 - offset),
                    (x2 + gap, y2 - label_h - offset, x2 + gap + label_w, y2 - offset),
                ]
            )

        candidates.extend(
            [
                (x1, y1, x1 + label_w, y1 + label_h),
                (x2 - label_w, y1, x2, y1 + label_h),
                (x1, y2 - label_h, x1 + label_w, y2),
                (x2 - label_w, y2 - label_h, x2, y2),
            ]
        )

        best_box = None
        best_score = None
        seen = set()
        label_area = max(1, label_w * label_h)
        for index, candidate in enumerate(candidates):
            clamped = self._clamp_rect(candidate, image_w, image_h)
            if clamped in seen:
                continue
            seen.add(clamped)

            occupied_overlap = sum(self._rect_overlap_area(clamped, rect) for rect in occupied)
            current_overlap = self._rect_overlap_area(clamped, current_box)
            other_box_overlap = sum(self._rect_overlap_area(clamped, rect) for rect in other_boxes)
            gap_distance = self._rect_gap_distance(clamped, current_box)
            center_distance = abs((clamped[0] + clamped[2]) / 2 - center_x)
            score = (
                (current_overlap / label_area) * 1200
                + (occupied_overlap / label_area) * 700
                + (other_box_overlap / label_area) * 120
                + gap_distance * 4
                + center_distance * 0.08
                + index * 0.05
            )
            if best_score is None or score < best_score:
                best_score = score
                best_box = clamped

        return best_box or self._clamp_rect(
            (x1, y1 - gap - label_h, x1 + label_w, y1 - gap),
            image_w,
            image_h,
        )

    def _clamp_rect(self, rect, image_w, image_h):
        x1, y1, x2, y2 = [int(round(v)) for v in rect]
        rect_w = max(1, x2 - x1)
        rect_h = max(1, y2 - y1)

        if rect_w >= image_w:
            x1 = 0
            x2 = image_w
        else:
            x1 = max(0, min(x1, image_w - rect_w))
            x2 = x1 + rect_w

        if rect_h >= image_h:
            y1 = 0
            y2 = image_h
        else:
            y1 = max(0, min(y1, image_h - rect_h))
            y2 = y1 + rect_h

        return (x1, y1, x2, y2)

    def _rect_gap_distance(self, rect_a, rect_b):
        horizontal = max(rect_b[0] - rect_a[2], rect_a[0] - rect_b[2], 0)
        vertical = max(rect_b[1] - rect_a[3], rect_a[1] - rect_b[3], 0)
        return horizontal + vertical

    def _rect_overlap_area(self, rect_a, rect_b):
        left = max(rect_a[0], rect_b[0])
        top = max(rect_a[1], rect_b[1])
        right = min(rect_a[2], rect_b[2])
        bottom = min(rect_a[3], rect_b[3])
        if right <= left or bottom <= top:
            return 0
        return (right - left) * (bottom - top)

    def _mock_infer(self, image, start_time):
        h, w = image.shape[:2]
        x1 = int(w * 0.3)
        y1 = int(h * 0.3)
        x2 = int(w * 0.6)
        y2 = int(h * 0.6)

        boxes = [[x1, y1, x2, y2]]
        scores = [0.95]
        class_ids = [0]
        vis_image = self._draw_detections(image, boxes, scores, class_ids)

        infer_ms = int((time.perf_counter() - start_time) * 1000)

        return {
            "boxes": boxes,
            "scores": scores,
            "class_ids": class_ids,
            "vis_image": vis_image,
            "infer_cost_ms": infer_ms,
            "infer_detail_ms": {
                "preprocess": 0,
                "onnxRun": 0,
                "postprocess": 0,
                "draw": 0,
                "total": infer_ms,
            },
        }

    def _draw_overlay(self, image, overlay_info: dict | None, color, allow_resize=True):
        if not overlay_info:
            return image

        lines = self._build_overlay_lines(overlay_info)
        if not lines:
            return image

        # 记录原始尺寸
        orig_h, orig_w = image.shape[:2]

        # 优化：如果图片太大且允许缩放，先缩放绘制
        max_draw_size = 1920
        scale = 1.0
        if allow_resize and max(orig_h, orig_w) > max_draw_size:
            scale = max_draw_size / max(orig_h, orig_w)
            new_w = int(orig_w * scale)
            new_h = int(orig_h * scale)
            image = cv2.resize(image, (new_w, new_h), interpolation=cv2.INTER_AREA)

        if Image is None or ImageDraw is None or ImageFont is None:
            box_x1, box_y1 = 40, 40
            box_x2, box_y2 = 1700, 40 + max(1, len(lines)) * 100 + 50
            cv2.rectangle(image, (box_x1, box_y1), (box_x2, box_y2), (0, 0, 0), -1)
            cv2.rectangle(image, (box_x1, box_y1), (box_x2, box_y2), color, 3)
            y = 110
            for line in lines:
                cv2.putText(
                    image,
                    line.encode("ascii", errors="ignore").decode("ascii"),
                    (60, y),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    3.2 * scale,
                    color,
                    int(8 * scale),
                    cv2.LINE_AA,
                )
                y += int(100 * scale)
            return image

        color_rgb = (int(color[2]), int(color[1]), int(color[0]))
        outline_rgba = (*color_rgb, 220)

        # ---- 优化: 使用局部PIL替代全图PIL转换 ----
        # 先测量文字获取所有行的包围盒
        dummy_pil = Image.new("RGBA", (1, 1), (0, 0, 0, 0))
        dummy_draw = ImageDraw.Draw(dummy_pil)
        x = 30
        y = 5
        line_gap = 14
        padding_x = 24
        padding_top = 4
        padding_bottom = 24

        line_boxes = []
        for line in lines:
            bbox = dummy_draw.textbbox((x, y), line, font=self.overlay_font)
            line_boxes.append(bbox)
            text_h = bbox[3] - bbox[1]
            y += text_h + line_gap

        if not line_boxes:
            return image

        left = min(b[0] for b in line_boxes) - padding_x
        top = min(b[1] for b in line_boxes) - padding_top
        right = max(b[2] for b in line_boxes) + padding_x
        bottom = max(b[3] for b in line_boxes) + padding_bottom

        # 截取原图对应局部区域
        region_x1 = max(0, left)
        region_y1 = max(0, top)
        region_x2 = min(image.shape[1], right)
        region_y2 = min(image.shape[0], bottom)
        region_w = region_x2 - region_x1
        region_h = region_y2 - region_y1

        if region_w <= 0 or region_h <= 0:
            return image

        # 提取局部BGR区域并转为RGBA
        region_bgr = image[region_y1:region_y2, region_x1:region_x2].copy()
        region_rgba = cv2.cvtColor(region_bgr, cv2.COLOR_BGR2RGBA)
        pil_region = Image.fromarray(region_rgba, "RGBA")

        # 创建叠加层（仅局部大小）
        overlay = Image.new("RGBA", pil_region.size, (0, 0, 0, 0))
        overlay_draw = ImageDraw.Draw(overlay)

        # 绘制圆角矩形背景（坐标相对于region）
        r_left = left - region_x1
        r_top = top - region_y1
        r_right = right - region_x1
        r_bottom = bottom - region_y1

        overlay_draw.rounded_rectangle(
            [r_left, r_top, r_right, r_bottom],
            radius=18,
            fill=(0, 0, 0, 150),
            outline=outline_rgba,
            width=3,
        )

        # 绘制文字（使用line_boxes中已计算的位置）
        for i, bbox in enumerate(line_boxes):
            overlay_draw.text(
                (bbox[0] - region_x1, bbox[1] - region_y1), lines[i], font=self.overlay_font, fill=color_rgb
            )

        # 合成到局部区域
        pil_region = Image.alpha_composite(pil_region, overlay)
        region_result = cv2.cvtColor(np.array(pil_region.convert("RGB")), cv2.COLOR_RGB2BGR)
        image[region_y1:region_y2, region_x1:region_x2] = region_result

        return image

    def _build_overlay_lines(self, overlay_info: dict) -> list:
        lines = []
        camera_id = overlay_info.get("cameraId")
        judge_result = overlay_info.get("judgeResult")
        barcode = overlay_info.get("barcode")
        timestamp = overlay_info.get("timestamp")
        screw_count = overlay_info.get("screwCount")
        logo_count = overlay_info.get("logoCount")
        nameplate_count = overlay_info.get("nameplateCount")
        switch_count = overlay_info.get("switchCount")
        screw_required = overlay_info.get("screwRequired")
        logo_required = overlay_info.get("logoRequired")
        nameplate_required = overlay_info.get("nameplateRequired")
        switch_required = overlay_info.get("switchRequired")
        image_size = overlay_info.get("imageSize", {})
        ng_items = overlay_info.get("ngItems", [])

        if judge_result:
            lines.append(f"判定: {self._to_display_judge(judge_result)}")
        if screw_required is not None:
            lines.append(f"螺丝: {screw_count}/{screw_required}")
        if logo_required is not None:
            lines.append(f"商标: {logo_count}/{logo_required}")
        if nameplate_required is not None:
            lines.append(f"铭牌: {nameplate_count}/{nameplate_required}")
        if switch_required is not None:
            lines.append(f"开关: {switch_count}/{switch_required}")

        if ng_items:
            ng_text = "不良项: " + "、".join(
                f"{self._to_display_name(item.get('name'))} {item.get('actual')}/{item.get('required')}"
                for item in ng_items
            )
            lines.append(ng_text)

        return lines

    def _to_display_judge(self, judge_result):
        if judge_result == "OK":
            return "良品"
        if judge_result == "NG":
            return "不良"
        if judge_result == "SKIP":
            return "跳过"
        if judge_result == "ERROR":
            return "异常"
        return str(judge_result)

    def _to_display_name(self, name):
        if name == "screw":
            return "螺丝"
        if name == "logo":
            return "商标"
        if name == "nameplate":
            return "铭牌"
        if name == "switch":
            return "开关"
        if name == "back_fin_spot":
            return "倒片"
        return str(name)

    def _load_font(self, size):
        if ImageFont is None:
            return None

        candidates = [
            r"C:\Windows\Fonts\msyh.ttc",
            r"C:\Windows\Fonts\simhei.ttf",
            r"C:\Windows\Fonts\simkai.ttf",
        ]

        for font_path in candidates:
            if os.path.exists(font_path):
                try:
                    return ImageFont.truetype(font_path, size)
                except Exception:
                    continue

        try:
            return ImageFont.load_default()
        except Exception:
            return None


class DualModelDetector:
    """串联双模型检测器：先跑其他类模型，再跑螺丝模型，合并结果"""

    UNIFIED_CLASS_NAMES = {
        0: "商标",
        1: "螺丝",
        2: "铭牌",
        3: "开关",
    }

    def __init__(self, model_config: dict):
        self.logger = get_logger()
        self.providers = model_config.get("providers")
        self.back_fin_defaults = dict(BACK_FIN_DEFAULTS)

        screw_config = dict(model_config.get("screw", {}))
        other_config = dict(model_config.get("other", {}))

        # 将 path 映射为 model_path（YoloOnnxDetector 需要 model_path 字段）
        if "path" in screw_config:
            screw_config["model_path"] = screw_config.pop("path")
        if "path" in other_config:
            other_config["model_path"] = other_config.pop("path")

        # 注入 providers
        screw_config["providers"] = self.providers
        other_config["providers"] = self.providers

        # class_mapping 从配置读取，默认各模型内部 class_id=0 映射到统一 ID=0
        self.screw_class_mapping = self._parse_mapping(screw_config.pop("class_mapping", {0: 1}))
        self.other_class_mapping = self._parse_mapping(other_config.pop("class_mapping", {0: 0, 1: 2, 2: 3}))

        self.logger.info("初始化螺丝检测模型...")
        self.screw_detector = YoloOnnxDetector(screw_config)
        self.screw_detector.CLASS_NAMES = {0: "螺丝"}  # 螺丝模型仅有螺丝类

        self.logger.info("初始化其他类检测模型...")
        self.other_detector = YoloOnnxDetector(other_config)
        self.other_detector.CLASS_NAMES = {0: "商标", 1: "铭牌", 2: "开关"}  # 其他模型有3类

        # 复用 other_detector 的绘制能力和字体
        self.overlay_font = self.other_detector.overlay_font
        self.label_font = self.other_detector.label_font
        self.label_font_medium = self.other_detector.label_font_medium
        self.label_font_small = self.other_detector.label_font_small

    @staticmethod
    def _parse_mapping(mapping: dict) -> dict:
        return {int(k): int(v) for k, v in mapping.items()}

    def infer(self, image, camera_id: int | None = None, logic_config: dict | None = None):
        """串联推理：先跑 other 模型，再跑 screw 模型，合并结果"""
        t_start = time.perf_counter()

        back_fin_future = None
        back_fin_executor = None
        back_fin_result = {"enabled": False, "count": 0, "spots": [], "boxes": [], "judge_result": "OK", "cost_ms": 0}
        back_fin_config = self.other_detector._get_back_fin_spot_config(camera_id, logic_config)
        if back_fin_config.get("enabled", False):
            back_fin_executor = ThreadPoolExecutor(max_workers=1)
            back_fin_future = back_fin_executor.submit(
                self.other_detector._run_back_fin_spot_detection,
                image,
                camera_id,
                logic_config,
            )

        # 先跑其他类模型
        try:
            other_result = self.other_detector.infer(image)

            # 再跑螺丝模型
            screw_result = self.screw_detector.infer(image)
        finally:
            if back_fin_executor is not None:
                back_fin_executor.shutdown(wait=False)

        # 合并结果：映射 class_id 并合并
        merged_boxes = []
        merged_scores = []
        merged_class_ids = []

        # 添加其他类结果（映射 class_id）
        for box, score, class_id in zip(
            other_result["boxes"], other_result["scores"], other_result["class_ids"]
        ):
            unified_id = self.other_class_mapping.get(int(class_id), int(class_id))
            merged_boxes.append(box)
            merged_scores.append(score)
            merged_class_ids.append(unified_id)

        # 添加螺丝结果（映射 class_id）
        for box, score, class_id in zip(
            screw_result["boxes"], screw_result["scores"], screw_result["class_ids"]
        ):
            unified_id = self.screw_class_mapping.get(int(class_id), int(class_id))
            merged_boxes.append(box)
            merged_scores.append(score)
            merged_class_ids.append(unified_id)

        # 按类别分组执行 NMS，避免不同类别相互遮挡时被错误滤除
        if merged_boxes:
            from collections import defaultdict
            class_groups = defaultdict(lambda: ([], [], []))  # boxes, scores, orig_indices

            for i, (box, score, cid) in enumerate(zip(merged_boxes, merged_scores, merged_class_ids)):
                class_groups[cid][0].append(box)
                class_groups[cid][1].append(score)
                class_groups[cid][2].append(i)

            keep_indices = []
            for cid, (cls_boxes, cls_scores, cls_indices) in class_groups.items():
                nms_keep = self.other_detector._nms(cls_boxes, cls_scores)
                for k in nms_keep:
                    keep_indices.append(cls_indices[k])

            keep_indices.sort()  # 保持原始顺序
            merged_boxes = [merged_boxes[i] for i in keep_indices]
            merged_scores = [round(float(merged_scores[i]), 4) for i in keep_indices]
            merged_class_ids = [int(merged_class_ids[i]) for i in keep_indices]

        # 绘制统一的可视化结果图
        vis_image = self._draw_detections(image, merged_boxes, merged_scores, merged_class_ids)
        if back_fin_future is not None:
            back_fin_result = back_fin_future.result()
        if back_fin_result.get("spots"):
            vis_image = self.other_detector._draw_back_fin_spots(vis_image, back_fin_result["spots"], image.shape[:2])

        total_ms = int((time.perf_counter() - t_start) * 1000)
        infer_cost_ms = other_result.get("infer_cost_ms", 0) + screw_result.get("infer_cost_ms", 0)

        return {
            "boxes": merged_boxes,
            "scores": merged_scores,
            "class_ids": merged_class_ids,
            "vis_image": vis_image,
            "infer_cost_ms": total_ms,
            "back_fin_spot_enabled": back_fin_result.get("enabled", False),
            "back_fin_spot_count": back_fin_result.get("count", 0),
            "back_fin_spot_judge_result": back_fin_result.get("judge_result", "OK"),
            "back_fin_spot_boxes": back_fin_result.get("boxes", []),
            "back_fin_spots": back_fin_result.get("spots", []),
            "back_fin_spot_ignored_by_region": back_fin_result.get("ignored_by_region", []),
            "back_fin_spot_ng_area": back_fin_result.get("ng_area", 0),
            "back_fin_spot_error": back_fin_result.get("error", ""),
            "infer_detail_ms": {
                "other": other_result.get("infer_cost_ms", 0),
                "screw": screw_result.get("infer_cost_ms", 0),
                "backFinSpot": back_fin_result.get("cost_ms", 0),
                "total": total_ms,
            },
        }

    def decorate_image(self, image, overlay_info: dict | None = None):
        """委托给 other_detector 的 decorate_image 方法"""
        return self.other_detector.decorate_image(image, overlay_info)

    def _draw_detections(self, image, boxes, scores, class_ids):
        """绘制检测框和标签（复用 other_detector 的绘制逻辑）"""
        orig_h, orig_w = image.shape[:2]
        max_side = 1280
        if max(orig_h, orig_w) > max_side:
            scale = max_side / max(orig_h, orig_w)
        else:
            scale = 1.0
        new_w = int(orig_w * scale)
        new_h = int(orig_h * scale)
        if scale < 1.0:
            vis_image = cv2.resize(image, (new_w, new_h), interpolation=cv2.INTER_AREA)
        else:
            vis_image = image.copy()

        green = (0, 255, 0)
        labels = []
        line_width = max(1, int(5 * scale))

        for box, score, class_id in zip(boxes, scores, class_ids):
            x1 = int(box[0] * scale)
            y1 = int(box[1] * scale)
            x2 = int(box[2] * scale)
            y2 = int(box[3] * scale)
            class_name = self.UNIFIED_CLASS_NAMES.get(class_id, str(class_id))
            label = f"{class_name} {score:.2f}"

            cv2.rectangle(vis_image, (x1, y1), (x2, y2), green, line_width)
            labels.append((label, x1, y1, x2, y2))

        return vis_image
