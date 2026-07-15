from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime

from inference.judge import get_ng_items, judge_result
from storage.image_saver import ImageSaver
from storage.path_manager import PathManager
from utils.logger import get_logger
from utils.timer import StageTimer
import cv2
import numpy as np

class DetectService:
    DEFAULT_RESULT_VERSION = "2.0.0"
    CAPTURE_ONLY_CAMERA_IDS = {3}
    LOGO_CLASS_ID = 0
    SCREW_CLASS_ID = 1
    NAMEPLATE_CLASS_ID = 2
    SWITCH_CLASS_ID = 3

    def __init__(self, config: dict, camera, detector):
        self.config = config
        self.cameras = list(camera) if isinstance(camera, (list, tuple)) else [camera]
        self.detector = detector
        self.logger = get_logger()
        self.base_output_root = config["save"].get("output_root", "./output")
        self.path_manager = PathManager(self.base_output_root)
        self.image_saver = ImageSaver()

    def handle_detect(self, barcode: str, save_dir: str = "") -> dict:
        timer = StageTimer()

        try:
            # 如果指定了save_dir，覆盖output_root
            if save_dir:
                self.path_manager = PathManager(save_dir)
                self.logger.info(f"使用指定存图目录: {save_dir}")
            
            paths = self.path_manager.build_paths(barcode)
            camera_results = self._process_all_cameras(paths)
            timer.mark("cameras")

            timestamp = self._current_timestamp()
            failed_results = [item for item in camera_results if item.get("error")]
            total_screw_count = sum(item.get("screwCount", 0) for item in camera_results)
            total_logo_count = sum(item.get("logoCount", 0) for item in camera_results)
            total_nameplate_count = sum(item.get("nameplateCount", 0) for item in camera_results)
            total_switch_count = sum(item.get("switchCount", 0) for item in camera_results)
            overall_judge = self._judge_overall(camera_results)
            summary_ng_items = self._build_summary_ng_items(camera_results)

            result_json = {
                "barcode": barcode,
                "timestamp": timestamp,
                "version": self._get_result_version(),
                "judgeResult": overall_judge,
                "ngItems": summary_ng_items,
                "cameraCount": len(camera_results),
                "screwCount": total_screw_count,
                "logoCount": total_logo_count,
                "nameplateCount": total_nameplate_count,
                "switchCount": total_switch_count,
                "cameras": camera_results,
                "costMs": {
                    **timer.get_cost(),
                    "total": timer.total_ms(),
                },
            }

            self.image_saver.save_json(result_json, paths["result_json_path"])

            return {
                "code": 0 if not failed_results else 9002,
                "msg": "success" if not failed_results else "部分相机处理失败",
                "cmd": "detect",
                "barcode": barcode,
                "data": {
                    "timestamp": timestamp,
                    "judgeResult": overall_judge,
                    "ngItems": summary_ng_items,
                    "cameraCount": len(camera_results),
                    "screwCount": total_screw_count,
                    "logoCount": total_logo_count,
                    "nameplateCount": total_nameplate_count,
                    "switchCount": total_switch_count,
                    "resultJsonPath": paths["result_json_path"],
                    "cameras": [
                        self._build_response_camera_item(item)
                        for item in camera_results
                    ],
                    "costMs": {
                        **timer.get_cost(),
                        "total": timer.total_ms(),
                    },
                },
            }

        except Exception as e:
            self.logger.error(f"检测流程异常: {e}")
            return {
                "code": 9001,
                "msg": f"检测失败: {e}",
                "cmd": "detect",
                "barcode": barcode,
                "data": {},
            }

    def _process_all_cameras(self, barcode_paths: dict):
        max_workers = min(5, len(self.cameras)) or 1
        results = []

        with ThreadPoolExecutor(max_workers=max_workers) as executor:
            futures = [
                executor.submit(self._process_one_camera, index, camera, barcode_paths)
                for index, camera in enumerate(self.cameras, start=1)
            ]

            for future in as_completed(futures):
                results.append(future.result())

        return sorted(results, key=lambda item: item["cameraId"])

    def _resize_for_save(self, image):
        """将图片缩放到1920x1080用于保存"""
        import cv2
        target_w, target_h = 2560, 1920
        h, w = image.shape[:2]
        # 按比例缩放，适应1920宽度或1080高度
        scale = min(target_w / w, target_h / h)
        if scale < 1.0:
            new_w = int(w * scale)
            new_h = int(h * scale)
            return cv2.resize(image, (new_w, new_h), interpolation=cv2.INTER_AREA)
        return image

    def _process_one_camera(self, camera_id: int, camera, barcode_paths: dict):
        timer = StageTimer()
        camera_paths = self.path_manager.build_camera_paths(barcode_paths, camera_id)

        try:
            image = camera.capture()
            timer.mark("capture")
            image_size = self._get_image_size(image)
            # 始终保存原图（缩放到1920x1080），同步保存后从磁盘读回再推理
            image_resized = self._resize_for_save(image)
            self.image_saver.save_image(image_resized, camera_paths["raw_image_path"])
            timer.mark("save_raw")

            infer_image = cv2.imdecode(np.fromfile(camera_paths["raw_image_path"], dtype=np.uint8), cv2.IMREAD_COLOR)
            if infer_image is None:
                raise RuntimeError(f"读取保存的原图失败: {camera_paths['raw_image_path']}")

            if self._is_capture_only(camera_id):
                return self._build_capture_only_result(
                    camera_id,
                    camera_paths,
                    barcode_paths["barcode"],
                    timer,
                    image_size,
                    image_resized,
                )

            # 进行模型推理（使用从磁盘读回的图像，确保与 Mock 模式完全一致）
            infer_result = self.detector.infer(
                infer_image,
                camera_id=camera_id,
                logic_config=self.config.get("logic", {}),
            )
            timer.mark("infer")
            class_counts = self._count_detection_classes(infer_result["class_ids"])
            back_fin_spot_count = int(infer_result.get("back_fin_spot_count", 0))

            judge = judge_result(
                infer_result["boxes"],
                self.config["logic"],
                camera_id=camera_id,
                class_ids=infer_result["class_ids"],
                spot_count=back_fin_spot_count,
            )
            ng_items = get_ng_items(
                self.config["logic"],
                camera_id=camera_id,
                class_ids=infer_result["class_ids"],
                spot_count=back_fin_spot_count,
            )
            overlay_info = self._build_overlay_info(
                barcode_paths["barcode"],
                camera_id,
                judge,
                ng_items,
                class_counts=class_counts,
                image_size=image_size,
                timestamp=self._current_timestamp(),
            )
            decorated_image = self.detector.decorate_image(infer_result["vis_image"], overlay_info)

            if self.config["save"].get("save_result_image", True):
                self.image_saver.save_image(
                    decorated_image,
                    camera_paths["result_image_path"],
                )
            if judge == "NG":
                self.image_saver.save_image(
                    decorated_image,
                    camera_paths["ng_image_path"],
                )
            timer.mark("save_result")

            result = {
                "cameraId": camera_id,
                "judgeResult": judge,
                "checkItems": self._build_camera_check_items(camera_id),
                "ngItems": ng_items,
                "screwCount": class_counts["screwCount"],
                "logoCount": class_counts["logoCount"],
                "nameplateCount": class_counts["nameplateCount"],
                "switchCount": class_counts["switchCount"],
                "imageSize": image_size,
                "boxes": infer_result["boxes"],
                "scores": infer_result["scores"],
                "classIds": infer_result["class_ids"],
                "cameraRawImagePath": "",
                "inferInputImagePath": "",
                "rawImagePath": camera_paths["raw_image_path"] if self.config["save"].get("save_raw_image", True) else "",
                "resultImagePath": camera_paths["result_image_path"] if self.config["save"].get("save_result_image", True) else "",
                "ngImagePath": camera_paths["ng_image_path"] if judge == "NG" else "",
                "costMs": {
                    **timer.get_cost(),
                    "modelInferOnly": infer_result["infer_cost_ms"],
                    "total": timer.total_ms(),
                },
            }
            if self._has_back_fin_spot_check(camera_id):
                result["backFinSpot"] = {
                    "enabled": infer_result.get("back_fin_spot_enabled", False),
                    "judgeResult": infer_result.get("back_fin_spot_judge_result", "OK"),
                    "count": back_fin_spot_count,
                    "ngArea": infer_result.get("back_fin_spot_ng_area", 0),
                    "boxes": infer_result.get("back_fin_spot_boxes", []),
                    "spots": infer_result.get("back_fin_spots", []),
                }
                if infer_result.get("back_fin_spot_error"):
                    result["backFinSpot"]["error"] = infer_result.get("back_fin_spot_error", "")
            return result

        except Exception as e:
            self.logger.error(f"相机 {camera_id} 检测异常: {e}")
            return {
                "cameraId": camera_id,
                "judgeResult": "ERROR",
                "checkItems": self._build_camera_check_items(camera_id),
                "ngItems": [],
                "screwCount": 0,
                "logoCount": 0,
                "nameplateCount": 0,
                "switchCount": 0,
                "imageSize": {},
                "boxes": [],
                "scores": [],
                "classIds": [],
                "cameraRawImagePath": "",
                "inferInputImagePath": "",
                "rawImagePath": camera_paths["raw_image_path"] if self.config["save"].get("save_raw_image", True) else "",
                "resultImagePath": camera_paths["result_image_path"] if self.config["save"].get("save_result_image", True) else "",
                "ngImagePath": "",
                "costMs": {
                    **timer.get_cost(),
                    "total": timer.total_ms(),
                },
                "error": str(e),
            }

    def _judge_overall(self, camera_results: list) -> str:
        for item in camera_results:
            if item.get("judgeResult") in ("NG", "ERROR"):
                return "NG"
        return "OK"

    def _build_response_camera_item(self, item: dict) -> dict:
        check_items = dict(item.get("checkItems", {}))
        check_items.pop("back_fin_spot", None)
        ng_items = [
            ng_item
            for ng_item in item.get("ngItems", [])
            if str(ng_item.get("name", "")).lower() != "back_fin_spot"
        ]
        result = {
            "cameraId": item["cameraId"],
            "judgeResult": item["judgeResult"],
            "checkItems": check_items,
            "ngItems": ng_items,
            "screwCount": item.get("screwCount", 0),
            "logoCount": item.get("logoCount", 0),
            "nameplateCount": item.get("nameplateCount", 0),
            "switchCount": item.get("switchCount", 0),
            "imageSize": item.get("imageSize", {}),
            "cameraRawImagePath": item.get("cameraRawImagePath", ""),
            "inferInputImagePath": item.get("inferInputImagePath", ""),
            "rawImagePath": item.get("rawImagePath", ""),
            "resultImagePath": item.get("resultImagePath", ""),
            "ngImagePath": item.get("ngImagePath", ""),
            "costMs": item.get("costMs", {}),
            **({"skipReason": item["skipReason"]} if item.get("skipReason") else {}),
            **({"error": item["error"]} if item.get("error") else {}),
        }
        if int(item.get("cameraId", -1)) == 2 and "backFinSpot" in item:
            back_fin_spot = item.get("backFinSpot", {})
            result["backFinSpot"] = {
                "enabled": back_fin_spot.get("enabled", False),
                "judgeResult": back_fin_spot.get("judgeResult", "OK"),
            }
        return result

    def _build_summary_ng_items(self, camera_results: list) -> list:
        summary_items = []

        for item in camera_results:
            if item.get("judgeResult") == "NG":
                summary_items.append({
                    "cameraId": item["cameraId"],
                    "judgeResult": item["judgeResult"],
                    "ngItems": item.get("ngItems", []),
                })
            elif item.get("judgeResult") == "ERROR":
                summary_items.append({
                    "cameraId": item["cameraId"],
                    "judgeResult": item["judgeResult"],
                    "ngItems": [],
                    "error": item.get("error", ""),
                })

        return summary_items

    def _is_capture_only(self, camera_id: int) -> bool:
        return (
            bool(self.config.get("logic", {}).get("capture_only", False))
            or camera_id in self.CAPTURE_ONLY_CAMERA_IDS
        )

    def _build_capture_only_result(self, camera_id: int, camera_paths: dict, barcode: str, timer, image_size: dict, raw_image) -> dict:

        # 对相机3绘制结果图片（判定为 OK）
        result_image_path = ""
        if self.config["save"].get("save_result_image", True) and raw_image is not None:
            # 将图像缩放到与其他相机一致的显示尺寸（max_side=1280），
            # 否则字体会因图像过大而显得很小
            import cv2
            raw_h, raw_w = raw_image.shape[:2]
            max_side = 1280
            if max(raw_h, raw_w) > max_side:
                scale = max_side / max(raw_h, raw_w)
                display_image = cv2.resize(raw_image, (int(raw_w * scale), int(raw_h * scale)), interpolation=cv2.INTER_AREA)
            else:
                display_image = raw_image
            overlay_info = {
                "barcode": barcode,
                "cameraId": camera_id,
                "judgeResult": "OK",
                "ngItems": [],
                "screwCount": 0,
                "logoCount": 0,
                "nameplateCount": 0,
                "switchCount": 0,
                "screwRequired": None,
                "logoRequired": None,
                "nameplateRequired": None,
                "switchRequired": None,
                "imageSize": image_size,
                "timestamp": self._current_timestamp(),
            }
            decorated = self.detector.decorate_image(display_image, overlay_info)
            self.image_saver.save_image(decorated, camera_paths["result_image_path"])
            result_image_path = camera_paths["result_image_path"]
            timer.mark("save_result")

        return {
            "cameraId": camera_id,
            "judgeResult": "SKIP",
            "checkItems": self._build_camera_check_items(camera_id),
            "ngItems": [],
            "screwCount": 0,
            "logoCount": 0,
            "nameplateCount": 0,
            "switchCount": 0,
            "imageSize": image_size,
            "boxes": [],
            "scores": [],
            "classIds": [],
            "cameraRawImagePath": "",
            "inferInputImagePath": "",
            "rawImagePath": camera_paths["raw_image_path"] if self.config["save"].get("save_raw_image", True) else "",
            "resultImagePath": result_image_path,
            "ngImagePath": "",
            "costMs": {
                **timer.get_cost(),
                "total": timer.total_ms(),
            },
            "skipReason": "capture_only",
        }

    def _current_timestamp(self) -> str:
        return datetime.now().strftime("%Y-%m-%d %H:%M:%S.%f")[:-3]

    def _get_result_version(self) -> str:
        system_config = self.config.get("system", {})
        if isinstance(system_config, dict):
            version = system_config.get("version")
            if version:
                return str(version)

        version = self.config.get("version")
        return str(version or self.DEFAULT_RESULT_VERSION)

    def _build_overlay_info(self, barcode: str, camera_id: int, judge_result_text: str, ng_items: list, class_counts: dict, image_size: dict, timestamp: str) -> dict:
        camera_rule = self._get_camera_rule(camera_id)
        return {
            "barcode": barcode,
            "cameraId": camera_id,
            "judgeResult": judge_result_text,
            "ngItems": ng_items,
            "screwCount": class_counts.get("screwCount", 0),
            "logoCount": class_counts.get("logoCount", 0),
            "nameplateCount": class_counts.get("nameplateCount", 0),
            "switchCount": class_counts.get("switchCount", 0),
            "screwRequired": camera_rule.get("min_counts", {}).get("screw"),
            "logoRequired": camera_rule.get("min_counts", {}).get("logo"),
            "nameplateRequired": camera_rule.get("min_counts", {}).get("nameplate"),
            "switchRequired": camera_rule.get("min_counts", {}).get("switch"),
            "imageSize": image_size,
            "timestamp": timestamp,
        }

    def _get_camera_rule(self, camera_id: int) -> dict:
        camera_rules = self.config.get("logic", {}).get("camera_rules", {})
        return camera_rules.get(camera_id) or camera_rules.get(str(camera_id)) or {}

    def _build_camera_check_items(self, camera_id: int) -> dict:
        min_counts = self._get_camera_rule(camera_id).get("min_counts", {})
        items = {
            "screw": "screw" in min_counts,
            "logo": "logo" in min_counts,
            "nameplate": "nameplate" in min_counts,
            "switch": "switch" in min_counts,
        }
        if int(camera_id) == 2:
            items["back_fin_spot"] = self._has_back_fin_spot_check(camera_id)
        return items

    def _has_back_fin_spot_check(self, camera_id: int) -> bool:
        if int(camera_id) != 2:
            return False
        return bool(self._get_camera_rule(camera_id).get("back_fin_spot", {}).get("enabled", False))

    def _get_image_size(self, image) -> dict:
        height, width = image.shape[:2]
        return {
            "width": int(width),
            "height": int(height),
        }

    def _count_detection_classes(self, class_ids: list) -> dict:
        return {
            "screwCount": sum(1 for class_id in class_ids if int(class_id) == self.SCREW_CLASS_ID),
            "logoCount": sum(1 for class_id in class_ids if int(class_id) == self.LOGO_CLASS_ID),
            "nameplateCount": sum(1 for class_id in class_ids if int(class_id) == self.NAMEPLATE_CLASS_ID),
            "switchCount": sum(1 for class_id in class_ids if int(class_id) == self.SWITCH_CLASS_ID),
        }

    def handle_capture_only(self) -> dict:
        """处理只存图不检测模式（PW2指令）- 配置已由message_handler更新，只需返回成功响应"""
        self.logger.info("只存图模式已设置，配置已更新")
        return {
            "code": 0,
            "msg": "success",
            "cmd": "capture_only",
            "data": {}
        }
    
    def update_config(self, config: dict):
        """更新配置缓存，用于动态更新camera_rules"""
        self.config = config
        self.logger.info("配置缓存更新成功")
