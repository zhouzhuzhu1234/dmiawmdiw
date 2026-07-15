import os
import sys
from pathlib import Path

import yaml

from utils.logger import get_logger
from camera.hik_camera import HikCamera
from camera.mock_camera import MockCamera
from inference.yolo_onnx_detector import DualModelDetector, YoloOnnxDetector
from service.detect_service import DetectService


def build_camera(config: dict):
    camera_type = config["camera"]["type"].lower()
    if camera_type == "mock":
        return build_mock_cameras(config)
    if camera_type == "hik":
        return build_hik_cameras(config)
    raise ValueError(f"未知相机类型: {camera_type}")


def build_hik_cameras(config: dict):
    camera_config = config["camera"]
    hik_ips = camera_config.get("hik_ips") or camera_config.get("camera_ips")

    if not hik_ips:
        single_ip = camera_config.get("ip") or camera_config.get("hik_ip")
        hik_ips = [single_ip] if single_ip else []

    if not hik_ips:
        raise ValueError("相机类型为 hik 时必须配置 camera.hik_ips")

    return [
        HikCamera({**camera_config, "ip": ip}, camera_id=index)
        for index, ip in enumerate(hik_ips, start=1)
    ]


def build_mock_cameras(config: dict):
    camera_config = config["camera"]
    configured_paths = camera_config.get("mock_image_paths")
    base_dir = get_app_dir()

    if configured_paths:
        return [
            MockCamera(image_path=str(resolve_path(base_dir, image_path)), camera_id=index)
            for index, image_path in enumerate(configured_paths, start=1)
        ]

    figs_dir = base_dir / "figs"
    return [
        MockCamera(image_path=str(figs_dir / f"{index}.jpg"), camera_id=index)
        for index in range(1, 6)
    ]


def resolve_path(base_dir: Path, path: str) -> Path:
    path_obj = Path(path)
    if path_obj.is_absolute():
        return path_obj
    return base_dir / path_obj


def get_app_dir() -> Path:
    if getattr(sys, "frozen", False):
        return Path(sys.executable).resolve().parent
    return Path(__file__).resolve().parent.parent


def load_config(config_path: str = "config.yaml") -> dict:
    if getattr(sys, "frozen", False):
        config_path = Path(sys.executable).parent / config_path
    with open(config_path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


class MessageHandler:
    def __init__(self, config_path: str = "config.yaml"):
        # self.detect_service = detect_service
        self.logger = get_logger()
        self.config_path = config_path

        config = load_config(config_path)
        camera = build_camera(config)
        detector = DualModelDetector(config["model"])
        self.detect_service = DetectService(config, camera, detector)

    def handle(self, request: dict) -> dict:
        cmd = request.get("cmd")

        if cmd == "detect":
            barcode = request.get("barcode", "")
            save_dir = request.get("saveDir", "")
 
            return self.detect_service.handle_detect(barcode, save_dir)

        elif cmd == "capture_only":
            return self._handle_capture_only(request)
        
        elif cmd == "update_rules":
            return self._handle_update_rules(request)

        elif cmd == "invalid":
            return {
                "code": 1001,
                "msg": request.get("error", "invalid request"),
                "cmd": "invalid",
                "data": {}
            }

        else:
            return {
                "code": 1002,
                "msg": f"未知命令: {cmd}",
                "cmd": cmd,
                "data": {}
            }
    
    def _handle_capture_only(self, request: dict) -> dict:
        """处理PW2指令，设置capture_only模式"""
        try:
            # 读取当前配置
            with open(self.config_path, "r", encoding="utf-8") as f:
                config = yaml.safe_load(f)
            
            # 设置capture_only为true
            if "logic" not in config:
                config["logic"] = {}
            config["logic"]["capture_only"] = True
            
            # 写回配置文件
            with open(self.config_path, "w", encoding="utf-8") as f:
                yaml.safe_dump(config, f, allow_unicode=True, default_flow_style=False)
            
            # 更新detect_service中的配置缓存
            self.detect_service.update_config(config)
            
            self.logger.info("已启用只存图模式（PW2）")
            
            return {
                "code": 0,
                "msg": "success",
                "cmd": "capture_only",
                "data": {}
            }
        
        except Exception as e:
            self.logger.error(f"设置只存图模式失败: {str(e)}")
            return {
                "code": 1004,
                "msg": f"设置capture_only失败: {str(e)}",
                "cmd": "capture_only",
                "data": {}
            }
    
    def _handle_update_rules(self, request: dict) -> dict:
        """处理PW指令，更新camera_rules中的螺钉数量"""
        screw_counts = request.get("screw_counts", {})
        
        try:
            # 读取当前配置
            with open(self.config_path, "r", encoding="utf-8") as f:
                config = yaml.safe_load(f)
            
            # 确保camera_rules结构存在
            if "logic" not in config:
                config["logic"] = {}
            if "camera_rules" not in config["logic"]:
                config["logic"]["camera_rules"] = {}
            
            # 设置capture_only为false
            config["logic"]["capture_only"] = False
            
            # 更新每个相机的螺钉数量
            for camera_id, screw_count in screw_counts.items():
                camera_id = int(camera_id)
                if camera_id not in config["logic"]["camera_rules"]:
                    config["logic"]["camera_rules"][camera_id] = {"min_counts": {}}
                
                if "min_counts" not in config["logic"]["camera_rules"][camera_id]:
                    config["logic"]["camera_rules"][camera_id]["min_counts"] = {}
                
                config["logic"]["camera_rules"][camera_id]["min_counts"]["screw"] = int(screw_count)
            
            # 写回配置文件
            with open(self.config_path, "w", encoding="utf-8") as f:
                yaml.safe_dump(config, f, allow_unicode=True, default_flow_style=False)
            
            # 更新detect_service中的配置缓存
            self.detect_service.update_config(config)
            
            self.logger.info(f"已更新相机螺丝数量规则: {screw_counts}，只存图模式=False")
            
            return {
                "code": 0,
                "msg": "success",
                "cmd": "update_rules",
                "data": {
                    "screw_counts": screw_counts
                }
            }
        
        except Exception as e:
            self.logger.error(f"更新相机规则失败: {str(e)}")
            return {
                "code": 1003,
                "msg": f"更新配置失败: {str(e)}",
                "cmd": "update_rules",
                "data": {}
            }
