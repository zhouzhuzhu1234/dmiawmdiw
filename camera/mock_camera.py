import os
import sys
from pathlib import Path

import cv2
import numpy as np

from utils.logger import get_logger


class MockCamera:
    def __init__(self, image_path: str = "", camera_id: int = 1):
        default_image_path = self._get_app_dir() / "figs" / f"{camera_id}.jpg"
        self.image_path = image_path or str(default_image_path)
        self.camera_id = camera_id
        self.logger = get_logger()

    def _get_app_dir(self) -> Path:
        if getattr(sys, "frozen", False):
            return Path(sys.executable).resolve().parent
        return Path(__file__).resolve().parents[1]

    def _read_image(self, path: str):
        image = cv2.imread(path)
        if image is not None:
            self.logger.debug(f"模拟相机 {self.camera_id} 读取图片: {path}")
            return image

        data = np.fromfile(path, dtype=np.uint8)
        if data.size == 0:
            return None
        self.logger.debug(f"模拟相机 {self.camera_id} 读取图片(imdecode): {path}")
        return cv2.imdecode(data, cv2.IMREAD_COLOR)

    def capture(self):
        if self.image_path and os.path.exists(self.image_path):
            image = self._read_image(self.image_path)
            if image is None:
                raise RuntimeError(f"模拟相机 {self.camera_id} 读取图片失败: {self.image_path}")
            return image

        self.logger.debug(f"模拟相机 {self.camera_id} 图片不存在，创建默认图片")
        image = np.zeros((720, 1280, 3), dtype=np.uint8)
        cv2.putText(
            image,
            f"Mock Camera {self.camera_id}",
            (100, 200),
            cv2.FONT_HERSHEY_SIMPLEX,
            2,
            (0, 255, 0),
            3,
        )
        return image
