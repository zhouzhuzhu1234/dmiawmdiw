import json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import cv2

from utils.logger import get_logger


class ImageSaver:
    def __init__(self):
        self.logger = get_logger()
        self.executor = ThreadPoolExecutor(max_workers=4)

    def save_image(self, image, save_path: str):
        save_path_obj = Path(save_path)
        save_path_obj.parent.mkdir(parents=True, exist_ok=True)

        ext = save_path_obj.suffix or ".jpg"
        ok, encoded = cv2.imencode(ext, image)
        if not ok:
            raise RuntimeError(f"图片编码失败: {save_path}")

        encoded.tofile(str(save_path_obj))
        self.logger.info(f"图片已保存: {save_path}")

    def save_image_async(self, image, save_path: str):
        return self.executor.submit(self.save_image, image.copy(), save_path)

    def save_json(self, data: dict, save_path: str):
        save_path_obj = Path(save_path)
        save_path_obj.parent.mkdir(parents=True, exist_ok=True)
        with open(save_path_obj, "w", encoding="utf-8") as f:
            json.dump(data, f, ensure_ascii=False, indent=2)
        self.logger.info(f"JSON 已保存: {save_path}")
