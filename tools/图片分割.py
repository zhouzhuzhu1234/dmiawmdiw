import os
import cv2
from pathlib import Path
import numpy as np


def ensure_dir(path: str):
    os.makedirs(path, exist_ok=True)


def crop_roi(image, roi):
    """
    按 ROI 裁剪图像
    roi: (x, y, w, h)
    """
    x, y, w, h = roi
    h_img, w_img = image.shape[:2]

    x = max(0, x)
    y = max(0, y)
    w = max(1, w)
    h = max(1, h)

    x2 = min(w_img, x + w)
    y2 = min(h_img, y + h)

    if x >= x2 or y >= y2:
        raise ValueError(f"ROI越界或无效: {(x, y, w, h)}, 图像尺寸: {(w_img, h_img)}")

    return image[y:y2, x:x2]


def preprocess_image(image, suffix, roi_config):
    """
    根据不同后缀执行不同 ROI 预处理
    """
    if suffix not in roi_config:
        raise ValueError(f"未配置后缀 {suffix} 的 ROI")

    roi = roi_config[suffix]
    roi_img = crop_roi(image, roi)

    return roi_img


def get_suffix_from_filename(filename: str):
    """
    从文件名中提取末尾后缀 01/02/03/04/05
    例如:
    abc_01.jpg -> 01
    test_05.png -> 05
    """
    stem = Path(filename).stem
    for suffix in ["01", "02", "03", "04", "05"]:
        if stem.endswith("_" + suffix):
            return suffix
    return None


def imread_chinese(file_path):
    """
    支持中文路径读取
    """
    return cv2.imdecode(np.fromfile(file_path, dtype=np.uint8), cv2.IMREAD_COLOR)


def imwrite_chinese(save_path, image):
    """
    支持中文路径保存
    """
    ext = Path(save_path).suffix
    success, encoded_img = cv2.imencode(ext, image)
    if not success:
        return False
    encoded_img.tofile(save_path)
    return True


def process_images(root_dir, output_dir, roi_config):
    support_ext = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff"}

    for suffix in ["01", "02", "03", "04", "05"]:
        ensure_dir(os.path.join(output_dir, suffix))

    for current_root, dirs, files in os.walk(root_dir):
        for file_name in files:
            ext = Path(file_name).suffix.lower()
            if ext not in support_ext:
                continue

            suffix = get_suffix_from_filename(file_name)
            if suffix is None:
                continue

            file_path = os.path.join(current_root, file_name)
            image = imread_chinese(file_path)

            if image is None:
                print(f"读取失败: {file_path}")
                continue

            try:
                processed_img = preprocess_image(image, suffix, roi_config)
            except Exception as e:
                print(f"处理失败: {file_path}, 错误: {e}")
                continue

            parent_folder = os.path.basename(os.path.dirname(file_path))
            output_name = f"{parent_folder}_{file_name}"
            save_path = os.path.join(output_dir, suffix, output_name)

            success = imwrite_chinese(save_path, processed_img)
            if success:
                print(f"已保存: {save_path}")
            else:
                print(f"保存失败: {save_path}")


if __name__ == "__main__":
    root_dir = r"D:/MyWork/Ph.D/空调外机检测/figs2"
    output_dir = r"D:/MyWork/Ph.D/空调外机检测/output2"

    roi_config = {
        "01": (0, 0, 5120, 3840),
        "02": (0, 0, 5120, 3840),
        "03": (0, 0, 5120, 3840),
        "04": (1022, 0, 3528, 3840),
        "05": (1022, 0, 3528, 3840),
    }

    process_images(root_dir, output_dir, roi_config)