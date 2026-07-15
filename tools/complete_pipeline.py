"""
空调外机检测完整流程脚本
1. 对每个型号文件夹中的图片集进行分割（01,02,04,05提取，03删除）
2. 对提取的图片进行YOLO推理
3. 将YOLO推理结果转换为labelme格式
"""

import os
import re
import shutil
import json
import time
import sys
from pathlib import Path

import numpy as np
import cv2

# 确保能找到 vision_system 包
VISION_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, VISION_ROOT)

from inference.yolo_onnx_detector import DualModelDetector


# ============= 配置参数 =============
CONFIG = {
    # 源图片目录
    "source_dir": r"D:\xwechat_files\wxid_xd1aduubsnon22_c674\msg\file\2026-06\2026-06",
    
    # 输出根目录（所有结果将保存在此目录下，按型号组织）
    "output_root": r"D:\MyWork\Ph.D\空调外机检测\处理结果",
    
    # 双模型配置（与 config.yaml 中的 model 段一致）
    "model_config": {
        "providers": ["DmlExecutionProvider"],
        "screw": {
            "model_path": r"D:\MyWork\Ph.D\空调外机检测\vision_system\models\best_screw_n.onnx",
            "input_size": 1280,
            "conf_threshold": 0.4,
            "iou_threshold": 0.4,
            "class_mapping": {0: 1},
        },
        "other": {
            "model_path": r"D:\MyWork\Ph.D\空调外机检测\vision_system\models\best_other.onnx",
            "input_size": 512,
            "conf_threshold": 0.4,
            "iou_threshold": 0.4,
            "class_mapping": {0: 0, 1: 2, 2: 3},
        },
    },
    
    # 类别映射
    "class_names": {
        0: "logo",
        1: "screw",
        2: "nameplate",
        3: "switch",
    },

    # 需要处理的图片后缀：
    # - ["01"] 只处理 01 图片
    # - ["02"] 只处理 02 图片
    # - ["01", "02"] 同时处理 01 和 02 图片
    # - None 或 ["01", "02", "04", "05"] 表示处理全部
    "target_suffixes": ["01"],
}


SUPPORTED_SUFFIXES = ("01", "02", "04", "05")


def normalize_suffixes(raw_suffixes):
    """把配置中的后缀规范成 01/02/04/05 列表。"""
    if raw_suffixes is None:
        return list(SUPPORTED_SUFFIXES)

    if isinstance(raw_suffixes, str):
        items = re.split(r"[,，\s]+", raw_suffixes.strip())
    else:
        try:
            items = list(raw_suffixes)
        except TypeError:
            items = [raw_suffixes]

    suffixes = []
    invalid_suffixes = []
    for item in items:
        suffix = str(item).strip()
        if not suffix:
            continue
        if suffix.isdigit():
            suffix = suffix.zfill(2)

        if suffix in SUPPORTED_SUFFIXES:
            if suffix not in suffixes:
                suffixes.append(suffix)
        else:
            invalid_suffixes.append(suffix)

    if invalid_suffixes:
        raise ValueError(
            f"target_suffixes 只能填写 {SUPPORTED_SUFFIXES}，当前无效值: {invalid_suffixes}"
        )
    if not suffixes:
        raise ValueError("target_suffixes 不能为空；如需处理全部，请设置为 None")

    return suffixes


def imread_unicode(path):
    """
    cv2.imread() 在 Windows 上不支持中文/Unicode 路径（C++ 底层将其编码为乱码）。
    用 imdecode 代替，先以二进制方式读取文件，再解码为图像。
    """
    with open(path, "rb") as f:
        data = f.read()
    image = cv2.imdecode(np.frombuffer(data, dtype=np.uint8), cv2.IMREAD_COLOR)
    return image


def split_image_set(source_path, target_dirs):
    """
    分割单个图片集中的图片
    - 提取配置中指定的 01, 02, 04, 05 图片到对应子文件夹
    - 删除03图片
    
    Args:
        source_path: 图片集所在目录（如 74327_EA51J64K0001/）
        target_dirs: 目标文件夹字典 {"01": path, "02": path, ...}
    """
    pattern = re.compile(
        rf"^(.*?)({'|'.join(SUPPORTED_SUFFIXES)})(\.[^.]+)$",
        re.IGNORECASE,
    )
    
    for filename in os.listdir(source_path):
        file_path = os.path.join(source_path, filename)
        
        # 跳过文件夹
        if not os.path.isfile(file_path):
            continue
        
        match = pattern.match(filename)
        if match:
            suffix = match.group(2)
            if suffix in target_dirs:
                target_path = os.path.join(target_dirs[suffix], filename)
                shutil.copy2(file_path, target_path)
        elif "_03" in filename:
            # 删除03图片
            print(f"  删除03图片: {filename}")
            os.remove(file_path)


def process_model_folder(model_folder_path, detector, suffix_dirs, model_name):
    """
    处理单个图片集文件夹（如 30814_EB09J6560470/）
    从 raw/ 子目录中读取图片，按后缀分割后推理。
    
    Args:
        model_folder_path: 图片集文件夹路径（如 .../2/30814_EB09J6560470/）
        detector: DualModelDetector 实例
        suffix_dirs: 共享的目标文件夹字典 {"01": path, "02": path, ...}
        model_name: 图片集名称
    """
    print(f"\n{'='*60}")
    print(f"处理图片集: {model_name}")
    print(f"{'='*60}")
    
    # 图片存放在 raw/ 子目录中
    raw_dir = os.path.join(model_folder_path, "raw")
    if not os.path.isdir(raw_dir):
        print(f"  没有 raw/ 目录，跳过")
        return
    
    images = [f for f in os.listdir(raw_dir) 
              if f.lower().endswith(('.jpg', '.jpeg', '.png'))]
    
    if not images:
        print(f"  raw/ 目录中无图片，跳过")
        return
    
    print(f"  raw/ 中找到 {len(images)} 张图片")
    
    # 分割图片（01/02/04/05 复制到对应文件夹，03 删除）
    split_image_set(raw_dir, suffix_dirs)
    
    # 对每个 suffix 目录中该图片集的图片进行推理
    for suffix, suffix_dir in suffix_dirs.items():
        # 匹配该图片集在目标目录中的图片（文件名包含图片集名称）
        for img_file in os.listdir(suffix_dir):
            if not img_file.lower().endswith(('.jpg', '.jpeg', '.png')):
                continue
            if not img_file.startswith(model_name):
                continue
            
            img_path = os.path.join(suffix_dir, img_file)
            
            # 加载图片并进行双模型串联推理
            image = imread_unicode(img_path)
            if image is None:
                print(f"    无法读取图片: {img_path}")
                continue
            infer_result = detector.infer(image)
            
            # 转换为labelme格式
            labelme_result = convert_to_labelme(img_path, infer_result, suffix=suffix)
            
            # 保存JSON文件
            json_path = os.path.join(suffix_dir, os.path.splitext(img_file)[0] + ".json")
            with open(json_path, 'w', encoding='utf-8') as f:
                json.dump(labelme_result, f, indent=2, ensure_ascii=False)
            
            print(f"    -> {suffix}/{img_file} 推理完成，保存至 {json_path}")
    
    print(f"图片集 {model_name} 处理完成！")


def convert_to_labelme(image_path, infer_result, suffix=None):
    """
    将双模型推理结果转换为labelme格式
    
    Args:
        image_path: 图片路径
        infer_result: DualModelDetector.infer() 返回的结果字典，包含 boxes, scores, class_ids
        suffix: 相机角度后缀（01/02/04/05），用于过滤特定类别的检测结果
            - switch 只在相机2 (02) 保留
            - nameplate 只在相机5 (05) 保留
    
    Returns:
        dict: labelme格式的标注数据
    """
    # 获取图片尺寸
    img = imread_unicode(image_path)
    if img is not None:
        image_height, image_width = img.shape[:2]
    else:
        image_height, image_width = 0, 0
    
    shapes = []
    
    boxes = infer_result.get("boxes", [])
    scores = infer_result.get("scores", [])
    class_ids = infer_result.get("class_ids", [])
    
    for box, score, class_id in zip(boxes, scores, class_ids):
        x1, y1, x2, y2 = box
        int_cls = int(class_id)
        class_name = CONFIG["class_names"].get(int_cls, str(int_cls))
        
        # 相机特异性过滤: switch(3) 只来自相机2, nameplate(2) 只来自相机5
        if suffix is not None:
            if int_cls == 2 and suffix != "05":  # nameplate 只在相机5
                continue
            if int_cls == 3 and suffix != "02":  # switch 只在相机2
                continue
        
        shape = {
            "label": class_name,
            "points": [
                [float(x1), float(y1)],
                [float(x2), float(y2)]
            ],
            "group_id": None,
            "description": "",
            "shape_type": "rectangle",
            "flags": {},
            "mask": None
        }
        shapes.append(shape)
    
    labelme_data = {
        "version": "6.0.0",
        "flags": {},
        "shapes": shapes,
        "imagePath": os.path.basename(image_path),
        "imageData": None,
        "imageHeight": int(image_height),
        "imageWidth": int(image_width)
    }
    
    return labelme_data


def detect_source_structure(source_dir):
    """
    检测 source_dir 的目录结构类型。
    
    - 类型1 (nested): source_dir 下存在一个型号文件夹，型号文件夹下存在含 raw/ 子目录的条码文件夹
      结构: source_dir/型号文件夹/条码文件夹/raw/
    - 类型2 (flat):   source_dir 下直接是图片文件
    
    Args:
        source_dir: 源目录路径
    
    Returns:
        str: "nested" 或 "flat"
    """
    source_path = Path(source_dir)
    for model_dir in source_path.iterdir():
        if model_dir.is_dir():
            for barcode_dir in model_dir.iterdir():
                if barcode_dir.is_dir():
                    raw_path = barcode_dir / "raw"
                    if raw_path.is_dir():
                        return "nested"
    return "flat"


def process_flat_images(source_dir, detector, suffix_dirs):
    """
    处理平铺结构：source_dir 下直接就是图片文件。
    
    Args:
        source_dir: 源目录路径（直接包含图片）
        detector: DualModelDetector 实例
        suffix_dirs: 目标文件夹字典 {"01": path, "02": path, ...}
    """
    print(f"\n{'='*60}")
    print(f"处理平铺结构图片: {source_dir}")
    print(f"{'='*60}")
    
    # 统计源目录中的图片
    images = [f for f in os.listdir(source_dir)
              if f.lower().endswith(('.jpg', '.jpeg', '.png'))]
    
    if not images:
        print(f"  源目录中无图片，跳过")
        return
    
    print(f"  找到 {len(images)} 张图片")
    
    # 分割图片（按后缀复制到01/02/04/05，删除_03）
    split_image_set(source_dir, suffix_dirs)
    
    # 对每个 suffix 目录中的图片进行推理
    for suffix, suffix_dir in suffix_dirs.items():
        for img_file in os.listdir(suffix_dir):
            if not img_file.lower().endswith(('.jpg', '.jpeg', '.png')):
                continue
            
            img_path = os.path.join(suffix_dir, img_file)
            
            # 加载图片并进行双模型串联推理
            image = imread_unicode(img_path)
            if image is None:
                print(f"    无法读取图片: {img_path}")
                continue
            infer_result = detector.infer(image)
            
            # 转换为labelme格式
            labelme_result = convert_to_labelme(img_path, infer_result, suffix=suffix)
            
            # 保存JSON文件
            json_path = os.path.join(suffix_dir, os.path.splitext(img_file)[0] + ".json")
            with open(json_path, 'w', encoding='utf-8') as f:
                json.dump(labelme_result, f, indent=2, ensure_ascii=False)
            
            print(f"    -> {suffix}/{img_file} 推理完成，保存至 {json_path}")
    
    print(f"平铺结构图片处理完成！")


def main():
    """主函数"""
    print("="*60)
    print("空调外机检测完整流程（双模型串联）")
    print("="*60)
    print(f"\n配置信息:")
    print(f"  螺丝模型: {CONFIG['model_config']['screw']['model_path']}")
    print(f"  其他类模型: {CONFIG['model_config']['other']['model_path']}")
    print(f"  源目录: {CONFIG['source_dir']}")
    print(f"  输出目录: {CONFIG['output_root']}")
    target_suffixes = normalize_suffixes(CONFIG.get("target_suffixes"))
    print(f"  处理图片后缀: {', '.join(target_suffixes)}")
    
    # 加载双模型
    print(f"\n正在加载双模型...")
    start_time = time.time()
    detector = DualModelDetector(CONFIG["model_config"])
    print(f"双模型加载完成，耗时: {time.time() - start_time:.2f}秒")
    print("  （先跑 other 模型检测商标/铭牌/开关，再跑 screw 模型检测螺丝，合并结果）")
    
    # 在 output_root 下创建共享的目标后缀文件夹
    suffix_dirs = {}
    for suffix in target_suffixes:
        suffix_dir = os.path.join(CONFIG['output_root'], suffix)
        os.makedirs(suffix_dir, exist_ok=True)
        suffix_dirs[suffix] = suffix_dir
    
    # 检测源目录结构类型
    source_dir = Path(CONFIG['source_dir'])
    structure_type = detect_source_structure(CONFIG['source_dir'])
    print(f"\n检测到源目录结构类型: {structure_type}")
    
    if structure_type == "nested":
        # 类型1: 嵌套结构
        # 结构: source_dir/型号文件夹/条码文件夹/raw/
        for model_dir in sorted(source_dir.iterdir()):
            if not model_dir.is_dir():
                continue
            
            # 跳过输出/系统文件夹
            if model_dir.name in [*SUPPORTED_SUFFIXES, '处理结果']:
                continue
            
            model_name = model_dir.name
            print(f"\n{'#'*60}")
            print(f"处理型号: {model_name}")
            print(f"{'#'*60}")
            
            # 遍历该型号下的条码文件夹
            for image_set_dir in sorted(model_dir.iterdir()):
                if not image_set_dir.is_dir():
                    continue
                
                # 跳过非条码文件夹（如 TEST）
                if image_set_dir.name == 'TEST':
                    continue
                
                # 只处理包含 raw/ 子目录的条码文件夹
                if not (image_set_dir / "raw").is_dir():
                    continue
                
                # 处理这个图片集
                process_model_folder(str(image_set_dir), detector, suffix_dirs, image_set_dir.name)
    else:
        # 类型2: 平铺结构 — source_dir 下直接是图片
        process_flat_images(CONFIG['source_dir'], detector, suffix_dirs)
    
    print("\n" + "="*60)
    print("所有处理完成！（双模型串联检测）")
    print(f"结果保存在: {CONFIG['output_root']}")
    print("="*60)


if __name__ == "__main__":
    main()
