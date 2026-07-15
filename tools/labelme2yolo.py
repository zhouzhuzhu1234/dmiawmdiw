"""
Labelme格式 → YOLO格式 转换脚本
1. 从 2.处理后数据文件夹 的 01/02/04/05 子文件夹读取数据
2. 转换为YOLO格式（临时存放在 3.格式转换后数据文件夹）
3. 按 8:2 比例随机划分到 screw_dataset/train 和 screw_dataset/val
"""

import os
import json
import shutil
import random
from pathlib import Path


# ============= 固定类别映射 =============
# logo: 0, screw: 1, Nameplate: 2, switch: 3    
CLASS_TO_ID = {"logo": 0, "screw": 1, "Nameplate": 2, "switch": 3}

# ============= 配置 =============
# 输入目录（包含 01/02/04/05 子文件夹）
INPUT_ROOT = r"D:\MyWork\Ph.D\空调外机检测\处理结果"
# 临时输出目录（所有转换后的数据汇总于此）
TEMP_OUTPUT = r"D:\MyWork\Ph.D\空调外机检测\格式转换后数据文件夹"
# 最终YOLO数据集目录
DATASET_ROOT = r"D:\MyWork\Ph.D\空调外机检测\screw_dataset"
# 训练集比例
TRAIN_RATIO = 0.8
# 随机种子（固定后每次划分可复现）
RANDOM_SEED = 42

# 需要处理的子文件夹
SUBFOLDERS = ["01", "02", "04", "05"]


def ensure_dir(path: str):
    os.makedirs(path, exist_ok=True)


def load_json(json_path: str):
    with open(json_path, "r", encoding="utf-8") as f:
        return json.load(f)


def save_lines(lines, txt_path: str):
    with open(txt_path, "w", encoding="utf-8") as f:
        for line in lines:
            f.write(line + "\n")


def rectangle_to_yolo(points, img_w, img_h):
    """
    Labelme rectangle 的 points 是两个点:
    [[x1, y1], [x2, y2]]
    转成 YOLO:
    x_center y_center width height（归一化到 0~1）
    """
    if len(points) != 2:
        return None

    (x1, y1), (x2, y2) = points

    left = min(x1, x2)
    right = max(x1, x2)
    top = min(y1, y2)
    bottom = max(y1, y2)

    bw = right - left
    bh = bottom - top
    if bw <= 0 or bh <= 0:
        return None

    cx = (left + right) / 2.0
    cy = (top + bottom) / 2.0

    # 归一化
    cx /= img_w
    cy /= img_h
    bw /= img_w
    bh /= img_h

    # 裁剪到 [0, 1]
    cx = min(max(cx, 0.0), 1.0)
    cy = min(max(cy, 0.0), 1.0)
    bw = min(max(bw, 0.0), 1.0)
    bh = min(max(bh, 0.0), 1.0)

    return cx, cy, bw, bh


def convert_one_json_to_yolo(json_path: str, txt_path: str, subfolder: str = None):
    """
    转换单个JSON文件为YOLO格式
    
    Args:
        json_path: JSON文件路径
        txt_path: 输出YOLO格式txt路径
        subfolder: 相机角度子文件夹名（01/02/04/05），用于过滤特定类别的标注
            - switch(3) 只在相机2 (02) 保留
            - nameplate(2) 只在相机5 (05) 保留
    """
    data = load_json(json_path)

    img_w = data.get("imageWidth")
    img_h = data.get("imageHeight")
    if not img_w or not img_h:
        raise ValueError(f"json 缺少 imageWidth/imageHeight: {json_path}")

    yolo_lines = []

    for shape in data.get("shapes", []):
        if shape.get("shape_type") != "rectangle":
            continue

        label = shape.get("label", "").strip().lower()

        if label not in CLASS_TO_ID:
            continue

        class_id = CLASS_TO_ID[label]
        
        # 相机特异性过滤: switch(3) 只来自相机2, nameplate(2) 只来自相机5
        if subfolder is not None:
            if class_id == 2 and subfolder != "05":  # nameplate 只在相机5
                continue
            if class_id == 3 and subfolder != "02":  # switch 只在相机2
                continue
        
        points = shape.get("points", [])
        result = rectangle_to_yolo(points, img_w, img_h)
        if result is None:
            continue

        cx, cy, bw, bh = result
        line = f"{class_id} {cx:.6f} {cy:.6f} {bw:.6f} {bh:.6f}"
        yolo_lines.append(line)

    save_lines(yolo_lines, txt_path)


def convert_one_subfolder(subfolder_name: str):
    """
    转换单个子文件夹（如 01/ 02/ 04/ 05/）
    图片和JSON放在一起 → 输出 images/ 和 labels/

    Returns:
        list of (image_path, label_path): 成功转换的图像和标签路径对
    """
    input_path = Path(INPUT_ROOT) / subfolder_name
    output_path = Path(TEMP_OUTPUT) / subfolder_name

    images_dir = output_path / "images"
    labels_dir = output_path / "labels"
    ensure_dir(str(images_dir))
    ensure_dir(str(labels_dir))

    image_exts = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff"}

    pairs = []
    total = 0
    success = 0
    skipped = 0

    print(f"\n--- 处理子文件夹: {subfolder_name} ---")

    for image_file in input_path.iterdir():
        if image_file.suffix.lower() not in image_exts:
            continue

        total += 1
        json_file = input_path / f"{image_file.stem}.json"
        if not json_file.exists():
            print(f"  ⚠ 跳过，无同名 json: {image_file.name}")
            skipped += 1
            continue

        try:
            # 复制图片
            dest_img = images_dir / image_file.name
            shutil.copy2(str(image_file), str(dest_img))

            # 转换标签
            dest_label = labels_dir / f"{image_file.stem}.txt"
            convert_one_json_to_yolo(
                json_path=str(json_file),
                txt_path=str(dest_label),
                subfolder=subfolder_name
            )

            pairs.append((str(dest_img), str(dest_label)))
            success += 1
            print(f"  ✓ 已转换: {image_file.name}")
        except Exception as e:
            print(f"  ✗ 处理失败: {image_file.name}, 错误: {e}")

    print(f"  {subfolder_name} 完成: 总计 {total}, 成功 {success}, 跳过 {skipped}")
    return pairs


def split_dataset(all_pairs: list):
    """
    将所有图像-标签对按 8:2 随机划分到 screw_dataset
    """
    random.seed(RANDOM_SEED)
    random.shuffle(all_pairs)

    split_idx = int(len(all_pairs) * TRAIN_RATIO)
    train_pairs = all_pairs[:split_idx]
    val_pairs = all_pairs[split_idx:]

    print(f"\n========== 数据集划分 ==========")
    print(f"总样本数: {len(all_pairs)}")
    print(f"训练集: {len(train_pairs)} ({TRAIN_RATIO*100:.0f}%)")
    print(f"验证集: {len(val_pairs)} ({(1-TRAIN_RATIO)*100:.0f}%)")

    # 清空目标目录并重建
    train_img_dir = Path(DATASET_ROOT) / "train" / "images"
    train_lbl_dir = Path(DATASET_ROOT) / "train" / "labels"
    val_img_dir = Path(DATASET_ROOT) / "val" / "images"
    val_lbl_dir = Path(DATASET_ROOT) / "val" / "labels"

    for d in [train_img_dir, train_lbl_dir, val_img_dir, val_lbl_dir]:
        ensure_dir(str(d))

    # 复制训练集
    print("\n正在复制训练集...")
    for img_path, lbl_path in train_pairs:
        shutil.copy2(img_path, str(train_img_dir / os.path.basename(img_path)))
        shutil.copy2(lbl_path, str(train_lbl_dir / os.path.basename(lbl_path)))
    print(f"训练集复制完成: {len(train_pairs)} 张")

    # 复制验证集
    print("正在复制验证集...")
    for img_path, lbl_path in val_pairs:
        shutil.copy2(img_path, str(val_img_dir / os.path.basename(img_path)))
        shutil.copy2(lbl_path, str(val_lbl_dir / os.path.basename(lbl_path)))
    print(f"验证集复制完成: {len(val_pairs)} 张")

    # 写入 classes.txt
    classes_txt = Path(DATASET_ROOT) / "classes.txt"
    with open(classes_txt, "w", encoding="utf-8") as f:
        for label, idx in sorted(CLASS_TO_ID.items(), key=lambda x: x[1]):
            f.write(label + "\n")
    print(f"类别文件已保存: {classes_txt}")


def main():
    """主函数"""
    print("=" * 60)
    print("Labelme → YOLO 格式转换 + 数据集划分")
    print("=" * 60)
    print(f"输入目录: {INPUT_ROOT}")
    print(f"临时输出: {TEMP_OUTPUT}")
    print(f"数据集目录: {DATASET_ROOT}")
    print(f"训练/验证比例: {int(TRAIN_RATIO*100)}:{int((1-TRAIN_RATIO)*100)}")
    print(f"处理子文件夹: {SUBFOLDERS}")

    # 第一步：转换每个子文件夹
    all_pairs = []
    for subfolder in SUBFOLDERS:
        subfolder_path = Path(INPUT_ROOT) / subfolder
        if not subfolder_path.is_dir():
            print(f"\n⚠ 子文件夹不存在，跳过: {subfolder_path}")
            continue
        pairs = convert_one_subfolder(subfolder)
        all_pairs.extend(pairs)

    if not all_pairs:
        print("\n✗ 没有成功转换任何数据，请检查输入文件夹！")
        return

    print(f"\n========== 转换汇总 ==========")
    print(f"成功转换总数: {len(all_pairs)} 张")
    print(f"所有文件已暂存至: {TEMP_OUTPUT}")

    # 第二步：按 8:2 划分到 screw_dataset
    split_dataset(all_pairs)

    print("\n" + "=" * 60)
    print("全部完成！")
    print(f"训练集: {DATASET_ROOT}/train/")
    print(f"验证集: {DATASET_ROOT}/val/")
    print("=" * 60)


if __name__ == "__main__":
    main()