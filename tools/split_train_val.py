"""
从 merged 目录中按设备维度随机划分训练集和验证集。

策略：
- 同一设备的多种视角（_02, _05 后缀）会分配到同一集合
- 默认 80% 训练 / 20% 验证
- 复制图片和对应的 JSON 标签文件
"""

import os
import shutil
import random
from collections import defaultdict

# ============ 配置 ============
MERGED_DIR = r"D:\MyWork\Ph.D\空调外机检测\新建文件夹 (2)\merged"
TRAIN_RATIO = 0.8  # 训练集比例
RANDOM_SEED = 42    # 随机种子，保证可复现

# 输出目录（在 merged 同目录下创建 train/ 和 val/）
OUTPUT_BASE = os.path.dirname(MERGED_DIR)  # 新建文件夹 (2)
TRAIN_DIR = os.path.join(OUTPUT_BASE, "train")
VAL_DIR = os.path.join(OUTPUT_BASE, "val")


def extract_device_id(filename):
    """
    从文件名中提取设备ID（去掉最后的 _XX 后缀）。
    例如: 30814_EA09J6423038_02.jpg -> 30814_EA09J6423038
         74327_EA51J64D0364_74327_EA51J64D0364_02.jpg -> 74327_EA51J64D0364_74327_EA51J64D0364
    """
    name, ext = os.path.splitext(filename)
    # 尝试去掉最后一个 _XX 部分（如 _01, _02, _04, _05）
    parts = name.rsplit('_', 1)
    if len(parts) == 2 and parts[1].isdigit() and len(parts[1]) == 2:
        return parts[0]  # 去掉后缀后的设备ID
    return name  # 如果不符合格式，返回原名


def main():
    # 1. 扫描 merged 目录中的所有图片
    all_images = sorted([
        f for f in os.listdir(MERGED_DIR)
        if f.lower().endswith(('.jpg', '.jpeg', '.png', '.bmp'))
    ])

    print(f"Merged 目录共有 {len(all_images)} 张图片")

    # 2. 按设备ID分组
    device_groups = defaultdict(list)
    for img in all_images:
        device_id = extract_device_id(img)
        device_groups[device_id].append(img)

    device_ids = sorted(device_groups.keys())
    print(f"共 {len(device_ids)} 个设备")
    print(f"{'='*60}")

    # 3. 随机打乱并划分
    random.seed(RANDOM_SEED)
    random.shuffle(device_ids)

    n_train = max(1, int(len(device_ids) * TRAIN_RATIO))
    train_devices = set(device_ids[:n_train])
    val_devices = set(device_ids[n_train:])

    print(f"训练集设备: {len(train_devices)}")
    print(f"验证集设备: {len(val_devices)}")

    # 4. 创建输出目录
    os.makedirs(TRAIN_DIR, exist_ok=True)
    os.makedirs(VAL_DIR, exist_ok=True)

    # 5. 复制文件
    train_img_count = 0
    train_json_count = 0
    val_img_count = 0
    val_json_count = 0
    missing_train = []
    missing_val = []

    for device_id, images in device_groups.items():
        if device_id in train_devices:
            dst_dir = TRAIN_DIR
            is_train = True
        else:
            dst_dir = VAL_DIR
            is_train = False

        for img_name in images:
            # 复制图片
            img_src = os.path.join(MERGED_DIR, img_name)
            img_dst = os.path.join(dst_dir, img_name)
            if os.path.isfile(img_src):
                shutil.copy2(img_src, img_dst)
                if is_train:
                    train_img_count += 1
                else:
                    val_img_count += 1
            else:
                if is_train:
                    missing_train.append(img_name)
                else:
                    missing_val.append(img_name)

            # 复制对应的 JSON
            root, _ = os.path.splitext(img_name)
            json_name = root + ".json"
            json_src = os.path.join(MERGED_DIR, json_name)
            json_dst = os.path.join(dst_dir, json_name)
            if os.path.isfile(json_src):
                shutil.copy2(json_src, json_dst)
                if is_train:
                    train_json_count += 1
                else:
                    val_json_count += 1
            else:
                if is_train:
                    missing_train.append(f"  [缺标签] {json_name}")
                else:
                    missing_val.append(f"  [缺标签] {json_name}")

    # 6. 输出结果
    if missing_train:
        print(f"\n训练集缺失项 ({len(missing_train)}):")
        for m in missing_train[:20]:  # 只显示前20条
            print(f"  {m}")
        if len(missing_train) > 20:
            print(f"  ... 共 {len(missing_train)} 项")

    if missing_val:
        print(f"\n验证集缺失项 ({len(missing_val)}):")
        for m in missing_val[:20]:
            print(f"  {m}")
        if len(missing_val) > 20:
            print(f"  ... 共 {len(missing_val)} 项")

    print(f"\n{'='*60}")
    print(f"划分完成！")
    print(f"  训练集: {train_img_count} 图片, {train_json_count} 标签 → {TRAIN_DIR}")
    print(f"  验证集: {val_img_count} 图片, {val_json_count} 标签 → {VAL_DIR}")


if __name__ == "__main__":
    main()