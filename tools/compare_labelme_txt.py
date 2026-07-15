"""
比较 labelme 目录与 train_images.txt / val_images.txt 中的名称差异
"""
import os

labelme_dir = r'labelme'

# 读取 labelme 目录中所有 jpg 文件的基础名（不含扩展名）
labelme_files = set()
for f in os.listdir(labelme_dir):
    if f.lower().endswith('.jpg'):
        labelme_files.add(os.path.splitext(f)[0])

# 读取 train_images.txt 中的所有文件名
train_files = set()
with open('train_images.txt', 'r', encoding='utf-8') as f:
    for line in f:
        line = line.strip()
        if line:
            train_files.add(os.path.splitext(line)[0])

# 读取 val_images.txt 中的所有文件名
val_files = set()
with open('val_images.txt', 'r', encoding='utf-8') as f:
    for line in f:
        line = line.strip()
        if line:
            val_files.add(os.path.splitext(line)[0])

all_txt_files = train_files | val_files

print(f"labelme 目录中的 jpg 文件数: {len(labelme_files)}")
print(f"train_images.txt 中的文件数: {len(train_files)}")
print(f"val_images.txt 中的文件数: {len(val_files)}")
print(f"txt 文件总数(去重): {len(all_txt_files)}")
print()

# txt 中有但 labelme 中没有的（缺失文件）
missing_in_labelme = all_txt_files - labelme_files
print(f"train/val txt 中有但 labelme 目录中缺失的文件数: {len(missing_in_labelme)}")
if missing_in_labelme:
    # 按 train/val 分类
    train_missing = missing_in_labelme & train_files
    val_missing = missing_in_labelme & val_files
    
    print()
    print("=" * 60)
    print(f"train_images.txt 中缺失的文件 ({len(train_missing)} 个):")
    for name in sorted(train_missing):
        print(f"  {name}.jpg")

    print()
    print("=" * 60)
    print(f"val_images.txt 中缺失的文件 ({len(val_missing)} 个):")
    for name in sorted(val_missing):
        print(f"  {name}.jpg")

# labelme 中有但 txt 中没有的（多余文件）
extra_in_labelme = labelme_files - all_txt_files
if extra_in_labelme:
    print()
    print("=" * 60)
    print(f"labelme 目录中有但 train/val txt 中没有的文件 ({len(extra_in_labelme)} 个):")
    for name in sorted(extra_in_labelme):
        print(f"  {name}.jpg")

print()
print("比较完成。")