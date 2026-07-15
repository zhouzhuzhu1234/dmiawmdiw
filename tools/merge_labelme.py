"""
合并两个 labelme 标注目录。

将 dir1 和 dir2 中的同名 JSON 文件的 shapes 列表合并，输出到 merged 目录。
- 同名文件：拼接 dir1 + dir2 的 shapes
- 仅在 dir1 或 dir2 中存在的文件：直接复制
"""

import os
import json
import shutil

# ============ 配置 ============
DIR1 = r"D:\MyWork\Ph.D\空调外机检测\新建文件夹 (2)\1"
DIR2 = r"D:\MyWork\Ph.D\空调外机检测\新建文件夹 (2)\2"
OUTPUT_DIR = r"D:\MyWork\Ph.D\空调外机检测\新建文件夹 (2)\merged"


def load_labelme(path):
    """加载 labelme JSON 文件"""
    with open(path, 'r', encoding='utf-8') as f:
        return json.load(f)


def save_labelme(path, data):
    """保存 labelme JSON 文件"""
    with open(path, 'w', encoding='utf-8') as f:
        json.dump(data, f, indent=2, ensure_ascii=False)


def merge_labelme(data1, data2):
    """
    合并两个 labelme 数据。
    shapes 直接拼接，其他字段以 data1 为准。
    """
    merged = dict(data1)  # 浅拷贝基础字段
    merged["shapes"] = data1.get("shapes", []) + data2.get("shapes", [])
    return merged


def main():
    os.makedirs(OUTPUT_DIR, exist_ok=True)

    # 收集两个目录中的 JSON 文件
    files1 = {f for f in os.listdir(DIR1) if f.lower().endswith('.json')}
    files2 = {f for f in os.listdir(DIR2) if f.lower().endswith('.json')}

    all_files = files1 | files2
    common = files1 & files2
    only_dir1 = files1 - files2
    only_dir2 = files2 - files1

    print(f"目录1 JSON 文件数: {len(files1)}")
    print(f"目录2 JSON 文件数: {len(files2)}")
    print(f"同名文件（合并）: {len(common)}")
    print(f"仅在目录1中:    {len(only_dir1)}")
    print(f"仅在目录2中:    {len(only_dir2)}")
    print(f"{'='*60}")

    merged_count = 0
    copied_count = 0

    # 合并同名文件
    for filename in common:
        data1 = load_labelme(os.path.join(DIR1, filename))
        data2 = load_labelme(os.path.join(DIR2, filename))
        merged_data = merge_labelme(data1, data2)
        save_labelme(os.path.join(OUTPUT_DIR, filename), merged_data)
        n1 = len(data1.get("shapes", []))
        n2 = len(data2.get("shapes", []))
        print(f"  合并: {filename}  [{n1} + {n2} = {n1 + n2} shapes]")
        merged_count += 1

    # 仅目录1中的文件 → 复制
    for filename in only_dir1:
        shutil.copy2(os.path.join(DIR1, filename), os.path.join(OUTPUT_DIR, filename))
        print(f"  复制(仅dir1): {filename}")
        copied_count += 1

    # 仅目录2中的文件 → 复制
    for filename in only_dir2:
        shutil.copy2(os.path.join(DIR2, filename), os.path.join(OUTPUT_DIR, filename))
        print(f"  复制(仅dir2): {filename}")
        copied_count += 1

    print(f"\n{'='*60}")
    print(f"合并完成！")
    print(f"  合并文件数: {merged_count}")
    print(f"  复制文件数: {copied_count}")
    print(f"  总计:       {merged_count + copied_count}")
    print(f"  输出目录:   {OUTPUT_DIR}")


if __name__ == "__main__":
    main()