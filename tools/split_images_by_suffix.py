import os
import re
import shutil

def split_images_by_suffix(source_dir, folder_type=None):
    """
    递归遍历 source_dir，在指定类型的子目录中找到图片，
    按文件名末尾的 01/02/04/05 后缀移动到对应子文件夹。

    参数:
        source_dir: 图片源目录
        folder_type: 只处理哪种子目录中的图片，"raw" / "result" / None（全部）
    """
    # 匹配：文件名最后是 _01 / _02 / _04 / _05，后面接扩展名
    pattern = re.compile(r"^(.*?)(01|02|04|05)(\.[^.]+)$", re.IGNORECASE)

    # 在源目录下创建 01/02/04/05 目标文件夹
    target_dirs = {
        "01": os.path.join(source_dir, "01"),
        "02": os.path.join(source_dir, "02"),
        "04": os.path.join(source_dir, "04"),
        "05": os.path.join(source_dir, "05"),
    }
    for folder in target_dirs.values():
        os.makedirs(folder, exist_ok=True)

    # 递归遍历所有子目录
    moved_count = 0
    for root, dirs, files in os.walk(source_dir):
        # 跳过目标文件夹自身，避免重复处理
        dirs[:] = [d for d in dirs if d not in ("01", "02", "04", "05")]

        for filename in files:
            # 根据 folder_type 过滤：只处理指定类型的子目录中的文件
            parent_dir = os.path.basename(root)
            if folder_type is not None:
                if folder_type == "raw" and parent_dir != "raw":
                    continue
                if folder_type == "result" and parent_dir != "result":
                    continue

            # 只处理图片
            if not filename.lower().endswith(('.jpg', '.jpeg', '.png', '.bmp', '.tiff', '.json', '.txt')):
                continue

            match = pattern.match(filename)
            if not match:
                print(f"跳过未匹配文件: {filename}")
                continue

            suffix = match.group(2)
            source_path = os.path.join(root, filename)
            target_path = os.path.join(target_dirs[suffix], filename)

            # 避免重复移动（如果已在目标目录中）
            if os.path.abspath(source_path) == os.path.abspath(target_path):
                continue

            # 如果目标已存在同名文件，加序号避免覆盖
            if os.path.exists(target_path):
                base, ext = os.path.splitext(filename)
                counter = 1
                while os.path.exists(os.path.join(target_dirs[suffix], f"{base}_{counter}{ext}")):
                    counter += 1
                target_path = os.path.join(target_dirs[suffix], f"{base}_{counter}{ext}")

            shutil.move(source_path, target_path)
            moved_count += 1
            print(f"移动成功: {os.path.relpath(source_path, source_dir)} -> {suffix}/")

    print(f"\n共移动 {moved_count} 张图片")

if __name__ == "__main__":
    source_dir = r"C:\Users\13455\Desktop\predict_1024_pad"  # 改成你的图片目录
    split_images_by_suffix(source_dir, folder_type="raw")
