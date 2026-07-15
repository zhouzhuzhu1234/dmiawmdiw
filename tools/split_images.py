import os
import re
import shutil

def split_predict_images(source_dir):
    """
    将 source_dir 下的文件按文件名末尾 _01/_02/_04/_05 后缀移动到对应子文件夹。
    只处理一级目录，不递归。
    """
    pattern = re.compile(r"^(.+?)_(01|02|04|05)(\.[^.]+)$", re.IGNORECASE)

    target_dirs = {
        "01": os.path.join(source_dir, "01"),
        "02": os.path.join(source_dir, "02"),
        "04": os.path.join(source_dir, "04"),
        "05": os.path.join(source_dir, "05"),
    }
    for folder in target_dirs.values():
        os.makedirs(folder, exist_ok=True)

    moved_count = 0
    for filename in os.listdir(source_dir):
        source_path = os.path.join(source_dir, filename)
        if not os.path.isfile(source_path):
            continue

        match = pattern.match(filename)
        if not match:
            print(f"跳过未匹配文件: {filename}")
            continue

        suffix = match.group(2)
        target_path = os.path.join(target_dirs[suffix], filename)

        if os.path.exists(target_path):
            base, ext = os.path.splitext(filename)
            counter = 1
            while os.path.exists(os.path.join(target_dirs[suffix], f"{base}_{counter}{ext}")):
                counter += 1
            target_path = os.path.join(target_dirs[suffix], f"{base}_{counter}{ext}")

        shutil.move(source_path, target_path)
        moved_count += 1
        print(f"移动: {filename} -> {suffix}/")

    print(f"\n共移动 {moved_count} 个文件")


if __name__ == "__main__":
    split_predict_images(r"C:\Users\13455\Desktop\predict_1024_pad")