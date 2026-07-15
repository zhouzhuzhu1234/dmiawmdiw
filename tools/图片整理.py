import os
import shutil

def move_images_by_labels(root_dir):
    labels_dir = os.path.join(root_dir, "labels")
    images_dir = os.path.join(root_dir, "images")

    if not os.path.isdir(labels_dir):
        print(f"labels文件夹不存在: {labels_dir}")
        return

    os.makedirs(images_dir, exist_ok=True)

    # 常见图片扩展名
    image_exts = [".jpg", ".jpeg", ".png", ".bmp", ".webp"]

    moved_count = 0
    not_found_count = 0

    # 遍历 labels 文件夹中的所有 txt
    for label_file in os.listdir(labels_dir):
        label_path = os.path.join(labels_dir, label_file)

        if not os.path.isfile(label_path):
            continue

        name, ext = os.path.splitext(label_file)
        if ext.lower() != ".txt":
            continue

        found_image = False

        # 在根目录查找同名图片
        for img_ext in image_exts:
            img_name = name + img_ext
            src_img_path = os.path.join(root_dir, img_name)

            if os.path.isfile(src_img_path):
                dst_img_path = os.path.join(images_dir, img_name)

                shutil.move(src_img_path, dst_img_path)
                print(f"已移动: {src_img_path} -> {dst_img_path}")

                moved_count += 1
                found_image = True
                break

            # 顺便兼容大写扩展名
            img_name_upper = name + img_ext.upper()
            src_img_path_upper = os.path.join(root_dir, img_name_upper)

            if os.path.isfile(src_img_path_upper):
                dst_img_path_upper = os.path.join(images_dir, img_name_upper)

                shutil.move(src_img_path_upper, dst_img_path_upper)
                print(f"已移动: {src_img_path_upper} -> {dst_img_path_upper}")

                moved_count += 1
                found_image = True
                break

        if not found_image:
            print(f"未找到对应图片: {name}")
            not_found_count += 1

    print("\n处理完成")
    print(f"移动图片数量: {moved_count}")
    print(f"未找到对应图片数量: {not_found_count}")


if __name__ == "__main__":
    root_dir = r"D:\MyWork\Ph.D\空调外机检测\screw_dataset\val"
    move_images_by_labels(root_dir)