import os
import json
import shutil
from pathlib import Path


# ============= 固定类别映射 =============
# logo: 0, screw: 1, nameplate: 2, switch: 3
CLASS_TO_ID = {"logo": 0, "screw": 1, "nameplate": 2, "switch": 3}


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
    x_center y_center width height
    且全部归一化到 0~1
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


def convert_one_json_to_yolo(json_path: str, txt_path: str):
    """转换单个JSON文件为YOLO格式，使用固定类别映射"""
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
        
        # 使用固定类别映射
        if label not in CLASS_TO_ID:
            continue
        
        class_id = CLASS_TO_ID[label]

        points = shape.get("points", [])
        result = rectangle_to_yolo(points, img_w, img_h)
        if result is None:
            continue

        cx, cy, bw, bh = result

        line = f"{class_id} {cx:.6f} {cy:.6f} {bw:.6f} {bh:.6f}"
        yolo_lines.append(line)

    save_lines(yolo_lines, txt_path)


def convert_labelme_to_yolo(input_dir: str, output_dir: str):
    """
    input_dir:
        图片和同名 json 放在一起
    output_dir:
        输出 YOLO 数据集目录
    """
    input_path = Path(input_dir)
    output_path = Path(output_dir)

    images_dir = output_path / "images"
    labels_dir = output_path / "labels"
    ensure_dir(str(images_dir))
    ensure_dir(str(labels_dir))

    image_exts = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff"}

    # 保存 classes.txt
    classes_txt = output_path / "classes.txt"
    with open(classes_txt, "w", encoding="utf-8") as f:
        for label, idx in sorted(CLASS_TO_ID.items(), key=lambda x: x[1]):
            f.write(label + "\n")

    total = 0
    success = 0
    skipped = 0

    for image_file in input_path.iterdir():
        if image_file.suffix.lower() not in image_exts:
            continue

        total += 1
        json_file = input_path / f"{image_file.stem}.json"
        if not json_file.exists():
            print(f"跳过，无同名 json: {image_file.name}")
            skipped += 1
            continue

        try:
            # 复制图片
            shutil.copy2(str(image_file), str(images_dir / image_file.name))

            # 转标签
            txt_path = labels_dir / f"{image_file.stem}.txt"
            convert_one_json_to_yolo(
                json_path=str(json_file),
                txt_path=str(txt_path)
            )

            success += 1
            print("换: {image_file.name}")
        except Exception as e:
            print(f"处理失败: {image_file.name}, 错误: {e}")

    print("\n=== 转换完成 ===")
    print(f"图片总数: {total}")
    print(f"成功数量: {success}")
    print(f"跳过数量: {skipped}")
    print(f"类别映射: {CLASS_TO_ID}")


if __name__ == "__main__":
    input_dir = r"空调外机检测\处理结果\01"
    output_dir = r"空调外机检测\yolo"

    convert_labelme_to_yolo(input_dir, output_dir)