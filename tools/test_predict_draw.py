from pathlib import Path
from ultralytics import YOLO
import cv2

# =====================
# 配置区（必须放最上面）
# =====================
OTHER_MODEL_PATH = r"C:\Users\18538\Desktop\学习资料\空调外机检测\vision_system\models\best_other.onnx"
SCREW_MODEL_PATH = r"C:\Users\18538\Desktop\学习资料\空调外机检测\vision_system\models\best_screw_n.onnx"

IMAGE_DIR = r"C:\Users\18538\Desktop\学习资料\screw_dataset_screw\train\images" #C:\Users\18538\Desktop\学习资料\空调外机检测\labelme
OUTPUT_PROJECT = r"C:\Users\18538\Desktop\学习资料\6.16处理\6.23测试"

OTHER_IMG_SIZE = 960 #或960
SCREW_IMG_SIZE = 1280

CONF = 0.4
IOU = 0.4


# =====================
# 类别映射
# =====================
def remap_class(model_type, cls_id):
    """
    统一类别：
    0 logo
    1 screw
    2 nameplate
    3 switch
    """

    if model_type == "screw":
        return 1  # screw只有一类

    mapping = {
        0: 0,  # logo
        1: 2,  # nameplate
        2: 3   # switch
    }

    return mapping.get(cls_id, cls_id)


# =====================
# 主程序
# =====================
def main():

    print(" 程序启动")

    # ===== 模型加载 =====
    print(" 正在加载模型...")
    other_model = YOLO(OTHER_MODEL_PATH)
    screw_model = YOLO(SCREW_MODEL_PATH)
    print("✔ 模型加载完成")

    # ===== 读取图片 =====
    image_paths = list(Path(IMAGE_DIR).rglob("*.jpg")) + \
                  list(Path(IMAGE_DIR).rglob("*.png"))

    print(" 图片数量 =", len(image_paths))

    if len(image_paths) == 0:
        print(" 没有找到图片，请检查路径")
        return

    # ===== 推理 =====
    print(" 开始推理")

    for i, img_path in enumerate(image_paths):

        print(f"➡ 处理 {i+1}/{len(image_paths)}: {img_path.name}")

        img = cv2.imread(str(img_path))
        if img is None:
            print("⚠ 图片读取失败:", img_path)
            continue

        # ===== other模型 =====
        r1 = other_model.predict(
            source=img,
            imgsz=OTHER_IMG_SIZE,
            conf=CONF,
            iou=IOU,
            verbose=False
        )[0]

        # ===== screw模型 =====
        r2 = screw_model.predict(
            source=img,
            imgsz=SCREW_IMG_SIZE,
            conf=CONF,
            iou=IOU,
            verbose=False
        )[0]

        # ===== 合并结果 =====
        boxes, scores, class_ids = [], [], []

        # other
        if r1.boxes is not None:
            for b in r1.boxes:
                boxes.append(b.xyxy[0].tolist())
                scores.append(float(b.conf[0]))
                class_ids.append(remap_class("other", int(b.cls[0])))

        # screw
        if r2.boxes is not None:
            for b in r2.boxes:
                boxes.append(b.xyxy[0].tolist())
                scores.append(float(b.conf[0]))
                class_ids.append(remap_class("screw", int(b.cls[0])))

        # ===== 画框 =====
        vis = img.copy()

        label_map = {
            0: "logo",
            1: "screw",
            2: "nameplate",
            3: "switch"
        }

        for box, score, cls_id in zip(boxes, scores, class_ids):

            x1, y1, x2, y2 = map(int, box)

            class_name = label_map.get(cls_id, "unk")
            label = f"{score:.2f} {class_name}"   # 置信度在前

            # 框更粗
            box_thickness = 4

            # 字体更大
            font = cv2.FONT_HERSHEY_SIMPLEX
            box_thickness = 6        # 框更粗

            font = cv2.FONT_HERSHEY_SIMPLEX
            font_scale = 3.0         # 字体变大（核心）
            text_thickness = 4       # 文字加粗

            # 先获取文字尺寸
            (text_w, text_h), baseline = cv2.getTextSize(label, font, font_scale, text_thickness)

            # 文字背景框
            text_x1 = x1
            text_y1 = max(0, y1 - text_h - 12)
            text_x2 = x1 + text_w + 10
            text_y2 = y1

            # 画目标框
            cv2.rectangle(vis, (x1, y1), (x2, y2), (0, 255, 0), box_thickness)

            # 画文字背景（绿色实心）
            cv2.rectangle(vis, (text_x1, text_y1), (text_x2, text_y2), (0, 255, 0), -1)

            # 画文字（黑字更清楚）
            cv2.putText(
                vis,
                label,
                (x1 + 5, y1 - 6),
                font,
                font_scale,
                (0, 0, 0),
                text_thickness,
                cv2.LINE_AA
            )

        # ===== 保存结果 =====
        save_dir = Path(OUTPUT_PROJECT)
        save_dir.mkdir(parents=True, exist_ok=True)

        save_path = save_dir / f"{img_path.stem}_result.jpg"
        cv2.imwrite(str(save_path), vis)

    print("✔ 推理完成")
    print("输出目录:", OUTPUT_PROJECT)


if __name__ == "__main__":
    main()
