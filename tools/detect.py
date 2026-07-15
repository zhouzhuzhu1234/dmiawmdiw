from ultralytics import YOLO
import os
import time

# 加载模型（使用相对路径）
# model = YOLO("runs/segment/train2/weights/best.pt")  # 确保模型文件在当前目录
model = YOLO(r"D:\MyWork\Ph.D\空调外机检测\vision_system\models\best_screw.onnx")  # 确保模型文件在当前目录 runs/对比实验/8n/weights/best.pt runs/segment/best/weights/best.pt

# # 预测文件夹中的所有图片
source_folder = r"C:\Users\13455\xwechat_files\wxid_xd1aduubsnon22_c674\msg\file\2026-05\20260515\05"  # 替换为你的图片文件夹路径
# source_folder = "74327_EA51J64D0342_04.jpg" #mutilscale #middle

# result = model.predict(source_folder)

start_time = time.time()
results = model.predict(
    source=source_folder,
    task="detect",           # 显式指定任务类型，消除自动猜测警告
    save=True,               # 保存预测结果
    show_boxes=True,
    retina_masks=False,
    show_labels=False,
    # show_conf=False,
    save_txt=True,           # 保存标签文件
    # save_conf=False,      # 保存置信度
    # save_json=True,
    # device=0,
    imgsz=768,
    # max_det=1000,
    # exist_ok=True,
    # rect=False
    # classes=[2],
    conf=0.40,
    iou=0.4,
)

print(f"end time:{time.time() - start_time}")









# import os
# import time
# import cv2
# import numpy as np
# from ultralytics import YOLO

# def resize_with_padding(img, size=512, color=(114, 114, 114)):
#     h, w = img.shape[:2]
#     scale = min(size / w, size / h)
#     new_w, new_h = int(w * scale), int(h * scale)

#     resized = cv2.resize(img, (new_w, new_h))

#     canvas = np.full((size, size, 3), color, dtype=np.uint8)
#     x_offset = (size - new_w) // 2
#     y_offset = (size - new_h) // 2
#     canvas[y_offset:y_offset + new_h, x_offset:x_offset + new_w] = resized
#     return canvas

# model = YOLO("runs/detect/train44/weights/best.pt")  # 确保模型文件在当前目录
# source_folder = "/home/hiict/users/csc108/yw/codes/paper4/screw_dataset_pattern_05/val/images/"
# save_dir = "runs/detect/predict_1024_pad"
# os.makedirs(save_dir, exist_ok=True)

# start_time = time.time()

# results = model.predict(
#     source=source_folder,
#     save=False,
#     imgsz=768,
#     iou=0.2,
#     conf=0.4,
# )

# for r in results:
#     # 这里才是关键
#     im = r.plot(
#         boxes=True,     # 要框就 True；不要框就 False
#         labels=True,   # 不显示类别标签
#         conf=True      # 不显示置信度
#     )

#     im_1024 = resize_with_padding(im, 512)

#     file_name = os.path.basename(r.path)
#     save_path = os.path.join(save_dir, file_name)
#     cv2.imwrite(save_path, im_1024)

# print(f"end time: {time.time() - start_time}")