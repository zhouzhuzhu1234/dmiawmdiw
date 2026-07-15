from ultralytics import YOLO
import time
import cv2

# 加载 ONNX 模型
start = time.time()
model = YOLO(r"D:\MyWork\Ph.D\空调外机检测\vision_system\models\best.onnx")
img = cv2.imread(r"D:\MyWork\Ph.D\空调外机检测\vision_system\figs\5.jpg")

# 对 1.jpg 推理
results = model.predict(
    source=img,
    imgsz=768,
    conf=0.2,
    iou=0.4,
    device="cpu",
    save=False
)

print(time.time()-start)
print("推理完成，结果已保存。")
