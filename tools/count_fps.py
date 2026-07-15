import time
import cv2
import numpy as np
import onnxruntime as ort

MODELS = {
    "best_screw.onnx": {
        "path": r"vision_system\models\best_screw_n.onnx",
        "input_size": 960,
    },
    "best_other.onnx": {
        "path": r"vision_system\models\best_other.onnx",
        "input_size": 512,
    },
}
IMAGE_PATH = r"vision_system\figs\1.jpg"

providers_to_try = [
    ["DmlExecutionProvider"],
    # ["CPUExecutionProvider"],
]

img = cv2.imread(IMAGE_PATH)
if img is None:
    raise FileNotFoundError(f"无法读取图片: {IMAGE_PATH}")

for model_name, model_info in MODELS.items():
    model_path = model_info["path"]
    input_size = model_info["input_size"]
    print(f"\n{'='*60}")
    print(f"测试模型: {model_name} (input_size={input_size})")
    print(f"{'='*60}")

    session = None
    for providers in providers_to_try:
        try:
            session = ort.InferenceSession(model_path, providers=providers)
            print(f"providers={session.get_providers()}")
            break
        except Exception as e:
            print(f"providers={providers} 加载失败: {e}")

    if session is None:
        print(f"跳过 {model_name}: 所有 provider 加载均失败")
        continue

    input_shape = session.get_inputs()[0].shape
    print("input_shape =", input_shape)

    def preprocess(img, target_size):
        img_resized = cv2.resize(img, (target_size, target_size))
        img_rgb = cv2.cvtColor(img_resized, cv2.COLOR_BGR2RGB)
        img_float = img_rgb.astype(np.float32) / 255.0
        img_chw = np.transpose(img_float, (2, 0, 1))
        img_nchw = np.expand_dims(img_chw, axis=0)
        return img_nchw

    input_name = session.get_inputs()[0].name
    input_tensor = preprocess(img, input_size)

    # 预热
    for _ in range(100):
        _ = session.run(None, {input_name: input_tensor})

    # 测速
    times = []
    for _ in range(300):
        t1 = time.perf_counter()
        outputs = session.run(None, {input_name: input_tensor})
        t2 = time.perf_counter()
        times.append((t2 - t1) * 1000)

    print(f"平均耗时: {np.mean(times):.2f} ms")
    print(f"P90耗时: {np.percentile(times, 90):.2f} ms")
    print(f"P95耗时: {np.percentile(times, 95):.2f} ms")
    print(f"P99耗时: {np.percentile(times, 99):.2f} ms")
    print(f"FPS: {1000.0 / np.mean(times):.2f}")
    print("输出张量个数:", len(outputs))
    for i, out in enumerate(outputs):
        print(f"output[{i}] shape =", out.shape)
