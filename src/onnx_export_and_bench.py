import time
import glob
import numpy as np
from ultralytics import YOLO

pt_path = "runs/detect/runs/ppe/e1-opora/weights/best.pt"
onnx_path = "runs/detect/runs/ppe/e1-opora/weights/best.onnx"

model_pt = YOLO(pt_path)
model_onnx = YOLO(onnx_path)

images = glob.glob("data_split/test/images/*.jpg")[:50]

# 1. Замер PyTorch на GPU
print("\nЗамер скорости PyTorch (GPU)...")
model_pt.predict(images[0], device=0, verbose=False) # device=0 принудительно включает GPU
start = time.perf_counter()
for img in images:
    res_pt = model_pt.predict(img, device=0, verbose=False)[0]
pt_time = (time.perf_counter() - start) * 1000 / len(images)

# 2. Замер ONNX на GPU
print("Замер скорости ONNX (GPU)...")
model_onnx.predict(images[0], device=0, verbose=False)
start = time.perf_counter()
for img in images:
    res_onnx = model_onnx.predict(img, device=0, verbose=False)[0]
onnx_time = (time.perf_counter() - start) * 1000 / len(images)

print("\n--- РЕЗУЛЬТАТЫ ONNX (На GPU) ---")
print(f"Скорость PyTorch: {pt_time:.2f} ms/картинка")
print(f"Скорость ONNX:    {onnx_time:.2f} ms/картинка")
print(f"Ускорение:        {pt_time / onnx_time:.2f}x")

# 3. Проверка расхождения
boxes_pt = res_pt.boxes.xyxy.cpu().numpy()
boxes_onnx = res_onnx.boxes.xyxy.cpu().numpy()
if len(boxes_pt) == len(boxes_onnx) and len(boxes_pt) > 0:
    diff = np.abs(boxes_pt - boxes_onnx)
    print(f"Максимальное расхождение по координатам: {diff.max():.4f} пикселя")
