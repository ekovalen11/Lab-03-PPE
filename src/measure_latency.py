import time
import glob
import numpy as np
from ultralytics import YOLO
import cv2

model_path = "runs/detect/runs/ppe/e1-opora/weights/best.pt"
model = YOLO(model_path)

test_images = glob.glob("data_split/test/images/*.jpg")[:100]
latencies = []

print("Замер задержки на 100 изображениях...")
for img_path in test_images:
    start_time = time.perf_counter()
    
    # 1. Чтение и декодирование (OpenCV)
    img = cv2.imread(img_path)
    
    # 2. Инференс (включает ресайз, работу модели и NMS)
    results = model.predict(img, conf=0.4, verbose=False)
    
    end_time = time.perf_counter()
    latencies.append((end_time - start_time) * 1000) # в миллисекундах

latencies = np.array(latencies)
median_lat = np.median(latencies)
p95_lat = np.percentile(latencies, 95)
mean_lat = np.mean(latencies)

print("\n--- СИСТЕМНАЯ ОЦЕНКА (LATENCY) ---")
print(f"Средняя задержка (Mean): {mean_lat:.2f} ms")
print(f"Медиана (p50): {median_lat:.2f} ms")
print(f"95-й процентиль (p95): {p95_lat:.2f} ms")
