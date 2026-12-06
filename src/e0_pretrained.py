import os
import random
import glob
from ultralytics import YOLO

# Загружаем стандартную модель (без обучения)
print("Загрузка yolov8n.pt...")
model = YOLO("yolov8n.pt")

# Берем 10 случайных картинок из нашей новой тестовой выборки
test_images = glob.glob("data_split/test/images/*.jpg")
random.seed(42)
sample_images = random.sample(test_images, 10)

# Делаем предсказание
print(f"Запуск предсказаний на 10 картинках...")
results = model.predict(sample_images, save=True, project="runs/ppe", name="e0_pretrained")

print("\n--- РЕЗУЛЬТАТЫ E0 ---")
for i, r in enumerate(results):
    boxes = r.boxes
    classes = [model.names[int(c)] for c in boxes.cls]
    print(f"Картинка {i+1}: найдено объектов {len(boxes)}. Классы: {set(classes)}")
