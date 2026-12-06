import os
import cv2
import random
import glob
from ultralytics import YOLO

# ИСПРАВЛЕННЫЙ ПУТЬ К МОДЕЛИ
model_path = "runs/detect/runs/ppe/e1-opora/weights/best.pt"
model = YOLO(model_path)

test_images = glob.glob("data_split/test/images/*.jpg")
# Возьмем 50 картинок, чтобы найти на них ошибки
random.seed(42)
sample_imgs = random.sample(test_images, 50)

out_dir = "reports/error_gallery"
os.makedirs(out_dir, exist_ok=True)
errors_saved = 0

print("Поиск ошибок на тестовой выборке...")

for img_path in sample_imgs:
    # Делаем предсказание
    results = model.predict(img_path, conf=0.4, verbose=False)[0]
    img = cv2.imread(img_path)
    h, w, _ = img.shape
    
    # Читаем правильную разметку (GT)
    txt_path = img_path.replace("images", "labels").replace(".jpg", ".txt")
    gt_boxes = []
    if os.path.exists(txt_path):
        with open(txt_path, "r") as f:
            for line in f:
                parts = line.strip().split()
                if len(parts) == 5:
                    cls_id, xc, yc, bw, bh = map(float, parts)
                    x1, y1 = int((xc - bw/2)*w), int((yc - bh/2)*h)
                    x2, y2 = int((xc + bw/2)*w), int((yc + bh/2)*h)
                    gt_boxes.append((int(cls_id), x1, y1, x2, y2))
    
    # Ищем несоответствия
    has_error = False
    preds = results.boxes
    
    # 1. Ложноположительные (модель нашла, а в GT пусто)
    if len(gt_boxes) == 0 and len(preds) > 0:
        has_error = True
        
    # Рисуем GT (зеленым) и предсказания (красным)
    for (cls_id, x1, y1, x2, y2) in gt_boxes:
        cv2.rectangle(img, (x1, y1), (x2, y2), (0, 255, 0), 2)
        cv2.putText(img, f"GT:{model.names[cls_id]}", (x1, y1-5), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (0, 255, 0), 1)
        
    for box in preds:
        cls_id = int(box.cls[0])
        x1, y1, x2, y2 = map(int, box.xyxy[0])
        conf = float(box.conf[0])
        cv2.rectangle(img, (x1, y1), (x2, y2), (0, 0, 255), 2)
        cv2.putText(img, f"Pred:{model.names[cls_id]} {conf:.2f}", (x1, y1-5), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (0, 0, 255), 1)

    # Если ошибка есть или просто хотим сохранить пример
    if has_error or errors_saved < 10:
        out_path = os.path.join(out_dir, f"error_{errors_saved+1}_{os.path.basename(img_path)}")
        cv2.imwrite(out_path, img)
        errors_saved += 1
        if errors_saved >= 10:
            break

print(f"Сохранено {errors_saved} изображений с ошибками в {out_dir}")
print("Зеленые рамки - правильная разметка (GT). Красные - предсказание модели (Pred).")
