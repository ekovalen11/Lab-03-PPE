import os
import cv2
import random
import glob

# Классы из data.yaml
CLASSES = ['Hardhat', 'Mask', 'NO-Hardhat', 'NO-Mask', 'NO-Safety Vest', 'Person', 'Safety Cone', 'Safety Vest', 'machinery', 'vehicle']
COLORS = [(255, 0, 0), (0, 255, 0), (0, 0, 255), (255, 255, 0), (255, 0, 255), (0, 255, 255), (128, 0, 0), (0, 128, 0), (0, 0, 128), (128, 128, 128)]

# Берем 30 случайных картинок из train и 10 из valid/test
random.seed(42)
train_imgs = glob.glob("data_split/train/images/*.jpg")
valid_imgs = glob.glob("data_split/valid/images/*.jpg")
test_imgs = glob.glob("data_split/test/images/*.jpg")

sample_imgs = random.sample(train_imgs, 30) + random.sample(valid_imgs, 5) + random.sample(test_imgs, 5)
out_dir = "reports/annotation_check"
os.makedirs(out_dir, exist_ok=True)

for img_path in sample_imgs:
    img = cv2.imread(img_path)
    if img is None: continue
    h, w, _ = img.shape
    
    # Путь к txt файлу
    base_name = os.path.splitext(os.path.basename(img_path))[0]
    txt_path = img_path.replace("images", "labels").replace(".jpg", ".txt")
    
    if os.path.exists(txt_path):
        with open(txt_path, "r") as f:
            lines = f.readlines()
            for line in lines:
                parts = line.strip().split()
                if len(parts) == 5:
                    cls_id = int(parts[0])
                    xc, yc, bw, bh = map(float, parts[1:])
                    
                    # Переводим из YOLO-формата в пиксели
                    x1 = int((xc - bw/2) * w)
                    y1 = int((yc - bh/2) * h)
                    x2 = int((xc + bw/2) * w)
                    y2 = int((yc + bh/2) * h)
                    
                    color = COLORS[cls_id % len(COLORS)]
                    cv2.rectangle(img, (x1, y1), (x2, y2), color, 2)
                    label = CLASSES[cls_id] if cls_id < len(CLASSES) else str(cls_id)
                    cv2.putText(img, label, (x1, max(y1-5, 10)), cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 2)
    
    out_path = os.path.join(out_dir, os.path.basename(img_path))
    cv2.imwrite(out_path, img)

print(f"Сохранено {len(sample_imgs)} картинок с рамками в папку {out_dir}")
