import os
import shutil
import random
from collections import defaultdict
import json

SOURCE_DIR = "data"
TARGET_DIR = "data_split"
SPLITS = {"train": 0.7, "valid": 0.15, "test": 0.15}
SEED = 42

# Ищем все картинки
all_images = []
for split in ["train", "valid", "test"]:
    img_dir = os.path.join(SOURCE_DIR, split, "images")
    if os.path.exists(img_dir):
        for f in os.listdir(img_dir):
            if f.endswith(('.jpg', '.jpeg', '.png')):
                all_images.append(os.path.join(split, f))

# Группируем по оригинальному имени (до _jpg.rf.)
groups = defaultdict(list)
for path in all_images:
    filename = os.path.basename(path)
    if "_jpg.rf." in filename:
        group_id = filename.split("_jpg.rf.")[0]
    else:
        group_id = os.path.splitext(filename)[0]
    groups[group_id].append(path)

# Перемешиваем группы с фиксированным seed
group_ids = list(groups.keys())
random.seed(SEED)
random.shuffle(group_ids)

# Разбиваем группы
n_train = int(len(group_ids) * SPLITS["train"])
n_valid = int(len(group_ids) * SPLITS["valid"])
train_groups = group_ids[:n_train]
valid_groups = group_ids[n_train:n_train+n_valid]
test_groups = group_ids[n_train+n_valid:]

split_dict = {"train": train_groups, "valid": valid_groups, "test": test_groups}

# Создаем папки и копируем
for split in SPLITS.keys():
    os.makedirs(os.path.join(TARGET_DIR, split, "images"), exist_ok=True)
    os.makedirs(os.path.join(TARGET_DIR, split, "labels"), exist_ok=True)

stats = {"train": 0, "valid": 0, "test": 0}

for split, g_ids in split_dict.items():
    for g_id in g_ids:
        for rel_path in groups[g_id]:
            parts = rel_path.split(os.sep)
            old_split = parts[0]
            img_name = parts[1]
            label_name = os.path.splitext(img_name)[0] + ".txt"
            
            src_img = os.path.join(SOURCE_DIR, old_split, "images", img_name)
            src_lbl = os.path.join(SOURCE_DIR, old_split, "labels", label_name)
            
            dst_img = os.path.join(TARGET_DIR, split, "images", img_name)
            dst_lbl = os.path.join(TARGET_DIR, split, "labels", label_name)
            
            shutil.copy2(src_img, dst_img)
            if os.path.exists(src_lbl):
                shutil.copy2(src_lbl, dst_lbl)
            stats[split] += 1

# Проверка на пересечения
overlap = set(train_groups).intersection(set(valid_groups))
overlap.update(set(train_groups).intersection(set(test_groups)))
overlap.update(set(valid_groups).intersection(set(test_groups)))

print("--- РАЗБИЕНИЕ ЗАВЕРШЕНО ---")
print(f"Всего уникальных оригиналов (групп): {len(group_ids)}")
print(f"Картинок в частях: {stats}")
print(f"Пересечений групп между частями: {len(overlap)} (должно быть 0)")

os.makedirs("reports", exist_ok=True)
with open("reports/split_stats.json", "w") as f:
    json.dump({"stats": stats, "groups": {k: len(v) for k, v in split_dict.items()}, "overlaps": len(overlap)}, f, indent=4)
