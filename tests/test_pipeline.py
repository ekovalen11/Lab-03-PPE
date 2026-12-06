import os
import glob
import yaml
from ultralytics import YOLO

def test_paths_and_yaml():
    # 1. Проверка YAML и путей
    with open("configs/ppe.yaml", "r") as f:
        config = yaml.safe_load(f)
    
    base_path = config['path']
    assert os.path.exists(base_path), "Папка данных не существует"
    assert len(config['names']) == 10, "Должно быть 10 классов"
    print("✅ Тест 1: YAML и пути корректны")

def test_labels_format():
    # 2. Проверка разметки
    labels = glob.glob("data_split/train/labels/*.txt")[:10]
    assert len(labels) > 0, "Файлы разметки не найдены"
    
    for lbl in labels:
        with open(lbl, "r") as f:
            for line in f:
                parts = line.strip().split()
                assert len(parts) == 5, "Строка должна содержать 5 значений"
                cls_id = int(parts[0])
                assert 0 <= cls_id <= 9, "Номер класса вне диапазона [0, 9]"
                coords = [float(x) for x in parts[1:]]
                for c in coords:
                    assert 0.0 <= c <= 1.0, "Координата вне диапазона [0, 1]"
    print("✅ Тест 2: Разметка валидна (координаты [0,1], классы [0,9])")

def test_model_schema():
    # 3. Проверка выхода модели на одном контрольном изображении
    model = YOLO("runs/detect/runs/ppe/e1-opora/weights/best.pt")
    test_img = glob.glob("data_split/test/images/*.jpg")[0]
    results = model.predict(test_img, verbose=False)
    
    assert len(results) == 1, "Модель должна вернуть список объектов"
    assert hasattr(results[0], "boxes"), "Результат не содержит атрибута boxes"
    print("✅ Тест 3: Выход модели имеет правильную схему")

if __name__ == "__main__":
    test_paths_and_yaml()
    test_labels_format()
    test_model_schema()
    print("\n🎉 Все минимальные тесты пройдены успешно!")
