from ultralytics import YOLO

if __name__ == '__main__':
    model = YOLO("yolov8n.pt")

    print("Начинаем обучение E2 (imgsz=512)...")
    model.train(
        data="configs/ppe.yaml",
        epochs=30,           # Не меняем
        imgsz=512,           # ГИПОТЕЗА E2: уменьшаем размер с 640 до 512
        batch=8,             # Не меняем
        seed=42,             # Не меняем
        deterministic=True,  # Не меняем
        workers=2,           # Не меняем
        cache=False,         # Не меняем
        project="runs/ppe",
        name="e2-imgsz512",
    )
    
    print("Обучение E2 завершено. Запускаем валидацию на test...")
    metrics = model.val(data="configs/ppe.yaml", split="test")
    
    print("\n--- МЕТРИКИ НА ТЕСТЕ (E2) ---")
    print(f"mAP50: {metrics.box.map50:.4f}")
    print(f"mAP50-95: {metrics.box.map:.4f}")
