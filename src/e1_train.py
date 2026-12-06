from ultralytics import YOLO

if __name__ == '__main__':
    # Загружаем предобученную модель
    model = YOLO("yolov8n.pt")

    print("Начинаем обучение E1...")
    model.train(
        data="configs/ppe.yaml",
        epochs=30,           # Зафиксировано до сравнения (вместо 50)
        imgsz=640,
        batch=8,             # Зафиксировано (вместо 16 из-за 4ГБ VRAM)
        seed=42,
        deterministic=True,
        workers=2,           # Экономия ОЗУ
        cache=False,
        project="runs/ppe",
        name="e1-opora",
    )
    
    print("Обучение E1 завершено. Запускаем валидацию на test...")
    metrics = model.val(data="configs/ppe.yaml", split="test")
    
    print("\n--- МЕТРИКИ НА ТЕСТЕ (E1) ---")
    print(f"mAP50: {metrics.box.map50:.4f}")
    print(f"mAP50-95: {metrics.box.map:.4f}")
