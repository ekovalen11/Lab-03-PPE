# Лабораторная работа №3: Промышленная видеоаналитика (YOLOv8)

## Описание
Адаптация модели обнаружения объектов YOLOv8 для поиска средств индивидуальной защиты (СИЗ) на строительной площадке.

## Оборудование (на котором выполнялась работа)
* **ОС:** Linux Ubuntu
* **CPU:** Intel Core i5-9300H (4 ядра / 8 потоков)
* **RAM:** 8 ГБ
* **GPU:** NVIDIA GeForce GTX 1650 Mobile (4 ГБ VRAM)
* **Драйвер NVIDIA:** 595.112.07 (CUDA 12.1)

## Установка и запуск
1. Создайте виртуальное окружение и активируйте его:
   ```bash
   python3 -m venv .venv
   source .venv/bin/activate

2. Установка зависимостей:
   ```bash
   pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu121
   pip install ultralytics kagglehub onnxruntime-gpu==1.26.0

3. Скачивание данных(датасет) и подготовка разбиения:
   ```bash
   python src/prepare_data.py

4. Запуск обучения(E1):
   ```bash
   python src/e1_train.py

5. Запуск экспорта и замер ONNX:
   ```bash
   python src/onnx_export_and_bench.py

## Структура проекта 
* **configs/** — конфигурации YAML для обучения
* **data/** — паспорт данных и исходные данные (не коммитятся)
* **src/** — скрипты для обучения, оценки, визуализации и замеров
* **tests/** — минимальные автоматические тесты
* **reports/** — отчеты, графики и галереи ошибок
* **runs/** — результаты работы Ultralytics (не коммитятся)

## Использование ИИ
В ходе работы применялся ИИ-ассистент для генерации скриптов разбиения данных, поиска ошибок конфигурации CUDA/ONNX и написания шаблонов отчетов. Все сгенерированные фрагменты кода проверены запуском в среде и тестами (tests/test_pipeline.py). Риски утечки данных и небезопасного кода отсутствуют.
EOF

# PPE Detection for Construction Site Safety using YoloV8

![Alt text](assets/videoconstruc2.gif)
> 4,764 workers died on the job in 2020 (3.4 per 100,000 full-time equivalent workers). Workers in transportation and material moving occupations and construction and extraction occupations accounted for nearly half of all fatal occupational injuries (47.4 percent), representing 1,282 and 976 workplace deaths, respectively. 
>
> *Occupational Safety and Health Administration (US Department of Labour)*


## Introduction

There have been various accidents in construction sites, due to the lack of safety equipments for workers. The aim of this project was to detect PPE on a worker, which can be further used for tracking and triggerring alarm (safety monitoring) in future. We use the dataset provided by Roboflow on [**Construction Site Safety Image Dataset**](https://universe.roboflow.com/roboflow-universe-projects/construction-site-safety). 

For easier use the dataset is already uploaded here: [**Kaggle Dataset**](https://www.kaggle.com/datasets/snehilsanyal/construction-site-safety-image-dataset-roboflow).

The dataset consists of 2801 image samples with labels in YoloV8 format. These images are split into `train: 2605`, `valid: 114` and `test: 82` sets. Each folder consists of `images` and `labels` folders.

There are 10 classes to detect from the dataset: 

**'Hardhat', 'Mask', 'NO-Hardhat', 'NO-Mask', 'NO-Safety Vest', 'Person', 'Safety Cone', 'Safety Vest', 'machinery', 'vehicle'**


![](assets/ppe.webp)


## Setup

The code was run on Kaggle, with a P100 GPU. We installed the `ultralytics` library by [**Ultralytics**](https://docs.ultralytics.com) to run YoloV8 custom object detection on the dataset.

For more information check out this notebook: [**Check yo'self before you wreck yo'self - CSS EDA**](https://www.kaggle.com/code/snehilsanyal/check-yo-self-before-you-wreck-yo-self-css-eda). 

**Note:** This repository contains all the results, visualizations and best model after custom training on the dataset.

## File Hierarchy

1. `data` folder consists of the yaml file required for training. It also contains 3 folders `train`, `valid` and `test`. Each of these folders have 2 subfolders `images` (with .jpg files) and `labels` (with .txt annotations).
2. `results` folder consists of the prediction results of the model, confusion matrix plot, visualizations of the train and valid batches and PR curves.
3. `models` folder consists of 2 models, `yolov8n.pt` which is the pre-trained model on COCO128.yaml and `best.pt` which is the custom trained yolov8n model on our dataset.
4. `source_files` folder consists of videos and images for evaluation of our custom trained model.
5. `output` folder consists of output produced by our custom object detection model after 100 epochs of training.



## Code

```
├───.ipynb_checkpoints
├───assets
├───data
├───├──data.yaml
├───├──ppe_data.yaml
│   ├───test
│   │   ├───images
│   │   └───labels
│   ├───train
│   │   ├───images
│   │   └───labels
│   └───valid
│       ├───images
│       └───labels
├───models
├───output
│   └───output_yolov8n_100e
├───results
└───source_files
```

## Results

The training of YoloV8n model was done for 100 epochs and was completed in 2.719 hours. After training, we get the following results:

![Alt text](results/confusion_matrix.png)

![Alt text](results/train_batch14672.jpg)

![Alt text](results/val_batch2_pred.jpg)

![Alt text](results/results.png)

## Outputs

![Alt text](output/output_yolov8n_100e/construction-safety.jpg)
![Alt text](output/output_yolov8n_100e/portrait-of-woman-with-mask-and-man-with-safety-glasses-on-a-construction-HX01FH.jpg)
![Alt text](output/output_yolov8n_100e/two-young-construction-workers-wearing-555864.jpg)
## Future Work

1. Train the model for more epochs.
2. Compare with 4 other models by YoloV8.
3. Create ID tracking of workers and save bounding boxes of workers not wearing proper PPE.
4. ML App deployment with alarm trigerring.

## Идентификатор коммита
Связь метрик с коммитом будет зафиксирована в финальном обновлении.
