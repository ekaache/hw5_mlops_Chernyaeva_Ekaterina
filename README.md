# MLOps HW5 - Iris Classification

## Цель проекта
Демонстрация воспроизводимости ML-экспериментов с DVC.

## Как запустить
pip install -r requirements.txt
dvc repro

## Пайплайн
1. prepare: разделение данных на train/test
2. train: обучение RandomForestClassifier

## Метрики
Точность модели сохраняется в metrics.json
