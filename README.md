# HW5. Распределённый K-Means на PySpark (без MLlib)

Данные: воспроизводимый синтетический набор (1 000 000 объектов, 8 признаков, id, seed 42).
Лицензия не нужна: алгоритм генерации описан в `src/prepare_data.py` и `configs/data.yaml`.

## Окружение
Ubuntu 24.04 (WSL2), Python 3.12, Java 17, PySpark 4.3.0 (точные версии в `requirements.txt`).
```bash
sudo apt install -y openjdk-17-jdk python3-venv
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
```
Предупреждение PySpark про pandas >= 3.0 безвредно: pandas-API Spark не используется.

## Получение данных
```bash
python -m src.prepare_data
sha256sum -c results/control_checksum.txt      # контрольная сумма набора на 10 000 объектов
```
Большой файл `data/features.parquet` в репозиторий не входит (в `.gitignore`), создаётся этой командой.

## Тесты (одна команда)
```bash
python -m pytest -q          # 20 тестов, ~1 минута
```

## Полный запуск
```bash
python -m src.run_kmeans                       # основной запуск: k=6, seed 0
python -m src.experiments                      # инициализации, локоть, силуэт
for n in 1000000 100000; do for impl in ours mllib; do
  python -m src.compare_mllib --impl $impl --n $n; done; done
python -m src.compare_mllib --summarize        # сводка по всем запускам
python -m src.summarize_comparison             # сводка по запускам с одинаковым качеством
```
Параметры: `configs/data.yaml`, `configs/kmeans.yaml`, `configs/experiments.yaml`.

## Ожидаемые файлы
- `results/data_profile.json`, `scaler.json`, `control_checksum.txt`, `tests/data/control_10k.csv`
- `results/centers.json`, `results/history.csv` (основной запуск), `data/predictions.parquet` (в git не входит; строится командой `python -m src.run_kmeans`)
- `results/init_comparison.csv`, `init_summary.csv`, `elbow_runs.csv`, `elbow_table.csv`, `k_selection.json`, `cluster_profile.csv`, `elbow.png`, `init_comparison.png`
- `results/raw_measurements.csv`, `mllib_comparison.csv`, `mllib_comparison_same_quality.csv`
- `results/failure_case_seed42_*`: пример плохого локального минимума (разобран в отчёте)
- `report.md`

## Ресурсы
Проверено на: 18 логических ядер, 7.5 ГБ ОЗУ (WSL2). Spark `local[8]`, память драйвера 3 ГБ.
Пик памяти дерева процессов около 3.3 ГБ при N = 10⁶. Диск: `features.parquet` ~70 МБ.
Время: тесты ~1 мин, основной запуск ~1 мин, `src.experiments` ~10–15 мин, сравнение с MLlib несколько минут.

## Примечание о сборе данных на драйвер
При обучении на драйвер приходят только k центров и k агрегатов. Исключение только для оценки качества:
фиксированная выборка 4000 строк (`id % 250 == 0`, 0.4%) для силуэта; в обучении она не участвует.
