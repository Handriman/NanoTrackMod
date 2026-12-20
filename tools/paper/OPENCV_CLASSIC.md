# Классические трекеры OpenCV для статьи

`run_opencv_classic.py` дополняет эксперименты NanoTrack на **GOT-10k val**.
Поддерживаются CSRT, **KCF**, MOSSE, MIL, MedianFlow, TLD, Boosting.
Проверяются конструкторы в `cv2` и `cv2.legacy`, с предпочтением основного API.
Список соответствует [OpenCV Tracking / Legacy API](https://docs.opencv.org/4.12.0/dc/d6b/group__tracking__legacy.html).
GOTURN, DaSiamRPN, TrackerNano и VitTrack требуют обученных сетей и не входят
в этот набор классических алгоритмов.

Нужна сборка OpenCV с contrib tracking; проверяйте возможности именно своего
окружения. Скрипт не устанавливает пакеты и не заменяет существующую сборку,
что особенно важно для OpenCV с CUDA на Jetson. Используются текущие зависимости
paper-инструментов, включая PyTorch, NumPy и Matplotlib. Для классики CUDA не нужна.

## Запуск

Проверка доступности, без датасета и без создания файлов:

```bash
python tools/paper/run_opencv_classic.py --list-trackers
```

Без `--execute` команда печатает план и проверяет структуру валидации:

```bash
python tools/paper/run_opencv_classic.py \
  --dataset-root my_got10k/val \
  --output article_results/opencv_classic_val_01
```

Полный прогон всех доступных классических трекеров:

```bash
python tools/paper/run_opencv_classic.py \
  --dataset-root my_got10k/val \
  --output article_results/opencv_classic_val_01 \
  --threads 1 --seed 2026 --execute
```

Короткая проверка или явный выбор алгоритмов:

```bash
python tools/paper/run_opencv_classic.py \
  --dataset-root my_got10k \
  --trackers CSRT KCF MOSSE \
  --videos GOT-10k_Val_000001 \
  --output article_results/opencv_classic_smoke_01 --execute
```

Каждая выходная папка должна быть новой. В режиме `ALL` недоступные алгоритмы
отмечаются `unavailable`, остальные запускаются. Если недоступный алгоритм
запрошен явно, итоговый код возврата ненулевой. Ошибка выполнения одного
алгоритма сохраняется, оставшиеся запускаются; общий код возврата ненулевой.
`Ctrl+C` сохраняет статус прерванного задания. Один процесс обслуживает один
алгоритм; задания выполняются последовательно.

```text
opencv_classic_val_01/
  plan.json                  # Версия OpenCV, API, последовательности, команды
  status.json                # success / failed / unavailable / interrupted
  logs/CSRT.log              # Отдельный журнал каждого алгоритма
  runs/opencv_csrt/
    manifest.json            # Окружение, API, seed, хеши кода и GT/cover
    summary.csv              # AO, SR, FPS, задержки и время инициализации
    per_sequence.csv
    per_frame.csv            # GT, предсказания, IoU, valid, update_ok
    latency.csv
    success_curve.csv
    loss_episodes.csv
```

Расчёт выполняет тот же `collect_tracking.py`, что используется для NanoTrack:

- Инициализация только на первом кадре каждой последовательности. GT далее
  используется только при расчёте качества, без переинициализации при потере.
- Первый кадр исключён из качества; кадры с `cover.label == 0` исключены из
  AO/SR. Если `cover.label` отсутствует, все обновления участвуют в качестве.
- AO — среднее IoU по валидным кадрам, SR — доля IoU **>=** порога.
  Это явная конвенция текущих paper-скриптов; она сохраняется и на границе порога.
- OpenCV получает округлённую целочисленную начальную рамку с пересечением
  границ изображения. Фактическая рамка записана в строке кадра 0.
- `update=False`, NaN или некорректная предсказанная рамка дают нулевую рамку
  и нулевой IoU. Последующие `update` продолжаются, возможное восстановление
  фиксируется. Исключение OpenCV считается ошибкой задания, а не потерей цели.
- Из FPS исключены чтение изображений и инициализация. `--warmup-frames N`
  исключает первые N обновлений каждой последовательности **только из времени**.
  По умолчанию N=0, как в `collect_tracking.py`.
- Параметры алгоритмов — OpenCV defaults. OpenCL отключён, число потоков
  задано явно, OpenCV RNG сбрасывается перед каждой последовательностью.
  Seed не гарантирует побитовую повторяемость разных сборок и оборудования.

## Общие таблицы и иллюстрации

Сравнение полного прогона классики с имеющимися результатами NanoTrack:

```bash
python tools/paper/compare_classic.py \
  article_results/opencv_classic_val_01 \
  article_results/full_01/models/baseline/tracking \
  article_results/full_01/models/multiban2/tracking \
  --baseline baseline \
  --dataset-root my_got10k/val \
  --example-sequences GOT-10k_Val_000001 GOT-10k_Val_000062 \
  --example-frames 1 20 50 \
  --output article_results/classic_vs_neural_val_01
```

Можно передать и корень desktop suite (`article_results/full_01`): будут взяты
все `models/*/tracking`. Выбирайте отдельные папки, если нужен конкретный набор
архитектур или если результаты suite имеют разные протоколы. Jetson-таблицы
`benchmark_onnx.py` этим инструментом не объединяются: у них иная схема измерений.

Для smoke-прогона классики можно взять соответствующее подмножество уже
сохранённого полного NanoTrack-прогона:

```bash
python tools/paper/compare_classic.py \
  article_results/opencv_classic_smoke_01 \
  article_results/full_01/models/baseline/tracking \
  --videos GOT-10k_Val_000001 --baseline baseline \
  --example-sequences GOT-10k_Val_000001 \
  --output article_results/classic_vs_neural_smoke_01
```

Скрипт требует совпадения кадров, GT, масок видимости, SR-порога и warmup.
Различия выборок приводят к ошибке: неявного пересечения нет. `--videos` явно
ограничивает **все** источники, после чего метрики и FPS пересчитываются.
Нужен один прогон каждого `model_id`. `--dataset-root` позволяет найти картинки
после переноса результатов; без него используются пути из `per_frame.csv`.
Кадры примеров имеют нумерацию с нуля; индексы за длиной видео пропускаются.

Результаты:

- `report_ru.md`, `summary.csv`: AO, SR@0.5, SR@0.75, FPS и задержки.
- `per_sequence.csv`, `comparisons.csv`, `bootstrap.csv`: качество по видео,
  парные разности AO и 95% bootstrap-интервалы относительно `--baseline`.
  Bootstrap использует равный вес видео; общий AO использует равный вес кадров.
- `quality`, `success_curves`, `quality_vs_speed`: графики в PNG, PDF и SVG.
- `<sequence>_iou`: общие покадровые кривые IoU для выбранных видео.
- `<sequence>_frame_*`: исходные кадры с GT и рамками всех выбранных трекеров.
- `sources.json`: исходные манифесты и хеши файлов; `examples.csv` фиксирует
  использованные иллюстрации. Для кадровых метрик сохраняйте исходные runs.

Классика и нейросети отмечены разными семействами: это сравнение алгоритмов,
не абляция с одинаковым обучением. Сопоставляйте скорость при одинаковом
оборудовании, потоках, нагрузке и питании. В отчёте и графике скорости указано
устройство каждого прогона; FPS прежнего GPU-прогона NanoTrack и нового
CPU-прогона OpenCV характеризуют разные режимы. Для прямого сравнения CPU
запустите NanoTrack с `--device cpu`, одинаковыми потоками и warmup, сохранив
manifest каждого опыта. Диагностические прогоны не включаются в график FPS.
Данные валидации не следует представлять как результат на скрытом test split.

## Выполненная проверка

В текущем окружении OpenCV 4.13.0 все семь алгоритмов прошли реальную
`GOT-10k_Val_000001` (60 кадров). Сравнение с сохранённым baseline из `full_01`
создало таблицы, графики и иллюстрации. Это проверка работоспособности,
а не оценка на всей валидации. Дополнительно проверены современный/legacy API,
потери и восстановление без reset, запрет разных кадров/GT/видимости,
исключение инициализации и парные разности. Полный val-прогон не выполнялся.
