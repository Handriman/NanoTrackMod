# Минимальный запуск MultiBAN и AsymTrack

Эту папку можно скопировать отдельно от NanoTrack. В ней есть только инференс:
чтение видео, выбор одного объекта на первом кадре и дальнейшее отслеживание.
OpenCV отвечает за видео, окно и сохранение; PyTorch выполняет нейросеть.
Вариант `asymtrack` здесь — **AsymNanoTrack-BAN из этого репозитория**.
Также включён MultiBAN Lite.

В `weights/` уже лежат три файла, скопированные без изменений:

| Модель (`--model`) | Файл | Источник |
| --- | --- | --- |
| `baseline` | `weights/baseline.pth` | baseline, выбранная эпоха 67 после tail fine-tuning |
| `nanotrackv2` | `weights/nanotrackv2.pth` | `models/pretrained/nanotrackv2.pth` |
| `asymtrack` | `weights/asymtrack.pth` | AsymNanoTrack-BAN, выбранная эпоха 76 после tail fine-tuning |

Точные исходные пути, размеры и SHA256 находятся в `weights/manifest.json`.
Baseline здесь — локальная модель NanoTrack v3, а не pretrained v2.
Конфиги baseline и AsymTrack сохраняют исходные D1-параметры трекинга.
Это полные исходные чекпойнты, включая имеющиеся данные обучения.

## Установка

Нужен Python 3.10+; команды ниже выполняются из корня репозитория:

```bash
python -m pip install -r minimal_tracking/requirements.txt
```

Если PyTorch уже установлен с поддержкой вашей видеокарты, используйте это
окружение. По умолчанию выбирается CUDA при наличии, иначе CPU.
Для окна нужен OpenCV с GUI (`opencv-python`), а не `opencv-python-headless`.

## Запуск

Для встроенных весов `--checkpoint` можно опустить:

```bash
python minimal_tracking/demo.py --model baseline --video bin/girl_dance.mp4
python minimal_tracking/demo.py --model nanotrackv2 --video bin/girl_dance.mp4
python minimal_tracking/demo.py --model asymtrack --video bin/girl_dance.mp4
```

Если папка перенесена отдельно, запускайте `python demo.py` из неё и указывайте
путь к своему видео. Встроенные веса и конфиги находятся относительно скрипта.

MultiBAN с существующим локальным чекпойнтом:

```bash
python minimal_tracking/demo.py --model multiban \
  --checkpoint models/snapshot/multiban2_D1_seed123456/checkpoint_e59.pth \
  --video bin/girl_dance.mp4
```

AsymNanoTrack-BAN:

```bash
python minimal_tracking/demo.py --model asymtrack \
  --checkpoint models/snapshot/asym_nanotrack_ban_D1_qkstable/checkpoint_e60.pth \
  --video bin/girl_dance.mp4 --output /tmp/asym_tracking.mp4
```

Выделите объект мышью, подтвердите Enter или пробелом. `Q` или `Esc` завершает
просмотр. Вместо файла можно передать `--video 0` для камеры.
Для MultiBAN Lite выберите `--model multiban_lite` и соответствующий чекпойнт.
Приведённые эпохи — примеры имеющихся файлов, без утверждения, что они лучшие.

Запуск без окна, с прямоугольником `x y width height` на первом кадре:

```bash
python minimal_tracking/demo.py --model multiban \
  --checkpoint models/snapshot/multiban2_D1_seed123456/checkpoint_e59.pth \
  --video bin/girl_dance.mp4 --bbox 244 161 74 70 \
  --device cpu --no-display --output /tmp/multiban_tracking.mp4
```

Координаты в примере нужно заменить на координаты вашего объекта.
`--max-frames 30` ограничивает короткий прогон. Существующий выходной файл
не перезаписывается. FPS в окне измеряет обработку трекером без чтения,
отрисовки и записи видео; выходной файл использует FPS исходного видео.

## Как устроен код

- `demo.py` — аргументы, первый кадр, выбор ROI и цикл чтения/отрисовки/записи.
- `model.py` — сборка модели, загрузка весов, кэш шаблона и прогноз.
- `tracker.py` — вырезание области поиска, декодирование рамки, штрафы и сглаживание.
- `backbone.py`, `asym_backbone.py` — MobileNetV3 и модификация с attention к шаблону.
- `head.py`, `neck.py` — корреляция, головы BAN и преобразование признаков.
- `head_v2.py` — отдельная pixelwise-голова pretrained NanoTrack v2.
- `configs/` — только параметры архитектуры и трекинга, без датасетов и обучения.

Простой API для собственного цикла OpenCV (из этой папки):

```python
import cv2
import torch
import yaml
from model import load_model
from tracker import Tracker

with open('configs/multiban.yaml') as stream:
    config = yaml.safe_load(stream)
model = load_model(config, '/absolute/path/checkpoint.pth', torch.device('cpu'))
tracker = Tracker(model, config)

capture = cv2.VideoCapture('/absolute/path/video.mp4')
try:
    ok, frame = capture.read()
    if not ok:
        raise RuntimeError('Не удалось прочитать первый кадр')
    tracker.init(frame, (244, 161, 74, 70))
    while True:
        ok, frame = capture.read()
        if not ok:
            break
        box, score = tracker.track(frame)
        # box: [x, y, width, height], score: оценка foreground от модели.
finally:
    capture.release()
```

Для MultiBAN и MultiBAN Lite веса нужно передать явно через `--checkpoint`.
Для остальных моделей можно использовать встроенные веса или указать свои.
Поддерживаются обычный `state_dict` и тренировочный
чекпойнт с ключом `state_dict`, включая префикс `module.`. Загружайте свои
доверенные файлы: тренировочные снимки читаются через `weights_only=False`.
Загрузка строгая: несовместимые архитектуры вызывают ошибку.

`--config /path/to/config.yaml` позволяет подставить свой конфиг; он определяет
архитектуру вместо `--model`. Можно использовать соответствующие полные конфиги
из исходного репозитория: лишние секции игнорируются. Для NanoTrack v2 используйте
встроенный `configs/nanotrackv2.yaml`: в нём явно выбрана голова `DepthwiseBANV2`
и карта выхода 16×16. Параметры трекера должны
соответствовать эксперименту и чекпойнту. Здесь сохранены исходные D1-настройки,
включая BGR 0..255 без нормализации и однократный расчёт шаблона.

Код адаптирован из NanoTrack: убраны обучение, другие архитектуры и диагностика,
сохранены имена тензоров и вычисления инференса. Лицензия — Apache 2.0, см. `LICENSE`.
