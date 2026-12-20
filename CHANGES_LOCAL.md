# Локальные изменения NanoTrack

Дата: 2026-06-29

Этот файл фиксирует изменения, внесённые поверх оригинальной кодовой базы NanoTrack в текущем workspace.

## 1. Совместимость с Python 3.12 / NumPy / Cython

### `toolkit/utils/region.pyx`

Исправлен импорт Cython `.pxd` для сборки с современным Cython:

```python
# было
cimport c_region

# стало
from . cimport c_region
```

После этого был пересобран Cython extension, появился артефакт:

```text
toolkit/utils/region.cpython-312-x86_64-linux-gnu.so
```

Также Cython регенерировал:

```text
toolkit/utils/region.c
```

### `nanotrack/datasets/augmentation.py`

Исправлена несовместимость с новым NumPy, где `np.float` удалён:

```python
# было
mapping = np.array([[a, 0, c], [0, b, d]]).astype(np.float)

# стало
mapping = np.array([[a, 0, c], [0, b, d]], dtype=np.float32)
```

## 2. CPU/GPU-safe обучение и загрузка модели

### `bin/train.py`

Оригинальный код всегда вызывал `.cuda()`. Теперь устройство выбирается по фактической доступности CUDA:

```python
cfg.CUDA = cfg.CUDA and torch.cuda.is_available()
device = torch.device('cuda' if cfg.CUDA else 'cpu')
logger.info("training device: {}".format(device))
model = ModelBuilder().to(device).train()
```

В логах теперь видно, где реально идёт обучение:

```text
training device: cuda
```

или

```text
training device: cpu
```

### `nanotrack/models/model_builder.py`

Batch tensors теперь переносятся на устройство модели, а не принудительно на CUDA:

```python
device = next(self.parameters()).device
template = data['template'].to(device)
search = data['search'].to(device)
label_cls = data['label_cls'].to(device)
label_loc = data['label_loc'].to(device)
```

### `nanotrack/models/loss.py`

Убраны принудительные `.cuda()` для индексов positive/negative samples.

Также добавлена обработка batch без positive points:

```python
if pos.numel() == 0:
    return pred_loc.sum() * 0.0
```

Это предотвращает падение/NaN в IoU loss на маленьких или сильно negative batch.

### `nanotrack/utils/model_load.py`

`restore_from()` теперь грузит checkpoint на доступное устройство:

```python
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
ckpt = torch.load(ckpt_path, map_location=device)
```

## 3. Стабилизация NaN при обучении

В BAN heads bbox-регрессия раньше делала прямой `exp()`:

```python
bbox_reg = torch.exp(bbox_reg)
```

При больших значениях это могло давать `inf`, после чего IoU loss превращался в `nan`.

Исправлено во всех версиях головы:

- `nanotrack/models/head/ban_v1.py`
- `nanotrack/models/head/ban_v2.py`
- `nanotrack/models/head/ban_v3.py`

Теперь:

```python
bbox_reg = torch.exp(torch.clamp(bbox_reg, min=-10, max=10))
```

Это не косметическая правка: она влияет на численную стабильность обучения.

## 4. Подготовка GOT-10k под NanoTrack training format

Добавлен скрипт:

```text
tools/prepare_got10k_nanotrack.py
```

Назначение: конвертировать raw GOT-10k формат:

```text
my_got10k/train/<video>/00000001.jpg
my_got10k/train/<video>/groundtruth.txt  # x,y,w,h
```

в формат, который ждёт `nanotrack.datasets.BANDataset`:

```text
prepared_data/GOT-10k/crop511/<video>/<frame>.00.x.jpg
prepared_data/GOT-10k/train.json
```

Команда для subset:

```bash
python tools/prepare_got10k_nanotrack.py \
  --src my_got10k \
  --dst prepared_data/GOT-10k \
  --subset train \
  --max-videos 20 \
  --num-workers 4
```

Команда для полного train после освобождения места:

```bash
python tools/prepare_got10k_nanotrack.py \
  --src my_got10k \
  --dst prepared_data/GOT-10k \
  --subset train \
  --num-workers 8
```

Созданные данные в текущем workspace:

```text
prepared_data/GOT-10k/crop511/
prepared_data/GOT-10k/train.json
```

## 5. Локальный config для обучения на подготовленном GOT-10k

Добавлен config:

```text
models/config/configv3_got10k_local.yaml
```

Он основан на `configv3.yaml`, но использует только GOT:

```yaml
DATASET:
  NAMES:
  - 'GOT'
  GOT:
    ROOT: 'prepared_data/GOT-10k/crop511'
    ANNO: 'prepared_data/GOT-10k/train.json'
```

Этот config в процессе работы менялся под локальные эксперименты. Текущее состояние в файле является фактическим рабочим состоянием workspace.

Команда обучения:

```bash
python bin/train.py --cfg ./models/config/configv3_got10k_local.yaml
```

## 6. Test / Eval на `my_got10k` без обязательного `datasets/GOT-10k`

### `bin/test.py`

Добавлены аргументы:

```bash
--dataset_root
--skip_eval
```

Теперь можно запускать GOT-10k val напрямую из `my_got10k`:

```bash
python bin/test.py \
  --dataset GOT-10k \
  --dataset_root my_got10k \
  --config ./models/config/configv3_got10k_local.yaml \
  --snapshot ./models/snapshot/checkpoint_e49.pth \
  --tracker_name nanotrack_local_e49 \
  --num 1
```

Быстрая проверка одного видео без eval:

```bash
python bin/test.py \
  --dataset GOT-10k \
  --dataset_root my_got10k \
  --config ./models/config/configv3_got10k_local.yaml \
  --snapshot ./models/snapshot/checkpoint_e49.pth \
  --tracker_name nanotrack_local_e49 \
  --video GOT-10k_Val_000001 \
  --skip_eval \
  --num 1
```

Также `bin/test.py` теперь CPU/GPU-safe при загрузке модели:

```python
model = load_pretrain(model, args.snapshot).to(device).eval()
```

И исправлены `np.int` aliases в VOT visualization branch на `np.int32`.

### `bin/eval.py`

Добавлен `--dataset_root`; GOT-10k eval теперь использует этот root вместо жёсткого `datasets/GOT-10k`.

### `toolkit/datasets/got10k.py`

Исправлена хрупкая генерация относительных путей кадров:

```python
# было
img_names=[x.split('/GOT-10k/')[-1] for x in img_names]

# стало
img_names = [os.path.relpath(x, dataset_root) for x in img_names]
```

Это позволяет использовать путь `my_got10k`, а не только каталог с literal-именем `GOT-10k`.

## 7. Визуализация результатов GOT-10k

Добавлен скрипт:

```text
tools/visualize_got10k_result.py
```

Назначение: рендерить MP4 с наложением ground truth и prediction bbox.

Пример:

```bash
python tools/visualize_got10k_result.py \
  --dataset_root my_got10k \
  --tracker_name nanotrack_local_e49 \
  --video GOT-10k_Val_000001
```

Выход:

```text
visualizations/nanotrack_local_e49_GOT-10k_Val_000001.mp4
```

Цвета:

- `GT` - зелёный
- `PRED` - красно-синий

## 8. Созданные runtime artifacts

В ходе проверки и обучения были созданы runtime-файлы. Это не изменения исходного кода, но они есть в workspace:

```text
logs/
models/snapshot/checkpoint_e*.pth
prepared_data/
reports/
results/GOT-10k/
visualizations/
toolkit/utils/region.cpython-312-x86_64-linux-gnu.so
```

`my_got10k/` также находится в workspace как пользовательский датасет.

## 9. Проверки, которые выполнялись

Синтаксис:

```bash
python -m py_compile bin/train.py bin/test.py bin/eval.py
python -m py_compile nanotrack/models/model_builder.py nanotrack/models/loss.py nanotrack/utils/model_load.py
python -m py_compile nanotrack/models/head/ban_v1.py nanotrack/models/head/ban_v2.py nanotrack/models/head/ban_v3.py
python -m py_compile tools/prepare_got10k_nanotrack.py tools/visualize_got10k_result.py
```

Dataset smoke-check:

```text
template:  (3, 127, 127)
search:    (3, 255, 255)
label_cls: (15, 15)
label_loc: (4, 15, 15)
```

Проверка NaN/Inf в данных:

```text
checked 2000 bad []
```

Быстрый forward/loss после clamp:

```text
ok 10 batches
```

## 10. Важные замечания

- Если обучение уже начало писать NaN, не стоит продолжать из checkpoint, записанного после появления NaN.
- Для полного обучения нужен полный `crop511`, а не subset из первых 20 видео.
- Текущая кодовая база теперь может работать и на CPU, и на CUDA, но фактическое устройство видно по строке лога `training device: ...`.
- `toolkit/utils/region.c` изменён автоматически Cython при пересборке под Python 3.12.
