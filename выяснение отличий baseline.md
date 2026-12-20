## Итог

   Сравнение                              cls max abs    loc max abs    Вывод
  ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━  ━━━━━━━━━━━━━  ━━━━━━━━━━━━━  ━━━━━━━━━━━━━━━
   baseline PyTorch ↔ его ONNX               0.000186       0.000530    Совпадают
  ─────────────────────────────────────  ─────────────  ─────────────  ───────────────
   официальный PTH ↔ официальный ONNX        0.000169       0.001270    Совпадают
  ─────────────────────────────────────  ─────────────  ─────────────  ───────────────
   baseline PyTorch ↔ официальный ONNX        12.3915        43.8026    Сильно разные
  ─────────────────────────────────────  ─────────────  ─────────────  ───────────────
   baseline PyTorch ↔ официальный PTH         12.3915        43.8026    Та же разница

  То есть официальный ONNX ведёт себя как официальный PTH, а baseline — как его собственный ONNX. Export и tracker pipeline исправны.

  ## RGB/BGR и нормализация

  Обе реализации получают:

  - BGR из cv2.imread;
  - формат NCHW;
  - float32;
  - диапазон 0…255;
  - без деления на 255;
  - без mean/std normalization;
  - без перестановки BGR → RGB.

  PyTorch crop прямо делает только transpose, batch dimension и astype(float32): nanotrack/tracker/base_tracker.py:86.

  ONNX pipeline делает то же самое: bin/test_onnx_opencv.py:70.

  В ONNX backbone нет встроенных Sub или Div: первым преобразованием является свёртка. Значит скрытой нормализации внутри ONNX тоже нет.

  ## Template/search crop

  На тесте использовались:

  - видео GOT-10k_Val_000001;
  - template 00000001.jpg;
  - search 00000002.jpg;
  - template 127×127;
  - search 255×255;
  - одинаковые center, context и channel average.

  Это не простой crop внутри изображения: тест реально задействовал padding:

  - template source size 768, padding сверху 7, снизу 41;
  - search source size 1542, padding слева 365, сверху 394, снизу 428.

  Сравнение PyTorch crop и независимой копии ONNX/OpenCV crop:

  - template: max_abs = 0;
  - search: max_abs = 0.

  То есть crop, округление размеров, padding средним BGR-цветом и cv2.resize идентичны.

  ## Stride, point grid и loc decoder

  Подтверждено:

  - stride: 16;
  - output: 15×15;
  - точек: 225;
  - первая точка: (-112, -112);
  - центральная: (0, 0);
  - последняя: (112, 112).

  PyTorch и ONNX используют одинаковый порядок точек и одинаковое декодирование:

  x1 = point_x - loc[0]
  y1 = point_y - loc[1]
  x2 = point_x + loc[2]
  y2 = point_y + loc[3]

  Результаты независимой проверки:

  - point grid: точное совпадение;
  - decoded loc: max_abs = 0;
  - softmax score: max_abs = 3.73e-9.

  PyTorch-реализация находится в nanotrack/tracker/nano_tracker.py:29, ONNX-вариант — в bin/test_onnx_opencv.py:86.

  ## Какой checkpoint находится в официальном ONNX

  С практической однозначностью официальный ONNX экспортирован из:

  models/pretrained/nanotrackv3.pth

  Характеристики:

  - checkpoint epoch: 35;
  - SHA-256: 4f0d25108385a67bdec5fa01ca37c74acb72343b53996dd645fe18b86e512e69;
  - backbone: mobilenetv3_small_v3;
  - backbone output: 96×8×8 для template, 96×16×16 для search;
  - head: DepthwiseBAN;
  - ONNX producer: PyTorch 1.10;
  - opset: 14.

  Официальный PTH загружен с strict=True. Он совпал с официальным ONNX:

  - на реальной template/search паре;
  - на двух дополнительных детерминированных случайных probe-парах;
  - на zf, xf, cls и loc;
  - на полном первом tracker step.

  На случайных probes максимальная ошибка официального PTH против официального ONNX была всего 8.77e-5 по loc.

  ## Baseline PyTorch против его экспорта

  Использован именно:

  - config: models/config/configv3_base.yaml;
  - checkpoint: models/snapshot/baseline_e49.pth;
  - epoch: 49;
  - SHA-256: 359b05bfb4679f2592608ae6992bddcc319a1efd28587f38845baa4a79f7ed92.

  Результат на реальной паре:

   Tensor    Max abs    Mean abs    Cosine
  ━━━━━━━━  ━━━━━━━━━  ━━━━━━━━━━  ━━━━━━━━
   zf        1.36e-5     2.12e-6       ≈ 1
  ────────  ─────────  ──────────  ────────
   xf        6.75e-4     7.27e-5       ≈ 1
  ────────  ─────────  ──────────  ────────
   cls       1.86e-4     3.77e-5       ≈ 1
  ────────  ─────────  ──────────  ────────
   loc       5.30e-4     8.16e-5       ≈ 1

  На случайных probes loc max_abs не превысил 8.77e-5.

  Следовательно, экспорт baseline корректен.

  ## Полный tracker pipeline

  Для одного и того же baseline были сравнены:

  - настоящий NanoTracker с PyTorch;
  - экспортированный baseline ONNX через OpenCV;
  - независимый NumPy decoder, penalty, window и bbox update.

  Результат первого шага:

  - выбран один и тот же grid index: 112;
  - score совпал точно;
  - максимальная разница итогового bbox: 0.000384 px.

  Для официального PTH против официального ONNX:

  - score совпал точно;
  - максимальная разница bbox: 0.000411 px.

  Это обычный float/OpenCV numerical noise. Он не способен объяснить расхождение AO.

  ## Где начинается реальный разрыв

  Разница присутствует уже на backbone features:

   Tensor         Baseline ↔ официальный ONNX, max abs    Mean abs
  ━━━━━━━━━━━━━  ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━  ━━━━━━━━━━
   template zf                                  5.9149      0.7425
  ─────────────  ──────────────────────────────────────  ──────────
   search xf                                    7.6160      0.9160
  ─────────────  ──────────────────────────────────────  ──────────
   cls                                         12.3915      4.1550
  ─────────────  ──────────────────────────────────────  ──────────
   loc                                         43.8026     11.0758

  Причём baseline против официального PTH даёт практически те же числа. Значит ONNX export здесь ни при чём.

  Структура checkpoint одинаковая — по 438 tensors и одинаковые ключи, — но совпадают только 6 из 438 tensors. Это одна архитектура с существенно разными обученными
  весами.

  Окончательный вывод: RGB/BGR, нормализация, crop, padding, resize, stride, grid, loc decoder, ONNX export и tracker pipeline корректны и согласованы. Разрыв
  baseline относительно NanoTrackV3 находится в обученных весах и, следовательно, в training data/recipe/checkpoint selection.
