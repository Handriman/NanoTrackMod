# План: Lightweight SE Head Для NanoTrackV3

  ## Summary

  Добавить новый экспериментальный head для NanoTrackV3: сохранить MobileNetV3 backbone, neck, tracker/eval pipeline и GOT-
  only training, но усилить BAN head лёгкими SE attention блоками. Цель: проверить, даст ли channel recalibration прирост
  качества без потери ONNX/OpenCV-DNN совместимости.

  ## Key Changes

  - Добавить новый head-вариант на базе текущего ban_v3.py: DepthwiseBANSE.
  - Вставить SE-блоки после fusion-слоёв down_cls и down_reg, перед cls_tower и bbox_tower.
  - SE-блок:
      - AdaptiveAvgPool2d(1)
      - Conv2d(channels, channels // 4, 1)
      - ReLU
      - Conv2d(channels // 4, channels, 1)
      - Sigmoid
      - channel-wise multiplication

  - Зарегистрировать новый head в nanotrack/models/head/__init__.py как DepthwiseBANSE.
  - Добавить отдельный config, например models/config/configv3_got10k_local_head_se.yaml:
      - BAN.TYPE: DepthwiseBANSE
      - оставить mobilenetv3_small_v3, in_channels/out_channels: 96
      - оставить трекерные параметры стартово как у лучшего текущего sweep или configv3, но не смешивать с baseline config
      - новый SNAPSHOT_DIR, например models/snapshot/head_se_v1

  ## Training/Eval Strategy

  - Не менять dataset, loss, targets и tracker logic в первом эксперименте.
  - Обучать как обычный NanoTrackV3 GOT-only run.
  - После обучения прогнать sweep tracker params вокруг текущего лучшего диапазона:
      - PENALTY_K: 0.04, 0.08, 0.12, 0.16
      - WINDOW_INFLUENCE: 0.25, 0.35, 0.45, 0.55
      - LR: 0.35, 0.45

  - Сравнивать против:
      - текущего лучшего GOT-only: AO 0.670092
      - ONNX pretrained baseline: AO 0.719714

  ## Test Plan

  - Syntax/import checks:
      - python -m py_compile nanotrack/models/head/ban_v3.py nanotrack/models/head/__init__.py bin/train.py

  - Model smoke:
      - загрузить config configv3_got10k_local_head_se.yaml
      - создать ModelBuilder
      - прогнать один batch из BANDataset
      - проверить cls/loc shapes и отсутствие NaN

  - Training smoke:
      - короткий запуск на 1-2 эпохи или малом VIDEOS_PER_EPOCH
      - убедиться, что diagnostic dataset output корректный и loss убывает/не NaN

  - Full acceptance:
      - полный train
      - GOT-10k val eval
      - результат считается полезным, если лучший sweep превышает текущий 0.670092 AO

  ## Assumptions

  - Первый архитектурный эксперимент должен быть минимальным и ONNX-friendly.
  - Backbone не меняем, потому что хочется изолировать влияние head.
  - SE reduction фиксируем 4, так как при 96 каналах это даёт лёгкий bottleneck 96 -> 24 -> 96.
  - Новый head не обязан быть совместим с существующими checkpoint weights head-части; backbone pretrained остаётся
    совместимым.
