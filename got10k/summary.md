# All-architecture validation

| Architecture | Status | Model | PK / WI / LR | Sweep AO | AO | SR | FPS |
| --- | --- | --- | --- | ---: | ---: | ---: | ---: |
| asym | success | mobilenetv3_small_v3_asym / AdjustLayer / DepthwiseBAN | 0.13 / 0.5 / 0.6 | 0.699333 | 0.697747 | 0.836107 | 15.745331 |
| backbone_large_s16 | success | mobilenetv3_large_s16 / AdjustLayer / DepthwiseBAN | 0.04 / 0.35 / 0.35 | 0.561004 | 0.559825 | 0.645859 | 20.218333 |
| baseline | success | mobilenetv3_small_v3 / AdjustLayer / DepthwiseBAN | 0.04 / 0.3 / 0.4 | 0.681486 | 0.675198 | 0.808262 | 18.651345 |
| head_coordatt | success | mobilenetv3_small_v3 / AdjustLayer / DepthwiseBANCoordAtt | 0.04 / 0.25 / 0.45 | 0.666960 | 0.662928 | 0.797490 | 17.472462 |
| head_coordatt_residual | success | mobilenetv3_small_v3 / AdjustLayer / DepthwiseBANCoordAttResidual | 0.08 / 0.25 / 0.45 | 0.660635 | 0.658239 | 0.784986 | 17.604826 |
| head_et | success | mobilenetv3_small_v3 / AdjustLayer / DepthwiseBANET | 0.04 / 0.3 / 0.45 | 0.668963 | 0.669238 | 0.807493 | 13.521802 |
| head_se | success | mobilenetv3_small_v3 / AdjustLayer / DepthwiseBANSE | 0.04 / 0.3 / 0.45 | 0.680762 | 0.677165 | 0.806242 | 18.230488 |
| msf_neck | success | mobilenetv3_small_v3 / MultiScaleFusionNeck / DepthwiseBAN | 0.04 / 0.45 / 0.45 | 0.670360 | 0.668844 | 0.809464 | 18.416044 |
| multiban2 | success | mobilenetv3_small_v3 / AdjustAllLayer / MultiBAN | 0.115 / 0.4 / 0.5 | 0.706136 | 0.700403 | 0.832933 | 13.413449 |
| multiban_lite | success | mobilenetv3_small_v3 / AdjustAllLayer / MultiBANLite | 0.07 / 0.475 / 0.55 | 0.683769 | 0.683194 | 0.808791 | 14.917534 |
