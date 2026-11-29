## YOLO26n Model Metrics Following 4-Fold-Cross Validation
**Description**:  Per-fold, per-class, and overall performance metrics for the nano model variant. **Fold 3 performance metrics** are displayed in the paper as **Table 7**

## Fold 0 
| |Bleached|Healthy|Overall|
|-----|-----|-----|-----|
|Precision|0.550 |0.502 |0.526 |
|Recall|0.457 |0.537 |0.497 |
|mAP50|0.491 |0.484 |0.487 |
|mAP50-95|0.295 |0.222 |0.259 |
|F1 Score|0.499 |0.499 |0.511 |

**Per-image Inference Latency**: 6.76 ms

## Fold 1
| |Bleached|Healthy|Overall|
|-----|-----|-----|-----|
|Precision|0.504 |0.459 |0.481 |
|Recall   |0.472 |0.564 |0.518 |
|mAP50    |0.456 |0.511 |0.484 |
|mAP50-95 |0.254 |0.258 |0.256 |
|F1 Score |0.488 |0.506 |0.499 |

**Per-image Inference Latency**: 3.42 ms

## Fold 2
| |Bleached|Healthy|Overall|
|-----|-----|-----|-----|
|Precision|0.592 |0.437 |0.515 |
|Recall   |0.474 |0.327 |0.400 |
|mAP50    |0.511 |0.264 |0.387 |
|mAP50-95 |0.326 |0.120 |0.223 |
|F1 Score |0.526 |0.374 |0.450 |

**Per-image Inference Latency**: 5.06 ms

## Fold 3 (Deployment Model)
| |Bleached|Healthy|Overall|
|-----|-----|-----|-----|
|Precision|0.683 |0.470 |0.577 |
|Recall   |0.479 |0.611 |0.545 |
|mAP50    |0.589 |0.512 |0.551 |
|mAP50-95 |0.273 |0.266 |0.270 |
|F1 Score |0.563 |0.532 |0.560 |

**Per-image Inference Latency**: 5.86 ms
