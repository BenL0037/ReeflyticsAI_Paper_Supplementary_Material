## FastAPI-Based Render Cloud Architecture Performance
**Description**: Measures YOLO26 inference latency and total backend processing time relative to input image resolution. These calculated values were summarized as **Table 8**.

| Image Resolution | Total Number of Detections | Total YOLO Inference Time (ms) | Total Time Spent in Backend Server (ms) |
|-----|-----|-----|-----|
|2560x1440|4|607.84 |1385.76 |
|2560x1440|3 |503.94 |1124.38 |
|2560x1440|8 |590.23 |1173.26 |
|2560x1440|6 |503.03|1182.33|
|2560x1440|2 |505.21 |1248.13 |
|1920x1080|6 |689.11 |1369.56 |
|1920x1080|6 |513.88 |1050.52 |
|1920x1080|6 |592.69|1196.59 |
|1920x1080|13 |589.04 |1130.60|
|1920x1080|1 | 571.97  |1157.09 |
|1280x720| 2 | 595.17 | 965.90 |
|1280x720| 1 | 523.49 |1216.08 |
|1280x720| 1 | 592.61 | 1215.40 |
|1280x720|10 | 561.35 |1248.17 |
|1280x720|4 |511.29 |927.52 |
|640x480| 3 |534.03 |1181.58  |
|640x480| 1 |527.57 |985.08   |
|640x480|1 |502.31 |1033.30|
|640x480|13 |550.17 |1233.17 |
|640x480|6 |515.37 |1097.96 |


