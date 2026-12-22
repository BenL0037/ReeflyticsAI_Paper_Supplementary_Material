## ReeflyticsAI: From Model Screening to Low-Cost Deployment of a Deep Learning Web-Based Framework for Automated Coral Reef Health Image Assessment
### Supplementary Materials

| File | Description |
| :---  | :--- |
| [`S1-YOLO-Annotation.py`](./S1-YOLO-Annotation.py) | **Custom Annotation Application:** Annotates images with custom-labeled bounding boxes to prepare training dataset for model training.|
| [`S2-Training-Data-Source-Info.md`](./S2-Training-Data-Source-Info.md)  | **Dataset Metadata:** Source-level breakdown including source link, source publisher, publishing date, reef location, pre/post-augmented frame counts, total bleached vs. healthy coral instances, and source name. |
| [`S3-Training-Data-Source-Summary.md`](./S3-Training-Data-Source-Summary.md)  | **Summary of Dataset Metadata:** Pre-augmentation and post-augmentation summary of the training dataset including the number of video frames, number of videos, total class instances, and number of media sources. |
| [`S4-YOLO26-Hyperparameters.md`](./S4-YOLO26-Hyperparameters.md) | **YOLO26 Principal Hyperparameters:** Lists all principal hyperparameters used during YOLO26 model training. |
| [`S5-Cross-Validation.py`](./S5-Cross-Validation.py) | **Perform 4-fold cross-validation model training:** Trains YOLO26n models using 4-fold cross-validation.|
| [`S6-4-Fold-Cross-Validation.md`](./S6-4-Fold-Cross-Validation.md)  | **Cross-Validation Splits:** Details which data sources were assigned to each of the 4 folds. Maintains strict source-level independence and withholds all augmented variations from validation partitions. Per-class image and instance counts for each fold are displayed in **Table 1**|
| [`S7-Summary-Metrics.py`](./S7-Summary-Metrics.py) | **Performance Metrics Summary:** Calculates the mean and standard deviation across four cross-validation models for the healthy coral class, bleached coral class, and overall model to generate the values in **Table 2** and **Table 3**.|
| [`S8-Get-Predictions.py`](./S8-Get-Predictions.py) | **Get Model Predictions:** Collects all out-of-sample predictions for bootstrapping.|
| [`S9-Bootstrap.py`](./S9-Bootstrap.py) | **Out-of-sample bootstrapping:** Performs out-of-sample bootstrapping given validation predictions to assess model uncertainty. This script was used to calculate **Table 4**, **Table 5**, and **Table 6**|
| [`S10-Held-Out-Test.py`](./Held-Out-Test.py) | **Held Out Test Set:** Performs evaluation on a held-out test set and calculates model performance for all 4 folds of cross-validation. Used to calculate [`S15-Held-Out-Test-Performance.md`](./S15-Held-Out-Test-Performance.md). The mean and SD of the performance metrics are presented in **Table 7** |
| [`S11-Metrics.py`](./S11-Metrics.py) | **Per-fold Metrics Calculation:** Computes performance metrics per fold of cross-validation to generate [`S13-YOLO26n-Model-Metrics-Per-Fold.md`](./S13-YOLO26n-Model-Metrics-Per-Fold.md) and [`S14-YOLO26m-Model-Metrics-Per-Fold.md`](./S14-YOLO26m-Model-Metrics-Per-Fold.md). |
| [`S12-PyTorchtoONNX.py`](./S12-PyTorchtoONNX.py) | **YOLO Export to ONNX:** Exports a trained YOLO model to the ONNX format.|
| [`S13-Bootstrap-Iteration-Results.csv`](./S13-Bootstrap-Iteration-Results.csv)  | **Out of Sample Bootstrapping Analysis:** Per-iteration out-of-sample bootstrapping results used to construct the confidence intervals reported in the paper. |
| [`S14-YOLO26n-Model-Metrics-Per-Fold.md`](./S14-YOLO26n-Model-Metrics-Per-Fold.md)  | **YOLO26n Evaluation via Ultralytics:** Per-fold, per-class, and overall performance metrics for the nano model variant. **Fold 3** is displayed as **Table 8**|
| [`S15-Held-Out-Test-Performance.md`](./S15-Held-Out-Test-Performance.md)  | **Held-Out Test Set Performance:** Per-fold, per-class, and overall performance metrics for all four trained YOLO26n cross-validation models on the held-out test set. **Fold 3** is displayed as **Table 9**.|
| [`S16-YOLO26m-Model-Metrics-Per-Fold.md`](./S16-YOLO26m-Model-Metrics-Per-Fold.md)  | **YOLO26m Evaluation via Ultralytics:** Per-fold, per-class, and overall performance metrics for the medium model variant. |
| [`S17-ReeflyticsAILatency.md`](./S17-ReeflyticsAILatency.md) | **Deployment Latency Benchmarks:** Measures YOLO26 inference latency and total backend processing time relative to input image resolution. These calculated values were summarized as **Table 10**|

