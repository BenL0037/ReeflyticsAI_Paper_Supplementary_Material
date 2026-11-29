## ReeflyticsAI: From Model Screening to Low-Cost Deployment of a Deep Learning Web-Based Framework for Automated Coral Reef Health Image Assessment
### Supplementary Materials

| File | Description |
| :---  | :--- |
| [`YOLOAnnotation.py`](./YOLOAnnotation.py) | **Custom Annotation Application:** Annotates images with custom-labeled bounding boxes to prepare training dataset for model training.|
| [`TrainingDataSourceInformation.md`](./TrainingDataSourceInformation.md)  | **Dataset Metadata:** Source-level breakdown including source link, source publisher, publishing date, reef location, pre/post-augmented frame counts, total bleached vs. healthy coral instances, and source name. |
| [`TrainingDataSourceSummary.md`](./TrainingDataSourceSummary.md)  | **Summary of Dataset Metadata:** Pre-augmentation and post-augmentation summary of the training dataset including the number of video frames, number of videos, total class instances, and number of media sources. |
| [`YOLO26Hyperparameters.md`](./YOLO26Hyperparameters.md) | **YOLO26 Principal Hyperparameters:** Lists all principal hyperparameters used during YOLO26 model training. |
| [`4FoldCrossValidation.md`](./4FoldCrossValidation.md)  | **Cross-Validation Splits:** Details which data sources were assigned to each of the 4 folds. Maintains strict source-level independence and withholds all augmented variations from validation partitions. Per-class image and instance counts for each fold are displayed in **Table 1**|
| [`YOLO26mModelMetricsPerFold.md`](./YOLO26mModelMetricsPerFold.md)  | **YOLO26m Evaluation via Ultralytics:** Per-fold, per-class, and overall performance metrics for the medium model variant. |
| [`YOLO26nModelMetricsPerFold.md`](./YOLO26nModelMetricsPerFold.md)  | **YOLO26n Evaluation via Ultralytics:** Per-fold, per-class, and overall performance metrics for the nano model variant. **Fold 3** is displayed as **Table 7**|
| [`Metrics.py`](./Metrics.py) | **Per-fold Metrics Calculation:** Computes performance metrics per fold of cross-validation to generate [`YOLO26mModelMetricsPerFold.md`](./YOLO26mModelMetricsPerFold.md) and [`YOLO26nModelMetricsPerFold.md`](./YOLO26nModelMetricsPerFold.md). |
| [`SummaryMetrics.py`](./SummaryMetrics.py) | **Performance Metrics Summary:** Calculates the mean and standard deviation across four cross-validation models for the healthy coral class, bleached coral class, and overall model to generate the values in **Table 2** and **Table 3**.|
| [`CrossValidation.py`](./CrossValidation.py) | **Perform 4-fold cross-validation model training:** Trains YOLO26n models using 4-fold cross-validation.|
| [`GetPredictions.py`](./GetPredictions.py) | **Get Model Predictions:** Collects all out-of-sample predictions for bootstrapping.|
| [`Bootstrap.py`](./Bootstrap.py) | **Out-of-sample bootstrapping:** Performs out-of-sample bootstrapping given validation predictions to assess model uncertainty. This script was used to calculate **Table 4**, **Table 5**, and **Table 6**|
| [`PyTorchtoONNX.py`](./PyTorchtoONNX.py) | **YOLO Export to ONNX:** Exports a trained YOLO model to the ONNX format.|
| [`bootstrap_results.csv`](./bootstrap_results.csv)  | **Out of Sample Bootstrapping Analysis:** Per-iteration out-of-sample bootstrapping results used to construct the confidence intervals reported in the paper. |
| [`ReeflyticsAILatency.md`](./ReeflyticsAILatency.md) | **Deployment Latency Benchmarks:** Measures YOLO26 inference latency and total backend processing time relative to input image resolution. These calculated values were summarized as **Table 8**|

