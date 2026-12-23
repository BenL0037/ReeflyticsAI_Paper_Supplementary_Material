#Description: Performs evaluation on a held-out test set and calculates model performance for all 4 folds of cross-validation.
import numpy as np
import torch
from pathlib import Path
from types import SimpleNamespace
from PIL import Image
from ultralytics import YOLO
from ultralytics.engine.validator import BaseValidator
from ultralytics.utils.metrics import ap_per_class, box_iou

REPORT_CLASSES = [0, 1]
METRICS = ["precision", "recall", "f1", "AP50", "AP50-95"]
IOU_THRESHOLDS = np.linspace(0.50, 0.95, 10, dtype=np.float32)
image_directory = Path("PATH/TO/IMAGE/DIR")
label_directory = Path("PATH/TO/LABEL/DIR")
CONFIDENCE = 0.001
IMAGE_SIZE = 640
BATCH_SIZE = 16
MAX_DETECTIONS = 300
EXCLUDE_AUGMENTED = True

ULTRALYTICS_VALIDATOR = SimpleNamespace(iouv=torch.tensor(IOU_THRESHOLDS,dtype=torch.float32))
def match_predictions(pred_boxes,pred_cls,ground_truth_boxes,ground_truth_class):
    pred_boxes = torch.as_tensor(pred_boxes, dtype=torch.float32).reshape(-1, 4)
    pred_cls = torch.as_tensor(pred_cls, dtype=torch.int64).reshape(-1)
    ground_truth_boxes = torch.as_tensor(ground_truth_boxes, dtype=torch.float32).reshape(-1, 4)
    ground_truth_class = torch.as_tensor(ground_truth_class, dtype=torch.int64).reshape(-1)
    n_predictions = len(pred_boxes)
    
    if n_predictions == 0 or len(ground_truth_boxes) == 0:
        return np.zeros((n_predictions, len(IOU_THRESHOLDS)),dtype=bool)

    iou = box_iou(ground_truth_boxes,pred_boxes)

    correct = BaseValidator.match_predictions(ULTRALYTICS_VALIDATOR,pred_cls,ground_truth_class,iou)

    return correct.cpu().numpy().astype(bool, copy=False)


def get_ground_truth(image_path, label_path):

    if not label_path.exists():raise FileNotFoundError(f"Ground-truth label not found: {label_path}")

    with Image.open(image_path) as img:
        width, height = img.size

    ground_truth = []
    with open(label_path, "r", encoding="utf-8") as file:
        for line in file:
            if not line.strip():
                continue
            values = list(map(float, line.strip().split()))

            cls,x,y,w,h=values
            x1=(x-w/2)*width
            y1=(y-h/2)*height
            x2=(x+w/2)*width
            y2=(y+h/2)*height
            ground_truth.append({"class": int(cls),"bbox": [x1, y1, x2, y2]})

    return ground_truth

def prepare_record(predictions,ground_truth,image_name):

    pred_boxes = np.asarray([p["bbox"] for p in predictions],dtype=np.float32).reshape(-1, 4)
    pred_cls = np.asarray([p["class"] for p in predictions],dtype=np.int64).reshape(-1)
    pred_conf = np.asarray([p["confidence"] for p in predictions],dtype=np.float32).reshape(-1)
    ground_truth_boxes = np.asarray([g["bbox"] for g in ground_truth],dtype=np.float32).reshape(-1, 4)
    ground_truth_class = np.asarray([g["class"] for g in ground_truth],dtype=np.int64).reshape(-1)

    order = np.argsort(-pred_conf, kind="stable")

    pred_boxes = pred_boxes[order]
    pred_cls = pred_cls[order]
    pred_conf = pred_conf[order]

    tp = match_predictions(pred_boxes,pred_cls,ground_truth_boxes,ground_truth_class)

    return {
        "tp": tp,
        "conf": pred_conf,
        "pred_cls": pred_cls,
        "target_cls": ground_truth_class
    }

def calculate_metrics(prepared_records):
    tp = np.concatenate([r["tp"] for r in prepared_records],axis=0)
    conf = np.concatenate([r["conf"] for r in prepared_records],axis=0)
    pred_cls = np.concatenate([r["pred_cls"] for r in prepared_records],axis=0)
    target_cls = np.concatenate([r["target_cls"] for r in prepared_records],axis=0)
    results = ap_per_class(tp,conf,pred_cls,target_cls,plot=False)

    precision_per_class = np.asarray(results[2])
    recall_per_class = np.asarray(results[3])
    f1_per_class = np.asarray(results[4])
    ap = np.asarray(results[5])
    unique_classes = np.asarray(results[6]).astype(int)

    output = {}

    for cls in REPORT_CLASSES:
        output[f"class_{cls}"] = {metric: float("nan")for metric in METRICS}
        class_instances = int(np.sum(target_cls == cls))
        output[f"class_{cls}"]["instances"] = class_instances

        if class_instances == 0:
            continue

        class_indices = np.where(unique_classes == cls)[0]

        if len(class_indices) == 0:
            continue

        i = int(class_indices[0])
        
        output[f"class_{cls}"].update({

            "precision": float(precision_per_class[i]),
            "recall": float(recall_per_class[i]),
            "AP50": float(ap[i, 0]),
            "AP50-95": float(np.mean(ap[i])),
            "f1": float(f1_per_class[i])

        })

    output["overall"] = {}

    for metric in METRICS:
        class_values = [output[f"class_{cls}"][metric] for cls in REPORT_CLASSES]
        valid_values = [value for value in class_values if np.isfinite(value)]
        if valid_values:
            output["overall"][metric] = float(np.mean(valid_values))

        else:
            output["overall"][metric] = float("nan")

    output["overall"]["instances"] = int(np.sum(np.isin(target_cls, REPORT_CLASSES)))

    return output

def print_metrics(metrics):

    class_names = {0: "Bleached Coral", 1: "Healthy Coral"}
    print("Class Metrics:")

    for cls in REPORT_CLASSES:
        class_metrics = metrics[f"class_{cls}"]
        print(f"\n{class_names[cls]}:")
        print(
            f"Precision: {class_metrics['precision']:.3f} | "
            f"Recall: {class_metrics['recall']:.3f} | "
            f"F1 Score: {class_metrics['f1']:.3f} | "
            f"mAP50: {class_metrics['AP50']:.3f} | "
            f"mAP50-95: {class_metrics['AP50-95']:.3f} | "
            f"Instances: {class_metrics['instances']}"
        )

    print("\nOverall Metrics:")

    for metric in METRICS:
        value = metrics["overall"][metric]
        print(metric, f"{value:.3f}")

def calculate_summary(fold_results):

    summary = {}

    groups = ["class_0","class_1","overall"]

    for group in groups:
        summary[group] = {}
        for metric in METRICS:
            values = np.asarray([fold[group][metric] for fold in fold_results], dtype=np.float64)
            valid_values = values[np.isfinite(values)]

            if len(valid_values) == 0:
                mean = float("nan")
                std = float("nan")

            else:

                mean = float(np.mean(valid_values))

                std = (float(np.std(valid_values, ddof=1)) if len(valid_values) > 1 else float("nan"))

            summary[group][metric] = {"mean": mean,"std": std}

    return summary

def print_summary(summary):

    class_names = {"class_0": "Bleached Coral","class_1": "Healthy Coral","overall": "Overall"}

    print("\n")
    print("-------------------------------------")
    print("FOUR-FOLD PERFORMANCE SUMMARY")
    print("-------------------------------------")

    for group, group_name in class_names.items():
        print(f"\n{group_name}:")
        for metric in METRICS:
            mean = summary[group][metric]["mean"]
            std = summary[group][metric]["std"]
            print(f"{metric}: {mean:.3f} ± {std:.3f}")

    print("-------------------------------------")

def get_preds():

    fold_results = []

    # Collect held-out images
    image_paths = [image_path for image_path in image_directory.iterdir() if image_path.is_file() and image_path.suffix.lower() in {".jpg", ".jpeg", ".png", ".bmp", ".webp"}and (not EXCLUDE_AUGMENTEDor "Aug1" not in image_path.name)]

    image_paths = sorted(image_paths)

    if not image_paths:
        raise ValueError(f"No images found in {image_directory}")

    print(f"Total images: {len(image_paths)}")

    for fold in range(4):

        print("-------------------------------------")
        print(f"Starting Fold {fold} Predictions")
        print("-------------------------------------")

        model_path = Path(PATH/TO/YOLO/MODEL)

        if not model_path.exists():
            raise FileNotFoundError(f"Model weights not found: {model_path}")

        model = YOLO(str(model_path))

        prepared_records = []

        results = model.predict([str(file) for file in image_paths],conf=CONFIDENCE,imgsz=IMAGE_SIZE,batch=BATCH_SIZE,stream=True,max_det=MAX_DETECTIONS,verbose=False)

        for index, result in enumerate(results, start=1):

            image_path = Path(result.path)

            predictions = []

            if result.boxes is not None and len(result.boxes) > 0:

                boxes = result.boxes.xyxy.cpu().numpy()
                confidences = result.boxes.conf.cpu().numpy()
                classes = result.boxes.cls.cpu().numpy().astype(int)

                for box, confidence, cls in zip(boxes, confidences, classes):

                    predictions.append({"class": int(cls),"confidence": float(confidence),"bbox": box.tolist()})

            label_name = f"{image_path.stem}.txt"
            label_path = label_directory / label_name

            ground_truth = get_ground_truth(image_path,label_path)

            prepared = prepare_record(predictions,ground_truth,image_path.name)

            prepared_records.append(prepared)

            if index % 25 == 0 or index == len(image_paths):
                print(f"Processed {index}/{len(image_paths)} images")


        metrics = calculate_metrics(prepared_records)
        fold_results.append(metrics)

        print_metrics(metrics)

        del model

        if torch.cuda.is_available():
            torch.cuda.empty_cache()

        print("-------------------------------------")
        print(f"Finished Fold {fold} Predictions")
        print("-------------------------------------")

    summary = calculate_summary(fold_results)
    print_summary(summary)

if __name__ == "__main__":
    get_preds()
