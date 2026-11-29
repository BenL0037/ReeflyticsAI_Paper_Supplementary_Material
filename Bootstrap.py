#Description: Performs out-of-sample bootstrapping given validation predictions to assess model uncertainty.
import json
import csv
import numpy as np
import torch
from pathlib import Path
from collections import defaultdict
from types import SimpleNamespace
import ultralytics
from ultralytics.engine.validator import BaseValidator
from ultralytics.utils.metrics import ap_per_class, box_iou

#Configuration
N_BOOTSTRAPS = 2000
RANDOM_SEED = 42
REPORT_CLASSES = [0, 1]
METRICS = ["precision", "recall", "f1", "AP50", "AP50-95"]
IOU_THRESHOLDS = np.linspace(0.50, 0.95, 10, dtype=np.float32)
prediction_directory = Path("PATH/TO/PREDICTION/FILES")
save_directory = Path(PATH/TO/SAVE/DIRECTORY")
save_directory.mkdir(parents=True, exist_ok=True)

#Match predictions to ground truth
ULTRALYTICS_VALIDATOR = SimpleNamespace(iouv=torch.tensor(IOU_THRESHOLDS, dtype=torch.float32))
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

#Prepare image records
def prepare_record(record):
    predictions = record["predictions"]
    ground_truth = record["ground_truth"]

    pred_boxes = np.asarray([p["bbox"] for p in predictions],dtype=np.float32).reshape(-1, 4)
    pred_cls = np.asarray([p["class"] for p in predictions],dtype=np.int64).reshape(-1)
    pred_conf = np.asarray([p["confidence"] for p in predictions],dtype=np.float32).reshape(-1)
    ground_truth_boxes = np.asarray([g["bbox"] for g in ground_truth],dtype=np.float32).reshape(-1, 4)
    ground_truth_class = np.asarray([g["class"] for g in ground_truth],dtype=np.int64).reshape(-1)

    # Sort predictions by confidence.
    order = np.argsort(-pred_conf, kind="stable")

    pred_boxes = pred_boxes[order]
    pred_cls = pred_cls[order]
    pred_conf = pred_conf[order]
    tp = match_predictions(pred_boxes,pred_cls,ground_truth_boxes,ground_truth_class)

    return {
        "source": record["source"],
        "fold": record["fold"],
        "image": record["image"],
        "tp": tp,
        "conf": pred_conf,
        "pred_cls": pred_cls,
        "target_cls": ground_truth_class
    }

#Calculate performance metrics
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
    
    #Per-class metrics.
    for cls in REPORT_CLASSES:

        output[f"class_{cls}"] = { metric: float("nan") for metric in METRICS}
        if not np.any(target_cls == cls):
            continue
            
        class_indices = np.where(unique_classes == cls)[0]
        if len(class_indices) == 0:
            continue
            
        i = int(class_indices[0])
        output[f"class_{cls}"] = {
            "precision": float(precision_per_class[i]),
            "recall": float(recall_per_class[i]),
            "f1": float(f1_per_class[i]),
            "AP50": float(ap[i, 0]),
            "AP50-95": float(np.mean(ap[i]))
        }
        
    #Bleached-Healthy performance differences
    output["difference"] = {}

    for metric in METRICS:
        class_0_value = output["class_0"][metric]
        class_1_value = output["class_1"][metric]
        output["difference"][metric] = float(class_0_value - class_1_value)

    #Overall metrics
    output["overall"] = {}

    for metric in METRICS:

        class_values = [output[f"class_{cls}"][metric] for cls in REPORT_CLASSES]
        valid_values = [value for value in class_values if np.isfinite(value)]

        output["overall"][metric] = float(np.mean(valid_values))

    # Ground-truth instance counts.
    for cls in REPORT_CLASSES:
        output[f"class_{cls}"]["instances"] = int(np.sum(target_cls == cls))
   
    output["overall"]["instances"] = int(np.sum(np.isin(target_cls, REPORT_CLASSES)))
    output["difference"]["instances"] = int(np.sum(np.isin(target_cls, REPORT_CLASSES)))
    return output

#Load original validation predictions
def load_records():

    records = []

    total_records = 0
    augmented_records = 0

    for fold in range(4):

        file_path = (prediction_directory /f"fold_{fold}_predictions.jsonl")

        if not file_path.exists():
            raise FileNotFoundError(file_path)

        with open(file_path, "r", encoding="utf-8") as file:

            for line_number, line in enumerate(file, start=1):

                if not line.strip():
                    continue

                record = json.loads(line)
                total_records += 1

                if "image" not in record:
                    raise KeyError(f"Missing 'image' field in {file_path}, line {line_number}" )

                # Extract filename, excluding directory paths.
                image_name = (str(record["image"]).replace("\\", "/").rsplit("/", 1)[-1].lower())

                # Exclude augmented images.
                if "aug1" in image_name:
                    augmented_records += 1
                    continue

                required_fields = ["source","fold","image","predictions","ground_truth"]
                missing = [key for key in required_fields if key not in record]
                if missing:
                    raise KeyError(f"Missing fields {missing} in {file_path}, line {line_number}")

                records.append(record)

    print(f"Total prediction records: {total_records}")
    print(f"Augmented images excluded: {augmented_records}")
    print(f"Original images retained: {len(records)}")

    if not records:
        raise ValueError("No original images remain after filtering.")
    return records

#Main bootstrap
def source_bootstrap():

    rng = np.random.default_rng(RANDOM_SEED)
    records = load_records()
    source_groups = defaultdict(list)
    for record in records:
        prepared = prepare_record(record)
        source_groups[record["source"]].append(prepared)

    sources = list(source_groups.keys())
    n_sources = len(sources)
    if n_sources == 0:
        raise ValueError("No source groups were found.")

    print("\nTotal images:", len(records))
    print("Total original sources:", n_sources)

    all_prepared = [image for source in sources for image in source_groups[source]]
    point_estimates = calculate_metrics(all_prepared)

    print("\n--------- ORIGINAL POOLED RESULTS ---------")
    for group in ["class_0","class_1","overall","difference"]:

        print(f"\n{group}")
        for metric, value in point_estimates[group].items():
            if metric == "instances":
                print(f"{metric}: {value}")
            else:
                print(f"{metric}: {value:.4f}")

    # Store all bootstrap iterations.
    bootstrap_results = []

    #SAMPLE WITH REPLACEMENTS
    #ALL DUPLICATES ARE KEPT 
    for iteration in range(N_BOOTSTRAPS):

        sampled_sources = rng.choice(sources,size=n_sources,replace=True)
        sampled_records = []
        for source in sampled_sources:
            sampled_records.extend(source_groups[source])

        iteration_metrics = calculate_metrics(sampled_records)
        bootstrap_results.append(("iteration": iteration + 1,**iteration_metrics})

        if (iteration + 1) % 100 == 0:

            print( f"Completed {iteration + 1}/{N_BOOTSTRAPS} iterations")

    #Create Confidence Intervals
    confidence_intervals = {}

    print("\n--------- BOOTSTRAP CONFIDENCE INTERVALS ---------")

    for group in ["class_0","class_1","overall","difference"]:

        confidence_intervals[group] = {}

        print(f"\n{group}")

        for metric in METRICS:

            values = np.asarray([result[group][metric] for result in bootstrap_results],dtype=float)
            valid_values = values[np.isfinite(values)]
            if len(valid_values) == 0:
                lower = float("nan")
                upper = float("nan")
            else:
                lower, upper = np.percentile( valid_values,[2.5, 97.5])

            confidence_intervals[group][metric] = {"lower_95": float(lower), "upper_95": float(upper), "valid_replicates": int(len(valid_values))}

            print(f"{metric}: [{lower:.4f}, {upper:.4f}]({len(valid_values)}/{N_BOOTSTRAPS} valid)")

    #Save all iterations to csv file
    csv_path = (save_directory / "bootstrap_iteration_results.csv")

    fieldnames = ["iteration"]
    for group in ["class_0", "class_1","overall","difference"]:

        for metric in METRICS + ["instances"]:
            fieldnames.append(f"{group}_{metric}")

    with open(csv_path, "w", newline="", encoding="utf-8") as file:

        writer = csv.DictWriter(file,fieldnames=fieldnames)
        writer.writeheader()
        for result in bootstrap_results:
            row = {"iteration": result["iteration"]}

            for group in ["class_0","class_1","overall","difference"]:
                for metric in METRICS + ["instances"]:
                    row[f"{group}_{metric}"] = (result[group][metric])
            writer.writerow(row)

    #Save final results
    final_output = {
        "point_estimates": point_estimates,
        "confidence_intervals": confidence_intervals,
        "bootstrap_iterations": N_BOOTSTRAPS,
        "original_sources": n_sources,
        "random_seed": RANDOM_SEED,
        "reported_classes": REPORT_CLASSES,
        "iou_thresholds": IOU_THRESHOLDS.tolist(),
        "ultralytics_version": ultralytics.__version__,
        "matching": ("Ultralytics BaseValidator.match_predictions with Ultralytics box_iou"),
        "metric_calculation": "Ultralytics ap_per_class"
    }

    json_path = (save_directory /"final_bootstrap_results.json")

    with open(json_path, "w", encoding="utf-8") as file:

        json.dump( final_output,file,indent=4,allow_nan=True)

    print("\nSaved iteration results:", csv_path)
    print("Saved final results:", json_path)


if __name__ == "__main__":
    source_bootstrap()
