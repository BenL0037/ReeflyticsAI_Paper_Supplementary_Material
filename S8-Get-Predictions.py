#Description: Collects all out-of-sample predictions for bootstrapping.
import os
import json
from ultralytics import YOLO
from PIL import Image
from pathlib import Path

#Manual Folds
manual_folds = {
    0: ["WebsiteBleachedCoral1", "BleachedCoral2", "BleachedCoral3", "BleachedCoral7", "HealthyCoral2", "HealthyCoral4"],
    1: ["WebsiteBleachedCoral2", "BleachedCoral1", "BleachedCoral4", "BleachedCoral6", "BleachedCoral9", "BleachedCoral11", "BleachedCoral13", "HealthyCoral3"],
    2: ["WebsiteBleachedCoral3", "BleachedCoral12", "HealthyCoral5", "HealthyCoral6", "HealthyCoral7"],
    3: ["WebsiteBleachedCoral4", "BleachedCoral5", "BleachedCoral8", "BleachedCoral10", "HealthyCoral1"]
}

#Get ground truth bounding boxes given image path and label path
def get_ground_truth(image_path,label_path):

    with Image.open(image_path) as img:
        width, height = img.size
        
    ground_truth = []
    with open(label_path, "r") as file:

        for line in file:
            values = list(map(float, line.strip().split()))
            cls,x,y,w,h=values
            x1=(x-w/2)*width
            y1=(y-h/2)*height
            x2=(x+w/2)*width
            y2=(y+h/2)*height
            ground_truth.append({"class": int(cls), "bbox": [x1, y1, x2, y2]})
            
    return ground_truth
    
#Get source name
def source_name(image_path):
    basename = image_path.name
    end_index = basename.find("F")
    source_name = basename[:end_index]
    return source_name

#Get YOLO predictions on an image    
def get_preds():
    label_directory=Path("PATH/TO/IMAGE/LABELS")
    image_directory=Path("PATH/TO/IMAGES")
    output_directory=Path("PATH/TO/OUTPUT/DIRECTORY")
    output_directory.mkdir(parents=True, exist_ok=True)
    
    for fold in range(4):
        print(f"----------- Fold {fold} Predictions -----------")
        fold_sources = manual_folds[fold]
        fold_images_paths=[image_path for image_path in image_directory.iterdir() if image_path.is_file() and (image_path.suffix.lower() in {".jpg", ".jpeg", ".png", ".bmp", ".webp"}) and (source_name(image_path) in fold_sources) and 'Aug1' not in str(image_path)]
        model = YOLO(f'PATH/TO/FOLD_{f}/YOLO/MODEL')
        output = f"PATH/TO/FOLD_{f}/OUTPUT/JSONL/FILE"

        with open(output,"w") as f:
            results=model.predict([file for file in fold_images_paths],conf=0.001,imgsz=640,batch=16,stream=True,max_det=300)
            
            for result in results:
                image_path = Path(result.path)
                current_source = source_name(image_path)
                height, width = result.orig_shape
                predictions = []
                
                if result.boxes is not None:
                    boxes = result.boxes.xyxy.cpu().numpy()
                    confidences = result.boxes.conf.cpu().numpy()
                    classes = result.boxes.cls.cpu().numpy().astype(int)

                    for box, confidence, cls in zip(boxes, confidences, classes):
                        predictions.append({
                            "class": int(cls),
                            "confidence": float(confidence),
                            "bbox": box.tolist()
                        })

                label_name=f"{image_path.stem}.txt"
                label_path=label_directory / label_name
                ground_truth = get_ground_truth(image_path,label_path)
                record = {
                    "fold":fold,
                    "source":current_source,
                    "image":image_path.name,
                    "width":width,
                    "height":height,
                    "predictions":predictions,
                    "ground_truth":ground_truth
                }
                f.write(json.dumps(record) + "\n")

        print(f"Saved predictions: {output}")
        print(f"----------- Finished Fold {fold} Predictions -----------")


    
    
if __name__=="__main__":
    get_preds()
