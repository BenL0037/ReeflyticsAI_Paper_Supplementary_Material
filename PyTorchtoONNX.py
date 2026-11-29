#Exports a trained YOLO model to the ONNX format.
from ultralytics import YOLO
model = YOLO("PATH/TO/YOLO/MODEL")
onnx_path = model.export(format="onnx",imgsz=640,simplify=False,nms=False)
print("Exported model:", onnx_path)
