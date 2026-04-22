from ultralytics import YOLO

# Load your ONNX YOLOv11 segmentation model
model = YOLO("yolov11s.pt")

# Start webcam inference (source=0)
model.predict(
    source=0,          # webcam
    task="segment",    # segmentation task
    show=True,         # display window
    imgsz=320,         # must match your exported size
    conf=0.95,          # confidence threshold
    save=False
)
