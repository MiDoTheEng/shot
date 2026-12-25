# Converts Ultralytics' Open Images V7 YOLOv8 models (601 kinds of things) to TFLite for the phone.
import sys, shutil, glob, os
from ultralytics import YOLO
for size in ["n", "s", "m"]:
    m = YOLO(f"yolov8{size}-oiv7.pt")
    if size == "n":
        open("oiv7_labels.txt", "w").write("\n".join(m.names[i] for i in range(len(m.names))))
    out = m.export(format="tflite", imgsz=[640, 480], half=True, nms=False)
    print("exported", out)
    f = glob.glob(f"yolov8{size}-oiv7_saved_model/*float16.tflite")[0]
    shutil.copy(f, f"yolo_{size}.tflite")
