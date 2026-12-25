# Converts Ultralytics YOLO models to TFLite for the phone.
#  coco_*: YOLO11 trained on COCO (80 everyday kinds, very accurate)  → the live finder
#  yolo_*: YOLOv8 trained on Open Images V7 (601 kinds)               → used on tap, for unusual things
import shutil, glob, os, sys
from ultralytics import YOLO
jobs = [(f"yolo11{s}.pt", f"coco_{s}.tflite") for s in "nsm"] + [(f"yolov8{s}-oiv7.pt", f"yolo_{s}.tflite") for s in "nsm"]
for pt, out in jobs:
    m = YOLO(pt)
    if out == "coco_n.tflite": open("coco_labels.txt", "w").write("\n".join(m.names[i] for i in range(len(m.names))))
    if out == "yolo_n.tflite": open("oiv7_labels.txt", "w").write("\n".join(m.names[i] for i in range(len(m.names))))
    m.export(format="tflite", imgsz=[640, 480], half=True, nms=False)
    stem = pt[:-3]
    shutil.copy(glob.glob(f"{stem}_saved_model/*float16.tflite")[0], out)
    print("exported", out)
