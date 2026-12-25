# YOLO-World v2 with a fixed vocabulary of the LVIS dataset's 1,203 everyday object types → TFLite.
import yaml, shutil, glob, urllib.request
from ultralytics import YOLO
url = "https://raw.githubusercontent.com/ultralytics/ultralytics/main/ultralytics/cfg/datasets/lvis.yaml"
names = yaml.safe_load(urllib.request.urlopen(url).read())["names"]
names = [names[i].replace("_", " ") for i in range(len(names))]
open("world_labels.txt", "w").write("\n".join(names))
for size in ["s", "m"]:
    m = YOLO(f"yolov8{size}-worldv2.pt")
    m.set_classes(names)
    m.save(f"world_{size}.pt")
    m2 = YOLO(f"world_{size}.pt")
    m2.export(format="tflite", imgsz=[640, 480], half=True, nms=False)
    shutil.copy(glob.glob(f"world_{size}_saved_model/*float16.tflite")[0], f"world_{size}.tflite")
    print("exported", size)
