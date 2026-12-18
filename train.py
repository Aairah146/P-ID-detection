from roboflow import Roboflow
rf = Roboflow(api_key="hsuOtzoSJRv48LUYpzfs")
project = rf.workspace("maetee-lorprajuksiri-ue9no").project("pid-symbols-y1ew4")
dataset = project.version(1).download("yolov8")
from ultralytics import YOLO
for split in ['train', 'valid', 'test']:
    img_path = f'{dataset.location}/{split}/images'
    if os.path.exists(img_path):
        print(f"{split}: {len(os.listdir(img_path))} images")
    else:
        print(f"{split}: not present in this dataset")
model = YOLO('yolov8n.pt')

results = model.train(
    data=f'{dataset.location}/data.yaml',
    epochs=30,
    imgsz=640,
    batch=16,
    patience=10,
    fliplr=0.0,
    flipud=0.0,
    degrees=0.0,
    hsv_h=0.015,
    hsv_s=0.5,
    hsv_v=0.4,
    mosaic=0.3
)
