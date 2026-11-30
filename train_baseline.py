from ultralytics import YOLO

DATA_DIR = r"D:\Pothik_Project\dataset_split"

def main():
    model = YOLO("yolov8n-cls.pt")
    model.train(
        data=DATA_DIR,
        epochs=25,
        imgsz=224,
        batch=16,
        project=r"D:\Pothik_Project\runs",
        name="pothik_cls_baseline",
        fliplr=0.5,
        hsv_h=0.015,
        hsv_s=0.4,
        hsv_v=0.3,
        scale=0.3,
        seed=42,
    )

if __name__ == "__main__":
    main()