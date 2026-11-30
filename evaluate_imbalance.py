import os
from ultralytics import YOLO
from sklearn.metrics import classification_report, confusion_matrix

WEIGHTS_PATH = r"D:\Pothik_Project\runs\pothik_cls_baseline\weights\best.pt"
VAL_DIR = r"D:\Pothik_Project\dataset_split\val"
VALID_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}

def main():
    model = YOLO(WEIGHTS_PATH)
    class_names = sorted(os.listdir(VAL_DIR))

    y_true, y_pred = [], []
    for label_idx, cls_name in enumerate(class_names):
        cls_folder = os.path.join(VAL_DIR, cls_name)
        if not os.path.isdir(cls_folder):
            continue
        for fname in sorted(os.listdir(cls_folder)):
            if os.path.splitext(fname)[1].lower() not in VALID_EXTS:
                continue
            img_path = os.path.join(cls_folder, fname)
            res = model.predict(img_path, imgsz=224, verbose=False)[0]
            pred_idx = int(res.probs.top1)
            y_true.append(label_idx)
            y_pred.append(pred_idx)

    print("Classes:", class_names)
    print("\n--- Classification Report ---")
    print(classification_report(y_true, y_pred, target_names=class_names, digits=4, zero_division=0))

    print("--- Confusion Matrix (rows=true, cols=pred) ---")
    print(confusion_matrix(y_true, y_pred))

if __name__ == "__main__":
    main()