import os
import random
import shutil
from collections import defaultdict

SOURCE_DIR = r"D:\Pothik_Project\raw_dataset\waterlogging_classified"
TARGET_DIR = r"D:\Pothik_Project\dataset_split"
VAL_RATIO = 0.20
SEED = 42
VALID_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}

random.seed(SEED)

def split_data():
    if os.path.exists(TARGET_DIR):
        print(f"Warning: '{TARGET_DIR}' already exists. Remove or rename it first if recreating.")
        return

    summary = defaultdict(dict)

    for cls_name in sorted(os.listdir(SOURCE_DIR)):
        cls_src = os.path.join(SOURCE_DIR, cls_name)
        if not os.path.isdir(cls_src):
            continue

        images = [
            f for f in os.listdir(cls_src)
            if os.path.splitext(f)[1].lower() in VALID_EXTS
        ]
        random.shuffle(images)

        val_count = max(1, int(round(len(images) * VAL_RATIO)))
        val_imgs = images[:val_count]
        train_imgs = images[val_count:]

        for split_name, file_list in [("train", train_imgs), ("val", val_imgs)]:
            dst_dir = os.path.join(TARGET_DIR, split_name, cls_name)
            os.makedirs(dst_dir, exist_ok=True)
            for fname in file_list:
                shutil.copy2(os.path.join(cls_src, fname), os.path.join(dst_dir, fname))

        summary[cls_name]["train"] = len(train_imgs)
        summary[cls_name]["val"] = len(val_imgs)

    print("Dataset split completed successfully!\n" + "-" * 45)
    tot_tr, tot_va = 0, 0
    for cls_name, counts in summary.items():
        tr, va = counts["train"], counts["val"]
        tot_tr += tr
        tot_va += va
        print(f"  {cls_name:26s} -> Train: {tr:2d} | Val: {va:2d}")
    print("-" * 45)
    print(f"  Total                      -> Train: {tot_tr:2d} | Val: {tot_va:2d} (All: {tot_tr + tot_va})")

if __name__ == "__main__":
    split_data()