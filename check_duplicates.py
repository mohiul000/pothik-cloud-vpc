import os
import hashlib
from collections import defaultdict
from PIL import Image
import imagehash

DATASET_DIR = r"D:\Pothik_Project\raw_dataset\waterlogging_classified"
VALID_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}

# Perceptual hash threshold (0 = একদম হুবহু, 1-4 = সামান্য রিসাইজ/কম্প্রেশন ভিন্নতা)
PHASH_THRESHOLD = 3 

def get_md5(filepath):
    hasher = hashlib.md5()
    with open(filepath, "rb") as f:
        for chunk in iter(lambda: f.read(8192), b""):
            hasher.update(chunk)
    return hasher.hexdigest()

def scan_dataset(root_dir):
    class_counts = defaultdict(int)
    md5_map = defaultdict(list)       # exact duplicates
    phash_list = []                   # (phash, class_name, filepath)

    print(f"Scanning: {root_dir}\n" + "-"*50)

    for class_name in sorted(os.listdir(root_dir)):
        class_path = os.path.join(root_dir, class_name)
        if not os.path.isdir(class_path):
            continue

        for fname in os.listdir(class_path):
            ext = os.path.splitext(fname)[1].lower()
            if ext not in VALID_EXTS:
                continue

            fpath = os.path.join(class_path, fname)
            class_counts[class_name] += 1

            # 1. Exact MD5 Check
            file_md5 = get_md5(fpath)
            md5_map[file_md5].append((class_name, fpath))

            # 2. Perceptual Hash Check (visual similarity)
            try:
                with Image.open(fpath) as img:
                    ph = imagehash.phash(img.convert("RGB"))
                    phash_list.append((ph, class_name, fpath))
            except Exception as e:
                print(f"[Corrupt/Unreadable Image] {fpath} -> {e}")

    # ফোল্ডার অনুযায়ী মোট ছবির সংখ্যা
    print("📊 Class-wise Image Count:")
    total_imgs = 0
    for cls, count in class_counts.items():
        print(f"  - {cls}: {count} images")
        total_imgs += count
    print(f"  Total Images: {total_imgs}\n")

    # Exact Duplicate রিপোর্ট
    same_folder_exact = []
    cross_folder_exact = []

    for h, items in md5_map.items():
        if len(items) > 1:
            folders = set(cls for cls, _ in items)
            if len(folders) > 1:
                cross_folder_exact.append(items)
            else:
                same_folder_exact.append(items)

    print(f"🚨 Cross-Folder Exact Duplicates (একাধিক ফোল্ডারে একই ছবি): {len(cross_folder_exact)} groups")
    for grp in cross_folder_exact:
        print("  Conflict:")
        for cls, p in grp:
            print(f"    [{cls}] {p}")

    print(f"\n⚠️ Same-Folder Exact Duplicates (একই ফোল্ডারে একাধিকবার): {len(same_folder_exact)} groups")
    for grp in same_folder_exact[:15]:  # প্রথম ১৫টি গ্রুপ দেখাবে
        print("  Duplicate:")
        for cls, p in grp:
            print(f"    [{cls}] {os.path.basename(p)}")

    # Near-Duplicate (Visual Similarity) চেক
    near_cross = []
    near_same = []
    n = len(phash_list)
    for i in range(n):
        for j in range(i + 1, n):
            ph1, cls1, p1 = phash_list[i]
            ph2, cls2, p2 = phash_list[j]
            # Exact MD5 আগেই ধরা পড়েছে, তাই শুধু ভিন্ন ফাইল বা visual match দেখব
            if p1 != p2 and (ph1 - ph2) <= PHASH_THRESHOLD:
                if cls1 != cls2:
                    near_cross.append((cls1, p1, cls2, p2, ph1 - ph2))
                else:
                    near_same.append((cls1, p1, p2, ph1 - ph2))

    print(f"\n🔍 Near-Duplicate Across Different Folders (দেখতে প্রায় একই, ভিন্ন ফোল্ডারে): {len(near_cross)} pairs")
    for c1, p1, c2, p2, dist in near_cross[:15]:
        print(f"  (diff={dist}) [{c1}] {os.path.basename(p1)}  <-->  [{c2}] {os.path.basename(p2)}")

    print(f"\n🔍 Near-Duplicate Within Same Folder (একই ফোল্ডারে প্রায় একই ফ্রেম): {len(near_same)} pairs")

if __name__ == "__main__":
    scan_dataset(DATASET_DIR)